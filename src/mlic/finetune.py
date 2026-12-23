"""Fine-tune the last blocks of an image encoder together with a trained label-query head.

    python -m mlic.finetune siglip2-b16 --init siglip2-b16_query_asl_both --blocks 4

The text tower stays frozen, so caption features come from the cache; images are encoded
live with augmentation. The head starts from a ``train_head`` run.
"""

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mlic.backbones import Backbone
from mlic.data import CLASS_IDS, DATA_ROOT, encode_labels, make_splits, read_csv
from mlic.extract import Images, device
from mlic.heads import LabelQueryHead
from mlic.losses import LOSSES
from mlic.metrics import evaluate, tune_threshold
from mlic.train_head import RUNS, load_features


class Indexed(Dataset):
    """Images plus their row number, used to look up labels and caption features."""

    def __init__(self, names, transform, index):
        self.images, self.index = Images(names, transform), index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        return self.images[self.index[i]], int(self.index[i])


class Model(torch.nn.Module):
    def __init__(self, backbone: Backbone, head: LabelQueryHead):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x: torch.Tensor, text: dict) -> torch.Tensor:
        pooled, tokens = self.backbone.encode_image(x)
        return self.head({"image_pooled": pooled, "image_tokens": tokens, **text}).float()


def image_blocks(backbone: Backbone) -> tuple[torch.nn.Module, torch.nn.ModuleList]:
    trunk = backbone.model if backbone.library == "timm" else backbone.model.visual.trunk
    return trunk, trunk.blocks


def parameter_groups(model: Model, n_blocks: int, lr: float, head_lr: float, decay: float):
    """Unfreeze the last blocks; the learning rate shrinks by ``decay`` per block of depth."""
    model.backbone.requires_grad_(False)
    trunk, blocks = image_blocks(model.backbone)
    groups = [{"params": list(model.head.parameters()), "lr": head_lr}]
    tail = [m for m in (trunk.norm, getattr(trunk, "attn_pool", None)) if m is not None]
    for depth, module in enumerate([torch.nn.ModuleList(tail), *reversed(blocks[-n_blocks:])]):
        module.requires_grad_(True)
        params = list(module.parameters())
        if params:
            groups.append({"params": params, "lr": lr * decay**depth})
    return groups


def text_batch(text: dict, index: torch.Tensor, dev: str) -> dict:
    return {k: v[index].to(dev).float() for k, v in text.items()}


@torch.inference_mode()
def predict_proba(model: Model, loader: DataLoader, text: dict, dev: str) -> np.ndarray:
    """Average over the image and its mirror image."""
    model.eval()
    out = []
    for x, index in loader:
        x, t = x.to(dev), text_batch(text, index, dev)
        with torch.autocast(dev, dtype=torch.float16):
            logits = (model(x, t) + model(x.flip(-1), t)) / 2
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backbone")
    parser.add_argument("--init", required=True, help="train_head run to start from")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--loss", default="asl", choices=LOSSES)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--layer-decay", type=float, default=0.8)
    parser.add_argument("--ema", type=float, default=0.998)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max-steps", type=int, help="smoke test only")
    parser.add_argument("--test", action="store_true", help="final evaluation only")
    args = parser.parse_args()

    dev = device()
    torch.manual_seed(args.seed)
    init = RUNS / args.init / f"seed{args.seed}"
    modality = json.loads((init / "result.json").read_text())["args"]["modality"]
    df = read_csv(DATA_ROOT / "train.csv")
    y = encode_labels(df.Labels)
    targets, splits = torch.from_numpy(y), make_splits(y)
    if args.max_steps:
        splits = {k: v[: 1600 if k == "train" else 256] for k, v in splits.items()}

    cached = load_features(args.backbone, "train", "query", modality)
    text = {k: v for k, v in cached.items() if k.startswith("text")}
    head = LabelQueryHead({k: v.shape[-1] for k, v in cached.items()}, len(CLASS_IDS), modality)
    del cached
    head.load_state_dict(torch.load(init / "head.pt"))
    backbone = Backbone(args.backbone)
    if backbone.is_siglip:
        backbone.model.text = None  # caption features are cached
    model = Model(backbone, head).to(dev)
    groups = parameter_groups(model, args.blocks, args.lr, args.head_lr, args.layer_decay)

    def loader(split, transform, batch_size, **kw):
        data = Indexed(df.ImageID, transform, splits[split])
        return DataLoader(data, batch_size, num_workers=4, persistent_workers=True, **kw)

    train_loader = loader(
        "train", model.backbone.train_transform, args.batch_size, shuffle=True, drop_last=True
    )
    val_loader = loader("val", model.backbone.transform, 32)

    optimizer = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(dev, init_scale=1024.0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    ema = [p.detach().clone() for p in trainable]
    parts = [args.backbone, "finetune", modality, f"b{args.blocks}", args.tag]
    name = "_".join(filter(None, parts))
    if args.max_steps:
        name = f"smoke_{name}"
    folder = RUNS / name / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)

    best, step, start = {"mAP": -1.0}, 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        for x, index in train_loader:
            with torch.autocast(dev, dtype=torch.float16):
                logits = model(x.to(dev), text_batch(text, index, dev))
            loss = LOSSES[args.loss](logits.float(), targets[index].to(dev))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            step += 1
            rate = min(args.ema, step / (step + 10))
            torch._foreach_lerp_(ema, [p.detach() for p in trainable], 1 - rate)
            if step % 50 == 0:
                speed = step * args.batch_size / (time.time() - start)
                print(
                    f"step {step}/{steps} loss {loss.item():.4f} {speed:.1f} img/s", flush=True
                )
            if step == args.max_steps:
                break
        raw = [p.detach().clone() for p in trainable]
        with torch.no_grad():
            torch._foreach_copy_(trainable, ema)
        prob = predict_proba(model, val_loader, text, dev)
        scores = evaluate(y[splits["val"]], prob)
        print(f"epoch {epoch + 1} val", {k: round(v, 4) for k, v in scores.items()}, flush=True)
        if scores["mAP"] > best["mAP"]:
            best = {"mAP": scores["mAP"], "epoch": epoch + 1, "prob": prob}
            keep = {n for n, p in model.named_parameters() if p.requires_grad}
            state = {k: v.cpu().clone() for k, v in model.state_dict().items() if k in keep}
            torch.save(state, folder / "model.pt")
        with torch.no_grad():
            torch._foreach_copy_(trainable, raw)
        if step == args.max_steps:
            break

    threshold = tune_threshold(y[splits["val"]], best["prob"])
    np.save(folder / "val_prob.npy", best["prob"])
    result = {
        "name": folder.parent.name,
        "seed": args.seed,
        "epoch": best["epoch"],
        "threshold": threshold,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "val": evaluate(y[splits["val"]], best["prob"], threshold),
        "args": vars(args),
    }
    if args.test:
        model.load_state_dict(torch.load(folder / "model.pt"), strict=False)
        test_loader = loader("test", model.backbone.transform, 32)
        prob = predict_proba(model, test_loader, text, dev)
        np.save(folder / "test_prob.npy", prob)
        result["test"] = evaluate(y[splits["test"]], prob, threshold)
    result["seconds"] = round(time.time() - start, 1)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("name", "val", "seconds")}))


if __name__ == "__main__":
    main()
