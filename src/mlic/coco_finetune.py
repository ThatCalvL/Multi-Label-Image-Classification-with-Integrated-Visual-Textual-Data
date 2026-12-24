"""Fine-tune an encoder together with a label-query head on COCO-80.

    python -m mlic.coco_finetune train siglip2-so400m-512 --size 512 --grid 32 --blocks 12
    python -m mlic.coco_finetune score RUN

``train`` picks the epoch on the train2014 holdout. It saves its state after every epoch and
continues from there when started again with the same settings. ``score`` reads val2014, which
is allowed once, for the final model.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from mlic.backbones import GRID, Backbone
from mlic.coco import ZipImages, coco_metrics, holdout, load_labels, prepare_gpu, probe_rows
from mlic.finetune import Model, parameter_groups
from mlic.heads import LabelQueryHead
from mlic.losses import LOSSES
from mlic.train_head import RUNS

CLASSES = 80


class Labelled(ZipImages):
    """Images with their labels, kept in NumPy because starting a worker moves tensors."""

    def __init__(self, part: str, names: list[str], y: np.ndarray, transform):
        super().__init__(part, names, transform)
        self.y = y

    def __getitem__(self, i):
        return super().__getitem__(i), self.y[i]


def datasets(names, y, train_transform, transform, n_train=None) -> tuple[Labelled, Labelled]:
    """The training and holdout images of train2014. ``n_train`` keeps only that many."""
    rows = holdout(len(names))
    if n_train:
        rows["train"] = np.setdiff1d(probe_rows(len(names), n_train), rows["val"])
    return tuple(
        Labelled("train", [names[r] for r in rows[split]], y[rows[split]], t)
        for split, t in (("train", train_transform), ("val", transform))
    )


def augmentation(backbone: Backbone, crop: float, randaugment: bool) -> T.Compose:
    """The encoder's training transform with ``crop`` as the smallest share of the image kept.

    Small crops can cut out an object that is still in the labels.
    """
    first, *rest = backbone.train_transform.transforms
    resize = T.RandomResizedCrop(first.size, (crop, 1.0), first.ratio, first.interpolation)
    return T.Compose([resize, *([T.RandAugment()] if randaugment else []), *rest])


class ImageModel(Model):
    """An encoder and a head that need no caption."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x, {})


def build(args) -> ImageModel:
    backbone = Backbone(args.backbone, args.size, args.grid)
    dims = dict.fromkeys(("image_tokens", "image_pooled"), backbone.model.num_features)
    options = {"width": args.width, "layers": args.layers, "evidence": args.evidence}
    head = LabelQueryHead(dims, CLASSES, "image", **options)
    return ImageModel(backbone, head)


@torch.inference_mode()
def predict(model: ImageModel, loader: DataLoader, dev: str) -> np.ndarray:
    """Average the logits of the image and its mirror image."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(dev, torch.bfloat16):
            logits = (model(x) + model(x.flip(-1))) / 2
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def fit(model, groups, loader, y_val: np.ndarray, predict, folder: Path, args) -> dict:
    """Train, scoring the averaged weights on the holdout after each epoch. Returns the best."""
    dev = next(model.parameters()).device.type
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    weights = list(trainable.values())
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps = args.epochs * (len(loader) // args.accumulate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], steps, pct_start=0.1
    )
    ema = [p.detach().clone() for p in weights]
    step, history = 0, []
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    settings = {k: v for k, v in vars(args).items() if k != "max_steps"}
    if last.exists():
        saved = torch.load(last, map_location=dev)
        changed = [k for k in settings if saved["settings"].get(k) != settings[k]]
        if changed:
            raise SystemExit(f"{folder} was started with other values of {', '.join(changed)}")
        with torch.no_grad():
            torch._foreach_copy_(weights, saved["weights"])
        ema, step, history = saved["ema"], saved["step"], saved["history"]
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        del saved
        print(f"resuming after epoch {len(history)}", flush=True)

    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(1000 * args.seed + epoch)  # a resumed epoch sees the same order
        model.train()
        optimizer.zero_grad()
        start, first, running = time.time(), step, 0.0
        for i, (x, y) in enumerate(loader, 1):
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                logits = model(x.to(dev, non_blocking=True))
            loss = LOSSES[args.loss](logits.float(), y.to(dev, non_blocking=True))
            (loss / args.accumulate).backward()
            running += loss.detach()
            if i % args.accumulate:
                continue
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            schedule.step()
            step += 1
            rate = min(args.ema, step / (step + 10))
            torch._foreach_lerp_(ema, [p.detach() for p in weights], 1 - rate)
            if step % 100 == 0 or step == args.max_steps:
                speed = (step - first) * args.accumulate * len(x) / (time.time() - start)
                print(
                    f"step {step}/{steps} loss {running / i:.4f} {speed:.1f} img/s", flush=True
                )
            if step == args.max_steps:
                break
        raw = [p.detach().clone() for p in weights]
        with torch.no_grad():
            torch._foreach_copy_(weights, ema)
        prob = predict(model)
        scores = {"epoch": epoch, **coco_metrics(y_val, prob)}
        if scores["mAP"] > max((h["mAP"] for h in history), default=-1.0):
            torch.save(dict(zip(trainable, ema, strict=True)), folder / "model.pt")
            np.save(folder / "val_prob.npy", prob)
        history.append(scores)
        with torch.no_grad():
            torch._foreach_copy_(weights, raw)
        state = {"weights": raw, "ema": ema, "step": step, "history": history}
        state["settings"] = settings
        state |= {"optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}
        torch.save(state, folder / "last.tmp")
        (folder / "last.tmp").replace(last)
        shown = " ".join(f"{k} {100 * scores[k]:.2f}" for k in ("mAP", "CF1", "OF1"))
        print(f"epoch {epoch} holdout {shown} {(time.time() - start) / 60:.1f} min", flush=True)
        if step == args.max_steps:
            break
    return max(history, key=lambda h: h["mAP"])


def run_train(args) -> None:
    dev = prepare_gpu()
    torch.manual_seed(args.seed)
    model = build(args)
    if args.init:
        model.head.load_state_dict(
            torch.load(RUNS / args.init / f"seed{args.seed}" / "head.pt")
        )
    model.to(dev)
    groups = parameter_groups(model, args.blocks, args.lr, args.head_lr, args.layer_decay)
    if args.checkpointing:
        model.backbone.model.set_grad_checkpointing(True)
    names, y = load_labels("train")
    augmented = augmentation(model.backbone, args.crop, args.randaugment)
    transforms = augmented, model.backbone.transform
    train_set, val_set = datasets(names, y, *transforms, args.n_train)
    if args.max_steps:  # a trial run scores only a few images
        val_set.names, val_set.y = val_set.names[:256], val_set.y[:256]
    # Starting workers takes the best part of a minute on Windows, so both sets are kept.
    keep = {"num_workers": args.workers, "persistent_workers": True, "pin_memory": True}
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, **keep)
    val_loader = DataLoader(val_set, 2 * args.batch_size, **keep)
    folder = RUNS / args.name
    start = time.time()
    best = fit(
        model, groups, train_loader, val_set.y, lambda m: predict(m, val_loader, dev),
        folder, args,
    )  # fmt: skip
    result = {"name": args.name, "holdout": best, "args": vars(args)}
    result["trainable_parameters"] = sum(p.numel() for g in groups for p in g["params"])
    result["seconds_this_session"] = round(time.time() - start)
    (folder / "result.json").write_text(json.dumps(result, indent=2))


def claim_test_set(folder: Path) -> Path:
    """Where the one val2014 result goes. Stops if some model has been scored already."""
    result = folder / "val2014.json"
    if result.exists():
        raise SystemExit(f"val2014 has already been scored, see {result}")
    return result


def run_score(args) -> None:
    claimed = claim_test_set(RUNS)
    dev, folder = prepare_gpu(), RUNS / args.run
    settings = argparse.Namespace(**json.loads((folder / "result.json").read_text())["args"])
    model = build(settings)
    left_out = model.load_state_dict(torch.load(folder / "model.pt"), strict=False)
    assert not left_out.unexpected_keys
    names, y = load_labels("val")
    data = Labelled("val", names, y, model.backbone.transform)
    loader = DataLoader(data, 2 * settings.batch_size, num_workers=settings.workers)
    prob = predict(model.to(dev), loader, dev)
    np.save(folder / "val2014_prob.npy", prob)
    labelled = y.sum(1) > 0
    result = {
        "run": args.run,
        "all 40,504 images": coco_metrics(y, prob),
        "40,137 images with objects": coco_metrics(y[labelled], prob[labelled]),
    }
    claimed.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("backbone")
    p.add_argument("--name", required=True, help="folder for this run")
    p.add_argument("--size", type=int, help="input pixels; default is the encoder's")
    p.add_argument("--grid", type=int, default=GRID, help="patch grid the head sees")
    p.add_argument("--init", help="mlic.coco head run to start the head from")
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--evidence", action="store_true", help="also score every patch")
    p.add_argument("--blocks", type=int, default=12, help="last encoder blocks to tune")
    p.add_argument("--loss", default="bce", choices=LOSSES)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1, help="batches per optimiser step")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--layer-decay", type=float, default=0.8)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--crop", type=float, default=0.6, help="smallest share of an image kept")
    p.add_argument("--randaugment", action="store_true")
    p.add_argument("--checkpointing", action="store_true", help="less memory, slower")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, help="use only this many training images")
    p.add_argument("--max-steps", type=int, help="trial run only")
    p = commands.add_parser("score", help="val2014, once, for the final model")
    p.add_argument("run")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_train(args) if args.command == "train" else run_score(args)


if __name__ == "__main__":
    main()
