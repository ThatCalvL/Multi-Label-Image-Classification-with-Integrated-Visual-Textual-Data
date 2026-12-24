"""Train a head on cached features.

    python -m mlic.train_head siglip2-b16 --head query --loss asl --seeds 0 1 2

Model selection and the decision threshold use the validation split only. Test metrics are
written only with ``--test``, which is reserved for final configurations.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from mlic.data import DATA_ROOT, encode_labels, make_splits, read_csv
from mlic.extract import FEATURES, device
from mlic.heads import HEADS, MODALITIES
from mlic.losses import LOSSES
from mlic.metrics import evaluate, tune_threshold

RUNS = Path("artifacts/runs")


def load_features(backbone: str, split: str, head: str, modality: str) -> dict:
    kinds = ("pooled", "tokens") if head == "query" else ("pooled",)
    folder = FEATURES / backbone / split
    return {
        f"{s}_{k}": torch.from_numpy(np.load(folder / f"{s}_{k}.npy"))
        for s in MODALITIES[modality]
        for k in kinds
    }


def take(features: dict, index: np.ndarray, dev: str) -> dict:
    index = torch.as_tensor(index)
    return {k: v[index].to(dev).float() for k, v in features.items()}


@torch.inference_mode()
def predict_proba(head, features: dict, index: np.ndarray, dev: str) -> np.ndarray:
    head.eval()
    chunks = np.array_split(index, math.ceil(len(index) / 64))
    return np.concatenate(
        [torch.sigmoid(head(take(features, c, dev))).cpu().numpy() for c in chunks]
    )


def train(args, features: dict, y: np.ndarray, splits: dict, seed: int):
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dims = {k: v.shape[-1] for k, v in features.items()}
    prompts = FEATURES / args.backbone / "train" / "class_text.npy"
    class_text = None
    if prompts.exists() and not args.random_queries:
        class_text = torch.from_numpy(np.load(prompts))
    options = getattr(args, "head_options", {})
    head = HEADS[args.head](
        dims, y.shape[1], modality=args.modality, class_text=class_text, **options
    )
    head.to(dev)
    optimizer = torch.optim.AdamW(head.parameters(), args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * (len(splits["train"]) // args.batch_size)
    if args.head == "legacy":  # the 2024 notebook used a constant learning rate
        schedule = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    else:
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, steps, pct_start=0.1)
    targets = torch.from_numpy(y)

    best = {"mAP": -1.0}
    for epoch in range(args.epochs):
        head.train()
        order = rng.permutation(splits["train"])
        for i in range(len(order) // args.batch_size):
            index = order[i * args.batch_size : (i + 1) * args.batch_size]
            loss = LOSSES[args.loss](
                head(take(features, index, dev)), targets[torch.as_tensor(index)].to(dev)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        prob = predict_proba(head, features, splits["val"], dev)
        scores = evaluate(y[splits["val"]], prob)
        if scores["mAP"] > best["mAP"]:
            state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best = {"mAP": scores["mAP"], "epoch": epoch + 1, "prob": prob, "state": state}
    head.load_state_dict(best["state"])
    return head, best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backbone")
    parser.add_argument("--head", default="query", choices=HEADS)
    parser.add_argument("--loss", default="asl", choices=LOSSES)
    parser.add_argument("--modality", default="both", choices=MODALITIES)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--random-queries", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tag", default="")
    parser.add_argument("--test", action="store_true", help="final evaluation only")
    args = parser.parse_args()

    y = encode_labels(read_csv(DATA_ROOT / "train.csv").Labels)
    splits = make_splits(y)
    features = load_features(args.backbone, "train", args.head, args.modality)
    name = "_".join(
        filter(None, [args.backbone, args.head, args.loss, args.modality, args.tag])
    )
    for seed in args.seeds:
        start = time.time()
        head, best = train(args, features, y, splits, seed)
        threshold = tune_threshold(y[splits["val"]], best["prob"])
        result = {
            "name": name,
            "seed": seed,
            "epoch": best["epoch"],
            "threshold": threshold,
            "parameters": sum(p.numel() for p in head.parameters()),
            "val": evaluate(y[splits["val"]], best["prob"], threshold),
            "args": vars(args),
        }
        folder = RUNS / name / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], folder / "head.pt")
        np.save(folder / "val_prob.npy", best["prob"])
        if args.test:
            prob = predict_proba(head, features, splits["test"], device())
            np.save(folder / "test_prob.npy", prob)
            result["test"] = evaluate(y[splits["test"]], prob, threshold)
        result["seconds"] = round(time.time() - start, 1)
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        shown = {k: round(v, 4) for k, v in result["val"].items()}
        print(name, f"seed={seed} epoch={best['epoch']} {result['seconds']}s val", shown)


if __name__ == "__main__":
    main()
