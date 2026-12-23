"""COCO-80 benchmark: the standard image-only multi-label protocol.

    python -m mlic.coco extract siglip2-so400m
    python -m mlic.coco head siglip2-so400m --seeds 0 1 2 --test

Train on train2014 and test on val2014 (40,504 images, 80 classes). Published work often
selects epochs on val2014 itself; here 5% of train2014 is held out for that instead. Images
are read straight from the official zip files in ``data/coco``.
"""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mlic.backbones import Backbone
from mlic.extract import FEATURES, device, to_numpy
from mlic.metrics import evaluate
from mlic.train_head import RUNS, predict_proba, train

COCO = Path("data/coco")
HOLDOUT_SEED = 5329


def load_labels(part: str) -> tuple[list[str], np.ndarray]:
    """File names and an [images, 80] label matrix, including images without objects."""
    with zipfile.ZipFile(COCO / "annotations_trainval2014.zip") as archive:
        data = json.loads(archive.read(f"annotations/instances_{part}2014.json"))
    row = {image["id"]: i for i, image in enumerate(data["images"])}
    column = {c: i for i, c in enumerate(sorted(c["id"] for c in data["categories"]))}
    y = np.zeros((len(row), len(column)), dtype=np.float32)
    for a in data["annotations"]:
        y[row[a["image_id"]], column[a["category_id"]]] = 1
    return [image["file_name"] for image in data["images"]], y


class ZipImages(Dataset):
    def __init__(self, part: str, names: list[str], transform):
        self.part, self.names, self.transform, self.archive = part, names, transform, None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.archive is None:  # one handle per worker process
            self.archive = zipfile.ZipFile(COCO / f"{self.part}2014.zip")
        raw = self.archive.read(f"{self.part}2014/{self.names[i]}")
        return self.transform(Image.open(io.BytesIO(raw)).convert("RGB"))


@torch.inference_mode()
def extract(name: str, part: str, limit: int | None, batch_size: int = 32) -> None:
    dev = device()
    names = load_labels(part)[0][:limit]
    backbone = Backbone(name).to(dev).half().eval()
    out = FEATURES / f"coco_{name}" / (part if limit is None else f"{part}-{limit}")
    out.mkdir(parents=True, exist_ok=True)
    pooled, tokens, done, start = [], None, 0, time.time()
    for x in DataLoader(ZipImages(part, names, backbone.transform), batch_size, num_workers=4):
        p, t = backbone.encode_image(x.to(dev).half())
        if tokens is None:
            shape = (len(names), *t.shape[1:])
            tokens = np.lib.format.open_memmap(
                out / "image_tokens.npy", "w+", np.float16, shape
            )
        pooled.append(to_numpy(p))
        tokens[done : done + len(x)] = to_numpy(t)
        done += len(x)
        if done % (batch_size * 100) == 0:
            print(f"{part} {done}/{len(names)} {done / (time.time() - start):.1f} img/s")
    tokens.flush()
    np.save(out / "image_pooled.npy", np.concatenate(pooled))


def load_features(name: str, part: str) -> dict:
    """Patch tokens stay on disk: train2014 alone is 12 GB."""
    folder = FEATURES / f"coco_{name}" / part
    return {
        "image_pooled": torch.from_numpy(np.load(folder / "image_pooled.npy")),
        "image_tokens": torch.from_numpy(np.load(folder / "image_tokens.npy", mmap_mode="c")),
    }


def coco_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    """mAP with CF1 and OF1 as published: threshold 0.5, no forced prediction.

    CF1 is the harmonic mean of class-averaged precision and recall, not the macro F1.
    """
    pred = prob > 0.5
    hit = (pred * y).sum(0)
    cp = (hit / np.maximum(pred.sum(0), 1)).mean()
    cr = (hit / np.maximum(y.sum(0), 1)).mean()
    return {
        "mAP": evaluate(y, prob)["mAP"],
        "CF1": 2 * cp * cr / max(cp + cr, 1e-9),
        "OF1": 2 * hit.sum() / (pred.sum() + y.sum()),
    }


def holdout(n: int) -> dict[str, np.ndarray]:
    order = np.random.default_rng(HOLDOUT_SEED).permutation(n)
    return {"val": np.sort(order[: n // 20]), "train": np.sort(order[n // 20 :])}


def run_head(args) -> None:
    y = load_labels("train")[1]
    features, splits = load_features(args.backbone, "train"), holdout(len(y))
    name = "_".join(filter(None, ["coco", args.backbone, args.head, args.loss, args.tag]))
    for seed in args.seeds:
        start = time.time()
        head, best = train(args, features, y, splits, seed)
        result = {"name": name, "seed": seed, "epoch": best["epoch"], "args": vars(args)}
        result["val"] = coco_metrics(y[splits["val"]], best["prob"])
        folder = RUNS / name / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], folder / "head.pt")
        np.save(folder / "val_prob.npy", best["prob"])
        if args.test:
            y_test = load_labels("val")[1]
            test = load_features(args.backbone, "val")
            prob = predict_proba(head, test, np.arange(len(y_test)), device())
            np.save(folder / "test_prob.npy", prob)
            result["test"] = coco_metrics(y_test, prob)
        result["seconds"] = round(time.time() - start, 1)
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        shown = {k: round(100 * float(v), 2) for k, v in result["val"].items()}
        print(name, f"seed={seed} epoch={best['epoch']} {result['seconds']}s holdout", shown)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("extract")
    p.add_argument("backbone")
    p.add_argument("--parts", nargs="+", default=["train", "val"], choices=["train", "val"])
    p.add_argument("--limit", type=int)
    p = commands.add_parser("head")
    p.add_argument("backbone")
    p.add_argument("--head", default="query", choices=["linear", "query"])
    p.add_argument("--loss", default="bce")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--tag", default="")
    p.add_argument("--test", action="store_true", help="final evaluation only")
    args = parser.parse_args()
    if args.command == "extract":
        for part in args.parts:
            extract(args.backbone, part, args.limit)
    else:
        args.modality, args.random_queries = "image", True
        run_head(args)


if __name__ == "__main__":
    main()
