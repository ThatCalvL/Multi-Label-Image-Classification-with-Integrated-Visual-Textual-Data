"""COCO-80 benchmark: the standard image-only multi-label protocol.

    python -m mlic.coco extract siglip2-so400m
    python -m mlic.coco head siglip2-so400m --seeds 0 1 2 --test

Train on train2014 and test on val2014 (40,504 images, 80 classes). Published work often
selects epochs on val2014 itself; here 5% of train2014 is held out for that instead. Images
are read straight from the official zip files in ``data/coco``.
"""

import argparse
import ctypes
import io
import json
import os
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mlic.backbones import GRID, Backbone, pool_grid
from mlic.extract import FEATURES, device, to_numpy
from mlic.metrics import evaluate
from mlic.train_head import RUNS, predict_proba, train

COCO = Path("data/coco")
HOLDOUT_SEED = 5329
VRAM_GB = 12.5
READERS = ThreadPoolExecutor(8)


def prepare_gpu() -> str:
    """Pick the device, cap its memory and keep the PC awake until this process ends.

    Past the card's free memory, Windows silently spills into system RAM and speed collapses.
    The cap turns that into an ordinary out-of-memory error.
    """
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_GB * 2**30 / total))
        torch.backends.cuda.matmul.allow_tf32 = True
    if os.name == "nt":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    return device()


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


def feature_folder(name: str, size: int | None = None, grid: int = GRID) -> Path:
    """One folder per setting, so that no extraction overwrites another."""
    parts = [f"{size}px" if size else "", f"g{grid}" if grid != GRID else ""]
    return FEATURES / "_".join(filter(None, ["coco", name, *parts]))


def encode(backbone: Backbone, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Features in half precision. DINOv3 overflows float16, so timm encoders use bfloat16."""
    if backbone.library == "open_clip":
        return backbone.half().encode_image(x.half())
    with torch.autocast(x.device.type, torch.bfloat16):
        return backbone.encode_image(x)


@torch.inference_mode()
def extract(args, part: str, batch_size: int = 32) -> None:
    """``--probe`` keeps the holdout and that many training images; ``--limit`` is for trials."""
    dev = prepare_gpu()
    names, folder = load_labels(part)[0], part
    if args.probe and part == "train":
        rows, folder = probe_rows(len(names), args.probe), f"probe{args.probe}"
        names = [names[r] for r in rows]
    if args.limit:
        names, folder = names[: args.limit], f"{folder}-{args.limit}"
    backbone = Backbone(args.backbone, args.size, args.grid).to(dev).eval()
    out = feature_folder(args.backbone, args.size, args.grid) / folder
    out.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(ZipImages(part, names, backbone.transform), batch_size, num_workers=4)
    pooled, start = [], time.time()

    def tokens():
        done = 0
        for x in loader:
            p, t = encode(backbone, x.to(dev))
            assert torch.isfinite(t).all(), "this encoder overflows in half precision"
            pooled.append(to_numpy(p))
            done += len(x)
            if done % (batch_size * 100) == 0:
                rate = done / (time.time() - start)
                print(f"{part} {done}/{len(names)} {rate:.1f} img/s", flush=True)
            yield t

    write_features(out / "image_tokens.npy", len(names), tokens())
    np.save(out / "image_pooled.npy", np.concatenate(pooled))


def write_features(path: Path, n: int, batches: Iterable[torch.Tensor]) -> None:
    """Write batches to one .npy file of ``n`` rows as they come.

    Each batch goes to disk before the next. Through a memory map instead, Windows fills the
    RAM with rows still waiting to be written.
    """
    unfinished, done = path.with_suffix(".tmp"), 0
    with open(unfinished, "wb") as file:
        for batch in map(to_numpy, batches):
            if done == 0:
                shape = (n, *batch.shape[1:])
                header = {"descr": batch.dtype.str, "fortran_order": False, "shape": shape}
                np.lib.format.write_array_header_1_0(file, header)
            file.write(batch)
            file.flush()
            os.fsync(file.fileno())
            done += len(batch)
    assert done == n, f"{done} of {n} rows written"
    unfinished.replace(path)


class Features:
    """Rows of a feature file, read from disk on demand and pooled to a coarser grid if asked."""

    def __init__(self, path: Path, grid: int | None = None):
        self.path, self.grid = path, grid
        file = np.load(path, mmap_mode="r")
        self.shape, self.dtype, self.offset = file.shape, file.dtype, file.offset

    def __getitem__(self, index: torch.Tensor) -> torch.Tensor:
        rows = np.empty((len(index), *self.shape[1:]), self.dtype)

        def read(row, i):
            with open(self.path, "rb") as file:
                file.seek(self.offset + i * row.nbytes)
                assert file.readinto(row) == row.nbytes

        list(READERS.map(read, rows, index.tolist()))
        x = torch.from_numpy(rows)
        return x if self.grid is None else pool_grid(x.float(), self.grid)


def load_features(folder: Path, grid: int | None = None) -> dict:
    return {
        "image_pooled": Features(folder / "image_pooled.npy"),
        "image_tokens": Features(folder / "image_tokens.npy", grid),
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
        "mAP": float(evaluate(y, prob)["mAP"]),
        "CF1": float(2 * cp * cr / max(cp + cr, 1e-9)),
        "OF1": float(2 * hit.sum() / (pred.sum() + y.sum())),
    }


def holdout(n: int) -> dict[str, np.ndarray]:
    order = np.random.default_rng(HOLDOUT_SEED).permutation(n)
    return {"val": np.sort(order[: n // 20]), "train": np.sort(order[n // 20 :])}


def probe_rows(n: int, n_train: int) -> np.ndarray:
    """The whole holdout plus ``n_train`` training images, for comparing encoders cheaply."""
    order = np.random.default_rng(HOLDOUT_SEED).permutation(n)
    return np.sort(order[: n // 20 + n_train])


def split_rows(rows: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Positions within ``rows`` of the holdout images and of the training images."""
    held_out = np.isin(rows, holdout(n)["val"])
    return {"val": np.flatnonzero(held_out), "train": np.flatnonzero(~held_out)}


def load_sources(args, part: str) -> dict:
    """Features of the encoder and, with ``--second``, of another one beside it."""
    first = feature_folder(args.backbone, args.size, args.grid)
    features = load_features(first / part, args.pool)
    if args.second:
        name, size, grid = args.second.split(":")
        other = load_features(feature_folder(name, int(size), int(grid)) / part)
        features |= {k.replace("image", "second"): v for k, v in other.items()}
    return features


def run_name(args) -> str:
    """Every setting that differs from its default is part of the name."""
    parts = [feature_folder(args.backbone, args.size, args.grid).name]
    parts += [args.pool and f"pool{args.pool}", args.second and args.second.replace(":", "-")]
    parts += [args.probe and f"probe{args.probe}", args.head, args.loss]
    parts += [args.evidence and "evidence"]
    for key, default in (("width", 384), ("layers", 2), ("lr", 3e-4), ("epochs", 4)):
        value = getattr(args, key)
        parts.append(value != default and f"{key}{value}")
    return "_".join(filter(None, [*parts, args.tag]))


def run_head(args) -> None:
    y = load_labels("train")[1]
    rows = np.arange(len(y))
    if args.probe:
        rows = probe_rows(len(y), args.probe)
    part = f"probe{args.probe}" if args.probe else "train"
    features = load_sources(args, part)
    splits, y = split_rows(rows, len(y)), y[rows]
    name = run_name(args)
    for seed in args.seeds:
        start = time.time()
        head, best = train(args, features, y, splits, seed)
        result = {"name": name, "seed": seed, "epoch": best["epoch"], "args": vars(args)}
        result["val"] = coco_metrics(y[splits["val"]], best["prob"])
        run = RUNS / name / f"seed{seed}"
        run.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], run / "head.pt")
        np.save(run / "val_prob.npy", best["prob"])
        if args.test:
            y_test = load_labels("val")[1]
            test = load_sources(args, "val")
            prob = predict_proba(head, test, np.arange(len(y_test)), device())
            np.save(run / "test_prob.npy", prob)
            result["test"] = coco_metrics(y_test, prob)
        result["seconds"] = round(time.time() - start, 1)
        (run / "result.json").write_text(json.dumps(result, indent=2))
        shown = {k: round(100 * float(v), 2) for k, v in result["val"].items()}
        print(name, f"seed={seed} epoch={best['epoch']} {result['seconds']}s holdout", shown)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("backbone")
    common.add_argument("--size", type=int, help="input pixels; default is the encoder's")
    common.add_argument("--grid", type=int, default=GRID, help="patch grid of the features")
    common.add_argument("--probe", type=int, help="the holdout and this many training images")
    p = commands.add_parser("extract", parents=[common])
    p.add_argument("--parts", nargs="+", default=["train", "val"], choices=["train", "val"])
    p.add_argument("--limit", type=int)
    p = commands.add_parser("head", parents=[common])
    p.add_argument("--pool", type=int, help="pool the features to this grid first")
    p.add_argument("--second", help="another encoder's features beside it, as name:size:grid")
    p.add_argument("--head", default="query", choices=["linear", "query"])
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--evidence", action="store_true", help="also score every patch")
    p.add_argument("--loss", default="bce")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--tag", default="")
    p.add_argument("--test", action="store_true", help="final evaluation only")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.command == "extract":
        for part in args.parts:
            extract(args, part)
    else:
        args.modality = ("image", "second") if args.second else "image"
        args.random_queries = True
        if args.head == "query":
            names = ("width", "layers", "evidence")
            args.head_options = {k: getattr(args, k) for k in names}
        run_head(args)


if __name__ == "__main__":
    main()
