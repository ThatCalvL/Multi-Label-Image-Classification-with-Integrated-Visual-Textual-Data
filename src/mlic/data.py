"""Dataset parsing and the fixed train/val/test protocol."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_ROOT = Path("data/COMP5329S1A2Dataset")
# Label 12 does not exist in the competition. Order here is the column order everywhere.
CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19]
# The competition only gives integer ids; names were inferred from captions of
# single-label images and match the first COCO categories.
CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse",
]  # fmt: skip
SPLIT_SEED = 5329


def _clean_caption(raw: str) -> str:
    """Strip the enclosing quotes and the stray '/' that ends four training rows."""
    raw = raw.strip()
    if raw.startswith('"'):
        raw = raw[1:]
        raw = raw.removesuffix("/").removesuffix('"').removesuffix("/")
    return " ".join(raw.split())


def read_csv(path: Path) -> pd.DataFrame:
    """Parse a competition CSV.

    Captions contain unescaped quotes and line breaks, so ``pandas.read_csv`` cannot read
    the file, and the regex workaround in the legacy notebooks merges rows that end in
    ``/"``. Every record starts with an image name and the caption is always the last field,
    so splitting on those two facts is exact.
    """
    header, body = path.read_text().split("\n", 1)
    columns = header.split(",")
    records = re.split(r"\n(?=\d+\.jpg,)", body.strip())
    rows = [record.split(",", len(columns) - 1) for record in records]
    df = pd.DataFrame(rows, columns=columns)
    df["Caption"] = df["Caption"].map(_clean_caption)
    return df


def encode_labels(labels: pd.Series) -> np.ndarray:
    column = {str(c): i for i, c in enumerate(CLASS_IDS)}
    y = np.zeros((len(labels), len(CLASS_IDS)), dtype=np.float32)
    for row, text in enumerate(labels):
        y[row, [column[t] for t in text.split()]] = 1
    return y


def decode_labels(pred: np.ndarray) -> list[str]:
    return [" ".join(str(CLASS_IDS[i]) for i in np.flatnonzero(row)) for row in pred]


def make_splits(y: np.ndarray) -> dict[str, np.ndarray]:
    """80/10/10 split, stratified on each image's rarest label."""
    counts = y.sum(0)
    rarest = np.where(y > 0, counts, np.inf).argmin(1)
    index = np.arange(len(y))
    train, rest = train_test_split(
        index, test_size=0.2, random_state=SPLIT_SEED, stratify=rarest
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=SPLIT_SEED, stratify=rarest[rest]
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
