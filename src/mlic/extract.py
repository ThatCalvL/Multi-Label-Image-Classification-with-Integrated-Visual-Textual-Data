"""Cache frozen backbone features to disk so that heads train in seconds.

python -m mlic.extract siglip2-b16
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mlic.backbones import Backbone
from mlic.data import CLASS_NAMES, DATA_ROOT, read_csv

FEATURES = Path("artifacts/features")
PROMPT = "This is a photo of a {}."


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Images(Dataset):
    def __init__(self, names, transform):
        self.names, self.transform = list(names), transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(DATA_ROOT / "data" / self.names[i]) as image:
            return self.transform(image.convert("RGB"))


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.float().cpu().numpy().astype(np.float16)


@torch.inference_mode()
def extract(name: str, split: str, batch_size: int, limit: int | None) -> None:
    dev = device()
    df = read_csv(DATA_ROOT / f"{split}.csv")[:limit]
    backbone = Backbone(name).to(dev).half().eval()
    out = FEATURES / name / (split if limit is None else f"{split}-{limit}")
    out.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(Images(df.ImageID, backbone.transform), batch_size, num_workers=4)
    pooled, tokens, done, start = [], None, 0, time.time()
    for x in loader:
        p, t = backbone.encode_image(x.to(dev).half())
        if tokens is None:
            shape = (len(df), *t.shape[1:])
            tokens = np.lib.format.open_memmap(
                out / "image_tokens.npy", "w+", np.float16, shape
            )
        pooled.append(to_numpy(p))
        tokens[done : done + len(x)] = to_numpy(t)
        done += len(x)
        if done % (batch_size * 50) == 0:
            print(f"{done}/{len(df)} {done / (time.time() - start):.1f} img/s", flush=True)
    tokens.flush()
    np.save(out / "image_pooled.npy", np.concatenate(pooled))

    if backbone.tokenizer is not None:
        parts = [
            backbone.encode_text(backbone.tokenizer(chunk).to(dev))
            for chunk in np.array_split(df.Caption.to_numpy(object), max(1, len(df) // 128))
            for chunk in [list(chunk)]
        ]
        np.save(out / "text_pooled.npy", np.concatenate([to_numpy(p) for p, _ in parts]))
        np.save(out / "text_tokens.npy", np.concatenate([to_numpy(t) for _, t in parts]))
        prompts = backbone.tokenizer([PROMPT.format(c) for c in CLASS_NAMES]).to(dev)
        np.save(out / "class_text.npy", to_numpy(backbone.encode_text(prompts)[0]))
    print(f"{name}/{split}: {len(df)} images in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backbone")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    extract(args.backbone, args.split, args.batch_size, args.limit)
