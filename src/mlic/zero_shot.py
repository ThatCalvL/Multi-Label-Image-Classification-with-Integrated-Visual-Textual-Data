"""Zero-shot reference: cosine similarity to class prompts, no training.

    python -m mlic.zero_shot siglip2-b16 clip-b32

Per-class score offsets and the threshold are fitted on validation data, because raw
cosine similarities are not calibrated across classes. mAP is unaffected by either.
"""

import argparse
import json

import numpy as np

from mlic.data import DATA_ROOT, encode_labels, make_splits, read_csv
from mlic.extract import FEATURES
from mlic.metrics import evaluate, tune_threshold
from mlic.train_head import RUNS


def normalise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backbones", nargs="+")
    parser.add_argument("--test", action="store_true", help="final evaluation only")
    args = parser.parse_args()
    y = encode_labels(read_csv(DATA_ROOT / "train.csv").Labels)
    splits = make_splits(y)
    val = splits["val"]
    for backbone in args.backbones:
        folder = FEATURES / backbone / "train"
        image = normalise(np.load(folder / "image_pooled.npy"))
        score = image @ normalise(np.load(folder / "class_text.npy")).T
        # Offset: the score quantile matching each class's validation prevalence.
        offset = [np.quantile(score[val, c], 1 - y[val, c].mean()) for c in range(y.shape[1])]
        prob = 1 / (1 + np.exp(-(score - np.array(offset)) / score[val].std()))
        threshold = tune_threshold(y[val], prob[val])
        name = f"{backbone}_zeroshot_image"
        result = {"name": name, "seed": 0, "threshold": threshold}
        for part in ["val"] + ["test"] * args.test:
            result[part] = evaluate(y[splits[part]], prob[splits[part]], threshold)
        out = RUNS / name / "seed0"
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(name, {k: round(v, 4) for k, v in result["val"].items()})


if __name__ == "__main__":
    main()
