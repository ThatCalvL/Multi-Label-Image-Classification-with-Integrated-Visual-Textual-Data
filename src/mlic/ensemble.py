"""Average the probabilities of finished runs.

python -m mlic.ensemble final run_a/seed0 run_b/seed0 --test
"""

import argparse
import json

import numpy as np

from mlic.data import DATA_ROOT, encode_labels, make_splits, read_csv
from mlic.metrics import evaluate, tune_threshold
from mlic.train_head import RUNS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--test", action="store_true", help="final evaluation only")
    args = parser.parse_args()
    y = encode_labels(read_csv(DATA_ROOT / "train.csv").Labels)
    splits = make_splits(y)
    result = {"name": f"ensemble_{args.name}", "seed": 0, "args": vars(args)}
    out = RUNS / result["name"] / "seed0"
    out.mkdir(parents=True, exist_ok=True)
    for part in ["val"] + ["test"] * args.test:
        prob = np.mean([np.load(RUNS / r / f"{part}_prob.npy") for r in args.runs], axis=0)
        np.save(out / f"{part}_prob.npy", prob)
        if part == "val":
            result["threshold"] = tune_threshold(y[splits[part]], prob)
        result[part] = evaluate(y[splits[part]], prob, result["threshold"])
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(result["name"], {k: round(v, 4) for k, v in result[part].items()})


if __name__ == "__main__":
    main()
