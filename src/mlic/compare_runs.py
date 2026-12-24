"""Is one COCO run really better than another? A paired bootstrap over the holdout images.

    python -m mlic.compare_runs BASE OTHER [OTHER ...]

Each name is a folder under ``artifacts/runs``, such as ``RUN`` (its first seed) or
``RUN/seed1``. Prints every run's holdout mAP with a 95% interval, and its difference from
BASE with the interval of that difference. An interval that includes 0 is no evidence of a
difference.
"""

import argparse

import numpy as np

from mlic.coco import holdout, load_labels
from mlic.train_head import RUNS


def average_precision(y: np.ndarray, prob: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AP of every class, one row per row of ``weights``: image i counts ``weights[j, i]`` times.

    A class with no image left gets NaN.
    """
    order = np.argsort(-prob, axis=0, kind="stable")
    labels = np.take_along_axis(y, order, 0)
    rows = []
    for weight in weights:
        counts = weight[order]
        hits = labels * counts
        found = hits.cumsum(0)
        precision = found / np.maximum(counts.cumsum(0), 1)
        with np.errstate(invalid="ignore"):
            rows.append((hits * precision).sum(0) / found[-1])
    return np.array(rows)


def bootstrap(y: np.ndarray, probs: list[np.ndarray], draws: int = 300) -> np.ndarray:
    """mAP in % of every run, on the holdout (first row) and on ``draws`` resamples of it."""
    rng, n = np.random.default_rng(0), len(y)
    weights = [np.ones(n)]
    weights += [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    y = y.astype(np.float64)
    return np.stack(
        [100 * np.nanmean(average_precision(y, p, weights), 1) for p in probs], axis=1
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "runs", nargs="+", help="run folders; the others are compared with the first"
    )
    runs = parser.parse_args().runs
    y = load_labels("train")[1]
    y = y[holdout(len(y))["val"]]
    scores = bootstrap(y, [np.load(min((RUNS / r).rglob("val_prob.npy"))) for r in runs])
    for run, own, difference in zip(runs, scores.T, (scores - scores[:, :1]).T, strict=True):
        low, high = np.percentile(own[1:], [2.5, 97.5])
        line = f"{own[0]:6.2f} [{low:.2f}, {high:.2f}]  {run}"
        if run != runs[0]:
            low, high = np.percentile(difference[1:], [2.5, 97.5])
            line += f"  vs base {difference[0]:+.2f} [{low:+.2f}, {high:+.2f}]"
        print(line)


if __name__ == "__main__":
    main()
