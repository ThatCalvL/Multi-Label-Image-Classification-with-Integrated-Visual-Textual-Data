"""Multi-label metrics and decision rules."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def predict(prob: np.ndarray, thresholds: np.ndarray | float = 0.5) -> np.ndarray:
    """Threshold probabilities; every image has a label, so the argmax is always kept."""
    pred = prob > thresholds
    pred[np.arange(len(prob)), (prob - thresholds).argmax(1)] = True
    return pred


def evaluate(y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray | float = 0.5) -> dict:
    pred = predict(prob, thresholds)
    return {
        "f1_samples": f1_score(y, pred, average="samples", zero_division=0),
        "f1_micro": f1_score(y, pred, average="micro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "mAP": average_precision_score(y, prob, average="macro"),
    }


def tune_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """One global threshold maximising per-image F1. Call on validation data only."""
    grid = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y, predict(prob, t), average="samples", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])
