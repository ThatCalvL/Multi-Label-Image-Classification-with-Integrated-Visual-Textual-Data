import numpy as np

from mlic.metrics import evaluate, predict, tune_threshold


def test_predict_never_returns_empty_rows():
    pred = predict(np.array([[0.1, 0.2], [0.9, 0.8]]), 0.5)
    assert pred.tolist() == [[False, True], [True, True]]


def test_perfect_scores():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    assert all(np.isclose(v, 1) for v in evaluate(y, y * 0.9).values())


def test_threshold_recovers_separating_value():
    y = np.array([[1, 1], [1, 0], [0, 1]])
    prob = np.where(y == 1, 0.3, 0.1)
    assert 0.1 <= tune_threshold(y, prob) < 0.3
