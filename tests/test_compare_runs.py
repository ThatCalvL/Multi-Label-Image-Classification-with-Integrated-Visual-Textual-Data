import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from mlic.compare_runs import average_precision, bootstrap

RNG = np.random.default_rng(0)
Y = (RNG.random((200, 5)) < 0.2).astype(np.float32)
PROB = RNG.random((200, 5))


def test_weighting_an_image_equals_repeating_it():
    weight = RNG.integers(0, 4, len(Y))
    repeated = np.repeat(np.arange(len(Y)), weight)
    expected = average_precision_score(Y[repeated], PROB[repeated], average=None)
    assert average_precision(Y, PROB, [weight])[0] == pytest.approx(expected)


def test_a_class_missing_from_a_resample_is_left_out():  # toaster has 5 holdout images
    weight = 1 - Y[:, 0]
    ap = average_precision(Y, PROB, [weight])[0]
    assert np.isnan(ap[0]) and np.isfinite(ap[1:]).all()


def test_runs_are_compared_on_the_same_resamples():
    scores = bootstrap(Y, [PROB, PROB.copy()], draws=20)
    assert scores.shape == (21, 2)  # the first row is the holdout itself
    assert (scores[:, 0] == scores[:, 1]).all()
    assert len(np.unique(scores[:, 0])) > 15
