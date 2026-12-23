import numpy as np
import pytest

from mlic.coco import COCO, coco_metrics, holdout, load_labels


def test_metrics_match_hand_calculation():
    y = np.array([[1, 0], [1, 1], [0, 1]], dtype=np.float32)
    prob = np.array([[0.9, 0.6], [0.8, 0.7], [0.1, 0.2]])
    # class 0: P=1, R=1. class 1: P=1/2, R=1/2. Overall: 3 hits, 4 predicted, 4 true.
    scores = coco_metrics(y, prob)
    assert scores["CF1"] == pytest.approx(0.75)
    assert scores["OF1"] == pytest.approx(0.75)


def test_holdout_is_disjoint_and_complete():
    parts = holdout(1000)
    assert len(parts["val"]) == 50
    assert sorted(np.concatenate(list(parts.values()))) == list(range(1000))


@pytest.mark.skipif(
    not (COCO / "annotations_trainval2014.zip").exists(), reason="COCO not downloaded"
)
def test_val2014_has_the_published_size():
    names, y = load_labels("val")
    assert y.shape == (40504, 80) and len(set(names)) == 40504
    assert (y.sum(1) > 0).sum() == 40137
