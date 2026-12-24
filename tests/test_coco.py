import numpy as np
import pytest
import torch

from mlic.coco import (
    COCO,
    Features,
    coco_metrics,
    encode,
    feature_folder,
    holdout,
    load_labels,
    parse_args,
    probe_rows,
    run_name,
    split_rows,
    write_features,
)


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


def test_feature_folders_never_collide():
    """A second resolution or grid must not overwrite the first one's features."""
    settings = [(None, 8), (None, 16), (512, 8), (512, 16), (640, 16)]
    folders = {feature_folder("siglip2-so400m", size, grid) for size, grid in settings}
    assert len(folders) == len(settings)
    assert feature_folder("siglip2-so400m", None, 8).name == "coco_siglip2-so400m"


def test_probe_keeps_the_whole_holdout_and_adds_only_training_rows():
    parts, rows = holdout(1000), probe_rows(1000, 100)
    assert set(parts["val"]) <= set(rows)
    assert len(set(rows) - set(parts["val"])) == 100 == len(rows) - len(parts["val"])
    # A smaller probe is a subset of a larger one, so results stay comparable.
    assert set(probe_rows(1000, 50)) < set(rows)


def test_probe_splits_point_at_the_same_images():
    rows = probe_rows(1000, 100)
    parts = split_rows(rows, 1000)
    assert set(rows[parts["val"]]) == set(holdout(1000)["val"])
    assert set(rows[parts["train"]]) <= set(holdout(1000)["train"])


def test_features_written_in_batches_read_back_by_row(tmp_path):
    tokens = np.random.default_rng(0).normal(size=(6, 16, 3)).astype(np.float16)
    path = tmp_path / "image_tokens.npy"
    write_features(path, len(tokens), (torch.from_numpy(tokens[i : i + 4]) for i in (0, 4)))
    assert np.array_equal(np.load(path), tokens)  # an ordinary .npy file
    index = torch.tensor([4, 1])
    full = Features(path)
    assert full.shape == (6, 16, 3)
    assert np.array_equal(full[index].numpy(), tokens[[4, 1]])
    pooled = Features(path, grid=2)[index]
    corner = tokens[4].reshape(4, 4, 3)[:2, :2].mean((0, 1))
    assert pooled.shape == (2, 4, 3) and np.allclose(pooled[0, 0], corner, atol=1e-2)
    path.unlink()  # Windows refuses this while a file is mapped, which is what filled the RAM


def test_an_unfinished_feature_file_is_not_left_behind(tmp_path):
    """A stopped extraction must not leave a file that looks complete."""
    with pytest.raises(AssertionError, match="4 of 6"):
        write_features(tmp_path / "x.npy", 6, iter([torch.zeros(4, 2)]))
    assert not (tmp_path / "x.npy").exists()


def test_run_names_tell_every_setting_apart():
    base = "head siglip2-so400m-512 --size 512 --grid 32 --probe 20000"
    extras = ["", "--pool 16", "--second dinov3-l16:512:32", "--evidence", "--width 768"]
    extras += [
        "--layers 4",
        "--loss asl",
        "--head linear",
        "--tag x",
        "--lr 1e-4",
        "--epochs 9",
    ]
    names = {run_name(parse_args([*base.split(), *extra.split()])) for extra in extras}
    assert len(names) == len(extras)
    baseline = parse_args(["head", "siglip2-so400m"])
    assert run_name(baseline) == "coco_siglip2-so400m_query_bce"  # as already on disk


class Loud(torch.nn.Module):
    """An encoder like DINOv3, with activations too large for float16 (65,504 at most)."""

    library = "timm"

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 4)
        torch.nn.init.constant_(self.layer.weight, 1e5)

    def encode_image(self, x):
        out = self.layer(x)
        return out[:, 0] / 1e5, out / 1e5


def test_encoders_with_large_activations_do_not_overflow():
    x = torch.ones(2, 3, 4)
    assert not torch.isfinite(Loud().half().encode_image(x.half())[1]).all()
    tokens = encode(Loud(), x)[1]
    assert torch.allclose(tokens.float(), torch.full((2, 3, 4), 4.0), rtol=0.01)
