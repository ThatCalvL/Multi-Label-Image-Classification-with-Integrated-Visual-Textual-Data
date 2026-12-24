from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import numpy as np
import pytest
import timm
import torch
from PIL import Image
from torchvision import transforms as T

from mlic.backbones import Backbone
from mlic.coco import holdout
from mlic.coco_finetune import augmentation, build, claim_test_set, datasets, fit, parse_args
from mlic.heads import LabelQueryHead

ARGS = SimpleNamespace(
    epochs=4, accumulate=1, weight_decay=0.05, ema=0.9, loss="bce", seed=0, max_steps=None
)


def test_training_images_exclude_the_holdout_and_keep_their_labels():
    names = [f"{i}.jpg" for i in range(1000)]
    y = np.random.default_rng(0).integers(0, 2, (1000, 80)).astype(np.float32)
    train, val = datasets(names, y, "train transform", "plain transform")
    held_out = holdout(1000)["val"]
    assert val.names == [names[i] for i in held_out]
    assert not set(train.names) & set(val.names)
    assert len(train) + len(val) == 1000
    assert (train.transform, val.transform) == ("train transform", "plain transform")
    for part in (train, val):
        rows = [int(name.removesuffix(".jpg")) for name in part.names]
        assert np.array_equal(np.asarray(part.y), y[rows])


def test_starting_workers_leaves_the_labels_where_they_are():
    """Sending a tensor to a worker moves it, and NumPy views of it then read freed memory."""
    _, val = datasets([f"{i}.jpg" for i in range(1000)], np.ones((1000, 80), np.float32), 0, 0)
    address = np.asarray(val.y).ctypes.data
    ForkingPickler.dumps(val)
    assert np.asarray(val.y).ctypes.data == address


class Toy:
    """A linear model on fixed random data, so that runs can be compared exactly."""

    def __init__(self, batch=8):
        torch.manual_seed(1)
        self.model = torch.nn.Linear(6, 3)
        x = torch.randn(64, 6)
        self.x, self.y = x, (x @ torch.randn(6, 3) > 0).float()
        self.loader = list(zip(x.split(batch), self.y.split(batch), strict=True))
        self.evaluations = 0

    def run(self, folder, crash_at=None, **changes):
        def predict(model):
            self.evaluations += 1
            if self.evaluations == crash_at:
                raise KeyboardInterrupt
            return torch.sigmoid(model(self.x)).detach().numpy()

        groups = [{"params": list(self.model.parameters()), "lr": 0.05}]
        args = SimpleNamespace(**(vars(ARGS) | changes))
        return fit(self.model, groups, self.loader, self.y.numpy(), predict, folder, args)


def weights(toy):
    return torch.cat([p.detach().flatten() for p in toy.model.parameters()])


def test_an_interrupted_run_resumes_to_the_same_result(tmp_path):
    whole, broken, resumed = Toy(), Toy(), Toy()
    expected = whole.run(tmp_path / "whole")
    with pytest.raises(KeyboardInterrupt):
        broken.run(tmp_path / "broken", crash_at=3)
    result = resumed.run(tmp_path / "broken")
    assert resumed.evaluations == 2  # epochs 1 and 2 are not repeated
    assert torch.equal(weights(resumed), weights(whole))
    assert result == expected


def test_a_run_does_not_resume_with_other_settings(tmp_path):
    Toy().run(tmp_path, epochs=1)
    with pytest.raises(SystemExit, match="ema"):
        Toy().run(tmp_path, epochs=1, ema=0.5)


def test_accumulating_small_batches_matches_one_large_batch(tmp_path):
    large, small = Toy(batch=16), Toy(batch=4)
    large.run(tmp_path / "large")
    small.run(tmp_path / "small", accumulate=4)
    assert torch.allclose(weights(large), weights(small), atol=1e-5)


def test_the_saved_model_is_the_averaged_one(tmp_path):
    toy = Toy()
    toy.run(tmp_path, epochs=1)
    saved = torch.load(tmp_path / "model.pt")
    raw = dict(toy.model.named_parameters())
    assert saved.keys() == raw.keys()
    assert not any(torch.equal(saved[k], raw[k].detach()) for k in raw)


def test_val2014_can_be_scored_only_once(tmp_path):
    claim_test_set(tmp_path).write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        claim_test_set(tmp_path)


def test_augmentation_sets_the_smallest_crop_and_adds_randaugment_on_request(monkeypatch):
    create = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda a, pretrained, **k: create(a, **k))
    with torch.device("meta"):
        backbone = Backbone("dinov3-l16", size=64)
    default = augmentation(backbone, crop=0.6, randaugment=False)
    assert [type(s) for s in default.transforms] == [
        type(s) for s in backbone.train_transform.transforms
    ]
    whole = augmentation(backbone, crop=1.0, randaugment=True)
    assert any(isinstance(s, T.RandAugment) for s in whole.transforms)
    # A left-to-right ramp keeps nearly its full range when nothing is cropped away.
    ramp = Image.fromarray(np.tile(np.linspace(0, 255, 80, dtype=np.uint8), (60, 1))).convert(
        "RGB"
    )
    crop = augmentation(backbone, crop=1.0, randaugment=False).transforms[0](ramp)
    assert crop.size == (64, 64)
    assert np.ptp(np.asarray(crop)) > 240


def test_the_head_fits_a_frozen_run_with_the_same_options(monkeypatch):
    """Fine-tuning starts from a head trained by ``mlic.coco head`` with the same settings."""
    create = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda a, pretrained, **k: create(a, **k))
    command = "train dinov3-l16 --name x --size 64 --grid 4 --width 64 --layers 1 --evidence"
    with torch.device("meta"):
        model = build(parse_args(command.split()))
    dims = {"image_tokens": 1024, "image_pooled": 1024}
    frozen = LabelQueryHead(dims, 80, "image", width=64, layers=1, evidence=True)
    shapes = {k: v.shape for k, v in frozen.state_dict().items()}
    assert {k: v.shape for k, v in model.head.state_dict().items()} == shapes
