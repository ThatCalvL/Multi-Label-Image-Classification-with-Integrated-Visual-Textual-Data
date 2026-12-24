import open_clip
import pytest
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from mlic.backbones import BACKBONES, Backbone, pool_grid
from mlic.heads import HEADS
from mlic.losses import asymmetric, bce, focal

DIMS = {"image_pooled": 32, "image_tokens": 24, "text_pooled": 32, "text_tokens": 16}


def batch(n=4):
    return {
        k: torch.randn(n, 5, d) if k.endswith("tokens") else torch.randn(n, d)
        for k, d in DIMS.items()
    }


@pytest.mark.parametrize("name", HEADS)
@pytest.mark.parametrize("modality", ["image", "text", "both"])
def test_heads_shape_and_gradients(name, modality):
    head = HEADS[name](DIMS, 18, modality=modality, class_text=torch.randn(18, 32))
    out = head(batch())
    assert out.shape == (4, 18)
    out.sum().backward()


def test_single_modality_head_ignores_the_other():
    head = HEADS["query"](DIMS, 18, modality="image").eval()
    torch.nn.init.normal_(head.weight)
    a = batch()
    b = a | {k: torch.randn_like(v) for k, v in a.items() if k.startswith("text")}
    assert torch.equal(head(a), head(b))


def test_losses_reduce_to_bce():
    logits, y = torch.randn(8, 18), (torch.rand(8, 18) < 0.2).float()
    expected = F.binary_cross_entropy_with_logits(logits, y)
    assert torch.allclose(bce(logits, y), expected)
    assert torch.allclose(focal(logits, y, gamma=0), expected)
    assert torch.allclose(asymmetric(logits, y, gamma_neg=0, margin=0), expected, atol=1e-5)


def test_openai_weights_use_quickgelu():
    """OpenAI's CLIP was trained with QuickGELU; open_clip only warns on a mismatch."""
    for library, arch, weights, _ in BACKBONES.values():
        if library == "open_clip" and weights == "openai":
            assert open_clip.get_model_config(arch).get("quick_gelu")


def test_pool_grid_averages_to_the_requested_grid():
    tokens = torch.randn(2, 32 * 32, 5)
    assert pool_grid(tokens, 32) is tokens  # nothing to pool
    pooled = pool_grid(tokens, 16)
    assert pooled.shape == (2, 256, 5)
    first = tokens.reshape(2, 32, 32, 5)[:, :2, :2].mean((1, 2))
    assert torch.allclose(pooled[:, 0], first, atol=1e-6)
    assert pool_grid(tokens).shape == (2, 64, 5)  # the 18-class default is unchanged


@pytest.mark.parametrize("name", ["siglip2-so400m-512", "dinov3-l16"])
def test_backbone_accepts_any_size_and_grid(name, monkeypatch):
    """Weights are not needed to check shapes, so none are downloaded."""
    create = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda a, pretrained, **k: create(a, **k))
    backbone = Backbone(name, size=64, grid=2).eval()
    x = backbone.transform(Image.new("RGB", (50, 30)))[None]
    pooled, tokens = backbone.encode_image(x)
    assert x.shape == (1, 3, 64, 64)
    assert tokens.shape == (1, 4, pooled.shape[-1])
