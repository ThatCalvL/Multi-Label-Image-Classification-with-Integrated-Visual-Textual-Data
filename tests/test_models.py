import open_clip
import pytest
import torch
import torch.nn.functional as F

from mlic.backbones import BACKBONES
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
