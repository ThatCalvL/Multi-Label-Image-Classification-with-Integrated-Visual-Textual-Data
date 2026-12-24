"""Pretrained encoders behind one interface.

Every encoder returns pooled embeddings plus token sequences, so the same heads run on any
of them. Patch tokens are average-pooled to at most a ``grid`` x ``grid`` map, 8x8 by default.
"""

import open_clip
import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms as T

GRID = 8
TEXT_TOKENS = 32

# name -> (library, architecture, weights, squash the image instead of centre-cropping it)
BACKBONES = {
    "clip-b32": ("open_clip", "ViT-B-32-quickgelu", "openai", False),
    "siglip2-b16": ("open_clip", "ViT-B-16-SigLIP2-256", "webli", True),
    "siglip2-so400m": ("open_clip", "ViT-SO400M-16-SigLIP2-256", "webli", True),
    "dinov3-b16": ("timm", "vit_base_patch16_dinov3.lvd1689m", None, True),
    # Image towers only, used at higher resolution on COCO-80.
    "siglip2-so400m-512": ("timm", "vit_so400m_patch16_siglip_512.v2_webli", None, True),
    "tipsv2-so400m": ("timm", "vit_so400m_patch14_reg1_tipsv2.webli", None, True),
    "pe-core-l14": ("timm", "vit_pe_core_large_patch14_336.fb", None, True),
    "dinov3-l16": ("timm", "vit_large_patch16_dinov3.lvd1689m", None, True),
    "dinov3-h16": ("timm", "vit_huge_plus_patch16_dinov3.lvd1689m", None, True),
}


def pool_grid(tokens: torch.Tensor, size: int = GRID) -> torch.Tensor:
    b, n, d = tokens.shape
    side = int(n**0.5)
    if side <= size:
        return tokens
    grid = tokens.transpose(1, 2).reshape(b, d, side, side)
    # adaptive_avg_pool2d on MPS needs the side to be a multiple of the output size.
    if side % size:
        grid = F.interpolate(grid.float(), (2 * size, 2 * size), mode="bilinear").to(grid)
    return F.adaptive_avg_pool2d(grid, size).flatten(2).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, name: str, size: int | None = None, grid: int = GRID):
        """``size`` overrides the input resolution of the timm encoders."""
        super().__init__()
        self.grid = grid
        library, arch, weights, squash = BACKBONES[name]
        self.library = library
        if library == "timm":
            resize = {"img_size": size} if size else {}
            self.model = timm.create_model(arch, pretrained=True, num_classes=0, **resize)
            cfg = timm.data.resolve_model_data_config(self.model)
            size, mean, std = size or cfg["input_size"][-1], cfg["mean"], cfg["std"]
            self.tokenizer = None
        else:
            assert size is None, "open_clip encoders run at their own resolution"
            self.model = open_clip.create_model(arch, pretrained=weights)
            size = self.model.visual.image_size
            size = size[0] if isinstance(size, tuple) else size
            mean, std = self.model.visual.image_mean, self.model.visual.image_std
            self.tokenizer = open_clip.get_tokenizer(arch)
        self.is_siglip = "SigLIP" in arch
        bicubic = T.InterpolationMode.BICUBIC
        resize = (
            [T.Resize((size, size), bicubic)]
            if squash
            else [T.Resize(size, bicubic), T.CenterCrop(size)]
        )
        normalise = [T.ToTensor(), T.Normalize(mean, std)]
        self.transform = T.Compose(resize + normalise)
        self.train_transform = T.Compose(
            [
                T.RandomResizedCrop(size, (0.6, 1.0), (0.75, 1.33), interpolation=bicubic),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.2, 0.2, 0.2),
                *normalise,
            ]
        )

    def encode_image(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.library == "timm":
            out = self.model.forward_features(x)
            patches = out[:, self.model.num_prefix_tokens :]
            attention_pooled = getattr(self.model, "attn_pool", None) is not None
            pooled = self.model.forward_head(out) if attention_pooled else out[:, 0]
            return pooled, pool_grid(patches, self.grid)
        if self.is_siglip:
            trunk = self.model.visual.trunk
            tokens = trunk.forward_features(x)
            return trunk.forward_head(tokens), pool_grid(tokens, self.grid)
        self.model.visual.output_tokens = True
        pooled, tokens = self.model.visual(x)
        return pooled, pool_grid(tokens, self.grid)

    def encode_text(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pooled and per-token caption features. CLIP exposes only the pooled one."""
        if not self.is_siglip:
            pooled = self.model.encode_text(ids)
            return pooled, pooled[:, None]
        self.model.text.output_tokens = True
        pooled, tokens = self.model.text(ids)
        return pooled, tokens[:, :TEXT_TOKENS]
