"""Pretrained encoders behind one interface.

Every encoder returns pooled embeddings plus token sequences, so the same heads run on any
of them. Patch tokens are average-pooled to at most an 8x8 grid.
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
}


def pool_grid(tokens: torch.Tensor) -> torch.Tensor:
    b, n, d = tokens.shape
    side = int(n**0.5)
    if side <= GRID:
        return tokens
    grid = tokens.transpose(1, 2).reshape(b, d, side, side)
    # adaptive_avg_pool2d on MPS needs the side to be a multiple of GRID.
    if side % GRID:
        grid = F.interpolate(grid.float(), (2 * GRID, 2 * GRID), mode="bilinear").to(grid)
    return F.adaptive_avg_pool2d(grid, GRID).flatten(2).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        library, arch, weights, squash = BACKBONES[name]
        self.library = library
        if library == "timm":
            self.model = timm.create_model(arch, pretrained=True, num_classes=0)
            cfg = timm.data.resolve_model_data_config(self.model)
            size, mean, std = cfg["input_size"][-1], cfg["mean"], cfg["std"]
            self.tokenizer = None
        else:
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
            return out[:, 0], pool_grid(patches)
        if self.is_siglip:
            trunk = self.model.visual.trunk
            tokens = trunk.forward_features(x)
            return trunk.forward_head(tokens), pool_grid(tokens)
        self.model.visual.output_tokens = True
        pooled, tokens = self.model.visual(x)
        return pooled, pool_grid(tokens)

    def encode_text(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pooled and per-token caption features. CLIP exposes only the pooled one."""
        if not self.is_siglip:
            pooled = self.model.encode_text(ids)
            return pooled, pooled[:, None]
        self.model.text.output_tokens = True
        pooled, tokens = self.model.text(ids)
        return pooled, tokens[:, :TEXT_TOKENS]
