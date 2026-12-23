"""Classification heads on top of (frozen or fine-tuned) encoder features.

A batch of features is a dict with ``image_pooled`` [B,D], ``image_tokens`` [B,N,D'] and,
for encoders with a text tower, ``text_pooled`` and ``text_tokens``.
"""

import torch
import torch.nn.functional as F
from torch import nn

MODALITIES = {"image": ("image",), "text": ("text",), "both": ("image", "text")}


class LegacyHead(nn.Module):
    """The 2024 submission: average the two CLIP embeddings, then one linear layer."""

    def __init__(self, dims: dict, n_classes: int, modality: str = "both", **_):
        super().__init__()
        self.sources = MODALITIES[modality]
        self.fc = nn.Linear(dims["image_pooled"], n_classes)

    def forward(self, f: dict) -> torch.Tensor:
        return self.fc(sum(f[f"{s}_pooled"] for s in self.sources) / len(self.sources))


class LinearHead(nn.Module):
    """Linear probe on normalised, concatenated pooled embeddings."""

    def __init__(self, dims: dict, n_classes: int, modality: str = "both", **_):
        super().__init__()
        self.sources = MODALITIES[modality]
        self.norms = nn.ModuleDict({s: nn.LayerNorm(dims[f"{s}_pooled"]) for s in self.sources})
        self.fc = nn.Linear(sum(dims[f"{s}_pooled"] for s in self.sources), n_classes)

    def forward(self, f: dict) -> torch.Tensor:
        return self.fc(torch.cat([self.norms[s](f[f"{s}_pooled"]) for s in self.sources], -1))


class LabelQueryHead(nn.Module):
    """One query per label cross-attends to image patches and caption tokens.

    Follows Query2Label / ML-Decoder, with caption tokens added to the image patches in the
    decoder memory. Queries start at random, or from the text tower's embedding of each class
    name if ``class_text`` is given; the random start scored higher on validation.
    """

    def __init__(
        self,
        dims: dict,
        n_classes: int,
        modality: str = "both",
        class_text: torch.Tensor | None = None,
        width: int = 384,
        layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.sources = MODALITIES[modality]
        keys = [f"{s}_{kind}" for s in self.sources for kind in ("tokens", "pooled")]
        self.project = nn.ModuleDict(
            {k: nn.Sequential(nn.LayerNorm(dims[k]), nn.Linear(dims[k], width)) for k in keys}
        )
        self.kind = nn.ParameterDict({k: nn.Parameter(torch.zeros(width)) for k in keys})
        if class_text is None:
            queries = torch.randn(n_classes, width) * 0.02
        else:
            # A fixed random projection keeps the similarity structure between class names.
            gen = torch.Generator().manual_seed(0)
            basis = torch.randn(class_text.shape[1], width, generator=gen) / width**0.5
            queries = F.normalize(class_text.float().cpu(), dim=-1) @ basis
        self.queries = nn.Parameter(queries)
        layer = nn.TransformerDecoderLayer(
            width, 8, 4 * width, dropout, "gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, layers, nn.LayerNorm(width))
        self.dropout = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.zeros(n_classes, width))
        self.bias = nn.Parameter(torch.full((n_classes,), -2.0))

    def forward(self, f: dict) -> torch.Tensor:
        memory = []
        for key, project in self.project.items():
            x = f[key] if f[key].ndim == 3 else f[key][:, None]
            memory.append(project(x) + self.kind[key])
        memory = self.dropout(torch.cat(memory, 1))
        h = self.decoder(self.queries.expand(len(memory), -1, -1), memory)
        return (self.dropout(h) * self.weight).sum(-1) + self.bias


HEADS = {"legacy": LegacyHead, "linear": LinearHead, "query": LabelQueryHead}
