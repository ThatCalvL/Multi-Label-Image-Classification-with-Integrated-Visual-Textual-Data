"""Losses on raw logits. (The legacy focal loss was fed probabilities by mistake.)"""

import torch
import torch.nn.functional as F


def bce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, y)


def focal(logits: torch.Tensor, y: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_true = torch.exp(-loss)
    return ((1 - p_true) ** gamma * loss).mean()


def asymmetric(
    logits: torch.Tensor, y: torch.Tensor, gamma_neg: float = 2.0, margin: float = 0.05
) -> torch.Tensor:
    """ASL (Ridnik et al., 2021) with gamma_pos = 0: down-weights easy negatives only."""
    p = torch.sigmoid(logits)
    p_neg = (p - margin).clamp(min=0)
    positive = y * F.logsigmoid(logits)
    negative = (1 - y) * p_neg.detach() ** gamma_neg * torch.log((1 - p_neg).clamp(min=1e-6))
    return -(positive + negative).mean()


LOSSES = {"bce": bce, "focal": focal, "asl": asymmetric}
