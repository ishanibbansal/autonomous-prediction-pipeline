"""Winner-takes-all trajectory loss.

ADE is the mean of the 30 Euclidean distances. The detached argmin selects one
mode per example; an exact tie keeps the lowest mode index. Only that winner
receives Smooth L1. Classification is mean cross-entropy on the raw logits.
Scores are not turned into probabilities before the loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ml.constants import DEFAULT_CLS_WEIGHT, NUM_MODES, SMOOTH_L1_BETA


@dataclass
class LossOutput:
    total: torch.Tensor
    regression: torch.Tensor
    classification: torch.Tensor
    winners: torch.Tensor
    win_counts: torch.Tensor


def mode_ade(trajectories: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Euclidean distance per mode. ``trajectories`` is [B, K, T, 2]."""

    delta = trajectories - target[:, None, :, :]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    return distance.mean(dim=-1)


def wta_loss(
    trajectories: torch.Tensor,
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    cls_weight: float = DEFAULT_CLS_WEIGHT,
    beta: float = SMOOTH_L1_BETA,
) -> LossOutput:
    if trajectories.ndim != 4 or target.ndim != 3:
        raise ValueError("expected trajectories [B, K, T, 2] and target [B, T, 2]")
    if logits.shape != trajectories.shape[:2]:
        raise ValueError("logits must be [B, K] matching trajectories")

    ade = mode_ade(trajectories, target)
    winners = torch.argmin(ade, dim=-1).detach()
    batch = trajectories.shape[0]
    selected = trajectories[torch.arange(batch, device=trajectories.device), winners]
    regression = F.smooth_l1_loss(selected, target, beta=beta, reduction="mean")
    classification = F.cross_entropy(logits, winners, reduction="mean")
    total = regression + cls_weight * classification
    win_counts = torch.bincount(winners, minlength=NUM_MODES).detach()
    return LossOutput(total, regression, classification, winners, win_counts)
