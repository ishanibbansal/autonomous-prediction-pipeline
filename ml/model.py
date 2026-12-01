"""Three-mode history predictor.

The sequence length is fixed at 11. Projected padding is multiplied by the
validity mask, but the zero rows still advance the unidirectional GRU. Packed
sequences are intentionally not used: a skipped recurrent update would change
the Phase 4.2 state contract.

``HistoryPredictor.forward`` returns raw mode logits. Softmax is applied only
at inference, including the ONNX graph. Those scores are not calibrated
maneuver probabilities.
"""

from __future__ import annotations

import torch
from torch import nn

from ml.constants import (
    FEATURE_DIM,
    FUTURE_STEPS,
    GRU_LAYERS,
    HIDDEN_SIZE,
    HISTORY_STEPS,
    NUM_MODES,
    PROJ_SIZE,
)


class HistoryPredictor(nn.Module):
    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        proj_size: int = PROJ_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = GRU_LAYERS,
        num_modes: int = NUM_MODES,
        future_steps: int = FUTURE_STEPS,
        history_steps: int = HISTORY_STEPS,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.proj_size = proj_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_modes = num_modes
        self.future_steps = future_steps
        self.history_steps = history_steps

        self.input_proj = nn.Linear(feature_dim, proj_size)
        self.input_norm = nn.LayerNorm(proj_size)
        self.gru = nn.GRU(
            input_size=proj_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.trajectory_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_modes * future_steps * 2),
        )
        self.mode_head = nn.Sequential(
            nn.Linear(hidden_size, proj_size),
            nn.ReLU(),
            nn.Linear(proj_size, num_modes),
        )

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 3 or history.shape[-1] != self.feature_dim:
            raise ValueError(
                f"history must be [batch, {self.history_steps}, {self.feature_dim}], got {tuple(history.shape)}"
            )
        if history.shape[1] != self.history_steps:
            raise ValueError(
                f"history length must stay {self.history_steps}; packed sequences are not used"
            )
        valid = history[..., 6:7]
        projected = self.input_norm(self.input_proj(history))
        projected = torch.relu(projected) * valid
        # Derived from the runtime batch, not a traced example batch.
        initial = history.new_zeros(self.num_layers, history.shape[0], self.hidden_size)
        _output, hidden = self.gru(projected, initial)
        return hidden[-1]

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode(history)
        trajectories = self.trajectory_head(hidden).reshape(
            -1, self.num_modes, self.future_steps, 2
        )
        logits = self.mode_head(hidden)
        return trajectories, logits


class InferenceModel(nn.Module):
    """Export/eval wrapper. Softmax stays inside the ONNX graph; loss does not."""

    def __init__(self, predictor: HistoryPredictor) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trajectories, logits = self.predictor(history)
        return trajectories, torch.softmax(logits, dim=-1)
