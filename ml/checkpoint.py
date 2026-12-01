"""Checkpoint payload shared by training, evaluation, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import torch

from ml.model import HistoryPredictor


def save_checkpoint(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    try:
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path}: not a Phase 4.2 checkpoint")
    return payload


def predictor_from_checkpoint(payload: dict) -> HistoryPredictor:
    config = payload.get("model_config") or {}
    model = HistoryPredictor(**config)
    model.load_state_dict(payload["model_state"])
    return model
