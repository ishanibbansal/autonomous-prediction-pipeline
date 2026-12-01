"""Synthetic training and ONNX export smoke test.

This does not verify a checkpoint trained on the canonical validation set.
"""

from pathlib import Path

import numpy as np

from ml.export_onnx import export_model, synthetic_histories, verify_export
from ml.model import HistoryPredictor
from ml.tests.conftest import straight_track, write_gt
from ml.train import parse_args, train


def test_synthetic_train_and_export(tmp_path: Path):
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    write_gt(train_dir, "smoke_train", straight_track("car", speed=4.0))
    write_gt(val_dir, "smoke_val", straight_track("car", speed=1.0, y0=2.0))
    args = parse_args(
        [
            "--train-dir",
            str(train_dir),
            "--val-dir",
            str(val_dir),
            "--output-dir",
            str(tmp_path / "models"),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--seed",
            "3",
            "--cpu",
            "--no-canonical",
        ]
    )
    result = train(args)
    checkpoint = result["checkpoint"]
    assert checkpoint.is_file()
    assert result["selected_epoch"] == 1

    from ml.checkpoint import load_checkpoint, predictor_from_checkpoint

    payload = load_checkpoint(checkpoint)
    assert payload["seed"] == 3
    assert payload["split_provenance"]["canonical"] is False
    model = predictor_from_checkpoint(payload).eval()
    onnx_path = tmp_path / "smoke.onnx"
    export_model(model, onnx_path)
    rows = synthetic_histories()
    batches = [row[None, ...] for row in rows]
    batches.append(np.stack(rows, axis=0))
    report = verify_export(onnx_path, model, batches)
    assert report.max_abs_mode_probs < 1e-5
    assert np.isfinite(report.max_abs_trajectories)
    assert np.isfinite(report.max_rel_trajectories)
