"""Handoff records are written only after canonical verification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.constants import CANONICAL_MANIFEST
from ml.export_onnx import (
    REQUIRED_PARITY_WINDOW,
    ExportError,
    ParityCase,
    ParityReport,
    float32_ulps,
    main,
    update_handoff,
)


def _history(marker: float) -> np.ndarray:
    history = np.zeros((11, 7), dtype=np.float32)
    history[-1, 0] = np.float32(marker)
    history[:, 6] = 1.0
    return history


def canonical_cases() -> list[ParityCase]:
    payload = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
    cases = [
        ParityCase(_history(0.1), "padded"),
        ParityCase(_history(0.2), "full"),
    ]
    for index, segment_id in enumerate(payload["segments"]):
        cases.append(
            ParityCase(
                _history(10.0 + index),
                "stationary",
                segment_id=segment_id,
                gt_id=f"still-{index}",
                anchor_frame=1,
                displacement_m=0.2,
            )
        )
        required = segment_id == REQUIRED_PARITY_WINDOW[0]
        cases.append(
            ParityCase(
                _history(79.0 if required else 20.0 + index),
                "moving",
                segment_id=segment_id,
                gt_id=REQUIRED_PARITY_WINDOW[1] if required else f"move-{index}",
                anchor_frame=REQUIRED_PARITY_WINDOW[2] if required else 2,
                displacement_m=66.87341316036154 if required else 3.0,
                required=required,
            )
        )
    return cases


def test_float32_ulps_use_the_predicted_coordinate_not_the_displacement():
    assert float32_ulps(2.288818359375e-05, 62.9770) == pytest.approx(6.0)
    assert float32_ulps(1.9073486328125e-05, 47.4369) == pytest.approx(5.0)
    # The old note treated 66.87 m as the coordinate and reported 3 ULPs.
    assert float32_ulps(2.288818359375e-05, 66.87341316036154) == pytest.approx(3.0)


def test_synthetic_only_handoff_is_rejected_before_any_write(tmp_path, monkeypatch):
    handoff = tmp_path / "handoff.json"
    handoff.write_text('{"marker": "unchanged"}\n', encoding="utf-8")
    onnx_path = tmp_path / "should_not_exist.onnx"
    monkeypatch.setattr(
        "ml.export_onnx.export_model",
        lambda *_args, **_kwargs: pytest.fail("export ran"),
    )
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(onnx_path),
            "--allow-synthetic-only",
            "--handoff",
            str(handoff),
        ]
    )
    assert code == 2
    assert handoff.read_text(encoding="utf-8") == '{"marker": "unchanged"}\n'
    assert not onnx_path.exists()


def test_noncanonical_handoff_is_rejected_before_any_write(tmp_path, monkeypatch):
    handoff = tmp_path / "handoff.json"
    original = '{"marker": "still unchanged"}\n'
    handoff.write_text(original, encoding="utf-8")
    onnx_path = tmp_path / "should_not_exist.onnx"
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    monkeypatch.setattr(
        "ml.export_onnx.load_checkpoint",
        lambda *_args, **_kwargs: pytest.fail("checkpoint loaded"),
    )
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(onnx_path),
            "--val-dir",
            str(val_dir),
            "--no-canonical",
            "--handoff",
            str(handoff),
        ]
    )
    assert code == 2
    assert handoff.read_text(encoding="utf-8") == original
    assert not onnx_path.exists()


def _patch_export(monkeypatch, tmp_path, *, fail_verify: bool):
    onnx_path = tmp_path / "exported.onnx"

    def write_onnx(_model, destination):
        Path(destination).write_bytes(b"not-a-real-onnx")

    class _Model:
        def cpu(self):
            return self

        def eval(self):
            return self

    monkeypatch.setattr("ml.export_onnx.load_checkpoint", lambda *_args, **_kwargs: {"model_state": {}})
    monkeypatch.setattr("ml.export_onnx.predictor_from_checkpoint", lambda _payload: _Model())
    monkeypatch.setattr("ml.export_onnx.export_model", write_onnx)
    monkeypatch.setattr("ml.export_onnx.verification_cases", lambda *_args, **_kwargs: canonical_cases())
    if fail_verify:
        def fail(*_args, **_kwargs):
            raise ExportError("parity failed in test double")

        monkeypatch.setattr("ml.export_onnx.verify_export", fail)
    else:
        monkeypatch.setattr(
            "ml.export_onnx.verify_export",
            lambda *_args, **_kwargs: ParityReport(2.288818359375e-05, 1e-7, 5.96e-08, canonical_cases()),
        )
    return onnx_path


def test_canonical_success_updates_handoff(tmp_path, monkeypatch):
    handoff = tmp_path / "handoff.json"
    handoff.write_text('{"artifacts": {"checkpoint": {"sha256": "kept"}}}\n', encoding="utf-8")
    onnx_path = _patch_export(monkeypatch, tmp_path, fail_verify=False)
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(onnx_path),
            "--val-dir",
            str(val_dir),
            "--handoff",
            str(handoff),
        ]
    )
    assert code == 0
    payload = json.loads(handoff.read_text(encoding="utf-8"))
    assert payload["artifacts"]["checkpoint"]["sha256"] == "kept"
    assert payload["onnx_parity"]["passed"] is True
    assert payload["onnx_schema"]["opset"] == 17
    assert {item["segment_id"] for item in payload["onnx_parity"]["real_windows"]} == set(
        json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))["segments"]
    )


def test_verification_failure_leaves_handoff_unchanged(tmp_path, monkeypatch):
    handoff = tmp_path / "handoff.json"
    original = '{"marker": "do not touch"}\n'
    handoff.write_text(original, encoding="utf-8")
    onnx_path = _patch_export(monkeypatch, tmp_path, fail_verify=True)
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--output",
            str(onnx_path),
            "--val-dir",
            str(val_dir),
            "--handoff",
            str(handoff),
        ]
    )
    assert code == 1
    assert handoff.read_text(encoding="utf-8") == original
    assert onnx_path.is_file()


def test_update_handoff_refuses_an_incomplete_canonical_sample(tmp_path):
    handoff = tmp_path / "handoff.json"
    original = '{"marker": "coverage"}\n'
    handoff.write_text(original, encoding="utf-8")
    cases = [case for case in canonical_cases() if case.kind != "stationary"]
    batches = [case.history[None, ...] for case in cases]
    batches.append(np.stack([case.history for case in cases], axis=0))
    onnx_path = tmp_path / "dummy.onnx"
    onnx_path.write_bytes(b"onnx")
    with pytest.raises(ExportError, match="missing a motion class"):
        update_handoff(
            handoff,
            onnx_path=onnx_path,
            digest="abc",
            report=ParityReport(0.0, 0.0, 0.0, cases),
            cases=cases,
            batches=batches,
        )
    assert handoff.read_text(encoding="utf-8") == original
