"""Stratified parity sampling and the float32 trajectory gate."""

import math

import numpy as np
import pytest

from ml.dataset import Sample, Window
from ml.export_onnx import (
    FIVE_FLOAT32_ULPS_M,
    REQUIRED_PARITY_WINDOW,
    ExportError,
    mode_prob_delta,
    onnx_schema,
    select_stratified_windows,
    stratum_indices,
    trajectory_deltas,
)


def _window(segment, gt_id, frame, displacement):
    return Window(
        segment_id=segment,
        gt_id=gt_id,
        anchor_frame=frame,
        anchor_timestamp=0.0,
        history=np.zeros((11, 7), dtype=np.float32),
        target=np.zeros((30, 2), dtype=np.float32),
        displacement_m=displacement,
        history_rows=(Sample(0, 0.0, 0.0, 0.0, 0.0),),
        future_rows=(),
    )


def _segments():
    windows = []
    for index, segment in enumerate(
        (
            "10072140764565668044_4060_000_4080_000",
            "10203656353524179475_7625_000_7645_000",
            "1024360143612057520_3580_000_3600_000",
            "10247954040621004675_2180_000_2200_000",
            "10289507859301986274_4200_000_4220_000",
        )
    ):
        for frame in range(6):
            windows.append(_window(segment, f"still-{frame}", frame, 0.2 + 0.1 * frame))
            windows.append(_window(segment, f"move-{frame}", 100 + frame, 2.0 + frame))
    windows.append(_window(*REQUIRED_PARITY_WINDOW[:2], REQUIRED_PARITY_WINDOW[2], 66.87))
    # The named agent also has an earlier moving window, so median sampling of
    # six movers does not land on frame 79.
    assert index == 4
    return windows


def test_one_pick_is_the_median_not_the_first_window():
    assert stratum_indices(6, 1) == [3]
    assert stratum_indices(5, 1) == [2]
    assert stratum_indices(4, 3) == [0, 2, 3]


def test_stratified_sample_covers_every_segment_and_the_required_anchor():
    windows = _segments()
    expected = [
        "10072140764565668044_4060_000_4080_000",
        "10203656353524179475_7625_000_7645_000",
        "1024360143612057520_3580_000_3600_000",
        "10247954040621004675_2180_000_2200_000",
        "10289507859301986274_4200_000_4220_000",
    ]
    chosen = select_stratified_windows(
        windows, expected_segments=expected, per_stratum=1, require_named=True
    )
    by_segment = {}
    for window in chosen:
        by_segment.setdefault(window.segment_id, set()).add(window.displacement_m > 1.0)
    assert set(by_segment) == set(expected)
    assert all(kinds == {False, True} for kinds in by_segment.values())
    required = [window for window in chosen if (window.segment_id, window.gt_id, window.anchor_frame) == REQUIRED_PARITY_WINDOW]
    assert len(required) == 1
    assert required[0].displacement_m == 66.87
    again = select_stratified_windows(
        list(reversed(windows)), expected_segments=expected, per_stratum=1, require_named=True
    )
    assert [(item.segment_id, item.gt_id, item.anchor_frame) for item in again] == [
        (item.segment_id, item.gt_id, item.anchor_frame) for item in chosen
    ]


def test_missing_required_window_and_empty_stratum_fail():
    windows = _segments()
    windows = [item for item in windows if item.anchor_frame != 79]
    expected = sorted({item.segment_id for item in windows})
    with pytest.raises(ExportError, match="required parity window"):
        select_stratified_windows(windows, expected_segments=expected, per_stratum=1, require_named=True)

    stationary_only = [item for item in windows if item.displacement_m <= 1.0]
    with pytest.raises(ExportError, match="no moving"):
        select_stratified_windows(
            stationary_only, expected_segments=[stationary_only[0].segment_id], per_stratum=1, require_named=False
        )


def test_trajectory_gate_accepts_five_ulps_and_mode_probs_stay_strict():
    reference = np.full((1, 3, 30, 2), 50.0, dtype=np.float32)
    shifted = reference + np.float32(FIVE_FLOAT32_ULPS_M)
    max_abs, max_rel, ok = trajectory_deltas(reference, shifted)
    assert max_abs == pytest.approx(FIVE_FLOAT32_ULPS_M, rel=1e-6)
    assert max_abs > 1e-5
    assert ok
    assert FIVE_FLOAT32_ULPS_M == pytest.approx(1.9073486328125e-5)

    far = reference + np.float32(1.0)
    _abs, _rel, far_ok = trajectory_deltas(reference, far)
    assert far_ok is False

    # Compare in float64 so the bound is the written 1e-5, not the float32 rounding of that literal.
    exact = mode_prob_delta(np.zeros(3), np.full(3, 1e-5))
    assert exact[0] == 1e-5
    assert exact[1] is False
    under = mode_prob_delta(np.zeros(3), np.full(3, math.nextafter(1e-5, 0.0)))
    assert under[1] is True


def test_onnx_schema_is_the_phase43_contract():
    schema = onnx_schema()
    assert schema["opset"] == 17
    assert schema["inputs"]["history"] == {"dtype": "float32", "shape": ["batch", 11, 7]}
    assert schema["outputs"]["trajectories"] == {"dtype": "float32", "shape": ["batch", 3, 30, 2]}
    assert schema["outputs"]["mode_probs"] == {"dtype": "float32", "shape": ["batch", 3]}
