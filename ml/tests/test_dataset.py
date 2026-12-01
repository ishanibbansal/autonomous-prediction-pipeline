"""Split overlap, history policy, transforms, and future alignment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ml.constants import CANONICAL_MANIFEST, HISTORY_STEPS
from ml.dataset import (
    DatasetError,
    Sample,
    augment_window,
    build_windows,
    collect_history,
    features_from_rows,
    load_canonical_manifest,
    load_ground_truth,
    load_splits,
    local_xy,
    select_future,
    world_xy,
    wrap_angle,
)
from ml.tests.conftest import straight_track, write_gt


REQUIRED_OVERLAP = "10072140764565668044_4060_000_4080_000"


def test_canonical_manifest_matches_frozen_ids():
    manifest = load_canonical_manifest(CANONICAL_MANIFEST)
    assert manifest == {
        "10072140764565668044_4060_000_4080_000": "32db0b179fd2a3ad1f7d1790dab8fa267b5d636b245946cf65dfbbacb1a155a7",
        "10203656353524179475_7625_000_7645_000": "6cedf491e787ac9bc2930f1410fc09697a75703c8abce5fe4b958c6d6567f027",
        "1024360143612057520_3580_000_3600_000": "f8ea40adad4aff38bad6d97b5d12f1a44f8eba3f8d3088e96e8475dbfc253ff6",
        "10247954040621004675_2180_000_2200_000": "8b9b6e96e8821ec43c39d5a2b5110f264458bd5548f36067d8dd8c8bfb7926d5",
        "10289507859301986274_4200_000_4220_000": "e4ae6eeeb2c92df345276f68312141f17ed97b8fe4573ab32d17042ee25e96d5",
    }


def test_split_overlap_is_logged_and_excluded(pair_dirs, caplog):
    train, val = pair_dirs
    bundle = load_splits(train, val, canonical=False)
    excluded = {item.train_segment_id: item for item in bundle.prepared.exclusions}
    assert REQUIRED_OVERLAP in excluded
    assert "segment id is present in validation" in excluded[REQUIRED_OVERLAP].reason
    assert excluded[REQUIRED_OVERLAP].matched_val_ids == (REQUIRED_OVERLAP,)
    assert "alias_of_val" in excluded
    assert "byte-identical" in excluded["alias_of_val"].reason
    assert REQUIRED_OVERLAP not in {item.segment_id for item in bundle.prepared.train_files}
    assert "alias_of_val" not in {item.segment_id for item in bundle.prepared.train_files}
    text = caplog.text
    assert REQUIRED_OVERLAP in text
    assert "alias_of_val" in text
    assert all(window.segment_id == "trainseg_0000_000_0020_000" for window in bundle.train_windows)
    assert bundle.train_windows and bundle.val_windows


def test_same_gt_id_does_not_merge_segments(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_gt(val, "val_only", straight_track("shared"))
    write_gt(train, "seg_a", straight_track("shared", x0=0.0, speed=1.0))
    write_gt(train, "seg_b", straight_track("shared", x0=20.0, speed=3.0))
    bundle = load_splits(train, val, canonical=False)
    origins = {}
    for window in bundle.train_windows:
        origins.setdefault(window.segment_id, set()).add(window.history_rows[-1].x)
    assert set(origins) == {"seg_a", "seg_b"}
    assert max(origins["seg_a"]) < 10.0
    assert min(origins["seg_b"]) > 10.0


def test_canonical_mode_rejects_missing_extra_and_changed(tmp_path):
    rows = straight_track("a")
    expected = {}
    val = tmp_path / "val"
    train = tmp_path / "train"
    write_gt(train, "train_only", straight_track("train", speed=4.0, y0=-3.0))
    for name in ("keep_a", "keep_b"):
        path = write_gt(val, name, rows if name == "keep_a" else straight_track("b", speed=1.0))
        expected[name] = __import__("ml.dataset", fromlist=["sha256_file"]).sha256_file(path)

    load_splits(train, val, canonical=True, expected_manifest=expected)

    extra = tmp_path / "extra"
    write_gt(extra, "keep_a", rows)
    write_gt(extra, "keep_b", straight_track("b", speed=1.0))
    write_gt(extra, "surprise", straight_track("c"))
    with pytest.raises(DatasetError, match="extra="):
        load_splits(train, extra, canonical=True, expected_manifest=expected)

    missing = tmp_path / "missing"
    write_gt(missing, "keep_a", rows)
    with pytest.raises(DatasetError, match="missing="):
        load_splits(train, missing, canonical=True, expected_manifest=expected)

    changed = tmp_path / "changed"
    write_gt(changed, "keep_a", rows)
    write_gt(changed, "keep_b", straight_track("b", speed=1.5))
    with pytest.raises(DatasetError, match="changed"):
        load_splits(train, changed, canonical=True, expected_manifest=expected)


def test_synthetic_split_does_not_require_the_shipped_manifest(pair_dirs):
    train, val = pair_dirs
    bundle = load_splits(train, val, canonical=False)
    assert bundle.prepared.canonical is False
    assert bundle.prepared.manifest_sha256 is None


def test_empty_windows_fail(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_gt(val, "short_val", straight_track("a", frames=4))
    write_gt(train, "short_train", straight_track("b", frames=4))
    with pytest.raises(DatasetError, match="no eligible"):
        load_splits(train, val, canonical=False)


def test_schema_rejections(tmp_path):
    path = write_gt(tmp_path, "seg", straight_track("a", frames=3))
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("frame_id", "frame"), encoding="utf-8")
    with pytest.raises(DatasetError, match="header"):
        load_ground_truth(path)

    path = write_gt(tmp_path, "nanseg", straight_track("a", frames=3))
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split(",")
    fields[3] = "nan"
    lines[1] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="non-finite"):
        load_ground_truth(path)

    path = write_gt(tmp_path, "dupseg", straight_track("a", frames=3))
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.append(lines[1])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        load_ground_truth(path)

    path = write_gt(tmp_path, "orderseg", straight_track("a", frames=3))
    lines = path.read_text(encoding="utf-8").splitlines()
    header, row0, row1, row2 = lines
    # Swap timestamps of the last two rows without sorting away the violation:
    # write a later frame id with an earlier timestamp.
    parts = row2.split(",")
    parts[1] = "0"
    row2 = ",".join(parts)
    path.write_text("\n".join([header, row0, row1, row2]) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="strictly increasing"):
        load_ground_truth(path)


def test_history_stops_at_gap_and_left_pads(tmp_path):
    gapped = []
    for frame in list(range(0, 3)) + list(range(4, 50)):
        gapped.append((frame, frame * 0.1, "gapped", frame * 1.0, 0.0, 0.0))
    full = straight_track("full", frames=50)
    path = write_gt(tmp_path, "gap", gapped + full)
    windows = build_windows("gap", load_ground_truth(path))
    by_agent = {}
    for window in windows:
        by_agent.setdefault(window.gt_id, {})[window.anchor_frame] = window

    # Frame 3 is missing, so anchor 2 has no future sample within tolerance.
    assert 2 not in by_agent["gapped"]
    # The walk stops at the gap. Frames 0-2 are older and are not reused.
    assert [sample.frame_id for sample in by_agent["gapped"][6].history_rows] == [4, 5, 6]
    assert by_agent["gapped"][6].history[-4, 6] == 0.0
    assert by_agent["gapped"][6].history[-3:, 6].tolist() == [1.0, 1.0, 1.0]
    assert by_agent["gapped"][16].history[:, 6].sum() == HISTORY_STEPS
    # A continuous agent at the same early anchor keeps exactly three rows.
    assert [sample.frame_id for sample in by_agent["full"][2].history_rows] == [0, 1, 2]
    assert by_agent["full"][2].history[-4, 6] == 0.0


def test_history_stops_on_time_misalignment():
    samples = [
        Sample(0, 0.0, 0.0, 0.0, 0.0),
        Sample(1, 0.1, 1.0, 0.0, 0.0),
        Sample(2, 0.25, 2.0, 0.0, 0.0),  # 0.05 s late versus 0.2
    ]
    by_frame = {sample.frame_id: sample for sample in samples}
    assert collect_history(samples, by_frame, 2) is None
    aligned = Sample(2, 0.2 + 0.02, 2.0, 0.0, 0.0)
    samples[2] = aligned
    by_frame[2] = aligned
    rows = collect_history(samples, by_frame, 2)
    assert [sample.frame_id for sample in rows] == [0, 1, 2]
    samples[2] = Sample(2, 0.2 + math.nextafter(0.02, 1.0), 2.0, 0.0, 0.0)
    by_frame[2] = samples[2]
    assert collect_history(samples, by_frame, 2) is None


def test_future_rows_do_not_enter_features(tmp_path):
    base = straight_track("agent")
    other = list(base)
    frame, timestamp, gt_id, _x, _y, heading = other[20]
    other[20] = (frame, timestamp, gt_id, 99.0, -7.0, heading)
    first = build_windows("s", load_ground_truth(write_gt(tmp_path, "s", base)))
    second = build_windows("s", load_ground_truth(write_gt(tmp_path / "b", "s", other)))
    shared = [window for window in first if window.anchor_frame == 10][0]
    shifted = [window for window in second if window.anchor_frame == 10][0]
    np.testing.assert_array_equal(shared.history, shifted.history)
    assert not np.array_equal(shared.target, shifted.target)


def test_frame_transform_and_angle_wrap():
    yaw = math.pi / 2
    local = local_xy(1.0, 3.0, 1.0, 2.0, yaw)
    assert local == pytest.approx((1.0, 0.0))
    assert world_xy(local[0], local[1], 1.0, 2.0, yaw) == pytest.approx((1.0, 3.0))

    rows = [
        Sample(0, 0.0, 0.0, 0.0, 3.1),
        Sample(1, 0.2, 1.0, 0.0, -3.1),
        Sample(2, 0.3, 1.5, 0.0, -3.1),
    ]
    history = features_from_rows(rows, rows[-1].x, rows[-1].y, rows[-1].heading)
    assert history[-3:, 6].tolist() == [1.0, 1.0, 1.0]
    assert history[-4, 6] == 0.0
    assert history[-3, 2] == 0.0 and history[-3, 3] == 0.0
    expected_yaw = wrap_angle(3.1 - (-3.1))
    assert float(history[-3, 4]) == pytest.approx(math.cos(expected_yaw), abs=1e-6)
    assert float(history[-3, 5]) == pytest.approx(math.sin(expected_yaw), abs=1e-6)
    # Backward difference over the actual 0.2 s, not the nominal 0.1 s step.
    first = local_xy(0.0, 0.0, 1.5, 0.0, -3.1)
    second = local_xy(1.0, 0.0, 1.5, 0.0, -3.1)
    assert float(history[-2, 2]) == pytest.approx((second[0] - first[0]) / 0.2, abs=1e-5)
    assert float(history[-2, 3]) == pytest.approx((second[1] - first[1]) / 0.2, abs=1e-5)
    assert float(history[-1, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(history[-1, 4]) == pytest.approx(1.0, abs=1e-6)
    assert float(history[-1, 5]) == pytest.approx(0.0, abs=1e-6)


def test_future_tolerance_tie_and_missing_step():
    anchor = Sample(10, 1.0, 0.0, 0.0, 0.0)
    samples = [anchor]
    for step in range(1, 31):
        samples.append(Sample(10 + step, 1.0 + step * 0.1, float(step), 0.0, 0.0))
    chosen = select_future(samples, 0)
    assert chosen is not None
    assert chosen[0].x == 1.0

    # Inclusive 0.02 s bound under the selector's double subtraction.
    # target + 0.02 is not itself that bound: abs((1.1 + 0.02) - 1.1) is one
    # ulp above 0.02, and both this selector and the C++ benchmark reject it.
    target = anchor.timestamp + 1 * 0.1
    edge = target + 0.02
    while abs(edge - target) > 0.02:
        edge = math.nextafter(edge, target)
    assert abs(edge - target) <= 0.02
    samples[1] = Sample(11, edge, 4.0, 0.0, 0.0)
    chosen = select_future(samples, 0)
    assert chosen[0].x == 4.0

    samples[1] = Sample(11, math.nextafter(edge, math.inf), 4.0, 0.0, 0.0)
    assert select_future(samples, 0) is None

    earlier = Sample(11, 1.09, 8.0, 0.0, 0.0)
    later = Sample(12, 1.11, 9.0, 0.0, 0.0)
    tied = [anchor, later, earlier]
    # Both are 0.01 from t=1.1. Equal delta keeps the earlier timestamp, not file order.
    chosen = select_future(tied, 0, steps=1, tolerance=0.02)
    assert chosen[0].timestamp == 1.09
    assert chosen[0].x == 8.0

    # Interior hole: step 2 has no sample inside tolerance.
    gapped = [anchor]
    for step in range(1, 31):
        if step == 2:
            continue
        gapped.append(Sample(10 + step, 1.0 + step * 0.1, float(step), 0.0, 0.0))
    assert select_future(gapped, 0) is None


def test_future_selector_no_reuse_and_strictly_after_previous():
    anchor = Sample(0, 0.0, 0.0, 0.0, 0.0)
    shared = Sample(1, 0.14, 3.0, 0.0, 0.0)
    assert select_future([anchor, shared], 0, steps=2, step_seconds=0.1, tolerance=0.08) is None

    close = Sample(1, 0.04, 1.0, 0.0, 0.0)
    nearer_second = Sample(2, 0.12, 2.0, 0.0, 0.0)
    # Step 1 target 0.1 prefers 0.12. That sample is then unavailable, and 0.04 is
    # not strictly after the previously selected timestamp.
    assert (
        select_future([anchor, close, nearer_second], 0, steps=2, step_seconds=0.1, tolerance=0.2)
        is None
    )

    past_frame = Sample(0, 0.1, 5.0, 0.0, 0.0)
    assert select_future([anchor, past_frame], 0, steps=1, tolerance=0.02) is None


def test_label_is_observed_position_not_interpolation(tmp_path):
    rows = []
    for frame in range(45):
        timestamp = frame * 0.1
        x = float(frame)
        if frame == 12:
            timestamp = 1.2 + 0.015
            x = 12.0
        rows.append((frame, timestamp, "agent", x, 2.0, 0.0))
    windows = build_windows("obs", load_ground_truth(write_gt(tmp_path, "obs", rows)))
    window = [item for item in windows if item.anchor_frame == 10][0]
    assert window.future_rows[1].frame_id == 12
    assert window.future_rows[1].x == 12.0
    assert window.future_rows[1].timestamp == pytest.approx(1.215)
    assert float(window.target[1, 0]) == pytest.approx(12.0 - 10.0, abs=1e-5)


def test_augmentation_reflection_leaves_padding(tmp_path):
    rows = straight_track("agent", frames=40, heading=0.4, speed=3.0)
    window = build_windows("aug", load_ground_truth(write_gt(tmp_path, "aug", rows)))[0]
    assert window.history[:, 6].sum() < HISTORY_STEPS
    rng = np.random.default_rng(0)
    history, target = augment_window(
        window, rng, position_jitter_m=0.0, yaw_jitter_rad=0.0, reflect_prob=1.0
    )
    valid = history[:, 6] > 0.0
    np.testing.assert_allclose(history[valid, 1], -window.history[valid, 1])
    np.testing.assert_allclose(history[valid, 3], -window.history[valid, 3])
    np.testing.assert_allclose(history[valid, 5], -window.history[valid, 5])
    np.testing.assert_allclose(history[valid, 0], window.history[valid, 0])
    np.testing.assert_array_equal(history[~valid], 0.0)
    np.testing.assert_allclose(target[:, 1], -window.target[:, 1])
    np.testing.assert_allclose(target[:, 0], window.target[:, 0])


def test_augmentation_reframes_future_around_perturbed_anchor(tmp_path):
    rows = straight_track("agent", frames=40, speed=0.0)
    window = build_windows("still", load_ground_truth(write_gt(tmp_path, "still", rows)))[0]
    assert np.allclose(window.target, 0.0)
    rng = np.random.default_rng(1)
    history, target = augment_window(
        window, rng, position_jitter_m=0.05, yaw_jitter_rad=0.0, reflect_prob=0.0
    )
    assert np.allclose(history[-1, :2], 0.0)
    assert not np.allclose(target, 0.0)
