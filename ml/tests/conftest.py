"""Synthetic vehicle-only ground-truth CSVs. No Waymo runtime."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ml.constants import GT_HEADER
from ml.dataset import sha256_file


def write_gt(directory: Path, segment_id: str, rows: list[tuple]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{segment_id}_ground_truth.csv"
    lines = [GT_HEADER]
    for frame_id, timestamp, gt_id, x, y, heading in rows:
        lines.append(
            f"{frame_id},{format(timestamp, '.17g')},{gt_id},"
            f"{format(x, '.17g')},{format(y, '.17g')},4.5,2.0,{format(heading, '.17g')}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def straight_track(
    gt_id: str,
    *,
    frames: int = 50,
    x0: float = 0.0,
    y0: float = 0.0,
    heading: float = 0.0,
    speed: float = 5.0,
    dt: float = 0.1,
    frame_origin: int = 0,
    time_origin: float = 0.0,
    time_jitter: float = 0.0,
) -> list[tuple]:
    rows = []
    for index in range(frames):
        timestamp = time_origin + index * dt + (time_jitter if index else 0.0)
        distance = speed * (timestamp - time_origin)
        rows.append(
            (
                frame_origin + index,
                timestamp,
                gt_id,
                x0 + math.cos(heading) * distance,
                y0 + math.sin(heading) * distance,
                heading,
            )
        )
    return rows


@pytest.fixture
def pair_dirs(tmp_path: Path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    val.mkdir()
    val_id = "valseg_0000_000_0020_000"
    train_id = "trainseg_0000_000_0020_000"
    overlap_id = "10072140764565668044_4060_000_4080_000"
    write_gt(val, val_id, straight_track("agent-a"))
    write_gt(val, overlap_id, straight_track("agent-b", x0=3.0, heading=0.2))
    write_gt(train, train_id, straight_track("agent-a", y0=1.0, speed=2.0))
    write_gt(train, overlap_id, straight_track("agent-b", x0=9.0))
    write_gt(train, "alias_of_val", straight_track("agent-a"))
    return train, val


def file_hash(path: Path) -> str:
    return sha256_file(path)
