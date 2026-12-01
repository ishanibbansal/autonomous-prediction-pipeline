"""Pooled minADE / minFDE / miss-rate scoring.

Minima are taken independently over the three modes, ignoring confidence.
An exact computed tie keeps the earliest mode. A miss is minFDE strictly
greater than 2.0 m; exactly 2.0 m is a hit. Sums and counts are pooled per
trajectory, never as a mean of batch or segment means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ml.constants import MISS_THRESHOLD_M, MOVING_DISPLACEMENT_M, NUM_MODES


def _earliest_min(values: np.ndarray) -> int:
    best = 0
    for index in range(1, values.shape[0]):
        if values[index] < values[best]:
            best = index
    return best


def score_trajectory(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float, bool]:
    """Return min_ade, min_fde, is_miss for one example.

    ``prediction`` is [K, 30, 2] and ``target`` is [30, 2], both finite.
    """

    if prediction.shape[0] != NUM_MODES or prediction.shape[-1] != 2:
        raise ValueError(f"expected [{NUM_MODES}, T, 2] prediction, got {prediction.shape}")
    delta = prediction - target[None, :, :]
    distance = np.hypot(delta[..., 0], delta[..., 1])
    if not np.isfinite(distance).all():
        raise ValueError("non-finite trajectory distance")
    ade = distance.mean(axis=1)
    fde = distance[:, -1]
    min_ade = float(ade[_earliest_min(ade)])
    min_fde = float(fde[_earliest_min(fde)])
    return min_ade, min_fde, min_fde > MISS_THRESHOLD_M


@dataclass
class GroupAccumulator:
    count: int = 0
    ade_sum: float = 0.0
    fde_sum: float = 0.0
    miss_count: int = 0

    def add(self, min_ade: float, min_fde: float, is_miss: bool) -> None:
        if not math.isfinite(min_ade) or not math.isfinite(min_fde):
            raise ValueError("refusing to pool a non-finite score")
        self.count += 1
        self.ade_sum += min_ade
        self.fde_sum += min_fde
        if is_miss:
            self.miss_count += 1

    def as_dict(self) -> dict:
        if self.count == 0:
            return {
                "evaluated_trajectories": 0,
                "mean_min_ade": None,
                "mean_min_fde": None,
                "miss_rate": None,
            }
        return {
            "evaluated_trajectories": self.count,
            "mean_min_ade": self.ade_sum / self.count,
            "mean_min_fde": self.fde_sum / self.count,
            "miss_rate": self.miss_count / self.count,
        }


@dataclass
class MetricPool:
    overall: GroupAccumulator = field(default_factory=GroupAccumulator)
    moving: GroupAccumulator = field(default_factory=GroupAccumulator)
    by_segment: dict = field(default_factory=dict)

    def add(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        displacement_m: float,
        segment_id: str,
    ) -> None:
        min_ade, min_fde, is_miss = score_trajectory(prediction, target)
        self.overall.add(min_ade, min_fde, is_miss)
        if displacement_m > MOVING_DISPLACEMENT_M:
            self.moving.add(min_ade, min_fde, is_miss)
        bucket = self.by_segment.setdefault(segment_id, GroupAccumulator())
        bucket.add(min_ade, min_fde, is_miss)

    def summary(self, expected_segments: list[str] | None = None) -> dict:
        segments = {}
        names = list(expected_segments) if expected_segments is not None else sorted(self.by_segment)
        seen = set(names)
        for name in names:
            segments[name] = self.by_segment.get(name, GroupAccumulator()).as_dict()
        for name in sorted(set(self.by_segment) - seen):
            segments[name] = self.by_segment[name].as_dict()
        return {
            "all_vehicles": self.overall.as_dict(),
            "moving_vehicles": self.moving.as_dict(),
            "by_segment": segments,
        }


def format_metric(value) -> str:
    if value is None:
        return "N/A"
    return format(float(value), ".17g")
