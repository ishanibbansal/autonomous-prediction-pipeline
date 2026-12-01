"""Independent minima and the strict miss / moving boundaries."""

import math

import numpy as np

from ml.metrics import MetricPool, score_trajectory


def _prediction(mode0, mode1, mode2):
    prediction = np.zeros((3, 2, 2), dtype=np.float64)
    prediction[0, 0] = mode0[0]
    prediction[0, 1] = mode0[1]
    prediction[1, 0] = mode1[0]
    prediction[1, 1] = mode1[1]
    prediction[2, 0] = mode2[0]
    prediction[2, 1] = mode2[1]
    return prediction


def test_min_ade_and_min_fde_are_independent_and_ties_keep_earliest():
    # Mode 0: ADE 2, FDE 0. Mode 1: ADE 1, FDE 2. Mode 2 copies mode 1.
    prediction = _prediction(
        [(2.0, 0.0), (0.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.0)],
    )
    target = np.zeros((2, 2))
    min_ade, min_fde, is_miss = score_trajectory(prediction, target)
    assert min_ade == 1.0
    assert min_fde == 0.0
    assert is_miss is False


def test_miss_boundary_is_strict():
    prediction = np.zeros((3, 1, 2))
    target = np.zeros((1, 2))
    prediction[:, 0, 0] = 2.0
    _ade, fde, is_miss = score_trajectory(prediction, target)
    assert fde == 2.0
    assert is_miss is False

    prediction[:, 0, 0] = math.nextafter(2.0, math.inf)
    _ade, fde, is_miss = score_trajectory(prediction, target)
    assert fde > 2.0
    assert is_miss is True


def test_pooling_is_per_trajectory_and_moving_boundary_is_strict():
    pool = MetricPool()
    still = np.zeros((3, 1, 2))
    moving = np.zeros((3, 1, 2))
    moving[:, 0, 0] = 1.0
    target = np.zeros((1, 2))
    pool.add(still, target, displacement_m=1.0, segment_id="a")
    pool.add(moving, target, displacement_m=math.nextafter(1.0, math.inf), segment_id="a")
    far = np.zeros((3, 1, 2))
    far[..., 0] = 3.0
    pool.add(far, target, displacement_m=4.0, segment_id="b")
    # A batch-mean of [0] and [2] would be 1. The trajectory pool is (0+1+3)/3.
    summary = pool.summary(["a", "b", "empty"])
    assert summary["all_vehicles"]["evaluated_trajectories"] == 3
    assert summary["all_vehicles"]["mean_min_ade"] == (0.0 + 1.0 + 3.0) / 3.0
    assert summary["moving_vehicles"]["evaluated_trajectories"] == 2
    assert summary["by_segment"]["empty"]["evaluated_trajectories"] == 0
    assert summary["by_segment"]["empty"]["mean_min_ade"] is None
