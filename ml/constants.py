"""Frozen Phase 4.2 contracts.

History policy, feature layout, horizon, and the WTA / metric constants live
here so training, evaluation, export, and tests share one definition.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
CANONICAL_MANIFEST = PACKAGE_DIR / "manifests" / "canonical_validation.json"

GT_SUFFIX = "_ground_truth.csv"
GT_HEADER = "frame_id,timestamp,gt_id,world_x,world_y,size_x,size_y,world_heading"
GT_COLUMNS = (
    "frame_id",
    "timestamp",
    "gt_id",
    "world_x",
    "world_y",
    "size_x",
    "size_y",
    "world_heading",
)

HISTORY_STEPS = 11
LOOKBACK_STEPS = 10
MIN_HISTORY_ROWS = 3
FUTURE_STEPS = 30
STEP_SECONDS = 0.1
TIMESTAMP_TOLERANCE_S = 0.02
HORIZON_SECONDS = FUTURE_STEPS * STEP_SECONDS

FEATURE_DIM = 7
# (local_x, local_y, local_vx, local_vy, cos(d_yaw), sin(d_yaw), valid_mask)
CHANNEL_X = 0
CHANNEL_Y = 1
CHANNEL_VX = 2
CHANNEL_VY = 3
CHANNEL_COS = 4
CHANNEL_SIN = 5
CHANNEL_VALID = 6

NUM_MODES = 3
HIDDEN_SIZE = 128
PROJ_SIZE = 64
GRU_LAYERS = 2

MISS_THRESHOLD_M = 2.0
MOVING_DISPLACEMENT_M = 1.0

DEFAULT_LR = 1e-3
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_CLS_WEIGHT = 0.5
SMOOTH_L1_BETA = 1.0

# Heuristic training jitter, not a measured tracker-error model.
DEFAULT_POSITION_JITTER_M = 0.05
DEFAULT_YAW_JITTER_RAD = 0.02
DEFAULT_REFLECT_PROB = 0.5

ONNX_OPSET = 17
ONNX_INPUT_NAME = "history"
ONNX_TRAJ_NAME = "trajectories"
ONNX_PROB_NAME = "mode_probs"
# mode_probs keep a strict absolute gate. Trajectories use allclose with both
# of these: a 30-60 m coordinate has a float32 ULP of about 3.8e-6 m, so a
# few ULPs of GRU reduction-order noise exceed a pure absolute 1e-5 check.
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-5

RESULT_LABEL = "ground-truth-history validation"
