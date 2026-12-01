"""Ground-truth CSV windows for the Phase 4.2 history predictor.

The CSV contract is the vehicle-only ``_ground_truth.csv`` written by
``tools/export_waymo_to_csv.py``. There is no class column, so an all-class
export cannot be filtered after the fact. Callers must pass vehicle-only
exports; that is an input provenance requirement, not something this loader
can reconstruct.

Windows are grouped by ``(segment_id, gt_id)``. History and future alignment
use Python's IEEE-754 double, matching the benchmark's C++ double-precision
rule. Future rows are labels and eligibility only; they never enter features.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ml.constants import (
    CANONICAL_MANIFEST,
    CHANNEL_SIN,
    CHANNEL_VALID,
    CHANNEL_VY,
    CHANNEL_Y,
    DEFAULT_POSITION_JITTER_M,
    DEFAULT_REFLECT_PROB,
    DEFAULT_YAW_JITTER_RAD,
    FEATURE_DIM,
    FUTURE_STEPS,
    GT_COLUMNS,
    GT_HEADER,
    GT_SUFFIX,
    HISTORY_STEPS,
    LOOKBACK_STEPS,
    MIN_HISTORY_ROWS,
    STEP_SECONDS,
    TIMESTAMP_TOLERANCE_S,
)

LOGGER = logging.getLogger("ml.dataset")


class DatasetError(ValueError):
    """Invalid CSV, split, or window-policy failure."""


@dataclass(frozen=True)
class Sample:
    frame_id: int
    timestamp: float
    x: float
    y: float
    heading: float


@dataclass
class Window:
    """One eligible anchor. Feature tensors are the clean (unaugmented) frame."""

    segment_id: str
    gt_id: str
    anchor_frame: int
    anchor_timestamp: float
    history: np.ndarray  # float32 [11, 7]
    target: np.ndarray  # float32 [30, 2], local to the clean anchor
    displacement_m: float  # clean anchor-to-final-target displacement, meters
    history_rows: tuple  # oldest-to-newest Sample, length >= 3, includes anchor
    future_rows: tuple  # Sample, length 30


@dataclass
class Exclusion:
    train_segment_id: str
    reason: str
    matched_val_ids: tuple


@dataclass
class SplitFiles:
    segment_id: str
    path: Path
    sha256: str


@dataclass
class PreparedSplit:
    train_files: list
    val_files: list
    exclusions: list = field(default_factory=list)
    canonical: bool = False
    manifest_sha256: str | None = None


@dataclass
class SplitBundle:
    train_windows: list
    val_windows: list
    prepared: PreparedSplit


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def segment_id_from_path(path: Path) -> str:
    name = path.name
    if not name.endswith(GT_SUFFIX):
        raise DatasetError(f"{path}: expected a name ending in {GT_SUFFIX}")
    segment_id = name[: -len(GT_SUFFIX)]
    if not segment_id:
        raise DatasetError(f"{path}: empty segment id after stripping {GT_SUFFIX}")
    return segment_id


def load_canonical_manifest(path: Path | None = None) -> dict[str, str]:
    manifest_path = Path(path) if path is not None else CANONICAL_MANIFEST
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read canonical manifest {manifest_path}: {exc}") from exc
    segments = payload.get("segments")
    if not isinstance(segments, dict) or not segments:
        raise DatasetError(f"{manifest_path}: missing non-empty segments map")
    cleaned = {}
    for segment_id, digest in segments.items():
        if not isinstance(segment_id, str) or not isinstance(digest, str):
            raise DatasetError(f"{manifest_path}: segment entries must be strings")
        token = digest.strip().lower()
        if len(token) != 64 or any(ch not in "0123456789abcdef" for ch in token):
            raise DatasetError(f"{manifest_path}: {segment_id} hash is not SHA-256")
        cleaned[segment_id] = token
    return cleaned


def discover_ground_truth(directory: Path) -> dict[str, Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise DatasetError(f"not a directory: {directory}")
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or not path.name.endswith(GT_SUFFIX):
            continue
        segment_id = segment_id_from_path(path)
        if segment_id in found:
            raise DatasetError(
                f"{directory}: duplicate segment id {segment_id} "
                f"({found[segment_id].name} and {path.name})"
            )
        found[segment_id] = path
    if not found:
        raise DatasetError(f"{directory}: no *{GT_SUFFIX} files")
    return found


def _parse_u64(token: str) -> int | None:
    if not token or token[0] == "-" or not token.isdecimal():
        return None
    value = int(token)
    if value > 0xFFFFFFFFFFFFFFFF:
        return None
    return value


def load_ground_truth(path: Path, segment_id: str | None = None) -> dict[str, list[Sample]]:
    """Parse one ground-truth CSV into per-agent samples sorted by frame id."""

    path = Path(path)
    if segment_id is None:
        segment_id_from_path(path)
    try:
        handle = path.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{path}: {exc}") from exc

    agents: dict[str, list[Sample]] = {}
    seen: set[tuple[int, str]] = set()
    with handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DatasetError(f"{path}: empty file") from exc
        if header != list(GT_COLUMNS):
            raise DatasetError(f"{path}: header {header!r} does not match {GT_HEADER!r}")
        for line_number, fields in enumerate(reader, start=2):
            if len(fields) != len(GT_COLUMNS):
                raise DatasetError(
                    f"{path}:{line_number}: expected {len(GT_COLUMNS)} fields, got {len(fields)}"
                )
            frame_id = _parse_u64(fields[0])
            if frame_id is None:
                raise DatasetError(f"{path}:{line_number}: frame_id is not a uint64")
            gt_id = fields[2]
            if not gt_id or gt_id != gt_id.strip():
                raise DatasetError(f"{path}:{line_number}: gt_id is empty or padded")
            try:
                timestamp = float(fields[1])
                x = float(fields[3])
                y = float(fields[4])
                heading = float(fields[7])
            except ValueError as exc:
                raise DatasetError(f"{path}:{line_number}: non-numeric field") from exc
            if not all(math.isfinite(value) for value in (timestamp, x, y, heading)):
                raise DatasetError(f"{path}:{line_number}: non-finite numeric field")
            # size_x / size_y are part of the schema but unused by this model.
            try:
                size_x = float(fields[5])
                size_y = float(fields[6])
            except ValueError as exc:
                raise DatasetError(f"{path}:{line_number}: non-numeric size") from exc
            if not math.isfinite(size_x) or not math.isfinite(size_y):
                raise DatasetError(f"{path}:{line_number}: non-finite size")
            key = (frame_id, gt_id)
            if key in seen:
                raise DatasetError(
                    f"{path}:{line_number}: duplicate (frame_id, gt_id) ({frame_id}, {gt_id!r})"
                )
            seen.add(key)
            agents.setdefault(gt_id, []).append(Sample(frame_id, timestamp, x, y, heading))

    for gt_id, samples in agents.items():
        samples.sort(key=lambda sample: sample.frame_id)
        for previous, current in zip(samples, samples[1:]):
            if not (current.frame_id > previous.frame_id):
                raise DatasetError(
                    f"{path}: agent {gt_id!r} frame ids are not strictly increasing "
                    f"at frame {current.frame_id}"
                )
            if not (current.timestamp > previous.timestamp):
                raise DatasetError(
                    f"{path}: agent {gt_id!r} timestamps are not strictly increasing "
                    f"at frame {current.frame_id} "
                    f"({current.timestamp} <= {previous.timestamp})"
                )
    return agents


def wrap_angle(angle: float) -> float:
    """Match ``normalize_angle``: atan2(sin, cos), range (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def local_xy(
    x: float, y: float, origin_x: float, origin_y: float, yaw: float
) -> tuple[float, float]:
    """p_local = R(-psi) (p_world - p_0)."""
    cosine = math.cos(-yaw)
    sine = math.sin(-yaw)
    delta_x = x - origin_x
    delta_y = y - origin_y
    return cosine * delta_x - sine * delta_y, sine * delta_x + cosine * delta_y


def world_xy(
    local_x: float, local_y: float, origin_x: float, origin_y: float, yaw: float
) -> tuple[float, float]:
    """Inverse: p_world = p_0 + R(psi) p_local. Used outside the ONNX graph."""
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return (
        origin_x + cosine * local_x - sine * local_y,
        origin_y + sine * local_x + cosine * local_y,
    )


def select_future(
    samples: list[Sample],
    anchor_index: int,
    *,
    steps: int = FUTURE_STEPS,
    step_seconds: float = STEP_SECONDS,
    tolerance: float = TIMESTAMP_TOLERANCE_S,
) -> list[Sample] | None:
    """Match the benchmark's double-precision future selector.

    For each target ``t_0 + j * step`` the eligible sample is the same agent,
    strictly after the anchor in both frame id and timestamp, strictly after the
    previously selected sample, unused, and within ``tolerance`` of the target.
    The nearest eligible sample wins. An exact computed delta tie keeps the
    earlier timestamp. The observed position is used; there is no interpolation.
    A missing step drops the window.
    """

    anchor = samples[anchor_index]
    used = [False] * len(samples)
    previous_timestamp = anchor.timestamp
    chosen: list[Sample] = []
    for step in range(1, steps + 1):
        target = anchor.timestamp + step * step_seconds
        found = False
        best_delta = 0.0
        best_index = 0
        for index, sample in enumerate(samples):
            if used[index]:
                continue
            if not (sample.frame_id > anchor.frame_id) or not (sample.timestamp > anchor.timestamp):
                continue
            if not (sample.timestamp > previous_timestamp):
                continue
            difference = abs(sample.timestamp - target)
            if not math.isfinite(difference) or difference > tolerance:
                continue
            closer = (not found) or difference < best_delta
            exact_tie_earlier = (
                found
                and difference == best_delta
                and sample.timestamp < samples[best_index].timestamp
            )
            if closer or exact_tie_earlier:
                found = True
                best_delta = difference
                best_index = index
        if not found:
            return None
        used[best_index] = True
        chosen.append(samples[best_index])
        previous_timestamp = samples[best_index].timestamp
    return chosen


def collect_history(
    samples: list[Sample],
    by_frame: dict[int, Sample],
    anchor_index: int,
    *,
    lookback: int = LOOKBACK_STEPS,
    step_seconds: float = STEP_SECONDS,
    tolerance: float = TIMESTAMP_TOLERANCE_S,
) -> list[Sample] | None:
    """Oldest-to-newest history of up to 11 rows, including the anchor.

    Lookback step j requires the same agent at frame ``f_0 - j`` within
    ``tolerance`` of ``t_0 - 0.1 j``. The first gap or misaligned row stops the
    walk; older rows beyond the gap are not used. Fewer than three valid rows
    drops the anchor. This is the Phase 4.2 history policy, not a benchmark rule.
    """

    anchor = samples[anchor_index]
    rows = [anchor]
    for step in range(1, lookback + 1):
        sample = by_frame.get(anchor.frame_id - step)
        if sample is None:
            break
        difference = abs(sample.timestamp - (anchor.timestamp - step * step_seconds))
        if not math.isfinite(difference) or difference > tolerance:
            break
        rows.append(sample)
    if len(rows) < MIN_HISTORY_ROWS:
        return None
    rows.reverse()
    return rows


def features_from_rows(
    rows: list[Sample],
    anchor_x: float,
    anchor_y: float,
    anchor_yaw: float,
) -> np.ndarray:
    """Float32 [11, 7]. Valid rows are right-aligned; remaining rows are zeros.

    Velocity is the backward finite difference of local positions divided by the
    actual observed timestamp difference. The first valid row has zero velocity.
    This is the Phase 4.3 feature contract: tracked-position differences, not a
    filter velocity state.
    """

    if len(rows) > HISTORY_STEPS:
        raise DatasetError(f"history has {len(rows)} rows; maximum is {HISTORY_STEPS}")
    history = np.zeros((HISTORY_STEPS, FEATURE_DIM), dtype=np.float32)
    offset = HISTORY_STEPS - len(rows)
    previous_xy = None
    previous_time = None
    for index, sample in enumerate(rows):
        local_x, local_y = local_xy(sample.x, sample.y, anchor_x, anchor_y, anchor_yaw)
        if previous_xy is None:
            velocity_x = 0.0
            velocity_y = 0.0
        else:
            dt = sample.timestamp - previous_time
            if not (dt > 0.0) or not math.isfinite(dt):
                raise DatasetError("history timestamp difference is not strictly positive")
            velocity_x = (local_x - previous_xy[0]) / dt
            velocity_y = (local_y - previous_xy[1]) / dt
        delta_yaw = wrap_angle(sample.heading - anchor_yaw)
        slot = offset + index
        history[slot, 0] = np.float32(local_x)
        history[slot, 1] = np.float32(local_y)
        history[slot, 2] = np.float32(velocity_x)
        history[slot, 3] = np.float32(velocity_y)
        history[slot, 4] = np.float32(math.cos(delta_yaw))
        history[slot, 5] = np.float32(math.sin(delta_yaw))
        history[slot, 6] = np.float32(1.0)
        previous_xy = (local_x, local_y)
        previous_time = sample.timestamp
    return history


def target_from_future(
    future: list[Sample],
    anchor_x: float,
    anchor_y: float,
    anchor_yaw: float,
) -> np.ndarray:
    target = np.empty((len(future), 2), dtype=np.float32)
    for index, sample in enumerate(future):
        local_x, local_y = local_xy(sample.x, sample.y, anchor_x, anchor_y, anchor_yaw)
        target[index, 0] = np.float32(local_x)
        target[index, 1] = np.float32(local_y)
    return target


def clean_displacement(future: list[Sample], anchor: Sample) -> float:
    last = future[-1]
    return math.hypot(last.x - anchor.x, last.y - anchor.y)


def build_windows(segment_id: str, agents: dict[str, list[Sample]]) -> list[Window]:
    windows: list[Window] = []
    for gt_id in sorted(agents):
        samples = agents[gt_id]
        by_frame = {sample.frame_id: sample for sample in samples}
        for anchor_index, anchor in enumerate(samples):
            future = select_future(samples, anchor_index)
            if future is None:
                continue
            history_rows = collect_history(samples, by_frame, anchor_index)
            if history_rows is None:
                continue
            windows.append(
                Window(
                    segment_id=segment_id,
                    gt_id=gt_id,
                    anchor_frame=anchor.frame_id,
                    anchor_timestamp=anchor.timestamp,
                    history=features_from_rows(
                        history_rows, anchor.x, anchor.y, anchor.heading
                    ),
                    target=target_from_future(future, anchor.x, anchor.y, anchor.heading),
                    displacement_m=clean_displacement(future, anchor),
                    history_rows=tuple(history_rows),
                    future_rows=tuple(future),
                )
            )
    return windows


def validate_canonical_directory(
    val_dir: Path,
    *,
    manifest_path: Path | None = None,
    expected_manifest: dict[str, str] | None = None,
) -> dict[str, str]:
    """Reject a validation directory that is missing, extra, or hash-changed.

    Returns the segment-id to SHA-256 map of the directory. Non-canonical
    callers should not use this.
    """

    val_paths = discover_ground_truth(val_dir)
    if expected_manifest is not None:
        manifest = {key: value.lower() for key, value in expected_manifest.items()}
    else:
        path = Path(manifest_path) if manifest_path is not None else CANONICAL_MANIFEST
        manifest = load_canonical_manifest(path)
    missing = sorted(set(manifest) - set(val_paths))
    extra = sorted(set(val_paths) - set(manifest))
    if missing or extra:
        raise DatasetError(
            "canonical validation set mismatch: "
            f"missing={missing or '[]'} extra={extra or '[]'}"
        )
    hashes = {segment_id: sha256_file(path) for segment_id, path in val_paths.items()}
    changed = [
        f"{segment_id} (got {hashes[segment_id]}, expected {manifest[segment_id]})"
        for segment_id in sorted(val_paths)
        if hashes[segment_id] != manifest[segment_id]
    ]
    if changed:
        raise DatasetError("canonical validation CSV changed: " + "; ".join(changed))
    return hashes


def _log_exclusion(exclusion: Exclusion) -> None:
    matched = ", ".join(exclusion.matched_val_ids) if exclusion.matched_val_ids else "none"
    LOGGER.warning(
        "excluding training segment %s (%s; matched validation ids: %s)",
        exclusion.train_segment_id,
        exclusion.reason,
        matched,
    )


def load_splits(
    train_dir: Path,
    val_dir: Path,
    *,
    canonical: bool = True,
    manifest_path: Path | None = None,
    expected_manifest: dict[str, str] | None = None,
) -> SplitBundle:
    """Build train/val windows after overlap and canonical-manifest checks.

    Training segments whose id is present in validation are excluded before
    windows are built, and the exclusion is logged. A training file that is
    byte-identical to a validation file under a different name is excluded as
    well. Canonical mode rejects a validation directory that is missing, extra,
    or hash-changed relative to the checked-in manifest. Either split with no
    eligible windows is an error.
    """

    train_paths = discover_ground_truth(train_dir)
    val_paths = discover_ground_truth(val_dir)
    manifest_digest = None
    if canonical:
        if expected_manifest is None and manifest_path is None:
            manifest_digest = sha256_file(CANONICAL_MANIFEST)
        elif manifest_path is not None and expected_manifest is None:
            manifest_digest = sha256_file(manifest_path)
        val_hashes = validate_canonical_directory(
            val_dir, manifest_path=manifest_path, expected_manifest=expected_manifest
        )
    else:
        val_hashes = {segment_id: sha256_file(path) for segment_id, path in val_paths.items()}

    val_files = [
        SplitFiles(segment_id, val_paths[segment_id], val_hashes[segment_id])
        for segment_id in sorted(val_paths)
    ]
    hash_to_val: dict[str, list[str]] = {}
    for entry in val_files:
        hash_to_val.setdefault(entry.sha256, []).append(entry.segment_id)

    exclusions: list[Exclusion] = []
    eligible: dict[str, Path] = {}
    train_hashes: dict[str, str] = {}
    for segment_id in sorted(train_paths):
        path = train_paths[segment_id]
        digest = sha256_file(path)
        train_hashes[segment_id] = digest
        reasons = []
        matched: list[str] = []
        if segment_id in val_paths:
            reasons.append("segment id is present in validation")
            matched.append(segment_id)
        same_bytes = [val_id for val_id in hash_to_val.get(digest, []) if val_id != segment_id]
        if same_bytes:
            reasons.append("byte-identical to a validation file under a different name")
            matched.extend(same_bytes)
        if reasons:
            exclusion = Exclusion(segment_id, "; ".join(reasons), tuple(dict.fromkeys(matched)))
            exclusions.append(exclusion)
            _log_exclusion(exclusion)
            continue
        eligible[segment_id] = path

    if not eligible:
        raise DatasetError(f"{train_dir}: no eligible training segments after exclusions")

    train_files = [
        SplitFiles(segment_id, eligible[segment_id], train_hashes[segment_id])
        for segment_id in sorted(eligible)
    ]
    train_windows: list[Window] = []
    for entry in train_files:
        train_windows.extend(
            build_windows(entry.segment_id, load_ground_truth(entry.path, entry.segment_id))
        )
    val_windows: list[Window] = []
    for entry in val_files:
        val_windows.extend(
            build_windows(entry.segment_id, load_ground_truth(entry.path, entry.segment_id))
        )
    if not train_windows:
        raise DatasetError(f"{train_dir}: no eligible training windows after exclusions")
    if not val_windows:
        raise DatasetError(f"{val_dir}: no eligible validation windows")

    prepared = PreparedSplit(
        train_files=train_files,
        val_files=val_files,
        exclusions=exclusions,
        canonical=canonical,
        manifest_sha256=manifest_digest,
    )
    return SplitBundle(train_windows, val_windows, prepared)


def augment_window(
    window: Window,
    rng: np.random.Generator,
    *,
    position_jitter_m: float = DEFAULT_POSITION_JITTER_M,
    yaw_jitter_rad: float = DEFAULT_YAW_JITTER_RAD,
    reflect_prob: float = DEFAULT_REFLECT_PROB,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only jitter and lateral reflection.

    Valid history positions and headings, including the anchor, are jittered.
    Features are recomputed from the perturbed anchor. The clean world-frame
    future is then expressed in that same perturbed frame. With ``reflect_prob``,
    both history and target are reflected laterally. Mask and padding stay
    unchanged. Noise levels are heuristics, not measured tracker error.
    """

    if position_jitter_m < 0.0 or yaw_jitter_rad < 0.0:
        raise DatasetError("jitter magnitudes must be nonnegative")
    if not 0.0 <= reflect_prob <= 1.0:
        raise DatasetError("reflect probability must be in [0, 1]")

    rows = []
    for sample in window.history_rows:
        dx, dy = rng.normal(0.0, position_jitter_m, size=2) if position_jitter_m > 0.0 else (0.0, 0.0)
        dyaw = float(rng.normal(0.0, yaw_jitter_rad)) if yaw_jitter_rad > 0.0 else 0.0
        rows.append(
            Sample(
                sample.frame_id,
                sample.timestamp,
                sample.x + float(dx),
                sample.y + float(dy),
                sample.heading + dyaw,
            )
        )
    anchor = rows[-1]
    history = features_from_rows(rows, anchor.x, anchor.y, anchor.heading)
    target = target_from_future(list(window.future_rows), anchor.x, anchor.y, anchor.heading)
    if rng.random() < reflect_prob:
        valid = history[:, CHANNEL_VALID] > 0.0
        history[valid, CHANNEL_Y] *= np.float32(-1.0)
        history[valid, CHANNEL_VY] *= np.float32(-1.0)
        history[valid, CHANNEL_SIN] *= np.float32(-1.0)
        target = target.copy()
        target[:, 1] *= np.float32(-1.0)
    return history, target


class TrajectoryWindowDataset(Dataset):
    """Indexed windows. Augmentation, when enabled, is reapplied every read.

    ``set_epoch`` changes the augmentation stream. Each index draws from a
    ``SeedSequence`` of ``(seed, epoch, index)``, so worker scheduling does not
    change which noise a given example sees.
    """

    def __init__(
        self,
        windows: list[Window],
        *,
        augment: bool = False,
        seed: int = 0,
        position_jitter_m: float = DEFAULT_POSITION_JITTER_M,
        yaw_jitter_rad: float = DEFAULT_YAW_JITTER_RAD,
        reflect_prob: float = DEFAULT_REFLECT_PROB,
    ) -> None:
        if not windows:
            raise DatasetError("TrajectoryWindowDataset requires at least one window")
        self.windows = list(windows)
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self.position_jitter_m = float(position_jitter_m)
        self.yaw_jitter_rad = float(yaw_jitter_rad)
        self.reflect_prob = float(reflect_prob)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        window = self.windows[index]
        if self.augment:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch, index])))
            history, target = augment_window(
                window,
                rng,
                position_jitter_m=self.position_jitter_m,
                yaw_jitter_rad=self.yaw_jitter_rad,
                reflect_prob=self.reflect_prob,
            )
        else:
            history = window.history
            target = window.target
        return {
            "history": torch.from_numpy(np.array(history, dtype=np.float32, copy=True)),
            "target": torch.from_numpy(np.array(target, dtype=np.float32, copy=True)),
            "displacement_m": torch.tensor(window.displacement_m, dtype=torch.float64),
            "segment_id": window.segment_id,
            "gt_id": window.gt_id,
            "anchor_frame": window.anchor_frame,
        }


def provenance_dict(bundle: SplitBundle, train_dir: Path, val_dir: Path) -> dict:
    prepared = bundle.prepared
    return {
        "train_dir": str(Path(train_dir)),
        "val_dir": str(Path(val_dir)),
        "canonical": prepared.canonical,
        "manifest_sha256": prepared.manifest_sha256,
        "train_files": [
            {"segment_id": entry.segment_id, "sha256": entry.sha256, "path": str(entry.path)}
            for entry in prepared.train_files
        ],
        "val_files": [
            {"segment_id": entry.segment_id, "sha256": entry.sha256, "path": str(entry.path)}
            for entry in prepared.val_files
        ],
        "exclusions": [
            {
                "train_segment_id": entry.train_segment_id,
                "reason": entry.reason,
                "matched_val_ids": list(entry.matched_val_ids),
            }
            for entry in prepared.exclusions
        ],
        "train_windows": len(bundle.train_windows),
        "val_windows": len(bundle.val_windows),
    }
