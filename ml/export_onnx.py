"""Export the selected checkpoint as one self-contained ONNX opset-17 graph.

The graph is inference only. Preprocessing, the training loss, and world-frame
reconstruction stay outside it. The zero GRU initial state is built from the
runtime batch dimension inside ``HistoryPredictor.encode``.

Tested exporter configuration, torch 2.15.0:

* ``dynamo=False`` (legacy TorchScript exporter; the 2.9+ dynamo default is not
  the pinned path)
* ``opset_version=17``
* ``do_constant_folding=True``
* ``external_data=False``
* ``training=EVAL``
* example batch size 1, with ``dynamic_axes`` on axis 0 only
* initial state produced in the module, not passed as an extra ONNX input

That combination was checked with ``nn.GRU`` at opset 17. The exported initial
state is ``Shape(history) -> Gather(batch) -> ConstantOfShape``, then sliced
per layer. It is not an initializer whose leading dimension is the example
batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.checkpoint import load_checkpoint, predictor_from_checkpoint
from ml.constants import (
    CHANNEL_VALID,
    FEATURE_DIM,
    FUTURE_STEPS,
    HISTORY_STEPS,
    MOVING_DISPLACEMENT_M,
    NUM_MODES,
    ONNX_INPUT_NAME,
    ONNX_OPSET,
    ONNX_PROB_NAME,
    ONNX_TRAJ_NAME,
    PARITY_ATOL,
    PARITY_RTOL,
)
from ml.dataset import (
    DatasetError,
    Window,
    build_windows,
    discover_ground_truth,
    load_canonical_manifest,
    load_ground_truth,
    validate_canonical_directory,
)
from ml.model import HistoryPredictor, InferenceModel

# High-displacement regression window. Clean anchor-to-final displacement is
# about 67 m, so trajectory coordinates sit where one float32 ULP is several
# micrometers. Parity must include this anchor at batch 1 and in a larger batch.
REQUIRED_PARITY_WINDOW = (
    "10203656353524179475_7625_000_7645_000",
    "XKFDjHhG0sIsQe0Jt89qJg",
    79,
)
# float32 values in [32, 64) have ULP 2^(5-23). Five of those ULPs are the
# 1.9e-5 m budget cited for BLAS/GRU reduction-order noise.
FLOAT32_ULP_32_TO_64_M = 2.0 ** (5 - 23)
FIVE_FLOAT32_ULPS_M = 5.0 * FLOAT32_ULP_32_TO_64_M


class ExportError(RuntimeError):
    """ONNX export or parity verification failed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_model(model: HistoryPredictor, destination: Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wrapper = InferenceModel(model).cpu().eval()
    example = torch.zeros(1, HISTORY_STEPS, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (example,),
        str(destination),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_TRAJ_NAME, ONNX_PROB_NAME],
        dynamic_axes={
            ONNX_INPUT_NAME: {0: "batch"},
            ONNX_TRAJ_NAME: {0: "batch"},
            ONNX_PROB_NAME: {0: "batch"},
        },
        opset_version=ONNX_OPSET,
        dynamo=False,
        do_constant_folding=True,
        external_data=False,
        training=torch.onnx.TrainingMode.EVAL,
        export_params=True,
    )


def _producer(graph, value_name: str):
    for node in graph.node:
        if value_name in node.output:
            return node
    return None


def assert_initial_state_tracks_runtime_batch(model: onnx.ModelProto) -> None:
    """Fail if a GRU initial state is an initializer sized from the example batch."""

    graph = model.graph
    initializer_names = {item.name for item in graph.initializer}
    gru_nodes = [node for node in graph.node if node.op_type == "GRU"]
    if not gru_nodes:
        raise ExportError("exported graph has no GRU node")
    for node in gru_nodes:
        if len(node.input) < 6 or not node.input[5]:
            raise ExportError(f"GRU {node.name} has no initial_h input; runtime batch is not explicit")
        initial = node.input[5]
        if initial in initializer_names:
            raise ExportError(f"GRU initial_h {initial} is an initializer, so the example batch may be baked in")
        seen = set()
        stack = [initial]
        reached_shape = False
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            producer = _producer(graph, current)
            if producer is None:
                continue
            if producer.op_type == "Shape" and ONNX_INPUT_NAME in producer.input:
                reached_shape = True
            stack.extend(item for item in producer.input if item)
        if not reached_shape:
            raise ExportError(
                f"GRU initial_h {initial} does not derive from Shape({ONNX_INPUT_NAME})"
            )
    for initializer in graph.initializer:
        dims = list(initializer.dims)
        if dims and dims[0] == 1 and any(token in initializer.name.lower() for token in ("hidden", "h0")):
            raise ExportError(f"initializer {initializer.name} looks like a baked batch-1 hidden state")


@dataclass(frozen=True)
class ParityCase:
    """One verification row and enough identity to prove stratification."""

    history: np.ndarray
    kind: str
    segment_id: str | None = None
    gt_id: str | None = None
    anchor_frame: int | None = None
    displacement_m: float | None = None
    required: bool = False

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "segment_id": self.segment_id,
            "gt_id": self.gt_id,
            "anchor_frame": self.anchor_frame,
            "displacement_m": self.displacement_m,
            "required": self.required,
        }


@dataclass
class ParityReport:
    max_abs_trajectories: float
    max_rel_trajectories: float
    max_abs_mode_probs: float
    cases: list


def window_key(window: Window) -> tuple:
    return (window.segment_id, window.gt_id, window.anchor_frame)


def stratum_indices(count: int, picks: int) -> list[int]:
    """Deterministic interior samples. One pick is the median, not index 0.

    The rejected sampler took the first N windows in segment-sorted order, which
    only ever saw the earliest anchors of the first files. Even spacing, with a
    single pick at the middle index, walks the stratum instead.
    """

    if count < 1:
        raise ExportError("cannot sample an empty stratum")
    if picks < 1:
        raise ExportError("per-stratum sample count must be positive")
    if picks == 1 or count == 1:
        return [count // 2]
    chosen = []
    for index in range(picks):
        slot = int(round(index * (count - 1) / (picks - 1)))
        if slot not in chosen:
            chosen.append(slot)
    return chosen


def select_stratified_windows(
    windows: list[Window],
    *,
    expected_segments: list[str],
    per_stratum: int,
    require_named: bool,
) -> list[Window]:
    """One or more windows from every segment x {stationary, moving} bucket.

    Stationary is clean displacement ``<= 1.0 m``. Moving is strictly greater.
    The named high-displacement anchor is always included when
    ``require_named`` is set, even if the stratum sample would have missed it.
    """

    if per_stratum < 1:
        raise ExportError("per-stratum sample count must be positive")
    grouped: dict[str, list[Window]] = {segment_id: [] for segment_id in expected_segments}
    for window in windows:
        grouped.setdefault(window.segment_id, []).append(window)
    missing = [segment_id for segment_id in expected_segments if not grouped.get(segment_id)]
    if missing:
        raise ExportError(f"stratified sampler missing segments: {missing}")

    selected: list[Window] = []
    seen = set()
    for segment_id in expected_segments:
        ordered = sorted(grouped[segment_id], key=window_key)
        buckets = {
            "stationary": [item for item in ordered if item.displacement_m <= MOVING_DISPLACEMENT_M],
            "moving": [item for item in ordered if item.displacement_m > MOVING_DISPLACEMENT_M],
        }
        for kind, bucket in buckets.items():
            if not bucket:
                raise ExportError(
                    f"segment {segment_id} has no {kind} windows "
                    f"(displacement threshold {MOVING_DISPLACEMENT_M} m)"
                )
            for index in stratum_indices(len(bucket), per_stratum):
                window = bucket[index]
                if window_key(window) in seen:
                    continue
                seen.add(window_key(window))
                selected.append(window)

    matches = [window for window in windows if window_key(window) == REQUIRED_PARITY_WINDOW]
    if require_named and len(matches) != 1:
        raise ExportError(
            "required parity window "
            f"{REQUIRED_PARITY_WINDOW[0]} agent {REQUIRED_PARITY_WINDOW[1]} "
            f"frame {REQUIRED_PARITY_WINDOW[2]} matched {len(matches)} windows"
        )
    if len(matches) == 1 and window_key(matches[0]) not in seen:
        selected.append(matches[0])
    return selected


def case_from_window(window: Window, kind: str) -> ParityCase:
    return ParityCase(
        history=np.array(window.history, dtype=np.float32, copy=True),
        kind=kind,
        segment_id=window.segment_id,
        gt_id=window.gt_id,
        anchor_frame=window.anchor_frame,
        displacement_m=window.displacement_m,
        required=window_key(window) == REQUIRED_PARITY_WINDOW,
    )


def load_validation_windows(val_dir: Path, *, canonical: bool) -> tuple[list[Window], list[str]]:
    if canonical:
        validate_canonical_directory(val_dir)
        expected = list(load_canonical_manifest())
    else:
        expected = []
    discovered = discover_ground_truth(val_dir)
    if not expected:
        expected = sorted(discovered)
    windows: list[Window] = []
    for segment_id in expected:
        path = discovered.get(segment_id)
        if path is None:
            raise ExportError(f"{val_dir}: missing segment {segment_id}")
        windows.extend(build_windows(segment_id, load_ground_truth(path, segment_id)))
    if not windows:
        raise DatasetError(f"{val_dir}: no eligible validation windows for export verification")
    return windows, expected


def stratified_cases(val_dir: Path, *, canonical: bool, per_stratum: int) -> list[ParityCase]:
    windows, expected = load_validation_windows(val_dir, canonical=canonical)
    chosen = select_stratified_windows(
        windows,
        expected_segments=expected,
        per_stratum=per_stratum,
        require_named=canonical,
    )
    cases = []
    for window in chosen:
        kind = "moving" if window.displacement_m > MOVING_DISPLACEMENT_M else "stationary"
        cases.append(case_from_window(window, kind))
    if canonical and not any(case.required for case in cases):
        raise ExportError("stratified sample dropped the required high-displacement window")
    return cases


def synthetic_histories() -> list[np.ndarray]:
    """Padded, full, stationary, and moving inputs. Values are local-frame features."""

    padded = np.zeros((HISTORY_STEPS, FEATURE_DIM), dtype=np.float32)
    padded[-3:, CHANNEL_VALID] = 1.0
    padded[-1, 0] = 0.0
    padded[-2, 0] = -0.4
    padded[-3, 0] = -0.8
    padded[-2, 2] = 4.0
    padded[-1, 2] = 4.0
    padded[-3:, 4] = 1.0

    full = np.zeros((HISTORY_STEPS, FEATURE_DIM), dtype=np.float32)
    for index in range(HISTORY_STEPS):
        full[index, 0] = -0.5 * (HISTORY_STEPS - 1 - index)
        full[index, 2] = 5.0
        full[index, 4] = 1.0
        full[index, 6] = 1.0

    stationary = np.zeros((HISTORY_STEPS, FEATURE_DIM), dtype=np.float32)
    stationary[:, 4] = 1.0
    stationary[:, 6] = 1.0

    moving = full.copy()
    moving[:, 1] = np.linspace(-1.0, 0.0, HISTORY_STEPS).astype(np.float32)
    moving[:, 3] = np.float32(1.0)
    moving[0, 3] = 0.0
    return [padded, full, stationary, moving]


def trajectory_deltas(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float, bool]:
    """Absolute and relative maxima, plus the float32-safe allclose gate.

    Relative error uses the larger magnitude at each coordinate, floored so a
    near-zero coordinate does not inflate the ratio. The gate is
    ``allclose(atol=1e-5, rtol=1e-5)``. It is not ``max_abs < 1e-5``. Count
    float32 ULPs with ``spacing`` at the predicted coordinate, not at a
    ground-truth displacement. A few ULPs are consistent with reduction-order
    differences between the two runtimes; that is not a proven root cause.
    """

    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    scale = np.maximum(np.abs(reference.astype(np.float64)), np.abs(candidate.astype(np.float64)))
    relative = difference / np.maximum(scale, 1e-6)
    close = bool(np.allclose(candidate, reference, rtol=PARITY_RTOL, atol=PARITY_ATOL, equal_nan=False))
    return float(np.max(difference)), float(np.max(relative)), close


def mode_prob_delta(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, bool]:
    """Strict absolute gate. Equality at 1e-5 fails; the threshold is not relaxed."""

    delta = float(np.max(np.abs(candidate.astype(np.float64) - reference.astype(np.float64))))
    return delta, delta < PARITY_ATOL


def parity_tolerance_note() -> str:
    """Gates only. Measured ULP counts belong with the coordinate that produced them."""

    return (
        f"trajectory gate is np.allclose atol={PARITY_ATOL:.8g} rtol={PARITY_RTOL:.8g}; "
        f"the original absolute-only trajectory gate (max_abs < {PARITY_ATOL:.8g}) is not "
        f"what passed. mode_probs gate is strict max_abs < {PARITY_ATOL:.8g}. "
        "Count float32 ULPs at the predicted coordinate, not at a ground-truth "
        "displacement. A few ULPs are consistent with float32 reduction-order "
        "differences, not a proven root cause."
    )


def float32_ulps(delta_m: float, predicted_m: float) -> float:
    """How many float32 ULPs ``delta_m`` is at a predicted coordinate."""

    spacing = float(np.spacing(np.float32(predicted_m)))
    if spacing == 0.0:
        raise ExportError(f"float32 spacing at {predicted_m} is zero")
    return delta_m / spacing


def onnx_schema() -> dict:
    """Programmatic tensor contract for the Phase 4.3 C++ loader."""

    return {
        "opset": ONNX_OPSET,
        "inputs": {
            ONNX_INPUT_NAME: {"dtype": "float32", "shape": ["batch", HISTORY_STEPS, FEATURE_DIM]},
        },
        "outputs": {
            ONNX_TRAJ_NAME: {"dtype": "float32", "shape": ["batch", NUM_MODES, FUTURE_STEPS, 2]},
            ONNX_PROB_NAME: {"dtype": "float32", "shape": ["batch", NUM_MODES]},
        },
    }


def _check_names_and_sums(session, outputs, batch: int) -> None:
    inputs = session.get_inputs()
    result_names = [item.name for item in session.get_outputs()]
    if [item.name for item in inputs] != [ONNX_INPUT_NAME]:
        raise ExportError(f"unexpected ONNX inputs: {[item.name for item in inputs]}")
    if result_names != [ONNX_TRAJ_NAME, ONNX_PROB_NAME]:
        raise ExportError(f"unexpected ONNX outputs: {result_names}")
    trajectories, probabilities = outputs
    if trajectories.dtype != np.float32 or probabilities.dtype != np.float32:
        raise ExportError("ONNX outputs must be float32")
    if trajectories.shape != (batch, NUM_MODES, FUTURE_STEPS, 2):
        raise ExportError(f"trajectories shape {trajectories.shape} != {(batch, NUM_MODES, FUTURE_STEPS, 2)}")
    if probabilities.shape != (batch, NUM_MODES):
        raise ExportError(f"mode_probs shape {probabilities.shape} != {(batch, NUM_MODES)}")
    if not np.isfinite(trajectories).all() or not np.isfinite(probabilities).all():
        raise ExportError("ONNX outputs are not finite")
    sums = probabilities.sum(axis=1)
    if np.max(np.abs(sums - 1.0)) > 1e-5:
        raise ExportError(f"mode probability rows do not sum to 1 (max abs error {np.max(np.abs(sums - 1.0))})")


def assert_required_window_coverage(cases: list[ParityCase], batches: list[np.ndarray]) -> None:
    """The named anchor must be scored alone and inside a batch larger than 1."""

    required = [case for case in cases if case.required]
    if len(required) != 1:
        raise ExportError(f"expected exactly one required parity window, found {len(required)}")
    history = required[0].history

    def contains(batch: np.ndarray) -> bool:
        return any(np.array_equal(row, history) for row in batch)

    alone = any(batch.shape[0] == 1 and contains(batch) for batch in batches)
    grouped = any(batch.shape[0] > 1 and contains(batch) for batch in batches)
    if not alone or not grouped:
        raise ExportError(
            "required window "
            f"{required[0].segment_id} agent {required[0].gt_id} frame {required[0].anchor_frame} "
            f"batch1={alone} batch_gt1={grouped}"
        )


def batches_from_cases(cases: list[ParityCase], *, require_named: bool) -> list[np.ndarray]:
    if len(cases) < 2:
        raise ExportError("verification needs a batch larger than 1")
    batches = [case.history[None, ...] for case in cases]
    batches.append(np.stack([case.history for case in cases], axis=0))
    if require_named:
        assert_required_window_coverage(cases, batches)
    return batches


def verification_cases(val_dir: Path | None, *, canonical: bool, per_stratum: int) -> list[ParityCase]:
    cases = [
        ParityCase(history=row, kind=kind)
        for row, kind in zip(synthetic_histories(), ("padded", "full", "stationary_synthetic", "moving_synthetic"))
    ]
    if val_dir is not None:
        cases.extend(stratified_cases(val_dir, canonical=canonical, per_stratum=per_stratum))
    return cases


def verify_export(
    onnx_path: Path,
    pytorch_model: HistoryPredictor,
    batches: list[np.ndarray],
    cases: list[ParityCase] | None = None,
) -> ParityReport:
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    assert_initial_state_tracks_runtime_batch(onnx_model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if session.get_providers()[0] != "CPUExecutionProvider":
        raise ExportError(f"expected CPU execution provider, got {session.get_providers()}")

    wrapper = InferenceModel(pytorch_model).cpu().eval()
    max_traj = 0.0
    max_rel = 0.0
    max_prob = 0.0
    for batch in batches:
        if batch.ndim != 3 or batch.shape[1:] != (HISTORY_STEPS, FEATURE_DIM):
            raise ExportError(f"verification batch has shape {batch.shape}")
        tensor = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
        with torch.no_grad():
            torch_traj, torch_prob = wrapper(tensor)
        outputs = session.run(None, {ONNX_INPUT_NAME: tensor.numpy()})
        _check_names_and_sums(session, outputs, batch.shape[0])
        traj_abs, traj_rel, traj_ok = trajectory_deltas(torch_traj.numpy(), outputs[0])
        prob_abs, prob_ok = mode_prob_delta(torch_prob.numpy(), outputs[1])
        max_traj = max(max_traj, traj_abs)
        max_rel = max(max_rel, traj_rel)
        max_prob = max(max_prob, prob_abs)
        print(
            f"parity batch={batch.shape[0]} max_abs_trajectories={traj_abs:.8g} "
            f"max_rel_trajectories={traj_rel:.8g} max_abs_mode_probs={prob_abs:.8g}"
        )
        if not traj_ok or not prob_ok:
            print(
                f"parity maxima trajectories_abs={max(max_traj, traj_abs):.8g} "
                f"trajectories_rel={max(max_rel, traj_rel):.8g} mode_probs={max(max_prob, prob_abs):.8g}"
            )
            print(parity_tolerance_note())
            raise ExportError(
                "ONNX/PyTorch parity failed: "
                f"trajectories allclose={traj_ok} (max_abs={traj_abs}, max_rel={traj_rel}); "
                f"mode_probs max_abs={prob_abs} strict_lt_{PARITY_ATOL}={prob_ok}"
            )
    print(
        f"parity maxima trajectories_abs={max_traj:.8g} trajectories_rel={max_rel:.8g} "
        f"mode_probs={max_prob:.8g}"
    )
    print(parity_tolerance_note())
    if max_traj >= PARITY_ATOL:
        print(
            f"trajectory max_abs {max_traj:.17g} m is at or above {PARITY_ATOL:.8g}. "
            "The absolute-only trajectory gate did not pass. The result was accepted "
            "only because np.allclose(atol=1e-5, rtol=1e-5) passed. Count ULPs at the "
            "predicted coordinate that produced the residual, not at a ground-truth "
            "displacement. A few ULPs are consistent with float32 reduction-order "
            "differences; that is not a proven root cause."
        )
    return ParityReport(max_traj, max_rel, max_prob, list(cases or []))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/history_predictor.onnx"))
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument(
        "--real-windows",
        type=int,
        default=1,
        help="windows per segment and motion stratum; the named high-displacement anchor is always added",
    )
    parser.add_argument(
        "--no-canonical",
        action="store_true",
        help="allow --val-dir to differ from the frozen canonical validation set",
    )
    parser.add_argument(
        "--allow-synthetic-only",
        action="store_true",
        help="do not fail when --val-dir is omitted; synthetic cases still run",
    )
    parser.add_argument(
        "--handoff",
        type=Path,
        default=None,
        help="patch onnx_schema, artifact hash, and parity into this JSON record",
    )
    return parser.parse_args(argv)


def assert_canonical_handoff_coverage(cases: list[ParityCase], batches: list[np.ndarray]) -> None:
    """Reuse the sample and batch checks. Do not draw a second parity set."""

    expected = list(load_canonical_manifest())
    if len(expected) != 5:
        raise ExportError(f"canonical manifest does not have 5 segments: {expected}")
    real = [case for case in cases if case.segment_id is not None]
    covered = {case.segment_id for case in real}
    missing = [segment_id for segment_id in expected if segment_id not in covered]
    if missing or covered != set(expected):
        raise ExportError(f"handoff sample is not the canonical five segments: missing={missing}")
    for segment_id in expected:
        kinds = {case.kind for case in real if case.segment_id == segment_id}
        if "stationary" not in kinds or "moving" not in kinds:
            raise ExportError(f"segment {segment_id} is missing a motion class in the handoff sample: {sorted(kinds)}")
    assert_required_window_coverage(cases, batches)


def reject_unverified_handoff(args: argparse.Namespace) -> str | None:
    """Refuse a handoff record that would not come from a canonical verification.

    Returns an error string, or None when the combination is allowed. Callers
    must check this before exporting or writing any file.
    """

    if args.handoff is None:
        return None
    if args.allow_synthetic_only or args.val_dir is None or args.no_canonical:
        return (
            "--handoff requires --val-dir and canonical validation; "
            "synthetic-only and --no-canonical runs must not write a handoff record"
        )
    return None


def update_handoff(
    path: Path,
    *,
    onnx_path: Path,
    digest: str,
    report: ParityReport,
    cases: list[ParityCase],
    batches: list[np.ndarray],
) -> None:
    assert_canonical_handoff_coverage(cases, batches)
    payload = json.loads(path.read_text(encoding="utf-8"))
    artifacts = payload.setdefault("artifacts", {})
    onnx_record = artifacts.setdefault("onnx", {})
    onnx_record["path"] = str(onnx_path)
    onnx_record["sha256"] = digest
    onnx_record["bytes"] = Path(onnx_path).stat().st_size
    onnx_record["gitignored"] = True
    onnx_record["opset"] = ONNX_OPSET
    onnx_record["self_contained"] = True
    real = [case.as_dict() for case in report.cases if case.segment_id is not None]
    payload["onnx_parity"] = {
        "passed": True,
        "providers": ["CPUExecutionProvider"],
        "trajectory_gate": {
            "allclose_atol": PARITY_ATOL,
            "allclose_rtol": PARITY_RTOL,
            "max_abs": report.max_abs_trajectories,
            "max_rel": report.max_rel_trajectories,
            "note": parity_tolerance_note(),
        },
        "mode_probs_gate": {
            "max_abs_lt": PARITY_ATOL,
            "max_abs": report.max_abs_mode_probs,
        },
        "sampler": (
            "deterministic stratified median (or even spacing) per canonical segment "
            "and motion class, plus the required high-displacement window"
        ),
        "required_window": {
            "segment_id": REQUIRED_PARITY_WINDOW[0],
            "gt_id": REQUIRED_PARITY_WINDOW[1],
            "anchor_frame": REQUIRED_PARITY_WINDOW[2],
            "present_in_batch_1": True,
            "present_in_batch_gt_1": True,
        },
        "real_windows": real,
        "batches": (
            f"1 and {len(report.cases)}, synthetic padded/full/stationary/moving plus "
            f"{len(real)} stratified canonical windows"
        ),
    }
    ordered = {}
    for key, value in payload.items():
        if key == "onnx_parity":
            ordered["onnx_schema"] = onnx_schema()
        if key != "onnx_schema":
            ordered[key] = value
    if "onnx_schema" not in ordered:
        ordered["onnx_schema"] = onnx_schema()
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rejected = reject_unverified_handoff(args)
    if rejected is not None:
        print(f"export_onnx: {rejected}", file=sys.stderr)
        return 2
    if args.val_dir is None and not args.allow_synthetic_only:
        print("export_onnx: pass --val-dir, or --allow-synthetic-only for a smoke export", file=sys.stderr)
        return 2
    if args.real_windows < 1:
        print("export_onnx: --real-windows must be positive", file=sys.stderr)
        return 2
    canonical = not args.no_canonical
    try:
        payload = load_checkpoint(args.checkpoint, map_location="cpu")
        model = predictor_from_checkpoint(payload).cpu().eval()
        export_model(model, args.output)
        cases = verification_cases(
            args.val_dir,
            canonical=canonical and args.val_dir is not None,
            per_stratum=args.real_windows,
        )
        for case in cases:
            if case.segment_id is None:
                continue
            print(
                f"parity case {case.kind} segment={case.segment_id} agent={case.gt_id} "
                f"frame={case.anchor_frame} displacement_m={case.displacement_m:.17g} "
                f"required={case.required}"
            )
        batches = batches_from_cases(cases, require_named=canonical and args.val_dir is not None)
        report = verify_export(args.output, model, batches, cases)
        if args.handoff is not None:
            update_handoff(
                args.handoff,
                onnx_path=args.output,
                digest=sha256_file(args.output),
                report=report,
                cases=cases,
                batches=batches,
            )
    except (DatasetError, ExportError, OSError, ValueError, RuntimeError) as exc:
        print(f"export_onnx: {exc}", file=sys.stderr)
        return 1
    digest = sha256_file(args.output)
    print(f"exported {args.output} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
