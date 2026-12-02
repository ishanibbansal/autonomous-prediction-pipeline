#!/usr/bin/env python3
"""Write CPU ONNX Runtime references for the Phase 4.3 C++ parity tests.

Uses the verified ONNX graph and onnxruntime, not PyTorch. Feature rows are the
Phase 4.2 contract in ml.dataset. World positions are an independent unprojection
of those runtime outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.constants import (
    FEATURE_DIM,
    FUTURE_STEPS,
    HISTORY_STEPS,
    NUM_MODES,
    STEP_SECONDS,
)
from ml.dataset import (
    Sample,
    collect_history,
    features_from_rows,
    load_ground_truth,
    world_xy,
)

EXPECTED_ONNX_SHA256 = "55663e888a3f024d03c2c05e4900496fb69594922b86a42d906d6ce75ea10436"
REQUIRED_SEGMENT = "10203656353524179475_7625_000_7645_000"
REQUIRED_GT = "XKFDjHhG0sIsQe0Jt89qJg"
REQUIRED_FRAME = 79


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f32_hex(values: np.ndarray) -> list[str]:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [format(int(bits), "08x") for bits in flat.view(np.uint32)]


def f64_hex(value: float) -> str:
    bits = np.array([value], dtype=np.float64).view(np.uint64)[0]
    return format(int(bits), "016x")


def session_for(model: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def run_local(session: ort.InferenceSession, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trajectories, probabilities = session.run(
        ["trajectories", "mode_probs"],
        {"history": np.asarray(features, dtype=np.float32)},
    )
    return trajectories, probabilities


def unproject(trajectories: np.ndarray, anchor: Sample) -> tuple[np.ndarray, np.ndarray, float]:
    """Independent world positions. Local float32 is promoted before the rotation."""

    batch, modes, steps, _ = trajectories.shape
    world = np.empty((batch, modes, steps, 2), dtype=np.float64)
    scale = 0.0
    for row in range(batch):
        for mode in range(modes):
            for step in range(steps):
                local_x = float(trajectories[row, mode, step, 0])
                local_y = float(trajectories[row, mode, step, 1])
                scale = max(scale, abs(local_x), abs(local_y))
                world[row, mode, step, 0], world[row, mode, step, 1] = world_xy(
                    local_x, local_y, anchor.x, anchor.y, anchor.heading
                )
    timestamps = np.array(
        [anchor.timestamp + (step + 1) * STEP_SECONDS for step in range(steps)],
        dtype=np.float64,
    )
    return world, timestamps, scale


def write_track(handle, track_id: int, rows: list[Sample], feature: np.ndarray, trajectory: np.ndarray,
                probabilities: np.ndarray, world: np.ndarray, anchor: Sample, scale: float) -> None:
    handle.write(f"track_id {track_id}\n")
    handle.write(f"rows {len(rows)}\n")
    for sample in rows:
        handle.write(
            f"row {sample.frame_id} {f64_hex(sample.timestamp)} {f64_hex(sample.x)} "
            f"{f64_hex(sample.y)} {f64_hex(sample.heading)}\n"
        )
    handle.write(f"features {HISTORY_STEPS * FEATURE_DIM}\n")
    handle.write(" ".join(f32_hex(feature)) + "\n")
    handle.write(f"trajectories {NUM_MODES * FUTURE_STEPS * 2}\n")
    handle.write(" ".join(f32_hex(trajectory)) + "\n")
    handle.write(f"mode_probs {NUM_MODES}\n")
    handle.write(" ".join(f32_hex(probabilities)) + "\n")
    handle.write(f"world {NUM_MODES * FUTURE_STEPS * 2}\n")
    handle.write(" ".join(f64_hex(float(value)) for value in world.reshape(-1)) + "\n")
    handle.write(f"anchor_x {f64_hex(anchor.x)}\n")
    handle.write(f"anchor_y {f64_hex(anchor.y)}\n")
    handle.write(f"anchor_yaw {f64_hex(anchor.heading)}\n")
    handle.write(f"anchor_timestamp {f64_hex(anchor.timestamp)}\n")
    handle.write(f"local_scale {f64_hex(scale)}\n")


def synthetic_rows() -> list[Sample]:
    """Three valid rows, irregular dt, non-zero yaw. Eight feature rows stay padding."""

    # Timestamps stay inside the 0.02 s lookback of the anchor. The middle step is
    # not 0.1 s, so velocity uses the observed dt.
    return [
        Sample(10, 3.0, 1000.5, -20.25, 2.4),
        Sample(11, 3.11, 1000.9, -19.8, -2.8),
        Sample(12, 3.2, 1001.6, -19.1, 0.4),
    ]


def shifted(rows: list[Sample], dx: float, dy: float, dyaw: float) -> list[Sample]:
    return [
        Sample(sample.frame_id, sample.timestamp, sample.x + dx, sample.y + dy, sample.heading + dyaw)
        for sample in rows
    ]


def write_incompatible(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    value_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 4])
    value_out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 4])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "incompatible",
        [value_in],
        [value_out],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model_hash = sha256_file(args.model)
    if model_hash != EXPECTED_ONNX_SHA256:
        raise SystemExit(
            f"{args.model} SHA-256 {model_hash} does not match the verified artifact {EXPECTED_ONNX_SHA256}"
        )
    session = session_for(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    padded_rows = synthetic_rows()
    padded_anchor = padded_rows[-1]
    padded_feature = features_from_rows(
        padded_rows, padded_anchor.x, padded_anchor.y, padded_anchor.heading
    )
    agents = load_ground_truth(args.val_dir / f"{REQUIRED_SEGMENT}_ground_truth.csv")
    real_samples = agents[REQUIRED_GT]
    by_frame = {sample.frame_id: sample for sample in real_samples}
    anchor_index = next(
        index for index, sample in enumerate(real_samples) if sample.frame_id == REQUIRED_FRAME
    )
    real_rows = collect_history(real_samples, by_frame, anchor_index)
    if real_rows is None:
        raise SystemExit("required parity window has no eligible history")
    real_anchor = real_rows[-1]
    real_feature = features_from_rows(real_rows, real_anchor.x, real_anchor.y, real_anchor.heading)

    mixed_rows = [
        shifted(real_rows, 25.0, -4.0, 0.35),
        real_rows,
        shifted(real_rows, -12.0, 6.5, -1.2),
    ]
    mixed_ids = [41, 77, 88]
    mixed_features = [
        features_from_rows(rows, rows[-1].x, rows[-1].y, rows[-1].heading) for rows in mixed_rows
    ]

    cases = [
        ("padded_synthetic", [1], [padded_rows], [padded_feature], None),
        ("real_window", [77], [real_rows], [real_feature], 0),
        ("mixed_batch", mixed_ids, mixed_rows, mixed_features, 1),
    ]

    fixture = args.output_dir / "parity_fixtures.txt"
    with fixture.open("w", encoding="utf-8") as handle:
        handle.write("version 1\n")
        handle.write(f"model_sha256 {model_hash}\n")
        handle.write(f"python_ort_version {ort.__version__}\n")
        handle.write("provider CPUExecutionProvider\n")
        handle.write("intra_op 1\n")
        handle.write("inter_op 1\n")
        handle.write("graph_optimization ORT_ENABLE_ALL\n")
        handle.write("execution_mode ORT_SEQUENTIAL\n")
        handle.write(f"required_segment {REQUIRED_SEGMENT}\n")
        handle.write(f"required_gt {REQUIRED_GT}\n")
        handle.write(f"required_frame {REQUIRED_FRAME}\n")
        handle.write(f"case_count {len(cases)}\n")
        for name, ids, row_sets, features, real_index in cases:
            stacked = np.stack(features, axis=0)
            trajectories, probabilities = run_local(session, stacked)
            handle.write(f"case {name}\n")
            handle.write(f"tracks {len(ids)}\n")
            if real_index is None:
                handle.write("real_index -1\n")
            else:
                handle.write(f"real_index {real_index}\n")
            for index, (track_id, rows, feature) in enumerate(zip(ids, row_sets, features)):
                world, timestamps, scale = unproject(trajectories[index : index + 1], rows[-1])
                write_track(
                    handle,
                    track_id,
                    rows,
                    feature,
                    trajectories[index],
                    probabilities[index],
                    world[0],
                    rows[-1],
                    scale,
                )
                handle.write(f"timestamps {FUTURE_STEPS}\n")
                handle.write(" ".join(f64_hex(float(value)) for value in timestamps) + "\n")
            handle.write("end_case\n")

    write_incompatible(args.output_dir / "incompatible.onnx")
    record = args.output_dir / "python_ort_record.txt"
    record.write_text(
        "\n".join(
            [
                f"model_sha256 {model_hash}",
                f"python_ort_version {ort.__version__}",
                "provider CPUExecutionProvider",
                "intra_op 1",
                "inter_op 1",
                "graph_optimization ORT_ENABLE_ALL",
                "execution_mode ORT_SEQUENTIAL",
                "session_run_names trajectories,mode_probs",
                f"required_window {REQUIRED_SEGMENT} {REQUIRED_GT} frame {REQUIRED_FRAME}",
                f"mixed_real_index 1",
                f"fixture {fixture}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {fixture}")
    print(f"python_ort_version {ort.__version__}")
    print(f"model_sha256 {model_hash}")


if __name__ == "__main__":
    main()
