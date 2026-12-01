"""Ground-truth-history validation entry point.

Validation selects the training checkpoint. It is not an independent test set.
These numbers are not tracker-fed and are not Waymo leaderboard scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.checkpoint import load_checkpoint, predictor_from_checkpoint
from ml.constants import RESULT_LABEL
from ml.dataset import (
    DatasetError,
    TrajectoryWindowDataset,
    build_windows,
    discover_ground_truth,
    load_ground_truth,
    sha256_file,
    validate_canonical_directory,
)
from ml.metrics import MetricPool, format_metric


def evaluate_loader(model, loader, device) -> MetricPool:
    model.eval()
    pool = MetricPool()
    with torch.no_grad():
        for batch in loader:
            history = batch["history"].to(device)
            trajectories, _logits = model(history)
            predictions = trajectories.detach().cpu().numpy()
            targets = batch["target"].numpy()
            displacements = batch["displacement_m"].numpy()
            segments = batch["segment_id"]
            for index in range(predictions.shape[0]):
                pool.add(
                    predictions[index],
                    targets[index],
                    float(displacements[index]),
                    segments[index],
                )
    return pool


def validation_windows(val_dir: Path, *, canonical: bool):
    if canonical:
        validate_canonical_directory(val_dir)
    discovered = discover_ground_truth(val_dir)
    windows = []
    for segment_id in sorted(discovered):
        windows.extend(
            build_windows(segment_id, load_ground_truth(discovered[segment_id], segment_id))
        )
    if not windows:
        raise DatasetError(f"{val_dir}: no eligible validation windows")
    return windows, discovered


def format_report(summary: dict, *, checkpoint: str | None = None) -> str:
    lines = [RESULT_LABEL]
    if checkpoint is not None:
        lines.append(f"checkpoint: {checkpoint}")
    lines.append(
        "Neither 27030 examples nor an improvement over 0.540 m is a Phase 4.2 "
        "acceptance criterion. Phase 4.3 compares both predictors on the same "
        "tracker-fed matched anchors."
    )
    for title, key in (
        ("all vehicles", "all_vehicles"),
        ("moving (clean displacement > 1.0 m)", "moving_vehicles"),
    ):
        group = summary[key]
        lines.append(
            f"{title}: evaluated_trajectories={group['evaluated_trajectories']} "
            f"mean_min_ade={format_metric(group['mean_min_ade'])} "
            f"mean_min_fde={format_metric(group['mean_min_fde'])} "
            f"miss_rate={format_metric(group['miss_rate'])}"
        )
    lines.append("validation coverage by segment:")
    for segment_id, group in summary["by_segment"].items():
        lines.append(
            f"  {segment_id}: evaluated_trajectories={group['evaluated_trajectories']} "
            f"mean_min_ade={format_metric(group['mean_min_ade'])} "
            f"mean_min_fde={format_metric(group['mean_min_fde'])} "
            f"miss_rate={format_metric(group['miss_rate'])}"
        )
    return "\n".join(lines)


def run_checkpoint_evaluation(checkpoint: Path, val_dir: Path, *, canonical: bool, batch_size: int, device) -> dict:
    payload = load_checkpoint(checkpoint, map_location="cpu")
    windows, discovered = validation_windows(val_dir, canonical=canonical)
    model = predictor_from_checkpoint(payload).to(device)
    dataset = TrajectoryWindowDataset(windows, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    pool = evaluate_loader(model, loader, device)
    summary = pool.summary(sorted(discovered))
    summary["label"] = RESULT_LABEL
    summary["checkpoint"] = str(checkpoint)
    summary["val_dir"] = str(val_dir)
    summary["val_sha256"] = {
        segment_id: sha256_file(path) for segment_id, path in sorted(discovered.items())
    }
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--val-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu", action="store_true", help="evaluate on CPU even if CUDA is available")
    parser.add_argument(
        "--no-canonical",
        action="store_true",
        help="allow a validation directory that is not the frozen canonical set",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size < 1:
        print("evaluate: --batch-size must be positive", file=sys.stderr)
        return 2
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    try:
        summary = run_checkpoint_evaluation(
            args.checkpoint,
            args.val_dir,
            canonical=not args.no_canonical,
            batch_size=args.batch_size,
            device=device,
        )
    except (OSError, ValueError, RuntimeError, DatasetError) as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 1
    print(format_report(summary, checkpoint=str(args.checkpoint)))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
