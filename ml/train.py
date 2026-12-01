"""Train the Phase 4.2 history predictor.

Checkpoint selection uses pooled validation mean_min_ade. That validation set
is not an independent test set. Augmentation runs only on the training split.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.checkpoint import save_checkpoint
from ml.constants import (
    DEFAULT_CLS_WEIGHT,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_POSITION_JITTER_M,
    DEFAULT_REFLECT_PROB,
    DEFAULT_YAW_JITTER_RAD,
)
from ml.dataset import (
    DatasetError,
    TrajectoryWindowDataset,
    load_splits,
    provenance_dict,
)
from ml.evaluate import evaluate_loader, format_report
from ml.loss import wta_loss
from ml.metrics import format_metric
from ml.model import HistoryPredictor


def seed_everything(seed: int) -> torch.Generator:
    """Seed initialization, shuffling, and augmentation.

    Worker RNGs are reseeded in ``worker_init_fn`` when ``num_workers`` > 0.
    Augmentation itself draws from ``SeedSequence([seed, epoch, index])``, so
    it does not depend on worker scheduling. CUDA kernels and nondeterministic
    atomic reductions are not bit-stable across devices or library builds; the
    tested path records the device actually used.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--val-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--cls-weight", type=float, default=DEFAULT_CLS_WEIGHT)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--position-jitter-m", type=float, default=DEFAULT_POSITION_JITTER_M)
    parser.add_argument("--yaw-jitter-rad", type=float, default=DEFAULT_YAW_JITTER_RAD)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--no-canonical",
        action="store_true",
        help="allow a validation directory that is not the frozen canonical set",
    )
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 1:
        raise DatasetError("--epochs and --batch-size must be positive")
    if not np.isfinite(args.lr) or args.lr <= 0.0:
        raise DatasetError("--lr must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    generator = seed_everything(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    bundle = load_splits(args.train_dir, args.val_dir, canonical=not args.no_canonical)
    provenance = provenance_dict(bundle, args.train_dir, args.val_dir)
    logging.info(
        "windows train=%d val=%d exclusions=%d device=%s",
        len(bundle.train_windows),
        len(bundle.val_windows),
        len(bundle.prepared.exclusions),
        device,
    )

    train_dataset = TrajectoryWindowDataset(
        bundle.train_windows,
        augment=True,
        seed=args.seed,
        position_jitter_m=args.position_jitter_m,
        yaw_jitter_rad=args.yaw_jitter_rad,
        reflect_prob=DEFAULT_REFLECT_PROB,
    )
    val_dataset = TrajectoryWindowDataset(bundle.val_windows, augment=False, seed=args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn if args.num_workers else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = HistoryPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    model_config = {
        "feature_dim": model.feature_dim,
        "proj_size": model.proj_size,
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "num_modes": model.num_modes,
        "future_steps": model.future_steps,
        "history_steps": model.history_steps,
    }
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "cls_weight": args.cls_weight,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "position_jitter_m": args.position_jitter_m,
        "yaw_jitter_rad": args.yaw_jitter_rad,
        "reflect_prob": DEFAULT_REFLECT_PROB,
        "optimizer": "AdamW",
        "schedule": "CosineAnnealingLR",
        "device": str(device),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "history_predictor.pt"
    best_ade = None
    best_epoch = None
    best_summary = None
    expected_segments = [entry.segment_id for entry in bundle.prepared.val_files]

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        win_counts = torch.zeros(model.num_modes, dtype=torch.long)
        total_loss = 0.0
        seen = 0
        for batch in train_loader:
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            trajectories, logits = model(history)
            output = wta_loss(trajectories, logits, target, cls_weight=args.cls_weight)
            output.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            count = history.shape[0]
            total_loss += float(output.total.detach()) * count
            seen += count
            win_counts += output.win_counts.cpu()
        schedule.step()

        pool = evaluate_loader(model, val_loader, device)
        summary = pool.summary(expected_segments)
        mean_ade = summary["all_vehicles"]["mean_min_ade"]
        logging.info(
            "epoch %d loss=%.6f val_mean_min_ade=%s win_counts=%s",
            epoch,
            total_loss / max(seen, 1),
            format_metric(mean_ade),
            win_counts.tolist(),
        )
        improved = best_ade is None or (mean_ade is not None and mean_ade < best_ade)
        if improved:
            best_ade = mean_ade
            best_epoch = epoch
            best_summary = summary
            cpu_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            save_checkpoint(
                best_path,
                {
                    "model_state": cpu_state,
                    "model_config": model_config,
                    "config": config,
                    "seed": args.seed,
                    "selected_epoch": epoch,
                    "selection_metric": "pooled_validation_mean_min_ade",
                    "selection_value": mean_ade,
                    "split_provenance": provenance,
                    "validation_summary": summary,
                    "label": "ground-truth-history validation",
                },
            )
            logging.info("saved checkpoint %s at epoch %d", best_path, epoch)

    if best_summary is None:
        raise DatasetError("training produced no validation score")
    print(format_report(best_summary, checkpoint=str(best_path)))
    print(f"selected_epoch: {best_epoch}")
    return {
        "checkpoint": best_path,
        "selected_epoch": best_epoch,
        "summary": best_summary,
        "provenance": provenance,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        train(args)
    except (DatasetError, OSError, ValueError, RuntimeError) as exc:
        print(f"train: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
