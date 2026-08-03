#!/usr/bin/env python
"""Fine-tune SAM3 with LoRA adapters on radargram hyperbola masks.

This script supports two common workflows:

1. Fresh training:
   python scripts/train_sam3_lora.py --config configs/sam3_lora.yaml

2. Continue from an existing adapter in output_dir/latest_adapter:
   python scripts/train_sam3_lora.py --config configs/sam3_lora_stage2_instance.yaml --resume

For stage-2 instance-focused training, use an instance metric for checkpoint
selection, for example:
   --best-metric val_instance_mean_matched_iou

The script intentionally keeps optimizer/scheduler resume separate from adapter
resume. If --resume is used and output_dir/latest_adapter exists, the adapter is
loaded. If output_dir/trainer_state.pt also exists, optimizer/scheduler/history
are restored. If trainer_state.pt does not exist, training starts at epoch 0 with
a fresh optimizer, which is what you usually want for a new stage-2 loss setup.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

# Allow this script to be run directly from the project root without installing
# the package in editable mode.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sam3_hyperbola.config import load_config, save_config
from sam3_hyperbola.data import HyperbolaSAM3Dataset, collate_sam3
from sam3_hyperbola.engine import evaluate_model, train_one_epoch
from sam3_hyperbola.modeling import build_sam3_lora_for_training, save_adapter_and_processor
from sam3_hyperbola.utils import resolve_device, seed_everything, seed_worker


DEFAULT_BEST_METRIC = "val_instance_mean_matched_iou"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Load output_dir/latest_adapter if present, and also load "
            "output_dir/trainer_state.pt if present."
        ),
    )
    parser.add_argument(
        "--best-metric",
        type=str,
        default=DEFAULT_BEST_METRIC,
        help=(
            "Validation metric used to select output_dir/best_adapter. "
            "For semantic training use val_semantic_iou. For instance-focused "
            "stage-2 training, val_instance_mean_matched_iou is usually more "
            "stable than val_instance_f1."
        ),
    )
    return parser.parse_args()


def _remove_dir(path: Path) -> None:
    """Delete an existing directory before writing a new adapter checkpoint."""
    if path.exists():
        shutil.rmtree(path)


def _json_dump(path: Path, payload: Any) -> None:
    """Write JSON with indentation and UTF-8 encoding."""
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Move optimizer state tensors to the training device after loading.

    The trainer state is loaded with map_location='cpu' so it can be restored on
    any machine. AdamW state tensors then need to be moved to the same device as
    the model parameters before optimizer.step() is called.
    """
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _save_trainer_state(
    path: Path,
    *,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    best_metric_name: str,
    best_metric: float,
    epochs_without_improvement: int,
    history: list[dict[str, Any]],
) -> None:
    """Persist optimizer/scheduler state so training can resume exactly."""
    torch.save(
        {
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_metric_name": best_metric_name,
            "best_metric": best_metric,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
        },
        path,
    )


def _load_trainer_state_if_available(
    *,
    trainer_state_path: Path,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    requested_metric_name: str,
) -> tuple[int, float, int, list[dict[str, Any]]]:
    """Load trainer state and return start_epoch, best metric, patience, history.

    If the checkpoint was created with a different best metric, we keep the
    optimizer/scheduler/history but reset best_metric and patience. This avoids
    accidentally comparing, for example, an old val_semantic_iou value against a
    new val_instance_mean_matched_iou value.
    """
    print(f"Resuming trainer state: {trainer_state_path}")
    state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)

    optimizer.load_state_dict(state["optimizer"])
    _move_optimizer_state_to_device(optimizer, device)

    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])

    start_epoch = int(state.get("epoch", -1)) + 1
    history = list(state.get("history", []))

    state_metric_name = state.get("best_metric_name")
    if state_metric_name is not None and state_metric_name != requested_metric_name:
        print(
            "Trainer state was saved with a different best metric "
            f"({state_metric_name!r}); resetting best tracking for "
            f"{requested_metric_name!r}."
        )
        return start_epoch, -float("inf"), 0, history

    best_metric = float(state.get("best_metric", -float("inf")))
    epochs_without_improvement = int(state.get("epochs_without_improvement", 0))
    return start_epoch, best_metric, epochs_without_improvement, history


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    device = resolve_device(config.training.device)
    generator = seed_everything(config.seed)

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config_used.yaml")

    # The dataset returns PIL images plus semantic and instance masks in the
    # original radargram coordinate system. SAM3's processor handles image
    # resizing and normalization internally.
    train_dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=config.data.train_split,
        image_mode=config.data.image_mode,
        augmentation=config.augmentation,
        max_instances=config.data.max_instances,
    )
    val_dataset = HyperbolaSAM3Dataset(
        processed_root=config.data.processed_root,
        splits_dir=config.data.splits_dir,
        split=config.data.val_split,
        image_mode=config.data.image_mode,
        augmentation=None,
        max_instances=config.data.max_instances,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=collate_sam3,
        generator=generator,
        worker_init_fn=seed_worker,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(config.training.num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sam3,
    )

    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Output directory: {output_dir}")
    print(f"Best-checkpoint metric: {args.best_metric}")

    latest_dir = output_dir / "latest_adapter"
    best_dir = output_dir / "best_adapter"
    trainer_state_path = output_dir / "trainer_state.pt"

    # Adapter resume and optimizer resume are intentionally separate. This makes
    # stage-2 training easy: copy a trained adapter to output_dir/latest_adapter,
    # delete trainer_state.pt, and run with --resume.
    resume_adapter = latest_dir if args.resume and latest_dir.is_dir() else None
    if args.resume and resume_adapter is not None:
        print(f"Loading adapter weights from: {resume_adapter}")
    elif args.resume:
        print("Resume requested, but latest_adapter was not found. Starting from a fresh adapter.")

    processor, model = build_sam3_lora_for_training(
        config.model,
        device=device,
        resume_adapter_dir=resume_adapter,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found. Check LoRA configuration.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )

    updates_per_epoch = math.ceil(len(train_loader) / max(1, config.training.grad_accum))
    total_optimizer_steps = max(1, updates_per_epoch * config.training.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_optimizer_steps,
        eta_min=config.training.lr * config.training.min_lr_factor,
    )

    start_epoch = 0
    best_metric = -float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    if args.resume and trainer_state_path.is_file():
        (
            start_epoch,
            best_metric,
            epochs_without_improvement,
            history,
        ) = _load_trainer_state_if_available(
            trainer_state_path=trainer_state_path,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            requested_metric_name=args.best_metric,
        )
    elif args.resume:
        print("No trainer_state.pt found; starting with a fresh optimizer/scheduler state.")

    if start_epoch >= config.training.epochs:
        print(
            f"Nothing to train: start_epoch={start_epoch} is already >= "
            f"configured epochs={config.training.epochs}."
        )
        print(f"Done. Best {args.best_metric}={best_metric:.4f}")
        return

    for epoch in range(start_epoch, config.training.epochs):
        train_metrics = train_one_epoch(
            model=model,
            processor=processor,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=device,
            epoch=epoch,
        )
        val_metrics = evaluate_model(
            model=model,
            processor=processor,
            loader=val_loader,
            config=config,
            device=device,
            split_name="val",
        )

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)
        _json_dump(output_dir / "history.json", history)

        if args.best_metric not in val_metrics:
            available = ", ".join(sorted(val_metrics.keys()))
            raise KeyError(
                f"Best metric {args.best_metric!r} was not found in validation metrics. "
                f"Available validation metrics: {available}"
            )

        metric = float(val_metrics[args.best_metric])
        print(json.dumps(row, indent=2))

        improved = metric > best_metric
        if improved:
            best_metric = metric
            epochs_without_improvement = 0

            _remove_dir(best_dir)
            save_adapter_and_processor(model, processor, best_dir)
            _json_dump(output_dir / "best_metrics.json", row)

            print(f"New best {args.best_metric}={best_metric:.4f}. Saved {best_dir}")
        else:
            epochs_without_improvement += 1
            print(
                f"No improvement in {args.best_metric}: "
                f"{metric:.4f} <= best {best_metric:.4f} "
                f"({epochs_without_improvement}/"
                f"{config.training.early_stopping_patience})"
            )

        # Save the latest adapter and trainer state after the best-checkpoint
        # decision, so resume picks up the correct best metric and patience.
        if config.training.save_latest:
            _remove_dir(latest_dir)
            save_adapter_and_processor(model, processor, latest_dir)
            _save_trainer_state(
                trainer_state_path,
                epoch=epoch,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric_name=args.best_metric,
                best_metric=best_metric,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
            )

        if epochs_without_improvement >= config.training.early_stopping_patience:
            print(
                f"Early stopping: no {args.best_metric} improvement for "
                f"{config.training.early_stopping_patience} epochs."
            )
            break

    print(f"Done. Best {args.best_metric}={best_metric:.4f}")


if __name__ == "__main__":
    main()
