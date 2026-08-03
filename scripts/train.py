#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from omegaconf import OmegaConf

from radarseg_sam3.config_loader import load_merged_config
from radarseg_sam3.processed_dataset import load_processed_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch native SAM 3 hyperbola instance fine-tuning")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--experiment-dir", type=Path, default=None)
    parser.add_argument("--bpe-path", type=Path, default=None)
    parser.add_argument("--initial-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--num-gpus", type=int, default=1)
    return parser.parse_args()


def _require_file(path: str | Path, label: str) -> None:
    if not Path(path).expanduser().is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def main() -> None:
    args = parse_args()
    if args.num_gpus <= 0:
        raise ValueError("--num-gpus must be positive")
    try:
        import sam3  # noqa: F401
        from sam3.train.train import single_node_runner
        from sam3.train.utils.train_utils import register_omegaconf_resolvers
    except ImportError as exc:
        raise RuntimeError(
            "Install facebookresearch/sam3 with its training extras before running this launcher"
        ) from exc

    cfg = load_merged_config(args.config)
    if args.processed_root is not None:
        cfg.paths.processed_root = str(args.processed_root.expanduser().resolve())
    if args.splits_dir is not None:
        cfg.paths.splits_dir = str(args.splits_dir.expanduser().resolve())
    if args.experiment_dir is not None:
        cfg.paths.experiment_log_dir = str(args.experiment_dir.expanduser().resolve())
    if args.bpe_path is not None:
        cfg.paths.bpe_path = str(args.bpe_path.expanduser().resolve())
    if args.initial_checkpoint is not None:
        cfg.paths.initial_checkpoint = str(args.initial_checkpoint.expanduser().resolve())
        cfg.trainer.model.load_from_HF = False
    if args.resume_from is not None:
        cfg.trainer.checkpoint.resume_from = str(args.resume_from.expanduser().resolve())

    # Fail before launching distributed workers when the existing processed data
    # or split files are inconsistent.
    for split in ("train", "val"):
        records = load_processed_records(
            cfg.paths.processed_root,
            cfg.paths.splits_dir,
            split,
            limit=cfg.trainer.data[split].dataset.get("limit_ids"),
            seed=int(cfg.trainer.data[split].dataset.get("seed", 42)),
        )
        if not records:
            raise RuntimeError(f"Processed split is empty: {split}")
    _require_file(str(cfg.paths.bpe_path), "SAM 3 BPE vocabulary")
    if cfg.paths.get("initial_checkpoint"):
        _require_file(str(cfg.paths.initial_checkpoint), "Initial checkpoint")
    if args.resume_from is not None:
        _require_file(args.resume_from, "Resume checkpoint")

    cfg.launcher.gpus_per_node = args.num_gpus
    cfg.launcher.num_nodes = 1
    cfg.submitit.use_cluster = False
    Path(str(cfg.paths.experiment_log_dir)).mkdir(parents=True, exist_ok=True)

    register_omegaconf_resolvers()
    print(OmegaConf.to_yaml(cfg, resolve=True))
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    port = random.randint(int(cfg.submitit.port_range[0]), int(cfg.submitit.port_range[1]))
    single_node_runner(cfg, port)


if __name__ == "__main__":
    main()
