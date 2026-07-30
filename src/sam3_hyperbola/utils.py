"""Small shared utilities for reproducibility, device selection, and tensors."""
from __future__ import annotations

import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import ContextManager

import numpy as np
import torch


def project_root_from_script(script_file: str | Path) -> Path:
    """Return the project root when called from a file inside ``scripts/``."""
    return Path(script_file).resolve().parents[1]


def add_src_to_path(project_root: str | Path) -> None:
    """Make ``src/`` importable when scripts are run without installing package."""
    import sys

    src = Path(project_root) / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch RNGs and return a DataLoader generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        # Some backends do not expose deterministic controls.  Training can
        # continue; the explicit RNG seeds above still make runs mostly stable.
        pass
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a different NumPy/Python RNG state."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA, then MPS, then CPU."""
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return device


def autocast_context(device: torch.device, precision: str = "auto") -> ContextManager:
    """Return the correct PyTorch autocast context for the selected device.

    ``auto`` follows the safe defaults used by many foundation-model training
    scripts: bf16 on CUDA, fp16 on Apple MPS, and no autocast on CPU.
    """
    precision = (precision or "auto").lower()
    if precision == "fp32" or device.type == "cpu":
        return nullcontext()
    if precision == "auto":
        if device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "mps":
            return torch.amp.autocast("mps", dtype=torch.float16)
        return nullcontext()
    if precision == "bf16":
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.amp.autocast(device.type, dtype=torch.float16)
    raise ValueError(f"Unsupported precision: {precision}")


def get_hf_token(env_name: str = "HF_TOKEN") -> str | None:
    """Read the Hugging Face token from the configured environment variable."""
    return os.environ.get(env_name) or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def move_batch_to_device(inputs: dict, device: torch.device) -> dict:
    """Move all tensor values in a processor batch to the selected device."""
    moved = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
