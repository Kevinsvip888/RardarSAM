from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_merged_config(path: str | Path) -> DictConfig:
    """Load a YAML file with an optional relative ``_base_`` config."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    current = OmegaConf.load(path)
    base_value = current.pop("_base_", None)
    if base_value is None:
        return current
    base = load_merged_config(path.parent / str(base_value))
    return OmegaConf.merge(base, current)
