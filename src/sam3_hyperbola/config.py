"""Configuration dataclasses and YAML loading.

The project intentionally uses small dataclasses instead of a large framework so
that every training option is visible in one file.  A YAML file is loaded into
these dataclasses, unknown keys are rejected, and the resolved configuration is
saved next to each run for reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Paths and dataset loading options.

    The folder layout is the processed layout produced by your existing
    ``radargram_hyperbola_benchmark`` project:

    processed_root/
      images/
      semantic_masks/
      instance_masks/
      annotations/manifest.csv
    """

    processed_root: str = "dataset/processed"
    splits_dir: str = "dataset/splits"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    image_mode: str = "rgb"  # either "rgb" or "grayscale_to_rgb"
    max_instances: int | None = None  # optional cap for memory debugging


@dataclass
class LoraConfigData:
    """LoRA settings used when adapting SAM3.

    ``target_modules`` follows the GeoPlanAgent-style SAM3-LoRA recipe: adapt
    attention projections and MLP projections throughout SAM3's transformer
    subsystems.  ``modules_to_save`` are small output heads trained and saved
    together with the adapter.
    """

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"]
    )
    modules_to_save: list[str] = field(
        default_factory=lambda: ["mask_embedder", "presence_head", "semantic_projection"]
    )


@dataclass
class ModelConfig:
    """SAM3 model and prompt settings."""

    model_id: str = "facebook/sam3"
    prompt: str = "radar hyperbola"
    hf_token_env: str = "HF_TOKEN"
    lora: LoraConfigData = field(default_factory=LoraConfigData)


@dataclass
class TrainingConfig:
    """Optimization and checkpointing settings."""

    output_dir: str = "outputs/sam3_lora_hyperbola"
    epochs: int = 20
    batch_size: int = 1
    grad_accum: int = 4
    num_workers: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.01
    min_lr_factor: float = 0.05
    grad_clip: float = 0.1
    early_stopping_patience: int = 6
    device: str = "auto"  # auto, cuda, mps, cpu
    precision: str = "auto"  # auto, bf16, fp16, fp32
    save_latest: bool = True


@dataclass
class LossConfig:
    """Weights for semantic and optional instance-head supervision.

    The semantic loss is the main path used for final masks.  The instance loss
    is used only when the installed SAM3 implementation exposes ``pred_masks``
    and ``pred_logits`` in its forward output.
    """

    semantic_focal_weight: float = 5.0
    semantic_dice_weight: float = 5.0
    semantic_surface_weight: float = 0.5
    surface_ramp_epochs: int = 15
    instance_focal_weight: float = 5.0
    instance_dice_weight: float = 5.0
    instance_cls_weight: float = 2.0
    instance_presence_weight: float = 1.0
    focal_alpha_semantic: float = 0.6
    focal_gamma_semantic: float = 1.6
    focal_alpha_instance: float = 0.25
    focal_gamma_instance: float = 2.0


@dataclass
class AugmentationConfig:
    """Conservative radargram augmentations.

    Geometry-changing transforms are intentionally limited to horizontal flips
    and small shifts/scales.  Vertical flips, arbitrary rotations, perspective
    warps, and elastic transforms are avoided because they can create physically
    unrealistic GPR geometry.
    """

    enabled: bool = True
    horizontal_flip_p: float = 0.5
    shift_scale_p: float = 0.4
    shift_limit: float = 0.03
    scale_limit: float = 0.05
    brightness_contrast_p: float = 0.5
    brightness_limit: float = 0.12
    contrast_limit: float = 0.12
    gamma_p: float = 0.3
    gamma_limit: tuple[float, float] = (0.90, 1.10)
    gaussian_noise_p: float = 0.3
    noise_std_limit: tuple[float, float] = (0.005, 0.030)
    gaussian_blur_p: float = 0.15
    blur_kernel_size: int = 3


@dataclass
class PostprocessConfig:
    """Threshold and connected-component settings for prediction/evaluation."""

    min_component_area: int = 10
    closing_kernel: int = 3
    threshold: float = 0.5


@dataclass
class Config:
    """Top-level experiment configuration."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)


def _coerce_tuple_if_needed(field_name: str, value: Any) -> Any:
    """YAML stores tuples as lists; convert known range fields back to tuples."""
    if field_name in {"gamma_limit", "noise_std_limit"} and isinstance(value, list):
        if len(value) != 2:
            raise ValueError(f"{field_name} must contain exactly two numbers")
        return (float(value[0]), float(value[1]))
    return value


def _merge_dataclass(instance: Any, values: dict[str, Any], prefix: str = "") -> Any:
    """Recursively merge a YAML mapping into a dataclass instance.

    Unknown fields are rejected immediately.  This avoids silent typos such as
    ``batchsize`` being ignored while training runs with the default value.
    """
    if not isinstance(values, dict):
        raise ValueError(f"Expected mapping for {prefix or instance.__class__.__name__}")

    for key, value in values.items():
        if not hasattr(instance, key):
            where = f"{prefix}.{key}" if prefix else key
            raise ValueError(f"Unknown config field: {where}")

        current = getattr(instance, key)
        child_prefix = f"{prefix}.{key}" if prefix else key
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            setattr(instance, key, _merge_dataclass(current, value, prefix=child_prefix))
        else:
            setattr(instance, key, _coerce_tuple_if_needed(key, value))
    return instance


def _validate_config(config: Config) -> None:
    """Check common configuration mistakes before training starts."""
    if config.data.image_mode not in {"rgb", "grayscale_to_rgb"}:
        raise ValueError("data.image_mode must be either 'rgb' or 'grayscale_to_rgb'")
    if config.training.batch_size < 1:
        raise ValueError("training.batch_size must be >= 1")
    if config.training.grad_accum < 1:
        raise ValueError("training.grad_accum must be >= 1")
    if config.training.epochs < 1:
        raise ValueError("training.epochs must be >= 1")
    if config.training.min_lr_factor < 0:
        raise ValueError("training.min_lr_factor must be non-negative")
    if not (0.0 <= config.postprocess.threshold <= 1.0):
        raise ValueError("postprocess.threshold must be in [0, 1]")
    if not config.model.prompt.strip():
        raise ValueError("model.prompt must be a non-empty text prompt")
    if config.data.max_instances is not None and config.data.max_instances < 1:
        raise ValueError("data.max_instances must be null or a positive integer")


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")

    config = _merge_dataclass(Config(), payload)
    _validate_config(config)
    return config


def save_config(config: Config, path: str | Path) -> None:
    """Write a resolved config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_dict(config), sort_keys=False), encoding="utf-8")


def to_dict(obj: Any) -> Any:
    """Convert nested dataclasses to ordinary YAML/JSON-friendly objects."""
    if hasattr(obj, "__dataclass_fields__"):
        return {key: to_dict(getattr(obj, key)) for key in obj.__dataclass_fields__}
    if isinstance(obj, tuple):
        return [to_dict(item) for item in obj]
    if isinstance(obj, list):
        return [to_dict(item) for item in obj]
    if isinstance(obj, dict):
        return {key: to_dict(value) for key, value in obj.items()}
    return obj
