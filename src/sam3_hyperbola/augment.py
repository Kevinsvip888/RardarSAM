"""Conservative radargram augmentations.

Transforms are implemented with NumPy/OpenCV rather than a heavy augmentation
framework.  The key safety rule is simple: any geometric transform is applied to
both the radargram and all instance masks with identical parameters; intensity
transforms are applied only to the radargram image.
"""
from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image

from sam3_hyperbola.config import AugmentationConfig


def _pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    """Convert any PIL image to an RGB uint8 NumPy array."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _pil_mask_to_array(mask: Image.Image) -> np.ndarray:
    """Convert a PIL mask to a binary uint8 array with values 0/255."""
    return (np.asarray(mask.convert("L"), dtype=np.uint8) > 0).astype(np.uint8) * 255


def _array_to_pil_image(array: np.ndarray) -> Image.Image:
    """Convert an RGB array back to PIL."""
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _array_to_pil_mask(array: np.ndarray) -> Image.Image:
    """Convert a binary-like array back to a single-channel PIL mask."""
    return Image.fromarray((array > 0).astype(np.uint8) * 255)


def _random_shift_scale_matrix(width: int, height: int, cfg: AugmentationConfig) -> np.ndarray:
    """Create a small center-scale + translation affine transform."""
    dx = random.uniform(-cfg.shift_limit, cfg.shift_limit) * width
    dy = random.uniform(-cfg.shift_limit, cfg.shift_limit) * height
    scale = 1.0 + random.uniform(-cfg.scale_limit, cfg.scale_limit)
    center_x, center_y = width / 2.0, height / 2.0
    matrix = cv2.getRotationMatrix2D((center_x, center_y), angle=0.0, scale=scale)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    return matrix.astype(np.float32)


def _clamp_probability(value: float, name: str) -> float:
    """Clamp user-provided probabilities to [0, 1] and fail loudly on NaN."""
    if np.isnan(value):
        raise ValueError(f"{name} cannot be NaN")
    return float(min(1.0, max(0.0, value)))


def apply_training_augmentation(
    image: Image.Image,
    masks: list[Image.Image],
    cfg: AugmentationConfig | None,
) -> tuple[Image.Image, list[Image.Image]]:
    """Apply safe training augmentation to one image and its masks."""
    if cfg is None or not cfg.enabled:
        return image, masks

    image_np = _pil_to_rgb_array(image)
    mask_arrays = [_pil_mask_to_array(mask) for mask in masks]
    height, width = image_np.shape[:2]

    if random.random() < _clamp_probability(cfg.horizontal_flip_p, "horizontal_flip_p"):
        image_np = np.ascontiguousarray(image_np[:, ::-1, :])
        mask_arrays = [np.ascontiguousarray(mask[:, ::-1]) for mask in mask_arrays]

    if random.random() < _clamp_probability(cfg.shift_scale_p, "shift_scale_p"):
        matrix = _random_shift_scale_matrix(width=width, height=height, cfg=cfg)
        image_np = cv2.warpAffine(
            image_np,
            matrix,
            dsize=(width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask_arrays = [
            cv2.warpAffine(
                mask,
                matrix,
                dsize=(width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for mask in mask_arrays
        ]

    image_float = image_np.astype(np.float32) / 255.0

    if random.random() < _clamp_probability(cfg.brightness_contrast_p, "brightness_contrast_p"):
        brightness = random.uniform(-cfg.brightness_limit, cfg.brightness_limit)
        contrast = 1.0 + random.uniform(-cfg.contrast_limit, cfg.contrast_limit)
        image_float = np.clip((image_float - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    if random.random() < _clamp_probability(cfg.gamma_p, "gamma_p"):
        gamma = random.uniform(float(cfg.gamma_limit[0]), float(cfg.gamma_limit[1]))
        image_float = np.clip(image_float, 1e-6, 1.0) ** gamma

    if random.random() < _clamp_probability(cfg.gaussian_noise_p, "gaussian_noise_p"):
        std = random.uniform(float(cfg.noise_std_limit[0]), float(cfg.noise_std_limit[1]))
        noise = np.random.normal(0.0, std, image_float.shape).astype(np.float32)
        image_float = np.clip(image_float + noise, 0.0, 1.0)

    image_np = (image_float * 255.0).astype(np.uint8)

    if random.random() < _clamp_probability(cfg.gaussian_blur_p, "gaussian_blur_p"):
        kernel = int(cfg.blur_kernel_size)
        if kernel % 2 == 0:
            kernel += 1
        kernel = max(3, kernel)
        image_np = cv2.GaussianBlur(image_np, (kernel, kernel), sigmaX=0.0)

    return _array_to_pil_image(image_np), [_array_to_pil_mask(mask) for mask in mask_arrays]
