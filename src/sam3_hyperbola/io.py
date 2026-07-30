"""Prediction output helpers.

The prediction script writes masks, overlays, per-instance coordinate CSV files,
and a small JSON manifest.  All coordinates are in the original image pixel
system because this project feeds full-size PIL images to the SAM3 processor and
resizes logits back to the original mask size before saving.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def save_binary_png(mask: np.ndarray, path: str | Path) -> None:
    """Save a binary mask as a 0/255 PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.asarray(mask) > 0).astype(np.uint8) * 255
    Image.fromarray(array).save(path)


def save_overlay(image: Image.Image, mask: np.ndarray, path: str | Path, alpha: float = 0.45) -> None:
    """Save a red translucent mask overlay on the radargram image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = np.asarray(image.convert("RGB"), dtype=np.uint8)
    overlay = base.copy()
    color = np.array([255, 0, 0], dtype=np.float32)
    foreground = np.asarray(mask) > 0
    if foreground.any():
        overlay_float = overlay.astype(np.float32)
        overlay_float[foreground] = (1.0 - alpha) * overlay_float[foreground] + alpha * color
        overlay = np.clip(overlay_float, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(path)


def save_pixel_coordinates(mask: np.ndarray, path: str | Path) -> None:
    """Save all foreground pixel coordinates as ``x,y`` rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y"])
        writer.writerows(zip(xs.tolist(), ys.tolist()))


def mask_to_box(mask: np.ndarray) -> list[int] | None:
    """Return [x1, y1, x2, y2] for a binary mask, or None if empty."""
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def save_prediction_bundle(
    image: Image.Image,
    semantic_mask: np.ndarray,
    instance_masks: list[np.ndarray],
    output_dir: str | Path,
    image_id: str,
    metadata: dict | None = None,
) -> None:
    """Save one image's full prediction package."""
    case_dir = Path(output_dir) / image_id
    case_dir.mkdir(parents=True, exist_ok=True)

    save_binary_png(semantic_mask, case_dir / "mask_all_pred.png")
    save_overlay(image, semantic_mask, case_dir / "overlay.png")

    objects_dir = case_dir / "objects"
    coords_dir = case_dir / "coordinates"
    objects: list[dict] = []
    for idx, mask in enumerate(instance_masks, start=1):
        mask_name = f"object_{idx:03d}_pred.png"
        coord_name = f"object_{idx:03d}_pixels.csv"
        save_binary_png(mask, objects_dir / mask_name)
        save_pixel_coordinates(mask, coords_dir / coord_name)
        objects.append(
            {
                "id": idx,
                "mask": f"objects/{mask_name}",
                "coordinates": f"coordinates/{coord_name}",
                "bbox_xyxy": mask_to_box(mask),
                "area_pixels": int((np.asarray(mask) > 0).sum()),
            }
        )

    payload = {
        "image_id": image_id,
        "original_image_size": {"width": image.width, "height": image.height},
        "num_instances": len(instance_masks),
        "coordinate_system": "original_image_pixels",
        "semantic_mask": "mask_all_pred.png",
        "overlay": "overlay.png",
        "objects": objects,
        "metadata": metadata or {},
    }
    (case_dir / "prediction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
