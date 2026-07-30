"""Prediction post-processing.

SAM3 is fine-tuned primarily as a semantic mask predictor.  For a practical
instance output, the binary semantic mask is split into connected components.
This works well when hyperbolae are separated; if many hyperbolae touch, replace
``semantic_to_instances`` with a domain-specific splitter such as skeletonization
and curve fitting.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label, regionprops


def probability_to_binary_mask(probability: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Threshold a probability map into a {0,1} uint8 mask."""
    return (np.asarray(probability) >= threshold).astype(np.uint8)


def clean_semantic_mask(
    mask: np.ndarray,
    min_component_area: int = 10,
    closing_kernel: int = 3,
) -> np.ndarray:
    """Remove tiny components and optionally close small gaps."""
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    if closing_kernel and closing_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(closing_kernel), int(closing_kernel)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    labeled = label(mask, connectivity=2)
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for region in regionprops(labeled):
        if region.area >= int(min_component_area):
            cleaned[labeled == region.label] = 1
    return cleaned


def semantic_to_instances(
    mask: np.ndarray,
    min_component_area: int = 10,
) -> list[np.ndarray]:
    """Split a binary semantic mask into connected-component instance masks."""
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    labeled = label(mask, connectivity=2)
    instances: list[np.ndarray] = []

    # Sort left-to-right, then top-to-bottom.  Radargrams usually use x as trace
    # index and y as time/depth, so this gives stable object numbering.
    for region in sorted(regionprops(labeled), key=lambda r: (r.bbox[1], r.bbox[0])):
        if region.area < int(min_component_area):
            continue
        instances.append((labeled == region.label).astype(np.uint8))
    return instances
