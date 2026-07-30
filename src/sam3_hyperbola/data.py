"""Dataset readers for the processed radargram hyperbola benchmark.

The code uses the processed dataset created by your existing benchmark project.
Each radargram image has one directory containing one binary mask per hyperbola
instance.  The semantic target used by SAM3 is the union of those instance masks;
this keeps the main training objective stable while still allowing instance-level
metrics through connected-component splitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from sam3_hyperbola.augment import apply_training_augmentation
from sam3_hyperbola.config import AugmentationConfig


REQUIRED_MANIFEST_COLUMNS = {
    "image_id",
    "image_path",
    "semantic_mask_path",
    "instance_mask_dir",
    "width",
    "height",
    "num_instances",
}


@dataclass(frozen=True)
class SampleRecord:
    """One row from ``annotations/manifest.csv`` with resolved paths."""

    image_id: str
    image_path: Path
    semantic_mask_path: Path
    instance_mask_dir: Path
    width: int
    height: int
    num_instances: int


def load_manifest(processed_root: str | Path) -> pd.DataFrame:
    """Load the processed-dataset manifest and verify required columns."""
    processed_root = Path(processed_root)
    manifest_path = processed_root / "annotations" / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    return df


def read_split_ids(splits_dir: str | Path, split: str) -> list[str]:
    """Read ``train.txt``, ``val.txt``, or ``test.txt`` image IDs."""
    split_path = Path(splits_dir) / f"{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    return [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def filter_manifest_by_split(df: pd.DataFrame, splits_dir: str | Path, split: str) -> pd.DataFrame:
    """Keep only manifest rows whose ``image_id`` appears in the split file."""
    ids = set(read_split_ids(splits_dir, split))
    filtered = df[df["image_id"].astype(str).isin(ids)].copy()
    if filtered.empty:
        raise ValueError(f"No manifest rows matched split '{split}' in {splits_dir}")
    return filtered.reset_index(drop=True)


def row_to_record(row: pd.Series, processed_root: str | Path) -> SampleRecord:
    """Convert one manifest row into a typed record with absolute-ish paths."""
    processed_root = Path(processed_root)
    return SampleRecord(
        image_id=str(row["image_id"]),
        image_path=processed_root / str(row["image_path"]),
        semantic_mask_path=processed_root / str(row["semantic_mask_path"]),
        instance_mask_dir=processed_root / str(row["instance_mask_dir"]),
        width=int(row["width"]),
        height=int(row["height"]),
        num_instances=int(row["num_instances"]),
    )


def mask_pil_to_tensor(mask: Image.Image) -> torch.Tensor:
    """Convert a PIL mask to a float tensor in {0, 1}, shape [H, W]."""
    array = (np.asarray(mask.convert("L"), dtype=np.uint8) > 0).astype(np.float32)
    return torch.from_numpy(array)


def _open_image_copy(path: Path, mode: str) -> Image.Image:
    """Open a PIL image and immediately detach it from the file handle."""
    with Image.open(path) as image:
        return image.convert(mode).copy()


class HyperbolaSAM3Dataset(Dataset):
    """Dataset that returns PIL images plus semantic and instance masks.

    SAM3's processor owns model-specific resizing and normalization, so this
    dataset intentionally returns PIL images rather than already-normalized
    tensors.  Ground-truth masks stay in the current image coordinate system;
    training/evaluation resize SAM3 logits back to the target mask size.
    """

    def __init__(
        self,
        processed_root: str | Path,
        splits_dir: str | Path,
        split: str,
        image_mode: str = "rgb",
        augmentation: AugmentationConfig | None = None,
        max_instances: int | None = None,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.splits_dir = Path(splits_dir)
        self.split = split
        self.image_mode = image_mode
        self.augmentation = augmentation
        self.max_instances = max_instances

        df = filter_manifest_by_split(load_manifest(self.processed_root), self.splits_dir, split)
        self.records = [row_to_record(row, self.processed_root) for _, row in df.iterrows()]

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, record: SampleRecord) -> Image.Image:
        """Load a radargram as RGB for SAM3.

        ``grayscale_to_rgb`` is useful when the source PNG is grayscale but the
        pretrained SAM3 image processor expects three channels.
        """
        if self.image_mode not in {"rgb", "grayscale_to_rgb"}:
            raise ValueError(f"Unsupported image_mode: {self.image_mode}")
        if not record.image_path.is_file():
            raise FileNotFoundError(f"Image not found: {record.image_path}")
        if self.image_mode == "grayscale_to_rgb":
            return _open_image_copy(record.image_path, "L").convert("RGB")
        return _open_image_copy(record.image_path, "RGB")

    def _load_instance_masks(self, record: SampleRecord) -> list[Image.Image]:
        """Load all per-hyperbola masks for one radargram."""
        if not record.instance_mask_dir.is_dir():
            raise FileNotFoundError(f"Instance mask directory not found: {record.instance_mask_dir}")

        paths = sorted(record.instance_mask_dir.glob("*.png"))
        if self.max_instances is not None:
            paths = paths[: int(self.max_instances)]
        return [_open_image_copy(path, "L") for path in paths]

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = self._load_image(record)
        instance_masks = self._load_instance_masks(record)

        # Augmentation is only passed for the train dataset by the training
        # script; the split check here adds a second guard against accidental
        # validation/test augmentation.
        if self.augmentation is not None and self.split == "train":
            image, instance_masks = apply_training_augmentation(image, instance_masks, self.augmentation)

        instance_tensors = [mask_pil_to_tensor(mask) for mask in instance_masks]
        if instance_tensors:
            # Union all instance masks into one semantic hyperbola mask.
            semantic = torch.stack(instance_tensors, dim=0).amax(dim=0)
        else:
            width, height = image.size
            semantic = torch.zeros((height, width), dtype=torch.float32)

        return {
            "image": image,
            "image_id": record.image_id,
            "semantic_mask": semantic,
            "instance_masks": instance_tensors,
            "height": image.height,
            "width": image.width,
        }


def collate_sam3(batch: list[dict]) -> list[dict]:
    """Keep a batch as a list because image/mask sizes may vary."""
    return batch
