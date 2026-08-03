from __future__ import annotations

import fnmatch
from collections.abc import Sequence


def build_hyperbola_sam3_image_model(
    *,
    bpe_path: str,
    device: str = "cpu",
    eval_mode: bool = False,
    checkpoint_path: str | None = None,
    load_from_HF: bool = True,
    enable_segmentation: bool = True,
    freeze_patterns: Sequence[str] | None = None,
    strict_freeze_patterns: bool = True,
):
    """Build the official SAM 3 image model and optionally freeze named modules.

    This function does not replace SAM 3's detector, matcher, mask head, or query
    embeddings. It only provides deterministic freezing for staged fine-tuning.
    """
    try:
        from sam3.model_builder import build_sam3_image_model
    except ImportError as exc:  # pragma: no cover - depends on external SAM 3 install
        raise RuntimeError(
            "The official facebookresearch/sam3 package is not installed. "
            "Install it with the training extras before launching fine-tuning."
        ) from exc

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=device,
        eval_mode=eval_mode,
        checkpoint_path=checkpoint_path,
        load_from_HF=load_from_HF,
        enable_segmentation=enable_segmentation,
    )

    patterns = tuple(freeze_patterns or ())
    matched_counts = {pattern: 0 for pattern in patterns}
    for name, parameter in model.named_parameters():
        for pattern in patterns:
            if fnmatch.fnmatchcase(name, pattern):
                parameter.requires_grad_(False)
                matched_counts[pattern] += 1
                break

    unmatched = [pattern for pattern, count in matched_counts.items() if count == 0]
    if unmatched and strict_freeze_patterns:
        raise ValueError(
            "Freeze patterns matched no SAM 3 parameters. This usually means the upstream "
            f"model naming changed: {unmatched}"
        )

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    model.radarseg_parameter_summary = {  # type: ignore[attr-defined]
        "trainable": trainable,
        "total": total,
        "trainable_fraction": trainable / max(total, 1),
        "freeze_matches": matched_counts,
    }
    return model
