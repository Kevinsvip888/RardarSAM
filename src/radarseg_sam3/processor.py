from __future__ import annotations

from typing import Any

import torch


class HyperbolaSam3Processor:
    """Small inference wrapper exposing raw query scores for efficient sweeps."""

    def __init__(
        self,
        model: Any,
        *,
        resolution: int = 1008,
        device: str = "cuda",
        use_presence: bool = False,
    ) -> None:
        try:
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("The official SAM 3 package is required for inference") from exc
        self._processor = Sam3Processor(
            model,
            resolution=resolution,
            device=device,
            confidence_threshold=0.0,
        )
        self.model = model
        self.device = device
        self.use_presence = use_presence

    def set_image(self, image: Any) -> dict[str, Any]:
        return self._processor.set_image(image)

    @torch.inference_mode()
    def predict_raw(
        self,
        *,
        prompt: str,
        state: dict[str, Any],
        minimum_score: float = 0.0,
        max_detections: int = 200,
    ) -> dict[str, torch.Tensor]:
        if not 0.0 <= minimum_score <= 1.0:
            raise ValueError("minimum_score must be in [0, 1]")
        if max_detections <= 0:
            raise ValueError("max_detections must be positive")
        if "backbone_out" not in state:
            raise ValueError("set_image must be called before predict_raw")

        text_outputs = self.model.backbone.forward_text([prompt], device=self.device)
        state["backbone_out"].update(text_outputs)
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()

        outputs = self.model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=self._processor.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
        )
        scores = outputs["pred_logits"].sigmoid().squeeze(-1)
        if self.use_presence:
            presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
            scores = scores * presence

        masks = outputs["pred_masks"]
        boxes = outputs["pred_boxes"]
        keep = scores >= minimum_score
        scores = scores[keep]
        masks = masks[keep]
        boxes = boxes[keep]

        if scores.numel() > max_detections:
            scores, order = torch.topk(scores, k=max_detections, sorted=True)
            masks = masks[order]
            boxes = boxes[order]
        else:
            order = torch.argsort(scores, descending=True)
            scores = scores[order]
            masks = masks[order]
            boxes = boxes[order]

        from sam3.model import box_ops
        from sam3.model.data_misc import interpolate

        xyxy = box_ops.box_cxcywh_to_xyxy(boxes)
        image_height = int(state["original_height"])
        image_width = int(state["original_width"])
        scale = torch.tensor(
            [image_width, image_height, image_width, image_height],
            device=xyxy.device,
            dtype=xyxy.dtype,
        )
        xyxy = xyxy * scale
        mask_probabilities = interpolate(
            masks.unsqueeze(1),
            (image_height, image_width),
            mode="bilinear",
            align_corners=False,
        ).sigmoid()[:, 0]
        return {"scores": scores, "boxes": xyxy, "mask_probabilities": mask_probabilities}
