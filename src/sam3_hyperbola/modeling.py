"""SAM3 model construction and adapter loading/saving."""
from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Sam3Model, Sam3Processor

from sam3_hyperbola.config import ModelConfig
from sam3_hyperbola.utils import count_trainable_parameters, get_hf_token


def load_processor(config: ModelConfig) -> Sam3Processor:
    """Load the SAM3 processor from Hugging Face."""
    token = get_hf_token(config.hf_token_env)
    return Sam3Processor.from_pretrained(config.model_id, token=token)


def _load_base_sam3(config: ModelConfig) -> torch.nn.Module:
    """Load the frozen SAM3 base model."""
    token = get_hf_token(config.hf_token_env)
    return Sam3Model.from_pretrained(config.model_id, token=token)


def _make_lora_config(config: ModelConfig) -> LoraConfig:
    """Build a PEFT LoRA config from the YAML options."""
    return LoraConfig(
        r=int(config.lora.rank),
        lora_alpha=int(config.lora.alpha),
        lora_dropout=float(config.lora.dropout),
        bias="none",
        target_modules=list(config.lora.target_modules),
        modules_to_save=list(config.lora.modules_to_save),
    )


def build_sam3_lora_for_training(
    config: ModelConfig,
    device: torch.device,
    resume_adapter_dir: str | Path | None = None,
) -> tuple[Sam3Processor, torch.nn.Module]:
    """Load SAM3 and attach trainable LoRA adapters.

    If ``resume_adapter_dir`` is provided, the adapter weights are restored and
    left trainable.  This fixes the common resume bug where optimizer state is
    restored but the adapter weights accidentally remain freshly initialized.
    """
    processor = load_processor(config)
    base = _load_base_sam3(config)

    if resume_adapter_dir is not None and Path(resume_adapter_dir).is_dir():
        model = PeftModel.from_pretrained(base, str(resume_adapter_dir), is_trainable=True)
    else:
        model = get_peft_model(base, _make_lora_config(config))

    model = model.to(device)
    model.train()
    trainable, total = count_trainable_parameters(model)
    pct = 100.0 * trainable / max(total, 1)
    print(f"SAM3-LoRA trainable parameters: {trainable:,} / {total:,} ({pct:.3f}%)")
    return processor, model


def load_sam3_lora_for_inference(
    config: ModelConfig,
    adapter_dir: str | Path,
    device: torch.device,
) -> tuple[Sam3Processor, torch.nn.Module]:
    """Load SAM3 base plus one saved LoRA adapter for evaluation/prediction."""
    processor = load_processor(config)
    base = _load_base_sam3(config)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    model.eval()
    return processor, model


def save_adapter_and_processor(model: torch.nn.Module, processor: Sam3Processor, output_dir: str | Path) -> None:
    """Save PEFT adapter weights and the matching processor files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
