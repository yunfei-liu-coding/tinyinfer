"""Model registry and checkpoint loading entry point."""
from __future__ import annotations

import torch

from ..config import ModelConfig
from ..utils.weights import iter_safetensors
from .qwen3_5 import Qwen3_5ForCausalLM

MODEL_REGISTRY = {
    "qwen3_5_text": Qwen3_5ForCausalLM,
    "qwen3_5": Qwen3_5ForCausalLM,
}


def get_model_class(model_type: str):
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"unsupported model_type: {model_type}")
    return MODEL_REGISTRY[model_type]


def load_model(
    model_path: str,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Build the model for ``model_path`` and stream its weights from the checkpoint."""
    config = ModelConfig.from_pretrained(model_path)
    model_cls = get_model_class(config.model_type)
    model = model_cls(config, dtype=dtype, device=device)
    model.load_weights(iter_safetensors(model_path))
    return model
