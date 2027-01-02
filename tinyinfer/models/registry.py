"""Model registry and checkpoint loading entry point."""
from __future__ import annotations

import json
import os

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


def detect_checkpoint_quantization(model_path: str) -> str | None:
    """Infer ``"w8a8"`` / ``"fp8"`` from a compressed-tensors ``config.json``."""
    with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
        qcfg = json.load(f).get("quantization_config")
    if not qcfg:
        return None
    quant_method = qcfg.get("quant_method")
    fmt = qcfg.get("format")
    if quant_method == "fp8":
        raise ValueError(
            "unsupported fp8 checkpoint layout (blockwise weight_scale_inv); need "
            "compressed-tensors per-channel float-quantized fp8 with dynamic per-token activations"
        )
    if quant_method != "compressed-tensors" or fmt not in ("int-quantized", "float-quantized"):
        raise ValueError(
            f"unsupported checkpoint quantization: quant_method={quant_method!r}, "
            f"format={fmt!r}"
        )
    if fmt == "float-quantized":
        for group in (qcfg.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            acts = group.get("input_activations") or {}
            if (
                weights.get("type") != "float"
                or weights.get("num_bits") != 8
                or not weights.get("symmetric", True)
                or weights.get("strategy") != "channel"
            ):
                raise ValueError(
                    "unsupported compressed-tensors fp8 weight quantization "
                    "(need symmetric per-channel float8 e4m3)"
                )
            if acts and (
                acts.get("type") != "float"
                or acts.get("num_bits") != 8
                or not acts.get("dynamic", False)
                or acts.get("strategy") != "token"
            ):
                raise ValueError(
                    "only dynamic per-token fp8 activation quantization is supported"
                )
        return "fp8"
    for group in (qcfg.get("config_groups") or {}).values():
        weights = group.get("weights") or {}
        acts = group.get("input_activations") or {}
        if weights.get("num_bits") != 8 or not weights.get("symmetric", True):
            raise ValueError("unsupported compressed-tensors weight quantization (need symmetric int8)")
        if acts and not acts.get("dynamic", False):
            raise ValueError("only dynamic per-token activation quantization is supported")
    return "w8a8"


def load_model(
    model_path: str,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str | None = None,
) -> torch.nn.Module:
    """Build the model for ``model_path``, stream its weights and quantize if requested.

    Pre-quantized compressed-tensors checkpoints (int8 or float8 ``weight`` +
    ``weight_scale``) are detected from ``config.json`` and loaded directly;
    any linear layer still stored in floating point is quantized on the fly.
    """
    config = ModelConfig.from_pretrained(model_path)
    if quantization is None:
        quantization = detect_checkpoint_quantization(model_path)
    model_cls = get_model_class(config.model_type)
    model = model_cls(config, dtype=dtype, device=device, quantization=quantization)
    model.load_weights(iter_safetensors(model_path))
    if hasattr(model, "quantize_weights"):
        model.quantize_weights()
    return model
