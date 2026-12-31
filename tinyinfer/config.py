"""Model configuration and server arguments."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name}")
    return mapping[name]


@dataclass
class ModelConfig:
    """Qwen3.5 text model configuration (parsed from ``config.json``)."""

    model_type: str = "qwen3_5_text"
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    attn_output_gate: bool = True
    layer_types: list[str] = field(default_factory=list)
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    mrope_section: tuple[int, ...] = (11, 11, 10)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = ["linear_attention"] * self.num_hidden_layers

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def q_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def gdn_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_key_dim + self.gdn_value_dim

    def is_full_attention(self, layer_id: int) -> bool:
        return self.layer_types[layer_id] == "full_attention"

    @classmethod
    def from_pretrained(cls, model_path: str) -> ModelConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> ModelConfig:
        # VL checkpoints nest the text config under "text_config"; text-only
        # checkpoints keep the fields at the top level.
        if "text_config" in raw:
            text = raw["text_config"]
            # The VL wrapper config owns the tie flag; text-only configs carry it directly.
            tie = raw.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        else:
            text = raw
            tie = text.get("tie_word_embeddings", False)
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        layer_types = text.get("layer_types")
        num_layers = int(text.get("num_hidden_layers", 32))
        if layer_types is None:
            interval = int(text.get("full_attention_interval", 4))
            layer_types = [
                "linear_attention" if (i + 1) % interval else "full_attention"
                for i in range(num_layers)
            ]
        num_heads = int(text["num_attention_heads"])
        head_dim = int(text.get("head_dim") or int(text["hidden_size"]) // num_heads)
        return cls(
            model_type=text.get("model_type", "qwen3_5_text"),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=head_dim,
            hidden_act=text.get("hidden_act", "silu"),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            vocab_size=int(text["vocab_size"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(tie),
            attention_bias=bool(text.get("attention_bias", False)),
            attn_output_gate=bool(text.get("attn_output_gate", True)),
            layer_types=list(layer_types),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 1.0)),
            mrope_section=tuple(rope.get("mrope_section", ())),
            linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(text.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(text.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(text.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(text.get("linear_num_value_heads", 32)),
        )


@dataclass
class ServerArgs:
    """Engine and HTTP server arguments (fields are consumed from M2/M3 on)."""

    model_path: str = ""
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    quantization: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    max_running_reqs: int = 8
    max_num_batched_tokens: int = 8192
    block_size: int = 16
    kv_cache_mb: int = 1024
    max_context_len: int = 32768
    served_model_name: str | None = None
    cuda_graph: bool = True
    enable_prefix_caching: bool = True
    prefix_cache_state_interval: int = 256
    prefix_cache_max_states: int = 4
    prefix_cache_state_dtype: str = "int8"

    @property
    def torch_dtype(self) -> torch.dtype:
        return _dtype_from_name(self.dtype)

    @property
    def model_name(self) -> str:
        if self.served_model_name:
            return self.served_model_name
        return os.path.basename(os.path.normpath(self.model_path)) or "tinyinfer"
