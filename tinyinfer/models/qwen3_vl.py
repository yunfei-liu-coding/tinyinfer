"""Qwen3-VL text tower (Qwen-Image 2.1's prompt encoder).

Implements the decoder stack of ``Qwen3VLForConditionalGeneration``'s language
model: 36 pre-RMSNorm layers, hidden 4096, 32 query / 8 KV heads, head_dim 128,
per-head ``q_norm`` / ``k_norm``, SwiGLU MLP and full RoPE (theta 5e6).  For a
text-only prompt the 3-axis M-RoPE of the vision-language model degenerates to
plain 1-D RoPE, so no position grid is needed.

The Qwen-Image 2.1 pipeline reads the *last decoder layer output before the
final RMSNorm* as the prompt embedding (the final norm is not part of the
converted checkpoint), which is what :meth:`Qwen3VLTextModel.forward` returns.
Every linear layer is a :class:`LinearBase`, so ``quantization="w8a8"`` works
like for the other backbones.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
from torch import nn

from ..layers.linear import Embedding, LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class Qwen3VLTextConfig:
    """Text tower fields (the HF ``text_config`` of the Qwen3-VL checkpoint)."""

    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    max_position_embeddings: int = 262144
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> Qwen3VLTextConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("text_encoder", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3VLTextConfig:
        if isinstance(raw.get("text_config"), dict):
            raw = raw["text_config"]
        hidden = int(raw.get("hidden_size", 4096))
        heads = int(raw.get("num_attention_heads", 32))
        return cls(
            vocab_size=int(raw.get("vocab_size", 151936)),
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 12288)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 36)),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim") or hidden // heads),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 5000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 262144)),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class RMSNorm(nn.Module):
    """Plain RMSNorm backed by ``tinyops.rmsnorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.rmsnorm(x.contiguous(), self.weight, self.eps)


class Qwen3VLTextRotaryEmbedding(nn.Module):
    """Full RoPE: fp32 ``inv_freq``, cos/sin duplicated over the two halves."""

    def __init__(self, head_dim: int, theta: float = 5000000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``positions``: ``(T,)`` -> fp32 ``cos`` / ``sin`` of shape ``(T, head_dim)``."""
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().contiguous(), emb.sin().contiguous()


class Qwen3VLTextAttention(nn.Module):
    def __init__(
        self,
        config: Qwen3VLTextConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = LinearBase(
            config.hidden_size,
            self.num_heads * self.head_dim,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.k_proj = LinearBase(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.v_proj = LinearBase(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.o_proj = LinearBase(
            self.num_heads * self.head_dim,
            config.hidden_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(tokens, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q).contiguous()
        k = self.k_norm(k).contiguous()
        q, k = tinyops.apply_rope(q, k, cos, sin)
        out = tinyops.attention_prefill(
            q, k, v.contiguous(), is_causal=True, sm_scale=self.scale, cu_seqlens_q=cu_seqlens
        )
        return self.o_proj(out.reshape(tokens, self.num_heads * self.head_dim).contiguous())


class Qwen3VLTextMLP(nn.Module):
    def __init__(
        self,
        config: Qwen3VLTextConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = LinearBase(
            config.hidden_size,
            config.intermediate_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.up_proj = LinearBase(
            config.hidden_size,
            config.intermediate_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.down_proj = LinearBase(
            config.intermediate_size,
            config.hidden_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = tinyops.silu(self.gate_proj(x).contiguous())
        return self.down_proj((gate * self.up_proj(x)).contiguous())


class Qwen3VLTextDecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3VLTextConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.self_attn = Qwen3VLTextAttention(
            config, dtype=dtype, device=device, quantization=quantization
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.mlp = Qwen3VLTextMLP(config, dtype=dtype, device=device, quantization=quantization)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, cu_seqlens)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3VLTextModel(BaseModel):
    """Embedding + decoder layers; returns the last layer output (pre final norm)."""

    def __init__(
        self,
        config: Qwen3VLTextConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = normalize_quantization(quantization)
        self.embed_tokens = Embedding(
            config.vocab_size, config.hidden_size, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [
                Qwen3VLTextDecoderLayer(
                    config, dtype=dtype, device=device, quantization=self.quantization
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config.head_dim, config.rope_theta)

    @torch.no_grad()
    def quantize_weights(self) -> int:
        """Convert every linear weight to int8 (``w8a8`` mode); call after loading."""
        if self.quantization is None:
            return 0
        count = 0
        for module in self.modules():
            if isinstance(module, LinearBase):
                module.quantize_weights()
                count += 1
        return count

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``input_ids`` ``(B, T)`` -> hidden states ``(B, T, hidden)`` (no final norm)."""
        batch, length = input_ids.shape
        device = input_ids.device
        hidden_states = self.embed_tokens(input_ids.reshape(-1))
        positions = torch.arange(length, device=device)
        cos, sin = self.rotary_emb(positions)
        if batch > 1:
            cos = cos.repeat(batch, 1).contiguous()
            sin = sin.repeat(batch, 1).contiguous()
        cu_seqlens = torch.arange(0, (batch + 1) * length, length, dtype=torch.int32, device=device)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, cu_seqlens)
        return hidden_states.view(batch, length, self.config.hidden_size)

    def _route_weight(self, name: str, tensor: torch.Tensor) -> bool:
        parts = name.split(".")
        for split in range(len(parts) - 1, 0, -1):
            try:
                module = self.get_submodule(".".join(parts[:split]))
            except AttributeError:
                continue
            if isinstance(module, (LinearBase, Embedding)):
                module.load_weight(".".join(parts[split:]), tensor)
                return True
        return False

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, loaded_weight in weights:
            if name.endswith(".weight_scale"):
                if not self._route_weight(name, loaded_weight):
                    raise KeyError(f"unexpected checkpoint scale: {name}")
                loaded.add(name)
                continue
            if name not in params_dict:
                raise KeyError(f"unexpected checkpoint weight: {name}")
            if not self._route_weight(name, loaded_weight):
                default_weight_loader(params_dict[name], loaded_weight)
            loaded.add(name)
        missing = set(params_dict) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}")
        for module_name, module in self.named_modules():
            if (
                isinstance(module, LinearBase)
                and module.is_quantized
                and f"{module_name}.weight_scale" not in loaded
            ):
                raise RuntimeError(f"quantized layer {module_name} is missing weight_scale")
        return loaded
