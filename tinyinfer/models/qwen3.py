"""Qwen3 dense decoder stack shared by Qwen3-ASR and Qwen3-TTS.

Implements the decoder-only Qwen3 language model used as the text tower of
Qwen3-ASR-1.7B, the talker of Qwen3-TTS-12Hz-1.7B and its 5-layer code
predictor: pre-RMSNorm layers, GQA with per-head ``q_norm`` / ``k_norm``,
NeoX-style RoPE, SwiGLU MLP and a ragged single-sequence KV cache.

The 3-axis M-RoPE of the multimodal wrappers degenerates to plain 1-D RoPE for
a single unpadded sequence (all position axes are equal), so standard RoPE is
used.  Embeddings and LM heads live in the wrapper models; :class:`Qwen3Model`
maps a ``(T, hidden)`` embedding sequence to the post-norm hidden states.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import tinyops
import torch
from torch import nn

from ..layers.linear import LinearBase


@dataclass
class Qwen3Config:
    """Qwen3 dense decoder fields (HF ``text_config`` / talker config subset)."""

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 65536
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    dtype: str = "bfloat16"

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, raw: dict) -> Qwen3Config:
        hidden = int(raw.get("hidden_size", 2048))
        heads = int(raw.get("num_attention_heads", 16))
        return cls(
            vocab_size=int(raw.get("vocab_size", 151936)),
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 28)),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim") or hidden // heads),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 65536)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            attention_bias=bool(raw.get("attention_bias", False)),
            dtype=str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))),
        )

    @classmethod
    def from_pretrained(cls, model_path: str, key: str = "text_config") -> Qwen3Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw.get(key, raw))


class RMSNorm(nn.Module):
    """RMSNorm backed by ``tinyops.rmsnorm`` (normalizes the last dim)."""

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


class Qwen3RotaryEmbedding(nn.Module):
    """Full RoPE: fp32 ``inv_freq``, cos/sin duplicated over the two halves."""

    def __init__(self, head_dim: int, theta: float = 1000000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``positions``: ``(T,)`` -> fp32 ``cos`` / ``sin`` of shape ``(T, head_dim)``."""
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().contiguous(), emb.sin().contiguous()


class KVCache:
    """Per-layer ragged KV cache for a single sequence (``(T, Hkv, D)``)."""

    def __init__(self, num_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers
        self.length = 0

    def get(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.keys[layer_idx], self.values[layer_idx]

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys[layer_idx] = key
        self.values[layer_idx] = value


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        bias = config.attention_bias
        self.q_proj = LinearBase(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.k_proj = LinearBase(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.v_proj = LinearBase(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.o_proj = LinearBase(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=bias,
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
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(tokens, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q).contiguous()
        k = self.k_norm(k).contiguous()
        q, k = tinyops.apply_rope(q, k, cos, sin)
        if cache is not None:
            past_key, past_value = cache.get(layer_idx)
            if past_key is not None:
                k = torch.cat((past_key, k), dim=0)
                v = torch.cat((past_value, v), dim=0)
            cache.update(layer_idx, k, v)
        out = tinyops.attention_prefill(
            q,
            k,
            v.contiguous(),
            is_causal=True,
            sm_scale=self.scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
        )
        return self.o_proj(out.reshape(tokens, self.num_heads * self.head_dim).contiguous())


class Qwen3MLP(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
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


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.self_attn = Qwen3Attention(
            config, dtype=dtype, device=device, quantization=quantization
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device
        )
        self.mlp = Qwen3MLP(config, dtype=dtype, device=device, quantization=quantization)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, cos, sin, cu_seqlens_q, cu_seqlens_k, cache, layer_idx
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3Model(nn.Module):
    """Decoder layers + final RMSNorm over a single ragged sequence ``(T, H)``."""

    def __init__(
        self,
        config: Qwen3Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    config, dtype=dtype, device=device, quantization=quantization
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = Qwen3RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        """``hidden_states`` ``(T, hidden)`` -> post-norm hidden ``(T, hidden)``."""
        tokens = hidden_states.shape[0]
        device = hidden_states.device
        past_len = cache.length if cache is not None else 0
        positions = torch.arange(past_len, past_len + tokens, device=device)
        cos, sin = self.rotary_emb(positions)
        cu_seqlens_q = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor([0, past_len + tokens], dtype=torch.int32, device=device)
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states, cos, sin, cu_seqlens_q, cu_seqlens_k, cache, layer_idx
            )
        if cache is not None:
            cache.length = past_len + tokens
        return self.norm(hidden_states)
