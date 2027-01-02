"""UMT5 encoder (Wan2.2's prompt encoder) with optional W8A8 quantization.

Mirrors ``transformers.UMT5EncoderModel`` for the encoder-only checkpoint used
by Wan2.2-TI2V-5B: 24 pre-RMSNorm blocks, hidden 4096, 64 heads x 64 dim,
per-layer relative attention bias, gated-GELU (``gelu_new``) feed-forward.
Checkpoint parameter names match the HF ``UMT5EncoderModel`` state dict, so
converted weights load without renaming.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import Embedding, LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel
from .qwen3_vl import RMSNorm, normalize_quantization


@dataclass
class UMT5Config:
    """Encoder fields of the UMT5 checkpoint ``config.json``."""

    vocab_size: int = 256384
    d_model: int = 4096
    d_ff: int = 10240
    d_kv: int = 64
    num_layers: int = 24
    num_heads: int = 64
    layer_norm_epsilon: float = 1e-6
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    feed_forward_proj: str = "gated-gelu"
    dense_act_fn: str = "gelu_new"
    is_gated_act: bool = True
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> UMT5Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("text_encoder", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> UMT5Config:
        if isinstance(raw.get("text_config"), dict):
            raw = raw["text_config"]
        feed_forward_proj = str(raw.get("feed_forward_proj", "gated-gelu"))
        is_gated_act = raw.get("is_gated_act")
        if is_gated_act is None:
            is_gated_act = feed_forward_proj.split("-")[0] == "gated"
        dense_act_fn = raw.get("dense_act_fn")
        if not dense_act_fn:
            dense_act_fn = "gelu_new" if feed_forward_proj == "gated-gelu" else feed_forward_proj.split("-")[-1]
        return cls(
            vocab_size=int(raw.get("vocab_size", 256384)),
            d_model=int(raw.get("d_model", 4096)),
            d_ff=int(raw.get("d_ff", 10240)),
            d_kv=int(raw.get("d_kv", 64)),
            num_layers=int(raw.get("num_layers", 24)),
            num_heads=int(raw.get("num_heads", 64)),
            layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-6)),
            relative_attention_num_buckets=int(raw.get("relative_attention_num_buckets", 32)),
            relative_attention_max_distance=int(raw.get("relative_attention_max_distance", 128)),
            feed_forward_proj=feed_forward_proj,
            dense_act_fn=str(dense_act_fn),
            is_gated_act=bool(is_gated_act),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class UMT5Attention(nn.Module):
    """Bidirectional multi-head self-attention with relative position bias."""

    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.d_kv = config.d_kv
        self.inner_dim = config.num_heads * config.d_kv
        self.relative_attention_num_buckets = config.relative_attention_num_buckets
        self.relative_attention_max_distance = config.relative_attention_max_distance
        self.q = LinearBase(
            config.d_model, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.k = LinearBase(
            config.d_model, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.v = LinearBase(
            config.d_model, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.o = LinearBase(
            self.inner_dim, config.d_model, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.relative_attention_bias = nn.Embedding(
            self.relative_attention_num_buckets, self.num_heads, dtype=dtype, device=device
        )

    def _relative_position_bucket(self, relative_position: torch.Tensor) -> torch.Tensor:
        num_buckets = self.relative_attention_num_buckets // 2
        relative_buckets = (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
        max_exact = num_buckets // 2
        is_small = relative_position < max_exact
        relative_position_if_large = max_exact + (
            torch.log(relative_position.float() / max_exact)
            / math.log(self.relative_attention_max_distance / max_exact)
            * (num_buckets - max_exact)
        ).to(torch.long)
        relative_position_if_large = torch.min(
            relative_position_if_large,
            torch.full_like(relative_position_if_large, num_buckets - 1),
        )
        return relative_buckets + torch.where(is_small, relative_position, relative_position_if_large)

    def compute_bias(self, query_length: int, key_length: int, device: torch.device) -> torch.Tensor:
        context_position = torch.arange(query_length, dtype=torch.long, device=device)[:, None]
        memory_position = torch.arange(key_length, dtype=torch.long, device=device)[None, :]
        relative_position = memory_position - context_position
        bucket = self._relative_position_bucket(relative_position)
        values = self.relative_attention_bias(bucket)
        return values.permute(2, 0, 1).unsqueeze(0).contiguous()

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        q = self.q(hidden_states).view(batch, seq_len, self.num_heads, self.d_kv).transpose(1, 2)
        k = self.k(hidden_states).view(batch, seq_len, self.num_heads, self.d_kv).transpose(1, 2)
        v = self.v(hidden_states).view(batch, seq_len, self.num_heads, self.d_kv).transpose(1, 2)
        attn_mask = self.compute_bias(seq_len, seq_len, hidden_states.device).to(q.dtype)
        if attention_mask is not None:
            mask_bias = (1.0 - attention_mask.to(q.dtype)) * torch.finfo(q.dtype).min
            attn_mask = attn_mask + mask_bias[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.inner_dim).contiguous()
        return self.o(out)


class UMT5DenseGatedActDense(nn.Module):
    """Gated-GELU feed-forward used by UMT5."""

    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.wi_0 = LinearBase(
            config.d_model, config.d_ff, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.wi_1 = LinearBase(
            config.d_model, config.d_ff, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.wo = LinearBase(
            config.d_ff, config.d_model, bias=False, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_gelu = tinyops.gelu_tanh(self.wi_0(hidden_states).contiguous())
        hidden_linear = self.wi_1(hidden_states)
        hidden_states = hidden_gelu * hidden_linear
        return self.wo(hidden_states.contiguous())


class UMT5LayerSelfAttention(nn.Module):
    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.SelfAttention = UMT5Attention(
            config, dtype=dtype, device=device, quantization=quantization
        )
        self.layer_norm = RMSNorm(config.d_model, config.layer_norm_epsilon, dtype=dtype, device=device)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        normed = self.layer_norm(hidden_states)
        attn_output = self.SelfAttention(normed, attention_mask=attention_mask)
        return hidden_states + attn_output


class UMT5LayerFF(nn.Module):
    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.DenseReluDense = UMT5DenseGatedActDense(
            config, dtype=dtype, device=device, quantization=quantization
        )
        self.layer_norm = RMSNorm(config.d_model, config.layer_norm_epsilon, dtype=dtype, device=device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        forwarded = self.DenseReluDense(self.layer_norm(hidden_states))
        return hidden_states + forwarded


class UMT5Block(nn.Module):
    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [
                UMT5LayerSelfAttention(config, dtype=dtype, device=device, quantization=quantization),
                UMT5LayerFF(config, dtype=dtype, device=device, quantization=quantization),
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden_states = self.layer[0](hidden_states, attention_mask=attention_mask)
        return self.layer[1](hidden_states)


class UMT5EncoderStack(nn.Module):
    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.block = nn.ModuleList(
            [
                UMT5Block(config, dtype=dtype, device=device, quantization=quantization)
                for _ in range(config.num_layers)
            ]
        )
        self.final_layer_norm = RMSNorm(config.d_model, config.layer_norm_epsilon, dtype=dtype, device=device)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.block:
            hidden_states = block(hidden_states, attention_mask=attention_mask)
        return self.final_layer_norm(hidden_states)


class UMT5EncoderModel(BaseModel):
    """``UMT5EncoderModel`` encoder-only tower for Wan2.2 text conditioning."""

    def __init__(
        self,
        config: UMT5Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        if not config.is_gated_act:
            raise ValueError("only gated-GELU UMT5 checkpoints are supported")
        if config.dense_act_fn not in ("gelu_new", "gelu_pytorch_tanh"):
            raise ValueError(f"unsupported UMT5 activation: {config.dense_act_fn!r}")
        if config.num_heads * config.d_kv != config.d_model:
            raise ValueError(
                f"num_heads * d_kv ({config.num_heads * config.d_kv}) != d_model ({config.d_model})"
            )
        self.config = config
        self.quantization = normalize_quantization(quantization)
        self.shared = Embedding(config.vocab_size, config.d_model, dtype=dtype, device=device)
        self.encoder = UMT5EncoderStack(
            config, dtype=dtype, device=device, quantization=self.quantization
        )

    @torch.no_grad()
    def quantize_weights(self) -> int:
        if self.quantization is None:
            return 0
        count = 0
        for module in self.modules():
            if isinstance(module, LinearBase):
                module.quantize_weights()
                count += 1
        return count

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``input_ids`` ``(B, T)`` -> hidden states ``(B, T, d_model)``."""
        batch, length = input_ids.shape
        hidden_states = self.shared(input_ids.reshape(-1)).view(batch, length, self.config.d_model)
        return self.encoder(hidden_states, attention_mask=attention_mask)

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
            if name == "encoder.embed_tokens.weight":
                # tied embedding emitted by HF state_dict; checkpoint files store shared.weight
                self.shared.load_weight("weight", loaded_weight)
                loaded.add("shared.weight")
                continue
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
