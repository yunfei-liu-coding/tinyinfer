"""PaddleOCR-VL (0.9B) vision-language OCR model.

Architecture follows the official ``PaddleOCRVLForConditionalGeneration``
(``PaddlePaddle/PaddleOCR-VL``):

* Vision tower (NaViT-style SigLIP): 27 pre-LayerNorm blocks, hidden 1152,
  16 heads, head_dim 72, 2-D axial RoPE (theta 10000), ``gelu_pytorch_tanh``
  MLP; the checkpoint stores already-patchified 14x14 patches, so the Conv2d
  patch embedding reduces to a 588 -> 1152 linear + bias, plus a learned 27x27
  position grid bilinearly interpolated to each image's patch grid.
* Projector: LayerNorm -> 2x2 spatial merge (4 * 1152) -> Linear + exact GELU
  + Linear -> 1024.
* Text decoder (ERNIE-4.5-0.3B): 18 pre-RMSNorm layers, hidden 1024, 16 query
  / 2 KV heads, head_dim 128, SwiGLU MLP, 3-D M-RoPE (theta 500000,
  ``mrope_section=(16, 24, 24)``, Qwen2-VL style channel blocks).

``model_type`` is ``paddleocr_vl`` in ``config.json``; every linear layer is a
:class:`LinearBase`, so ``quantization="w8a8"`` works like for Qwen3.5/Whisper.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import Embedding, LinearBase, MergedColumnParallelLinear
from ..utils.weights import default_weight_loader
from .base import BaseModel


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class PaddleOCRVisionConfig:
    """Vision tower configuration (``vision_config`` of the HF ``config.json``)."""

    model_type: str = "paddleocr_vl"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 384
    patch_size: int = 14
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    tokens_per_second: int = 2


@dataclass
class PaddleOCRVLConfig:
    """PaddleOCR-VL architecture configuration (parsed from ``config.json``)."""

    model_type: str = "paddleocr_vl"
    vocab_size: int = 103424
    hidden_size: int = 1024
    intermediate_size: int = 3072
    max_position_embeddings: int = 131072
    num_hidden_layers: int = 18
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    mrope_section: tuple[int, int, int] = (16, 24, 24)
    image_token_id: int = 100295
    vision_start_token_id: int = 101305
    vision_end_token_id: int = 101306
    eos_token_id: int = 2
    pad_token_id: int = 0
    tie_word_embeddings: bool = False
    vision_config: PaddleOCRVisionConfig = field(default_factory=PaddleOCRVisionConfig)
    dtype: str = "bfloat16"

    @property
    def q_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_pretrained(cls, model_path: str) -> PaddleOCRVLConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> PaddleOCRVLConfig:
        vision = raw.get("vision_config") or {}
        rope = raw.get("rope_scaling") or raw.get("rope_parameters") or {}
        head_dim = int(raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"])
        section = rope.get("mrope_section") or (16, 24, 24)
        return cls(
            model_type=raw.get("model_type", "paddleocr_vl"),
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 131072)),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw.get("num_key_value_heads", raw["num_attention_heads"])),
            head_dim=head_dim,
            hidden_act=raw.get("hidden_act", "silu"),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 500000.0)),
            mrope_section=tuple(int(s) for s in section),
            image_token_id=int(raw.get("image_token_id", 100295)),
            vision_start_token_id=int(raw.get("vision_start_token_id", 101305)),
            vision_end_token_id=int(raw.get("vision_end_token_id", 101306)),
            eos_token_id=int(raw.get("eos_token_id", 2)),
            pad_token_id=int(raw.get("pad_token_id", 0)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            vision_config=PaddleOCRVisionConfig(
                model_type=vision.get("model_type", "paddleocr_vl"),
                hidden_size=int(vision.get("hidden_size", 1152)),
                intermediate_size=int(vision.get("intermediate_size", 4304)),
                num_hidden_layers=int(vision.get("num_hidden_layers", 27)),
                num_attention_heads=int(vision.get("num_attention_heads", 16)),
                num_channels=int(vision.get("num_channels", 3)),
                image_size=int(vision.get("image_size", 384)),
                patch_size=int(vision.get("patch_size", 14)),
                hidden_act=vision.get("hidden_act", "gelu_pytorch_tanh"),
                layer_norm_eps=float(vision.get("layer_norm_eps", 1e-6)),
                spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
                temporal_patch_size=int(vision.get("temporal_patch_size", 2)),
                tokens_per_second=int(vision.get("tokens_per_second", 2)),
            ),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class LayerNorm(nn.Module):
    """LayerNorm backed by ``tinyops.layernorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))
        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.layernorm(x.contiguous(), self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    """Plain RMSNorm (weight only, no ``1 + weight``) backed by ``tinyops.rmsnorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.rmsnorm(x.contiguous(), self.weight, self.eps)


# --------------------------------------------------------------------------- vision
class PaddleOCRVisionEmbeddings(nn.Module):
    """Patch embedding (Conv2d 14x14/14 as a 588 -> 1152 linear) + interpolated pos grid."""

    def __init__(
        self,
        config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.patch_dim = config.num_channels * config.patch_size * config.patch_size
        self.patch_embedding = LinearBase(
            self.patch_dim,
            config.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        num_positions = (config.image_size // config.patch_size) ** 2
        self.position_embedding = nn.Parameter(
            torch.empty(num_positions, config.hidden_size, dtype=dtype, device=device)
        )
        self._pos_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _interpolated_pos(self, height: int, width: int) -> torch.Tensor:
        """Bilinear-interpolate the learned grid to ``(height, width)`` patches."""
        key = (height, width)
        cached = self._pos_cache.get(key)
        if cached is None:
            num_positions = self.position_embedding.shape[0]
            grid = round(num_positions**0.5)
            hidden = self.position_embedding.shape[1]
            pos = self.position_embedding.reshape(1, grid, grid, hidden).permute(0, 3, 1, 2)
            pos = F.interpolate(
                pos.float(), size=(height, width), mode="bilinear", align_corners=False
            )
            cached = pos.permute(0, 2, 3, 1).reshape(height * width, hidden).to(
                self.position_embedding.dtype
            )
            self._pos_cache[key] = cached
        return cached

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        """``pixel_values``: ``(total_patches, C, p, p)`` -> ``(total_patches, hidden)``."""
        if pixel_values.dim() == 5 and pixel_values.shape[0] == 1:
            pixel_values = pixel_values[0]
        if pixel_values.dim() != 4:
            raise ValueError(
                f"pixel_values must be (N, C, patch, patch) or (1, N, C, patch, patch), "
                f"got {tuple(pixel_values.shape)}"
            )
        patches = pixel_values.reshape(pixel_values.shape[0], self.patch_dim).contiguous()
        hidden = self.patch_embedding(patches)
        parts: list[torch.Tensor] = []
        start = 0
        for t, h, w in image_grid_thw:
            count = t * h * w
            end = start + count
            if end > hidden.shape[0]:
                raise ValueError(
                    f"image_grid_thw asks for {end} patches, pixel_values has {hidden.shape[0]}"
                )
            pos = self._interpolated_pos(h, w)
            parts.append(hidden[start:end] + pos.repeat(t, 1))
            start = end
        if start != hidden.shape[0]:
            raise ValueError(
                f"image_grid_thw covers {start} patches, pixel_values has {hidden.shape[0]}"
            )
        return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


class PaddleOCRVisionAttention(nn.Module):
    """Non-causal self-attention with 2-D axial RoPE (varlen across images)."""

    def __init__(
        self,
        config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.k_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.v_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.out_proj = LinearBase(
            embed_dim, embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        embed_dim = self.num_heads * self.head_dim
        q = self.q_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim).contiguous()
        k = self.k_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim).contiguous()
        v = self.v_proj(hidden_states).reshape(tokens, self.num_heads, self.head_dim).contiguous()
        q, k = tinyops.apply_rope(q, k, cos, sin)
        out = tinyops.attention_prefill(
            q,
            k,
            v,
            is_causal=False,
            sm_scale=self.scale,
            cu_seqlens_q=cu_seqlens,
        )
        return self.out_proj(out.reshape(tokens, embed_dim).contiguous())


class PaddleOCRVisionMLP(nn.Module):
    """Vision tower MLP: fc1 -> gelu_tanh -> fc2 (both with bias)."""

    def __init__(
        self,
        config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.fc1 = LinearBase(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.fc2 = LinearBase(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden = tinyops.gelu_tanh(self.fc1(hidden_states).contiguous())
        return self.fc2(hidden.contiguous())


class PaddleOCRVisionLayer(nn.Module):
    def __init__(
        self,
        config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_norm1 = LayerNorm(config.hidden_size, config.layer_norm_eps, dtype, device)
        self.self_attn = PaddleOCRVisionAttention(config, dtype, device, quantization)
        self.layer_norm2 = LayerNorm(config.hidden_size, config.layer_norm_eps, dtype, device)
        self.mlp = PaddleOCRVisionMLP(config, dtype, device, quantization)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), cos, sin, cu_seqlens
        )
        hidden = self.layer_norm2(hidden_states)
        return hidden_states + self.mlp(hidden)


class PaddleOCRVisionModel(nn.Module):
    """NaViT-style vision tower (patch embed + 27 encoder blocks + post-LN)."""

    def __init__(
        self,
        config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embeddings = PaddleOCRVisionEmbeddings(config, dtype, device, quantization)
        self.layers = nn.ModuleList(
            [
                PaddleOCRVisionLayer(config, dtype, device, quantization)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.post_layernorm = LayerNorm(config.hidden_size, config.layer_norm_eps, dtype, device)
        head_dim = config.hidden_size // config.num_attention_heads
        rotary_dim = head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(
        self, image_grid_thw: list[tuple[int, int, int]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_ids: list[torch.Tensor] = []
        w_ids: list[torch.Tensor] = []
        for t, h, w in image_grid_thw:
            pids = torch.arange(t * h * w, device=device) % (h * w)
            h_ids.append(pids // w)
            w_ids.append(pids % w)
        height_ids = torch.cat(h_ids)
        width_ids = torch.cat(w_ids)
        max_grid = int(torch.maximum(height_ids.max(), width_ids.max()).item()) + 1
        grid_freqs = torch.outer(
            torch.arange(max_grid, dtype=torch.float32, device=device), self.rope_inv_freq
        )
        rope = torch.stack((grid_freqs[height_ids], grid_freqs[width_ids]), dim=1).flatten(1)
        rope = torch.cat((rope, rope), dim=-1)
        return rope.cos().contiguous(), rope.sin().contiguous()

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values, image_grid_thw)
        device = hidden_states.device
        cos, sin = self._rope_cos_sin(image_grid_thw, device)
        cu = [0]
        for t, h, w in image_grid_thw:
            cu.append(cu[-1] + t * h * w)
        cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, cu_seqlens)
        return self.post_layernorm(hidden_states)


class PaddleOCRProjector(nn.Module):
    """Patch merger: LayerNorm -> 2x2 spatial merge -> Linear + GELU + Linear."""

    def __init__(
        self,
        text_hidden_size: int,
        vision_config: PaddleOCRVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.merge = vision_config.spatial_merge_size
        hidden = vision_config.hidden_size * self.merge * self.merge
        self.pre_norm = LayerNorm(vision_config.hidden_size, eps=1e-5, dtype=dtype, device=device)
        self.linear_1 = LinearBase(
            hidden, hidden, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_2 = LinearBase(
            hidden, text_hidden_size, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        features: torch.Tensor,
        image_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        """``features``: ``(total_patches, vision_hidden)`` -> ``(total_tokens, text_hidden)``."""
        hidden = self.pre_norm(features)
        merge = self.merge
        parts: list[torch.Tensor] = []
        start = 0
        for t, h, w in image_grid_thw:
            count = t * h * w
            chunk = hidden[start : start + count].reshape(t, h // merge, merge, w // merge, merge, -1)
            merged = chunk.permute(0, 1, 3, 2, 4, 5).reshape(t * (h // merge) * (w // merge), -1)
            parts.append(merged.contiguous())
            start += count
        merged = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        merged = self.linear_1(merged.contiguous())
        merged = tinyops.gelu(merged.contiguous())
        return self.linear_2(merged.contiguous())


# --------------------------------------------------------------------------- text
class ErnieMLP(nn.Module):
    """SwiGLU MLP with a merged ``gate|up`` projection."""

    def __init__(
        self,
        config: PaddleOCRVLConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        activated = tinyops.gated_activation(gate_up.contiguous(), "silu")
        return self.down_proj(activated.contiguous())


class ErnieAttention(nn.Module):
    """Causal GQA with 3-D M-RoPE; ragged prefill and single-token decode."""

    def __init__(
        self,
        config: PaddleOCRVLConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = config.q_size
        self.kv_size = config.kv_size
        self.scale = self.head_dim**-0.5
        self.qkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.q_size, self.kv_size, self.kv_size],
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.o_proj = LinearBase(
            self.q_size, config.hidden_size, dtype=dtype, device=device, quantization=quantization
        )
        self._decode_cu_q: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        tokens = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.reshape(tokens, self.num_heads, self.head_dim).contiguous()
        k = k.reshape(tokens, self.num_kv_heads, self.head_dim).contiguous()
        v = v.reshape(tokens, self.num_kv_heads, self.head_dim).contiguous()
        q, k = tinyops.apply_rope(q, k, cos, sin)
        if past_kv is None:
            cu = torch.tensor([0, tokens], dtype=torch.int32, device=hidden_states.device)
            out = tinyops.attention_prefill(
                q, k, v, is_causal=True, sm_scale=self.scale, cu_seqlens_q=cu
            )
            present = (k, v)
        else:
            if tokens != 1:
                raise ValueError("incremental decoding requires a single new token per step")
            k = torch.cat((past_kv[0], k), dim=0).contiguous()
            v = torch.cat((past_kv[1], v), dim=0).contiguous()
            if self._decode_cu_q is None or self._decode_cu_q.device != hidden_states.device:
                self._decode_cu_q = torch.tensor([0, 1], dtype=torch.int32, device=hidden_states.device)
            cu_k = torch.tensor([0, k.shape[0]], dtype=torch.int32, device=hidden_states.device)
            out = tinyops.attention_prefill(
                q,
                k,
                v,
                is_causal=False,
                sm_scale=self.scale,
                cu_seqlens_q=self._decode_cu_q,
                cu_seqlens_k=cu_k,
            )
            present = (k, v)
        return self.o_proj(out.reshape(tokens, self.q_size).contiguous()), present


class ErnieDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PaddleOCRVLConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
        self.self_attn = ErnieAttention(config, dtype, device, quantization)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype, device
        )
        self.mlp = ErnieMLP(config, dtype, device, quantization)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        hidden = self.input_layernorm(hidden_states)
        attn_out, present = self.self_attn(hidden, cos, sin, past_kv)
        hidden_states = hidden_states + attn_out
        hidden = self.post_attention_layernorm(hidden_states)
        hidden_states = hidden_states + self.mlp(hidden)
        return hidden_states, present


class ErnieModel(nn.Module):
    def __init__(
        self,
        config: PaddleOCRVLConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size, dtype=dtype, device=device)
        self.layers = nn.ModuleList(
            [
                ErnieDecoderLayer(config, dtype, device, quantization)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        hidden_states = inputs_embeds
        present: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, layer in enumerate(self.layers):
            past_kv = past_kvs[index] if past_kvs is not None else None
            hidden_states, layer_kv = layer(hidden_states, cos, sin, past_kv)
            present.append(layer_kv)
        return self.norm(hidden_states), present


def build_mrope_position_ids(
    input_ids: torch.Tensor,
    image_grid_thw: list[tuple[int, int, int]],
    *,
    image_token_id: int,
    merge_size: int,
) -> tuple[torch.Tensor, int]:
    """Build 3-D M-RoPE position ids ``(3, T)`` and the decode ``rope_delta``.

    Mirrors ``PaddleOCRVLForConditionalGeneration.get_rope_index`` for a single
    unpadded sequence: text tokens count 1-D, image tokens take the merged grid
    ``(t=0, h, w)`` indices right after the preceding text position; text after
    an image resumes at ``max + 1``.
    """
    ids = input_ids.tolist()
    total = len(ids)
    parts: list[torch.Tensor] = []
    last_max = -1
    st = 0
    cursor = 0
    for t, h, w in image_grid_thw:
        llm_t, llm_h, llm_w = int(t), int(h) // merge_size, int(w) // merge_size
        num_tokens = llm_t * llm_h * llm_w
        try:
            ed = ids.index(image_token_id, cursor)
        except ValueError as exc:
            raise ValueError(
                f"image placeholder token {image_token_id} not found for image_grid_thw entry {(t, h, w)}"
            ) from exc
        if ids[ed : ed + num_tokens] != [image_token_id] * num_tokens:
            raise ValueError(
                f"expected {num_tokens} consecutive image placeholder tokens at index {ed}"
            )
        text_len = ed - st
        st_idx = last_max + 1
        if text_len > 0:
            parts.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
        base = st_idx + text_len
        t_index = torch.zeros(num_tokens, dtype=torch.long)
        h_index = torch.arange(llm_h).view(-1, 1).expand(llm_h, llm_w).reshape(-1).repeat(llm_t)
        w_index = torch.arange(llm_w).view(1, -1).expand(llm_h, llm_w).reshape(-1).repeat(llm_t)
        grid = torch.stack((t_index, h_index, w_index)) + base
        parts.append(grid)
        last_max = int(grid.max())
        st = ed + num_tokens
        cursor = st
    if st < total:
        st_idx = last_max + 1
        parts.append(torch.arange(total - st).view(1, -1).expand(3, -1) + st_idx)
    if not parts:
        raise ValueError("input_ids must not be empty")
    positions = torch.cat(parts, dim=1)
    rope_delta = int(positions.max()) + 1 - total
    return positions, rope_delta


class PaddleOCRVLModel(BaseModel):
    """PaddleOCR-VL vision tower + projector + ERNIE-4.5-0.3B text decoder."""

    def __init__(
        self,
        config: PaddleOCRVLConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.device = device
        self.quantization = normalize_quantization(quantization)
        self.visual = PaddleOCRVisionModel(config.vision_config, dtype, device, self.quantization)
        self.mlp_AR = PaddleOCRProjector(
            config.hidden_size, config.vision_config, dtype, device, self.quantization
        )
        self.model = ErnieModel(config, dtype, device, self.quantization)
        self.lm_head = LinearBase(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        inv_freq = 1.0 / (
            config.rope_theta
            ** (
                torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=device)
                / config.head_dim
            )
        )
        self.register_buffer("mrope_inv_freq", inv_freq, persistent=False)

    # ------------------------------------------------------------------ weights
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

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        vision_encoder_prefix = "visual.vision_model.encoder."
        vision_embeddings_prefix = "visual.vision_model.embeddings."
        vision_post_ln_prefix = "visual.vision_model.post_layernorm."
        skipped_prefixes = (
            "visual.vision_model.head.",
            "visual.vision_model.embeddings.packing_position_embedding.",
            "visual.vision_model.embeddings.position_ids",
        )
        for raw_name, tensor in weights:
            if raw_name.startswith(skipped_prefixes):
                continue
            if raw_name == "visual.vision_model.embeddings.patch_embedding.weight":
                target = self.visual.embeddings.patch_embedding
                target.load_weight("weight", tensor.reshape(tensor.shape[0], -1))
                loaded.add("visual.embeddings.patch_embedding.weight")
                continue
            name = raw_name
            if name.startswith(vision_encoder_prefix):
                name = "visual." + name[len(vision_encoder_prefix) :]
            elif name.startswith(vision_embeddings_prefix):
                name = "visual.embeddings." + name[len(vision_embeddings_prefix) :]
            elif name.startswith(vision_post_ln_prefix):
                name = "visual.post_layernorm." + name[len(vision_post_ln_prefix) :]
            if name == "visual.embeddings.position_embedding.weight":
                name = "visual.embeddings.position_embedding"
            match = re.match(r"model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.weight$", name)
            if match:
                layer = self.model.layers[int(match.group(1))]
                shard = {"q": 0, "k": 1, "v": 2}[match.group(2)]
                layer.self_attn.qkv_proj.load_shard(shard, tensor)
                loaded.add(f"model.layers.{match.group(1)}.self_attn.qkv_proj.weight")
                continue
            match = re.match(r"model\.layers\.(\d+)\.mlp\.(gate|up)_proj\.weight$", name)
            if match:
                layer = self.model.layers[int(match.group(1))]
                shard = {"gate": 0, "up": 1}[match.group(2)]
                layer.mlp.gate_up_proj.load_shard(shard, tensor)
                loaded.add(f"model.layers.{match.group(1)}.mlp.gate_up_proj.weight")
                continue
            if name not in params:
                raise KeyError(f"unexpected paddleocr_vl weight: {raw_name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(
                f"missing {len(missing)} paddleocr_vl weights, e.g. {sorted(missing)[:8]}"
            )
        return loaded

    # ------------------------------------------------------------------ forward
    def mrope_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Qwen2-VL style (channel-block) 3-D M-RoPE cos/sin from ``(3, T)`` ids."""
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.mrope_inv_freq
        s0, s1, s2 = self.config.mrope_section
        emb = torch.cat(
            (
                freqs[0][..., :s0],
                freqs[1][..., s0 : s0 + s1],
                freqs[2][..., s0 + s1 : s0 + s1 + s2],
            ),
            dim=-1,
        )
        emb = torch.cat((emb, emb), dim=-1)
        return emb.cos().contiguous(), emb.sin().contiguous()

    @torch.no_grad()
    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        """Vision tower + projector: patches -> ``(total_merged_tokens, hidden)``."""
        features = self.visual(pixel_values, image_grid_thw)
        return self.mlp_AR(features, image_grid_thw)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | list[tuple[int, int, int]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int, int]:
        """Run the prompt; returns ``(last_logits (1, V), kv_caches, rope_delta, prompt_len)``."""
        device = self.device
        ids = input_ids.reshape(-1).to(device=device, dtype=torch.long).contiguous()
        grid: list[tuple[int, int, int]] = []
        if image_grid_thw is not None:
            raw_grid = image_grid_thw.tolist() if torch.is_tensor(image_grid_thw) else image_grid_thw
            grid = [(int(t), int(h), int(w)) for t, h, w in raw_grid]
        inputs_embeds = self.model.embed_tokens(ids)
        if pixel_values is not None:
            image_embeds = self.encode_images(pixel_values.to(device=device, dtype=self.dtype), grid)
            mask = (ids == self.config.image_token_id).contiguous()
            inputs_embeds = tinyops.masked_scatter(
                inputs_embeds.contiguous(), mask, image_embeds.contiguous()
            )
        positions, rope_delta = build_mrope_position_ids(
            ids.cpu(),
            grid,
            image_token_id=self.config.image_token_id,
            merge_size=self.config.vision_config.spatial_merge_size,
        )
        cos, sin = self.mrope_cos_sin(positions.to(device))
        hidden_states, past_kvs = self.model(inputs_embeds, cos, sin, None)
        logits = self.lm_head(hidden_states[-1:].contiguous())
        return logits, past_kvs, rope_delta, ids.numel()

    @torch.no_grad()
    def decode_step(
        self,
        token_id: int,
        position: int,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Feed one generated token at 1-D position ``position``; returns ``(logits, kv_caches)``."""
        device = self.device
        input_ids = torch.tensor([token_id], dtype=torch.long, device=device)
        inputs_embeds = self.model.embed_tokens(input_ids)
        positions = torch.full((3, 1), int(position), dtype=torch.long, device=device)
        cos, sin = self.mrope_cos_sin(positions)
        hidden_states, present = self.model(inputs_embeds, cos, sin, past_kvs)
        return self.lm_head(hidden_states.contiguous()), present
