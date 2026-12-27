"""Qwen-Image 2.1 single-stream DiT (``QwenImage21Transformer2DModel``).

Text tokens and (unpatched, 64-channel) image latent tokens share one sequence.
The 32 blocks are single-stream: one shared ``modulation`` projection emits
``[scale, gate]`` pairs for the attention and SwiGLU sub-layers of every block,
and each block multiplies the normed hidden states by ``1 + scale`` and its
residual branch by ``tanh(gate)``.  Under ``causal_condition`` the text tokens
are modulated from ``t = 0`` (an extra trailing row of the timestep embedding),
so their K/V are timestep-independent and can be cached across denoising steps.

Attention is block-causal: text tokens attend causally to earlier text tokens,
every image block is internally bidirectional and sees the whole prefix.  For
text-to-image (no condition images) the joint sequence is ``[text | target]``,
so a prefill step runs causal attention over the text part and full attention
for the target part, and later steps attend over ``[cached prefix K/V | target]``.

RoPE is 3-axis (frame, height, width) with interleaved (complex-pair) layout:
text tokens advance a shared position on all axes, the target image freezes the
frame axis at the position after the text and lays its tokens out on a grid
centred on zero.

Module and parameter names mirror the diffusers checkpoint exactly, so
``tools/convert_qwen_image_checkpoint.py`` can stream the weights unchanged.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass

import tinyops
import torch
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel
from .qwen3_vl import RMSNorm, normalize_quantization


@dataclass
class QwenImage21Config:
    """Fields of the checkpoint's ``transformer/config.json``."""

    patch_size: int = 1
    in_channels: int = 64
    out_channels: int = 64
    num_layers: int = 32
    attention_head_dim: int = 128
    num_attention_heads: int = 32
    context_in_dim: int = 4096
    mlp_ratio: int = 3
    axes_dims_rope: tuple[int, int, int] = (16, 56, 56)
    eps: float = 1e-6
    causal_condition: bool = True
    rope_theta: float = 10000.0
    dtype: str = "bfloat16"

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_pretrained(cls, model_path: str) -> QwenImage21Config:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("transformer", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> QwenImage21Config:
        axes = raw.get("axes_dims_rope", (16, 56, 56))
        return cls(
            patch_size=int(raw.get("patch_size", 1)),
            in_channels=int(raw.get("in_channels", 64)),
            out_channels=int(raw.get("out_channels") or raw.get("in_channels", 64)),
            num_layers=int(raw.get("num_layers", 32)),
            attention_head_dim=int(raw.get("attention_head_dim", 128)),
            num_attention_heads=int(raw.get("num_attention_heads", 32)),
            context_in_dim=int(raw.get("context_in_dim", 4096)),
            mlp_ratio=int(raw.get("mlp_ratio", 3)),
            axes_dims_rope=tuple(int(a) for a in axes),
            eps=float(raw.get("eps", 1e-6)),
            causal_condition=bool(raw.get("causal_condition", True)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


def select_modulation_rows(
    params: torch.Tensor, target_mask: torch.Tensor | None, causal: bool
) -> torch.Tensor:
    """Broadcast per-sample modulation ``(B, D)`` (or ``(B+1, D)``) over tokens.

    With ``causal`` the trailing row is the ``t = 0`` modulation used by every
    non-target token; without it every token uses its own sample's row.
    """
    batch = params.shape[0] - 1 if causal else params.shape[0]
    real = params[:-1] if causal else params
    if target_mask is None:
        return real.unsqueeze(1)
    zero = params[-1:].expand(batch, -1).unsqueeze(1) if causal else real.unsqueeze(1)
    return torch.where(target_mask.view(batch, -1, 1), real.unsqueeze(1), zero)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair RoPE in fp32: ``x`` ``(B, S, H, D)``, cos/sin ``(S, D)``."""
    x_f = x.float()
    x_even = x_f[..., 0::2]
    x_odd = x_f[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    out = x_f * cos[None, :, None, :] + rotated * sin[None, :, None, :]
    return out.to(x.dtype)


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    """RMSNorm with a zero-centred weight: effective scale is ``weight + 1`` (fp32)."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype, device=device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        rrms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rrms * (self.weight.float() + 1)).to(hidden_states.dtype)


class QwenImage21TextProjection(nn.Module):
    def __init__(
        self,
        context_in_dim: int,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(
            context_in_dim, eps=eps, dtype=dtype, device=device
        )
        self.in_layer = LinearBase(
            context_in_dim,
            hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.out_layer = LinearBase(
            hidden_size,
            hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = tinyops.gelu_tanh(self.in_layer(hidden_states).contiguous())
        return self.out_layer(hidden_states)


class QwenImage21SwiGLUFeedForward(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mlp_hidden_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.proj = LinearBase(
            hidden_size,
            mlp_hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.out = LinearBase(
            mlp_hidden_size,
            hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.gate_layer = LinearBase(
            hidden_size,
            mlp_hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = tinyops.silu(self.gate_layer(hidden_states).contiguous())
        return self.out((gate * self.proj(hidden_states)).contiguous())


class QwenImage21Timesteps(nn.Module):
    """Sinusoidal timestep embedding: ``cos`` on the first half, ``sin`` on the second."""

    def __init__(self, timestep_dim: int = 256, max_period: int = 10000, time_factor: float = 1000.0):
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = time_factor
        half = timestep_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = self.time_factor * timestep.float()
        args = timestep[:, None] * self.freqs.to(timestep.device)[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(timestep.dtype)


class QwenImage21TimestepEmbedding(nn.Module):
    """Two-layer MLP (no bias) of the timestep embedder."""

    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.linear_1 = LinearBase(
            in_channels,
            time_embed_dim,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.linear_2 = LinearBase(
            time_embed_dim,
            time_embed_dim,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = tinyops.silu(self.linear_1(hidden_states).contiguous())
        return self.linear_2(hidden_states)


class QwenImage21TimestepProjEmbeddings(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.time_proj = QwenImage21Timesteps(timestep_dim=256)
        self.timestep_embedder = QwenImage21TimestepEmbedding(
            256, embedding_dim, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, timestep: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))


class QwenImage21AdaLayerNormContinuous(nn.Module):
    """Final adaptive norm: scale only (``norm(x) * (1 + linear(silu(temb)))``)."""

    def __init__(
        self,
        embedding_dim: int,
        conditioning_embedding_dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.linear = LinearBase(
            conditioning_embedding_dim,
            embedding_dim,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        scale = self.linear(tinyops.silu(conditioning_embedding.contiguous()))
        scale = select_modulation_rows(scale, target_mask, causal)
        return self.norm(hidden_states) * (1 + scale)


class QwenImage21Rope(nn.Module):
    """3-axis (frame, height, width) RoPE cos/sin tables over the joint sequence."""

    def __init__(
        self,
        theta: float = 10000.0,
        axes_dim: tuple[int, ...] = (16, 56, 56),
        max_pos: int = 8192,
        max_neg: int = 1024,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.axes_dim = tuple(axes_dim)
        self.max_pos = max_pos
        self.max_neg = max_neg
        pos_index = torch.arange(max_pos, dtype=torch.float32, device=device)
        neg_index = torch.arange(max_neg, device=device).flip(0).to(torch.float32) * -1.0 - 1.0
        index = torch.cat([pos_index, neg_index])
        for axis, dim in enumerate(self.axes_dim):
            freqs = torch.outer(
                index,
                1.0
                / torch.pow(
                    torch.tensor(theta, device=device), torch.arange(0, dim, 2, device=device).float() / dim
                ),
            )
            self.register_buffer(f"cos_{axis}", freqs.cos().contiguous(), persistent=False)
            self.register_buffer(f"sin_{axis}", freqs.sin().contiguous(), persistent=False)

    def _lookup(
        self, axis: int, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_table = getattr(self, f"cos_{axis}")
        sin_table = getattr(self, f"sin_{axis}")
        # The table is ``[0, ..., max_pos - 1, -max_neg, ..., -1]`` so negative
        # positions are indexed from the end, exactly like Python's negative indexing.
        idx = torch.where(
            positions >= 0, positions, self.max_pos + self.max_neg + positions
        )
        return cos_table[idx], sin_table[idx]

    def text_cos_sin(
        self, text_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(text_len, device=device)
        parts_cos, parts_sin = [], []
        for axis in range(len(self.axes_dim)):
            cos, sin = self._lookup(axis, positions)
            parts_cos.append(cos)
            parts_sin.append(sin)
        return torch.cat(parts_cos, dim=-1), torch.cat(parts_sin, dim=-1)

    def image_cos_sin(
        self, height: int, width: int, frame_pos: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        height_index = torch.arange(
            -(height - height // 2), height // 2, device=device
        ).repeat_interleave(width)
        width_index = torch.arange(
            -(width - width // 2), width // 2, device=device
        ).repeat(height)
        frame_index = torch.full((height * width,), frame_pos, dtype=torch.long, device=device)
        cos_f, sin_f = self._lookup(0, frame_index)
        cos_h, sin_h = self._lookup(1, height_index)
        cos_w, sin_w = self._lookup(2, width_index)
        return (
            torch.cat([cos_f, cos_h, cos_w], dim=-1),
            torch.cat([sin_f, sin_h, sin_w], dim=-1),
        )

    @staticmethod
    def expand_pairs(x: torch.Tensor) -> torch.Tensor:
        """Each complex frequency drives one interleaved ``(even, odd)`` pair."""
        return x.repeat_interleave(2, dim=-1).contiguous()


class QwenImage21Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.scale = dim_head**-0.5
        self.to_q = LinearBase(
            dim, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_k = LinearBase(
            dim, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_v = LinearBase(
            dim, self.inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_out = nn.Sequential(
            LinearBase(
                self.inner_dim, dim, bias=False, dtype=dtype, device=device, quantization=quantization
            )
        )
        self.norm_q = RMSNorm(dim_head, eps=eps, dtype=dtype, device=device)
        self.norm_k = RMSNorm(dim_head, eps=eps, dtype=dtype, device=device)

    def _attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
    ) -> torch.Tensor:
        """``q`` ``(B, Sq, H, D)``, ``k/v`` ``(B, Sk, H, D)`` -> ``(B, Sq, H, D)``."""
        qh = q.transpose(1, 2).contiguous()
        kh = k.transpose(1, 2).contiguous()
        vh = v.transpose(1, 2).contiguous()
        out = tinyops.attention_prefill(
            qh, kh, vh, is_causal=causal, sm_scale=self.scale
        )
        return out.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer_cache: list[torch.Tensor | None] | None = None,
        kv_mode: str | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        query = self.to_q(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        key = self.to_k(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        value = self.to_v(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        query = self.norm_q(query).to(value.dtype)
        key = self.norm_k(key).to(value.dtype)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)

        if layer_cache is not None:
            if kv_mode == "extract":
                layer_cache[0] = key[:, :prefix_len].clone()
                layer_cache[1] = value[:, :prefix_len].clone()
            elif kv_mode == "cached":
                key = torch.cat([layer_cache[0], key], dim=1)
                value = torch.cat([layer_cache[1], value], dim=1)

        if kv_mode == "cached":
            out = self._attend(query, key, value, causal=False)
        else:
            # prefill: causal text block, then full attention for the target block.
            if prefix_len > 0:
                out_text = self._attend(
                    query[:, :prefix_len],
                    key[:, :prefix_len],
                    value[:, :prefix_len],
                    causal=True,
                )
                out_image = self._attend(query[:, prefix_len:], key, value, causal=False)
                out = torch.cat([out_text, out_image], dim=1)
            else:
                out = self._attend(query, key, value, causal=False)
        out = out.reshape(batch, seq_len, self.inner_dim)
        return self.to_out(out)


class QwenImage21TransformerBlock(nn.Module):
    """Single-stream block; modulation comes from the shared parent projection."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.attn = QwenImage21Attention(
            dim,
            num_attention_heads,
            attention_head_dim,
            eps=eps,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.img_norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.img_mlp = QwenImage21SwiGLUFeedForward(
            dim, dim * mlp_ratio, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        target_mask: torch.Tensor | None,
        causal: bool,
        layer_cache: list[torch.Tensor | None] | None = None,
        kv_mode: str | None = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale1 = select_modulation_rows(scale1, target_mask, causal)
        gate1 = select_modulation_rows(gate1, target_mask, causal)
        attn_input = self.img_norm1(hidden_states) * (1 + scale1)
        attn_output = self.attn(
            attn_input, cos, sin, layer_cache=layer_cache, kv_mode=kv_mode, prefix_len=prefix_len
        )
        hidden_states = hidden_states + torch.tanh(gate1) * attn_output

        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale2 = select_modulation_rows(scale2, target_mask, causal)
        gate2 = select_modulation_rows(gate2, target_mask, causal)
        mlp_input = self.img_norm2(hidden_states) * (1 + scale2)
        hidden_states = hidden_states + torch.tanh(gate2) * self.img_mlp(mlp_input)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states


class QwenImage21Transformer(BaseModel):
    """Qwen-Image 2.1 DiT: predicts the flow-matching velocity of the target latents."""

    def __init__(
        self,
        config: QwenImage21Config,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = normalize_quantization(quantization)
        inner_dim = config.inner_dim
        patch_dim = config.patch_size * config.patch_size
        self.pos_embed = QwenImage21Rope(
            theta=config.rope_theta, axes_dim=config.axes_dims_rope, device=device
        )
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(
            inner_dim, dtype=dtype, device=device, quantization=self.quantization
        )
        self.txt_in = QwenImage21TextProjection(
            config.context_in_dim,
            inner_dim,
            eps=config.eps,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.img_in = LinearBase(
            config.in_channels * patch_dim,
            inner_dim,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            LinearBase(
                inner_dim,
                4 * inner_dim,
                bias=False,
                dtype=dtype,
                device=device,
                quantization=self.quantization,
            ),
        )
        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    inner_dim,
                    config.num_attention_heads,
                    config.attention_head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm_out = QwenImage21AdaLayerNormContinuous(
            inner_dim,
            inner_dim,
            eps=config.eps,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.proj_out = LinearBase(
            inner_dim,
            patch_dim * config.out_channels,
            bias=False,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )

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

    def _cos_sin(
        self,
        text_len: int,
        height: int,
        width: int,
        device: torch.device,
        *,
        image_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image_only:
            cos, sin = self.pos_embed.image_cos_sin(height, width, text_len, device)
        else:
            text_cos, text_sin = self.pos_embed.text_cos_sin(text_len, device)
            image_cos, image_sin = self.pos_embed.image_cos_sin(height, width, text_len, device)
            cos = torch.cat([text_cos, image_cos], dim=0)
            sin = torch.cat([text_sin, image_sin], dim=0)
        return (
            self.pos_embed.expand_pairs(cos),
            self.pos_embed.expand_pairs(sin),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shape: tuple[int, int],
        *,
        kv_cache: list[list[torch.Tensor | None]] | None = None,
        kv_mode: str | None = None,
    ) -> torch.Tensor:
        """Predict the velocity of the packed target latents.

        Args:
            hidden_states: packed target latents ``(B, H_lat * W_lat, in_channels)``.
            encoder_hidden_states: text embeddings ``(B, T_text, context_in_dim)``.
            timestep: ``(B,)`` scaled to ``[0, 1]``.
            img_shape: ``(H_lat, W_lat)`` of the target image in latent tokens.
            kv_cache: per-layer ``[k, v]`` prefix cache (filled on ``"extract"``).
            kv_mode: ``"extract"`` (prefill + store prefix), ``"cached"`` (target
                tokens only, attending over the cached prefix) or ``None``.
        """
        batch = hidden_states.shape[0]
        device = hidden_states.device
        text_len = encoder_hidden_states.shape[1]
        height, width = int(img_shape[0]), int(img_shape[1])
        target_len = height * width
        if hidden_states.shape[1] != target_len:
            raise ValueError(
                f"packed latents have {hidden_states.shape[1]} tokens but img_shape "
                f"{img_shape} needs {target_len}"
            )
        causal = self.config.causal_condition
        if causal:
            timestep_input = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
        else:
            timestep_input = timestep

        if kv_mode == "cached":
            hidden_states = self.img_in(hidden_states)
            cos, sin = self._cos_sin(text_len, height, width, device, image_only=True)
            temb = self.time_text_embed(timestep_input, hidden_states)
            modulation = self.modulation(temb)
            for index, block in enumerate(self.transformer_blocks):
                layer_cache = kv_cache[index] if kv_cache is not None else None
                hidden_states = block(
                    hidden_states,
                    modulation,
                    cos,
                    sin,
                    None,
                    causal,
                    layer_cache=layer_cache,
                    kv_mode="cached",
                )
            return self.proj_out(self.norm_out(hidden_states, temb, None, causal))

        text_hidden = self.txt_in(encoder_hidden_states)
        image_hidden = self.img_in(hidden_states)
        joint = torch.cat([text_hidden, image_hidden], dim=1)
        cos, sin = self._cos_sin(text_len, height, width, device)
        target_mask: torch.Tensor | None = None
        if causal:
            target_mask = torch.zeros(batch, text_len + target_len, dtype=torch.bool, device=device)
            target_mask[:, text_len:] = True
        temb = self.time_text_embed(timestep_input, image_hidden)
        modulation = self.modulation(temb)
        for index, block in enumerate(self.transformer_blocks):
            layer_cache = kv_cache[index] if kv_cache is not None else None
            joint = block(
                joint,
                modulation,
                cos,
                sin,
                target_mask,
                causal,
                layer_cache=layer_cache,
                kv_mode=kv_mode,
                prefix_len=text_len,
            )
        target_hidden = joint[:, text_len:]
        return self.proj_out(self.norm_out(target_hidden, temb, None, causal))

    def _route_weight(self, name: str, tensor: torch.Tensor) -> bool:
        parts = name.split(".")
        for split in range(len(parts) - 1, 0, -1):
            try:
                module = self.get_submodule(".".join(parts[:split]))
            except AttributeError:
                continue
            if isinstance(module, LinearBase):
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
