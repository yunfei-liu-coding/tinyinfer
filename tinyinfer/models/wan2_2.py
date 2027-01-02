"""Wan2.2-TI2V-5B DiT (``WanTransformer3DModel``) with W8A8 quantization.

Implements the single-expert 5B transformer used by Wan2.2-TI2V-5B:
30 blocks of self-attention (3-axis RoPE + RMSNorm-across-heads QK norm),
cross-attention to UMT5 text embeddings, and GELU-tanh FFN, all modulated by
per-token ``scale_shift_table`` parameters.  Both the 1-D timestep path and the
``expand_timesteps`` per-token timestep path of the TI2V pipeline are supported.

Checkpoint names match ``diffusers.WanTransformer3DModel`` exactly.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import reduce

import tinyops
import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel
from .qwen3_vl import RMSNorm, normalize_quantization

# Precision-sensitive modules kept in bf16 even in W8A8 mode.
KEEP_FP_PREFIXES = ("condition_embedder.", "proj_out.")


@dataclass
class Wan22TransformerConfig:
    patch_size: tuple[int, int, int] = (1, 2, 2)
    num_attention_heads: int = 24
    attention_head_dim: int = 128
    in_channels: int = 48
    out_channels: int = 48
    text_dim: int = 4096
    freq_dim: int = 256
    ffn_dim: int = 14336
    num_layers: int = 30
    cross_attn_norm: bool = True
    qk_norm: str = "rms_norm_across_heads"
    eps: float = 1e-6
    image_dim: int | None = None
    added_kv_proj_dim: int | None = None
    rope_max_seq_len: int = 1024
    pos_embed_seq_len: int | None = None
    dtype: str = "bfloat16"

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_pretrained(cls, model_path: str) -> Wan22TransformerConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("transformer", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> Wan22TransformerConfig:
        if isinstance(raw.get("transformer_config"), dict):
            raw = raw["transformer_config"]
        patch_size = raw.get("patch_size", (1, 2, 2))
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size, patch_size)
        in_channels = int(raw.get("in_channels", 48))
        return cls(
            patch_size=tuple(int(v) for v in patch_size),
            num_attention_heads=int(raw.get("num_attention_heads", 24)),
            attention_head_dim=int(raw.get("attention_head_dim", 128)),
            in_channels=in_channels,
            out_channels=int(raw.get("out_channels", in_channels)),
            text_dim=int(raw.get("text_dim", 4096)),
            freq_dim=int(raw.get("freq_dim", 256)),
            ffn_dim=int(raw.get("ffn_dim", 14336)),
            num_layers=int(raw.get("num_layers", 30)),
            cross_attn_norm=bool(raw.get("cross_attn_norm", True)),
            qk_norm=str(raw.get("qk_norm", "rms_norm_across_heads")),
            eps=float(raw.get("eps", 1e-6)),
            image_dim=raw.get("image_dim"),
            added_kv_proj_dim=raw.get("added_kv_proj_dim"),
            rope_max_seq_len=int(raw.get("rope_max_seq_len", 1024)),
            pos_embed_seq_len=raw.get("pos_embed_seq_len"),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class WanFP32LayerNorm(nn.Module):
    """LayerNorm evaluated in fp32, with optional affine parameters."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))
            self.bias = nn.Parameter(torch.zeros(dim, dtype=dtype, device=device))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, self.eps).to(x.dtype)


class WanRotaryPosEmbed(nn.Module):
    """3-axis (t, h, w) rotary embedding for the patchified latent grid."""

    def __init__(
        self,
        attention_head_dim: int,
        patch_size: tuple[int, int, int],
        max_seq_len: int = 1024,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.patch_size = tuple(patch_size)
        self.max_seq_len = max_seq_len
        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim
        self.split_sizes = [t_dim, h_dim, w_dim]
        freqs_cos, freqs_sin = [], []
        for dim in self.split_sizes:
            if dim % 2 != 0 or dim <= 0:
                raise ValueError(f"invalid rotary dim {dim} for attention_head_dim={attention_head_dim}")
            pos = torch.arange(max_seq_len)
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
            freqs = torch.outer(pos, inv_freq)
            freqs_cos.append(freqs.cos().repeat_interleave(2, dim=1).float())
            freqs_sin.append(freqs.sin().repeat_interleave(2, dim=1).float())
        self.register_buffer("freqs_cos", torch.cat(freqs_cos, dim=1), persistent=False)
        self.register_buffer("freqs_sin", torch.cat(freqs_sin, dim=1), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
        max_pos = max(ppf, pph, ppw)
        if max_pos > self.freqs_cos.shape[0]:
            raise ValueError(
                f"latent grid ({ppf}, {pph}, {ppw}) exceeds rope_max_seq_len={self.freqs_cos.shape[0]}"
            )
        cos_parts = self.freqs_cos.split(self.split_sizes, dim=1)
        sin_parts = self.freqs_sin.split(self.split_sizes, dim=1)

        def _compose(parts: tuple[torch.Tensor, ...]) -> torch.Tensor:
            t_part = parts[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
            h_part = parts[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
            w_part = parts[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
            return torch.cat([t_part, h_part, w_part], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)

        cos = _compose(cos_parts)
        sin = _compose(sin_parts)
        # Frequency tables are non-persistent buffers created on CPU; make the
        # composed tensors follow the activations (direct construction without
        # an explicit ``module.to(device)`` must still work).
        return cos.to(hidden_states.device), sin.to(hidden_states.device)


def apply_rotary_emb(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE on ``x`` shaped ``(B, S, H, D)``."""
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(x_f)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.to(x.dtype)


class WanTimestepEmbedding(nn.Module):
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
            in_channels, time_embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_2 = LinearBase(
            time_embed_dim, time_embed_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = tinyops.silu(sample.contiguous())
        return self.linear_2(sample)


class WanTextEmbedder(nn.Module):
    """PixArt-style text projection: linear -> gelu_tanh -> linear."""

    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.linear_1 = LinearBase(
            in_features, hidden_size, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.linear_2 = LinearBase(
            hidden_size, hidden_size, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        hidden = self.linear_1(caption)
        hidden = tinyops.gelu_tanh(hidden.contiguous())
        return self.linear_2(hidden)


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.time_freq_dim = time_freq_dim
        self.time_embedder = WanTimestepEmbedding(
            time_freq_dim, dim, dtype=dtype, device=device, quantization=quantization
        )
        self.time_proj = LinearBase(
            dim, time_proj_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.text_embedder = WanTextEmbedder(
            text_embed_dim, dim, dtype=dtype, device=device, quantization=quantization
        )

    def timesteps_proj(self, timestep: torch.Tensor) -> torch.Tensor:
        half_dim = self.time_freq_dim // 2
        exponent = -math.log(10000.0) * torch.arange(
            half_dim, dtype=torch.float32, device=timestep.device
        )
        exponent = exponent / half_dim
        emb = torch.exp(exponent)
        emb = timestep[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
        if self.time_freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        timestep = self.timesteps_proj(timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))
        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(tinyops.silu(temb.contiguous()))
        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        return temb, timestep_proj, encoder_hidden_states


class WanAttention(nn.Module):
    """Self- or cross-attention with RMSNorm-across-heads QK normalization."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        eps: float = 1e-6,
        cross_attention_dim_head: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = dim_head * heads
        kv_inner_dim = (
            dim_head * heads if cross_attention_dim_head is None else cross_attention_dim_head * heads
        )
        self.to_q = LinearBase(dim, self.inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_k = LinearBase(dim, kv_inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_v = LinearBase(dim, kv_inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_out = nn.ModuleList(
            [
                LinearBase(
                    self.inner_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization
                ),
                nn.Dropout(0.0),
            ]
        )
        self.norm_q = RMSNorm(dim_head * heads, eps=eps, dtype=dtype, device=device)
        self.norm_k = RMSNorm(dim_head * heads, eps=eps, dtype=dtype, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        context_len = context.shape[1]
        query = self.norm_q(self.to_q(hidden_states))
        key = self.norm_k(self.to_k(context))
        value = self.to_v(context)
        query = query.view(batch, seq_len, self.heads, self.dim_head)
        key = key.view(batch, context_len, self.heads, self.dim_head)
        value = value.view(batch, context_len, self.heads, self.dim_head)
        if rotary_emb is not None:
            freqs_cos, freqs_sin = rotary_emb
            query = apply_rotary_emb(query, freqs_cos, freqs_sin)
            key = apply_rotary_emb(key, freqs_cos, freqs_sin)
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        out = tinyops.attention_prefill(q, k, v, is_causal=False, sm_scale=self.dim_head ** -0.5)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.inner_dim).contiguous()
        return self.to_out[0](out)


class WanFeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        inner_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        proj = LinearBase(dim, inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.net = nn.ModuleList(
            [
                _WanGELUProj(proj),
                nn.Dropout(0.0),
                LinearBase(inner_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net[0](x)
        x = self.net[1](x)
        return self.net[2](x)


class _WanGELUProj(nn.Module):
    """``net.0`` of the diffusers FeedForward: linear projection + GELU(tanh)."""

    def __init__(self, proj: LinearBase) -> None:
        super().__init__()
        self.proj = proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.gelu_tanh(self.proj(x).contiguous())


class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        dim_head = dim // num_heads
        self.norm1 = WanFP32LayerNorm(dim, eps, elementwise_affine=False, dtype=dtype, device=device)
        self.attn1 = WanAttention(
            dim, num_heads, dim_head, eps=eps, dtype=dtype, device=device, quantization=quantization
        )
        self.attn2 = WanAttention(
            dim,
            num_heads,
            dim_head,
            eps=eps,
            cross_attention_dim_head=dim_head,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.norm2 = (
            WanFP32LayerNorm(dim, eps, elementwise_affine=True, dtype=dtype, device=device)
            if cross_attn_norm
            else nn.Identity()
        )
        self.ffn = WanFeedForward(
            dim, ffn_dim, dtype=dtype, device=device, quantization=quantization
        )
        self.norm3 = WanFP32LayerNorm(dim, eps, elementwise_affine=False, dtype=dtype, device=device)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, dim, dtype=dtype, device=device) / dim**0.5
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if temb.ndim == 4:
            # (B, S, 6, dim) — per-token timestep (TI2V expand_timesteps path)
            chunks = (self.scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = [
                chunk.squeeze(2) for chunk in chunks
            ]
        else:
            # (B, 6, dim) — one timestep per batch element
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        norm_hidden = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(
            hidden_states
        )
        attn_output = self.attn1(norm_hidden, None, rotary_emb)
        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

        norm_hidden = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden, encoder_hidden_states, None)
        hidden_states = hidden_states + attn_output

        norm_hidden = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            hidden_states
        )
        ff_output = self.ffn(norm_hidden)
        hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)
        return hidden_states


class Wan22Transformer(BaseModel):
    """Wan2.2-TI2V-5B diffusion transformer (latent patch transformer)."""

    def __init__(
        self,
        config: Wan22TransformerConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        if config.qk_norm != "rms_norm_across_heads":
            raise ValueError(f"unsupported qk_norm: {config.qk_norm!r}")
        if config.image_dim is not None or config.added_kv_proj_dim is not None:
            raise ValueError("only text-to-video Wan2.2-TI2V-5B checkpoints are supported")
        if config.pos_embed_seq_len is not None:
            raise ValueError("pos_embed_seq_len is not supported")
        if len(config.patch_size) != 3 or any(p <= 0 for p in config.patch_size):
            raise ValueError(f"invalid patch_size: {config.patch_size}")
        self.config = config
        self.quantization = normalize_quantization(quantization)
        inner_dim = config.inner_dim
        out_channels = config.out_channels
        self.rope = WanRotaryPosEmbed(
            config.attention_head_dim, config.patch_size, max_seq_len=config.rope_max_seq_len
        )
        self.patch_embedding = nn.Conv3d(
            config.in_channels,
            inner_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            dtype=dtype,
            device=device,
        )
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=config.freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=config.text_dim,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim,
                    config.ffn_dim,
                    config.num_attention_heads,
                    cross_attn_norm=config.cross_attn_norm,
                    eps=config.eps,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm_out = WanFP32LayerNorm(
            inner_dim, config.eps, elementwise_affine=False, dtype=dtype, device=device
        )
        self.proj_out = LinearBase(
            inner_dim,
            out_channels * reduce(lambda a, b: a * b, config.patch_size, 1),
            bias=True,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim, dtype=dtype, device=device) / inner_dim**0.5
        )

    @torch.no_grad()
    def quantize_weights(self) -> int:
        if self.quantization is None:
            return 0
        count = 0
        for module_name, module in self.named_modules():
            if isinstance(module, LinearBase):
                if module_name == "proj_out" or module_name.startswith(KEEP_FP_PREFIXES):
                    continue
                module.quantize_weights()
                count += 1
        return count

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Denoise one step.

        ``hidden_states``: ``(B, in_channels, T, H, W)`` latent video;
        ``timestep``: scalar, ``(B,)``, or ``(B, num_tokens)`` (TI2V);
        ``encoder_hidden_states``: ``(B, L, text_dim)`` UMT5 embeddings.
        Returns velocity ``(B, out_channels, T, H, W)``.
        """
        batch, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        if num_frames % p_t or height % p_h or width % p_w:
            raise ValueError(
                f"latent shape {(num_frames, height, width)} is not divisible by patch_size {self.config.patch_size}"
            )
        post_f, post_h, post_w = num_frames // p_t, height // p_h, width // p_w

        if timestep.ndim == 0:
            timestep = timestep.expand(batch)
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep_flat = timestep.flatten()
        else:
            ts_seq_len = None
            timestep_flat = timestep.reshape(-1)

        rotary_emb = self.rope(hidden_states)
        x = self.patch_embedding(hidden_states)
        x = x.flatten(2).transpose(1, 2).contiguous()

        temb, timestep_proj, encoder_hidden_states = self.condition_embedder(
            timestep_flat, encoder_hidden_states, timestep_seq_len=ts_seq_len
        )
        if ts_seq_len is not None:
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        for block in self.blocks:
            x = block(x, encoder_hidden_states, timestep_proj, rotary_emb)

        if temb.ndim == 3:
            shift, scale = (
                self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)
            ).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

        x = (self.norm_out(x.float()) * (1 + scale) + shift).type_as(x)
        x = self.proj_out(x)
        x = x.reshape(batch, post_f, post_h, post_w, p_t, p_h, p_w, -1)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3)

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
