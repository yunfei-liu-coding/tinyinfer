"""F5-TTS (``F5TTS_v1_Base``): flow-matching DiT with ConvNeXt text encoder.

Mirrors the official ``f5_tts.model.backbones.dit.DiT`` + ``CFM`` inference
path:

* ``TextEmbedding``: character/pinyin token embedding + sinusoidal positions +
  4 ConvNeXt-V2 blocks (GRN), padding tokens masked to zero.
* ``InputEmbedding``: concat(noised mel, reference mel, text embedding) ->
  linear -> depthwise ConvPositionEmbedding (kernel 31) residual.
* 22 ``DiTBlock`` layers: AdaLN-zero modulated self-attention (RoPE over the
  whole head dim, x-transformers layout) + GELU(tanh) FFN.
* Final AdaLN + linear head predicts the flow velocity of 100-dim log-mel
  frames (24 kHz, hop 256).
* ``sample`` runs the Euler ODE (32 steps by default) with empirically pruned
  step sampling (``use_epss``), sway sampling (``coef=-1``) and classifier-free
  guidance (``cfg_strength=2``) packed as one batch of two.

Linear layers are :class:`LinearBase` (``quantization="w8a8"`` supported);
convolutions / attention / normalisations stay floating point.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel

_EPSS_STEPS = {
    5: [0, 2, 4, 8, 16, 32],
    6: [0, 2, 4, 6, 8, 16, 32],
    7: [0, 2, 4, 6, 8, 16, 24, 32],
    10: [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
    12: [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
    16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
}


def normalize_quantization(value: str | None) -> str | None:
    if value in (None, "", "none"):
        return None
    if value == "w8a8":
        return value
    raise ValueError(f"unsupported quantization: {value!r} (supported: 'w8a8')")


@dataclass
class F5TTSConfig:
    """F5-TTS architecture + sampling defaults (tinyinfer ``config.json``)."""

    model_type: str = "f5_tts"
    dim: int = 1024
    depth: int = 22
    heads: int = 16
    dim_head: int = 64
    ff_mult: int = 2
    mel_dim: int = 100
    text_dim: int = 512
    text_num_embeds: int = 2545
    conv_layers: int = 4
    conv_mult: int = 2
    text_mask_padding: bool = True
    sample_rate: int = 24000
    hop_length: int = 256
    n_fft: int = 1024
    win_length: int = 1024
    n_mels: int = 100
    target_rms: float = 0.1
    cross_fade_duration: float = 0.15
    nfe_step: int = 32
    cfg_strength: float = 2.0
    sway_sampling_coef: float = -1.0
    vocab_file: str = "vocab.txt"
    vocoder_file: str = "vocos/model.safetensors"
    vocos: dict = field(default_factory=dict)
    dtype: str = "float32"

    @classmethod
    def from_pretrained(cls, model_path: str) -> F5TTSConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, raw: dict) -> F5TTSConfig:
        return cls(
            model_type=raw.get("model_type", "f5_tts"),
            dim=int(raw.get("dim", 1024)),
            depth=int(raw.get("depth", 22)),
            heads=int(raw.get("heads", 16)),
            dim_head=int(raw.get("dim_head", 64)),
            ff_mult=int(raw.get("ff_mult", 2)),
            mel_dim=int(raw.get("mel_dim", 100)),
            text_dim=int(raw.get("text_dim", 512)),
            text_num_embeds=int(raw.get("text_num_embeds", 2545)),
            conv_layers=int(raw.get("conv_layers", 4)),
            conv_mult=int(raw.get("conv_mult", 2)),
            text_mask_padding=bool(raw.get("text_mask_padding", True)),
            sample_rate=int(raw.get("sample_rate", 24000)),
            hop_length=int(raw.get("hop_length", 256)),
            n_fft=int(raw.get("n_fft", 1024)),
            win_length=int(raw.get("win_length", 1024)),
            n_mels=int(raw.get("n_mels", 100)),
            target_rms=float(raw.get("target_rms", 0.1)),
            cross_fade_duration=float(raw.get("cross_fade_duration", 0.15)),
            nfe_step=int(raw.get("nfe_step", 32)),
            cfg_strength=float(raw.get("cfg_strength", 2.0)),
            sway_sampling_coef=float(raw.get("sway_sampling_coef", -1.0)),
            vocab_file=str(raw.get("vocab_file", "vocab.txt")),
            vocoder_file=str(raw.get("vocoder_file", "vocos/model.safetensors")),
            vocos=dict(raw.get("vocos") or {}),
            dtype=raw.get("torch_dtype", raw.get("dtype", "float32")),
        )


def precompute_freqs_cis(
    dim: int, end: int, theta: float = 10000.0, device: torch.device | None = None
) -> torch.Tensor:
    """Sinusoidal text positions: ``[cos(t / theta^(2i/dim)), sin(...)]`` over ``dim``."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device)[: dim // 2].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


def get_epss_timesteps(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Empirically pruned step sampling grid (fallback: uniform linspace)."""
    t = _EPSS_STEPS.get(n)
    if not t:
        return torch.linspace(0, 1, n + 1, device=device, dtype=dtype)
    return (1 / 32) * torch.tensor(t, device=device, dtype=dtype)


def lens_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    if max_len is None:
        max_len = int(lengths.amax().item())
    seq = torch.arange(max_len, device=lengths.device)
    return seq[None, :] < lengths[:, None]


class SinusPositionEmbedding(nn.Module):
    """Sinusoidal timestep embedding of width ``dim`` (scale 1000)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        freq_embed_dim: int = 256,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(
            LinearBase(
                freq_embed_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization
            ),
            nn.SiLU(),
            LinearBase(dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization),
        )
        self.compute_dtype = dtype or torch.float32

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        hidden = self.time_embed(timestep).to(self.compute_dtype)
        return self.time_mlp(hidden)


class GRN(nn.Module):
    """Global response normalisation (ConvNeXt-V2)."""

    def __init__(
        self, dim: int, dtype: torch.dtype | None = None, device: torch.device | None = None
    ) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim, dtype=dtype, device=device))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """Depthwise conv (k=7) + LayerNorm + pointwise MLP + GRN, residual."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=7, padding=3, groups=dim, dtype=dtype, device=device
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.pwconv1 = LinearBase(
            dim, intermediate_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.act = nn.GELU()
        self.grn = GRN(intermediate_dim, dtype=dtype, device=device)
        self.pwconv2 = LinearBase(
            intermediate_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return residual + x


class TextEmbedding(nn.Module):
    """Character/pinyin tokens -> ``(B, T_audio, text_dim)`` with ConvNeXt-V2 context."""

    def __init__(
        self,
        text_num_embeds: int,
        text_dim: int,
        conv_layers: int,
        conv_mult: int,
        mask_padding: bool,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None,
        max_pos: int = 8192,
    ) -> None:
        super().__init__()
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim, dtype=dtype, device=device)
        self.mask_padding = mask_padding
        self.freqs_cis = precompute_freqs_cis(text_dim, max_pos, device=device).to(dtype)
        self.text_blocks = nn.Sequential(
            *[
                ConvNeXtV2Block(
                    text_dim,
                    text_dim * conv_mult,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                )
                for _ in range(conv_layers)
            ]
        )

    def forward(self, text: torch.Tensor, seq_len: int, drop_text: bool = False) -> torch.Tensor:
        """``text`` holds vocab ids (0-based) padded with ``-1``; output has ``seq_len`` frames."""
        text = text + 1  # 0 is the filler token
        text = text[:, :seq_len]
        text = F.pad(text, (0, seq_len - text.shape[1]), value=0)
        text_mask = text == 0
        if drop_text:
            text = torch.zeros_like(text)
        text = self.text_embed(text)
        if seq_len > self.freqs_cis.shape[0]:
            freqs = precompute_freqs_cis(
                self.freqs_cis.shape[1], seq_len, device=self.freqs_cis.device
            ).to(self.freqs_cis.dtype)
        else:
            freqs = self.freqs_cis[:seq_len]
        text = text + freqs
        if self.mask_padding:
            mask = text_mask.unsqueeze(-1)
            text = text.masked_fill(mask, 0.0)
            for block in self.text_blocks:
                text = block(text)
                text = text.masked_fill(mask, 0.0)
        else:
            text = self.text_blocks(text)
        return text


class ConvPositionEmbedding(nn.Module):
    """Depthwise conv (kernel 31, 16 groups) + Mish, twice, residual in InputEmbedding."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 31,
        groups: int = 16,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv1d = nn.Sequential(
            nn.Conv1d(
                dim,
                dim,
                kernel_size,
                groups=groups,
                padding=kernel_size // 2,
                dtype=dtype,
                device=device,
            ),
            nn.Mish(),
            nn.Conv1d(
                dim,
                dim,
                kernel_size,
                groups=groups,
                padding=kernel_size // 2,
                dtype=dtype,
                device=device,
            ),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        for block in self.conv1d:
            x = block(x)
        return x.permute(0, 2, 1)


class InputEmbedding(nn.Module):
    def __init__(
        self,
        mel_dim: int,
        text_dim: int,
        out_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.proj = LinearBase(
            mel_dim * 2 + text_dim,
            out_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.conv_pos_embed = ConvPositionEmbedding(out_dim, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text_embed: torch.Tensor,
        drop_audio_cond: bool = False,
    ) -> torch.Tensor:
        if drop_audio_cond:
            cond = torch.zeros_like(cond)
        x = self.proj(torch.cat((x, cond, text_embed), dim=-1))
        return self.conv_pos_embed(x) + x


class AdaLayerNorm(nn.Module):
    """AdaLN-zero: 6-way shift/scale/gate modulation of attention and FFN."""

    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = LinearBase(
            dim, dim * 6, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6, dtype=dtype, device=device)

    def forward(
        self, x: torch.Tensor, emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(emb, 6, dim=1)
        x = self.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNormFinal(nn.Module):
    """AdaLN-zero final modulation: scale + shift only."""

    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = LinearBase(
            dim, dim * 2, bias=True, dtype=dtype, device=device, quantization=quantization
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=1)
        return self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int,
        dropout: float = 0.0,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(
            nn.Sequential(
                LinearBase(
                    dim, inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization
                ),
                nn.GELU(approximate="tanh"),
            ),
            nn.Dropout(dropout),
            LinearBase(inner_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class RotaryEmbedding(nn.Module):
    """x-transformers RoPE layout: ``inv_freq`` stays fp32, freqs are duplicated per pair."""

    def __init__(
        self, dim: int, base: float = 10000.0, device: torch.device | None = None
    ) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        self.register_buffer("inv_freq", inv_freq)

    def _apply(self, fn, *args, **kwargs):
        def convert(buffer: torch.Tensor) -> torch.Tensor:
            converted = fn(buffer)
            if converted.dtype in (torch.float16, torch.bfloat16):
                return buffer.to(device=converted.device, dtype=torch.float32)
            return converted

        return super()._apply(convert, *args, **kwargs)

    def forward(self, seq_len: int) -> torch.Tensor:
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", t.type_as(self.inv_freq), self.inv_freq)
        freqs = torch.stack((freqs, freqs), dim=-1).flatten(-2)
        return freqs


def apply_rotary_pos_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """``x``: ``(B, H, N, D)``; ``freqs``: ``(N, D)`` with paired duplicate entries."""
    orig_dtype = x.dtype
    cos = freqs.cos()[None, None]
    sin = freqs.sin()[None, None]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    out = x * cos + rotated * sin
    return out.to(orig_dtype)


class Attention(nn.Module):
    """Multi-head self-attention with full-dim RoPE (no bias-free qk norm)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = dim_head * heads
        self.to_q = LinearBase(dim, self.inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_k = LinearBase(dim, self.inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_v = LinearBase(dim, self.inner_dim, bias=True, dtype=dtype, device=device, quantization=quantization)
        self.to_out = nn.ModuleList(
            [
                LinearBase(self.inner_dim, dim, bias=True, dtype=dtype, device=device, quantization=quantization),
                nn.Dropout(0.0),
            ]
        )

    def forward(
        self, x: torch.Tensor, freqs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch = x.shape[0]
        query = self.to_q(x).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        key = self.to_k(x).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        value = self.to_v(x).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        query = apply_rotary_pos_emb(query, freqs)
        key = apply_rotary_pos_emb(key, freqs)
        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :].expand(batch, self.heads, query.shape[2], key.shape[2])
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(batch, -1, self.inner_dim)
        out = out.to(query.dtype)
        out = self.to_out[0](out)
        out = self.to_out[1](out)
        if mask is not None:
            out = out.masked_fill(~mask.unsqueeze(-1), 0.0)
        return out


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        ff_mult: int,
        dropout: float,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.attn_norm = AdaLayerNorm(dim, dtype=dtype, device=device, quantization=quantization)
        self.attn = Attention(
            dim, heads, dim_head, dtype=dtype, device=device, quantization=quantization
        )
        self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6, dtype=dtype, device=device)
        self.ff = FeedForward(
            dim, ff_mult, dropout=dropout, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        freqs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, t)
        attn_output = self.attn(norm, freqs, mask=mask)
        x = x + gate_msa.unsqueeze(1) * attn_output
        norm = self.ff_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        x = x + gate_mlp.unsqueeze(1) * self.ff(norm)
        return x


class DiT(nn.Module):
    """F5-TTS flow-matching transformer (velocity field over log-mel frames)."""

    def __init__(
        self,
        config: F5TTSConfig,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.dim = config.dim
        self.depth = config.depth
        self.time_embed = TimestepEmbedding(
            config.dim, dtype=dtype, device=device, quantization=quantization
        )
        self.text_embed = TextEmbedding(
            config.text_num_embeds,
            config.text_dim,
            config.conv_layers,
            config.conv_mult,
            config.text_mask_padding,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.input_embed = InputEmbedding(
            config.mel_dim,
            config.text_dim,
            config.dim,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.rotary_embed = RotaryEmbedding(config.dim_head, device=device)
        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    config.dim,
                    config.heads,
                    config.dim_head,
                    config.ff_mult,
                    dropout=0.0,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                )
                for _ in range(config.depth)
            ]
        )
        self.norm_out = AdaLayerNormFinal(
            config.dim, dtype=dtype, device=device, quantization=quantization
        )
        self.proj_out = LinearBase(
            config.dim, config.mel_dim, bias=True, dtype=dtype, device=device, quantization=quantization
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        time: torch.Tensor,
        *,
        text: torch.Tensor | None = None,
        text_embeds: tuple[torch.Tensor, torch.Tensor] | None = None,
        mask: torch.Tensor | None = None,
        drop_audio_cond: bool = False,
        drop_text: bool = False,
        cfg_infer: bool = False,
    ) -> torch.Tensor:
        """Predict the flow velocity for noised mel ``x`` at time ``time``."""
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)
        t = self.time_embed(time)
        if cfg_infer:
            if text_embeds is None:
                text_embeds = (
                    self.text_embed(text, seq_len, drop_text=False),
                    self.text_embed(text, seq_len, drop_text=True),
                )
            text_cond, text_uncond = text_embeds
            x_cond = self.input_embed(x, cond, text_cond, drop_audio_cond=False)
            x_uncond = self.input_embed(x, cond, text_uncond, drop_audio_cond=True)
            x = torch.cat((x_cond, x_uncond), dim=0)
            t = torch.cat((t, t), dim=0)
            if mask is not None:
                mask = torch.cat((mask, mask), dim=0)
        else:
            if text_embeds is not None:
                text_embed = text_embeds[1] if drop_text else text_embeds[0]
            else:
                text_embed = self.text_embed(text, seq_len, drop_text=drop_text)
            x = self.input_embed(x, cond, text_embed, drop_audio_cond=drop_audio_cond)
        freqs = self.rotary_embed(seq_len)
        for block in self.transformer_blocks:
            x = block(x, t, freqs, mask=mask)
        x = self.norm_out(x, t)
        return self.proj_out(x)


class F5TTSModel(BaseModel):
    """F5-TTS flow-matching model + Euler/CFG sampler."""

    def __init__(
        self,
        config: F5TTSConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.device = device
        self.quantization = normalize_quantization(quantization)
        self.transformer = DiT(config, dtype, device, self.quantization)

    # ------------------------------------------------------------------ weights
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

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Strict load with checkpoint names ``transformer.*`` (``ema_model.`` stripped)."""
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in params:
                default_weight_loader(params[name], tensor)
            elif name in buffers:
                buffer = buffers[name]
                if tuple(buffer.shape) != tuple(tensor.shape):
                    raise ValueError(
                        f"buffer shape mismatch for {name}: {tuple(buffer.shape)} vs {tuple(tensor.shape)}"
                    )
                buffer.copy_(tensor)
            else:
                raise KeyError(f"unexpected f5_tts weight: {name}")
            loaded.add(name)
        missing = (set(params) | set(buffers)) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} f5_tts weights, e.g. {sorted(missing)[:8]}")
        return loaded

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text: torch.Tensor,
        time: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        drop_audio_cond: bool = False,
        drop_text: bool = False,
        cfg_infer: bool = False,
        text_embeds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.transformer(
            x,
            cond,
            time,
            text=text,
            text_embeds=text_embeds,
            mask=mask,
            drop_audio_cond=drop_audio_cond,
            drop_text=drop_text,
            cfg_infer=cfg_infer,
        )

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        text: torch.Tensor,
        duration: int | torch.Tensor,
        *,
        steps: int = 32,
        cfg_strength: float = 2.0,
        sway_sampling_coef: float | None = -1.0,
        seed: int | None = None,
        use_epss: bool = True,
        max_duration: int = 65536,
    ) -> torch.Tensor:
        """Generate log-mel frames from reference mel ``cond`` (B, T_ref, mel_dim).

        ``text``: ``(B, nt)`` vocab ids padded with ``-1``. Returns
        ``(B, max_duration, mel_dim)`` where the reference span is kept as ``cond``.
        """
        if cond.ndim != 3:
            raise ValueError(f"cond must be (B, T, mel_dim) log-mel, got {tuple(cond.shape)}")
        cond = cond.to(self.dtype)
        batch, cond_seq_len, device = *cond.shape[:2], cond.device
        lens = torch.full((batch,), cond_seq_len, device=device, dtype=torch.long)

        cond_mask = lens_to_mask(lens)
        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)
        duration = torch.maximum(torch.maximum((text != -1).sum(dim=-1), lens) + 1, duration)
        duration = duration.clamp(max=max_duration)
        max_frames = int(duration.amax().item())

        cond = F.pad(cond, (0, 0, 0, max_frames - cond_seq_len), value=0.0)
        cond_mask = F.pad(cond_mask, (0, max_frames - cond_mask.shape[-1]), value=False).unsqueeze(-1)
        step_cond = torch.where(cond_mask, cond, torch.zeros_like(cond))
        mask = lens_to_mask(duration) if batch > 1 else None

        text_embeds = None
        if cfg_strength >= 1e-5:
            text_embeds = (
                self.transformer.text_embed(text, max_frames, drop_text=False),
                self.transformer.text_embed(text, max_frames, drop_text=True),
            )

        def velocity(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            if cfg_strength < 1e-5:
                return self.transformer(
                    x,
                    step_cond,
                    t,
                    text=text,
                    text_embeds=text_embeds,
                    mask=mask,
                    drop_audio_cond=False,
                    drop_text=False,
                )
            pred_cfg = self.transformer(
                x, step_cond, t, text=text, text_embeds=text_embeds, mask=mask, cfg_infer=True
            )
            pred, null_pred = torch.chunk(pred_cfg, 2, dim=0)
            return pred + (pred - null_pred) * cfg_strength

        y0 = []
        for dur in duration:
            if seed is not None:
                torch.manual_seed(seed)
            y0.append(torch.randn(int(dur), self.config.mel_dim, device=device, dtype=step_cond.dtype))
        x = torch.nn.utils.rnn.pad_sequence(y0, padding_value=0.0, batch_first=True)

        time_dtype = torch.promote_types(step_cond.dtype, torch.float32)
        if use_epss:
            t = get_epss_timesteps(steps, device=device, dtype=time_dtype)
        else:
            t = torch.linspace(0, 1, steps + 1, device=device, dtype=time_dtype)
        if sway_sampling_coef is not None:
            t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)

        for i in range(steps):
            dt = t[i + 1] - t[i]
            x = x + dt * velocity(t[i], x)

        return torch.where(cond_mask, cond, x)
