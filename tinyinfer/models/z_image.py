"""Z-Image / Z-Image-Turbo single-stream DiT (``ZImageTransformer2DModel``).

An S3-DiT with 30 main single-stream blocks plus 2 noise-refiner blocks (image
tokens, adaLN-modulated) and 2 context-refiner blocks (caption tokens, no
modulation).  Image latents (16 channels, patch 2x2 -> 64-dim patches) and
Qwen3 caption embeddings (2560-d -> 3840-d) share one non-causal attention
sequence ``[x | cap]``.

Positional encoding is 3-axis RoPE (frame, height, width) with the interleaved
(complex-pair) layout; caption tokens advance the frame axis from 1 while the
image freezes it at ``ceil(len(cap) / 32) * 32 + 1`` and lays its tokens out on
an ``(H/16, W/16)`` grid.  Both streams are padded to a multiple of 32 with the
learned ``cap_pad_token`` / ``x_pad_token`` (caption pads take the trailing
frame positions, image pads sit at ``(0, 0, 0)``).  For a single image diffusers
does not build an attention mask, so these pad tokens stay in the attention
sequence and influence real tokens; this port therefore keeps them exactly.

The timestep enters as ``(1000 - t) / 1000`` (diffusers pipeline convention),
is multiplied by ``t_scale = 1000`` and embedded by a sinusoidal + 2-layer MLP
``t_embedder``; every modulated block projects it with its own ``adaLN`` linear
into ``[scale_msa, gate_msa, scale_mlp, gate_mlp]`` (gates ``tanh``, scales
``1 + scale``).  ``t_embedder`` and ``cap_embedder`` stay in bfloat16 even in
W8A8 mode (diffusers flags them precision sensitive).

Module and parameter names mirror the diffusers checkpoint exactly, so
``tools/convert_z_image_checkpoint.py`` can stream the weights unchanged.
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

SEQ_MULTI_OF = 32
ADALN_EMBED_DIM = 256
# Precision-sensitive layers kept in bfloat16 even in W8A8 checkpoints.
KEEP_FP_PREFIXES = ("t_embedder.", "cap_embedder.")


@dataclass
class ZImageConfig:
    """Fields of the checkpoint's ``transformer/config.json``."""

    all_patch_size: tuple[int, ...] = (2,)
    all_f_patch_size: tuple[int, ...] = (1,)
    in_channels: int = 16
    dim: int = 3840
    n_layers: int = 30
    n_refiner_layers: int = 2
    n_heads: int = 30
    n_kv_heads: int = 30
    norm_eps: float = 1e-5
    qk_norm: bool = True
    cap_feat_dim: int = 2560
    rope_theta: float = 256.0
    t_scale: float = 1000.0
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    axes_lens: tuple[int, int, int] = (1536, 512, 512)
    dtype: str = "bfloat16"

    @property
    def patch_size(self) -> int:
        return int(self.all_patch_size[0])

    @property
    def f_patch_size(self) -> int:
        return int(self.all_f_patch_size[0])

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def patch_key(self) -> str:
        return f"{self.patch_size}-{self.f_patch_size}"

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * self.f_patch_size * self.in_channels

    @classmethod
    def from_pretrained(cls, model_path: str) -> ZImageConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("transformer", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> ZImageConfig:
        return cls(
            all_patch_size=tuple(int(v) for v in raw.get("all_patch_size", (2,))),
            all_f_patch_size=tuple(int(v) for v in raw.get("all_f_patch_size", (1,))),
            in_channels=int(raw.get("in_channels", 16)),
            dim=int(raw.get("dim", 3840)),
            n_layers=int(raw.get("n_layers", 30)),
            n_refiner_layers=int(raw.get("n_refiner_layers", 2)),
            n_heads=int(raw.get("n_heads", 30)),
            n_kv_heads=int(raw.get("n_kv_heads", 30)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            qk_norm=bool(raw.get("qk_norm", True)),
            cap_feat_dim=int(raw.get("cap_feat_dim", 2560)),
            rope_theta=float(raw.get("rope_theta", 256.0)),
            t_scale=float(raw.get("t_scale", 1000.0)),
            axes_dims=tuple(int(a) for a in raw.get("axes_dims", (32, 48, 48))),
            axes_lens=tuple(int(a) for a in raw.get("axes_lens", (1536, 512, 512))),
            dtype=str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))),
        )


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair RoPE in fp32: ``x`` ``(B, S, H, D)``, cos/sin ``(S, D)``."""
    x_f = x.float()
    x_even = x_f[..., 0::2]
    x_odd = x_f[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    out = x_f * cos[None, :, None, :] + rotated * sin[None, :, None, :]
    return out.to(x.dtype)


def sinusoidal_timestep_embedding(
    t: torch.Tensor, dim: int, max_period: float = 10000.0
) -> torch.Tensor:
    """``t`` ``(B,)`` fp32 -> ``(B, dim)`` fp32 (cos on the first half, sin on the second)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t.float()[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ZImageTimestepEmbedder(nn.Module):
    """Sinusoidal embedding + 2-layer MLP (``t_embedder.mlp.{0,2}``, both with bias)."""

    def __init__(
        self,
        out_size: int,
        mid_size: int = 1024,
        frequency_embedding_size: int = 256,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            LinearBase(
                frequency_embedding_size,
                mid_size,
                bias=True,
                dtype=dtype,
                device=device,
                quantization=quantization,
            ),
            nn.SiLU(),
            LinearBase(
                mid_size,
                out_size,
                bias=True,
                dtype=dtype,
                device=device,
                quantization=quantization,
            ),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = sinusoidal_timestep_embedding(t, self.frequency_embedding_size)
        t_freq = t_freq.to(self.mlp[0]._out_dtype)
        return self.mlp(t_freq)


class ZImageRopeEmbedder(nn.Module):
    """Per-axis RoPE cos/sin tables: fp64 frequency grid cast to fp32 angles."""

    def __init__(
        self,
        theta: float = 256.0,
        axes_dims: tuple[int, ...] = (32, 48, 48),
        axes_lens: tuple[int, ...] = (1536, 512, 512),
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if len(axes_dims) != len(axes_lens):
            raise ValueError("axes_dims and axes_lens must have the same length")
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = tuple(axes_lens)
        for axis, (dim, length) in enumerate(zip(axes_dims, axes_lens)):
            freqs = 1.0 / (
                theta
                ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim)
            )
            timestep = torch.arange(length, dtype=torch.float64, device=device)
            angles = torch.outer(timestep, freqs).float()
            self.register_buffer(
                f"cos_{axis}", angles.cos().contiguous(), persistent=False
            )
            self.register_buffer(
                f"sin_{axis}", angles.sin().contiguous(), persistent=False
            )

    def lookup(
        self, axis: int, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_table = getattr(self, f"cos_{axis}")
        sin_table = getattr(self, f"sin_{axis}")
        return cos_table[positions], sin_table[positions]

    @staticmethod
    def expand_pairs(x: torch.Tensor) -> torch.Tensor:
        """Each complex frequency drives one interleaved ``(even, odd)`` pair."""
        return x.repeat_interleave(2, dim=-1).contiguous()


class ZImageAttention(nn.Module):
    """Single-stream MHA: 30 heads x 128, per-head QK RMSNorm, 3-axis RoPE."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        qk_norm: bool = True,
        eps: float = 1e-5,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.scale = dim_head**-0.5
        inner_dim = heads * dim_head
        self.to_q = LinearBase(
            dim, inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_k = LinearBase(
            dim, inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_v = LinearBase(
            dim, inner_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.to_out = nn.Sequential(
            LinearBase(
                inner_dim, dim, bias=False, dtype=dtype, device=device, quantization=quantization
            )
        )
        self.norm_q = (
            RMSNorm(dim_head, eps=eps, dtype=dtype, device=device) if qk_norm else None
        )
        self.norm_k = (
            RMSNorm(dim_head, eps=eps, dtype=dtype, device=device) if qk_norm else None
        )

    def forward(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        query = self.to_q(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        key = self.to_k(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        value = self.to_v(hidden_states).view(batch, seq_len, self.heads, self.head_dim)
        if self.norm_q is not None:
            query = self.norm_q(query)
            key = self.norm_k(key)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        qh = query.transpose(1, 2).contiguous()
        kh = key.transpose(1, 2).contiguous()
        vh = value.transpose(1, 2).contiguous()
        out = tinyops.attention_prefill(qh, kh, vh, is_causal=False, sm_scale=self.scale)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.heads * self.head_dim)
        return self.to_out[0](out)


class ZImageFeedForward(nn.Module):
    """SwiGLU FFN: ``w2(silu(w1(x)) * w3(x))`` (all linear layers without bias)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.w1 = LinearBase(
            dim, hidden_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.w2 = LinearBase(
            hidden_dim, dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )
        self.w3 = LinearBase(
            dim, hidden_dim, bias=False, dtype=dtype, device=device, quantization=quantization
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = tinyops.silu(self.w1(x).contiguous())
        return self.w2((gate * self.w3(x)).contiguous())


class ZImageTransformerBlock(nn.Module):
    """Refiner/main block; adaLN modulation only when ``modulation=True``."""

    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        modulation: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.modulation = modulation
        self.attention = ZImageAttention(
            dim,
            n_heads,
            dim // n_heads,
            qk_norm=qk_norm,
            eps=1e-5,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.feed_forward = ZImageFeedForward(
            dim,
            int(dim / 3 * 8),
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.attention_norm1 = RMSNorm(dim, eps=norm_eps, dtype=dtype, device=device)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps, dtype=dtype, device=device)
        self.attention_norm2 = RMSNorm(dim, eps=norm_eps, dtype=dtype, device=device)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps, dtype=dtype, device=device)
        if modulation:
            self.adaLN_modulation = nn.Sequential(
                LinearBase(
                    min(dim, ADALN_EMBED_DIM),
                    4 * dim,
                    bias=True,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        adaln_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modulation:
            mod = self.adaLN_modulation(adaln_input)
            scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
            gate_msa = gate_msa.tanh()
            gate_mlp = gate_mlp.tanh()
            scale_msa = 1.0 + scale_msa
            scale_mlp = 1.0 + scale_mlp
            attn_out = self.attention(self.attention_norm1(x) * scale_msa, cos, sin)
            x = x + gate_msa * self.attention_norm2(attn_out)
            x = x + gate_mlp * self.ffn_norm2(
                self.feed_forward(self.ffn_norm1(x) * scale_mlp)
            )
        else:
            attn_out = self.attention(self.attention_norm1(x), cos, sin)
            x = x + self.attention_norm2(attn_out)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class ZImageFinalLayer(nn.Module):
    """``LayerNorm(x) * (1 + adaLN(silu(temb)))`` followed by the patch projection."""

    def __init__(
        self,
        hidden_size: int,
        out_channels: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = LinearBase(
            hidden_size,
            out_channels,
            bias=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            LinearBase(
                min(hidden_size, ADALN_EMBED_DIM),
                hidden_size,
                bias=True,
                dtype=dtype,
                device=device,
                quantization=quantization,
            ),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.adaLN_modulation(c)
        x = self.norm_final(x) * scale.unsqueeze(1)
        return self.linear(x)


class ZImageTransformer(BaseModel):
    """Z-Image S3-DiT: predicts the rectified-flow velocity of the latents."""

    def __init__(
        self,
        config: ZImageConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = normalize_quantization(quantization)
        if config.head_dim != sum(config.axes_dims):
            raise ValueError(
                f"head_dim {config.head_dim} != sum(axes_dims) {sum(config.axes_dims)}"
            )
        if config.patch_size != 2 or config.f_patch_size != 1:
            raise ValueError("only patch_size=2 / f_patch_size=1 is supported")
        dim = config.dim
        key = config.patch_key
        self.rope_embedder = ZImageRopeEmbedder(
            theta=config.rope_theta,
            axes_dims=config.axes_dims,
            axes_lens=config.axes_lens,
            device=device,
        )
        self.t_embedder = ZImageTimestepEmbedder(
            min(dim, ADALN_EMBED_DIM),
            mid_size=1024,
            dtype=dtype,
            device=device,
            quantization=self.quantization,
        )
        self.cap_embedder = nn.Sequential(
            RMSNorm(config.cap_feat_dim, eps=config.norm_eps, dtype=dtype, device=device),
            LinearBase(
                config.cap_feat_dim,
                dim,
                bias=True,
                dtype=dtype,
                device=device,
                quantization=self.quantization,
            ),
        )
        self.all_x_embedder = nn.ModuleDict(
            {
                key: LinearBase(
                    config.patch_dim,
                    dim,
                    bias=True,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
            }
        )
        self.all_final_layer = nn.ModuleDict(
            {
                key: ZImageFinalLayer(
                    dim,
                    config.patch_dim,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
            }
        )
        self.noise_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    1000 + layer_id,
                    dim,
                    config.n_heads,
                    norm_eps=config.norm_eps,
                    qk_norm=config.qk_norm,
                    modulation=True,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
                for layer_id in range(config.n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    layer_id,
                    dim,
                    config.n_heads,
                    norm_eps=config.norm_eps,
                    qk_norm=config.qk_norm,
                    modulation=False,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
                for layer_id in range(config.n_refiner_layers)
            ]
        )
        self.x_pad_token = nn.Parameter(torch.zeros((1, dim), dtype=dtype, device=device))
        self.cap_pad_token = nn.Parameter(torch.zeros((1, dim), dtype=dtype, device=device))
        self.layers = nn.ModuleList(
            [
                ZImageTransformerBlock(
                    layer_id,
                    dim,
                    config.n_heads,
                    norm_eps=config.norm_eps,
                    qk_norm=config.qk_norm,
                    modulation=True,
                    dtype=dtype,
                    device=device,
                    quantization=self.quantization,
                )
                for layer_id in range(config.n_layers)
            ]
        )

    @torch.no_grad()
    def quantize_weights(self) -> int:
        """Convert linear weights to int8 (``w8a8``), skipping precision-sensitive layers."""
        if self.quantization is None:
            return 0
        count = 0
        for name, module in self.named_modules():
            if isinstance(module, LinearBase) and not name.startswith(KEEP_FP_PREFIXES):
                module.quantize_weights()
                count += 1
        return count

    # ------------------------------------------------------------------ rope
    def _rope_cap(self, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions ``(1..length, 0, 0)``; caption pad rows take trailing frame slots."""
        if length + 1 > self.config.axes_lens[0]:
            raise ValueError(
                f"caption length {length} exceeds axes_lens[0]={self.config.axes_lens[0]}"
            )
        positions = torch.arange(1, length + 1, device=device)
        zeros = torch.zeros(length, dtype=torch.long, device=device)
        parts_cos, parts_sin = [], []
        for axis, pos in enumerate((positions, zeros, zeros)):
            cos, sin = self.rope_embedder.lookup(axis, pos)
            parts_cos.append(cos)
            parts_sin.append(sin)
        return (
            self.rope_embedder.expand_pairs(torch.cat(parts_cos, dim=-1)),
            self.rope_embedder.expand_pairs(torch.cat(parts_sin, dim=-1)),
        )

    def _rope_image(
        self,
        frame_pos: int,
        height: int,
        width: int,
        padded_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grid positions for the real tokens; padding tokens sit at ``(0, 0, 0)``."""
        axes_lens = self.config.axes_lens
        if frame_pos >= axes_lens[0] or height > axes_lens[1] or width > axes_lens[2]:
            raise ValueError(
                f"positions (frame={frame_pos}, h={height}, w={width}) exceed "
                f"axes_lens={axes_lens}"
            )
        tokens = height * width
        pad = padded_tokens - tokens
        frame = torch.cat(
            [
                torch.full((tokens,), frame_pos, dtype=torch.long, device=device),
                torch.zeros(pad, dtype=torch.long, device=device),
            ]
        )
        rows = torch.cat(
            [
                torch.arange(height, device=device).repeat_interleave(width),
                torch.zeros(pad, dtype=torch.long, device=device),
            ]
        )
        cols = torch.cat(
            [
                torch.arange(width, device=device).repeat(height),
                torch.zeros(pad, dtype=torch.long, device=device),
            ]
        )
        parts_cos, parts_sin = [], []
        for axis, pos in enumerate((frame, rows, cols)):
            cos, sin = self.rope_embedder.lookup(axis, pos)
            parts_cos.append(cos)
            parts_sin.append(sin)
        return (
            self.rope_embedder.expand_pairs(torch.cat(parts_cos, dim=-1)),
            self.rope_embedder.expand_pairs(torch.cat(parts_sin, dim=-1)),
        )

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        latents: torch.Tensor,
        cap_feats: torch.Tensor,
        timestep: torch.Tensor | float,
    ) -> torch.Tensor:
        """Single-image forward.

        Args:
            latents: ``(1, in_channels, H_lat, W_lat)`` (or 3-D without the batch dim).
            cap_feats: caption embeddings ``(1, L, cap_feat_dim)`` (or ``(L, cap_feat_dim)``).
            timestep: fp32 in ``[0, 1]`` (``(1000 - t) / 1000`` from the pipeline);
                multiplied by ``t_scale`` inside the model.
        Returns:
            velocity prediction ``(1, in_channels, H_lat, W_lat)``.
        """
        if latents.ndim == 3:
            latents = latents.unsqueeze(0)
        if cap_feats.ndim == 2:
            cap_feats = cap_feats.unsqueeze(0)
        if latents.shape[0] != 1 or cap_feats.shape[0] != 1:
            raise ValueError("ZImageTransformer supports a single image per forward")
        cfg = self.config
        device = latents.device
        dtype = latents.dtype
        p = cfg.patch_size
        _, channels, h_lat, w_lat = latents.shape
        if channels != cfg.in_channels:
            raise ValueError(f"latents have {channels} channels, expected {cfg.in_channels}")
        if h_lat % p or w_lat % p:
            raise ValueError(
                f"latent size {h_lat}x{w_lat} must be divisible by patch_size={p}"
            )
        h_t, w_t = h_lat // p, w_lat // p
        x_tokens = h_t * w_t

        t = torch.as_tensor(timestep, dtype=torch.float32, device=device).reshape(-1)
        if t.numel() == 1:
            t = t.expand(1)
        adaln_input = self.t_embedder(t * cfg.t_scale).to(dtype)

        # Patchify (C, F=1, H, W) -> (H_t * W_t, patch_dim) in (H_t, W_t) row-major order.
        x = latents.reshape(channels, 1, 1, h_t, p, w_t, p)
        x = x.permute(1, 3, 5, 2, 4, 6, 0).reshape(x_tokens, cfg.patch_dim)
        x = self.all_x_embedder[cfg.patch_key](x)
        x_pad = (-x_tokens) % SEQ_MULTI_OF
        if x_pad:
            x = torch.cat([x, self.x_pad_token.expand(x_pad, -1)], dim=0)
        x = x.unsqueeze(0)

        cap_len = cap_feats.shape[1]
        cap = self.cap_embedder(cap_feats[0])
        cap_pad = (-cap_len) % SEQ_MULTI_OF
        if cap_pad:
            cap = torch.cat([cap, self.cap_pad_token.expand(cap_pad, -1)], dim=0)
        cap = cap.unsqueeze(0)
        cap_padded_len = cap_len + cap_pad

        cos_x, sin_x = self._rope_image(
            cap_padded_len + 1, h_t, w_t, x_tokens + x_pad, device
        )
        cos_cap, sin_cap = self._rope_cap(cap_padded_len, device)

        for layer in self.noise_refiner:
            x = layer(x, cos_x, sin_x, adaln_input)
        for layer in self.context_refiner:
            cap = layer(cap, cos_cap, sin_cap, None)

        unified = torch.cat([x, cap], dim=1)
        cos = torch.cat([cos_x, cos_cap], dim=0)
        sin = torch.cat([sin_x, sin_cap], dim=0)
        for layer in self.layers:
            unified = layer(unified, cos, sin, adaln_input)

        out = self.all_final_layer[cfg.patch_key](unified[:, :x_tokens], adaln_input)
        out = (
            out[0]
            .reshape(1, h_t, w_t, 1, p, p, channels)
            .permute(6, 0, 3, 1, 4, 2, 5)
            .reshape(1, channels, 1, h_t * p, w_t * p)
        )
        return out[:, :, 0]

    # ------------------------------------------------------------------ weights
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
