"""Qwen-Image 2.1 VAE decoder (``AutoencoderKLQwenImage21``, single-frame path).

The checkpoint stores a causal 3-D convolutional VAE (``Wan`` style) that
encodes a 4-channel RGBA image to a 64-channel latent at 16x spatial
compression.  For a single frame the temporal axis is always 1, so the
temporal convolutions and the causal feature cache collapse to a plain 2-D
decoder:

* ``post_quant_conv``: 1x1 conv on the 64-channel latent;
* ``decoder.conv_in`` / ``decoder.conv_out``: 3x3 convs (the 3-D causal conv
  reduces to 2-D for one frame);
* ``decoder.mid_block``: two residual blocks around one single-head spatial
  self-attention block (``to_qkv`` 1x1 conv, SDPA over the H*W tokens);
* ``decoder.up_blocks`` (5 blocks): ``num_res_blocks + 1`` residual blocks,
  nearest-exact 2x upsample + 3x3 conv, and a parameter-free "DupUp" residual
  shortcut that repeats channels into 2x2 sub-pixels;
* ``RMS_norm`` blocks: ``F.normalize`` over channels (fp32 for half dtypes)
  times ``sqrt(C) * gamma``.

Only the decoder is implemented (text-to-image); the encoder is dropped by
``tools/convert_qwen_image_checkpoint.py``.  Weights are kept as ``nn.Conv2d``
parameters so the state dict names match the checkpoint exactly.
"""
from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class QwenImageVAEConfig:
    """Fields of the checkpoint's ``vae/config.json`` used by the decoder."""

    z_dim: int = 64
    decoder_base_dim: int = 144
    dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8)
    num_res_blocks: int = 2
    temperal_downsample: tuple[bool, ...] = (False, True, True, True)
    out_channels: int = 4
    is_residual: bool = True
    latents_mean: list[float] = field(default_factory=list)
    latents_std: list[float] = field(default_factory=list)
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> QwenImageVAEConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("vae", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> QwenImageVAEConfig:
        return cls(
            z_dim=int(raw.get("z_dim", 64)),
            decoder_base_dim=int(raw.get("decoder_base_dim") or raw.get("base_dim", 144)),
            dim_mult=tuple(int(m) for m in raw.get("dim_mult", (1, 2, 4, 8, 8))),
            num_res_blocks=int(raw.get("num_res_blocks", 2)),
            temperal_downsample=tuple(
                bool(v) for v in raw.get("temperal_downsample", (False, True, True, True))
            ),
            out_channels=int(raw.get("out_channels", 4)),
            is_residual=bool(raw.get("is_residual", True)),
            latents_mean=[float(v) for v in raw.get("latents_mean", [])],
            latents_std=[float(v) for v in raw.get("latents_std", [])],
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class QwenImage21RMSNorm(nn.Module):
    """``F.normalize`` over channels * ``sqrt(C) * gamma`` (``WanRMS_norm``)."""

    def __init__(
        self,
        dim: int,
        images: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma.view(-1, 1, 1)
        if x.dtype not in (torch.float16, torch.bfloat16):
            return F.normalize(x, dim=1) * self.scale * gamma
        # Normalize in fp32, chunked over spatial positions so high-resolution
        # feature maps do not need a full-size fp32 copy.
        out = torch.empty_like(x)
        channels = x.shape[1]
        flat = x.reshape(x.shape[0], channels, -1)
        flat_out = out.reshape(x.shape[0], channels, -1)
        gamma_flat = gamma.view(1, -1, 1)
        chunk = 1 << 16
        for start in range(0, flat.shape[2], chunk):
            part = flat[:, :, start : start + chunk].float()
            norm = part.norm(dim=1, keepdim=True).clamp_min(1e-12)
            flat_out[:, :, start : start + chunk] = (
                (part / norm).to(x.dtype) * self.scale * gamma_flat
            )
        return out


class QwenImage21ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = QwenImage21RMSNorm(in_dim, images=False, dtype=dtype, device=device)
        self.conv1 = nn.Conv2d(in_dim, out_dim, 3, padding=1, dtype=dtype, device=device)
        self.norm2 = QwenImage21RMSNorm(out_dim, images=False, dtype=dtype, device=device)
        self.conv2 = nn.Conv2d(out_dim, out_dim, 3, padding=1, dtype=dtype, device=device)
        if in_dim != out_dim:
            self.conv_shortcut = nn.Conv2d(
                in_dim, out_dim, 1, dtype=dtype, device=device
            )
        else:
            self.conv_shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        x = F.silu(self.norm1(x))
        x = self.conv1(x)
        x = F.silu(self.norm2(x))
        x = self.conv2(x)
        return x + h


class QwenImage21AttentionBlock(nn.Module):
    """Single-head spatial self-attention (``WanAttentionBlock``)."""

    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.norm = QwenImage21RMSNorm(dim, images=True, dtype=dtype, device=device)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, dtype=dtype, device=device)
        self.proj = nn.Conv2d(dim, dim, 1, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        batch, channels, height, width = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).reshape(batch, 1, channels * 3, height * width)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.squeeze(1).permute(0, 2, 1).reshape(batch, channels, height, width)
        return self.proj(out) + identity


class QwenImage21MidBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                QwenImage21ResidualBlock(dim, dim, dtype=dtype, device=device),
                QwenImage21ResidualBlock(dim, dim, dtype=dtype, device=device),
            ]
        )
        self.attentions = nn.ModuleList(
            [QwenImage21AttentionBlock(dim, dtype=dtype, device=device)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class QwenImage21Upsample2x(nn.Module):
    """``nearest-exact`` 2x upsample computed in fp32, cast back to the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x.float(), scale_factor=2.0, mode="nearest-exact").type_as(x)


class QwenImage21Resample(nn.Module):
    """Upsample + 3x3 conv (the temporal half of ``upsample3d`` is unused for one frame)."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.resample = nn.Sequential(
            QwenImage21Upsample2x(),
            nn.Conv2d(dim, out_dim, 3, padding=1, dtype=dtype, device=device),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(x)


class QwenImage21DupUp(nn.Module):
    """Parameter-free channel repeat shortcut (``DupUp3D`` for a single frame).

    Repeats each input channel ``out * factor_t * factor_s^2 // in`` times and
    reshapes the copies into ``(factor_t, factor_s, factor_s)`` sub-pixels;
    ``first_chunk`` keeps the last temporal slice (the first-frame causal rule).
    """

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if out_channels * self.factor % in_channels != 0:
            raise ValueError(
                f"out_channels * factor ({out_channels * self.factor}) not divisible by "
                f"in_channels ({in_channels})"
            )
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        batch, _, height, width = x.shape
        x = x.unsqueeze(2).repeat_interleave(self.repeats, dim=1)  # (B, C*r, 1, H, W)
        x = x.view(
            batch,
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            1,
            height,
            width,
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            batch,
            self.out_channels,
            self.factor_t,
            height * self.factor_s,
            width * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x[:, :, 0]


class QwenImage21ResidualUpBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_upsample: bool,
        up_flag: bool,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if up_flag:
            self.avg_shortcut: QwenImage21DupUp | None = QwenImage21DupUp(
                in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2
            )
        else:
            self.avg_shortcut = None
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(
                QwenImage21ResidualBlock(current_dim, out_dim, dtype=dtype, device=device)
            )
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        if up_flag:
            self.upsampler: QwenImage21Resample | None = QwenImage21Resample(
                out_dim, out_dim, dtype=dtype, device=device
            )
        else:
            self.upsampler = None

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        x_copy = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)
        return x


class QwenImage21Decoder(nn.Module):
    def __init__(
        self,
        config: QwenImageVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dim = config.decoder_base_dim
        dim_mult = list(config.dim_mult)
        temperal_upsample = list(config.temperal_downsample)[::-1]
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv_in = nn.Conv2d(config.z_dim, dims[0], 3, padding=1, dtype=dtype, device=device)
        self.mid_block = QwenImage21MidBlock(dims[0], dtype=dtype, device=device)
        up_blocks = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            up_flag = i != len(dim_mult) - 1
            up_blocks.append(
                QwenImage21ResidualUpBlock(
                    in_dim,
                    out_dim,
                    config.num_res_blocks,
                    temperal_upsample[i] if up_flag else False,
                    up_flag,
                    dtype=dtype,
                    device=device,
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.norm_out = QwenImage21RMSNorm(out_dim, images=False, dtype=dtype, device=device)
        self.conv_out = nn.Conv2d(
            out_dim, config.out_channels, 3, padding=1, dtype=dtype, device=device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, first_chunk=True)
        x = F.silu(self.norm_out(x))
        return self.conv_out(x)


class QwenImageVAEDecoder(BaseModel):
    """Single-frame latent decoder: ``(B, z_dim, H/16, W/16) -> (B, 4, H, W)`` in [-1, 1]."""

    def __init__(
        self,
        config: QwenImageVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.post_quant_conv = nn.Conv2d(
            config.z_dim, config.z_dim, 1, dtype=dtype, device=device
        )
        self.decoder = QwenImage21Decoder(config, dtype=dtype, device=device)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        x = self.post_quant_conv(latents)
        x = self.decoder(x)
        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, loaded_weight in weights:
            if name not in params_dict:
                raise KeyError(f"unexpected checkpoint weight: {name}")
            default_weight_loader(params_dict[name], loaded_weight)
            loaded.add(name)
        missing = set(params_dict) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} weights, e.g. {sorted(missing)[:8]}")
        return loaded
