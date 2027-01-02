"""Wan2.2 3-D causal VAE (``AutoencoderKLWan`` encoder + decoder).

Text-to-video only needs the decoder half; image-to-video additionally encodes
the first-frame condition through the encoder and ``quant_conv``.  Both halves
run one latent/temporal chunk at a time with the causal feature cache of
``WanCausalConv3d`` layers, matching ``diffusers.AutoencoderKLWan`` (non-tiled
path): ``encode`` returns the posterior mean (first ``z_dim`` channels of the
``quant_conv`` output), ``decode`` unpatchifies 12 channels into RGB.

Checkpoint parameter names match ``diffusers.AutoencoderKLWan`` (the
``encoder.*``, ``quant_conv.*``, ``post_quant_conv.*`` and ``decoder.*``
prefixes).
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

CACHE_T = 2


@dataclass
class WanVAEConfig:
    base_dim: int = 160
    decoder_base_dim: int = 256
    z_dim: int = 48
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    attn_scales: tuple[float, ...] = ()
    temperal_downsample: tuple[bool, ...] = (False, True, True)
    out_channels: int = 12
    in_channels: int = 12
    patch_size: int | None = 2
    scale_factor_spatial: int = 16
    scale_factor_temporal: int = 4
    is_residual: bool = True
    latents_mean: tuple[float, ...] = field(default_factory=tuple)
    latents_std: tuple[float, ...] = field(default_factory=tuple)
    dtype: str = "bfloat16"

    @classmethod
    def from_pretrained(cls, model_path: str) -> WanVAEConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("vae", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> WanVAEConfig:
        if isinstance(raw.get("vae_config"), dict):
            raw = raw["vae_config"]
        return cls(
            base_dim=int(raw.get("base_dim", 160)),
            decoder_base_dim=int(raw.get("decoder_base_dim", raw.get("base_dim", 256))),
            z_dim=int(raw.get("z_dim", 48)),
            dim_mult=tuple(int(v) for v in raw.get("dim_mult", (1, 2, 4, 4))),
            num_res_blocks=int(raw.get("num_res_blocks", 2)),
            attn_scales=tuple(float(v) for v in raw.get("attn_scales", ())),
            temperal_downsample=tuple(
                bool(v) for v in raw.get("temperal_downsample", (False, True, True))
            ),
            out_channels=int(raw.get("out_channels", 12)),
            in_channels=int(raw.get("in_channels", 12)),
            patch_size=raw.get("patch_size", 2),
            scale_factor_spatial=int(raw.get("scale_factor_spatial", 16)),
            scale_factor_temporal=int(raw.get("scale_factor_temporal", 4)),
            is_residual=bool(raw.get("is_residual", True)),
            latents_mean=tuple(float(v) for v in raw.get("latents_mean", ())),
            latents_std=tuple(float(v) for v in raw.get("latents_std", ())),
            dtype=raw.get("torch_dtype", raw.get("dtype", "bfloat16")),
        )


class WanCausalConv3d(nn.Conv3d):
    """3-D convolution with left-only temporal padding and frame cache."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dtype=dtype,
            device=device,
        )
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


class WanRMSNorm(nn.Module):
    """Wan's RMS norm (``F.normalize`` scaled by ``sqrt(dim)`` and gamma)."""

    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.channel_first = channel_first
        self.scale = dim**0.5
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        if not channel_first:
            shape = (dim,)
        self.gamma = nn.Parameter(torch.ones(shape, dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(shape, dtype=dtype, device=device))
        else:
            self.bias = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        needs_fp32 = x.dtype in (torch.float16, torch.bfloat16)
        normalized = F.normalize(x.float() if needs_fp32 else x, dim=(1 if self.channel_first else -1)).to(
            x.dtype
        )
        return normalized * self.scale * self.gamma + self.bias


class WanUpsample(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x.float(), scale_factor=(2.0, 2.0), mode="nearest-exact").type_as(x)


class WanResample(nn.Module):
    def __init__(
        self,
        dim: int,
        mode: str,
        upsample_out_dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2
        if mode not in ("upsample2d", "upsample3d", "downsample2d", "downsample3d"):
            raise ValueError(f"unsupported resample mode: {mode!r}")
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                WanUpsample(),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1, dtype=dtype, device=device),
            )
            if mode == "upsample3d":
                self.time_conv = WanCausalConv3d(
                    dim, dim * 2, (3, 1, 1), padding=(1, 0, 0), dtype=dtype, device=device
                )
        else:
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2), dtype=dtype, device=device),
            )
            if mode == "downsample3d":
                self.time_conv = WanCausalConv3d(
                    dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0), dtype=dtype, device=device
                )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        batch, channels, frames, height, width = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                    )
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x).to(cache_x.device), cache_x], dim=2)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(batch, 2, channels, frames, height, width)
                x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                x = x.reshape(batch, channels, frames * 2, height, width)
        frames = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.resample(x)
        x = x.view(batch, frames, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(
                    torch.cat([feat_cache[idx][:, :, -1:, :, :].to(x.device), x], dim=2)
                )
                feat_cache[idx] = cache_x
            feat_idx[0] += 1
        return x


class WanResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = WanRMSNorm(in_dim, images=False, dtype=dtype, device=device)
        self.conv1 = WanCausalConv3d(in_dim, out_dim, 3, padding=1, dtype=dtype, device=device)
        self.norm2 = WanRMSNorm(out_dim, images=False, dtype=dtype, device=device)
        self.conv2 = WanCausalConv3d(out_dim, out_dim, 3, padding=1, dtype=dtype, device=device)
        self.conv_shortcut = (
            WanCausalConv3d(in_dim, out_dim, 1, dtype=dtype, device=device)
            if in_dim != out_dim
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        shortcut = self.conv_shortcut(x)
        x = F.silu(self.norm1(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        x = F.silu(self.norm2(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv2(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv2(x)
        return x + shortcut


class WanAttentionBlock(nn.Module):
    """Single-head spatial self-attention applied per frame."""

    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.norm = WanRMSNorm(dim, images=True, dtype=dtype, device=device)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, dtype=dtype, device=device)
        self.proj = nn.Conv2d(dim, dim, 1, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        batch, channels, frames, height, width = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.norm(x)
        qkv = self.to_qkv(x).reshape(batch * frames, 1, channels * 3, height * width)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(batch * frames, channels, height, width)
        x = self.proj(x)
        x = x.view(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
        return x + identity


class WanMidBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                WanResidualBlock(dim, dim, dtype=dtype, device=device),
                WanResidualBlock(dim, dim, dtype=dtype, device=device),
            ]
        )
        self.attentions = nn.ModuleList([WanAttentionBlock(dim, dtype=dtype, device=device)])

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        x = self.resnets[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
        for attention, resnet in zip(self.attentions, self.resnets[1:]):
            x = attention(x)
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        return x


class DupUp3D(nn.Module):
    """Parameter-free nearest-neighbour 3-D upsampler used by residual shortcuts."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s
        if out_channels * self.factor % in_channels != 0:
            raise ValueError(
                f"invalid DupUp3D channels: in={in_channels}, out={out_channels}, factor={self.factor}"
            )
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class WanResidualUpBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2
            )
        else:
            self.avg_shortcut = None
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(WanResidualBlock(current_dim, out_dim, dtype=dtype, device=device))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = WanResample(
                out_dim, mode=mode, upsample_out_dim=out_dim, dtype=dtype, device=device
            )
        else:
            self.upsampler = None

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.upsampler is not None:
            x = self.upsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)
        return x


class WanDecoder3d(nn.Module):
    def __init__(
        self,
        config: WanVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dim = config.decoder_base_dim
        dim_mult = list(config.dim_mult)
        temperal_upsample = list(config.temperal_downsample)[::-1]
        if len(temperal_upsample) != len(dim_mult) - 1:
            raise ValueError(
                f"temperal_downsample length {len(temperal_upsample)} must equal len(dim_mult)-1 ({len(dim_mult) - 1})"
            )
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv_in = WanCausalConv3d(config.z_dim, dims[0], 3, padding=1, dtype=dtype, device=device)
        self.mid_block = WanMidBlock(dims[0], dtype=dtype, device=device)
        up_blocks = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            up_flag = i != len(dim_mult) - 1
            up_blocks.append(
                WanResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=config.num_res_blocks,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                    dtype=dtype,
                    device=device,
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        out_dim = dims[-1]
        self.norm_out = WanRMSNorm(out_dim, images=False, dtype=dtype, device=device)
        self.conv_out = WanCausalConv3d(
            out_dim, config.out_channels, 3, padding=1, dtype=dtype, device=device
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
        x = F.silu(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class AvgDown3D(nn.Module):
    """Spatio-temporal average downsampler used by residual encoder shortcuts."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        factor = factor_t * factor_s * factor_s
        if in_channels * factor % out_channels != 0:
            raise ValueError(
                f"invalid AvgDown3D channels: in={in_channels}, out={out_channels}, factor={factor}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor
        self.group_size = in_channels * factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        batch, channels, frames, height, width = x.shape
        x = x.view(
            batch,
            channels,
            frames // self.factor_t,
            self.factor_t,
            height // self.factor_s,
            self.factor_s,
            width // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            batch,
            channels * self.factor,
            frames // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        )
        x = x.view(
            batch,
            self.out_channels,
            self.group_size,
            frames // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        )
        return x.mean(dim=2)


class WanResidualDownBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim, out_dim, factor_t=2 if temperal_downsample else 1, factor_s=2 if down_flag else 1
        )
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks):
            resnets.append(WanResidualBlock(current_dim, out_dim, dtype=dtype, device=device))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = WanResample(out_dim, mode=mode, dtype=dtype, device=device)
        else:
            self.downsampler = None

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.downsampler is not None:
            x = self.downsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        return x + self.avg_shortcut(x_copy)


class WanEncoder3d(nn.Module):
    def __init__(
        self,
        config: WanVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dim = config.base_dim
        dim_mult = list(config.dim_mult)
        if len(config.temperal_downsample) != len(dim_mult) - 1:
            raise ValueError(
                f"temperal_downsample length {len(config.temperal_downsample)} must equal "
                f"len(dim_mult)-1 ({len(dim_mult) - 1})"
            )
        dims = [dim * u for u in [1] + dim_mult]
        self.conv_in = WanCausalConv3d(
            config.in_channels, dims[0], 3, padding=1, dtype=dtype, device=device
        )
        down_blocks = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            down_blocks.append(
                WanResidualDownBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=config.num_res_blocks,
                    temperal_downsample=(
                        config.temperal_downsample[i] if i != len(dim_mult) - 1 else False
                    ),
                    down_flag=i != len(dim_mult) - 1,
                    dtype=dtype,
                    device=device,
                )
            )
        self.down_blocks = nn.ModuleList(down_blocks)
        self.mid_block = WanMidBlock(dims[-1], dtype=dtype, device=device)
        self.norm_out = WanRMSNorm(dims[-1], images=False, dtype=dtype, device=device)
        self.conv_out = WanCausalConv3d(
            dims[-1], config.z_dim * 2, 3, padding=1, dtype=dtype, device=device
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        for layer in self.down_blocks:
            x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = F.silu(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size is None or patch_size == 1:
        return x
    if x.dim() != 5:
        raise ValueError(f"invalid input shape: {tuple(x.shape)}")
    batch, channels, frames, height, width = x.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"height ({height}) and width ({width}) must be divisible by patch_size ({patch_size})"
        )
    x = x.view(
        batch, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size
    )
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return x.view(
        batch, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size
    )


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size is None or patch_size == 1:
        return x
    if x.dim() != 5:
        raise ValueError(f"invalid input shape: {tuple(x.shape)}")
    batch, channels, frames, height, width = x.shape
    if channels % (patch_size * patch_size) != 0:
        raise ValueError(
            f"channels {channels} is not divisible by patch_size^2 ({patch_size * patch_size})"
        )
    out_channels = channels // (patch_size * patch_size)
    x = x.view(batch, out_channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch, out_channels, frames, height * patch_size, width * patch_size)


class WanVAE(BaseModel):
    """Full ``AutoencoderKLWan`` (encoder + quant_conv + post_quant_conv + decoder)."""

    def __init__(
        self,
        config: WanVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if not config.is_residual:
            raise ValueError("only is_residual=True Wan2.2 VAE checkpoints are supported")
        patch_size = config.patch_size or 1
        if patch_size not in (1, 2):
            raise ValueError(f"unsupported patch_size: {config.patch_size}")
        if config.out_channels % (patch_size * patch_size) != 0:
            raise ValueError(
                f"out_channels {config.out_channels} is not divisible by patch_size^2 ({patch_size ** 2})"
            )
        if config.in_channels % (patch_size * patch_size) != 0:
            raise ValueError(
                f"in_channels {config.in_channels} is not divisible by patch_size^2 ({patch_size ** 2})"
            )
        self.config = config
        self.encoder = WanEncoder3d(config, dtype=dtype, device=device)
        self.quant_conv = WanCausalConv3d(
            config.z_dim * 2, config.z_dim * 2, 1, dtype=dtype, device=device
        )
        self.post_quant_conv = WanCausalConv3d(
            config.z_dim, config.z_dim, 1, dtype=dtype, device=device
        )
        self.decoder = WanDecoder3d(config, dtype=dtype, device=device)

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.conv_in.weight.dtype

    def _clear_enc_cache(self) -> None:
        self._enc_conv_num = sum(
            isinstance(module, WanCausalConv3d) for module in self.encoder.modules()
        )
        self._enc_feat_map = [None] * self._enc_conv_num
        self._enc_conv_idx = [0]

    def _clear_cache(self) -> None:
        self._conv_num = sum(
            isinstance(module, WanCausalConv3d) for module in self.decoder.modules()
        )
        self._feat_map = [None] * self._conv_num
        self._conv_idx = [0]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode video ``(B, 3, T, H, W)`` in [-1, 1] to latent mean ``(B, z_dim, (T-1)//4+1, H/16, W/16)``."""
        x = x.to(self.dtype)
        self._clear_enc_cache()
        patch_size = self.config.patch_size
        if patch_size is not None and patch_size > 1:
            x = patchify(x, patch_size)
        chunks: list[torch.Tensor] = []
        num_chunks = 1 + (x.shape[2] - 1) // 4
        for i in range(num_chunks):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx
                )
            else:
                out = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            chunks.append(out)
        out = torch.cat(chunks, dim=2)
        enc = self.quant_conv(out)
        return enc.chunk(2, dim=1)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents ``(B, z_dim, T, H, W)`` -> RGB video ``(B, 3, 4T-3, 16H, 16W)`` in [-1, 1]."""
        z = z.to(self.dtype)
        num_frames = z.shape[2]
        self._clear_cache()
        x = self.post_quant_conv(z)
        patch_size = self.config.patch_size
        chunks: list[torch.Tensor] = []
        for i in range(num_frames):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i : i + 1],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=True,
                )
            else:
                out = self.decoder(
                    x[:, :, i : i + 1],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                )
            # unpatchify/clamp are frame-local: applying them per frame keeps
            # only RGB-sized frames alive instead of the full patchified
            # (out_channels, 4T-3) buffer, which is ~16x larger in memory.
            if patch_size is not None and patch_size > 1:
                out = unpatchify(out, patch_size)
            chunks.append(torch.clamp(out, min=-1.0, max=1.0))
        return torch.cat(chunks, dim=2)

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
