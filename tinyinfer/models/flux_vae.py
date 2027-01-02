"""Flux-style 16-channel AutoencoderKL decoder used by Z-Image.

The checkpoint is a standard diffusers ``AutoencoderKL`` (``flux-dev`` config:
block_out_channels ``[128, 256, 512, 512]``, ``layers_per_block=2``,
``norm_num_groups=32``, ``latent_channels=16``, ``scaling_factor=0.3611``,
``shift_factor=0.1159``).  Image generation only needs the decoder, so the
converted checkpoint drops the encoder and keeps ``decoder.*`` keys unchanged:

``conv_in`` -> mid block (2 ResNet blocks + one single-head 512-d spatial
self-attention with a residual connection) -> 4 up blocks of 3 ResNet blocks
each (the first three followed by nearest-neighbour 2x upsampling + 3x3 conv,
the fourth without upsampling; the first ResNet of up blocks 2/3 has a 1x1
``conv_shortcut``) -> ``GroupNorm + SiLU + conv_out``.

All normalisations are ``GroupNorm(32, C, eps=1e-6)`` / SiLU.  The decoder runs
in the checkpoint dtype (bfloat16, matching diffusers' ``ZImagePipeline``,
which does not upcast the VAE even though ``force_upcast`` is set).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.weights import default_weight_loader
from .base import BaseModel

NORM_EPS = 1e-6


@dataclass
class FluxVAEConfig:
    """Fields of the checkpoint's ``vae/config.json``."""

    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 16
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    layers_per_block: int = 2
    norm_num_groups: int = 32
    mid_block_add_attention: bool = True
    use_post_quant_conv: bool = False
    scaling_factor: float = 0.3611
    shift_factor: float = 0.1159
    dtype: str = "bfloat16"

    @property
    def vae_scale_factor(self) -> int:
        return 2 ** (len(self.block_out_channels) - 1)

    @classmethod
    def from_pretrained(cls, model_path: str) -> FluxVAEConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("vae", {})
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> FluxVAEConfig:
        return cls(
            in_channels=int(raw.get("in_channels", 3)),
            out_channels=int(raw.get("out_channels", 3)),
            latent_channels=int(raw.get("latent_channels", 16)),
            block_out_channels=tuple(
                int(c) for c in raw.get("block_out_channels", (128, 256, 512, 512))
            ),
            layers_per_block=int(raw.get("layers_per_block", 2)),
            norm_num_groups=int(raw.get("norm_num_groups", 32)),
            mid_block_add_attention=bool(raw.get("mid_block_add_attention", True)),
            use_post_quant_conv=bool(raw.get("use_post_quant_conv", False)),
            scaling_factor=float(raw.get("scaling_factor", 0.3611)),
            shift_factor=float(raw.get("shift_factor", 0.1159)),
            dtype=str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))),
        )


class FluxVAEResnetBlock(nn.Module):
    """Pre-norm ResNet block: ``x + conv2(silu(norm2(conv1(silu(norm1(x))))))``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 32,
        eps: float = NORM_EPS,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps, dtype=dtype, device=device)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, dtype=dtype, device=device
        )
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps, dtype=dtype, device=device)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, dtype=dtype, device=device
        )
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, dtype=dtype, device=device)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + hidden


class FluxVAEMidAttention(nn.Module):
    """Single-head 512-d self-attention over the flattened spatial grid."""

    def __init__(
        self,
        channels: int,
        groups: int = 32,
        eps: float = NORM_EPS,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.group_norm = nn.GroupNorm(groups, channels, eps=eps, dtype=dtype, device=device)
        self.to_q = nn.Linear(channels, channels, bias=True, dtype=dtype, device=device)
        self.to_k = nn.Linear(channels, channels, bias=True, dtype=dtype, device=device)
        self.to_v = nn.Linear(channels, channels, bias=True, dtype=dtype, device=device)
        self.to_out = nn.Sequential(
            nn.Linear(channels, channels, bias=True, dtype=dtype, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch, channels, height, width = x.shape
        hidden = x.reshape(batch, channels, height * width).transpose(1, 2)
        hidden = self.group_norm(hidden.transpose(1, 2)).transpose(1, 2)
        query = self.to_q(hidden).view(batch, -1, 1, channels).transpose(1, 2)
        key = self.to_k(hidden).view(batch, -1, 1, channels).transpose(1, 2)
        value = self.to_v(hidden).view(batch, -1, 1, channels).transpose(1, 2)
        out = F.scaled_dot_product_attention(query, key, value)
        out = out.transpose(1, 2).reshape(batch, -1, channels)
        out = self.to_out[0](out)
        out = out.transpose(-1, -2).reshape(batch, channels, height, width)
        return out + residual


class FluxVAEMidBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        groups: int = 32,
        add_attention: bool = True,
        eps: float = NORM_EPS,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                FluxVAEResnetBlock(
                    channels, channels, groups=groups, eps=eps, dtype=dtype, device=device
                )
                for _ in range(2)
            ]
        )
        self.attentions = nn.ModuleList(
            [
                FluxVAEMidAttention(
                    channels, groups=groups, eps=eps, dtype=dtype, device=device
                )
            ]
            if add_attention
            else []
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        for attention, resnet in zip(self.attentions, self.resnets[1:]):
            x = attention(x)
            x = resnet(x)
        if not self.attentions:
            x = self.resnets[1](x)
        return x


class FluxVAEUpsampler(nn.Module):
    """Nearest-neighbour 2x upsampling followed by a 3x3 convolution."""

    def __init__(
        self,
        channels: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, dtype=dtype, device=device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class FluxVAEUpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 3,
        add_upsample: bool = True,
        groups: int = 32,
        eps: float = NORM_EPS,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                FluxVAEResnetBlock(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    groups=groups,
                    eps=eps,
                    dtype=dtype,
                    device=device,
                )
                for i in range(num_layers)
            ]
        )
        self.upsamplers = (
            nn.ModuleList(
                [FluxVAEUpsampler(out_channels, dtype=dtype, device=device)]
            )
            if add_upsample
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x)
        return x


class FluxVAEDecoderBlock(nn.Module):
    """``decoder.*`` module: mirrors the diffusers ``Decoder`` layout."""

    def __init__(
        self,
        config: FluxVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        channels = tuple(config.block_out_channels)
        groups = config.norm_num_groups
        mid_channels = channels[-1]
        self.conv_in = nn.Conv2d(
            config.latent_channels,
            mid_channels,
            kernel_size=3,
            padding=1,
            dtype=dtype,
            device=device,
        )
        self.mid_block = FluxVAEMidBlock(
            mid_channels,
            groups=groups,
            add_attention=config.mid_block_add_attention,
            dtype=dtype,
            device=device,
        )
        reversed_channels = list(reversed(channels))
        up_blocks = []
        output_channel = reversed_channels[0]
        for i, block_out_channel in enumerate(reversed_channels):
            prev_output_channel = output_channel
            output_channel = reversed_channels[i]
            is_final_block = i == len(channels) - 1
            up_blocks.append(
                FluxVAEUpBlock(
                    prev_output_channel,
                    output_channel,
                    num_layers=config.layers_per_block + 1,
                    add_upsample=not is_final_block,
                    groups=groups,
                    dtype=dtype,
                    device=device,
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.conv_norm_out = nn.GroupNorm(
            groups, channels[0], eps=NORM_EPS, dtype=dtype, device=device
        )
        self.conv_out = nn.Conv2d(
            channels[0],
            config.out_channels,
            kernel_size=3,
            padding=1,
            dtype=dtype,
            device=device,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(z)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x)
        x = self.conv_out(F.silu(self.conv_norm_out(x)))
        return x


class FluxVAEDecoder(BaseModel):
    """Flux 16-channel VAE decoder (``decoder.*`` keys)."""

    def __init__(
        self,
        config: FluxVAEConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if config.use_post_quant_conv:
            raise ValueError("use_post_quant_conv=True is not supported")
        self.config = config
        self.decoder = FluxVAEDecoderBlock(config, dtype=dtype, device=device)

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.conv_in.weight.dtype

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents ``(B, latent_channels, H, W)`` -> image ``(B, out_channels, 8H, 8W)``."""
        return self.decoder(latents.to(self.dtype))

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
