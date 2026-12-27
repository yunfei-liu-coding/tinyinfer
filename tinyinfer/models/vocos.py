"""Vocos mel vocoder (``charactr/vocos-mel-24khz``): ConvNeXt backbone + iSTFT head.

Used as the waveform decoder of F5-TTS. The checkpoint stores everything the
module needs: the ConvNeXt weights, the iSTFT head and the torchaudio-compatible
mel filterbank / STFT window (kept as buffers so the mel frontend is exact).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn

from ..layers.linear import LinearBase
from ..utils.weights import default_weight_loader
from .base import BaseModel

# Checkpoint tensor names that map onto module buffers.
_BUFFER_ALIASES = {
    "feature_extractor.mel_spec.mel_scale.fb": "mel_fb",
    "feature_extractor.mel_spec.spectrogram.window": "mel_window",
    "head.istft.window": "head.window",
}


@dataclass
class VocosConfig:
    """Vocos architecture + mel frontend configuration."""

    input_channels: int = 100
    dim: int = 512
    intermediate_dim: int = 1536
    num_layers: int = 8
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    sample_rate: int = 24000
    n_mels: int = 100
    dtype: str = "float32"

    @classmethod
    def from_pretrained(cls, model_path: str) -> VocosConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw.get("vocos") or {})

    @classmethod
    def from_dict(cls, raw: dict) -> VocosConfig:
        return cls(
            input_channels=int(raw.get("input_channels", 100)),
            dim=int(raw.get("dim", 512)),
            intermediate_dim=int(raw.get("intermediate_dim", 1536)),
            num_layers=int(raw.get("num_layers", 8)),
            n_fft=int(raw.get("n_fft", 1024)),
            hop_length=int(raw.get("hop_length", 256)),
            win_length=int(raw.get("win_length", 1024)),
            sample_rate=int(raw.get("sample_rate", 24000)),
            n_mels=int(raw.get("n_mels", 100)),
            dtype=raw.get("dtype", "float32"),
        )

    def to_dict(self) -> dict:
        return {
            "input_channels": self.input_channels,
            "dim": self.dim,
            "intermediate_dim": self.intermediate_dim,
            "num_layers": self.num_layers,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "win_length": self.win_length,
            "sample_rate": self.sample_rate,
            "n_mels": self.n_mels,
            "dtype": self.dtype,
        }


class VocosConvNeXtBlock(nn.Module):
    """ConvNeXt block with depthwise conv over time and LayerNorm over channels."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=7, padding=3, groups=dim, dtype=dtype, device=device
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.pwconv1 = LinearBase(dim, intermediate_dim, bias=True, dtype=dtype, device=device)
        self.act = nn.GELU()
        self.pwconv2 = LinearBase(intermediate_dim, dim, bias=True, dtype=dtype, device=device)
        self.gamma = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class VocosBackbone(nn.Module):
    """``(B, n_mels, T)`` log-mel -> ``(B, T, dim)`` features."""

    def __init__(
        self,
        config: VocosConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.embed = nn.Conv1d(
            config.input_channels, config.dim, kernel_size=7, padding=3, dtype=dtype, device=device
        )
        self.norm = nn.LayerNorm(config.dim, eps=1e-6, dtype=dtype, device=device)
        self.convnext = nn.ModuleList(
            [
                VocosConvNeXtBlock(config.dim, config.intermediate_dim, dtype=dtype, device=device)
                for _ in range(config.num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(config.dim, eps=1e-6, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class ISTFTHead(nn.Module):
    """``(B, T, dim)`` -> magnitude/phase -> ``(B, (T - 1) * hop_length)`` waveform."""

    def __init__(
        self,
        config: VocosConfig,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.n_fft = config.n_fft
        self.hop_length = config.hop_length
        self.win_length = config.win_length
        self.out = LinearBase(
            config.dim, config.n_fft + 2, bias=True, dtype=dtype, device=device
        )
        self.register_buffer(
            "window", torch.hann_window(self.win_length, dtype=dtype, device=device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.out(x).transpose(1, 2)  # (B, n_fft + 2, T)
        mag, phase = x.chunk(2, dim=1)
        mag = torch.clamp(torch.exp(mag), max=1e2)
        spec = mag * torch.complex(torch.cos(phase), torch.sin(phase))
        return torch.istft(
            spec,
            self.n_fft,
            self.hop_length,
            self.win_length,
            window=self.window,
            center=True,
        )


class VocosModel(BaseModel):
    """Vocos mel vocoder + torchaudio-compatible log-mel frontend."""

    def __init__(
        self,
        config: VocosConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.dtype = dtype
        self.device = device
        self.backbone = VocosBackbone(config, dtype=dtype, device=device)
        self.head = ISTFTHead(config, dtype=dtype, device=device)
        self.register_buffer(
            "mel_fb",
            torch.empty(config.n_fft // 2 + 1, config.n_mels, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "mel_window",
            torch.hann_window(config.win_length, dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in _BUFFER_ALIASES:
                buffer = buffers[_BUFFER_ALIASES[name]]
                if tuple(buffer.shape) != tuple(tensor.shape):
                    raise ValueError(
                        f"buffer shape mismatch for {name}: {tuple(buffer.shape)} vs {tuple(tensor.shape)}"
                    )
                buffer.copy_(tensor)
                loaded.add(name)
                continue
            if name not in params:
                raise KeyError(f"unexpected vocos weight: {name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        expected = set(params) | set(_BUFFER_ALIASES)
        missing = expected - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} vocos weights, e.g. {sorted(missing)[:8]}")
        return loaded

    @torch.no_grad()
    def decode(self, mel: torch.Tensor) -> torch.Tensor:
        """Log-mel ``(B, n_mels, T)`` -> waveform ``(B, (T - 1) * hop_length)``."""
        features = self.backbone(mel.to(self.dtype))
        return self.head(features)

    @torch.no_grad()
    def mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """torchaudio ``MelSpectrogram(power=1, center=True, norm=None)`` + ``clamp(1e-5).log()``.

        ``waveform`` is ``(B, N)``; returns log-mel ``(B, n_mels, 1 + N // hop_length)``.
        """
        cfg = self.config
        waveform = waveform.to(self.dtype)
        spec = torch.stft(
            waveform,
            cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self.mel_window.to(self.dtype),
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        ).abs()  # (B, n_fft // 2 + 1, T)
        fb = self.mel_fb.to(self.dtype)
        mel = torch.matmul(spec.transpose(1, 2), fb).transpose(1, 2)
        return torch.log(torch.clamp(mel, min=1e-5))
