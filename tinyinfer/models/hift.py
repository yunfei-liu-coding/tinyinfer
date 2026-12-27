"""CosyVoice2 HiFTNet vocoder (``HiFTGenerator``, 24 kHz).

Neural source filter + iSTFTNet:

* ``ConvRNNF0Predictor``: 5-layer conv + ELU stack predicting |f0| per mel frame.
* ``SineGen2`` + ``SourceModuleHnNSF``: harmonic sine source upsampled to
  ``T_mel * 480`` samples, merged by a linear + tanh layer.
* ``HiFTGenerator.decode``: ConvTranspose upsampling (x8, x5, x3) fused with
  the downsampled source STFT, Snake-activated residual blocks, then
  magnitude / phase head + 16-point iSTFT (hop 4) -> 480 samples per frame.

Weights are loaded strictly from ``hift/model.safetensors`` where weight-norm
parametrizations have already been folded into plain ``weight`` tensors by
``tools/convert_cosyvoice2_checkpoint.py``.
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

from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class HiFTConfig:
    in_channels: int = 80
    base_channels: int = 512
    nb_harmonics: int = 8
    sampling_rate: int = 24000
    nsf_alpha: float = 0.1
    nsf_sigma: float = 0.003
    nsf_voiced_threshold: float = 10.0
    upsample_rates: tuple[int, ...] = field(default_factory=lambda: (8, 5, 3))
    upsample_kernel_sizes: tuple[int, ...] = field(default_factory=lambda: (16, 11, 7))
    istft_n_fft: int = 16
    istft_hop_len: int = 4
    resblock_kernel_sizes: tuple[int, ...] = field(default_factory=lambda: (3, 7, 11))
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = field(
        default_factory=lambda: ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    )
    source_resblock_kernel_sizes: tuple[int, ...] = field(default_factory=lambda: (7, 7, 11))
    source_resblock_dilation_sizes: tuple[tuple[int, ...], ...] = field(
        default_factory=lambda: ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    )
    lrelu_slope: float = 0.1
    audio_limit: float = 0.99
    f0_cond_channels: int = 512

    @classmethod
    def from_pretrained(cls, model_path: str) -> HiFTConfig:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            raw = json.load(f).get("hift", {})
        kwargs = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        for key in (
            "upsample_rates",
            "upsample_kernel_sizes",
            "resblock_kernel_sizes",
            "source_resblock_kernel_sizes",
        ):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        for key in ("resblock_dilation_sizes", "source_resblock_dilation_sizes"):
            if key in kwargs:
                kwargs[key] = tuple(tuple(d) for d in kwargs[key])
        return cls(**kwargs)


class Snake(nn.Module):
    """``x + 1/alpha * sin^2(x * alpha)`` with per-channel trainable alpha."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        return x + (1.0 / (alpha + 1e-9)) * torch.sin(x * alpha) ** 2


class ResBlock(nn.Module):
    """HiFi-GAN / BigVGAN residual block with Snake activations."""

    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(
                nn.Conv1d(
                    channels, channels, kernel_size, 1,
                    dilation=dilation, padding=(kernel_size * dilation - dilation) // 2,
                )
            )
            self.convs2.append(
                nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2)
            )
        self.activations1 = nn.ModuleList([Snake(channels) for _ in dilations])
        self.activations2 = nn.ModuleList([Snake(channels) for _ in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx in range(len(self.convs1)):
            xt = self.activations1[idx](x)
            xt = self.convs1[idx](xt)
            xt = self.activations2[idx](xt)
            xt = self.convs2[idx](xt)
            x = xt + x
        return x


class ConvRNNF0Predictor(nn.Module):
    def __init__(self, in_channels: int = 80, cond_channels: int = 512) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for _ in range(5):
            layers.append(nn.Conv1d(channels, cond_channels, kernel_size=3, padding=1))
            layers.append(nn.ELU())
            channels = cond_channels
        self.condnet = nn.Sequential(*layers)
        self.classifier = nn.Linear(cond_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.condnet(x).transpose(1, 2)
        return torch.abs(self.classifier(x).squeeze(-1))


class SineGen2(nn.Module):
    """Harmonic sine source generator (random initial phase and noise)."""

    def __init__(
        self,
        samp_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.upsample_scale = upsample_scale

    def _f02sine(self, f0_values: torch.Tensor) -> torch.Tensor:
        rad_values = (f0_values / self.sampling_rate) % 1
        rand_ini = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device)
        rand_ini[:, 0] = 0
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
        rad_values = F.interpolate(
            rad_values.transpose(1, 2), scale_factor=1 / self.upsample_scale, mode="linear"
        ).transpose(1, 2)
        phase = torch.cumsum(rad_values, dim=1) * 2 * math.pi
        phase = F.interpolate(
            phase.transpose(1, 2) * self.upsample_scale, scale_factor=self.upsample_scale, mode="linear"
        ).transpose(1, 2)
        return torch.sin(phase)

    def forward(self, f0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # f0: (B, T, 1)
        harmonics = torch.arange(1, self.harmonic_num + 2, dtype=f0.dtype, device=f0.device)
        fn = f0 * harmonics.view(1, 1, -1)
        sine_waves = self._f02sine(fn) * self.sine_amp
        uv = (f0 > self.voiced_threshold).to(f0.dtype)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        noise = noise_amp * torch.randn_like(sine_waves)
        return sine_waves * uv + noise, uv, noise


class SourceModuleHnNSF(nn.Module):
    def __init__(self, config: HiFTConfig, upsample_scale: int) -> None:
        super().__init__()
        self.sine_amp = config.nsf_alpha
        self.l_sin_gen = SineGen2(
            config.sampling_rate,
            upsample_scale,
            harmonic_num=config.nb_harmonics,
            sine_amp=config.nsf_alpha,
            noise_std=config.nsf_sigma,
            voiced_threshold=config.nsf_voiced_threshold,
        )
        self.l_linear = nn.Linear(config.nb_harmonics + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            sine_wavs, uv, _ = self.l_sin_gen(x)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        noise = torch.randn_like(uv) * self.sine_amp / 3
        return sine_merge, noise, uv


class HiFTGenerator(BaseModel):
    """CosyVoice2 HiFTNet generator (24 kHz, mel hop 480)."""

    def __init__(
        self,
        config: HiFTConfig,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.config = config
        self.device = device
        self.sampling_rate = config.sampling_rate
        self.lrelu_slope = config.lrelu_slope
        self.audio_limit = config.audio_limit
        self.n_fft = config.istft_n_fft
        self.hop_len = config.istft_hop_len
        self.num_kernels = len(config.resblock_kernel_sizes)
        self.num_upsamples = len(config.upsample_rates)
        hop = int(math.prod(config.upsample_rates)) * config.istft_hop_len

        self.m_source = SourceModuleHnNSF(config, upsample_scale=hop)
        self.f0_upsamp = nn.Upsample(scale_factor=hop)
        self.conv_pre = nn.Conv1d(config.in_channels, config.base_channels, 7, 1, padding=3)

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(config.upsample_rates, config.upsample_kernel_sizes)):
            self.ups.append(
                nn.ConvTranspose1d(
                    config.base_channels // (2**i),
                    config.base_channels // (2 ** (i + 1)),
                    k,
                    u,
                    padding=(k - u) // 2,
                )
            )

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + list(config.upsample_rates[::-1][:-1])
        cum = 1
        cum_rates = []
        for rate in downsample_rates:
            cum *= rate
            cum_rates.append(cum)
        for i, (u, k, d) in enumerate(
            zip(
                cum_rates[::-1],
                config.source_resblock_kernel_sizes,
                config.source_resblock_dilation_sizes,
            )
        ):
            channels = config.base_channels // (2 ** (i + 1))
            if u == 1:
                self.source_downs.append(nn.Conv1d(self.n_fft + 2, channels, 1, 1))
            else:
                self.source_downs.append(nn.Conv1d(self.n_fft + 2, channels, int(u) * 2, int(u), padding=int(u) // 2))
            self.source_resblocks.append(ResBlock(channels, k, d))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            channels = config.base_channels // (2 ** (i + 1))
            for k, d in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes):
                self.resblocks.append(ResBlock(channels, k, d))

        channels = config.base_channels // (2 ** len(self.ups))
        self.conv_post = nn.Conv1d(channels, self.n_fft + 2, 7, 1, padding=3)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.f0_predictor = ConvRNNF0Predictor(config.in_channels, config.f0_cond_channels)
        window = torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32)
        self.register_buffer("stft_window", window)
        self.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in params:
                default_weight_loader(params[name], tensor)
            elif name in buffers:
                buffers[name].copy_(tensor)
            else:
                raise KeyError(f"unexpected cosyvoice2 hift weight: {name}")
            loaded.add(name)
        missing = (set(params) | set(buffers)) - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} cosyvoice2 hift weights, e.g. {sorted(missing)[:8]}")
        return loaded

    def _stft(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.stft(
            x,
            self.n_fft,
            self.hop_len,
            self.n_fft,
            window=self.stft_window.to(x.device),
            return_complex=True,
        )
        spec = torch.view_as_real(spec)
        return spec[..., 0], spec[..., 1]

    def _istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        magnitude = torch.clip(magnitude, max=1e2)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        return torch.istft(
            torch.complex(real, imag),
            self.n_fft,
            self.hop_len,
            self.n_fft,
            window=self.stft_window.to(magnitude.device),
        )

    def decode(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_real, s_imag = self._stft(s.squeeze(1))
        s_stft = torch.cat((s_real, s_imag), dim=1)

        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)
            si = self.source_downs[i](s_stft)
            si = self.source_resblocks[i](si)
            x = x + si
            xs = None
            for j in range(self.num_kernels):
                block_out = self.resblocks[i * self.num_kernels + j](x)
                xs = block_out if xs is None else xs + block_out
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        magnitude = torch.exp(x[:, : self.n_fft // 2 + 1, :])
        phase = torch.sin(x[:, self.n_fft // 2 + 1 :, :])
        x = self._istft(magnitude, phase)
        return torch.clamp(x, -self.audio_limit, self.audio_limit)

    @torch.no_grad()
    def inference(self, speech_feat: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        """``speech_feat``: (B, 80, T_mel) -> waveform (B, 1, T_mel * 480)."""
        if seed is not None:
            rng_state = torch.random.get_rng_state()
            torch.manual_seed(seed)
            try:
                return self._inference(speech_feat)
            finally:
                torch.random.set_rng_state(rng_state)
        return self._inference(speech_feat)

    def _inference(self, speech_feat: torch.Tensor) -> torch.Tensor:
        speech_feat = speech_feat.to(device=self.device, dtype=torch.float32)
        f0 = self.f0_predictor(speech_feat)
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        s, _, _ = self.m_source(s)
        s = s.transpose(1, 2)
        return self.decode(speech_feat, s)
