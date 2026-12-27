"""CAM++ speaker embedding network (``campplus.onnx`` in CosyVoice2-0.5B).

Structure (3D-Speaker CAM++):

* ``FCM``: 2D conv front-end on ``(B, 1, 80, T)``: conv3x3 -> two 2-block
  residual stages with frequency stride 2 (80 -> 40 -> 20) -> conv3x3 stride
  (2, 1) -> (B, 32 * 10, T) = 320 channels.
* ``xvector``: TDNN (conv k5, stride 2) -> dense CAM blocks
  (12 x 32ch from 128, 24 x 32ch from 256, 16 x 32ch from 512) with context
  aware masking (global mean + segment pooling of 100 frames), interleaved with
  batch-norm transit layers (512->256, 1024->512, 1024->512).
* stats pooling (mean + std over time) -> 1024 -> 192 embedding (batch-norm).

Input is 80-bin kaldi fbank (povey window, dither 0, 16 kHz) with the per-utterance
mean removed; the output is a 192-dim L2-friendly speaker vector.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..audio.fbank import kaldi_fbank
from ..utils.weights import default_weight_loader
from .base import BaseModel


@dataclass
class CAMPPlusConfig:
    feat_dim: int = 80
    embedding_size: int = 192
    m_channels: int = 32
    growth_rate: int = 32
    init_channels: int = 128
    block1_layers: int = 12
    block2_layers: int = 24
    block3_layers: int = 16
    seg_len: int = 100
    sample_rate: int = 16000
    num_mel_bins: int = 80

    @classmethod
    def from_dict(cls, raw: dict) -> CAMPPlusConfig:
        raw = raw or {}
        return cls(
            feat_dim=int(raw.get("feat_dim", 80)),
            embedding_size=int(raw.get("embedding_size", 192)),
            m_channels=int(raw.get("m_channels", 32)),
            growth_rate=int(raw.get("growth_rate", 32)),
            init_channels=int(raw.get("init_channels", 128)),
            block1_layers=int(raw.get("block1_layers", 12)),
            block2_layers=int(raw.get("block2_layers", 24)),
            block3_layers=int(raw.get("block3_layers", 16)),
            seg_len=int(raw.get("seg_len", 100)),
            sample_rate=int(raw.get("sample_rate", 16000)),
            num_mel_bins=int(raw.get("num_mel_bins", 80)),
        )

    def to_dict(self) -> dict:
        return {
            "feat_dim": self.feat_dim,
            "embedding_size": self.embedding_size,
            "m_channels": self.m_channels,
            "growth_rate": self.growth_rate,
            "init_channels": self.init_channels,
            "block1_layers": self.block1_layers,
            "block2_layers": self.block2_layers,
            "block3_layers": self.block3_layers,
            "seg_len": self.seg_len,
            "sample_rate": self.sample_rate,
            "num_mel_bins": self.num_mel_bins,
        }


class BasicResBlock(nn.Module):
    """2D residual block with optional 1x1 conv shortcut."""

    def __init__(self, in_planes: int, planes: int, stride: tuple[int, int]) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=True)
        self.shortcut: nn.Module | None = None
        if stride != (1, 1) or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, 1, stride=stride, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(F.relu(self.conv1(x)))
        out = out + (self.shortcut(x) if self.shortcut is not None else x)
        return F.relu(out)


class FCM(nn.Module):
    """Frequency-channel module: ``(B, T, 80)`` fbank -> ``(B, 320, T)``."""

    def __init__(self, config: CAMPPlusConfig) -> None:
        super().__init__()
        m = config.m_channels
        self.conv1 = nn.Conv2d(1, m, kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = nn.Sequential(
            BasicResBlock(m, m, stride=(2, 1)), BasicResBlock(m, m, stride=(1, 1))
        )
        self.layer2 = nn.Sequential(
            BasicResBlock(m, m, stride=(2, 1)), BasicResBlock(m, m, stride=(1, 1))
        )
        self.conv2 = nn.Conv2d(m, m, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.out_channels = m * (config.feat_dim // 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2).unsqueeze(1)  # (B, 1, 80, T)
        x = F.relu(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = F.relu(self.conv2(x))  # (B, 32, 10, T)
        batch, channels, freq, time = x.shape
        return x.reshape(batch, channels * freq, time)


class CAMLayer(nn.Module):
    """Context-aware masking: local conv gated by global + segment-pooled context."""

    def __init__(
        self,
        bn_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        seg_len: int = 100,
    ) -> None:
        super().__init__()
        self.linear_local = nn.Conv1d(
            bn_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=dilation * (kernel_size // 2),
            bias=False,
        )
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // 2, 1)
        self.linear2 = nn.Conv1d(bn_channels // 2, out_channels, 1)
        self.seg_len = seg_len

    def seg_pooling(self, x: torch.Tensor) -> torch.Tensor:
        seg = F.avg_pool1d(x, kernel_size=self.seg_len, stride=self.seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, self.seg_len).reshape(*shape[:-1], -1)
        return seg[..., : x.shape[-1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear_local(x)
        context = x.mean(dim=-1, keepdim=True) + self.seg_pooling(x)
        context = self.linear2(F.relu(self.linear1(context)))
        return y * torch.sigmoid(context)


class CAMDenseTDNNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        dilation: int = 1,
        seg_len: int = 100,
    ) -> None:
        super().__init__()
        self.nonlinear1 = nn.BatchNorm1d(in_channels)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=True)
        self.nonlinear2 = nn.ReLU()
        self.cam_layer = CAMLayer(bn_channels, out_channels, 3, dilation=dilation, seg_len=seg_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.nonlinear2(self.linear1(F.relu(self.nonlinear1(x))))
        return self.cam_layer(out)


class CAMDenseTDNNBlock(nn.ModuleList):
    """Dense block of ``num_layers`` CAM layers; each layer sees all previous outputs."""

    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        dilation: int = 1,
        seg_len: int = 100,
    ) -> None:
        super().__init__()
        for i in range(num_layers):
            self.append(
                CAMDenseTDNNLayer(
                    in_channels + i * out_channels,
                    out_channels,
                    bn_channels,
                    dilation=dilation,
                    seg_len=seg_len,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self:
            x = torch.cat((x, layer(x)), dim=1)
        return x


class TransitLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool) -> None:
        super().__init__()
        self.nonlinear = nn.Sequential(nn.BatchNorm1d(in_channels), nn.ReLU())
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.nonlinear(x))


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.nonlinear = nn.BatchNorm1d(out_channels, affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlinear(self.linear(x))


class XVector(nn.Module):
    def __init__(self, config: CAMPPlusConfig, in_channels: int) -> None:
        super().__init__()
        c = config.init_channels
        g = config.growth_rate
        self.tdnn = nn.Conv1d(in_channels, c, kernel_size=5, stride=2, padding=2, bias=True)
        self.block1 = CAMDenseTDNNBlock(
            config.block1_layers, c, g, c, dilation=1, seg_len=config.seg_len
        )
        out1 = c + config.block1_layers * g
        self.transit1 = TransitLayer(out1, 256, bias=False)
        self.block2 = CAMDenseTDNNBlock(
            config.block2_layers, 256, g, c, dilation=2, seg_len=config.seg_len
        )
        out2 = 256 + config.block2_layers * g
        self.transit2 = TransitLayer(out2, 512, bias=False)
        self.block3 = CAMDenseTDNNBlock(
            config.block3_layers, 512, g, c, dilation=2, seg_len=config.seg_len
        )
        out3 = 512 + config.block3_layers * g
        self.transit3 = TransitLayer(out3, 512, bias=True)
        self.out_relu = nn.ReLU()
        self.dense = DenseLayer(1024, config.embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.tdnn(x))
        x = self.block1(x)
        x = self.transit1(x)
        x = self.block2(x)
        x = self.transit2(x)
        x = self.block3(x)
        x = self.out_relu(self.transit3(x))
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        stats = torch.cat((mean, std), dim=-1).unsqueeze(-1)  # (B, 1024, 1)
        return self.dense(stats).squeeze(-1)


class CAMPPlus(BaseModel):
    """CAM++ speaker encoder: 16 kHz mono waveform -> 192-dim embedding."""

    def __init__(
        self,
        config: CAMPPlusConfig | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config or CAMPPlusConfig()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype
        self.device = device
        self.head = FCM(self.config)
        self.xvector = XVector(self.config, self.head.out_channels)
        self.to(device=device, dtype=dtype)
        self.eval()

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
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
                raise KeyError(f"unexpected campplus weight: {name}")
            loaded.add(name)
        expected = (set(params) | set(buffers)) - {
            name for name in buffers if name.endswith("num_batches_tracked")
        }
        missing = expected - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} campplus weights, e.g. {sorted(missing)[:8]}")
        return loaded

    @torch.no_grad()
    def extract_fbank(self, wave: torch.Tensor) -> torch.Tensor:
        """torchaudio-compatible kaldi fbank ``(T, 80)`` with per-utterance mean removal."""
        # torchaudio.compliance.kaldi.fbank scales the [-1, 1] waveform by 32768.
        feat = kaldi_fbank(
            wave * 32768.0,
            sample_frequency=float(self.config.sample_rate),
            num_mel_bins=self.config.num_mel_bins,
            window_type="povey",
            dither=0.0,
            low_freq=20.0,
            high_freq=0.0,
        )
        return feat - feat.mean(dim=0, keepdim=True)

    @torch.no_grad()
    def embed_fbank(self, feat: torch.Tensor) -> torch.Tensor:
        """``(T, 80)`` or ``(1, T, 80)`` fbank -> ``(1, embedding_size)``."""
        if feat.ndim == 2:
            feat = feat.unsqueeze(0)
        x = self.head(feat.to(device=self.device, dtype=self.dtype))
        return self.xvector(x)

    @torch.no_grad()
    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        """16 kHz mono waveform (``(N,)`` or ``(1, N)``) -> ``(1, embedding_size)``."""
        wave = wave.to(torch.float32).reshape(-1)
        feat = self.extract_fbank(wave)
        return self.embed_fbank(feat)
