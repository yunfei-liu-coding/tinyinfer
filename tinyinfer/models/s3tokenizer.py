"""S3 speech tokenizer v2 (25 Hz FSQ tokens) used by CosyVoice2.

Architecture (``s3tokenizer.model_v2.S3TokenizerV2``):

* whisper-style log-mel (128 mels, 16 kHz, n_fft 400, hop 160, 30 s zero pad);
* 2 strided convolutions (stride 2 each -> 4x downsample, 25 tokens/s);
* 6 pre-LN residual attention blocks: 20-head attention with partial RoPE
  (64 dims, LLaMA rotate-half) + FSMN depthwise conv memory (kernel 31) on the
  value stream, then a 4x GELU MLP;
* FSQ quantiser: linear 1280 -> 8, ``tanh * 0.999``, ``round + 1`` in {0,1,2},
  base-3 index -> 6561 tokens.

The single-utterance inference path has no padding, so attention / FSMN masks
are omitted (equivalent to the all-valid mask used by the official ONNX model,
which is always fed the full padded 30 s mel and truncated afterwards).
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..utils.weights import default_weight_loader
from .base import BaseModel

WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP = 160
WHISPER_N_MELS = 128
WHISPER_PADDING = 480000  # 30 s of 16 kHz audio, as in openai-whisper


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    f_min, f_sp = 0.0, 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if np.isscalar(freq):
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return (freq - f_min) / f_sp
    freq = np.asarray(freq, dtype=np.float64)
    return np.where(
        freq >= min_log_hz,
        min_log_mel + np.log(np.maximum(freq, min_log_hz) / min_log_hz) / logstep,
        (freq - f_min) / f_sp,
    )


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        mel >= min_log_mel,
        min_log_hz * np.exp(logstep * (mel - min_log_mel)),
        f_min + f_sp * mel,
    )


def slaney_mel_fb(
    sample_rate: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """librosa ``filters.mel(..., htk=False, norm="slaney")`` -> ``(n_mels, n_fft//2+1)``."""
    if fmax is None:
        fmax = sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_points = np.linspace(
        float(_hz_to_mel_slaney(fmin)), float(_hz_to_mel_slaney(fmax)), n_mels + 2
    )
    hz_points = _mel_to_hz_slaney(mel_points)
    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    # Slaney normalisation: unit area per triangular filter.
    weights *= (2.0 / (hz_points[2:] - hz_points[:-2]))[:, None]
    return weights.astype(np.float32)


@dataclass
class SpeechTokenizerV2Config:
    n_mels: int = WHISPER_N_MELS
    n_state: int = 1280
    n_head: int = 20
    n_layer: int = 6
    stride: int = 2
    fsmn_kernel_size: int = 31
    codebook_size: int = 3**8
    sample_rate: int = WHISPER_SAMPLE_RATE
    n_fft: int = WHISPER_N_FFT
    hop_length: int = WHISPER_HOP
    padding: int = WHISPER_PADDING
    dtype: str = "float32"

    @classmethod
    def from_dict(cls, raw: dict) -> SpeechTokenizerV2Config:
        raw = raw or {}
        return cls(
            n_mels=int(raw.get("n_mels", WHISPER_N_MELS)),
            n_state=int(raw.get("n_state", 1280)),
            n_head=int(raw.get("n_head", 20)),
            n_layer=int(raw.get("n_layer", 6)),
            stride=int(raw.get("stride", 2)),
            fsmn_kernel_size=int(raw.get("fsmn_kernel_size", 31)),
            codebook_size=int(raw.get("codebook_size", 3**8)),
            sample_rate=int(raw.get("sample_rate", WHISPER_SAMPLE_RATE)),
            n_fft=int(raw.get("n_fft", WHISPER_N_FFT)),
            hop_length=int(raw.get("hop_length", WHISPER_HOP)),
            padding=int(raw.get("padding", WHISPER_PADDING)),
            dtype=raw.get("dtype", "float32"),
        )

    def to_dict(self) -> dict:
        return {
            "n_mels": self.n_mels,
            "n_state": self.n_state,
            "n_head": self.n_head,
            "n_layer": self.n_layer,
            "stride": self.stride,
            "fsmn_kernel_size": self.fsmn_kernel_size,
            "codebook_size": self.codebook_size,
            "sample_rate": self.sample_rate,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "padding": self.padding,
            "dtype": self.dtype,
        }


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Complex RoPE table duplicated over halves (``(end, dim)`` complex64)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return torch.cat((freqs_cis, freqs_cis), dim=-1)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partial RoPE (LLaMA rotate-half) on ``(B, T, H, D)`` with ``freqs_cis`` ``(T, D)``."""
    real = torch.view_as_real(freqs_cis)
    cos = real[:, :, 0].unsqueeze(0).unsqueeze(2).to(xq.dtype)
    sin = real[:, :, 1].unsqueeze(0).unsqueeze(2).to(xq.dtype)
    half = xq.shape[-1] // 2
    xq_r = torch.cat((-xq[..., half:], xq[..., :half]), dim=-1)
    xk_r = torch.cat((-xk[..., half:], xk[..., :half]), dim=-1)
    return xq * cos + xq_r * sin, xk * cos + xk_r * sin


class FSMNMultiHeadAttention(nn.Module):
    """20-head attention with RoPE + FSMN depthwise conv memory on values."""

    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31) -> None:
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(
            n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False
        )
        self.left_padding = (kernel_size - 1) // 2
        self.right_padding = kernel_size - 1 - self.left_padding

    def forward_fsmn(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, time, _, _ = inputs.shape
        x = inputs.reshape(batch, time, -1)
        x = F.pad(x.transpose(1, 2), (self.left_padding, self.right_padding))
        x = self.fsmn_block(x).transpose(1, 2)
        return x + inputs.reshape(batch, time, -1)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        query = self.query(x).view(x.shape[0], x.shape[1], self.n_head, -1)
        key = self.key(x).view(x.shape[0], x.shape[1], self.n_head, -1)
        value = self.value(x).view(x.shape[0], x.shape[1], self.n_head, -1)
        query, key = apply_rotary_emb(query, key, freqs_cis)
        fsm_memory = self.forward_fsmn(value)
        scale = (query.shape[-1]) ** -0.25
        query = query.permute(0, 2, 1, 3) * scale
        key = key.permute(0, 2, 3, 1) * scale
        value = value.permute(0, 2, 1, 3)
        qk = torch.matmul(query, key).float()
        weights = torch.softmax(qk, dim=-1).to(query.dtype)
        out = torch.matmul(weights, value).permute(0, 2, 1, 3).flatten(2)
        return self.out(out) + fsm_memory


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31) -> None:
        super().__init__()
        self.attn = FSMNMultiHeadAttention(n_state, n_head, kernel_size)
        self.attn_ln = nn.LayerNorm(n_state, eps=1e-5)
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(nn.Linear(n_state, n_mlp), nn.GELU(), nn.Linear(n_mlp, n_state))
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_ln(x), freqs_cis)
        return x + self.mlp(self.mlp_ln(x))


class AudioEncoderV2(nn.Module):
    """Mel ``(B, 128, T)`` -> hidden states ``(B, T // 4, n_state)``."""

    def __init__(self, config: SpeechTokenizerV2Config) -> None:
        super().__init__()
        self.stride = config.stride
        self.conv1 = nn.Conv1d(
            config.n_mels, config.n_state, kernel_size=3, stride=config.stride, padding=1
        )
        self.conv2 = nn.Conv1d(
            config.n_state, config.n_state, kernel_size=3, stride=2, padding=1
        )
        # Complex RoPE table kept outside the module state (not cast by .to(dtype)).
        self.freqs_cis = precompute_freqs_cis(64, 1024 * 2)
        self.blocks = nn.ModuleList(
            [
                ResidualAttentionBlock(config.n_state, config.n_head, config.fsmn_kernel_size)
                for _ in range(config.n_layer)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)  # (B, T', n_state)
        freqs_cis = self.freqs_cis[: x.shape[1]].to(x.device)
        for block in self.blocks:
            x = block(x, freqs_cis)
        return x


class FSQCodebook(nn.Module):
    """Finite scalar quantiser: 8 dims x 3 levels -> 3^8 = 6561 tokens."""

    def __init__(self, dim: int, level: int = 3) -> None:
        super().__init__()
        self.project_down = nn.Linear(dim, 8)
        self.level = level
        self.powers = torch.pow(level, torch.arange(2**level))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        h = self.project_down(x.reshape(-1, shape[-1])).float()
        h = (h.tanh() * 0.9990000128746033).round() + 1
        codes = torch.sum(h * self.powers.unsqueeze(0), dim=-1)
        return codes.reshape(shape[0], shape[1]).int()


class SpeechTokenizerV2(BaseModel):
    """S3 tokenizer v2: 16 kHz waveform -> 25 Hz discrete tokens (6561 vocab)."""

    def __init__(
        self,
        config: SpeechTokenizerV2Config | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config or SpeechTokenizerV2Config()
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = dtype
        self.device = device
        self.encoder = AudioEncoderV2(self.config).to(device=device, dtype=dtype)
        self.quantizer = FSQCodebook(self.config.n_state).to(device=device, dtype=dtype)
        self.quantizer.powers = self.quantizer.powers.to(device=device)
        self.register_buffer(
            "mel_filters",
            torch.from_numpy(
                slaney_mel_fb(
                    self.config.sample_rate,
                    self.config.n_fft,
                    self.config.n_mels,
                    0.0,
                    self.config.sample_rate / 2,
                )
            ).to(dtype=dtype, device=device),
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "mel_filters":
                self.mel_filters.copy_(tensor)
            elif name in params:
                default_weight_loader(params[name], tensor)
            elif name in buffers:
                buffers[name].copy_(tensor)
            else:
                raise KeyError(f"unexpected s3tokenizer weight: {name}")
            loaded.add(name)
        expected = set(params)
        missing = expected - loaded
        if missing:
            raise RuntimeError(f"missing {len(missing)} tokenizer weights, e.g. {sorted(missing)[:8]}")
        return loaded

    def mel_spectrogram(self, audio: torch.Tensor, padding: int | None = None) -> torch.Tensor:
        """Whisper ``log_mel_spectrogram``: ``(B, N)`` 16 kHz audio -> ``(B, 128, T)``."""
        cfg = self.config
        if padding is None:
            padding = cfg.padding
        if padding > 0:
            audio = F.pad(audio, (0, padding))
        window = torch.hann_window(cfg.n_fft, device=audio.device, dtype=audio.dtype)
        stft = torch.stft(
            audio, cfg.n_fft, cfg.hop_length, window=window, return_complex=True
        )
        magnitudes = stft[..., :-1].abs() ** 2
        mel_spec = self.mel_filters.to(audio.device) @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0

    @torch.no_grad()
    def encode_mel(self, mel: torch.Tensor) -> torch.Tensor:
        """``(1, 128, T)`` log-mel -> ``(1, T // 4)`` token ids."""
        hidden = self.encoder(mel.to(self.dtype))
        return self.quantizer(hidden)

    @torch.no_grad()
    def tokenize(self, audio: np.ndarray | torch.Tensor, sample_rate: int = 16000) -> np.ndarray:
        """16 kHz mono waveform -> 1-D int array of speech tokens (full padded length)."""
        if sample_rate != self.config.sample_rate:
            raise ValueError(f"expected {self.config.sample_rate} Hz audio, got {sample_rate}")
        if isinstance(audio, np.ndarray):
            wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        else:
            wave = audio.to(torch.float32)
        if wave.ndim == 1:
            wave = wave[None]
        wave = wave.to(self.device)
        mel = self.mel_spectrogram(wave)
        tokens = self.encode_mel(mel)
        return tokens[0].cpu().numpy().astype(np.int64)
