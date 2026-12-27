"""Kaldi-style fbank frontend for FunASR / Paraformer models.

Replicates FunASR's ``WavFrontend`` (``funasr/frontends/wav_frontend.py``):

1. ``waveform * 32768`` (int16 scale, ``upsacle_samples=True``);
2. kaldi fbank: 25 ms / 10 ms frames (``snip_edges``), DC removal, pre-emphasis
   0.97, Hamming window, power spectrum (``round_to_power_of_two``), 80 mel
   filters (low 20 Hz, high Nyquist), natural log with ``FLT_EPSILON`` floor;
3. LFR frame stacking (``lfr_m`` frames every ``lfr_n`` frames, left padding
   ``(lfr_m - 1) // 2`` copies of frame 0, same tail padding as FunASR);
4. global CMVN: ``(x + means) * vars`` from ``am.mvn``.

Inference is deterministic (``dither=0``); FunASR's training-time dither is
available via the ``dither`` argument for parity tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

_EPSILON = 1.1920929e-07  # float32 machine epsilon, kaldi's log floor
_MEL_LOW_FREQ = 20.0
_MEL_HIGH_FREQ = 0.0


def load_cmvn(cmvn_file: str) -> torch.Tensor:
    """Parse a kaldi ``am.mvn`` file into a ``(2, dim)`` float32 tensor.

    Row 0 is the additive shift (``<AddShift>``) and row 1 the multiplicative
    scale (``<Rescale>``); the ``<LearnRateCoef>`` wrapper and trailing
    ``]`` are stripped exactly like FunASR's ``load_cmvn``.
    """
    with open(cmvn_file, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.split()]
    means_list: list[str] = []
    vars_list: list[str] = []
    for i, line in enumerate(lines):
        items = line.split()
        if items[0] == "<AddShift>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                means_list = list(nxt[3 : (len(nxt) - 1)])
        elif items[0] == "<Rescale>":
            nxt = lines[i + 1].split() if i + 1 < len(lines) else []
            if nxt and nxt[0] == "<LearnRateCoef>":
                vars_list = list(nxt[3 : (len(nxt) - 1)])
    if not means_list or not vars_list:
        raise ValueError(f"no <AddShift>/<Rescale> statistics found in cmvn file: {cmvn_file}")
    if len(means_list) != len(vars_list):
        raise ValueError(
            f"cmvn means/vars length mismatch: {len(means_list)} vs {len(vars_list)}"
        )
    means = np.asarray(means_list, dtype=np.float32)
    vars_ = np.asarray(vars_list, dtype=np.float32)
    return torch.from_numpy(np.stack([means, vars_], axis=0))


def _mel_scale(freq: float) -> float:
    return 1127.0 * math.log(1.0 + freq / 700.0)


def _mel_filterbank(
    num_mel_bins: int,
    sample_frequency: float,
    fft_size: int,
    low_freq: float = _MEL_LOW_FREQ,
    high_freq: float = _MEL_HIGH_FREQ,
) -> torch.Tensor:
    """Kaldi triangular mel filterbank ``(num_mel_bins, fft_size // 2 + 1)``."""
    if high_freq <= 0.0:
        high_freq = sample_frequency / 2.0 + high_freq
    fft_bin_width = sample_frequency / fft_size
    num_fft_bins = fft_size // 2 + 1
    mel_low = _mel_scale(low_freq)
    mel_high = _mel_scale(high_freq)
    mel_delta = (mel_high - mel_low) / (num_mel_bins + 1)
    bins = torch.zeros(num_mel_bins, num_fft_bins, dtype=torch.float64)
    for i in range(num_mel_bins):
        left_mel = mel_low + i * mel_delta
        center_mel = left_mel + mel_delta
        right_mel = center_mel + mel_delta
        for j in range(num_fft_bins):
            mel = _mel_scale(fft_bin_width * j)
            if mel <= left_mel or mel >= right_mel:
                continue
            if mel <= center_mel:
                weight = (mel - left_mel) / (center_mel - left_mel)
            else:
                weight = (right_mel - mel) / (right_mel - center_mel)
            bins[i, j] = weight
    return bins.to(torch.float32)


def _window(window_type: str, frame_length: int) -> torch.Tensor:
    n = torch.arange(frame_length, dtype=torch.float64)
    if window_type == "hamming":
        w = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / (frame_length - 1))
    elif window_type == "hanning":
        w = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / (frame_length - 1))
    elif window_type == "povey":
        w = torch.clamp(
            0.5 - 0.5 * torch.cos(2.0 * math.pi * n / (frame_length - 1)), min=0.0001
        ) ** 0.85
    elif window_type == "rectangular":
        w = torch.ones(frame_length, dtype=torch.float64)
    else:
        raise ValueError(f"unsupported window_type: {window_type!r}")
    return w.to(torch.float32)


@torch.no_grad()
def kaldi_fbank(
    waveform: torch.Tensor | np.ndarray,
    *,
    sample_frequency: float = 16000.0,
    num_mel_bins: int = 80,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    window_type: str = "hamming",
    dither: float = 0.0,
    preemphasis_coefficient: float = 0.97,
    remove_dc_offset: bool = True,
    low_freq: float = _MEL_LOW_FREQ,
    high_freq: float = _MEL_HIGH_FREQ,
    snip_edges: bool = True,
    use_power: bool = True,
    use_log_fbank: bool = True,
) -> torch.Tensor:
    """Compute kaldi-compatible log-mel fbank features ``(num_frames, n_mels)``.

    ``waveform`` is a 1-D float32 signal in int16 units (i.e. already scaled by
    32768 like FunASR's frontend); returns float32 features on CPU.
    """
    if isinstance(waveform, np.ndarray):
        wav = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)).reshape(-1)
    else:
        wav = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    frame_length_samples = round(frame_length * sample_frequency / 1000.0)
    frame_shift_samples = round(frame_shift * sample_frequency / 1000.0)
    num_samples = wav.numel()
    if num_samples == 0 or frame_length_samples <= 0:
        return torch.zeros(0, num_mel_bins, dtype=torch.float32)
    if snip_edges:
        if num_samples < frame_length_samples:
            return torch.zeros(0, num_mel_bins, dtype=torch.float32)
        num_frames = 1 + (num_samples - frame_length_samples) // frame_shift_samples
    else:
        num_frames = math.ceil(num_samples / frame_shift_samples)
    if dither != 0.0:
        wav = wav + dither * torch.randn_like(wav)
    if snip_edges:
        starts = torch.arange(num_frames) * frame_shift_samples
    else:
        starts = torch.arange(num_frames) * frame_shift_samples - frame_shift_samples // 2
    idx = starts[:, None] + torch.arange(frame_length_samples)[None, :]
    frames = torch.zeros(num_frames, frame_length_samples, dtype=torch.float32)
    valid = (idx >= 0) & (idx < num_samples)
    clamped = idx.clamp(0, num_samples - 1)
    frames[valid] = wav[clamped[valid]]
    if remove_dc_offset:
        frames = frames - frames.mean(dim=1, keepdim=True)
    if preemphasis_coefficient != 0.0:
        preemph = torch.empty_like(frames)
        preemph[:, 0] = frames[:, 0] * (1.0 - preemphasis_coefficient)
        preemph[:, 1:] = frames[:, 1:] - preemphasis_coefficient * frames[:, :-1]
        frames = preemph
    frames = frames * _window(window_type, frame_length_samples)[None, :]
    fft_size = 1 << (frame_length_samples - 1).bit_length()  # round_to_power_of_two
    spectrum = torch.fft.rfft(frames, n=fft_size)
    if use_power:
        power = spectrum.real.square() + spectrum.imag.square()
    else:
        power = spectrum.abs()
    filterbank = _mel_filterbank(
        num_mel_bins, sample_frequency, fft_size, low_freq=low_freq, high_freq=high_freq
    )
    mel = power @ filterbank.t()
    if use_log_fbank:
        mel = torch.log(torch.clamp(mel, min=_EPSILON))
    return mel


@torch.no_grad()
def apply_lfr(feats: torch.Tensor, lfr_m: int, lfr_n: int) -> torch.Tensor:
    """Low frame rate stacking exactly as FunASR's ``apply_lfr``."""
    if lfr_m == 1 and lfr_n == 1:
        return feats.float()
    if feats.dim() != 2:
        raise ValueError(f"apply_lfr expects (T, D) features, got {tuple(feats.shape)}")
    num_frames, feat_dim = feats.shape
    if num_frames == 0:
        return torch.zeros(0, lfr_m * feat_dim, dtype=torch.float32)
    t_lfr = math.ceil(num_frames / lfr_n)
    left_padding = feats[0:1].repeat((lfr_m - 1) // 2, 1)
    padded = torch.cat((left_padding, feats), dim=0)
    total = padded.shape[0]
    last_idx = (total - lfr_m) // lfr_n + 1
    num_padding = lfr_m - (total - last_idx * lfr_n)
    if num_padding > 0:
        num_padding = (
            (2 * lfr_m - 2 * total + (t_lfr - 1 + last_idx) * lfr_n) / 2 * (t_lfr - last_idx)
        )
        padded = torch.cat((padded, padded[-1:].repeat(int(num_padding), 1)), dim=0)
    padded = padded.contiguous()
    out = padded.as_strided((t_lfr, lfr_m * feat_dim), (lfr_n * feat_dim, 1))
    return out.clone().float()


@torch.no_grad()
def apply_cmvn(feats: torch.Tensor, cmvn: torch.Tensor) -> torch.Tensor:
    """Apply kaldi CMVN: ``(feats + means) * vars`` (in place on a copy)."""
    dim = feats.shape[-1]
    if cmvn.shape[-1] < dim:
        raise ValueError(f"cmvn has {cmvn.shape[-1]} dims, features have {dim}")
    out = feats.float()
    out = out + cmvn[0:1, :dim].to(out.device)
    out = out * cmvn[1:2, :dim].to(out.device)
    return out


@dataclass
class FrontendConfig:
    """``frontend_conf`` of a FunASR ``WavFrontend``."""

    fs: int = 16000
    window: str = "hamming"
    n_mels: int = 80
    frame_length: float = 25.0
    frame_shift: float = 10.0
    lfr_m: int = 1
    lfr_n: int = 1
    dither: float = 0.0
    snip_edges: bool = True
    upscale_samples: bool = True

    @classmethod
    def from_dict(cls, raw: dict | None) -> FrontendConfig:
        raw = raw or {}
        return cls(
            fs=int(raw.get("fs", 16000)),
            window=str(raw.get("window", "hamming")),
            n_mels=int(raw.get("n_mels", 80)),
            frame_length=float(raw.get("frame_length", 25.0)),
            frame_shift=float(raw.get("frame_shift", 10.0)),
            lfr_m=int(raw.get("lfr_m", 1)),
            lfr_n=int(raw.get("lfr_n", 1)),
            # inference is deterministic; FunASR's WavFrontend default is 1.0
            dither=float(raw.get("dither", 0.0)),
            snip_edges=bool(raw.get("snip_edges", True)),
            # FunASR spells this key "upsacle_samples" (sic) in its config
            upscale_samples=bool(raw.get("upscale_samples", raw.get("upsacle_samples", True))),
        )

    @property
    def feature_dim(self) -> int:
        return self.n_mels * self.lfr_m


class ParaformerFrontend:
    """Waveform (16 kHz, float [-1, 1]) -> ``(T_lfr, n_mels * lfr_m)`` features."""

    def __init__(self, config: FrontendConfig, cmvn: torch.Tensor | None = None) -> None:
        self.config = config
        self.cmvn = cmvn

    @classmethod
    def from_dict(
        cls, frontend_conf: dict | None, cmvn: torch.Tensor | None = None
    ) -> ParaformerFrontend:
        return cls(FrontendConfig.from_dict(frontend_conf), cmvn)

    @torch.no_grad()
    def __call__(
        self, waveform: torch.Tensor | np.ndarray, sample_rate: int | None = None
    ) -> torch.Tensor:
        cfg = self.config
        if sample_rate is not None and int(sample_rate) != cfg.fs:
            raise ValueError(
                f"expected {cfg.fs} Hz audio, got {sample_rate} Hz (resample before the frontend)"
            )
        if isinstance(waveform, np.ndarray):
            wav = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)).reshape(-1)
        else:
            wav = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if cfg.upscale_samples:
            wav = wav * float(1 << 15)
        duration_ms = wav.numel() / cfg.fs * 1000.0
        frame_length_ms = min(cfg.frame_length, duration_ms) if duration_ms > 0 else cfg.frame_length
        feats = kaldi_fbank(
            wav,
            sample_frequency=float(cfg.fs),
            num_mel_bins=cfg.n_mels,
            frame_length=frame_length_ms,
            frame_shift=cfg.frame_shift,
            window_type=cfg.window,
            dither=cfg.dither,
            snip_edges=cfg.snip_edges,
        )
        feats = apply_lfr(feats, cfg.lfr_m, cfg.lfr_n)
        if self.cmvn is not None:
            feats = apply_cmvn(feats, self.cmvn)
        return feats
