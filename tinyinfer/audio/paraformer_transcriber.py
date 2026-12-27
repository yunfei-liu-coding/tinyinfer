"""FunASR Paraformer transcription pipeline: WAV -> fbank/LFR/CMVN -> NAR model -> text.

The model runs one non-autoregressive forward pass per utterance (no KV cache,
no greedy loop). Audio longer than ``max_chunk_seconds`` is split at low-energy
points and transcribed chunk by chunk (Paraformer-large is trained on short
utterances; the 50-layer encoder is O(T^2) in frames).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from safetensors import safe_open

from ..models.paraformer import ParaformerConfig, ParaformerModel
from ..utils.weights import iter_safetensors
from .fbank import ParaformerFrontend, load_cmvn

SAMPLE_RATE = 16000


def _load_cmvn_from_checkpoint(model_path: str) -> torch.Tensor | None:
    """CMVN from ``model.safetensors`` (``frontend.cmvn``) or a sibling ``am.mvn``."""
    safetensors_path = os.path.join(model_path, "model.safetensors")
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if "frontend.cmvn" in keys:
            return f.get_tensor("frontend.cmvn")
    am_mvn = os.path.join(model_path, "am.mvn")
    if os.path.isfile(am_mvn):
        return load_cmvn(am_mvn)
    return None


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio.astype(np.float32, copy=False)
    from ..server.whisper_http import resample_audio

    return resample_audio(audio, src_rate, dst_rate)


def split_on_silence(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    max_chunk_seconds: float = 20.0,
    min_silence_seconds: float = 0.15,
) -> list[np.ndarray]:
    """Split long audio into <= ``max_chunk_seconds`` chunks at low-energy points."""
    if audio.size == 0:
        return []
    max_samples = int(max_chunk_seconds * sample_rate)
    if audio.size <= max_samples:
        return [audio]
    frame = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    num_frames = max(1, 1 + (audio.size - frame) // hop)
    starts = np.arange(num_frames) * hop
    rms = np.sqrt(
        np.mean(
            np.stack([audio[s : s + frame] for s in starts]).astype(np.float32) ** 2, axis=1
        )
    )
    threshold = max(float(rms.max()) * 0.05, 1e-4)
    silence_frames = np.where(rms < threshold)[0]
    chunks: list[np.ndarray] = []
    start = 0
    total = audio.size
    while total - start > max_samples:
        limit = start + max_samples
        # Candidate silence frames within the last 30% of the window (and after start).
        lo = max(start, int(limit - 0.3 * max_samples))
        candidates = silence_frames[(silence_frames * hop + frame >= lo) & (silence_frames * hop + frame <= limit)]
        if candidates.size:
            cut = int(candidates[-1] * hop + frame)
        else:
            cut = limit
        cut = min(max(cut, start + max(1, int(0.5 * max_samples))), total)
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:total])
    return chunks


class ParaformerTranscriber:
    """Load a converted Paraformer checkpoint and transcribe mono audio."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        quantization: str | None = None,
        served_model_name: str | None = None,
        max_chunk_seconds: float = 20.0,
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_chunk_seconds = max_chunk_seconds
        self.config = ParaformerConfig.from_pretrained(model_path)
        self.model = ParaformerModel(
            self.config, dtype=dtype, device=self.device, quantization=quantization
        )
        self.model.load_weights(iter_safetensors(model_path))
        self.model.quantize_weights()
        self.model.eval()
        with open(os.path.join(model_path, self.config.tokens_file), "r", encoding="utf-8") as f:
            self.tokens: list[str] = json.load(f)
        if len(self.tokens) != self.config.vocab_size:
            raise ValueError(
                f"tokens file has {len(self.tokens)} entries, config vocab_size is "
                f"{self.config.vocab_size}"
            )
        cmvn = _load_cmvn_from_checkpoint(model_path)
        self.frontend = ParaformerFrontend.from_dict(self.config.frontend, cmvn)
        self.model_name = (
            served_model_name or os.path.basename(os.path.normpath(model_path)) or "paraformer"
        )

    @torch.no_grad()
    def transcribe(
        self,
        audio: np.ndarray | torch.Tensor,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> dict:
        """Transcribe mono float audio in ``[-1, 1]``; returns text, tokens and duration."""
        if isinstance(audio, torch.Tensor):
            waveform = audio.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
        else:
            waveform = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("empty audio")
        fs = int(self.config.frontend.get("fs", SAMPLE_RATE))
        if sample_rate != fs:
            waveform = _resample(waveform, int(sample_rate), fs)
        duration = waveform.size / fs
        chunks = split_on_silence(
            waveform, fs, max_chunk_seconds=self.max_chunk_seconds
        )
        all_tokens: list[int] = []
        chunk_results: list[dict] = []
        for chunk in chunks:
            feats = self.frontend(chunk)
            result = self.model(feats)
            all_tokens.extend(result["tokens"])
            chunk_results.append(
                {
                    "duration": chunk.size / fs,
                    "token_num": result["token_num"],
                    "tokens": result["tokens"],
                }
            )
        text = "".join(self.tokens[i] for i in all_tokens)
        return {
            "text": text,
            "tokens": all_tokens,
            "token_num": len(all_tokens),
            "duration": duration,
            "chunks": chunk_results,
            "task": "transcribe",
            "language": "zh",
        }

    @torch.no_grad()
    def transcribe_bytes(self, wav_bytes: bytes) -> dict:
        """Decode PCM WAV bytes (resampled to 16 kHz) and transcribe."""
        from ..server.whisper_http import decode_wav_bytes

        audio, sample_rate = decode_wav_bytes(wav_bytes)
        return self.transcribe(audio, sample_rate=sample_rate)
