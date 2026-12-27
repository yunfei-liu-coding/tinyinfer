"""OpenAI-compatible Whisper HTTP server (``POST /v1/audio/transcriptions``).

Request: ``multipart/form-data`` with ``file`` (WAV PCM audio), optional
``model``, ``language`` (ISO code such as ``en`` / ``zh``; omitted = detect),
``task`` (``transcribe`` / ``translate``) and ``response_format``
(``json`` / ``text`` / ``verbose_json``).
"""
from __future__ import annotations

import io
import threading
import wave
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from ..audio.whisper_transcriber import SAMPLE_RATE, WhisperTranscriber

RESPONSE_FORMATS = ("json", "text", "verbose_json")
TASKS = ("transcribe", "translate")
MAX_AUDIO_BYTES = 100 * 1024 * 1024


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Band-limited (Hann-windowed sinc) resample of 1-D mono audio."""
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"invalid sample rates: {src_rate} -> {dst_rate}")
    ratio = dst_rate / src_rate
    num_out = max(1, round(audio.size * ratio))
    cutoff = min(1.0, ratio)
    half = 8
    positions = np.arange(num_out, dtype=np.float64) / ratio
    base = np.floor(positions).astype(np.int64)
    frac = positions - base
    taps = np.arange(-half, half + 1, dtype=np.int64)
    dist = frac[None, :] - taps[:, None]
    window = np.where(np.abs(dist) <= half, 0.5 * (1.0 + np.cos(np.pi * dist / half)), 0.0)
    kernel = cutoff * np.sinc(dist * cutoff) * window
    norm = kernel.sum(axis=0)
    norm = np.where(norm == 0.0, 1.0, norm)
    source = audio.astype(np.float64)
    out = np.zeros(num_out, dtype=np.float64)
    for row, tap in enumerate(taps):
        indices = base + tap
        valid = (indices >= 0) & (indices < source.size)
        if valid.any():
            out[valid] += source[indices[valid]] * kernel[row, valid]
    return (out / norm).astype(np.float32)


def decode_wav_bytes(raw: bytes, target_rate: int | None = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into mono float32 audio (resampled to ``target_rate`` when given)."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("only WAV audio is supported")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.getnframes()
            comptype = wav.getcomptype()
            data = wav.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV audio: {exc}") from exc
    if comptype != "NONE":
        raise ValueError("compressed WAV audio is not supported (PCM only)")
    if width == 1:
        samples = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = (values ^ 0x800000) - 0x800000
        samples = values.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    if target_rate is not None and rate != target_rate:
        audio = resample_audio(audio, rate, target_rate)
        rate = target_rate
    return audio, rate


def create_whisper_app(transcriber: WhisperTranscriber) -> FastAPI:
    """Build the FastAPI app serving ``transcriber`` with OpenAI's transcription API."""
    app = FastAPI(title="tinyinfer-whisper")
    model_name = transcriber.model_name
    lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "tinyinfer"}],
        }

    @app.post("/v1/audio/transcriptions")
    def transcriptions(
        file: UploadFile = File(...),  # noqa: B008
        model: str | None = Form(None),  # accepted for OpenAI compatibility
        language: str | None = Form(None),
        task: str = Form("transcribe"),
        response_format: str = Form("json"),
    ) -> Any:
        if response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        if task not in TASKS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported task: {task!r} (supported: {', '.join(TASKS)})",
            )
        raw = file.file.read()
        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="audio file exceeds the size limit")
        try:
            audio, sample_rate = decode_wav_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        language = language.strip() if language else None
        try:
            with lock:
                result = transcriber.transcribe(
                    audio,
                    sample_rate=sample_rate,
                    language=language or None,
                    task=task,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        if response_format == "text":
            return PlainTextResponse(result["text"])
        if response_format == "verbose_json":
            return {
                "task": result["task"],
                "language": result["language"],
                "duration": result["duration"],
                "text": result["text"],
            }
        return {"text": result["text"]}

    return app
