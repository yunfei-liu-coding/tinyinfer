"""OpenAI-compatible TTS HTTP server (``POST /v1/audio/speech``).

Request: JSON body with ``input`` (text to speak), optional ``model``,
``voice`` (reference voice name), ``response_format`` (``wav`` / ``pcm``),
``speed`` (default 1.0) and ``seed``. Response: 24 kHz mono audio, either a
PCM16 WAV file (``audio/wav``) or raw 16-bit little-endian PCM (``audio/pcm``).

``GET /v1/audio/voices`` lists the registered reference voices.
"""
from __future__ import annotations

import io
import threading
import wave
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

RESPONSE_FORMATS = ("wav", "pcm")


class SpeechRequest(BaseModel):
    model: str | None = None  # accepted for OpenAI compatibility
    input: str
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    seed: int | None = None


def encode_pcm16(audio: np.ndarray) -> bytes:
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(encode_pcm16(audio))
    return buffer.getvalue()


def create_tts_app(synthesizer: Any) -> FastAPI:
    """Build the FastAPI app serving ``synthesizer``.

    The synthesizer lives on ``app.state`` (not in endpoint closures) so that a
    discarded app does not keep the model's GPU memory alive.
    """
    app = FastAPI(title="tinyinfer-tts")
    app.state.synthesizer = synthesizer
    app.state.model_name = synthesizer.model_name
    app.state.lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models(request: Request) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": request.app.state.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "tinyinfer",
                }
            ],
        }

    @app.get("/v1/audio/voices")
    def list_voices(request: Request) -> dict[str, Any]:
        synthesizer = request.app.state.synthesizer
        return {
            "object": "list",
            "data": [
                {"id": name, "object": "voice", "name": name, "owned_by": "tinyinfer"}
                for name in synthesizer.voices
            ],
        }

    @app.post("/v1/audio/speech")
    def speech(request: Request, body: SpeechRequest) -> Response:
        if body.response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {body.response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        if body.speed <= 0:
            raise HTTPException(status_code=400, detail="speed must be positive")
        synthesizer = request.app.state.synthesizer
        try:
            with request.app.state.lock:
                audio, sample_rate = synthesizer.synthesize(
                    body.input, voice=body.voice, speed=body.speed, seed=body.seed
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        if body.response_format == "pcm":
            return Response(content=encode_pcm16(audio), media_type="audio/pcm")
        return Response(content=encode_wav(audio, sample_rate), media_type="audio/wav")

    return app
