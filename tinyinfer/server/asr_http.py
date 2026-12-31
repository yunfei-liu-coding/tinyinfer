"""HTTP server for ASR transcription (OpenAI-compatible ``/v1/audio/transcriptions``).

Request: ``multipart/form-data`` with ``file`` (WAV PCM audio), optional
``model`` and ``response_format`` (``json`` / ``text`` / ``verbose_json``).
Works with any transcriber exposing ``model_name`` and
``transcribe(audio, sample_rate=...) -> {"text", "language", "task", "duration", ...}``
(Paraformer, Whisper, Qwen3-ASR).
"""
from __future__ import annotations

import threading
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

from .whisper_http import decode_wav_bytes

RESPONSE_FORMATS = ("json", "text", "verbose_json")
MAX_AUDIO_BYTES = 100 * 1024 * 1024


def create_asr_app(transcriber: Any) -> FastAPI:
    """Build the FastAPI app serving ``transcriber``.

    The transcriber lives on ``app.state`` (not in endpoint closures) so that a
    discarded app does not keep the model's GPU memory alive.
    """
    app = FastAPI(title="tinyinfer-asr")
    app.state.transcriber = transcriber
    app.state.model_name = transcriber.model_name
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

    @app.post("/v1/audio/transcriptions")
    def transcriptions(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        model: str | None = Form(None),  # accepted for OpenAI compatibility
        response_format: str = Form("json"),
    ) -> Any:
        if response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        raw = file.file.read()
        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="audio file exceeds the size limit")
        try:
            audio, sample_rate = decode_wav_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        transcriber = request.app.state.transcriber
        try:
            with request.app.state.lock:
                result = transcriber.transcribe(audio, sample_rate=sample_rate)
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
