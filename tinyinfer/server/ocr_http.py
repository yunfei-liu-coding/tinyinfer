"""HTTP server for PaddleOCR-VL element recognition (``POST /v1/ocr``).

Request: ``multipart/form-data`` with ``file`` (PNG / JPEG / etc.), optional
``task`` (``ocr`` / ``table`` / ``formula`` / ``chart``), ``prompt`` (custom
text prompt overriding ``task``), ``max_new_tokens`` and ``response_format``
(``json`` / ``text``).
"""
from __future__ import annotations

import io
import threading
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from PIL import Image

from ..ocr.paddleocr_vl import TASK_PROMPTS, PaddleOCRVLRecognizer

RESPONSE_FORMATS = ("json", "text")
MAX_IMAGE_BYTES = 50 * 1024 * 1024


def create_ocr_app(recognizer: PaddleOCRVLRecognizer) -> FastAPI:
    """Build the FastAPI app serving ``recognizer``.

    The recognizer lives on ``app.state`` (not in endpoint closures) so that a
    discarded app does not keep the model's GPU memory alive.
    """
    app = FastAPI(title="tinyinfer-ocr")
    app.state.recognizer = recognizer
    app.state.model_name = recognizer.model_name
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

    @app.post("/v1/ocr")
    def ocr(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        model: str | None = Form(None),  # accepted for client compatibility
        task: str = Form("ocr"),
        prompt: str | None = Form(None),
        max_new_tokens: int = Form(1024),
        response_format: str = Form("json"),
    ) -> Any:
        if response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        if prompt is None and task not in TASK_PROMPTS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported task: {task!r} (supported: {', '.join(TASK_PROMPTS)})",
            )
        if max_new_tokens <= 0:
            raise HTTPException(status_code=400, detail="max_new_tokens must be positive")
        raw = file.file.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="image file exceeds the size limit")
        try:
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                image = img.convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid image: {exc}") from exc
        recognizer: PaddleOCRVLRecognizer = request.app.state.recognizer
        try:
            with request.app.state.lock:
                result = recognizer.recognize(
                    image,
                    task=task,
                    prompt=prompt or None,
                    max_new_tokens=max_new_tokens,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        if response_format == "text":
            return PlainTextResponse(result["text"])
        return {"text": result["text"], "task": result["task"], "prompt": result["prompt"]}

    return app
