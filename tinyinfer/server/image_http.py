"""OpenAI-compatible image generation HTTP server (``POST /v1/images/generations``).

Request: JSON body with ``prompt``, optional ``model``, ``n`` (1-4),
``size`` (``WxH``, both multiples of 32, or ``auto`` -> 1024x1024),
``response_format`` (``b64_json`` / ``png``), ``seed`` and ``steps``
(extensions; ``steps`` overrides the denoising step count, e.g. Z-Image's
default 8; Qwen-Image 2.1-Turbo has a fixed 8-step schedule).
Response: OpenAI-style ``{"created": ..., "data": [{"b64_json": ...}]}``, or a
single ``image/png`` body for ``response_format="png"`` (requires ``n == 1``).
Images are PNGs (Qwen-Image decodes RGBA, Z-Image decodes RGB).
"""
from __future__ import annotations

import base64
import io
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel

RESPONSE_FORMATS = ("b64_json", "png")
DEFAULT_SIZE = (1024, 1024)
SIZE_MULTIPLE = 32
MAX_IMAGES = 4


class ImageGenerationRequest(BaseModel):
    model: str | None = None  # accepted for OpenAI compatibility
    prompt: str
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"
    seed: int | None = None
    steps: int | None = None


def parse_size(size: str) -> tuple[int, int]:
    """``"WxH"`` (or ``"auto"``) -> ``(height, width)``."""
    if size in (None, "auto"):
        return DEFAULT_SIZE
    parts = str(size).lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"invalid size: {size!r} (expected WxH, e.g. 1024x1024)")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid size: {size!r} (width and height must be positive)")
    if width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        raise ValueError(
            f"invalid size: {size!r} (width and height must be multiples of {SIZE_MULTIPLE})"
        )
    return height, width


def encode_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def create_image_app(synthesizer: Any) -> FastAPI:
    """Build the FastAPI app serving ``synthesizer``.

    The synthesizer lives on ``app.state`` (not in endpoint closures) so that a
    discarded app does not keep the model's GPU memory alive.
    """
    app = FastAPI(title="tinyinfer-image")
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

    @app.post("/v1/images/generations")
    def generations(request: Request, body: ImageGenerationRequest) -> Any:
        if not body.prompt.strip():
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        if body.response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {body.response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        if not 1 <= body.n <= MAX_IMAGES:
            raise HTTPException(status_code=400, detail=f"n must be between 1 and {MAX_IMAGES}")
        if body.response_format == "png" and body.n != 1:
            raise HTTPException(
                status_code=400, detail="response_format='png' requires n == 1"
            )
        try:
            height, width = parse_size(body.size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        synthesizer = request.app.state.synthesizer
        try:
            with request.app.state.lock:
                images = synthesizer.generate(
                    body.prompt,
                    height=height,
                    width=width,
                    seed=body.seed,
                    num_images=body.n,
                    steps=body.steps,
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        if body.response_format == "png":
            return Response(content=encode_png(images[0]), media_type="image/png")
        return {
            "created": int(time.time()),
            "data": [{"b64_json": base64.b64encode(encode_png(image)).decode("ascii")} for image in images],
        }

    return app
