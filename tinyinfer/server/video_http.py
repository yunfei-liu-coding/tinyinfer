"""Wan2.2 text/image-to-video HTTP server (``POST /v1/videos/generations``).

Request: JSON body with ``prompt``, optional ``model``, ``size`` (``WxH``,
both multiples of 32, e.g. ``1280x704``), ``num_frames`` (default 81),
``steps``, ``guidance_scale``, ``negative_prompt``, ``seed``, ``image``
(optional base64 or ``data:`` URL first frame; when given the request is
image-to-video) and ``response_format`` (``mp4`` / ``json``).
Response: a single ``video/mp4`` (H.264, 24 fps) body for
``response_format="mp4"``, or ``{"created": ..., "data": [{"b64_json": <mp4
base64>, "contact_sheet": <png base64>, "num_frames": ..., "width": ...,
"height": ..., "fps": ...}]}`` for ``response_format="json"``.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
import time
from typing import Any

import imageio_ffmpeg
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from PIL import Image, ImageDraw
from pydantic import BaseModel

from .image_http import encode_png, parse_size

RESPONSE_FORMATS = ("mp4", "json")
DEFAULT_SIZE = "1280x704"
DEFAULT_NUM_FRAMES = 81
VIDEO_FPS = 24


class VideoGenerationRequest(BaseModel):
    model: str | None = None  # accepted for OpenAI compatibility
    prompt: str
    size: str = DEFAULT_SIZE
    num_frames: int = DEFAULT_NUM_FRAMES
    steps: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    image: str | None = None  # base64 / data URL first frame (I2V)
    response_format: str = "mp4"


def decode_image_b64(value: str) -> Image.Image:
    """Decode a base64 (or ``data:`` URL) image into an RGB PIL image."""
    text = value.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    try:
        raw = base64.b64decode(text)
    except Exception as exc:
        raise ValueError(f"image base64 decode failed: {exc}") from exc
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"cannot parse image: {exc}") from exc


def encode_mp4(frames: list[Image.Image], *, fps: int = VIDEO_FPS) -> bytes:
    """Encode RGB PIL frames to an H.264/yuv420p MP4 byte stream."""
    if not frames:
        raise ValueError("no frames to encode")
    width, height = frames[0].size
    if width % 2 or height % 2:
        raise ValueError(f"mp4 encoding needs even frame sizes, got {width}x{height}")
    with tempfile.TemporaryDirectory(prefix="tinyinfer_video_") as tmp:
        path = os.path.join(tmp, "video.mp4")
        writer = imageio_ffmpeg.write_frames(
            path,
            size=(width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_out="yuv420p",
            quality=None,
            macro_block_size=1,
            output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            for frame in frames:
                if frame.size != (width, height):
                    frame = frame.resize((width, height))
                if frame.mode != "RGB":
                    frame = frame.convert("RGB")
                writer.send(np.asarray(frame, dtype=np.uint8).tobytes())
        finally:
            writer.close()
        with open(path, "rb") as f:
            return f.read()


def build_contact_sheet(
    frames: list[Image.Image], *, max_frames: int = 12, cols: int = 3, thumb_width: int = 320
) -> Image.Image:
    """Tile evenly sampled frames (labelled with their indices) into one RGB image."""
    if not frames:
        raise ValueError("no frames for contact sheet")
    count = len(frames)
    step = max(1, count // max_frames)
    indices = list(range(0, count, step))[:max_frames]
    src_w, src_h = frames[0].size
    thumb_h = max(1, round(thumb_width * src_h / src_w))
    rows = (len(indices) + cols - 1) // cols
    label_h = 18
    sheet = Image.new("RGB", (thumb_width * cols, (thumb_h + label_h) * rows), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(indices):
        frame = frames[index]
        if frame.mode != "RGB":
            frame = frame.convert("RGB")
        x = (slot % cols) * thumb_width
        y = (slot // cols) * (thumb_h + label_h)
        sheet.paste(frame.resize((thumb_width, thumb_h)), (x, y + label_h))
        draw.text((x + 6, y + 3), f"frame {index}", fill=(255, 230, 0))
    return sheet


def create_video_app(synthesizer: Any) -> FastAPI:
    """Build the FastAPI app serving ``synthesizer``.

    The synthesizer lives on ``app.state`` (not in endpoint closures) so that a
    discarded app does not keep the model's GPU memory alive.
    """
    app = FastAPI(title="tinyinfer-video")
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

    @app.post("/v1/videos/generations")
    def generations(request: Request, body: VideoGenerationRequest) -> Any:
        if not body.prompt.strip():
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        if body.response_format not in RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported response_format: {body.response_format!r} "
                f"(supported: {', '.join(RESPONSE_FORMATS)})",
            )
        if body.num_frames < 1:
            raise HTTPException(status_code=400, detail="num_frames must be >= 1")
        if body.steps is not None and body.steps < 1:
            raise HTTPException(status_code=400, detail="steps must be >= 1")
        if body.guidance_scale is not None and body.guidance_scale <= 0:
            raise HTTPException(status_code=400, detail="guidance_scale must be > 0")
        try:
            height, width = parse_size(body.size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        image = None
        if body.image is not None:
            try:
                image = decode_image_b64(body.image)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        synthesizer = request.app.state.synthesizer
        try:
            with request.app.state.lock:
                frames = synthesizer.generate(
                    body.prompt,
                    image=image,
                    height=height,
                    width=width,
                    num_frames=body.num_frames,
                    seed=body.seed,
                    steps=body.steps,
                    guidance_scale=body.guidance_scale,
                    negative_prompt=body.negative_prompt,
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        try:
            mp4 = encode_mp4(frames, fps=VIDEO_FPS)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"mp4 encode failed: {type(exc).__name__}: {str(exc)[:1000]}"
            ) from exc
        frame_width, frame_height = frames[0].size
        if body.response_format == "mp4":
            return Response(
                content=mp4,
                media_type="video/mp4",
                headers={
                    "X-Num-Frames": str(len(frames)),
                    "X-Width": str(frame_width),
                    "X-Height": str(frame_height),
                    "X-Fps": str(VIDEO_FPS),
                },
            )
        sheet = build_contact_sheet(frames)
        return {
            "created": int(time.time()),
            "data": [
                {
                    "b64_json": base64.b64encode(mp4).decode("ascii"),
                    "contact_sheet": base64.b64encode(encode_png(sheet)).decode("ascii"),
                    "num_frames": len(frames),
                    "width": frame_width,
                    "height": frame_height,
                    "fps": VIDEO_FPS,
                }
            ],
        }

    return app
