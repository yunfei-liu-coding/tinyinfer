"""tinyinfer Web GUI server.

Usage::

    python gui/app.py --port 8790

Open http://127.0.0.1:8790 in a browser.  Each model can either be loaded
in-process ("本地加载") or connected to an already running tinyinfer HTTP
server ("远程服务").
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gui.backend import (
    ASR_TASKS,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    TASK_SPECS,
    TASK_SPECS_BY_ID,
    TTS_TASKS,
    VIDEO_JOB_ROOT,
    ModelManager,
    ServiceError,
    _wav_duration,
    local_image,
    local_ocr,
    local_pi05,
    local_transcribe,
    local_tts,
    local_video,
    remote_image,
    remote_ocr,
    remote_pi05,
    remote_transcribe,
    remote_tts,
    remote_video,
    remote_voices,
    stream_chat_local,
    stream_chat_remote,
    system_info,
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
logger = logging.getLogger("tinyinfer.gui")


class LoadRequest(BaseModel):
    mode: str = "local"
    base_url: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    unload_others: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = -1
    seed: int | None = None
    enable_thinking: bool = False


class TTSRequest(BaseModel):
    task: str
    text: str
    voice: str | None = None
    speed: float = 1.0
    seed: int | None = None
    language: str | None = None
    non_streaming: bool | None = None
    steps: int | None = None


class ImageRequest(BaseModel):
    prompt: str
    size: str = "1024x1024"
    n: int = 1
    seed: int | None = None
    steps: int | None = None


class VideoRequest(BaseModel):
    prompt: str
    size: str = "1280x704"
    num_frames: int = 81
    steps: int | None = None
    seed: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    image: str | None = None


class Pi05Request(BaseModel):
    prompt: str
    state: list[float] = Field(default_factory=lambda: [0.0] * 8)
    main_image: str
    wrist_image: str | None = None
    seed: int | None = 0


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ServiceError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, (ValueError, KeyError)):
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        return HTTPException(status_code=400, detail=str(message))
    logger.exception("GUI request failed")
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def create_gui_app(manager: ModelManager | None = None) -> FastAPI:
    mgr = manager or ModelManager()
    app = FastAPI(title="tinyinfer-gui")
    app.state.manager = mgr

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    os.makedirs(VIDEO_JOB_ROOT, exist_ok=True)
    app.mount("/api/video/jobs", StaticFiles(directory=VIDEO_JOB_ROOT), name="video_jobs")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/system")
    def system() -> dict[str, Any]:
        return system_info()

    @app.get("/api/tasks")
    def list_tasks() -> dict[str, Any]:
        tasks = []
        for spec in TASK_SPECS:
            tasks.append({**spec, "status": mgr.slot_status(spec["id"])})
        return {"tasks": tasks}

    @app.get("/api/tasks/{task}")
    def get_task(task: str) -> dict[str, Any]:
        if task not in TASK_SPECS_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知任务: {task}")
        return {**TASK_SPECS_BY_ID[task], "status": mgr.slot_status(task)}

    @app.post("/api/tasks/{task}/load")
    async def load_task(task: str, request: LoadRequest) -> dict[str, Any]:
        if task not in TASK_SPECS_BY_ID:
            raise HTTPException(status_code=404, detail=f"未知任务: {task}")
        try:
            if request.mode == "remote":
                await asyncio.to_thread(mgr.set_remote, task, request.base_url)
                await mgr.check_remote_health(task)
                return mgr.slot_status(task)
            if request.mode == "local":
                return await asyncio.to_thread(
                    mgr.load_local, task, request.config, unload_others=request.unload_others
                )
            raise ServiceError(f"不支持的加载模式: {request.mode!r}")
        except Exception as exc:
            raise _http_error(exc) from exc

    @app.post("/api/tasks/{task}/unload")
    async def unload_task(task: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(mgr.unload, task)
        except Exception as exc:
            raise _http_error(exc) from exc

    @app.post("/api/tasks/unload_all")
    async def unload_all() -> dict[str, Any]:
        return await asyncio.to_thread(mgr.unload_all)

    @app.get("/api/tasks/{task}/voices")
    async def get_voices(task: str) -> dict[str, Any]:
        if task not in TTS_TASKS:
            raise HTTPException(status_code=400, detail=f"{task} 不是 TTS 任务")
        try:
            kind, slot = mgr.route(task)
            if kind == "remote":
                voices = await remote_voices(slot.base_url)
                slot.voices = voices
            else:
                voices = list(slot.voices)
            return {"voices": voices}
        except Exception as exc:
            raise _http_error(exc) from exc

    @app.post("/api/tasks/{task}/voices")
    async def register_voice(
        task: str,
        name: str = Form(...),
        file: UploadFile = File(...),  # noqa: B008
        ref_text: str = Form(""),
        x_vector_only: bool = Form(False),
    ) -> dict[str, Any]:
        if task not in TTS_TASKS:
            raise HTTPException(status_code=400, detail=f"{task} 不是 TTS 任务")
        voice_name = name.strip()
        if not voice_name:
            raise HTTPException(status_code=400, detail="音色名称不能为空")
        raw = file.file.read()
        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="音频文件超过大小限制")
        try:
            kind, slot = mgr.route(task)
            if kind == "remote":
                raise ServiceError("远程服务不支持在 GUI 中注册音色：请在启动远程 TTS 服务时用 --ref-audio / --ref-text 注册默认音色")
            from tinyinfer.server.whisper_http import decode_wav_bytes

            audio, sample_rate = decode_wav_bytes(raw, target_rate=None)

            def _register() -> list[str]:
                with slot.lock:
                    model = slot.model
                    if task == "qwen3_tts":
                        model.register_voice(
                            voice_name,
                            audio,
                            ref_text.strip() or None,
                            sample_rate=sample_rate,
                            x_vector_only_mode=bool(x_vector_only),
                        )
                    else:
                        if not ref_text.strip():
                            raise ValueError("该 TTS 后端注册音色需要填写参考文本（ref_text）")
                        model.register_voice(
                            voice_name, audio, ref_text.strip(), sample_rate=sample_rate
                        )
                    slot.voices = list(model.voices)
                    return list(slot.voices)

            voices = await asyncio.to_thread(_register)
            return {"voices": voices}
        except Exception as exc:
            raise _http_error(exc) from exc

    # ------------------------------------------------------------------ chat
    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> StreamingResponse:
        try:
            kind, slot = mgr.route("chat")
        except Exception as exc:
            raise _http_error(exc) from exc
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        if not messages:
            raise HTTPException(status_code=400, detail="messages 不能为空")
        if kind == "local":
            gen = stream_chat_local(
                slot.model,
                messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                seed=request.seed,
                enable_thinking=request.enable_thinking,
            )
        else:
            gen = stream_chat_remote(
                slot.base_url,
                messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                seed=request.seed,
                enable_thinking=request.enable_thinking,
            )

        async def sse() -> Any:
            try:
                async for event in gen:
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:  # noqa: BLE001
                yield f"data: {json.dumps({'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False)}\n\n"
            finally:
                aclose = getattr(gen, "aclose", None)
                if aclose is not None:
                    await aclose()

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ asr
    @app.post("/api/asr")
    async def asr(
        task: str = Form(...),
        file: UploadFile = File(...),  # noqa: B008
        language: str = Form(""),
        translate: bool = Form(False),
        context: str = Form(""),
        max_new_tokens: int | None = Form(None),
    ) -> dict[str, Any]:
        if task not in ASR_TASKS:
            raise HTTPException(status_code=400, detail=f"不支持的 ASR 任务: {task}")
        raw = file.file.read()
        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="音频文件超过大小限制")
        try:
            kind, slot = mgr.route(task)
            if kind == "local":
                result = await asyncio.to_thread(
                    local_transcribe,
                    task,
                    slot,
                    raw,
                    language=language.strip() or None,
                    translate=translate,
                    context=context,
                    max_new_tokens=max_new_tokens,
                )
            else:
                result = await remote_transcribe(
                    task,
                    slot.base_url,
                    raw,
                    filename=file.filename or "audio.wav",
                    language=language.strip() or None,
                    translate=translate,
                    context=context,
                    max_new_tokens=max_new_tokens,
                )
            return result
        except Exception as exc:
            raise _http_error(exc) from exc

    # ------------------------------------------------------------------ tts
    @app.post("/api/tts")
    async def tts(request: TTSRequest) -> Response:
        if request.task not in TTS_TASKS:
            raise HTTPException(status_code=400, detail=f"不支持的 TTS 任务: {request.task}")
        payload = request.model_dump()
        started = time.perf_counter()
        try:
            kind, slot = mgr.route(request.task)
            if kind == "local":
                wav = await asyncio.to_thread(local_tts, request.task, slot, payload)
            else:
                wav = await remote_tts(request.task, slot.base_url, payload)
        except Exception as exc:
            raise _http_error(exc) from exc
        elapsed = time.perf_counter() - started
        duration = _wav_duration(wav)
        headers = {
            "Content-Disposition": 'inline; filename="speech.wav"',
            "X-Elapsed-Seconds": f"{elapsed:.3f}",
        }
        if duration is not None:
            headers["X-Audio-Duration"] = f"{duration:.3f}"
        return Response(content=wav, media_type="audio/wav", headers=headers)

    # ------------------------------------------------------------------ ocr
    @app.post("/api/ocr")
    async def ocr(
        file: UploadFile = File(...),  # noqa: B008
        task: str = Form("ocr"),
        prompt: str = Form(""),
        max_new_tokens: int = Form(1024),
    ) -> dict[str, Any]:
        raw = file.file.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="图片文件超过大小限制")
        try:
            kind, slot = mgr.route("ocr")
            if kind == "local":
                result = await asyncio.to_thread(
                    local_ocr,
                    slot,
                    raw,
                    task=task,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )
            else:
                result = await remote_ocr(
                    slot.base_url,
                    raw,
                    filename=file.filename or "image.png",
                    task=task,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )
            return result
        except Exception as exc:
            raise _http_error(exc) from exc

    # ------------------------------------------------------------------ image
    @app.post("/api/image")
    async def image(request: ImageRequest) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            kind, slot = mgr.route("image")
            if kind == "local":
                images = await asyncio.to_thread(
                    local_image,
                    slot,
                    prompt=request.prompt,
                    size=request.size,
                    n=request.n,
                    seed=request.seed,
                    steps=request.steps,
                )
            else:
                images = await remote_image(
                    slot.base_url,
                    prompt=request.prompt,
                    size=request.size,
                    n=request.n,
                    seed=request.seed,
                    steps=request.steps,
                )
        except Exception as exc:
            raise _http_error(exc) from exc
        return {"images": images, "elapsed": round(time.perf_counter() - started, 3)}

    # ------------------------------------------------------------------ video
    @app.post("/api/video")
    async def video(request: VideoRequest) -> dict[str, Any]:
        started = time.perf_counter()
        kwargs = dict(
            prompt=request.prompt,
            size=request.size,
            num_frames=request.num_frames,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            negative_prompt=request.negative_prompt,
            image=request.image,
        )
        try:
            kind, slot = mgr.route("video")
            if kind == "local":
                result = await asyncio.to_thread(local_video, slot, **kwargs)
            else:
                result = await remote_video(slot.base_url, **kwargs)
        except Exception as exc:
            raise _http_error(exc) from exc
        return {**result, "elapsed": round(time.perf_counter() - started, 3)}

    # ------------------------------------------------------------------ pi0.5
    @app.post("/api/pi05/infer")
    async def pi05_infer(request: Pi05Request) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            kind, slot = mgr.route("pi05")
            if kind == "local":
                result = await asyncio.to_thread(
                    local_pi05,
                    slot,
                    prompt=request.prompt,
                    state=request.state,
                    main_image=request.main_image,
                    wrist_image=request.wrist_image,
                    seed=request.seed,
                )
            else:
                result = await remote_pi05(
                    slot.base_url,
                    prompt=request.prompt,
                    state=request.state,
                    main_image=request.main_image,
                    wrist_image=request.wrist_image,
                    seed=request.seed,
                )
        except Exception as exc:
            raise _http_error(exc) from exc
        return {**result, "elapsed": round(time.perf_counter() - started, 3)}

    return app


app = create_gui_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer Web GUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
