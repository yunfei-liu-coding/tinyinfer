"""OpenAI-compatible FastAPI HTTP server (completions + chat completions, SSE streaming)."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..sampling.sampler import SamplingParams
from .engine import Engine, EngineEvent
from .tokenizer import StopStringFilter

_SSE_HEADERS = {"Cache-Control": "no-cache", "Connection": "keep-alive"}
_DEFAULT_MAX_TOKENS = 128


class GenerationError(Exception):
    """Raised when the engine finishes a request with an error."""


class ChatMessage(BaseModel):
    role: str
    content: str


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None
    ignore_eos: bool = False


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None
    ignore_eos: bool = False
    chat_template_kwargs: dict[str, Any] | None = None


@dataclass
class _GenerationResult:
    text: str
    finish_reason: str
    completion_tokens: int


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _run_generation(
    engine: Engine,
    prompt_ids: Sequence[int],
    params: SamplingParams,
    stop_strings: Sequence[str],
    on_delta: Callable[[str], Awaitable[None] | None] | None = None,
) -> _GenerationResult:
    """Run one request through the engine, applying token-level and string stops."""
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[EngineEvent] = asyncio.Queue()

    def notify(event: EngineEvent) -> None:
        try:
            loop.call_soon_threadsafe(events.put_nowait, event)
        except RuntimeError:
            # The event loop is already closed (client gone or server shutting down).
            pass

    request_id = engine.add_request(prompt_ids, params, notify=notify)
    detokenizer = engine.tokenizer.new_detokenizer()
    stop_filter = StopStringFilter(stop_strings)
    pieces: list[str] = []
    completion_tokens = 0
    finish_reason: str | None = None

    async def emit(delta: str) -> None:
        if not delta:
            return
        pieces.append(delta)
        if on_delta is not None:
            result = on_delta(delta)
            if asyncio.iscoroutine(result):
                await result

    try:
        while True:
            event = await events.get()
            # A token that ends generation with "stop" (eos / stop_token_ids) is
            # not part of the textual output.
            is_stop_token = event.finished and event.finish_reason == "stop" and event.error is None
            if event.token_id is not None and not is_stop_token:
                completion_tokens += 1
                detokenizer.add_token(event.token_id)
                await emit(stop_filter.push(detokenizer.text))
                if stop_filter.stopped:
                    finish_reason = "stop"
                    engine.abort(request_id)
                    break
            if event.finished:
                if event.finish_reason == "error":
                    raise GenerationError(event.error or "generation failed")
                if stop_filter.stopped:
                    finish_reason = "stop"
                else:
                    final_text = detokenizer.text
                    await emit(stop_filter.push(final_text))
                    if stop_filter.stopped:
                        finish_reason = "stop"
                    else:
                        await emit(stop_filter.finish(final_text))
                        finish_reason = event.finish_reason or "stop"
                break
    except BaseException:
        engine.abort(request_id)
        raise
    return _GenerationResult("".join(pieces), finish_reason or "stop", completion_tokens)


async def _stream_generation(
    engine: Engine,
    prompt_ids: Sequence[int],
    params: SamplingParams,
    stop_strings: Sequence[str],
    make_chunk: Callable[[str], dict[str, Any]],
    make_final: Callable[[str], dict[str, Any]],
    prefix_chunks: Sequence[dict[str, Any]] = (),
) -> AsyncIterator[str]:
    """Bridge the generation coroutine to an SSE byte stream."""
    queue: asyncio.Queue[object] = asyncio.Queue()

    async def on_delta(delta: str) -> None:
        await queue.put(delta)

    async def runner() -> None:
        try:
            result = await _run_generation(engine, prompt_ids, params, stop_strings, on_delta)
            await queue.put(result)
        except BaseException as exc:  # noqa: BLE001 - propagate to the stream consumer
            await queue.put(exc)

    task = asyncio.create_task(runner())
    try:
        for payload in prefix_chunks:
            yield _sse(payload)
        while True:
            item = await queue.get()
            if isinstance(item, str):
                yield _sse(make_chunk(item))
            elif isinstance(item, _GenerationResult):
                yield _sse(make_final(item.finish_reason))
                yield "data: [DONE]\n\n"
                break
            else:
                raise item
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="tinyinfer")
    model_name = engine.model_name

    def build_sampling_params(request: CompletionRequest | ChatCompletionRequest) -> SamplingParams:
        max_new_tokens = getattr(request, "max_completion_tokens", None)
        if max_new_tokens is None:
            max_new_tokens = request.max_tokens
        if max_new_tokens is None:
            max_new_tokens = _DEFAULT_MAX_TOKENS
        try:
            return SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                max_new_tokens=max_new_tokens,
                ignore_eos=request.ignore_eos,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def build_stop_strings(stop: str | list[str] | None) -> list[str]:
        if stop is None:
            return []
        if isinstance(stop, str):
            return [stop] if stop else []
        return [item for item in stop if item]

    def validate_prompt(prompt_ids: Sequence[int]) -> None:
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        if len(prompt_ids) > engine.scheduler.max_context_len:
            raise HTTPException(
                status_code=400,
                detail=f"prompt length {len(prompt_ids)} exceeds max_context_len {engine.scheduler.max_context_len}",
            )
        if len(prompt_ids) > engine.scheduler.max_num_batched_tokens:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"prompt length {len(prompt_ids)} exceeds "
                    f"max_num_batched_tokens {engine.scheduler.max_num_batched_tokens}"
                ),
            )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "tinyinfer"}],
        }

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest) -> Any:
        prompt_ids = engine.tokenizer.encode(request.prompt, add_special_tokens=False)
        validate_prompt(prompt_ids)
        params = build_sampling_params(request)
        stops = build_stop_strings(request.stop)
        completion_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not request.stream:
            try:
                result = await _run_generation(engine, prompt_ids, params, stops)
            except GenerationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "text": result.text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": len(prompt_ids) + result.completion_tokens,
                },
            }

        def make_chunk(delta: str) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"text": delta, "index": 0, "logprobs": None, "finish_reason": None}],
            }

        def make_final(finish_reason: str) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}],
            }

        return StreamingResponse(
            _stream_generation(engine, prompt_ids, params, stops, make_chunk, make_final),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        template_kwargs: dict[str, Any] = {"enable_thinking": False}
        if request.chat_template_kwargs:
            template_kwargs.update(request.chat_template_kwargs)
        messages = [{"role": message.role, "content": message.content} for message in request.messages]
        prompt_ids = engine.tokenizer.apply_chat_template(messages, add_generation_prompt=True, **template_kwargs)
        validate_prompt(prompt_ids)
        params = build_sampling_params(request)
        stops = build_stop_strings(request.stop)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not request.stream:
            try:
                result = await _run_generation(engine, prompt_ids, params, stops)
            except GenerationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.text},
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": len(prompt_ids) + result.completion_tokens,
                },
            }

        def make_chunk(delta: str) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            }

        def make_final(finish_reason: str) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }

        role_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        return StreamingResponse(
            _stream_generation(
                engine,
                prompt_ids,
                params,
                stops,
                make_chunk,
                make_final,
                prefix_chunks=[role_chunk],
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    return app
