"""M3 verification: tokenizer/stop filter, engine lifecycle and HTTP endpoints.

Run directly::

    python tests/test_server.py

or with pytest::

    pytest tests/test_server.py -q
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import threading

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers import make_tiny_hf_model

from tinyinfer.config import ServerArgs
from tinyinfer.sampling.sampler import SamplingParams
from tinyinfer.server.engine import Engine, EngineEvent
from tinyinfer.server.http import create_app
from tinyinfer.server.tokenizer import (
    IncrementalDetokenizer,
    StopStringFilter,
    Tokenizer,
)

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}") from None


def _build_tiny_server_checkpoint(tmp_dir: str, vocab_size: int = 248320) -> None:
    """Tiny model weights compatible with the real tokenizer, plus tokenizer files."""
    hf_model = make_tiny_hf_model(vocab_size=vocab_size)
    hf_model.save_pretrained(tmp_dir)
    for name in _TOKENIZER_FILES:
        source = os.path.join(MODEL_PATH, name)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(tmp_dir, name))


def _server_args(tmp_dir: str) -> ServerArgs:
    return ServerArgs(
        model_path=tmp_dir,
        device="cpu",
        dtype="float32",
        max_running_reqs=2,
        max_num_batched_tokens=64,
        max_context_len=64,
        block_size=4,
        kv_cache_mb=1,
    )


def test_tokenizer_and_stop_filter() -> None:
    _require_checkpoint()
    tokenizer = Tokenizer(MODEL_PATH)
    assert tokenizer.eos_token_ids, "tokenizer should expose at least one eos id"

    text = "Hello, 世界! 🌍 tinyinfer"
    token_ids = tokenizer.encode(text)
    assert tokenizer.decode(token_ids) == text

    # Incremental decoding across multi-byte characters must reproduce full text.
    detokenizer = IncrementalDetokenizer(tokenizer)
    pieces = [detokenizer.add_token(token_id) for token_id in token_ids]
    assert "".join(pieces) == text
    assert detokenizer.text == text

    # Chat template produces token ids and renders the assistant prompt.
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}], enable_thinking=False
    )
    assert prompt_ids and all(isinstance(token_id, int) for token_id in prompt_ids)
    rendered = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    assert "Hi" in rendered and "<|im_start|>assistant" in rendered

    # Stop string split across pushes: emit everything before the stop only.
    stop_filter = StopStringFilter(["END", "STOP"])
    stream = "hello END more"
    emitted = ""
    for index in range(1, len(stream) + 1):
        emitted += stop_filter.push(stream[:index])
    assert emitted == "hello "
    assert stop_filter.stopped
    assert stop_filter.push(stream) == ""
    assert stop_filter.finish(stream) == ""

    # No stop hit: hold back suffix, flush the rest at finish.
    pending = StopStringFilter(["XYZ"])
    assert pending.push("abcXY") == "abc"
    assert pending.push("abcXY") == ""
    assert pending.finish("abcXY") == "XY"
    assert pending.finish("abcXY") == ""

    # Multiple stops: earliest occurrence wins; empty stops are ignored.
    multi = StopStringFilter(["", "bc", "de"])
    assert multi.push("abcde") == "a"
    assert multi.stopped
    assert multi.finish("abcde") == ""

    # No stop strings: emit immediately.
    plain = StopStringFilter([])
    assert plain.push("abc") == "abc"
    assert plain.finish("abc") == ""
    print("tokenizer/stop filter ok")


def _wait_events(engine: Engine, prompt_ids, params, timeout: float = 30.0):
    events: list[EngineEvent] = []
    done = threading.Event()

    def notify(event: EngineEvent) -> None:
        events.append(event)
        if event.finished:
            done.set()

    request_id = engine.add_request(prompt_ids, params, notify=notify)
    assert done.wait(timeout), "engine request timed out"
    return request_id, events


def test_engine_generate_and_abort() -> None:
    _require_checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        _build_tiny_server_checkpoint(tmp)
        engine = Engine(_server_args(tmp))
        engine.start()
        try:
            prompt_ids = engine.tokenizer.encode("Hello")
            pool = engine.runner.kv_pool
            total_blocks = pool.num_blocks

            # Greedy generation to max_new_tokens.
            _, events = _wait_events(engine, prompt_ids, SamplingParams(max_new_tokens=4))
            token_ids = [event.token_id for event in events if event.token_id is not None]
            assert len(token_ids) == 4
            assert events[-1].finished and events[-1].finish_reason == "length"
            assert events[-1].error is None
            assert pool.num_available_blocks == total_blocks

            # stop_token_ids ends generation early and excludes the stop token.
            stop_token = token_ids[1]
            expected_prefix = token_ids[: token_ids.index(stop_token) + 1]
            _, events = _wait_events(
                engine,
                prompt_ids,
                SamplingParams(max_new_tokens=4, stop_token_ids=[stop_token]),
            )
            stopped_ids = [event.token_id for event in events if event.token_id is not None]
            assert stopped_ids == expected_prefix
            assert len(stopped_ids) <= 2
            assert events[-1].finished and events[-1].finish_reason == "stop"
            assert pool.num_available_blocks == total_blocks

            # Abort mid-generation releases resources and emits an "abort" event.
            events = []
            got_first = threading.Event()
            finished = threading.Event()

            def notify_abort(event: EngineEvent) -> None:
                events.append(event)
                if event.token_id is not None:
                    got_first.set()
                if event.finished:
                    finished.set()

            request_id = engine.add_request(
                prompt_ids, SamplingParams(max_new_tokens=40), notify=notify_abort
            )
            assert got_first.wait(30), "no token before abort"
            engine.abort(request_id)
            assert finished.wait(30), "abort was not processed"
            assert events[-1].finished and events[-1].finish_reason == "abort"
            assert len([event for event in events if event.token_id is not None]) < 40
            assert pool.num_available_blocks == total_blocks

            # Over-long prompt fails immediately with an error event.
            _, events = _wait_events(engine, [1] * 65, SamplingParams(max_new_tokens=1), timeout=10)
            assert len(events) == 1
            assert events[0].finished and events[0].finish_reason == "error"
            assert events[0].error
        finally:
            engine.stop()
    print("engine generate/abort ok")


def test_http_server() -> None:
    _require_checkpoint()
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        _build_tiny_server_checkpoint(tmp)
        engine = Engine(_server_args(tmp))
        engine.start()
        app = create_app(engine)
        try:
            with TestClient(app) as client:
                assert client.get("/health").json() == {"status": "ok"}
                models = client.get("/v1/models").json()
                assert models["object"] == "list"
                assert models["data"][0]["id"] == engine.model_name

                # ---- /v1/completions (non-stream, greedy, deterministic)
                completion_body = {"prompt": "Hello", "max_tokens": 4, "temperature": 0.0}
                response = client.post("/v1/completions", json=completion_body)
                assert response.status_code == 200, response.text
                data = response.json()
                assert data["object"] == "text_completion"
                assert data["choices"][0]["finish_reason"] == "length"
                completion_text = data["choices"][0]["text"]
                prompt_tokens = len(engine.tokenizer.encode("Hello", add_special_tokens=False))
                assert data["usage"]["prompt_tokens"] == prompt_tokens
                assert data["usage"]["completion_tokens"] == 4
                assert data["usage"]["total_tokens"] == prompt_tokens + 4
                repeat = client.post("/v1/completions", json=completion_body).json()
                assert repeat["choices"][0]["text"] == completion_text

                # ---- /v1/completions streaming equals non-stream
                stream_text = []
                stream_finish = None
                stream_done = False
                with client.stream(
                    "POST", "/v1/completions", json={**completion_body, "stream": True}
                ) as stream_response:
                    assert stream_response.status_code == 200
                    assert "text/event-stream" in stream_response.headers["content-type"]
                    for line in stream_response.iter_lines():
                        if not line:
                            continue
                        assert line.startswith("data: ")
                        payload = line[len("data: ") :]
                        if payload == "[DONE]":
                            stream_done = True
                            continue
                        chunk = json.loads(payload)
                        assert chunk["object"] == "text_completion"
                        choice = chunk["choices"][0]
                        if choice["text"]:
                            stream_text.append(choice["text"])
                        if choice["finish_reason"] is not None:
                            stream_finish = choice["finish_reason"]
                assert stream_done and stream_finish == "length"
                assert "".join(stream_text) == completion_text

                # ---- /v1/chat/completions non-stream
                chat_body = {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                }
                chat_response = client.post("/v1/chat/completions", json=chat_body)
                assert chat_response.status_code == 200, chat_response.text
                chat_data = chat_response.json()
                assert chat_data["object"] == "chat.completion"
                choice = chat_data["choices"][0]
                assert choice["message"]["role"] == "assistant"
                assert choice["finish_reason"] == "length"
                chat_text = choice["message"]["content"]
                assert chat_data["usage"]["completion_tokens"] == 4

                # ---- /v1/chat/completions streaming equals non-stream content
                chat_deltas = []
                chat_finish = None
                chat_done = False
                with client.stream(
                    "POST", "/v1/chat/completions", json={**chat_body, "stream": True}
                ) as stream_response:
                    assert stream_response.status_code == 200
                    for line in stream_response.iter_lines():
                        if not line:
                            continue
                        assert line.startswith("data: ")
                        payload = line[len("data: ") :]
                        if payload == "[DONE]":
                            chat_done = True
                            continue
                        chunk = json.loads(payload)
                        assert chunk["object"] == "chat.completion.chunk"
                        chunk_choice = chunk["choices"][0]
                        delta = chunk_choice["delta"].get("content")
                        if delta:
                            chat_deltas.append(delta)
                        if chunk_choice["finish_reason"] is not None:
                            chat_finish = chunk_choice["finish_reason"]
                assert chat_done and chat_finish == "length"
                assert "".join(chat_deltas) == chat_text

                # ---- stop string truncation (non-stream + stream)
                full_response = client.post(
                    "/v1/chat/completions", json={**chat_body, "max_tokens": 8}
                )
                full_text = full_response.json()["choices"][0]["message"]["content"]
                assert len(full_text) >= 2, f"unexpected tiny-model output: {full_text!r}"
                stop = full_text[1:3] if len(full_text) >= 3 else full_text
                expected = full_text[: full_text.find(stop)]
                stop_body = {**chat_body, "max_tokens": 8, "stop": [stop]}
                stop_response = client.post("/v1/chat/completions", json=stop_body)
                assert stop_response.status_code == 200, stop_response.text
                stop_choice = stop_response.json()["choices"][0]
                assert stop_choice["finish_reason"] == "stop"
                assert stop_choice["message"]["content"] == expected
                stop_deltas = []
                stop_finish = None
                with client.stream(
                    "POST", "/v1/chat/completions", json={**stop_body, "stream": True}
                ) as stream_response:
                    for line in stream_response.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        payload = line[len("data: ") :]
                        if payload == "[DONE]":
                            continue
                        chunk = json.loads(payload)
                        chunk_choice = chunk["choices"][0]
                        delta = chunk_choice["delta"].get("content")
                        if delta:
                            stop_deltas.append(delta)
                        if chunk_choice["finish_reason"] is not None:
                            stop_finish = chunk_choice["finish_reason"]
                assert stop_finish == "stop"
                assert "".join(stop_deltas) == expected

                # ---- validation errors
                bad_params = client.post(
                    "/v1/completions", json={"prompt": "Hello", "temperature": -1.0}
                )
                assert bad_params.status_code == 400
                too_long = client.post(
                    "/v1/completions",
                    json={"prompt": " ".join(["word"] * 100), "max_tokens": 2},
                )
                assert too_long.status_code == 400
        finally:
            engine.stop()
    print("http server ok")


def test_http_server_real() -> None:
    _require_checkpoint()
    import torch
    from fastapi.testclient import TestClient

    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("CUDA not available")
        except ImportError:
            raise RuntimeError("CUDA not available") from None

    args = ServerArgs(
        model_path=MODEL_PATH,
        device="cuda:0",
        dtype="bfloat16",
        max_running_reqs=2,
        max_num_batched_tokens=256,
        max_context_len=256,
        block_size=16,
        kv_cache_mb=256,
    )
    engine = Engine(args)
    engine.start()
    app = create_app(engine)
    client = TestClient(app)
    try:
        with client:
            body = {
                "messages": [
                    {"role": "user", "content": "What is the capital of France? Answer briefly."}
                ],
                "max_tokens": 16,
                "temperature": 0.0,
            }
            response = client.post("/v1/chat/completions", json=body)
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["object"] == "chat.completion"
            choice = data["choices"][0]
            assert choice["message"]["role"] == "assistant"
            content = choice["message"]["content"]
            assert content.strip(), "expected a non-empty answer"
            assert choice["finish_reason"] in ("length", "stop")

            deltas = []
            finish = None
            done = False
            with client.stream(
                "POST", "/v1/chat/completions", json={**body, "stream": True}
            ) as stream_response:
                assert stream_response.status_code == 200
                for line in stream_response.iter_lines():
                    if not line:
                        continue
                    assert line.startswith("data: ")
                    payload = line[len("data: ") :]
                    if payload == "[DONE]":
                        done = True
                        continue
                    chunk = json.loads(payload)
                    chunk_choice = chunk["choices"][0]
                    delta = chunk_choice["delta"].get("content")
                    if delta:
                        deltas.append(delta)
                    if chunk_choice["finish_reason"] is not None:
                        finish = chunk_choice["finish_reason"]
            assert done
            assert "".join(deltas) == content
            assert finish == choice["finish_reason"]

            stop = content[1:4] if len(content) >= 4 else content
            if stop:
                expected = content[: content.find(stop)]
                stop_response = client.post(
                    "/v1/chat/completions", json={**body, "stop": stop}
                )
                assert stop_response.status_code == 200, stop_response.text
                stop_choice = stop_response.json()["choices"][0]
                assert stop_choice["finish_reason"] == "stop"
                assert stop_choice["message"]["content"] == expected
            print(f"real chat answer: {content.strip()!r}")
    finally:
        engine.close()
        # Release the ~9 GB model before later tests run on the same 12 GB GPU.
        client.close()
        del client, app, engine
        gc.collect()
        torch.cuda.empty_cache()
    print("http server real ok")


def main() -> None:
    test_tokenizer_and_stop_filter()
    test_engine_generate_and_abort()
    test_http_server()
    test_http_server_real()
    print("M3 OK")


if __name__ == "__main__":
    main()
