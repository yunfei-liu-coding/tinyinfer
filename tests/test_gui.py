"""Tests for the tinyinfer Web GUI backend (no GPU required)."""
from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gui import backend
from gui.app import create_gui_app
from gui.backend import ModelManager, ServiceError, coerce_config


def _wav_bytes(seconds: float = 0.1, rate: int = 16000) -> bytes:
    frames = int(seconds * rate)
    samples = (np.sin(np.arange(frames) * 0.05) * 1000).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples)
    return buffer.getvalue()


class _FakeTranscriber:
    model_name = "fake-asr"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def transcribe(self, audio, *, sample_rate=16000, **kwargs):
        self.calls.append((tuple(audio.shape), sample_rate, kwargs))
        return {
            "text": "fake text",
            "language": "zh",
            "task": "transcribe",
            "duration": round(audio.size / sample_rate, 3),
            "tokens": [1, 2, 3],
        }


class _FakeTTS:
    model_name = "fake-tts"

    def __init__(self) -> None:
        self.voices = ["default"]
        self.registered: list[tuple] = []
        self.calls: list[dict] = []

    def register_voice(self, name, audio, ref_text=None, *, sample_rate=24000, x_vector_only_mode=False):
        self.voices.append(name)
        self.registered.append((name, tuple(np.asarray(audio).shape), ref_text, sample_rate, x_vector_only_mode))

    def synthesize(self, text, *, voice=None, speed=1.0, seed=None, language=None, non_streaming_mode=None):
        self.calls.append(
            {"text": text, "voice": voice, "speed": speed, "seed": seed, "language": language, "non_streaming_mode": non_streaming_mode}
        )
        return np.zeros(2400, dtype=np.float32), 24000


@pytest.fixture()
def client():
    return TestClient(create_gui_app(ModelManager()))


def test_tasks_and_static(client):
    response = client.get("/api/tasks")
    assert response.status_code == 200
    tasks = response.json()["tasks"]
    assert [task["id"] for task in tasks] == [
        "chat", "whisper", "paraformer", "qwen3_asr", "f5_tts", "cosyvoice2",
        "qwen3_tts", "ocr", "image", "video", "pi05",
    ]
    assert all(task["fields"] for task in tasks)
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}


def test_coerce_config_validation():
    cfg = coerce_config(
        "qwen3_asr",
        {"model_path": " D:/models/Qwen3-ASR-1.7B ", "device": "cuda:1", "dtype": "float16", "quantization": "w8a8"},
    )
    assert cfg["model_path"] == "D:/models/Qwen3-ASR-1.7B"
    assert cfg["device"] == "cuda:1"
    assert cfg["dtype"] == "float16"
    assert cfg["quantization"] == "w8a8"
    assert cfg["max_new_tokens"] == 512
    with pytest.raises(ServiceError):
        coerce_config("qwen3_asr", {"model_path": "  "})
    with pytest.raises(ServiceError):
        coerce_config("qwen3_asr", {"model_path": "x", "dtype": "int4"})
    with pytest.raises(ServiceError):
        coerce_config("nope", {})


def test_local_asr_load_infer_unload(client, monkeypatch):
    created: list[str] = []
    fake = _FakeTranscriber()

    def fake_create(task, cfg):
        created.append(task)
        return fake

    monkeypatch.setattr(backend, "_create_local_model", fake_create)

    response = client.post(
        "/api/tasks/paraformer/load",
        json={"mode": "local", "config": {"model_path": "D:/fake", "device": "cpu"}, "unload_others": True},
    )
    assert response.status_code == 200
    status = response.json()
    assert status["kind"] == "local" and status["loaded"] and status["model_name"] == "fake-asr"
    assert created == ["paraformer"]

    response = client.post(
        "/api/asr",
        data={"task": "paraformer"},
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["text"] == "fake text"
    assert payload["language"] == "zh"
    assert payload["tokens"] == [1, 2, 3]
    assert fake.calls and fake.calls[0][1] == 16000

    # Invalid WAV bytes are rejected with a 400.
    response = client.post("/api/asr", data={"task": "paraformer"}, files={"file": ("bad.wav", b"nope", "audio/wav")})
    assert response.status_code == 400

    response = client.post("/api/tasks/paraformer/unload")
    assert response.status_code == 200 and response.json()["kind"] is None

    # Calling inference on an unloaded slot returns a readable 400.
    response = client.post("/api/asr", data={"task": "paraformer"}, files={"file": ("a.wav", _wav_bytes(), "audio/wav")})
    assert response.status_code == 400
    assert "尚未加载" in response.json()["detail"]


def test_local_tts_and_register_voice(client, monkeypatch):
    fake = _FakeTTS()
    monkeypatch.setattr(backend, "_create_local_model", lambda task, cfg: fake)

    response = client.post(
        "/api/tasks/qwen3_tts/load",
        json={"mode": "local", "config": {"model_path": "D:/fake", "device": "cpu", "language": "Chinese"}},
    )
    assert response.status_code == 200
    assert response.json()["voices"] == ["default"]

    response = client.get("/api/tasks/qwen3_tts/voices")
    assert response.json()["voices"] == ["default"]

    response = client.post(
        "/api/tasks/qwen3_tts/voices",
        data={"name": "clone", "ref_text": "hello", "x_vector_only": "false"},
        files={"file": ("ref.wav", _wav_bytes(0.2, 24000), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["voices"] == ["default", "clone"]
    assert fake.registered and fake.registered[0][0] == "clone" and fake.registered[0][2] == "hello"

    response = client.post(
        "/api/tts",
        json={
            "task": "qwen3_tts",
            "text": "你好",
            "voice": "clone",
            "speed": 1.25,
            "seed": 7,
            "language": "Chinese",
            "non_streaming": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    assert response.headers["X-Audio-Duration"] == "0.100"
    assert fake.calls[-1] == {
        "text": "你好",
        "voice": "clone",
        "speed": 1.25,
        "seed": 7,
        "language": "Chinese",
        "non_streaming_mode": True,
    }

    response = client.post("/api/tts", json={"task": "qwen3_tts", "text": "  "})
    assert response.status_code == 400


def test_load_failure_is_reported(client, monkeypatch):
    def boom(task, cfg):
        raise RuntimeError("no such checkpoint")

    monkeypatch.setattr(backend, "_create_local_model", boom)
    response = client.post(
        "/api/tasks/ocr/load",
        json={"mode": "local", "config": {"model_path": "D:/missing"}},
    )
    assert response.status_code == 400
    assert "no such checkpoint" in response.json()["detail"]
    status = client.get("/api/tasks/ocr").json()["status"]
    assert status["kind"] is None and "no such checkpoint" in status["error"]


def test_remote_mode_config_and_proxy(client, monkeypatch):
    async def healthy(self, task):
        self.slots[task].remote_healthy = True
        self.slots[task].remote_detail = "连接正常"
        return True, "连接正常"

    async def fake_remote_transcribe(task, base_url, raw, **kwargs):
        assert task == "qwen3_asr" and base_url == "http://127.0.0.1:9999"
        return {"text": "remote text", "language": "English", "task": "transcribe", "duration": 1.0, "tokens": None}

    monkeypatch.setattr(ModelManager, "check_remote_health", healthy)
    import gui.app as gui_app

    monkeypatch.setattr(gui_app, "remote_transcribe", fake_remote_transcribe)

    response = client.post("/api/tasks/qwen3_asr/load", json={"mode": "remote", "base_url": "http://127.0.0.1:9999/"})
    assert response.status_code == 200
    status = response.json()
    assert status["kind"] == "remote" and status["base_url"] == "http://127.0.0.1:9999"
    assert status["remote_healthy"] is True

    response = client.post(
        "/api/asr",
        data={"task": "qwen3_asr", "language": "English"},
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "remote text"

    response = client.post("/api/tasks/qwen3_asr/load", json={"mode": "remote", "base_url": "ftp://bad"})
    assert response.status_code == 400


def test_pi05_infer_fake(client, monkeypatch):
    class _FakePolicy:
        model_name = "fake-pi05"

        class config:
            action_horizon = 50
            action_dim = 32

        def infer(self, observation, noise=None):
            assert observation["main_rgb"].shape == (8, 8, 3)
            assert observation["state"].shape == (8,)
            assert noise.shape == (50, 32)
            return {"actions": np.zeros((50, 8), dtype=np.float32), "model_inference_s": 0.1}

    monkeypatch.setattr(backend, "_create_local_model", lambda task, cfg: _FakePolicy())
    response = client.post("/api/tasks/pi05/load", json={"mode": "local", "config": {"model_path": "D:/fake", "device": "cpu"}})
    assert response.status_code == 200

    # 8x8 PNG encoded as a data URL.
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    import base64

    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    response = client.post(
        "/api/pi05/infer",
        json={"prompt": "pick", "state": [0.0] * 8, "main_image": image, "seed": 0},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["actions"]) == 50 and len(payload["actions"][0]) == 8
    assert payload["model_inference_s"] == 0.1

    response = client.post("/api/pi05/infer", json={"prompt": "pick", "state": [0.0] * 3, "main_image": image})
    assert response.status_code == 400


def test_image_steps_local_and_remote(client, monkeypatch):
    import asyncio

    from PIL import Image

    from gui.backend import local_image, remote_image

    spec = backend.TASK_SPECS_BY_ID["image"]
    assert any(field["key"] == "steps" for field in spec["fields"])

    calls: list[dict] = []

    class _FakeImageModel:
        model_name = "fake-image"

        def generate(self, prompt, *, height, width, seed, num_images, steps=None):
            calls.append(
                {"height": height, "width": width, "seed": seed, "num_images": num_images, "steps": steps}
            )
            return [Image.new("RGB", (width, height), (10, 20, 30))]

    monkeypatch.setattr(backend, "_create_local_model", lambda task, cfg: _FakeImageModel())
    response = client.post(
        "/api/tasks/image/load",
        json={"mode": "local", "config": {"model_path": "D:/fake", "device": "cpu"}},
    )
    assert response.status_code == 200, response.text
    response = client.post(
        "/api/image",
        json={"prompt": "cat", "size": "32x32", "n": 1, "seed": 7, "steps": 4},
    )
    assert response.status_code == 200, response.text
    assert calls[-1] == {"height": 32, "width": 32, "seed": 7, "num_images": 1, "steps": 4}
    response = client.post("/api/image", json={"prompt": "cat", "size": "32x32", "n": 1})
    assert response.status_code == 200, response.text
    assert calls[-1]["steps"] is None

    # local_image rejects empty prompts and forwards steps unchanged.
    slot = backend.ModelManager().slots["image"]
    slot.model = _FakeImageModel()
    import gui.backend as backend_module

    assert backend_module.local_image(slot, prompt="cat", size="32x32", n=1, seed=None, steps=3)
    assert calls[-1]["steps"] == 3
    with pytest.raises(ValueError):
        local_image(slot, prompt="  ", size="32x32", n=1, seed=None)

    # Remote proxy only sends steps when it is set.
    sent: list[tuple[str, dict]] = []

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"data": [{"b64_json": "x"}]}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            sent.append((url, json))
            return _FakeResponse()

    monkeypatch.setattr(backend_module.httpx, "AsyncClient", _FakeClient)
    result = asyncio.run(
        remote_image("http://127.0.0.1:8785", prompt="cat", size="32x32", n=1, seed=7, steps=3)
    )
    assert result == ["x"]
    assert sent[-1][0] == "http://127.0.0.1:8785/v1/images/generations"
    assert sent[-1][1]["steps"] == 3 and sent[-1][1]["seed"] == 7
    asyncio.run(remote_image("http://127.0.0.1:8785", prompt="cat", size="32x32", n=1, seed=None))
    assert "steps" not in sent[-1][1]


def test_video_local_and_remote(client, monkeypatch):
    import asyncio
    import base64
    import zipfile

    from PIL import Image

    from gui.backend import local_video, remote_video

    spec = backend.TASK_SPECS_BY_ID["video"]
    keys = {field["key"] for field in spec["fields"]}
    assert {"model_path", "device", "dtype", "quantization", "offload", "steps", "seed"} <= keys

    calls: list[dict] = []

    class _FakeVideoModel:
        model_name = "fake-video"

        def generate(
            self, prompt, *, image=None, height, width, num_frames, seed, steps, guidance_scale, negative_prompt
        ):
            calls.append(
                {
                    "prompt": prompt,
                    "image": image,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "seed": seed,
                    "steps": steps,
                    "guidance_scale": guidance_scale,
                    "negative_prompt": negative_prompt,
                }
            )
            return [Image.new("RGB", (width, height), (index * 30 % 256, 40, 90)) for index in range(num_frames)]

    monkeypatch.setattr(backend, "_create_local_model", lambda task, cfg: _FakeVideoModel())
    response = client.post(
        "/api/tasks/video/load",
        json={"mode": "local", "config": {"model_path": "D:/fake", "device": "cpu"}},
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_name"] == "fake-video"

    response = client.post(
        "/api/video",
        json={
            "prompt": "a cat",
            "size": "64x32",
            "num_frames": 5,
            "seed": 7,
            "steps": 2,
            "guidance_scale": 5.0,
            "negative_prompt": "blurry",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert calls[-1] == {
        "prompt": "a cat",
        "image": None,
        "height": 32,
        "width": 64,
        "num_frames": 5,
        "seed": 7,
        "steps": 2,
        "guidance_scale": 5.0,
        "negative_prompt": "blurry",
    }
    assert payload["num_frames"] == 5 and payload["width"] == 64 and payload["height"] == 32
    assert payload["fps"] == 24 and payload["elapsed"] >= 0

    video = client.get(payload["video_url"])
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"
    assert video.content[4:8] == b"ftyp"
    sheet = client.get(payload["contact_sheet_url"])
    assert sheet.status_code == 200 and sheet.headers["content-type"] == "image/png"
    archive = client.get(payload["frames_zip_url"])
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        assert sorted(zf.namelist()) == [f"frame_{index:03d}.png" for index in range(5)]
        frame = Image.open(io.BytesIO(zf.read("frame_000.png")))
        assert frame.size == (64, 32) and frame.mode == "RGB"

    # I2V: data URL first frame is decoded to PIL and forwarded to generate().
    first_frame = Image.new("RGB", (8, 6), (10, 200, 30))
    buffer = io.BytesIO()
    first_frame.save(buffer, format="PNG")
    image_data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    response = client.post(
        "/api/video",
        json={
            "prompt": "a cat",
            "size": "64x32",
            "num_frames": 5,
            "seed": 7,
            "steps": 2,
            "guidance_scale": 5.0,
            "negative_prompt": "blurry",
            "image": image_data_url,
        },
    )
    assert response.status_code == 200, response.text
    sent_image = calls[-1]["image"]
    assert isinstance(sent_image, Image.Image)
    assert sent_image.size == (8, 6) and sent_image.mode == "RGB"

    # Validation errors are readable 400s.
    assert client.post("/api/video", json={"prompt": "  "}).status_code == 400
    assert client.post("/api/video", json={"prompt": "x", "size": "100x100"}).status_code == 400
    assert client.post("/api/video", json={"prompt": "x", "size": "64x32", "num_frames": 0}).status_code == 400
    assert (
        client.post(
            "/api/video",
            json={"prompt": "x", "size": "64x32", "num_frames": 5, "image": "not-base64!!"},
        ).status_code
        == 400
    )

    # local_video rejects empty prompts directly too.
    slot = backend.ModelManager().slots["video"]
    slot.model = _FakeVideoModel()
    with pytest.raises(ValueError):
        local_video(
            slot, prompt="  ", size="64x32", num_frames=5, seed=None, steps=None,
            guidance_scale=None, negative_prompt=None,
        )

    # Remote proxy: JSON protocol with base64 mp4 + contact sheet.
    mp4_b64 = base64.b64encode(video.content).decode("ascii")
    sheet_b64 = base64.b64encode(sheet.content).decode("ascii")
    sent: list[tuple[str, dict]] = []

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {
                "data": [
                    {
                        "b64_json": mp4_b64,
                        "contact_sheet": sheet_b64,
                        "num_frames": 5,
                        "width": 64,
                        "height": 32,
                        "fps": 24,
                    }
                ]
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            sent.append((url, json))
            return _FakeResponse()

    import gui.backend as backend_module

    monkeypatch.setattr(backend_module.httpx, "AsyncClient", _FakeClient)
    result = asyncio.run(
        remote_video(
            "http://127.0.0.1:8786",
            prompt="a cat",
            size="64x32",
            num_frames=5,
            seed=7,
            steps=2,
            guidance_scale=5.0,
            negative_prompt="blurry",
        )
    )
    assert sent[-1][0] == "http://127.0.0.1:8786/v1/videos/generations"
    assert sent[-1][1]["size"] == "64x32" and sent[-1][1]["response_format"] == "json"
    assert sent[-1][1]["steps"] == 2 and sent[-1][1]["seed"] == 7
    assert sent[-1][1]["guidance_scale"] == 5.0 and sent[-1][1]["negative_prompt"] == "blurry"
    assert "image" not in sent[-1][1]
    assert result["frames_zip_url"] is None
    assert result["num_frames"] == 5 and result["width"] == 64 and result["height"] == 32
    assert client.get(result["video_url"]).status_code == 200
    assert client.get(result["contact_sheet_url"]).status_code == 200

    # Remote I2V forwards the first-frame image.
    asyncio.run(
        remote_video(
            "http://127.0.0.1:8786",
            prompt="a cat",
            size="64x32",
            num_frames=5,
            seed=7,
            steps=2,
            guidance_scale=5.0,
            negative_prompt="blurry",
            image=image_data_url,
        )
    )
    assert sent[-1][1]["image"] == image_data_url
