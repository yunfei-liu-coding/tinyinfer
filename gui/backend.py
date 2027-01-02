"""Model registry, in-process loaders and remote HTTP proxies for the tinyinfer GUI.

Every supported model is a "task" slot.  A slot is either loaded in-process
(``mode="local"``) or bound to an already running OpenAI-compatible tinyinfer
server (``mode="remote"``).  The GUI process never talks to the GPU unless the
user explicitly loads a local model, and at most one local model is kept when
``unload_others`` is requested (12-16 GiB cards cannot hold several models).
"""
from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import torch
from PIL import Image

TTS_TASKS = ("f5_tts", "cosyvoice2", "qwen3_tts")
ASR_TASKS = ("whisper", "paraformer", "qwen3_asr")
CHAT_TASK = "chat"

MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 50 * 1024 * 1024

# Video jobs (mp4 / contact sheet / frame PNGs) are written here and served
# read-only under ``/api/video/jobs``; only the most recent job is kept.
VIDEO_JOB_ROOT = os.path.join(tempfile.gettempdir(), "tinyinfer_gui_video")
VIDEO_FPS = 24


class ServiceError(Exception):
    """Error surfaced to the GUI client as an HTTP error with a readable message."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------------------------------- fields


def _text(key: str, label: str, default: str | None = None, *, optional: bool = False,
          help: str = "", advanced: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "text",
        "default": default,
        "optional": optional,
        "help": help,
        "advanced": advanced,
    }


def _int(key: str, label: str, default: int | None = None, *, optional: bool = False,
         help: str = "", advanced: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "int",
        "default": default,
        "optional": optional,
        "help": help,
        "advanced": advanced,
    }


def _float(key: str, label: str, default: float | None = None, *, optional: bool = False,
           help: str = "", advanced: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "float",
        "default": default,
        "optional": optional,
        "help": help,
        "advanced": advanced,
    }


def _bool(key: str, label: str, default: bool = False, *, help: str = "",
          advanced: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "bool",
        "default": default,
        "help": help,
        "advanced": advanced,
    }


def _select(key: str, label: str, options: list[list[str]], default: str, *,
            help: str = "", advanced: bool = False) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "select",
        "options": options,
        "default": default,
        "help": help,
        "advanced": advanced,
    }


def _common_fields(model_path: str, *, dtype: bool = True, quant: bool = True,
                   served: bool = True, advanced_from: str | None = None) -> list[dict[str, Any]]:
    fields = [
        _text("model_path", "模型路径", model_path, help="本地 checkpoint 目录"),
        _text("device", "设备", "cuda:0", help="如 cuda:0 / cuda:1 / cpu"),
    ]
    if dtype:
        fields.append(
            _select(
                "dtype",
                "精度",
                [["bfloat16", "bfloat16"], ["float16", "float16"], ["float32", "float32"]],
                "bfloat16",
            )
        )
    if quant:
        fields.append(
            _select(
                "quantization",
                "量化",
                [["", "无（按 checkpoint）"], ["w8a8", "W8A8 int8（加载时量化）"], ["fp8", "FP8 E4M3（加载时量化）"]],
                "",
            )
        )
    if served:
        fields.append(_text("served_model_name", "服务模型名", None, optional=True, help="留空取目录名"))
    if advanced_from:
        seen = False
        for item in fields:
            if item["key"] == advanced_from:
                seen = True
            if seen:
                item["advanced"] = True
    return fields


def _chat_fields() -> list[dict[str, Any]]:
    return _common_fields("D:/models/Qwen3.5-4B") + [
        _int("max_context_len", "最大上下文", 32768, advanced=True),
        _int("kv_cache_mb", "KV cache (MiB)", 1024, advanced=True),
        _int("max_running_reqs", "并发请求数", 8, advanced=True),
        _int("max_num_batched_tokens", "批处理 token 上限", 8192, advanced=True),
        _int("block_size", "分页块大小", 16, advanced=True),
        _bool("cuda_graph", "CUDA Graph decode", True, advanced=True),
        _bool("enable_prefix_caching", "前缀缓存", True, advanced=True),
        _int("prefix_cache_state_interval", "前缀缓存 state 间隔", 256, advanced=True),
        _int("prefix_cache_max_states", "前缀缓存 state 上限", 4, advanced=True),
        _select(
            "prefix_cache_state_dtype",
            "前缀缓存 state 精度",
            [["int8", "int8"], ["bfloat16", "bfloat16"], ["float32", "float32"]],
            "int8",
            advanced=True,
        ),
    ]


def _video_fields() -> list[dict[str, Any]]:
    return _common_fields("D:/models/Wan2.2-TI2V-5B-tinyinfer-w8a8") + [
        _bool("offload", "阶段换入/换出（省显存）", True, advanced=True),
        _int("steps", "默认去噪步数", None, optional=True, advanced=True, help="留空用模型默认（50）"),
        _int("seed", "默认 seed", None, optional=True, advanced=True),
    ]


def _tts_ref_fields() -> list[dict[str, Any]]:
    return [
        _text("ref_audio", "默认音色参考音频", None, optional=True, help="WAV 路径（可选，加载后也可在页面注册音色）"),
        _text("ref_text", "默认音色参考文本", None, optional=True, help="参考音频对应文字（可选）"),
    ]


def _build_task_specs() -> list[dict[str, Any]]:
    qwen3_languages = [
        "Chinese", "English", "Cantonese", "Arabic", "German", "French", "Spanish",
        "Portuguese", "Indonesian", "Italian", "Korean", "Russian", "Thai", "Vietnamese",
        "Japanese", "Turkish", "Hindi", "Malay", "Dutch", "Swedish", "Danish", "Finnish",
        "Polish", "Czech", "Filipino", "Persian", "Greek", "Romanian", "Hungarian",
        "Macedonian",
    ]
    return [
        {
            "id": "chat",
            "name": "文本对话",
            "category": "chat",
            "description": "Qwen3.5 / Qwen4 等文本模型，OpenAI 兼容 chat（SSE 流式）",
            "remote_url": "http://127.0.0.1:8000",
            "remote_health": "/health",
            "fields": _chat_fields(),
            "capabilities": {},
        },
        {
            "id": "whisper",
            "name": "Whisper 语音转写",
            "category": "asr",
            "description": "Whisper-large-v3，多语言转写与翻译",
            "remote_url": "http://127.0.0.1:8781",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/whisper-large-v3"),
            "capabilities": {
                "language": True,
                "translate": True,
                "context": False,
                "max_new_tokens": False,
                "language_codes": ["zh", "en", "ja", "ko", "fr", "de", "es", "ru", "yue"],
            },
        },
        {
            "id": "paraformer",
            "name": "Paraformer 中文识别",
            "category": "asr",
            "description": "Paraformer-large，非自回归 CIF 中文识别",
            "remote_url": "http://127.0.0.1:8783",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/paraformer-large-tinyinfer")
            + [_float("max_chunk_seconds", "长音频切分阈值 (s)", 20.0, advanced=True)],
            "capabilities": {"language": False, "translate": False, "context": False, "max_new_tokens": False},
        },
        {
            "id": "qwen3_asr",
            "name": "Qwen3-ASR 多语言识别",
            "category": "asr",
            "description": "Qwen3-ASR-1.7B，31 种语言自动/强制识别与上下文提示",
            "remote_url": "http://127.0.0.1:8785",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/Qwen3-ASR-1.7B")
            + [
                _int("max_new_tokens", "最大生成 token", 512, advanced=True),
                _float("max_chunk_seconds", "长音频切分阈值 (s)", 1200.0, advanced=True),
            ],
            "capabilities": {
                "language": True,
                "translate": False,
                "context": True,
                "max_new_tokens": True,
                "languages": qwen3_languages,
            },
        },
        {
            "id": "f5_tts",
            "name": "F5-TTS",
            "category": "tts",
            "description": "F5-TTS Base，非自回归流匹配 + Vocos 声码器",
            "remote_url": "http://127.0.0.1:8784",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/F5-TTS-tinyinfer")
            + _tts_ref_fields()
            + [_int("steps", "流匹配步数", None, optional=True, advanced=True)],
            "capabilities": {
                "voice_register": True,
                "language": False,
                "non_streaming": False,
                "steps": True,
            },
        },
        {
            "id": "cosyvoice2",
            "name": "CosyVoice2",
            "category": "tts",
            "description": "CosyVoice2-0.5B，Qwen2.5 LM + flow matching + HiFTNet",
            "remote_url": "http://127.0.0.1:8784",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/CosyVoice2-tinyinfer")
            + _tts_ref_fields()
            + [_int("n_timesteps", "flow 步数", None, optional=True, advanced=True)],
            "capabilities": {
                "voice_register": True,
                "language": False,
                "non_streaming": False,
                "steps": False,
            },
        },
        {
            "id": "qwen3_tts",
            "name": "Qwen3-TTS",
            "category": "tts",
            "description": "Qwen3-TTS-12Hz-1.7B-Base，ICL / x-vector-only 声音克隆",
            "remote_url": "http://127.0.0.1:8784",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/Qwen3-TTS-12Hz-1.7B-Base")
            + [
                _text("language", "默认语种", "Auto", help="Auto / Chinese / English ..."),
                *_tts_ref_fields(),
                _bool("x_vector_only_mode", "默认音色仅用 x-vector", False),
                _bool("non_streaming_mode", "非流式对齐模式", False),
                _int("max_new_tokens", "最大生成 token", 2048, advanced=True),
            ],
            "capabilities": {
                "voice_register": True,
                "language": True,
                "non_streaming": True,
                "steps": False,
                "languages": [
                    "Auto", "Chinese", "English", "Japanese", "Korean", "German", "French",
                    "Spanish", "Italian", "Portuguese", "Russian",
                ],
            },
        },
        {
            "id": "ocr",
            "name": "PaddleOCR-VL",
            "category": "ocr",
            "description": "PaddleOCR-VL 元素识别（文本 / 表格 / 公式 / 图表）",
            "remote_url": "http://127.0.0.1:8782",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/PaddleOCR-VL"),
            "capabilities": {},
        },
        {
            "id": "image",
            "name": "图像生成",
            "category": "image",
            "description": "Qwen-Image-2.1-Turbo / Z-Image-Turbo 文生图（按 config.json 的 model_type 自动选择）",
            "remote_url": "http://127.0.0.1:8785",
            "remote_health": "/health",
            "fields": _common_fields("D:/models/Z-Image-Turbo-tinyinfer-w8a8")
            + [
                _bool("offload", "阶段换入/换出（省显存）", True, advanced=True),
                _bool("use_kv_cache", "文本前缀 KV cache（仅 Qwen-Image）", True, advanced=True),
                _int("steps", "默认去噪步数", None, optional=True, advanced=True, help="留空用模型默认（Z-Image 默认 8）"),
                _int("seed", "默认 seed", None, optional=True, advanced=True),
            ],
            "capabilities": {},
        },
        {
            "id": "video",
            "name": "视频生成",
            "category": "video",
            "description": "Wan2.2-TI2V-5B 文生 / 首帧图生视频（W8A8 UMT5 + W8A8 DiT + bf16 VAE，MP4 24fps）",
            "remote_url": "http://127.0.0.1:8786",
            "remote_health": "/health",
            "fields": _video_fields(),
            "capabilities": {},
        },
        {
            "id": "pi05",
            "name": "pi0.5 VLA",
            "category": "vla",
            "description": "pi0.5 策略（RUABench ruabench.pi05.v1 协议）",
            "remote_url": "http://127.0.0.1:8780",
            "remote_health": "/metadata",
            "fields": [
                _text("model_path", "模型路径", "D:/work2027/models/pi05-rbench-panda", help="转换后的 pi05 目录"),
                _text("device", "设备", "cuda:0"),
                _select(
                    "dtype",
                    "精度",
                    [["bfloat16", "bfloat16"], ["float16", "float16"], ["float32", "float32"]],
                    "bfloat16",
                ),
                _int("num_steps", "流匹配步数", None, optional=True, help="留空用默认 10"),
            ],
            "capabilities": {},
        },
    ]


TASK_SPECS: list[dict[str, Any]] = _build_task_specs()
TASK_SPECS_BY_ID: dict[str, dict[str, Any]] = {spec["id"]: spec for spec in TASK_SPECS}


def coerce_config(task: str, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate/coerce a raw config dict against the task's field schema."""
    spec = TASK_SPECS_BY_ID.get(task)
    if spec is None:
        raise ServiceError(f"未知任务: {task}", 404)
    raw = raw or {}
    cfg: dict[str, Any] = {}
    for item in spec["fields"]:
        key = item["key"]
        value = raw.get(key, item.get("default"))
        kind = item["type"]
        if kind == "bool":
            if isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            cfg[key] = bool(value)
        elif kind == "int":
            if value is None or (isinstance(value, str) and not value.strip()):
                cfg[key] = None if item.get("optional") else item.get("default")
            else:
                try:
                    cfg[key] = int(value)
                except (TypeError, ValueError) as exc:
                    raise ServiceError(f"字段 {key} 需要整数，收到 {value!r}") from exc
        elif kind == "float":
            if value is None or (isinstance(value, str) and not value.strip()):
                cfg[key] = None if item.get("optional") else item.get("default")
            else:
                try:
                    cfg[key] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ServiceError(f"字段 {key} 需要数字，收到 {value!r}") from exc
        elif kind == "select":
            value = "" if value is None else str(value)
            allowed = [option[0] for option in item["options"]]
            if value not in allowed:
                raise ServiceError(f"字段 {key} 取值无效: {value!r}（可选: {', '.join(allowed)}）")
            cfg[key] = value
        else:
            if value is None:
                cfg[key] = None
            else:
                value = str(value).strip()
                cfg[key] = value or None
            if not item.get("optional") and cfg[key] is None:
                raise ServiceError(f"字段 {key}（{item['label']}）不能为空")
    if "model_path" in cfg and cfg["model_path"] is None:
        raise ServiceError("模型路径（model_path）不能为空")
    return cfg


# --------------------------------------------------------------------------- manager


@dataclass
class Slot:
    task: str
    mode: str = "local"  # "local" | "remote"
    base_url: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    model: Any = None
    model_name: str = ""
    loaded: bool = False
    voices: list[str] = field(default_factory=list)
    error: str | None = None
    load_seconds: float | None = None
    remote_healthy: bool | None = None
    remote_detail: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if name not in mapping:
        raise ServiceError(f"不支持的 dtype: {name!r}")
    return mapping[name]


def _empty_cuda_cache() -> None:
    """Return unused cached blocks (e.g. pre-quantization bf16 weights) to the driver."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 - best-effort cleanup
        pass


def _create_local_model(task: str, cfg: dict[str, Any]) -> Any:
    model_path = cfg["model_path"]
    device = cfg.get("device") or "cuda:0"
    quant = cfg.get("quantization") or None
    dtype = _dtype_from_name(cfg.get("dtype") or "bfloat16")
    served = cfg.get("served_model_name") or None

    if task == "chat":
        from tinyinfer.config import ServerArgs
        from tinyinfer.server.engine import Engine

        args = ServerArgs(
            model_path=model_path,
            device=device,
            dtype=cfg.get("dtype") or "bfloat16",
            quantization=quant,
            served_model_name=served,
            max_context_len=int(cfg.get("max_context_len") or 32768),
            kv_cache_mb=int(cfg.get("kv_cache_mb") or 1024),
            max_running_reqs=int(cfg.get("max_running_reqs") or 8),
            max_num_batched_tokens=int(cfg.get("max_num_batched_tokens") or 8192),
            block_size=int(cfg.get("block_size") or 16),
            cuda_graph=bool(cfg.get("cuda_graph", True)),
            enable_prefix_caching=bool(cfg.get("enable_prefix_caching", True)),
            prefix_cache_state_interval=int(cfg.get("prefix_cache_state_interval") or 256),
            prefix_cache_max_states=int(cfg.get("prefix_cache_max_states") or 4),
            prefix_cache_state_dtype=cfg.get("prefix_cache_state_dtype") or "int8",
        )
        engine = Engine(args)
        engine.start()
        return engine

    if task == "whisper":
        from tinyinfer.audio.whisper_transcriber import WhisperTranscriber

        return WhisperTranscriber(
            model_path, device=device, dtype=dtype, quantization=quant, served_model_name=served
        )
    if task == "paraformer":
        from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

        extra: dict[str, Any] = {}
        if cfg.get("max_chunk_seconds") is not None:
            extra["max_chunk_seconds"] = float(cfg["max_chunk_seconds"])
        return ParaformerTranscriber(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            **extra,
        )
    if task == "qwen3_asr":
        from tinyinfer.audio.qwen3_asr_transcriber import Qwen3ASRTranscriber

        return Qwen3ASRTranscriber(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            max_new_tokens=int(cfg.get("max_new_tokens") or 512),
            max_chunk_seconds=float(cfg.get("max_chunk_seconds") or 1200.0),
        )
    if task == "f5_tts":
        from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer

        return F5TTSSynthesizer(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            steps=cfg.get("steps"),
            ref_audio=cfg.get("ref_audio") or None,
            ref_text=cfg.get("ref_text") or None,
        )
    if task == "cosyvoice2":
        from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer

        return CosyVoice2Synthesizer(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            n_timesteps=cfg.get("n_timesteps"),
            ref_audio=cfg.get("ref_audio") or None,
            ref_text=cfg.get("ref_text") or None,
        )
    if task == "qwen3_tts":
        from tinyinfer.audio.qwen3_tts_synthesizer import Qwen3TTSSynthesizer

        return Qwen3TTSSynthesizer(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            language=cfg.get("language") or "Auto",
            ref_audio=cfg.get("ref_audio") or None,
            ref_text=cfg.get("ref_text") or None,
            x_vector_only_mode=bool(cfg.get("x_vector_only_mode", False)),
            non_streaming_mode=bool(cfg.get("non_streaming_mode", False)),
            max_new_tokens=int(cfg.get("max_new_tokens") or 2048),
        )
    if task == "ocr":
        from tinyinfer.ocr.paddleocr_vl import PaddleOCRVLRecognizer

        return PaddleOCRVLRecognizer(
            model_path, device=device, dtype=dtype, quantization=quant, served_model_name=served
        )
    if task == "image":
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            model_type = json.load(f).get("model_type", "qwen_image21")
        if model_type == "z_image":
            from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

            return ZImageSynthesizer(
                model_path,
                device=device,
                dtype=dtype,
                quantization=quant,
                served_model_name=served,
                seed=cfg.get("seed"),
                num_inference_steps=cfg.get("steps"),
                offload=bool(cfg.get("offload", True)),
            )
        from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

        return QwenImageSynthesizer(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            seed=cfg.get("seed"),
            use_kv_cache=bool(cfg.get("use_kv_cache", True)),
            offload=bool(cfg.get("offload", True)),
        )
    if task == "video":
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            model_type = json.load(f).get("model_type", "wan2_2")
        if model_type != "wan2_2":
            raise ServiceError(f"不支持的视频模型 model_type: {model_type!r}")
        from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

        return Wan22Synthesizer(
            model_path,
            device=device,
            dtype=dtype,
            quantization=quant,
            served_model_name=served,
            seed=cfg.get("seed"),
            num_inference_steps=cfg.get("steps"),
            offload=bool(cfg.get("offload", True)),
        )
    if task == "pi05":
        from tinyinfer.vla.pi05_policy import Pi05Policy

        return Pi05Policy(
            model_path, device=device, dtype=dtype, num_steps=cfg.get("num_steps")
        )
    raise ServiceError(f"未知任务: {task}", 404)


class ModelManager:
    """Owns all task slots: local loaded models, remote endpoints and status."""

    def __init__(self) -> None:
        self.slots: dict[str, Slot] = {spec["id"]: Slot(spec["id"]) for spec in TASK_SPECS}
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------------ status
    def slot_status(self, task: str) -> dict[str, Any]:
        slot = self.slots[task]
        if slot.mode == "remote" and slot.base_url:
            kind = "remote"
        elif slot.mode == "local" and slot.loaded and slot.model is not None:
            kind = "local"
        else:
            kind = None
        return {
            "task": task,
            "mode": slot.mode,
            "kind": kind,
            "base_url": slot.base_url,
            "config": slot.config,
            "loaded": slot.loaded,
            "model_name": slot.model_name,
            "voices": list(slot.voices),
            "error": slot.error,
            "load_seconds": slot.load_seconds,
            "remote_healthy": slot.remote_healthy,
            "remote_detail": slot.remote_detail,
        }

    def status_all(self) -> dict[str, dict[str, Any]]:
        return {task: self.slot_status(task) for task in self.slots}

    # ------------------------------------------------------------------ lifecycle
    def _drop_model(self, slot: Slot) -> None:
        model = slot.model
        slot.model = None
        slot.loaded = False
        slot.model_name = ""
        slot.voices = []
        slot.load_seconds = None
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                    pass
            del model
        gc.collect()
        _empty_cuda_cache()

    def _unload_locked(self, task: str) -> None:
        slot = self.slots[task]
        self._drop_model(slot)
        slot.error = None

    def unload(self, task: str) -> dict[str, Any]:
        if task not in self.slots:
            raise ServiceError(f"未知任务: {task}", 404)
        with self._load_lock:
            slot = self.slots[task]
            self._unload_locked(task)
            slot.mode = "local"
            slot.base_url = ""
            slot.config = {}
            slot.remote_healthy = None
            slot.remote_detail = None
            return self.slot_status(task)

    def unload_all(self) -> dict[str, dict[str, Any]]:
        for task in self.slots:
            self.unload(task)
        return self.status_all()

    def load_local(self, task: str, raw_config: dict[str, Any] | None, *, unload_others: bool = False) -> dict[str, Any]:
        if task not in self.slots:
            raise ServiceError(f"未知任务: {task}", 404)
        cfg = coerce_config(task, raw_config)
        with self._load_lock:
            if unload_others:
                for other in self.slots:
                    if other != task:
                        slot = self.slots[other]
                        self._unload_locked(other)
                        if slot.mode == "remote":
                            slot.mode = "local"
                            slot.base_url = ""
                            slot.config = {}
                            slot.remote_healthy = None
                            slot.remote_detail = None
            slot = self.slots[task]
            self._unload_locked(task)
            slot.mode = "local"
            slot.base_url = ""
            slot.config = cfg
            slot.remote_healthy = None
            slot.remote_detail = None
            started = time.time()
            try:
                model = _create_local_model(task, cfg)
            except Exception as exc:
                slot.error = f"{type(exc).__name__}: {exc}"
                slot.model = None
                slot.loaded = False
                _empty_cuda_cache()
                raise ServiceError(f"加载失败: {slot.error}", 400) from exc
            slot.model = model
            slot.loaded = True
            slot.error = None
            slot.load_seconds = round(time.time() - started, 2)
            _empty_cuda_cache()
            slot.model_name = (
                getattr(model, "model_name", None)
                or cfg.get("served_model_name")
                or os.path.basename(os.path.normpath(cfg["model_path"]))
                or task
            )
            slot.voices = list(getattr(model, "voices", [])) if task in TTS_TASKS else []
            return self.slot_status(task)

    def set_remote(self, task: str, base_url: str) -> dict[str, Any]:
        if task not in self.slots:
            raise ServiceError(f"未知任务: {task}", 404)
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise ServiceError("远程服务地址不能为空")
        if not url.startswith(("http://", "https://")):
            raise ServiceError(f"远程服务地址需要以 http:// 或 https:// 开头: {url!r}")
        with self._load_lock:
            slot = self.slots[task]
            self._unload_locked(task)
            slot.mode = "remote"
            slot.base_url = url
            slot.config = {}
            slot.remote_healthy = None
            slot.remote_detail = None
            return self.slot_status(task)

    async def check_remote_health(self, task: str) -> tuple[bool, str]:
        spec = TASK_SPECS_BY_ID[task]
        slot = self.slots[task]
        if not slot.base_url:
            return False, "未配置远程地址"
        path = spec.get("remote_health", "/health")
        url = f"{slot.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(url)
            if resp.status_code == 200:
                slot.remote_healthy = True
                slot.remote_detail = "连接正常"
                return True, "连接正常"
            detail = f"HTTP {resp.status_code}: {_response_detail(resp)}"
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
        slot.remote_healthy = False
        slot.remote_detail = detail
        return False, detail

    # ------------------------------------------------------------------ routing
    def route(self, task: str) -> tuple[str, Slot]:
        if task not in self.slots:
            raise ServiceError(f"未知任务: {task}", 404)
        slot = self.slots[task]
        if slot.mode == "remote" and slot.base_url:
            return "remote", slot
        if slot.mode == "local" and slot.loaded and slot.model is not None:
            return "local", slot
        name = TASK_SPECS_BY_ID[task]["name"]
        raise ServiceError(f"「{name}」尚未加载：请先在页面顶部加载本地模型或连接远程服务")


# --------------------------------------------------------------------------- helpers


def _response_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            if "detail" in data:
                return str(data["detail"])
            if "error" in data:
                return str(data["error"])
            return json.dumps(data, ensure_ascii=False)[:500]
    except Exception:  # noqa: BLE001, S110 - non-JSON error body falls back to text
        pass
    return resp.text[:500]


def _error_detail_bytes(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:  # noqa: BLE001, S110 - non-JSON error body falls back to text
        pass
    return text[:500]


def _raise_for_remote(resp: httpx.Response) -> None:
    if resp.status_code >= 400:
        status = resp.status_code if resp.status_code in (400, 404, 413, 422) else 502
        raise ServiceError(f"远程服务返回 HTTP {resp.status_code}: {_response_detail(resp)}", status)


def _decode_image_b64(value: str | None) -> np.ndarray | None:
    if not value:
        return None
    text = value.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    try:
        raw = base64.b64decode(text)
    except Exception as exc:
        raise ValueError(f"图片 base64 解码失败: {exc}") from exc
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"无法解析图片: {exc}") from exc


def _encode_png_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _wav_duration(wav_bytes: bytes) -> float | None:
    import wave

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            rate = wav.getframerate()
            return round(wav.getnframes() / rate, 3) if rate else None
    except Exception:  # noqa: BLE001 - malformed WAV header just has no duration
        return None


# --------------------------------------------------------------------------- local inference


def local_transcribe(
    task: str,
    slot: Slot,
    raw: bytes,
    *,
    language: str | None = None,
    translate: bool = False,
    context: str = "",
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    from tinyinfer.server.whisper_http import decode_wav_bytes

    audio, sample_rate = decode_wav_bytes(raw)
    with slot.lock:
        model = slot.model
        if task == "whisper":
            result = model.transcribe(
                audio,
                sample_rate=sample_rate,
                language=(language or None),
                task="translate" if translate else "transcribe",
            )
        elif task == "paraformer":
            result = model.transcribe(audio, sample_rate=sample_rate)
        elif task == "qwen3_asr":
            kwargs: dict[str, Any] = {}
            if max_new_tokens:
                kwargs["max_new_tokens"] = int(max_new_tokens)
            result = model.transcribe(
                audio,
                sample_rate=sample_rate,
                language=(language or None),
                context=context or "",
                **kwargs,
            )
        else:
            raise ServiceError(f"不支持的 ASR 任务: {task}")
    tokens = result.get("tokens")
    return {
        "text": result.get("text", ""),
        "language": result.get("language"),
        "task": result.get("task", "transcribe"),
        "duration": result.get("duration"),
        "tokens": tokens if isinstance(tokens, list) else None,
    }


def local_tts(task: str, slot: Slot, payload: dict[str, Any]) -> bytes:
    from tinyinfer.server.tts_http import encode_wav

    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("合成文本不能为空")
    voice = payload.get("voice") or None
    speed = float(payload.get("speed", 1.0))
    if speed <= 0:
        raise ValueError("语速必须大于 0")
    seed = payload.get("seed")
    with slot.lock:
        model = slot.model
        if task == "f5_tts":
            steps = payload.get("steps")
            audio, sample_rate = model.synthesize(
                text,
                voice=voice,
                speed=speed,
                seed=seed,
                steps=int(steps) if steps not in (None, "") else None,
            )
        elif task == "cosyvoice2":
            audio, sample_rate = model.synthesize(text, voice=voice, speed=speed, seed=seed)
        elif task == "qwen3_tts":
            non_streaming = payload.get("non_streaming")
            audio, sample_rate = model.synthesize(
                text,
                voice=voice,
                speed=speed,
                seed=seed,
                language=(payload.get("language") or None),
                non_streaming_mode=non_streaming if isinstance(non_streaming, bool) else None,
            )
        else:
            raise ServiceError(f"不支持的 TTS 任务: {task}")
    return encode_wav(audio, sample_rate)


def local_ocr(slot: Slot, raw: bytes, *, task: str, prompt: str, max_new_tokens: int) -> dict[str, Any]:
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"无法解析图片: {exc}") from exc
    with slot.lock:
        result = slot.model.recognize(
            image,
            task=task or "ocr",
            prompt=prompt or None,
            max_new_tokens=int(max_new_tokens or 1024),
        )
    return {
        "text": result.get("text", ""),
        "task": result.get("task", task),
        "prompt": result.get("prompt"),
    }


def local_image(
    slot: Slot, *, prompt: str, size: str, n: int, seed: int | None, steps: int | None = None
) -> list[str]:
    from tinyinfer.server.image_http import parse_size

    if not prompt.strip():
        raise ValueError("提示词不能为空")
    if not 1 <= int(n) <= 4:
        raise ValueError("n 需要在 1-4 之间")
    height, width = parse_size(size)
    with slot.lock:
        images = slot.model.generate(
            prompt,
            height=height,
            width=width,
            seed=seed,
            num_images=int(n),
            steps=steps,
        )
    return [_encode_png_b64(image) for image in images]


def _reset_video_job_root() -> str:
    """Drop previous video jobs and create a fresh job directory."""
    os.makedirs(VIDEO_JOB_ROOT, exist_ok=True)
    for name in os.listdir(VIDEO_JOB_ROOT):
        path = os.path.join(VIDEO_JOB_ROOT, name)
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError:
            pass
    job_id = uuid.uuid4().hex[:12]
    os.makedirs(os.path.join(VIDEO_JOB_ROOT, job_id), exist_ok=True)
    return job_id


def _video_job_payload(
    job_id: str, *, num_frames: int, width: int, height: int, has_zip: bool
) -> dict[str, Any]:
    base = f"/api/video/jobs/{job_id}"
    return {
        "job_id": job_id,
        "num_frames": num_frames,
        "width": width,
        "height": height,
        "fps": VIDEO_FPS,
        "video_url": f"{base}/preview.mp4",
        "contact_sheet_url": f"{base}/contact_sheet.png",
        "frames_zip_url": f"{base}/frames.zip" if has_zip else None,
    }


def local_video(
    slot: Slot,
    *,
    prompt: str,
    size: str,
    num_frames: int,
    seed: int | None,
    steps: int | None,
    guidance_scale: float | None,
    negative_prompt: str | None,
    image: str | None = None,
) -> dict[str, Any]:
    from tinyinfer.server.image_http import parse_size
    from tinyinfer.server.video_http import build_contact_sheet, decode_image_b64, encode_mp4

    if not prompt.strip():
        raise ValueError("提示词不能为空")
    if int(num_frames) < 1:
        raise ValueError("帧数需要 >= 1")
    height, width = parse_size(size)
    first_frame = decode_image_b64(image) if image else None
    with slot.lock:
        frames = slot.model.generate(
            prompt,
            image=first_frame,
            height=height,
            width=width,
            num_frames=int(num_frames),
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
        )
    if not frames:
        raise ValueError("模型没有返回任何帧")
    job_id = _reset_video_job_root()
    job_dir = os.path.join(VIDEO_JOB_ROOT, job_id)
    frame_width, frame_height = frames[0].size
    frame_names = []
    for index, frame in enumerate(frames):
        name = f"frame_{index:03d}.png"
        frame.save(os.path.join(job_dir, name), format="PNG", compress_level=1)
        frame_names.append(name)
    build_contact_sheet(frames).save(os.path.join(job_dir, "contact_sheet.png"))
    with open(os.path.join(job_dir, "preview.mp4"), "wb") as f:
        f.write(encode_mp4(frames, fps=VIDEO_FPS))
    with zipfile.ZipFile(os.path.join(job_dir, "frames.zip"), "w", zipfile.ZIP_STORED) as archive:
        for name in frame_names:
            archive.write(os.path.join(job_dir, name), name)
    return _video_job_payload(
        job_id, num_frames=len(frames), width=frame_width, height=frame_height, has_zip=True
    )


def local_pi05(
    slot: Slot,
    *,
    prompt: str,
    state: list[float],
    main_image: str,
    wrist_image: str | None,
    seed: int | None,
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("prompt 不能为空")
    main_rgb = _decode_image_b64(main_image)
    if main_rgb is None:
        raise ValueError("需要提供 main 相机图像")
    wrist_rgb = _decode_image_b64(wrist_image)
    state_array = np.asarray(state, dtype=np.float32)
    if state_array.shape != (8,) or not np.isfinite(state_array).all():
        raise ValueError("state 需要 8 个有限数值")
    with slot.lock:
        policy = slot.model
        rng = np.random.default_rng(0 if seed is None else int(seed))
        noise = rng.standard_normal(
            (policy.config.action_horizon, policy.config.action_dim)
        ).astype(np.float32)
        result = policy.infer(
            {
                "main_rgb": main_rgb,
                "wrist_rgb": wrist_rgb,
                "state": state_array,
                "prompt": prompt,
            },
            noise=noise,
        )
    return {
        "actions": result["actions"].tolist(),
        "model_inference_s": float(result.get("model_inference_s", 0.0)),
    }


# --------------------------------------------------------------------------- remote inference


async def remote_transcribe(
    task: str,
    base_url: str,
    raw: bytes,
    *,
    filename: str,
    language: str | None = None,
    translate: bool = False,
    context: str = "",
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    data: dict[str, str] = {"response_format": "verbose_json"}
    if language:
        data["language"] = language
    if task == "whisper" and translate:
        data["task"] = "translate"
    if task == "qwen3_asr":
        if context:
            data["context"] = context
        if max_new_tokens:
            data["max_new_tokens"] = str(max_new_tokens)
    files = {"file": (filename or "audio.wav", raw, "audio/wav")}
    try:
        async with httpx.AsyncClient(timeout=1200.0) as client:
            resp = await client.post(f"{base_url}/v1/audio/transcriptions", data=data, files=files)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    payload = resp.json()
    return {
        "text": payload.get("text", ""),
        "language": payload.get("language"),
        "task": payload.get("task", "translate" if translate else "transcribe"),
        "duration": payload.get("duration"),
        "tokens": None,
    }


async def remote_tts(task: str, base_url: str, payload: dict[str, Any]) -> bytes:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("合成文本不能为空")
    body = {
        "input": text,
        "voice": payload.get("voice") or None,
        "response_format": "wav",
        "speed": float(payload.get("speed", 1.0)),
        "seed": payload.get("seed"),
    }
    try:
        async with httpx.AsyncClient(timeout=900.0) as client:
            resp = await client.post(f"{base_url}/v1/audio/speech", json=body)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    return resp.content


async def remote_voices(base_url: str) -> list[str]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{base_url}/v1/audio/voices")
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    data = resp.json().get("data", [])
    return [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]


async def remote_ocr(
    base_url: str,
    raw: bytes,
    *,
    filename: str,
    task: str,
    prompt: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    data: dict[str, str] = {
        "task": task or "ocr",
        "max_new_tokens": str(int(max_new_tokens or 1024)),
        "response_format": "json",
    }
    if prompt:
        data["prompt"] = prompt
    files = {"file": (filename or "image.png", raw, "application/octet-stream")}
    try:
        async with httpx.AsyncClient(timeout=900.0) as client:
            resp = await client.post(f"{base_url}/v1/ocr", data=data, files=files)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    payload = resp.json()
    return {
        "text": payload.get("text", ""),
        "task": payload.get("task", task),
        "prompt": payload.get("prompt"),
    }


async def remote_image(
    base_url: str,
    *,
    prompt: str,
    size: str,
    n: int,
    seed: int | None,
    steps: int | None = None,
) -> list[str]:
    if not prompt.strip():
        raise ValueError("提示词不能为空")
    body = {
        "prompt": prompt,
        "n": int(n),
        "size": size,
        "response_format": "b64_json",
        "seed": seed,
    }
    if steps is not None:
        body["steps"] = int(steps)
    try:
        async with httpx.AsyncClient(timeout=900.0) as client:
            resp = await client.post(f"{base_url}/v1/images/generations", json=body)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    payload = resp.json()
    return [item["b64_json"] for item in payload.get("data", []) if item.get("b64_json")]


async def remote_video(
    base_url: str,
    *,
    prompt: str,
    size: str,
    num_frames: int,
    seed: int | None,
    steps: int | None,
    guidance_scale: float | None,
    negative_prompt: str | None,
    image: str | None = None,
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("提示词不能为空")
    if int(num_frames) < 1:
        raise ValueError("帧数需要 >= 1")
    body: dict[str, Any] = {
        "prompt": prompt,
        "size": size,
        "num_frames": int(num_frames),
        "response_format": "json",
        "seed": seed,
    }
    if steps is not None:
        body["steps"] = int(steps)
    if guidance_scale is not None:
        body["guidance_scale"] = float(guidance_scale)
    if negative_prompt:
        body["negative_prompt"] = negative_prompt
    if image:
        body["image"] = image
    try:
        async with httpx.AsyncClient(timeout=3600.0) as client:
            resp = await client.post(f"{base_url}/v1/videos/generations", json=body)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    items = resp.json().get("data") or []
    item = items[0] if items else {}
    if not item.get("b64_json"):
        raise ServiceError("远程服务没有返回视频数据", 502)
    job_id = _reset_video_job_root()
    job_dir = os.path.join(VIDEO_JOB_ROOT, job_id)
    with open(os.path.join(job_dir, "preview.mp4"), "wb") as f:
        f.write(base64.b64decode(item["b64_json"]))
    if item.get("contact_sheet"):
        with open(os.path.join(job_dir, "contact_sheet.png"), "wb") as f:
            f.write(base64.b64decode(item["contact_sheet"]))
    return _video_job_payload(
        job_id,
        num_frames=int(item.get("num_frames") or num_frames),
        width=int(item.get("width") or 0),
        height=int(item.get("height") or 0),
        has_zip=False,
    )


async def remote_pi05(
    base_url: str,
    *,
    prompt: str,
    state: list[float],
    main_image: str,
    wrist_image: str | None,
    seed: int | None,
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("prompt 不能为空")
    if len(state) != 8:
        raise ValueError("state 需要 8 个数值")
    if not main_image:
        raise ValueError("需要提供 main 相机图像")
    main_b64 = main_image.split(",", 1)[1] if main_image.startswith("data:") and "," in main_image else main_image
    payload: dict[str, Any] = {
        "env_id": "gui",
        "episode_id": "gui",
        "request_id": int(seed or 0),
        "prompt": prompt,
        "state": [float(v) for v in state],
        "main_rgb": {"encoding": "png", "data": main_b64},
    }
    if wrist_image:
        wrist_b64 = wrist_image.split(",", 1)[1] if wrist_image.startswith("data:") and "," in wrist_image else wrist_image
        payload["wrist_rgb"] = {"encoding": "png", "data": wrist_b64}
    try:
        async with httpx.AsyncClient(timeout=900.0) as client:
            resp = await client.post(f"{base_url}/infer", json=payload)
    except httpx.HTTPError as exc:
        raise ServiceError(f"连接远程服务失败: {type(exc).__name__}: {exc}", 502) from exc
    _raise_for_remote(resp)
    data = resp.json()
    return {
        "actions": data.get("actions", []),
        "model_inference_s": float(data.get("model_inference_s", 0.0)),
    }


# --------------------------------------------------------------------------- chat streaming


async def stream_chat_local(
    engine: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int | None,
    enable_thinking: bool,
) -> AsyncIterator[dict[str, Any]]:
    from tinyinfer.sampling.sampler import SamplingParams
    from tinyinfer.server.http import _run_generation

    try:
        params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_tokens,
            seed=seed,
        )
    except ValueError as exc:
        yield {"error": str(exc)}
        return
    try:
        prompt_ids = engine.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except Exception as exc:  # noqa: BLE001
        yield {"error": f"chat template 失败: {type(exc).__name__}: {exc}"}
        return
    if not prompt_ids:
        yield {"error": "prompt 为空"}
        return
    if len(prompt_ids) > engine.scheduler.max_context_len:
        yield {
            "error": f"prompt 长度 {len(prompt_ids)} 超过 max_context_len "
            f"{engine.scheduler.max_context_len}"
        }
        return

    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def on_delta(delta: str) -> None:
        await queue.put(("delta", delta))

    async def runner() -> None:
        try:
            result = await _run_generation(engine, prompt_ids, params, [], on_delta)
            await queue.put(("done", result))
        except BaseException as exc:  # noqa: BLE001
            await queue.put(("error", exc))

    task = asyncio.create_task(runner())
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "delta":
                yield {"delta": payload}
            elif kind == "done":
                yield {
                    "done": True,
                    "finish_reason": payload.finish_reason,
                    "completion_tokens": payload.completion_tokens,
                    "prompt_tokens": len(prompt_ids),
                }
                break
            else:
                yield {"error": f"{type(payload).__name__}: {payload}"}
                break
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def stream_chat_remote(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int | None,
    enable_thinking: bool,
) -> AsyncIterator[dict[str, Any]]:
    body: dict[str, Any] = {
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k is not None and top_k >= 0:
        body["top_k"] = top_k
    timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=None)
    try:
        async with (
            httpx.AsyncClient(timeout=timeout) as client,
            client.stream("POST", f"{base_url}/v1/chat/completions", json=body) as resp,
        ):
            if resp.status_code >= 400:
                raw = await resp.aread()
                yield {"error": f"远程服务返回 HTTP {resp.status_code}: {_error_detail_bytes(raw)}"}
                return
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    yield {"done": True, "finish_reason": "stop", "completion_tokens": None}
                    return
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield {"delta": delta}
                if choice.get("finish_reason"):
                    yield {
                        "done": True,
                        "finish_reason": choice.get("finish_reason"),
                        "completion_tokens": (obj.get("usage") or {}).get("completion_tokens"),
                    }
                    return
            yield {"done": True, "finish_reason": "stop", "completion_tokens": None}
    except httpx.HTTPError as exc:
        yield {"error": f"连接远程服务失败: {type(exc).__name__}: {exc}"}


def system_info() -> dict[str, Any]:
    """Lightweight GPU/system summary for the GUI sidebar."""
    info: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "devices": []}
    if not info["cuda"]:
        return info
    try:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            info["devices"].append(
                {
                    "index": index,
                    "name": props.name,
                    "total_gb": round(total / 2**30, 1),
                    "free_gb": round(free / 2**30, 1),
                }
            )
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info
