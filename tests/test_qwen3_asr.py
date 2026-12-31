"""Qwen3-ASR verification: audio encoder, token counter, output parsing and real checkpoint.

Run directly::

    python tests/test_qwen3_asr.py

or with pytest::

    pytest tests/test_qwen3_asr.py -q

Tests that need the real ``Qwen3-ASR-1.7B`` checkpoint are skipped when it is
not present under ``TINYINFER_QWEN3_ASR_MODEL_PATH`` (default
``D:\\models\\Qwen3-ASR-1.7B``).
"""
from __future__ import annotations

import io
import os
import sys
import wave

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.audio.qwen3_asr_transcriber import (
    Qwen3ASRTranscriber,
    _get_feat_extract_output_lengths,
    detect_and_fix_repetitions,
    parse_asr_output,
)
from tinyinfer.models.qwen3 import KVCache, Qwen3Config, Qwen3Model
from tinyinfer.models.qwen3_asr import (
    Qwen3ASRAudioConfig,
    Qwen3ASRAudioEncoder,
)

QWEN3_ASR_MODEL_PATH = os.environ.get(
    "TINYINFER_QWEN3_ASR_MODEL_PATH", r"D:\models\Qwen3-ASR-1.7B"
)
REF_WAV = os.environ.get("TINYINFER_F5_REF_WAV", r"D:\models\F5-TTS-refs\basic_ref_zh.wav")


def _require_checkpoint() -> None:
    required = ("config.json", "model.safetensors.index.json", "tokenizer_config.json")
    ok = all(os.path.isfile(os.path.join(QWEN3_ASR_MODEL_PATH, name)) for name in required)
    has_weights = any(
        name.startswith("model-") and name.endswith(".safetensors")
        for name in os.listdir(QWEN3_ASR_MODEL_PATH)
    ) if os.path.isdir(QWEN3_ASR_MODEL_PATH) else False
    if not (ok and has_weights):
        pytest.skip(f"Qwen3-ASR checkpoint not found: {QWEN3_ASR_MODEL_PATH}")


def _device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
        return data / 32768.0, w.getframerate()


# ------------------------------------------------------------------ unit tests
def test_audio_token_lengths() -> None:
    assert _get_feat_extract_output_lengths(1) == 1
    assert _get_feat_extract_output_lengths(50) == 7
    assert _get_feat_extract_output_lengths(99) == 13
    assert _get_feat_extract_output_lengths(100) == 13
    assert _get_feat_extract_output_lengths(150) == 20
    assert _get_feat_extract_output_lengths(200) == 26
    assert _get_feat_extract_output_lengths(3000) == 390


def test_parse_asr_output() -> None:
    assert parse_asr_output("language English<asr_text>Hello world.") == (
        "English",
        "Hello world.",
    )
    assert parse_asr_output("language Chinese<asr_text>你好。") == ("Chinese", "你好。")
    assert parse_asr_output("language None<asr_text>你好") == ("", "你好")
    assert parse_asr_output("just text") == ("", "just text")
    assert parse_asr_output("你好", user_language="Chinese") == ("Chinese", "你好")
    assert parse_asr_output("", user_language="English") == ("", "")
    # Pathological repeats collapse.
    assert detect_and_fix_repetitions("a" * 25) == "a"
    assert detect_and_fix_repetitions("ab" * 25) == "ab"
    assert detect_and_fix_repetitions("hello") == "hello"


def _reference_audio_encoder(encoder: Qwen3ASRAudioEncoder, mel: torch.Tensor) -> torch.Tensor:
    """Straightforward torch reference for the tiny audio encoder."""
    cfg = encoder.config
    mel_len = mel.shape[-1]
    chunk_len = cfg.n_window * 2
    num_chunks = (mel_len + chunk_len - 1) // chunk_len
    chunk_lengths = [chunk_len] * num_chunks
    rem = mel_len % chunk_len
    if rem:
        chunk_lengths[-1] = rem
    max_chunk = max(chunk_lengths)
    total = num_chunks * max_chunk
    padded = F.pad(mel, (0, total - mel_len)) if total > mel_len else mel
    chunks = padded.reshape(cfg.num_mel_bins, num_chunks, max_chunk).permute(1, 0, 2).unsqueeze(1)
    x = F.gelu(F.conv2d(chunks, encoder.conv2d1.weight, encoder.conv2d1.bias, stride=2, padding=1))
    x = F.gelu(F.conv2d(x, encoder.conv2d2.weight, encoder.conv2d2.bias, stride=2, padding=1))
    x = F.gelu(F.conv2d(x, encoder.conv2d3.weight, encoder.conv2d3.bias, stride=2, padding=1))
    b, c, f, t = x.shape
    x = F.linear(x.permute(0, 3, 1, 2).reshape(b, t, c * f), encoder.conv_out.weight)
    x = x + encoder.positional_embedding.positional_embedding[:t].unsqueeze(0).to(x.dtype)

    post_lengths = []
    for length in chunk_lengths:
        n = length
        for _ in range(3):
            n = (n - 1) // 2 + 1 if n > 0 else 0
        post_lengths.append(n)
    hidden = torch.cat([x[i, :n] for i, n in enumerate(post_lengths)], dim=0)
    total_valid = hidden.shape[0]
    window = max(post_lengths) * (cfg.n_window_infer // (cfg.n_window * 2))
    windows = [window] * (total_valid // window)
    if total_valid % window:
        windows.append(total_valid % window)
    heads = cfg.encoder_attention_heads
    head_dim = cfg.d_model // heads
    scale = head_dim**-0.5

    for layer in encoder.layers:
        normed = F.layer_norm(
            hidden,
            (cfg.d_model,),
            layer.self_attn_layer_norm.weight,
            layer.self_attn_layer_norm.bias,
            1e-5,
        )
        q = F.linear(normed, layer.self_attn.q_proj.weight, layer.self_attn.q_proj.bias)
        k = F.linear(normed, layer.self_attn.k_proj.weight, layer.self_attn.k_proj.bias)
        v = F.linear(normed, layer.self_attn.v_proj.weight, layer.self_attn.v_proj.bias)
        q = q.reshape(total_valid, heads, head_dim)
        k = k.reshape(total_valid, heads, head_dim)
        v = v.reshape(total_valid, heads, head_dim)
        outs = []
        offset = 0
        for length in windows:
            qs = q[offset : offset + length].transpose(0, 1)
            ks = k[offset : offset + length].transpose(0, 1)
            vs = v[offset : offset + length].transpose(0, 1)
            probs = torch.softmax(torch.matmul(qs, ks.transpose(1, 2)) * scale, dim=-1)
            outs.append(torch.matmul(probs, vs).transpose(0, 1))
            offset += length
        attn = torch.cat(outs, dim=0).reshape(total_valid, cfg.d_model)
        attn = F.linear(attn, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
        hidden = hidden + attn
        normed = F.layer_norm(
            hidden, (cfg.d_model,), layer.final_layer_norm.weight, layer.final_layer_norm.bias, 1e-5
        )
        fc = F.gelu(F.linear(normed, layer.fc1.weight, layer.fc1.bias))
        hidden = hidden + F.linear(fc, layer.fc2.weight, layer.fc2.bias)

    hidden = F.layer_norm(hidden, (cfg.d_model,), encoder.ln_post.weight, encoder.ln_post.bias, 1e-5)
    hidden = F.gelu(F.linear(hidden, encoder.proj1.weight, encoder.proj1.bias))
    return F.linear(hidden, encoder.proj2.weight, encoder.proj2.bias)


def test_audio_encoder_tiny_matches_torch_reference() -> None:
    torch.manual_seed(0)
    cfg = Qwen3ASRAudioConfig(
        d_model=256,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=512,
        downsample_hidden_size=16,
        num_mel_bins=8,
        n_window=50,
        n_window_infer=800,
        output_dim=64,
        max_source_positions=64,
    )
    encoder = Qwen3ASRAudioEncoder(cfg, dtype=torch.float32).eval()
    # Small random weights keep the reference numerically stable.
    with torch.no_grad():
        for p in encoder.parameters():
            p.normal_(0.0, 0.05)
    for mel_len, expected_tokens in ((130, 17), (300, 39), (50, 7)):
        mel = torch.randn(cfg.num_mel_bins, mel_len)
        with torch.no_grad():
            ours = encoder(mel)
            ref = _reference_audio_encoder(encoder, mel)
        assert ours.shape == (expected_tokens, cfg.output_dim)
        torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)


def test_qwen3_decoder_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )
    model = Qwen3Model(cfg, dtype=torch.float32).eval()
    x = torch.randn(7, cfg.hidden_size)
    with torch.no_grad():
        full = model(x, None)
        cache = KVCache(cfg.num_hidden_layers)
        parts = [model(x[:3], cache), model(x[3:5], cache), model(x[5:], cache)]
    torch.testing.assert_close(torch.cat(parts, dim=0), full, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- real model
def test_qwen3_asr_real_transcribe_and_server() -> None:
    _require_checkpoint()
    if not os.path.isfile(REF_WAV):
        pytest.skip(f"reference wav not found: {REF_WAV}")
    device, dtype = _device_and_dtype()
    transcriber = Qwen3ASRTranscriber(QWEN3_ASR_MODEL_PATH, device=device, dtype=dtype)
    audio, sample_rate = _read_wav(REF_WAV)

    result = transcriber.transcribe(audio, sample_rate=sample_rate)
    assert result["task"] == "transcribe"
    assert result["language"] == "Chinese"
    assert "太乙真人" in result["text"]
    assert result["duration"] == pytest.approx(len(audio) / sample_rate, rel=1e-6)

    forced = transcriber.transcribe(audio, sample_rate=sample_rate, language="Chinese")
    assert forced["language"] == "Chinese"
    assert "太乙真人" in forced["text"]

    from fastapi.testclient import TestClient

    from tinyinfer.server.asr_http import create_asr_app

    app = create_asr_app(transcriber)
    client = TestClient(app)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", buffer.getvalue(), "audio/wav")},
        data={"response_format": "json"},
    )
    assert response.status_code == 200, response.text
    assert "太乙真人" in response.json()["text"]
    assert client.get("/v1/models").json()["data"][0]["id"] == transcriber.model_name
