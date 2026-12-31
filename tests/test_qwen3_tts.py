"""Qwen3-TTS verification: sampler, 12Hz tokenizer decoder, speaker encoder and real synthesis.

Run directly::

    python tests/test_qwen3_tts.py

or with pytest::

    pytest tests/test_qwen3_tts.py -q

Tests that need the real ``Qwen3-TTS-12Hz-1.7B-Base`` checkpoint are skipped
when it is not present under ``TINYINFER_QWEN3_TTS_MODEL_PATH`` (default
``D:\\models\\Qwen3-TTS-12Hz-1.7B-Base``).
"""
from __future__ import annotations

import gc
import os
import sys

import numpy as np
import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.audio.qwen3_tts_synthesizer import Qwen3TTSSynthesizer, _sample_token
from tinyinfer.models.qwen3_tts import (
    Qwen3TTSSpeakerEncoder,
    Qwen3TTSSpeakerEncoderConfig,
    speaker_mel_spectrogram,
)
from tinyinfer.models.qwen3_tts_tokenizer import (
    Qwen3TTSTokenizerDecoder,
    Qwen3TTSTokenizerDecoderConfig,
    encode_audio_codes,
    load_mimi_encoder,
    load_qwen3_tts_tokenizer_decoder,
)
from tinyinfer.models.s3tokenizer import slaney_mel_fb

QWEN3_TTS_MODEL_PATH = os.environ.get(
    "TINYINFER_QWEN3_TTS_MODEL_PATH", r"D:\models\Qwen3-TTS-12Hz-1.7B-Base"
)
QWEN3_ASR_MODEL_PATH = os.environ.get(
    "TINYINFER_QWEN3_ASR_MODEL_PATH", r"D:\models\Qwen3-ASR-1.7B"
)
REF_WAV = os.environ.get("TINYINFER_F5_REF_WAV", r"D:\models\F5-TTS-refs\basic_ref_zh.wav")
REF_TEXT = os.environ.get(
    "TINYINFER_QWEN3_TTS_REF_TEXT", "对，这就是我万人敬仰的太乙真人。"
)


def _require_tts_checkpoint() -> None:
    required = (
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "speech_tokenizer/config.json",
        "speech_tokenizer/model.safetensors",
    )
    if not all(os.path.isfile(os.path.join(QWEN3_TTS_MODEL_PATH, n)) for n in required):
        pytest.skip(f"Qwen3-TTS checkpoint not found: {QWEN3_TTS_MODEL_PATH}")


def _device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


# ------------------------------------------------------------------ unit tests
def test_sampler_controls() -> None:
    logits = torch.tensor([0.0, 5.0, 4.0, -1.0])
    assert _sample_token(logits, do_sample=False, temperature=1.0, top_k=0, top_p=1.0) == 1
    # Repetition penalty pushes the repeated top token below the runner-up.
    penalized = _sample_token(
        logits,
        do_sample=False,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=2.0,
        generated=[1],
    )
    assert penalized == 2
    # EOS / suppress filters.
    assert (
        _sample_token(
            logits, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, force_suppress_eos=1
        )
        == 2
    )
    assert (
        _sample_token(logits, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, suppress=[1])
        == 2
    )
    # top_k=1 and top_p truncation are deterministic.
    peaked = torch.tensor([0.0, 0.1, 10.0])
    assert _sample_token(peaked, do_sample=True, temperature=1.0, top_k=1, top_p=1.0) == 2
    assert _sample_token(peaked, do_sample=True, temperature=1.0, top_k=0, top_p=0.5) == 2
    # Seeded sampling is reproducible.
    torch.manual_seed(123)
    first = _sample_token(logits, do_sample=True, temperature=0.9, top_k=2, top_p=1.0)
    torch.manual_seed(123)
    second = _sample_token(logits, do_sample=True, temperature=0.9, top_k=2, top_p=1.0)
    assert first == second


def test_tokenizer_decoder_tiny_shapes() -> None:
    cfg = Qwen3TTSTokenizerDecoderConfig(
        latent_dim=32,
        codebook_dim=16,
        codebook_size=16,
        decoder_dim=32,
        hidden_size=32,
        intermediate_size=64,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        num_quantizers=3,
        num_semantic_quantizers=1,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        sliding_window=4,
        upsample_rates=(2, 2),
        upsampling_ratios=(2,),
    )
    decoder = Qwen3TTSTokenizerDecoder(cfg, dtype=torch.float32).eval()
    assert decoder.total_upsample == 8
    codes = torch.randint(0, cfg.codebook_size, (1, cfg.num_quantizers, 5))
    with torch.no_grad():
        wav = decoder(codes)
        chunked = decoder.chunked_decode(
            torch.randint(0, cfg.codebook_size, (1, cfg.num_quantizers, 7)),
            chunk_size=4,
            left_context_size=2,
        )
    assert wav.shape == (1, 1, 5 * decoder.total_upsample)
    assert torch.isfinite(wav).all()
    assert wav.abs().max() <= 1.0
    assert chunked.shape == (1, 1, 7 * decoder.total_upsample)


def test_speaker_encoder_tiny_shapes() -> None:
    cfg = Qwen3TTSSpeakerEncoderConfig(
        mel_dim=16,
        enc_dim=32,
        enc_channels=(16, 16, 16, 16, 48),
        enc_kernel_sizes=(5, 3, 3, 3, 1),
        enc_dilations=(1, 2, 3, 4, 1),
        enc_attention_channels=8,
        enc_res2net_scale=2,
        enc_se_channels=8,
    )
    encoder = Qwen3TTSSpeakerEncoder(cfg, dtype=torch.float32).eval()
    x = torch.randn(1, 20, cfg.mel_dim)
    with torch.no_grad():
        out = encoder(x)
    assert out.shape == (1, cfg.enc_dim)
    assert torch.isfinite(out).all()


def test_speaker_mel_spectrogram() -> None:
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    wave = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    fb = slaney_mel_fb(sr, 1024, 128, 0.0, 12000.0)
    assert fb.shape == (128, 513)
    mel = speaker_mel_spectrogram(wave, fb)
    # 24000 samples -> 384 reflect pad each side -> 93 STFT frames (hop 256).
    assert mel.shape == (1, 93, 128)
    assert torch.isfinite(mel).all()


# ---------------------------------------------------------------- real model
def test_real_tokenizer_decoder_and_encoder() -> None:
    _require_tts_checkpoint()
    tok_dir = os.path.join(QWEN3_TTS_MODEL_PATH, "speech_tokenizer")
    device, dtype = _device_and_dtype()
    decoder, tok_cfg = load_qwen3_tts_tokenizer_decoder(tok_dir, dtype=dtype, device=device)
    assert tok_cfg.output_sample_rate == 24000
    torch.manual_seed(0)
    codes = torch.randint(0, 2048, (1, 16, 4), device=device)
    with torch.no_grad():
        wav = decoder(codes)
    assert wav.shape == (1, 1, 4 * 1920)
    assert torch.isfinite(wav).all()
    assert wav.abs().max() <= 1.0
    if torch.device(device).type == "cuda":
        with torch.no_grad():
            chunked = decoder.chunked_decode(torch.randint(0, 2048, (1, 16, 305), device=device))
        assert chunked.shape == (1, 1, 305 * 1920)

    mimi = load_mimi_encoder(tok_dir, dtype=dtype, device=device)
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    wave = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    ref_codes = encode_audio_codes(mimi, torch.from_numpy(wave))
    assert ref_codes.shape == (13, 16)
    assert ref_codes.dtype == torch.long
    assert int(ref_codes.min()) >= 0 and int(ref_codes.max()) < 2048


def test_real_synthesizer_and_server() -> None:
    _require_tts_checkpoint()
    if not os.path.isfile(REF_WAV):
        pytest.skip(f"reference wav not found: {REF_WAV}")
    device, dtype = _device_and_dtype()
    syn = Qwen3TTSSynthesizer(
        QWEN3_TTS_MODEL_PATH,
        device=device,
        dtype=dtype,
        ref_audio=REF_WAV,
        ref_text=REF_TEXT,
        seed=0,
    )
    assert syn.voices == ["default"]
    target = "你好，欢迎使用语音合成系统。"
    wav, sr = syn.synthesize(target, seed=0)
    assert sr == 24000
    assert wav.dtype == np.float32
    assert np.isfinite(wav).all()
    duration = len(wav) / sr
    assert 0.5 < duration < 20.0
    assert np.abs(wav).max() <= 1.0
    assert float(np.sqrt((wav ** 2).mean())) > 0.005

    # x-vector-only voice (no reference transcript / no ICL codes).
    syn.register_voice("xvec", REF_WAV, ref_text=None)
    wav_x, sr_x = syn.synthesize("你好。", voice="xvec", seed=1)
    assert sr_x == 24000
    assert 0.3 < len(wav_x) / sr_x < 10.0
    assert float(np.sqrt((wav_x ** 2).mean())) > 0.005

    from fastapi.testclient import TestClient

    from tinyinfer.server.tts_http import create_tts_app

    client = TestClient(create_tts_app(syn))
    voices = {v["id"] for v in client.get("/v1/audio/voices").json()["data"]}
    assert {"default", "xvec"} <= voices
    response = client.post(
        "/v1/audio/speech",
        json={"input": "你好。", "voice": "default", "response_format": "wav", "seed": 0},
    )
    assert response.status_code == 200, response.text
    assert response.content[:4] == b"RIFF"
    pcm = client.post(
        "/v1/audio/speech",
        json={"input": "你好。", "voice": "xvec", "response_format": "pcm", "seed": 0},
    )
    assert pcm.status_code == 200, pcm.text
    assert len(pcm.content) > 0 and len(pcm.content) % 2 == 0

    # Optional intelligibility check through the Qwen3-ASR model.
    if torch.device(device).type != "cuda" or not os.path.isdir(QWEN3_ASR_MODEL_PATH):
        return
    del syn, client
    gc.collect()
    torch.cuda.empty_cache()
    from tinyinfer.audio.qwen3_asr_transcriber import Qwen3ASRTranscriber

    asr = Qwen3ASRTranscriber(QWEN3_ASR_MODEL_PATH, device=device, dtype=dtype)
    text = asr.transcribe(wav, sample_rate=sr)["text"]
    hits = sum(1 for ch in target if ch in text)
    assert hits / len(target) >= 0.6, f"ASR transcript too far from target: {text!r}"
