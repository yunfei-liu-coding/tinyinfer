"""Whisper verification: model numerics vs HF, transcriber, WAV decoding and HTTP API.

Run directly::

    python tests/test_whisper.py

or with pytest::

    pytest tests/test_whisper.py -q

Tests that need the real ``whisper-large-v3`` checkpoint are skipped when it is
not present under ``TINYINFER_WHISPER_MODEL_PATH`` (default
``D:\\models\\whisper-large-v3``).
"""
from __future__ import annotations

import gc
import io
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.audio.whisper_transcriber import (
    WhisperGenerationConfig,
    WhisperTranscriber,
)
from tinyinfer.models.whisper import WhisperConfig, WhisperModel
from tinyinfer.server.whisper_http import (
    create_whisper_app,
    decode_wav_bytes,
    resample_audio,
)

WHISPER_MODEL_PATH = os.environ.get(
    "TINYINFER_WHISPER_MODEL_PATH", r"D:\models\whisper-large-v3"
)


def _skip(message: str) -> None:
    try:
        import pytest

        pytest.skip(message)
    except ImportError:
        raise RuntimeError(message) from None


def _require_model() -> None:
    if not os.path.isfile(os.path.join(WHISPER_MODEL_PATH, "model.safetensors")):
        _skip(f"whisper checkpoint not found: {WHISPER_MODEL_PATH}")


def _tiny_hf_config():
    from transformers import WhisperConfig as HFWhisperConfig

    return HFWhisperConfig(
        vocab_size=128,
        num_mel_bins=8,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=96,
        decoder_layers=2,
        decoder_attention_heads=2,
        decoder_ffn_dim=96,
        max_source_positions=8,
        max_target_positions=16,
        activation_function="gelu",
        scale_embedding=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=3,
    )


def _tiny_our_config() -> WhisperConfig:
    return WhisperConfig(
        vocab_size=128,
        num_mel_bins=8,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=96,
        decoder_layers=2,
        decoder_attention_heads=2,
        decoder_ffn_dim=96,
        max_source_positions=8,
        max_target_positions=16,
        activation_function="gelu",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=3,
        layer_norm_eps=1e-5,
        dtype="float32",
    )


def _make_tiny_pair(seed: int = 0):
    from transformers import WhisperForConditionalGeneration

    torch.manual_seed(seed)
    hf = WhisperForConditionalGeneration(_tiny_hf_config()).eval()
    ours = WhisperModel(_tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"))
    ours.load_weights(iter(hf.state_dict().items()))
    ours.eval()
    return hf, ours


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def _wav_bytes(
    samples: np.ndarray, rate: int = 16000, channels: int = 1, width: int = 2
) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        if width == 2:
            data = np.clip(samples, -1.0, 1.0)
            data = (data * 32767.0).astype("<i2").tobytes()
        elif width == 1:
            data = ((np.clip(samples, -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8).tobytes()
        else:
            raise ValueError(width)
        wav.writeframes(data)
    return buffer.getvalue()


# --------------------------------------------------------------------- unit tests
def test_whisper_config_and_generation_config_roundtrip(tmp_path: Path) -> None:
    raw_config = {
        "model_type": "whisper",
        "d_model": 64,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "encoder_ffn_dim": 96,
        "decoder_ffn_dim": 96,
        "num_mel_bins": 8,
        "max_source_positions": 8,
        "max_target_positions": 16,
        "vocab_size": 128,
        "activation_function": "gelu",
        "scale_embedding": False,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 3,
        "torch_dtype": "float32",
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    config = WhisperConfig.from_pretrained(str(tmp_path))
    assert config == _tiny_our_config()

    # Missing generation_config.json falls back to config token ids.
    defaults = WhisperGenerationConfig.from_pretrained(str(tmp_path), config)
    assert defaults.eos_token_id == 2
    assert defaults.decoder_start_token_id == 3
    assert defaults.no_timestamps_token_id == 128
    assert defaults.timestamp_begin == 129
    assert defaults.lang_to_id == {}
    assert defaults.max_length == 16

    raw_gen = {
        "lang_to_id": {"<|en|>": 10, "<|zh|>": 11},
        "task_to_id": {"transcribe": 12, "translate": 13},
        "no_timestamps_token_id": 14,
        "eos_token_id": 2,
        "decoder_start_token_id": 3,
        "suppress_tokens": [1, 2],
        "begin_suppress_tokens": [4],
        "max_length": 16,
    }
    (tmp_path / "generation_config.json").write_text(json.dumps(raw_gen), encoding="utf-8")
    gen = WhisperGenerationConfig.from_pretrained(str(tmp_path), config)
    assert gen.lang_to_id == {"<|en|>": 10, "<|zh|>": 11}
    assert gen.task_to_id == {"transcribe": 12, "translate": 13}
    assert gen.no_timestamps_token_id == 14
    assert gen.timestamp_begin == 15
    assert gen.suppress_tokens == (1, 2)
    assert gen.begin_suppress_tokens == (4,)


def test_whisper_tiny_matches_hf() -> None:
    hf, ours = _make_tiny_pair()
    generator = torch.Generator().manual_seed(1)
    features = torch.randn(1, 8, 16, generator=generator)
    decoder_ids = torch.tensor([[3, 10, 12, 14, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        hf_encoder = hf.model.encoder(features).last_hidden_state
        our_encoder = ours.encode(features)
        assert our_encoder.shape == hf_encoder.shape == (1, 8, 64)
        torch.testing.assert_close(our_encoder, hf_encoder, atol=1e-4, rtol=1e-4)

        hf_logits = hf(input_features=features, decoder_input_ids=decoder_ids).logits
        our_logits = ours(features, decoder_ids)
        assert our_logits.shape == hf_logits.shape == (1, 7, 128)
        torch.testing.assert_close(our_logits, hf_logits, atol=1e-4, rtol=1e-4)

        # Incremental decoding (prefill + single-token steps) matches full forward.
        cross_kv = ours.prepare_cross_kv(our_encoder)
        prefix = decoder_ids[:, :3]
        logits, past_kv = ours.decoder_forward(prefix, cross_kv)
        torch.testing.assert_close(logits[:, -1], hf_logits[:, 2], atol=1e-4, rtol=1e-4)
        for step in range(3, decoder_ids.shape[1]):
            logits, past_kv = ours.decoder_forward(decoder_ids[:, step : step + 1], cross_kv, past_kv)
            torch.testing.assert_close(logits[:, -1], hf_logits[:, step], atol=1e-4, rtol=1e-4)


def test_whisper_weight_loading_strict() -> None:
    from transformers import WhisperForConditionalGeneration

    torch.manual_seed(0)
    hf = WhisperForConditionalGeneration(_tiny_hf_config()).eval()
    state = list(hf.state_dict().items())

    model = WhisperModel(_tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"))
    loaded = model.load_weights(iter(state))
    assert loaded == set(dict(model.named_parameters()))

    # Missing tensor raises.
    fresh = WhisperModel(_tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"))
    try:
        fresh.load_weights(iter(state[1:]))
    except RuntimeError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("missing weights should raise")

    # Unexpected tensor raises.
    try:
        model.load_weights(iter([*state, ("model.no_such.weight", torch.zeros(1))]))
    except KeyError:
        pass
    else:
        raise AssertionError("unexpected weights should raise")

    # Tied embedding / output projection: either side alone is sufficient.
    without_proj = [(n, t) for n, t in state if n != "proj_out.weight"]
    tied_out = WhisperModel(_tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"))
    tied_out.load_weights(iter(without_proj))
    torch.testing.assert_close(tied_out.proj_out.weight, tied_out.decoder.embed_tokens.weight)

    without_embed = [(n, t) for n, t in state if n != "model.decoder.embed_tokens.weight"]
    tied_in = WhisperModel(_tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"))
    tied_in.load_weights(iter(without_embed))
    torch.testing.assert_close(tied_in.proj_out.weight, tied_in.decoder.embed_tokens.weight)


def test_whisper_w8a8_tiny() -> None:
    hf, fp32 = _make_tiny_pair()
    quant = WhisperModel(
        _tiny_our_config(), dtype=torch.float32, device=torch.device("cpu"), quantization="w8a8"
    )
    quant.load_weights(iter(hf.state_dict().items()))
    count = quant.quantize_weights()
    # 2 encoder layers * 6 + 2 decoder layers * 10 + proj_out
    assert count == 33

    generator = torch.Generator().manual_seed(2)
    features = torch.randn(1, 8, 16, generator=generator)
    decoder_ids = torch.tensor([[3, 10, 12, 14, 5]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = fp32(features, decoder_ids)
        q_logits = quant(features, decoder_ids)
    assert torch.isfinite(q_logits).all()
    assert _cosine(ref_logits, q_logits) > 0.99
    assert (ref_logits.argmax(-1) == q_logits.argmax(-1)).float().mean() > 0.6


def test_whisper_wav_decode_and_resample() -> None:
    t = np.arange(4000, dtype=np.float32) / 16000.0
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    audio, rate = decode_wav_bytes(_wav_bytes(tone, rate=16000))
    assert rate == 16000
    assert audio.shape == (4000,)
    assert abs(float(np.abs(audio).max()) - 0.5) < 0.01

    # Stereo is downmixed to mono.
    stereo = np.stack([tone, tone], axis=1).reshape(-1)
    audio_stereo, _ = decode_wav_bytes(_wav_bytes(stereo, rate=16000, channels=2))
    np.testing.assert_allclose(audio_stereo, audio, atol=1e-3)

    # 8 kHz upload is resampled to 16 kHz.
    half_rate = _wav_bytes(tone, rate=8000)
    audio_8k, rate_8k = decode_wav_bytes(half_rate)
    assert rate_8k == 16000
    assert abs(audio_8k.size - 8000) <= 1

    # 44.1 kHz -> 16 kHz keeps a 440 Hz tone's amplitude and length.
    t44 = np.arange(11025, dtype=np.float32) / 44100.0
    tone44 = 0.5 * np.sin(2 * np.pi * 440.0 * t44)
    audio_44k, rate_44k = decode_wav_bytes(_wav_bytes(tone44, rate=44100))
    assert rate_44k == 16000
    assert abs(audio_44k.size - 4000) <= 1
    assert abs(float(np.sqrt(np.mean(audio_44k**2))) - 0.5 / np.sqrt(2.0)) < 0.03

    # Constant signal stays constant across resampling.
    constant = np.full(1000, 0.25, dtype=np.float32)
    resampled = resample_audio(constant, 8000, 16000)
    assert abs(resampled.size - 2000) <= 1
    np.testing.assert_allclose(resampled[20:-20], 0.25, atol=1e-3)

    # 8-bit PCM is supported.
    audio_8bit, _ = decode_wav_bytes(_wav_bytes(tone[:1000], rate=16000, width=1))
    assert audio_8bit.shape == (1000,)

    for bad in (b"not audio", b"RIFF\x00\x00\x00\x00WAVEjunk"):
        try:
            decode_wav_bytes(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid audio should raise ValueError")


class _StubTranscriber:
    model_name = "whisper-stub"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(
        self,
        audio,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        task: str = "transcribe",
        max_new_tokens: int | None = None,
    ) -> dict:
        self.calls.append(
            {
                "samples": int(audio.size),
                "sample_rate": sample_rate,
                "language": language,
                "task": task,
            }
        )
        if language == "xx":
            raise ValueError("unsupported language 'xx'")
        return {
            "text": "hello world",
            "language": language or "en",
            "task": task,
            "duration": audio.size / sample_rate,
            "tokens": [1, 2, 3],
        }


def test_whisper_server_endpoint() -> None:
    from fastapi.testclient import TestClient

    stub = _StubTranscriber()
    client = TestClient(create_whisper_app(stub))
    tone = 0.2 * np.sin(2 * np.pi * 220.0 * np.arange(4000, dtype=np.float32) / 16000.0)
    wav = _wav_bytes(tone, rate=16000)

    assert client.get("/health").json() == {"status": "ok"}
    models = client.get("/v1/models").json()
    assert models["data"][0]["id"] == "whisper-stub"

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"model": "whisper-stub", "language": "en", "task": "transcribe"},
    )
    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    assert stub.calls[-1]["language"] == "en"
    assert stub.calls[-1]["samples"] == 4000

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"response_format": "text", "task": "translate", "language": "fr"},
    )
    assert response.status_code == 200
    assert response.text == "hello world"
    assert response.headers["content-type"].startswith("text/plain")
    assert stub.calls[-1]["task"] == "translate"

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", wav, "audio/wav")},
        data={"response_format": "verbose_json"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["text"] == "hello world"
    assert payload["language"] == "en"
    assert payload["task"] == "transcribe"
    assert abs(payload["duration"] - 0.25) < 1e-6
    assert stub.calls[-1]["language"] is None

    # 8 kHz upload arrives at the transcriber resampled to 16 kHz.
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.wav", _wav_bytes(tone, rate=8000), "audio/wav")},
    )
    assert response.status_code == 200
    assert stub.calls[-1]["sample_rate"] == 16000
    assert abs(stub.calls[-1]["samples"] - 8000) <= 1

    # Error paths.
    assert (
        client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={"response_format": "srt"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={"task": "summarize"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", b"not audio", "audio/wav")},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={"language": "xx"},
        ).status_code
        == 400
    )


# ---------------------------------------------------------------- real checkpoint
def _real_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def test_whisper_real_matches_hf() -> None:
    _require_model()
    from transformers import WhisperForConditionalGeneration

    device, dtype = _real_device_and_dtype()
    transcriber = WhisperTranscriber(WHISPER_MODEL_PATH, device=device, dtype=dtype)
    hf = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL_PATH, dtype=dtype)
    hf = hf.to(device).eval()
    try:
        rng = np.random.default_rng(0)
        audio = (0.05 * rng.standard_normal(16000)).astype(np.float32)
        features = transcriber.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device=device, dtype=dtype)

        with torch.no_grad():
            hf_encoder = hf.model.encoder(features).last_hidden_state
            our_encoder = transcriber.model.encode(features)
            assert our_encoder.shape == hf_encoder.shape == (1, 1500, 1280)
            assert _cosine(our_encoder, hf_encoder) > 0.99

            decoder_ids = torch.tensor(
                [[50258, 50259, 50360, 50364, 464, 2068, 7586, 3118]],
                dtype=torch.long,
                device=device,
            )
            hf_logits = hf(input_features=features, decoder_input_ids=decoder_ids).logits
            our_logits = transcriber.model(features, decoder_ids)
            assert _cosine(our_logits, hf_logits) > 0.999
            agreement = (our_logits.argmax(-1) == hf_logits.argmax(-1)).float().mean()
            assert float(agreement) >= 0.875

        result = transcriber.transcribe(audio, language="en", task="transcribe", max_new_tokens=16)
        assert result["language"] == "en"
        assert result["task"] == "transcribe"
        assert abs(result["duration"] - 1.0) < 1e-6

        generated = hf.generate(
            features,
            language="en",
            task="transcribe",
            do_sample=False,
            num_beams=1,
            max_new_tokens=16,
            return_timestamps=False,
        )
        hf_tokens = [int(t) for t in generated[0].tolist() if int(t) < 50257]
        assert result["tokens"] == hf_tokens

        # Language detection path (no language given) matches HF's auto detection.
        auto = transcriber.transcribe(audio, task="transcribe", max_new_tokens=16)
        assert f"<|{auto['language']}|>" in transcriber.generation_config.lang_to_id
        generated_auto = hf.generate(
            features, do_sample=False, num_beams=1, max_new_tokens=16, return_timestamps=False
        )
        hf_auto_tokens = [int(t) for t in generated_auto[0].tolist() if int(t) < 50257]
        assert auto["tokens"] == hf_auto_tokens
    finally:
        del hf
        del transcriber
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_whisper_real_server() -> None:
    _require_model()
    from fastapi.testclient import TestClient

    device, dtype = _real_device_and_dtype()
    transcriber = WhisperTranscriber(WHISPER_MODEL_PATH, device=device, dtype=dtype)
    try:
        client = TestClient(create_whisper_app(transcriber))
        assert client.get("/health").status_code == 200
        t = np.arange(16000, dtype=np.float32) / 16000.0
        audio = (0.05 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        wav = _wav_bytes(audio, rate=16000)
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={"model": transcriber.model_name, "language": "en", "response_format": "json"},
        )
        assert response.status_code == 200, response.text
        assert isinstance(response.json()["text"], str)

        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={"task": "transcribe", "response_format": "verbose_json"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["language"] == "en"
        assert abs(payload["duration"] - 1.0) < 1e-6
        assert isinstance(payload["text"], str)
    finally:
        del transcriber
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            if name.startswith("test_whisper_real") and not os.path.isfile(
                os.path.join(WHISPER_MODEL_PATH, "model.safetensors")
            ):
                print(f"SKIP {name}")
                continue
            if "tmp_path" in value.__code__.co_varnames:
                import tempfile

                with tempfile.TemporaryDirectory() as tmp:
                    value(Path(tmp))
            else:
                value()
            print(f"PASS {name}")
