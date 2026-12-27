"""F5-TTS + Vocos verification: frontend, tiny models, converter, synthesizer, server.

Tests that need the real ``F5TTS_v1_Base`` converted checkpoint are skipped when
it is not present under ``TINYINFER_F5_MODEL_PATH`` (default
``D:\\models\\F5-TTS-tinyinfer``).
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
import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

F5_MODEL_PATH = os.environ.get("TINYINFER_F5_MODEL_PATH", r"D:\models\F5-TTS-tinyinfer")
F5_REF_WAV = os.environ.get(
    "TINYINFER_F5_REF_WAV", r"D:\models\F5-TTS-refs\ours_f5_zh.wav"
)
F5_REF_TEXT = "欢迎使用语音合成系统。今天天气很好。"
PARAFORMER_CONVERTED_PATH = os.environ.get(
    "TINYINFER_PARAFORMER_CONVERTED_PATH", r"D:\models\paraformer-large-tinyinfer"
)

_VOCAB_CHARS = " abcdefghijklmnopqrstuvwxyz.,!?'-"


def _require_real_f5_checkpoint() -> None:
    required = ("config.json", "model.safetensors", "vocab.txt", "vocos/model.safetensors")
    if not all(os.path.isfile(os.path.join(F5_MODEL_PATH, name)) for name in required):
        pytest.skip(f"converted F5-TTS checkpoint not found: {F5_MODEL_PATH}")


def _require_ref_wav() -> None:
    if not os.path.isfile(F5_REF_WAV):
        pytest.skip(f"F5-TTS reference wav not found: {F5_REF_WAV}")


def _tiny_f5_configs(vocab_size: int):
    from tinyinfer.models.f5_tts import F5TTSConfig
    from tinyinfer.models.vocos import VocosConfig

    vocos = VocosConfig(
        input_channels=4,
        dim=8,
        intermediate_dim=16,
        num_layers=1,
        n_fft=16,
        hop_length=4,
        win_length=16,
        sample_rate=24000,
        n_mels=4,
    )
    f5 = F5TTSConfig(
        dim=16,
        depth=1,
        heads=2,
        dim_head=8,
        ff_mult=2,
        mel_dim=4,
        text_dim=8,
        text_num_embeds=vocab_size,
        conv_layers=1,
        conv_mult=2,
        text_mask_padding=True,
        sample_rate=24000,
        hop_length=4,
        n_fft=16,
        win_length=16,
        n_mels=4,
        target_rms=0.1,
        cross_fade_duration=0.05,
        nfe_step=2,
        cfg_strength=2.0,
        sway_sampling_coef=-1.0,
        vocab_file="vocab.txt",
        vocoder_file="vocos/model.safetensors",
        vocos=vocos.to_dict(),
    )
    return f5, vocos


def _tiny_f5_model(seed: int = 0, quantization: str | None = None):
    from tinyinfer.models.f5_tts import F5TTSModel

    f5_config, _ = _tiny_f5_configs(len(_VOCAB_CHARS))
    torch.manual_seed(seed)
    model = F5TTSModel(
        f5_config,
        dtype=torch.float32,
        device=torch.device("cpu"),
        quantization=quantization,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
    model.eval()
    return model


def _tiny_vocos_model(seed: int = 0):
    from tinyinfer.models.vocos import VocosModel

    _, vocos_config = _tiny_f5_configs(len(_VOCAB_CHARS))
    torch.manual_seed(seed)
    model = VocosModel(vocos_config, dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
    model.eval()
    return model


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def _write_vocab(path: Path) -> int:
    chars = [" "] + [c for c in _VOCAB_CHARS if c != " "]
    path.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return len(chars)


def _make_tiny_f5_checkpoint(root: Path, seed: int = 3) -> None:
    from safetensors.torch import save_file

    model = _tiny_f5_model(seed=seed)
    vocos = _tiny_vocos_model(seed=seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "vocos").mkdir(parents=True, exist_ok=True)
    vocab_size = _write_vocab(root / "vocab.txt")
    f5_config, vocos_config = _tiny_f5_configs(vocab_size)

    save_file(
        {k: v.detach().float().contiguous() for k, v in model.state_dict().items()},
        str(root / "model.safetensors"),
    )
    vocos_state = {}
    for key, value in vocos.state_dict().items():
        if key == "mel_fb":
            key = "feature_extractor.mel_spec.mel_scale.fb"
        elif key == "mel_window":
            key = "feature_extractor.mel_spec.spectrogram.window"
        elif key == "head.window":
            key = "head.istft.window"
        vocos_state[key] = value.detach().float().contiguous()
    save_file(vocos_state, str(root / "vocos" / "model.safetensors"))

    config = {
        "model_type": "f5_tts",
        "architectures": ["F5TTSModel"],
        "dim": f5_config.dim,
        "depth": f5_config.depth,
        "heads": f5_config.heads,
        "dim_head": f5_config.dim_head,
        "ff_mult": f5_config.ff_mult,
        "mel_dim": f5_config.mel_dim,
        "text_dim": f5_config.text_dim,
        "text_num_embeds": f5_config.text_num_embeds,
        "conv_layers": f5_config.conv_layers,
        "conv_mult": f5_config.conv_mult,
        "text_mask_padding": f5_config.text_mask_padding,
        "sample_rate": f5_config.sample_rate,
        "hop_length": f5_config.hop_length,
        "n_fft": f5_config.n_fft,
        "win_length": f5_config.win_length,
        "n_mels": f5_config.n_mels,
        "target_rms": f5_config.target_rms,
        "cross_fade_duration": f5_config.cross_fade_duration,
        "nfe_step": f5_config.nfe_step,
        "cfg_strength": f5_config.cfg_strength,
        "sway_sampling_coef": f5_config.sway_sampling_coef,
        "vocab_file": f5_config.vocab_file,
        "vocoder_file": f5_config.vocoder_file,
        "vocos": vocos_config.to_dict(),
        "torch_dtype": "float32",
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ frontend
def test_vocab_and_encode_text(tmp_path: Path) -> None:
    from tinyinfer.audio.f5tts_synthesizer import encode_text, load_vocab

    vocab_path = tmp_path / "vocab.txt"
    size = _write_vocab(vocab_path)
    vocab = load_vocab(str(vocab_path))
    assert vocab[" "] == 0 and len(vocab) == size

    tokens = encode_text([["a", " ", "z", "?", "ø"]], vocab)
    assert tokens.shape == (1, 5) and tokens.dtype == torch.int64
    assert tokens[0].tolist() == [vocab["a"], 0, vocab["z"], vocab["?"], 0]

    bad = tmp_path / "bad.txt"
    bad.write_text("a\nb\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_vocab(str(bad))


def test_chunk_text_splits_by_bytes() -> None:
    from tinyinfer.audio.f5tts_synthesizer import chunk_text

    text = "第一句话。第二句话。第三句话。"
    chunks = chunk_text(text, max_chars=24)
    assert len(chunks) >= 2
    assert all(len(c.encode("utf-8")) <= 24 for c in chunks)
    assert "".join(chunks).replace(" ", "") == text

    single = chunk_text("Hello world.", max_chars=100)
    assert single == ["Hello world."]


def test_convert_char_to_pinyin() -> None:
    pytest.importorskip("pypinyin")
    from tinyinfer.audio.f5tts_synthesizer import convert_char_to_pinyin

    (zh,) = convert_char_to_pinyin(["你好，世界"])
    syllables = {token.rstrip("012345") for token in zh}
    assert {"ni", "hao", "shi", "jie"} <= syllables
    assert zh.count(" ") >= 4  # one leading space per Chinese character

    (en,) = convert_char_to_pinyin(["Hello world!"])
    assert "".join(en).startswith("Hello")
    assert en[-1] == "!"


def test_cross_fade_overlap() -> None:
    from tinyinfer.audio.f5tts_synthesizer import _cross_fade

    a = np.ones(100, dtype=np.float32)
    b = np.full(80, 3.0, dtype=np.float32)
    out = _cross_fade([a, b], 20)
    assert out.shape == (160,)
    assert np.allclose(out[:80], 1.0)
    assert np.allclose(out[-60:], 3.0)
    # Linear blend across the 20-sample overlap.
    assert np.allclose(out[80:100], np.linspace(1.0, 3.0, 20))
    # Zero fade falls back to concatenation.
    assert np.allclose(_cross_fade([a, b], 0), np.concatenate([a, b]))


# ------------------------------------------------------------------ tiny models
def test_vocos_tiny_decode_and_mel() -> None:
    from tinyinfer.models.vocos import VocosModel

    model = _tiny_vocos_model()
    state = model.state_dict()
    aliases = {
        "feature_extractor.mel_spec.mel_scale.fb": state["mel_fb"],
        "feature_extractor.mel_spec.spectrogram.window": state["mel_window"],
        "head.istft.window": state["head.window"],
    }
    weights = {k: v for k, v in state.items() if k not in ("mel_fb", "mel_window", "head.window")}
    weights.update(aliases)
    fresh = VocosModel(model.config, dtype=torch.float32, device=torch.device("cpu"))
    loaded = fresh.load_weights(iter(weights.items()))
    assert len(loaded) == len(weights)
    fresh.eval()

    generator = torch.Generator().manual_seed(1)
    mel = torch.randn(1, 4, 12, generator=generator)
    with torch.no_grad():
        wave = fresh.decode(mel)
        again = model.decode(mel)
    assert wave.shape == (1, (12 - 1) * 4)
    torch.testing.assert_close(wave, again)
    assert torch.isfinite(wave).all()

    audio = torch.randn(1, 400, generator=generator)
    feats = fresh.mel_spectrogram(audio)
    assert feats.shape == (1, 4, 1 + 400 // 4)
    assert torch.isfinite(feats).all()

    # Missing / unexpected tensors raise.
    with pytest.raises(RuntimeError, match="missing"):
        fresh.load_weights(iter(list(weights.items())[1:]))
    with pytest.raises(KeyError):
        fresh.load_weights(iter([*weights.items(), ("backbone.unknown.weight", torch.zeros(1))]))


def test_f5_tiny_forward_and_sample() -> None:
    from tinyinfer.models.f5_tts import F5TTSModel

    model = _tiny_f5_model()
    params = dict(model.named_parameters())
    assert "transformer.rotary_embed.inv_freq" in dict(model.named_buffers())
    assert any(k.startswith("transformer.text_embed.text_embed.") for k in params)
    assert any(k.startswith("transformer.text_embed.text_blocks.0.") for k in params)
    assert "transformer.transformer_blocks.0.attn.to_q.weight" in params
    assert "transformer.transformer_blocks.0.ff.ff.2.weight" in params
    assert "transformer.norm_out.linear.weight" in params and "transformer.proj_out.weight" in params

    # Strict loading of the own state dict.
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fresh = F5TTSModel(model.config, dtype=torch.float32, device=torch.device("cpu"))
    loaded = fresh.load_weights(iter(state.items()))
    assert loaded == set(state)
    fresh.eval()
    with pytest.raises(RuntimeError, match="missing"):
        fresh.load_weights(iter(list(state.items())[1:]))
    with pytest.raises(KeyError):
        fresh.load_weights(iter([*state.items(), ("transformer.nope.weight", torch.zeros(1))]))

    generator = torch.Generator().manual_seed(5)
    x = torch.randn(1, 6, 4, generator=generator)
    cond = torch.randn(1, 6, 4, generator=generator)
    text = torch.tensor([[1, 2, 3, 4, -1]])
    time = torch.tensor([0.4])
    with torch.no_grad():
        v = model(x, cond, text, time)
        v_cfg = model(x, cond, text, time, cfg_infer=True)
    assert v.shape == (1, 6, 4) and torch.isfinite(v).all()
    assert v_cfg.shape == (2, 6, 4)
    torch.testing.assert_close(v_cfg[0:1], v)

    ref_mel = torch.randn(1, 5, 4, generator=generator)
    with torch.no_grad():
        out = model.sample(ref_mel, text, duration=12, steps=2, cfg_strength=2.0, seed=0)
        out2 = model.sample(ref_mel, text, duration=12, steps=2, cfg_strength=2.0, seed=0)
        other = model.sample(ref_mel, text, duration=12, steps=2, cfg_strength=2.0, seed=1)
        no_cfg = model.sample(ref_mel, text, duration=12, steps=2, cfg_strength=0.0, seed=0)
    assert out.shape == (1, 12, 4) and torch.isfinite(out).all()
    torch.testing.assert_close(out, out2)
    assert not torch.allclose(out, other)
    torch.testing.assert_close(out[:, :5], ref_mel)
    assert no_cfg.shape == out.shape and torch.isfinite(no_cfg).all()

    with pytest.raises(ValueError):
        model.sample(ref_mel[0], text, duration=12)


def test_f5_tiny_w8a8() -> None:
    from tinyinfer.models.f5_tts import F5TTSModel

    fp32 = _tiny_f5_model(seed=1)
    state = {k: v.detach().clone() for k, v in fp32.state_dict().items()}
    quant = F5TTSModel(
        fp32.config, dtype=torch.float32, device=torch.device("cpu"), quantization="w8a8"
    )
    quant.load_weights(iter(state.items()))
    count = quant.quantize_weights()
    assert count > 0
    quant.eval()

    generator = torch.Generator().manual_seed(9)
    x = torch.randn(1, 6, 4, generator=generator)
    cond = torch.randn(1, 6, 4, generator=generator)
    text = torch.tensor([[1, 2, 3, 4, -1]])
    time = torch.tensor([0.3])
    with torch.no_grad():
        ref = fp32(x, cond, text, time)
        got = quant(x, cond, text, time)
    assert got.shape == ref.shape and torch.isfinite(got).all()
    assert _cosine(ref, got) > 0.9

    with pytest.raises(ValueError):
        F5TTSModel(fp32.config, dtype=torch.float32, device=torch.device("cpu"), quantization="int4")


# ------------------------------------------------------------------ converter
def _write_fake_f5_checkpoint(root: Path) -> tuple[Path, Path, Path]:
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    f5_path = root / "model.safetensors"
    save_file(
        {
            "ema_model.transformer.linear.weight": torch.randn(2, 2),
            "ema_model.transformer.linear.bias": torch.randn(2),
            "ema_model.transformer.counter": torch.tensor([1], dtype=torch.int64),
            "ema_model.optimizer.state": torch.randn(3),
            "step": torch.tensor(1.0),
            "initted": torch.tensor(1.0),
        },
        str(f5_path),
    )
    vocab_path = root / "vocab.txt"
    _write_vocab(vocab_path)

    vocos_dir = root / "vocos_raw"
    vocos_dir.mkdir(parents=True, exist_ok=True)
    (vocos_dir / "config.yaml").write_text(
        "backbone:\n"
        "  init_args:\n"
        "    input_channels: 4\n"
        "    dim: 8\n"
        "    intermediate_dim: 16\n"
        "    num_layers: 1\n"
        "head:\n"
        "  init_args:\n"
        "    n_fft: 16\n"
        "    hop_length: 4\n"
        "feature_extractor:\n"
        "  init_args:\n"
        "    sample_rate: 24000\n"
        "    n_mels: 4\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "backbone.embed.weight": torch.randn(8, 4, 7),
            "head.out.weight": torch.randn(18, 8),
            "feature_extractor.mel_spec.mel_scale.fb": torch.randn(9, 4),
            "feature_extractor.mel_spec.spectrogram.window": torch.randn(16),
            "feature_extractor.mel_spec.mel_scale.other": torch.randn(2),
        },
        vocos_dir / "pytorch_model.bin",
    )
    return f5_path, vocab_path, vocos_dir


def test_convert_f5_checkpoint(tmp_path: Path) -> None:
    from safetensors import safe_open

    from tools.convert_f5tts_checkpoint import convert

    src = tmp_path / "raw"
    dst = tmp_path / "converted"
    f5_path, vocab_path, vocos_dir = _write_fake_f5_checkpoint(src)
    info = convert(str(f5_path), str(vocab_path), str(vocos_dir), str(dst))
    assert info["tensors"] == 2 and info["vocos_tensors"] == 4
    assert info["vocab_size"] == len(_VOCAB_CHARS)

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "f5_tts"
    assert config["dim"] == 1024 and config["depth"] == 22
    assert config["text_num_embeds"] == len(_VOCAB_CHARS)
    assert config["vocos"]["dim"] == 8 and config["vocos"]["n_fft"] == 16
    assert config["vocos"]["hop_length"] == 4 and config["vocos"]["n_mels"] == 4
    assert (dst / "vocab.txt").read_text(encoding="utf-8") == vocab_path.read_text(encoding="utf-8")

    with safe_open(str(dst / "model.safetensors"), framework="pt", device="cpu") as f:
        assert sorted(f.keys()) == ["transformer.linear.bias", "transformer.linear.weight"]
    with safe_open(str(dst / "vocos" / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "backbone.embed.weight" in keys and "head.out.weight" in keys
        assert "feature_extractor.mel_spec.mel_scale.fb" in keys
        assert "feature_extractor.mel_spec.spectrogram.window" in keys
        assert "feature_extractor.mel_spec.mel_scale.other" not in keys

    with pytest.raises(FileNotFoundError):
        convert(str(tmp_path / "missing.safetensors"), str(vocab_path), str(vocos_dir), str(dst))

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    bad_path = bad_dir / "bad.safetensors"
    save_file({"transformer.linear.weight": torch.randn(2, 2)}, str(bad_path))
    with pytest.raises(ValueError, match="unexpected F5-TTS checkpoint key"):
        convert(str(bad_path), str(vocab_path), str(vocos_dir), str(dst))


# ------------------------------------------------------------------ tiny pipeline
def _sine(seconds: float, sr: int = 24000, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _wav_bytes(audio: np.ndarray, sr: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return buffer.getvalue()


def test_f5_tiny_synthesizer(tmp_path: Path) -> None:
    from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer

    model_dir = tmp_path / "tiny_f5"
    _make_tiny_f5_checkpoint(model_dir)
    ref = _sine(0.06)
    synth = F5TTSSynthesizer(
        str(model_dir),
        device="cpu",
        dtype=torch.float32,
        served_model_name="tiny-f5",
        steps=2,
        ref_audio=ref,
        ref_audio_rate=24000,
        ref_text="hello.",
    )
    assert synth.model_name == "tiny-f5"
    assert synth.voices == ["default"]
    voice = synth._voices["default"]
    assert voice.cond_mel.shape == (1, 1 + 1440 // 4, 4)
    assert voice.ref_text == "hello.  "

    audio, sr = synth.synthesize("hi.", seed=0)
    assert sr == 24000 and audio.dtype == np.float32
    assert audio.ndim == 1 and audio.size > 0
    assert np.isfinite(audio).all() and np.abs(audio).max() > 0
    again, _ = synth.synthesize("hi.", seed=0)
    np.testing.assert_allclose(audio, again, atol=1e-5)

    synth.register_voice("other", _sine(0.05, freq=660.0), "hi.")
    assert sorted(synth.voices) == ["default", "other"]
    other_audio, _ = synth.synthesize("hi.", voice="other", seed=0)
    assert other_audio.size > 0

    with pytest.raises(ValueError):
        synth.synthesize("   ")
    with pytest.raises(KeyError):
        synth.synthesize("hi.", voice="nobody")
    with pytest.raises(ValueError):
        synth.synthesize("hi.", speed=0.0)
    with pytest.raises(ValueError):
        synth.register_voice("empty", np.zeros(0, dtype=np.float32), "hi.")
    with pytest.raises(ValueError):
        synth.register_voice("notext", ref, "  ")


def test_f5_tiny_server(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer
    from tinyinfer.server.tts_http import create_tts_app

    model_dir = tmp_path / "tiny_f5"
    _make_tiny_f5_checkpoint(model_dir)
    synth = F5TTSSynthesizer(
        str(model_dir),
        device="cpu",
        dtype=torch.float32,
        served_model_name="tiny-f5",
        steps=2,
        ref_audio=_sine(0.06),
        ref_text="hello.",
    )
    expected, _ = synth.synthesize("hi.", seed=0)
    with TestClient(create_tts_app(synth)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/models").json()["data"][0]["id"] == "tiny-f5"
        voices = client.get("/v1/audio/voices").json()
        assert [v["id"] for v in voices["data"]] == ["default"]

        response = client.post(
            "/v1/audio/speech",
            json={"model": "tiny-f5", "input": "hi.", "voice": "default", "seed": 0},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        assert response.content[:4] == b"RIFF"
        with wave.open(io.BytesIO(response.content), "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2
            assert w.getframerate() == 24000
            assert w.getnframes() == expected.size

        pcm = client.post(
            "/v1/audio/speech",
            json={"input": "hi.", "seed": 0, "response_format": "pcm"},
        )
        assert pcm.status_code == 200
        assert len(pcm.content) == expected.size * 2

        bad_format = client.post(
            "/v1/audio/speech", json={"input": "hi.", "response_format": "mp3"}
        )
        assert bad_format.status_code == 400
        assert client.post("/v1/audio/speech", json={"input": "  "}).status_code == 400
        assert (
            client.post("/v1/audio/speech", json={"input": "hi.", "voice": "nobody"}).status_code
            == 400
        )
        assert client.post("/v1/audio/speech", json={"input": "hi.", "speed": 0}).status_code == 400


# ------------------------------------------------------------------ real model
def _real_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_f5_real_synthesizer_and_server() -> None:
    _require_real_f5_checkpoint()
    _require_ref_wav()
    from fastapi.testclient import TestClient

    from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer
    from tinyinfer.server.tts_http import create_tts_app

    device, dtype = _real_device_and_dtype()
    try:
        synth = F5TTSSynthesizer(
            F5_MODEL_PATH,
            device=device,
            dtype=dtype,
            served_model_name="f5-tts",
            ref_audio=F5_REF_WAV,
            ref_text=F5_REF_TEXT,
        )
        assert synth.voices == ["default"]
        assert synth.sample_rate == 24000
        voice = synth._voices["default"]
        assert voice.cond_mel.shape[0] == 1 and voice.cond_mel.shape[2] == 100

        audio, sr = synth.synthesize("你好，世界。", seed=0)
        assert sr == 24000 and audio.dtype == np.float32
        duration = audio.size / sr
        assert 0.5 < duration < 8.0
        assert np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 0.01

        # Deterministic with the same seed; faster speed shortens the output.
        again, _ = synth.synthesize("你好，世界。", seed=0)
        np.testing.assert_allclose(audio, again, atol=1e-4)
        fast, _ = synth.synthesize("你好，世界。", seed=0, speed=1.5)
        assert fast.size < audio.size

        if os.path.isfile(os.path.join(PARAFORMER_CONVERTED_PATH, "model.safetensors")):
            from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

            asr = ParaformerTranscriber(PARAFORMER_CONVERTED_PATH, device=device, dtype=torch.float32)
            text = asr.transcribe(audio, sample_rate=sr)["text"]
            del asr
            assert "你好" in text and "世界" in text, text

        with TestClient(create_tts_app(synth)) as client:
            response = client.post(
                "/v1/audio/speech",
                json={"model": "f5-tts", "input": "你好。", "voice": "default", "seed": 0},
            )
            assert response.status_code == 200, response.text
            assert response.content[:4] == b"RIFF"
            with wave.open(io.BytesIO(response.content), "rb") as w:
                assert w.getframerate() == 24000 and w.getnframes() > 2400
        del synth
    finally:
        _release_cuda()


def test_f5_real_w8a8() -> None:
    _require_real_f5_checkpoint()
    _require_ref_wav()
    from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer

    device, _ = _real_device_and_dtype()
    try:
        synth = F5TTSSynthesizer(
            F5_MODEL_PATH,
            device=device,
            dtype=torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32,
            quantization="w8a8",
            steps=16,
            ref_audio=F5_REF_WAV,
            ref_text=F5_REF_TEXT,
        )
        assert synth.model.quantize_weights() == 167
        audio, sr = synth.synthesize("你好，世界。", seed=0)
        assert sr == 24000 and audio.size > 0
        assert np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 0.01
        if os.path.isfile(os.path.join(PARAFORMER_CONVERTED_PATH, "model.safetensors")):
            from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

            asr = ParaformerTranscriber(PARAFORMER_CONVERTED_PATH, device=device, dtype=torch.float32)
            text = asr.transcribe(audio, sample_rate=sr)["text"]
            del asr
            assert "你好" in text, text
        del synth
    finally:
        _release_cuda()
