"""Paraformer verification: kaldi fbank / LFR / CMVN frontend and checkpoint conversion.

Run directly::

    python tests/test_paraformer.py

or with pytest::

    pytest tests/test_paraformer.py -q

Tests that need the real ``paraformer-large`` checkpoint are skipped when it is
not present under ``TINYINFER_PARAFORMER_MODEL_PATH`` (default
``D:\\models\\paraformer-large``).
"""
from __future__ import annotations

import json
import math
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

from tinyinfer.audio.fbank import (
    FrontendConfig,
    ParaformerFrontend,
    apply_cmvn,
    apply_lfr,
    kaldi_fbank,
    load_cmvn,
)

PARAFORMER_MODEL_PATH = os.environ.get(
    "TINYINFER_PARAFORMER_MODEL_PATH", r"D:\models\paraformer-large"
)
PARAFORMER_CONVERTED_PATH = os.environ.get(
    "TINYINFER_PARAFORMER_CONVERTED_PATH", r"D:\models\paraformer-large-tinyinfer"
)


def _require_funasr_checkpoint() -> None:
    required = ("config.yaml", "model.pt", "am.mvn", "tokens.json")
    if not all(os.path.isfile(os.path.join(PARAFORMER_MODEL_PATH, name)) for name in required):
        pytest.skip(f"paraformer checkpoint not found: {PARAFORMER_MODEL_PATH}")


def _require_converted_checkpoint() -> None:
    if not os.path.isfile(os.path.join(PARAFORMER_CONVERTED_PATH, "model.safetensors")):
        pytest.skip(f"converted paraformer checkpoint not found: {PARAFORMER_CONVERTED_PATH}")


def _synthetic_wave(seconds: float = 1.0, sr: int = 16000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    tone = 0.25 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 1300.0 * t)
    return (tone + 0.02 * rng.standard_normal(t.size)).astype(np.float32)


def _read_wav_f32(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
        return data / 32768.0, w.getframerate()


# ------------------------------------------------------------------ fbank tests
def test_fbank_matches_kaldi_reference() -> None:
    knf = pytest.importorskip("kaldi_native_fbank")

    wave_f = _synthetic_wave(1.0)
    scaled = wave_f * 32768.0
    ours = kaldi_fbank(scaled)

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000.0
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.remove_dc_offset = True
    opts.frame_opts.round_to_power_of_two = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = 0.0
    opts.energy_floor = 0.0
    opts.raw_energy = True
    opts.use_energy = False
    opts.use_log_fbank = True
    opts.use_power = True
    opts.htk_compat = False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, scaled.astype(np.float32))
    fb.input_finished()
    ref = torch.from_numpy(np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]))

    assert ours.shape == ref.shape == (1 + (16000 - 400) // 160, 80)
    assert ours.dtype == torch.float32
    max_diff = float((ours - ref).abs().max())
    assert max_diff < 1e-3, f"fbank differs from kaldi reference: max diff {max_diff}"


def test_fbank_edge_cases() -> None:
    # Too short for one frame -> empty features.
    assert kaldi_fbank(torch.zeros(399)).shape == (0, 80)
    assert kaldi_fbank(torch.zeros(0)).shape == (0, 80)
    # Exactly one frame.
    assert kaldi_fbank(torch.randn(400)).shape == (1, 80)
    # Silence is clamped to the log floor (not -inf).
    feats = kaldi_fbank(torch.zeros(1600))
    assert torch.isfinite(feats).all()
    assert float(feats.max()) == pytest.approx(math.log(1.1920929e-07), abs=1e-3)
    # Accepts numpy arrays and non-contiguous tensors.
    wave_f = _synthetic_wave(0.5)
    a = kaldi_fbank(wave_f)
    b = kaldi_fbank(torch.from_numpy(wave_f))
    torch.testing.assert_close(a, b)


def test_fbank_custom_params() -> None:
    knf = pytest.importorskip("kaldi_native_fbank")
    scaled = _synthetic_wave(0.8, seed=1) * 32768.0
    ours = kaldi_fbank(scaled, num_mel_bins=40, frame_length=20.0, frame_shift=15.0, window_type="hanning")
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000.0
    opts.frame_opts.frame_length_ms = 20.0
    opts.frame_opts.frame_shift_ms = 15.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.window_type = "hanning"
    opts.mel_opts.num_bins = 40
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = 0.0
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, scaled.astype(np.float32))
    fb.input_finished()
    ref = torch.from_numpy(np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]))
    assert ours.shape == ref.shape
    assert float((ours - ref).abs().max()) < 1e-3


def test_apply_lfr_matches_funasr_reference() -> None:
    def funasr_lfr(inputs: torch.Tensor, lfr_m: int, lfr_n: int) -> torch.Tensor:
        t_lfr = int(np.ceil(inputs.shape[0] / lfr_n))
        left_padding = inputs[0].repeat((lfr_m - 1) // 2, 1)
        padded = torch.vstack((left_padding, inputs))
        t = padded.shape[0]
        feat_dim = padded.shape[-1]
        last_idx = (t - lfr_m) // lfr_n + 1
        num_padding = lfr_m - (t - last_idx * lfr_n)
        if num_padding > 0:
            num_padding = (
                (2 * lfr_m - 2 * t + (t_lfr - 1 + last_idx) * lfr_n) / 2 * (t_lfr - last_idx)
            )
            padded = torch.vstack([padded] + [padded[-1:]] * int(num_padding))
        out = padded.as_strided((t_lfr, lfr_m * feat_dim), (lfr_n * feat_dim, 1))
        return out.clone().type(torch.float32)

    for frames in (1, 2, 6, 7, 8, 13, 93, 100):
        for lfr_m, lfr_n in ((7, 6), (3, 2), (1, 6), (1, 1)):
            feats = torch.arange(frames * 4, dtype=torch.float32).reshape(frames, 4)
            ours = apply_lfr(feats, lfr_m, lfr_n)
            ref = funasr_lfr(feats, lfr_m, lfr_n)
            assert ours.shape == ref.shape, (frames, lfr_m, lfr_n)
            torch.testing.assert_close(ours, ref, atol=0.0, rtol=0.0)

    # Spot check the stacking layout: lfr_m=3 pads frame 0 once on the left.
    feats = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
    out = apply_lfr(feats, 3, 2)
    assert out.tolist() == [[1.0, 1.0, 2.0], [2.0, 3.0, 4.0], [4.0, 5.0, 5.0]]
    assert apply_lfr(torch.zeros(0, 4), 7, 6).shape == (0, 28)


def test_apply_cmvn_and_load_cmvn(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cmvn_path = tmp_path / "am.mvn"
    cmvn_path.write_text(
        "<Nnet>\n"
        "<Splice> 2 2\n"
        "[ 0 1 ]\n"
        "<AddShift> 2 2\n"
        "<LearnRateCoef> 0 [ -1.5 -2.5 ]\n"
        "<Rescale> 2 2\n"
        "<LearnRateCoef> 0 [ 0.5 0.25 ]\n"
        "</Nnet>\n",
        encoding="utf-8",
    )
    cmvn = load_cmvn(str(cmvn_path))
    assert cmvn.shape == (2, 2)
    assert cmvn[0].tolist() == [-1.5, -2.5]
    assert cmvn[1].tolist() == [0.5, 0.25]

    feats = torch.tensor([[1.0, 1.0], [3.0, 5.0]])
    out = apply_cmvn(feats, cmvn)
    torch.testing.assert_close(out, torch.tensor([[-0.25, -0.375], [0.75, 0.625]]))
    # Input is not mutated.
    torch.testing.assert_close(feats, torch.tensor([[1.0, 1.0], [3.0, 5.0]]))

    bad = tmp_path / "bad.mvn"
    bad.write_text("<Nnet>\n</Nnet>\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cmvn(str(bad))


def test_paraformer_frontend_pipeline() -> None:
    wave_f = _synthetic_wave(1.0)
    cmvn = torch.tensor([[0.0] * 560, [1.0] * 560], dtype=torch.float32)
    frontend = ParaformerFrontend(
        FrontendConfig.from_dict(
            {"fs": 16000, "n_mels": 80, "frame_length": 25, "frame_shift": 10, "lfr_m": 7, "lfr_n": 6}
        ),
        cmvn,
    )
    feats = frontend(wave_f)
    assert feats.shape == (math.ceil(97 / 6), 560)
    assert feats.dtype == torch.float32
    assert frontend.config.feature_dim == 560

    # sample_rate validation.
    with pytest.raises(ValueError):
        frontend(wave_f, sample_rate=8000)
    assert frontend(wave_f, sample_rate=16000).shape == feats.shape

    # upscale_samples=False matches feeding pre-scaled audio.
    plain = ParaformerFrontend(
        FrontendConfig.from_dict({"lfr_m": 1, "lfr_n": 1, "upscale_samples": False})
    )
    scaled = ParaformerFrontend(FrontendConfig.from_dict({"lfr_m": 1, "lfr_n": 1}))
    torch.testing.assert_close(plain(wave_f * 32768.0), scaled(wave_f))

    # Very short audio (< 25 ms) still produces one frame via frame_length shrink.
    short = plain(_synthetic_wave(0.02))
    assert short.shape[0] == 1 and short.shape[1] == 80


# --------------------------------------------------------------- converter tests
def _write_fake_funasr_dir(root: Path, num_blocks: int = 3, dec_layers: int = 2) -> None:
    hidden, inter, heads = 16, 32, 2
    n_mels, lfr_m, lfr_n = 4, 2, 2
    input_size = n_mels * lfr_m
    vocab = 12
    config = {
        "model": "Paraformer",
        "encoder": "SANMEncoder",
        "encoder_conf": {
            "output_size": hidden,
            "attention_heads": heads,
            "linear_units": inter,
            "num_blocks": num_blocks,
            "kernel_size": 3,
        },
        "decoder": "ParaformerSANMDecoder",
        "decoder_conf": {
            "attention_heads": heads,
            "linear_units": inter,
            "num_blocks": dec_layers,
            "att_layer_num": dec_layers,
            "kernel_size": 3,
        },
        "predictor": "CifPredictorV2",
        "predictor_conf": {"l_order": 1, "r_order": 1, "threshold": 1.0, "tail_threshold": 0.45},
        "frontend": "WavFrontend",
        "frontend_conf": {
            "fs": 16000,
            "window": "hamming",
            "n_mels": n_mels,
            "frame_length": 25,
            "frame_shift": 10,
            "lfr_m": lfr_m,
            "lfr_n": lfr_n,
        },
        "input_size": input_size,
    }
    import yaml

    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    state = {
        "encoder.encoders0.0.self_attn.linear_q_k_v.weight": torch.randn(hidden * 3, input_size),
        "encoder.encoders.0.self_attn.fsmn_block.weight": torch.randn(hidden, 1, 3),
        "predictor.cif_conv1d.weight": torch.randn(hidden, hidden, 3),
        "predictor.cif_output.weight": torch.randn(1, hidden),
        "decoder.decoders.0.src_attn.linear_q.weight": torch.randn(hidden, hidden),
        "decoder.output_layer.weight": torch.randn(vocab, hidden),
        "decoder.embed.0.weight": torch.randn(vocab, hidden),
        "decoder.decoders3.0.feed_forward.w_1.weight": torch.randn(inter, hidden),
    }
    torch.save(state, root / "model.pt")
    means = " ".join(str(-float(i)) for i in range(input_size))
    scales = " ".join("1.0" for _ in range(input_size))
    (root / "am.mvn").write_text(
        f"<Nnet>\n<AddShift> {input_size} {input_size}\n<LearnRateCoef> 0 [ {means} ]\n"
        f"<Rescale> {input_size} {input_size}\n<LearnRateCoef> 0 [ {scales} ]\n</Nnet>\n",
        encoding="utf-8",
    )
    (root / "tokens.json").write_text(
        json.dumps(["<blank>", "<s>", "</s>"] + [f"tok{i}" for i in range(vocab - 3)]),
        encoding="utf-8",
    )


def test_convert_paraformer_checkpoint(tmp_path: Path) -> None:
    from safetensors import safe_open

    from tools.convert_paraformer_checkpoint import convert

    src = tmp_path / "funasr"
    dst = tmp_path / "converted"
    src.mkdir(parents=True, exist_ok=True)
    _write_fake_funasr_dir(src)
    info = convert(str(src), str(dst))
    assert info["dropped"] == ["decoder.embed.0.weight"]
    assert info["tensors"] == 8  # 8 state tensors - 1 dropped + cmvn

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "paraformer"
    assert config["vocab_size"] == 12
    assert config["hidden_size"] == 16 and config["head_dim"] == 8
    assert config["num_encoder_layers"] == 3 and config["num_decoder_layers"] == 2
    assert config["num_decoder_ffn_layers"] == 1
    assert config["predictor_kernel_size"] == 3
    assert config["frontend"]["lfr_m"] == 2 and config["frontend"]["dither"] == 0.0
    assert json.loads((dst / "tokens.json").read_text(encoding="utf-8"))[-1] == "tok8"

    with safe_open(str(dst / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert "decoder.embed.0.weight" not in keys
        assert "frontend.cmvn" in keys
        assert tuple(f.get_tensor("frontend.cmvn").shape) == (2, 8)
        assert tuple(f.get_tensor("encoder.encoders0.0.self_attn.linear_q_k_v.weight").shape) == (48, 8)

    # Unsupported architecture names are rejected.
    bad_src = tmp_path / "bad"
    bad_src.mkdir(parents=True, exist_ok=True)
    _write_fake_funasr_dir(bad_src)
    raw = (bad_src / "config.yaml").read_text(encoding="utf-8").replace(
        "CifPredictorV2", "CifPredictor"
    )
    (bad_src / "config.yaml").write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported predictor"):
        convert(str(bad_src), str(tmp_path / "bad_out"))


def test_convert_real_paraformer_checkpoint() -> None:
    _require_funasr_checkpoint()
    from safetensors import safe_open

    if os.path.isfile(os.path.join(PARAFORMER_CONVERTED_PATH, "config.json")):
        config = json.loads(
            (Path(PARAFORMER_CONVERTED_PATH) / "config.json").read_text(encoding="utf-8")
        )
    else:
        from tools.convert_paraformer_checkpoint import convert

        convert(PARAFORMER_MODEL_PATH, PARAFORMER_CONVERTED_PATH)
        config = json.loads(
            (Path(PARAFORMER_CONVERTED_PATH) / "config.json").read_text(encoding="utf-8")
        )
    assert config["vocab_size"] == 8404
    assert config["hidden_size"] == 512 and config["num_attention_heads"] == 4
    assert config["num_encoder_layers"] == 50 and config["num_decoder_layers"] == 16
    assert config["frontend"]["lfr_m"] == 7 and config["frontend"]["lfr_n"] == 6
    with safe_open(
        os.path.join(PARAFORMER_CONVERTED_PATH, "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        keys = set(f.keys())
        assert len(keys) == 956
        assert "decoder.embed.0.weight" not in keys
        assert tuple(f.get_tensor("frontend.cmvn").shape) == (2, 560)
        assert tuple(f.get_tensor("encoder.encoders0.0.self_attn.linear_q_k_v.weight").shape) == (
            1536,
            560,
        )
        assert tuple(f.get_tensor("decoder.decoders.15.src_attn.linear_k_v.weight").shape) == (
            1024,
            512,
        )
        assert "decoder.decoders3.0.feed_forward.w_2.weight" in keys


def test_frontend_matches_funasr_reference() -> None:
    """Full chain (fbank -> LFR -> CMVN) on the checkpoint's example wav."""
    _require_funasr_checkpoint()
    knf = pytest.importorskip("kaldi_native_fbank")
    wav_path = os.path.join(PARAFORMER_MODEL_PATH, "example", "asr_example.wav")
    if not os.path.isfile(wav_path):
        pytest.skip("example wav missing")
    wave_f, sr = _read_wav_f32(wav_path)
    assert sr == 16000
    cmvn = load_cmvn(os.path.join(PARAFORMER_MODEL_PATH, "am.mvn"))
    frontend = ParaformerFrontend(
        FrontendConfig.from_dict(
            {"fs": 16000, "n_mels": 80, "frame_length": 25, "frame_shift": 10, "lfr_m": 7, "lfr_n": 6}
        ),
        cmvn,
    )
    ours = frontend(wave_f)
    assert ours.shape == (93, 560)

    # Reference: kaldi_native_fbank + FunASR's LFR / CMVN formulas.
    scaled = (wave_f * 32768.0).astype(np.float32)
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000.0
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.remove_dc_offset = True
    opts.frame_opts.round_to_power_of_two = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = 0.0
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, scaled)
    fb.input_finished()
    ref_fbank = torch.from_numpy(np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]))
    ref = apply_cmvn(apply_lfr(ref_fbank, 7, 6), cmvn)
    assert float((ours - ref).abs().max()) < 1e-3


# ---------------------------------------------------------------- model tests
def _tiny_paraformer_config():
    from tinyinfer.models.paraformer import ParaformerConfig

    return ParaformerConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=48,
        num_attention_heads=2,
        head_dim=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_decoder_ffn_layers=1,
        fsmn_kernel_size=3,
        decoder_fsmn_kernel_size=3,
        predictor_kernel_size=3,
        predictor_threshold=1.0,
        predictor_tail_threshold=0.45,
        frontend={"n_mels": 4, "lfr_m": 2, "lfr_n": 2},
        dtype="float32",
    )


def _tiny_paraformer_model(seed: int = 0, quantization: str | None = None):
    from tinyinfer.models.paraformer import ParaformerModel

    torch.manual_seed(seed)
    model = ParaformerModel(
        _tiny_paraformer_config(),
        dtype=torch.float32,
        device=torch.device("cpu"),
        quantization=quantization,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
    model.eval()
    return model


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def test_paraformer_model_forward_and_weight_loading() -> None:
    from tinyinfer.models.paraformer import ParaformerModel

    model = _tiny_paraformer_model()
    params = dict(model.named_parameters())
    for name in (
        "encoder.encoders0.0.self_attn.linear_q_k_v.weight",
        "encoder.encoders0.0.self_attn.fsmn_block.weight",
        "encoder.encoders.0.feed_forward.w_2.bias",
        "encoder.after_norm.bias",
        "predictor.cif_conv1d.weight",
        "predictor.cif_output.bias",
        "decoder.decoders.0.self_attn.fsmn_block.weight",
        "decoder.decoders.0.src_attn.linear_k_v.bias",
        "decoder.decoders3.0.feed_forward.norm.weight",
        "decoder.after_norm.weight",
        "decoder.output_layer.bias",
    ):
        assert name in params, name
    assert tuple(params["encoder.encoders0.0.self_attn.linear_q_k_v.weight"].shape) == (192, 8)
    assert tuple(params["predictor.cif_conv1d.weight"].shape) == (64, 64, 3)

    # Strict loading: own state dict + frontend.cmvn (skipped).
    state = {name: p.detach().clone() for name, p in model.named_parameters()}
    fresh = ParaformerModel(_tiny_paraformer_config(), dtype=torch.float32, device=torch.device("cpu"))
    loaded = fresh.load_weights(iter([*state.items(), ("frontend.cmvn", torch.zeros(2, 8))]))
    assert loaded == set(state)
    fresh.eval()

    generator = torch.Generator().manual_seed(7)
    feats = torch.randn(10, 8, generator=generator)
    with torch.no_grad():
        ref = model(feats, return_logits=True)
        got = fresh(feats, return_logits=True)
    assert ref["logits"] is not None
    torch.testing.assert_close(got["logits"], ref["logits"], atol=1e-5, rtol=1e-5)

    # Missing / unexpected tensors raise.
    try:
        fresh.load_weights(iter(list(state.items())[1:]))
    except RuntimeError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("missing weights should raise")
    try:
        fresh.load_weights(iter([*state.items(), ("encoder.no_such.weight", torch.zeros(1))]))
    except KeyError:
        pass
    else:
        raise AssertionError("unexpected weights should raise")

    # Forward output invariants.
    assert ref["token_num"] == ref["acoustic_embeds"].shape[0]
    assert ref["token_num"] <= 11  # T + 1 (tail frame)
    assert ref["logits"].shape == (ref["token_num"], 16)
    assert all(t not in (0, 1, 2) for t in ref["tokens"])
    assert len(ref["tokens"]) <= ref["token_num"]
    assert model(feats)["logits"] is None

    # Invalid feature shapes raise.
    try:
        model(torch.randn(3, 10, 8))
    except ValueError:
        pass
    else:
        raise AssertionError("3-D features should raise")
    try:
        model(torch.randn(10, 7))
    except ValueError as exc:
        assert "feature dim" in str(exc)
    else:
        raise AssertionError("wrong feature dim should raise")

    # Silent predictor (zero alphas, no tail) yields no tokens.
    quiet = _tiny_paraformer_model()
    with torch.no_grad():
        quiet.predictor.cif_conv1d.weight.zero_()
        quiet.predictor.cif_conv1d.bias.zero_()
        quiet.predictor.cif_output.weight.zero_()
        quiet.predictor.cif_output.bias.fill_(-30.0)
        quiet.predictor.tail_threshold = 0.0
        empty = quiet(feats, return_logits=True)
    assert empty["token_num"] == 0
    assert empty["tokens"] == []
    assert empty["logits"] is None


def test_paraformer_cif_v1_exact() -> None:
    from tinyinfer.models.paraformer import _cif_v1

    # Two fires: token 1 = 0.6*h0 + 0.4*h1 = 1.4, token 2 = 0.2*h1 + 0.6*h2 + 0.2*h3 = 3.0.
    alphas = torch.tensor([0.6, 0.6, 0.6, 0.2], dtype=torch.float32)
    hidden = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
    frames, fires = _cif_v1(hidden, alphas, 1.0)
    torch.testing.assert_close(frames, torch.tensor([[1.4], [3.0]]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fires, torch.tensor([0.6, 1.2, 0.8, 1.0]), atol=1e-6, rtol=1e-6)

    # No fire: max_label_len = round(sum) and zero frames.
    frames, fires = _cif_v1(hidden[:2], torch.tensor([0.3, 0.3]), 1.0)
    assert frames.shape == (1, 1) and float(frames.abs().max()) == 0.0
    torch.testing.assert_close(fires, torch.tensor([0.3, 0.6]), atol=1e-6, rtol=1e-6)


def test_paraformer_cif_predictor_tail() -> None:
    from tinyinfer.models.paraformer import CifPredictor

    config = _tiny_paraformer_config()
    predictor = CifPredictor(config, torch.float32, torch.device("cpu"))
    with torch.no_grad():
        predictor.cif_conv1d.weight.zero_()
        predictor.cif_conv1d.bias.zero_()
        predictor.cif_output.weight.zero_()
        predictor.cif_output.bias.zero_()  # sigmoid(0) = 0.5 per frame
    hidden = torch.randn(4, config.hidden_size)
    frames, token_num, fires, alphas = predictor(hidden)
    # 4 * 0.5 + 0.45 (tail frame) = 2.45 -> floor = 2 tokens.
    assert token_num == 2
    assert frames.shape == (2, config.hidden_size)
    assert alphas.shape == (5,) and float(alphas[-1].detach()) == pytest.approx(0.45)
    assert fires.shape == (5,)


def test_paraformer_conv1d_and_fsmn() -> None:
    import torch.nn.functional as F

    from tinyinfer.models.paraformer import Conv1dOverTime, FSMNBlock

    generator = torch.Generator().manual_seed(11)
    x = torch.randn(9, 6, generator=generator)
    conv = Conv1dOverTime(6, 5, kernel_size=3, pad_left=1, pad_right=1)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(5, 6, 3, generator=generator))
        conv.bias.copy_(torch.randn(5, generator=generator))
    ref = F.conv1d(x.t()[None], conv.weight, conv.bias, padding=1)[0].t()
    torch.testing.assert_close(conv(x), ref, atol=1e-5, rtol=1e-5)

    fsmn = FSMNBlock(6, kernel_size=5)
    with torch.no_grad():
        fsmn.weight.copy_(torch.randn(6, 1, 5, generator=generator))
    expected = F.conv1d(x.t()[None], fsmn.weight, padding=2, groups=6)[0].t() + x
    torch.testing.assert_close(fsmn(x), expected, atol=1e-5, rtol=1e-5)


def test_paraformer_sinusoidal_position_encoding() -> None:
    from tinyinfer.models.paraformer import sinusoidal_position_encoding

    encoding = sinusoidal_position_encoding(3, 8, torch.float32, torch.device("cpu"))
    assert encoding.shape == (3, 8)
    increment = math.log(10000.0) / (8 / 2 - 1)
    inv = torch.exp(torch.arange(4, dtype=torch.float32) * (-increment))
    expected = torch.cat(
        [torch.sin(torch.tensor([1.0, 2.0, 3.0])[:, None] * inv), torch.cos(torch.tensor([1.0, 2.0, 3.0])[:, None] * inv)],
        dim=1,
    )
    torch.testing.assert_close(encoding, expected, atol=1e-6, rtol=1e-6)


def test_paraformer_w8a8_tiny() -> None:
    from tinyinfer.models.paraformer import ParaformerModel

    fp32 = _tiny_paraformer_model(seed=1)
    state = {name: p.detach().clone() for name, p in fp32.named_parameters()}
    quant = ParaformerModel(
        _tiny_paraformer_config(), dtype=torch.float32, device=torch.device("cpu"), quantization="w8a8"
    )
    quant.load_weights(iter(state.items()))
    # encoder 2 * 4 + predictor 1 + decoder 2 * 5 + decoders3 1 * 2 + output_layer 1 = 22
    assert quant.quantize_weights() == 22
    quant.eval()

    generator = torch.Generator().manual_seed(13)
    feats = torch.randn(12, 8, generator=generator)
    with torch.no_grad():
        ref = fp32(feats, return_logits=True)
        got = quant(feats, return_logits=True)
    assert got["logits"] is not None and torch.isfinite(got["logits"]).all()
    assert _cosine(ref["logits"], got["logits"]) > 0.9
    assert got["token_num"] > 0


# ------------------------------------------------------- transcriber / server
def _make_tiny_converted_checkpoint(root: Path) -> None:
    from safetensors.torch import save_file

    model = _tiny_paraformer_model(seed=5)
    config = model.config
    tokens = ["<blank>", "<s>", "</s>"] + [f"字{i}" for i in range(13)]
    state = {name: p.detach().clone() for name, p in model.named_parameters()}
    state["frontend.cmvn"] = torch.stack(
        (torch.full((config.input_size,), -1.0), torch.full((config.input_size,), 0.5))
    )
    root.mkdir(parents=True, exist_ok=True)
    save_file(state, str(root / "model.safetensors"))
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "paraformer",
                "vocab_size": config.vocab_size,
                "hidden_size": config.hidden_size,
                "intermediate_size": config.intermediate_size,
                "num_attention_heads": config.num_attention_heads,
                "head_dim": config.head_dim,
                "num_encoder_layers": config.num_encoder_layers,
                "num_decoder_layers": config.num_decoder_layers,
                "num_decoder_ffn_layers": config.num_decoder_ffn_layers,
                "fsmn_kernel_size": config.fsmn_kernel_size,
                "decoder_fsmn_kernel_size": config.decoder_fsmn_kernel_size,
                "predictor_kernel_size": config.predictor_kernel_size,
                "predictor_threshold": config.predictor_threshold,
                "predictor_tail_threshold": config.predictor_tail_threshold,
                "frontend": config.frontend,
                "tokens_file": "tokens.json",
                "dtype": "float32",
            }
        ),
        encoding="utf-8",
    )
    (root / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")


def test_split_on_silence() -> None:
    from tinyinfer.audio.paraformer_transcriber import split_on_silence

    sr = 16000
    # 45 s of tone with 0.5 s silence gaps every 10 s.
    audio = np.concatenate(
        [
            np.concatenate(
                [0.2 * np.sin(2 * np.pi * 220.0 * np.arange(10 * sr) / sr), np.zeros(sr // 2, dtype=np.float32)]
            )
            for _ in range(4)
        ]
    ).astype(np.float32)
    chunks = split_on_silence(audio, sr, max_chunk_seconds=20.0)
    assert len(chunks) >= 3
    assert all(chunk.size <= 20 * sr for chunk in chunks)
    assert sum(chunk.size for chunk in chunks) == audio.size
    assert np.allclose(np.concatenate(chunks), audio)

    short = np.zeros(sr, dtype=np.float32)
    chunks = split_on_silence(short, sr, max_chunk_seconds=20.0)
    assert len(chunks) == 1 and chunks[0].size == sr
    assert split_on_silence(np.zeros(0, dtype=np.float32), sr) == []

    # Continuous loud audio without silence still respects the cap.
    loud = np.full(int(25 * sr), 0.5, dtype=np.float32)
    chunks = split_on_silence(loud, sr, max_chunk_seconds=20.0)
    assert len(chunks) == 2 and all(c.size <= 20 * sr for c in chunks)
    assert sum(c.size for c in chunks) == loud.size


def test_paraformer_transcriber_tiny_checkpoint(tmp_path: Path) -> None:
    import wave

    from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

    model_dir = tmp_path / "tiny_paraformer"
    _make_tiny_converted_checkpoint(model_dir)
    transcriber = ParaformerTranscriber(
        str(model_dir), device="cpu", dtype=torch.float32, served_model_name="tiny"
    )
    assert transcriber.model_name == "tiny"
    assert transcriber.frontend.cmvn is not None
    assert transcriber.tokens[3] == "字0"

    audio = _synthetic_wave(0.5)
    result = transcriber.transcribe(audio, sample_rate=16000)
    assert result["task"] == "transcribe" and result["language"] == "zh"
    assert result["duration"] == pytest.approx(0.5)
    assert result["token_num"] == len(result["tokens"])
    assert result["text"] == "".join(transcriber.tokens[i] for i in result["tokens"])
    assert len(result["chunks"]) == 1

    # Resampling path: 8 kHz input gives the same duration and features as 16 kHz.
    audio_8k = audio[::2].copy()
    resampled = transcriber.transcribe(audio_8k, sample_rate=8000)
    assert resampled["duration"] == pytest.approx(0.5, abs=0.01)
    assert resampled["token_num"] == result["token_num"]

    # WAV bytes path.
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((audio * 32767.0).astype("<i2").tobytes())
    from_bytes = transcriber.transcribe_bytes(buffer.getvalue())
    assert from_bytes["text"] == result["text"]

    with pytest.raises(ValueError):
        transcriber.transcribe(np.zeros(0, dtype=np.float32))


class _StubParaformerTranscriber:
    model_name = "paraformer-stub"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, audio, *, sample_rate=16000):
        self.calls.append({"samples": int(audio.size), "rate": sample_rate})
        return {
            "text": "你好世界",
            "tokens": [3, 4],
            "token_num": 2,
            "duration": float(audio.size) / sample_rate,
            "chunks": [],
            "task": "transcribe",
            "language": "zh",
        }


def _make_wav_bytes(seconds: float = 0.2, sr: int = 16000) -> bytes:
    import io
    import wave

    audio = _synthetic_wave(seconds, sr)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((audio * 32767.0).astype("<i2").tobytes())
    return buffer.getvalue()


def test_paraformer_server_endpoint() -> None:
    from fastapi.testclient import TestClient

    from tinyinfer.server.asr_http import create_asr_app

    stub = _StubParaformerTranscriber()
    wav_bytes = _make_wav_bytes()
    with TestClient(create_asr_app(stub)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/models").json()["data"][0]["id"] == "paraformer-stub"

        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", wav_bytes, "audio/wav")},
            data={"model": "paraformer-stub"},
        )
        assert response.status_code == 200
        assert response.json() == {"text": "你好世界"}
        assert stub.calls[-1] == {"samples": 3200, "rate": 16000}

        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", wav_bytes, "audio/wav")},
            data={"response_format": "text"},
        )
        assert response.status_code == 200 and response.text == "你好世界"

        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", wav_bytes, "audio/wav")},
            data={"response_format": "verbose_json"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["task"] == "transcribe" and payload["language"] == "zh"
        assert payload["duration"] == pytest.approx(0.2)
        assert payload["text"] == "你好世界"

        assert (
            client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", wav_bytes, "audio/wav")},
                data={"response_format": "srt"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", b"not a wav", "audio/wav")},
            ).status_code
            == 400
        )


# ---------------------------------------------------------------- real model
_TRANSCRIBERS: dict[tuple[str | None, str], object] = {}


def _require_converted_real_checkpoint() -> None:
    _require_funasr_checkpoint()
    _require_converted_checkpoint()


def _real_paraformer_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def _get_real_transcriber(quantization: str | None = None):
    _require_converted_real_checkpoint()
    from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber

    device, dtype = _real_paraformer_device_and_dtype()
    key = (quantization, str(device))
    transcriber = _TRANSCRIBERS.get(key)
    if transcriber is None:
        transcriber = ParaformerTranscriber(
            PARAFORMER_CONVERTED_PATH,
            device=device,
            dtype=dtype,
            quantization=quantization,
        )
        _TRANSCRIBERS[key] = transcriber
    return transcriber


def _release_transcribers() -> None:
    _TRANSCRIBERS.clear()
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _example_wav_path() -> str:
    return os.path.join(PARAFORMER_MODEL_PATH, "example", "asr_example.wav")


def test_paraformer_real_recognize() -> None:
    _require_converted_real_checkpoint()
    wav_path = _example_wav_path()
    if not os.path.isfile(wav_path):
        pytest.skip("example wav missing")
    expected = "欢迎大家来体验达摩院推出的语音识别模型"
    try:
        transcriber = _get_real_transcriber()
        audio, sr = _read_wav_f32(wav_path)
        result = transcriber.transcribe(audio, sample_rate=sr)
        assert result["text"] == expected
        assert len(result["tokens"]) == 19
        assert result["token_num"] == 19
        assert result["chunks"][0]["token_num"] == 20  # CIF length, one special token filtered
        assert result["duration"] == pytest.approx(audio.size / sr)
        assert len(result["chunks"]) == 1

        # Deterministic and identical through the WAV-bytes path.
        with open(wav_path, "rb") as f:
            from_bytes = transcriber.transcribe_bytes(f.read())
        assert from_bytes["text"] == expected
        assert transcriber.transcribe(audio, sample_rate=sr)["tokens"] == result["tokens"]
    finally:
        _release_transcribers()


def test_paraformer_real_w8a8() -> None:
    _require_converted_real_checkpoint()
    wav_path = _example_wav_path()
    if not os.path.isfile(wav_path):
        pytest.skip("example wav missing")
    try:
        transcriber = _get_real_transcriber("w8a8")
        audio, sr = _read_wav_f32(wav_path)
        result = transcriber.transcribe(audio, sample_rate=sr)
        assert result["text"] == "欢迎大家来体验达摩院推出的语音识别模型"
    finally:
        _release_transcribers()


def test_paraformer_real_matches_funasr_reference() -> None:
    _require_converted_real_checkpoint()
    stubbed_librosa = False
    if "librosa" not in sys.modules:
        import types

        try:
            import librosa  # noqa: F401
        except ImportError:
            sys.modules["librosa"] = types.ModuleType("librosa")
            stubbed_librosa = True
    import yaml

    try:
        from funasr.frontends.wav_frontend import WavFrontend
        from funasr.models.paraformer.model import Paraformer
    except Exception as exc:  # noqa: BLE001 - missing funasr runtime deps
        pytest.skip(f"FunASR reference unavailable: {type(exc).__name__}: {exc}")
    finally:
        # Leave sys.modules clean: later imports (e.g. diffusers) reject a
        # stub module whose __spec__ is None.
        if stubbed_librosa:
            sys.modules.pop("librosa", None)

    from tinyinfer.audio.fbank import ParaformerFrontend, load_cmvn
    from tinyinfer.models.paraformer import ParaformerConfig, ParaformerModel
    from tinyinfer.utils.weights import iter_safetensors

    wav_path = _example_wav_path()
    if not os.path.isfile(wav_path):
        pytest.skip("example wav missing")
    audio, _ = _read_wav_f32(wav_path)
    config = ParaformerConfig.from_pretrained(PARAFORMER_CONVERTED_PATH)
    frontend = ParaformerFrontend.from_dict(
        config.frontend, load_cmvn(os.path.join(PARAFORMER_MODEL_PATH, "am.mvn"))
    )
    feats = frontend(audio)

    with open(os.path.join(PARAFORMER_MODEL_PATH, "config.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    with open(os.path.join(PARAFORMER_MODEL_PATH, "tokens.json"), encoding="utf-8") as f:
        tokens = json.load(f)
    state = torch.load(os.path.join(PARAFORMER_MODEL_PATH, "model.pt"), map_location="cpu", weights_only=True)
    kwargs = dict(raw)
    kwargs["vocab_size"] = len(tokens)
    kwargs["token_list"] = tokens
    kwargs["frontend"] = WavFrontend(cmvn_file=os.path.join(PARAFORMER_MODEL_PATH, "am.mvn"), **raw["frontend_conf"])
    kwargs.pop("frontend_conf")
    reference = Paraformer(**kwargs)
    reference.load_state_dict(state, strict=False)
    reference.eval()

    with torch.no_grad():
        enc_ref, enc_lens = reference.encode(feats[None], torch.tensor([feats.shape[0]]))
        acoustic_ref, token_len_ref, _, _ = reference.calc_predictor(enc_ref, enc_lens)
        logp_ref, _ = reference.cal_decoder_with_predictor(
            enc_ref, enc_lens, acoustic_ref, token_len_ref
        )
        logp_ref = logp_ref[0]
        ref_tokens = [
            int(t) for t in logp_ref.argmax(-1).tolist() if int(t) not in (0, 1, 2)
        ]

    ours = ParaformerModel(config, dtype=torch.float32, device=torch.device("cpu"))
    ours.load_weights(iter_safetensors(PARAFORMER_CONVERTED_PATH))
    ours.eval()
    with torch.no_grad():
        enc_our = ours.encoder(feats)
        acoustic_our, token_num, _, _ = ours.predictor(enc_our)
        out = ours(feats, return_logits=True)

    assert float((enc_our - enc_ref[0]).abs().max()) < 1e-4
    assert token_num == int(float(token_len_ref[0])) == 20
    assert float((acoustic_our - acoustic_ref[0]).abs().max()) < 1e-4
    logp_our = out["logits"].log_softmax(dim=-1)
    assert float((logp_our - logp_ref).abs().max()) < 1e-3
    assert _cosine(logp_our, logp_ref) > 0.9999
    assert out["tokens"] == ref_tokens
    assert "".join(tokens[i] for i in out["tokens"]) == "欢迎大家来体验达摩院推出的语音识别模型"


def test_paraformer_real_server() -> None:
    _require_converted_real_checkpoint()
    wav_path = _example_wav_path()
    if not os.path.isfile(wav_path):
        pytest.skip("example wav missing")
    from fastapi.testclient import TestClient

    from tinyinfer.server.asr_http import create_asr_app

    transcriber = _get_real_transcriber()
    try:
        with TestClient(create_asr_app(transcriber)) as client:
            with open(wav_path, "rb") as f:
                wav_bytes = f.read()
            response = client.post(
                "/v1/audio/transcriptions",
                files={"file": ("asr_example.wav", wav_bytes, "audio/wav")},
                data={"model": transcriber.model_name, "response_format": "json"},
            )
            assert response.status_code == 200, response.text
            assert response.json() == {"text": "欢迎大家来体验达摩院推出的语音识别模型"}
    finally:
        del transcriber
        _release_transcribers()


if __name__ == "__main__":
    import tempfile

    print("run via pytest; executing a quick smoke test")
    test_fbank_edge_cases()
    with tempfile.TemporaryDirectory() as tmp:
        test_apply_cmvn_and_load_cmvn(Path(tmp) / "a")
        test_convert_paraformer_checkpoint(Path(tmp) / "b")
    print("smoke ok")
