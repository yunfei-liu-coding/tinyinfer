"""CosyVoice2 verification: text frontend, tiny models, converter, pipeline, server.

Tests that need the real ``CosyVoice2-0.5B`` checkpoint are skipped when the raw
directory (``TINYINFER_COSYVOICE2_RAW_PATH``, default ``D:\\models\\CosyVoice2-0.5B``)
or the converted directory (``TINYINFER_COSYVOICE2_MODEL_PATH``, default
``D:\\models\\CosyVoice2-tinyinfer``) is missing.
"""
from __future__ import annotations

import gc
import io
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

COSYVOICE2_RAW_PATH = os.environ.get(
    "TINYINFER_COSYVOICE2_RAW_PATH", r"D:\models\CosyVoice2-0.5B"
)
COSYVOICE2_MODEL_PATH = os.environ.get(
    "TINYINFER_COSYVOICE2_MODEL_PATH", r"D:\models\CosyVoice2-tinyinfer"
)
REF_WAV = os.environ.get("TINYINFER_F5_REF_WAV", r"D:\models\F5-TTS-refs\ours_f5_zh.wav")
REF_TEXT = "欢迎使用语音合成系统。今天天气很好。"
PARAFORMER_CONVERTED_PATH = os.environ.get(
    "TINYINFER_PARAFORMER_CONVERTED_PATH", r"D:\models\paraformer-large-tinyinfer"
)


def _require_converted_checkpoint() -> None:
    required = (
        "config.json",
        "llm/model.safetensors",
        "flow/model.safetensors",
        "hift/model.safetensors",
        "speech_tokenizer/model.safetensors",
        "campplus/model.safetensors",
        "tokenizer/vocab.json",
    )
    if not all(os.path.isfile(os.path.join(COSYVOICE2_MODEL_PATH, name)) for name in required):
        pytest.skip(f"converted CosyVoice2 checkpoint not found: {COSYVOICE2_MODEL_PATH}")


def _require_raw_checkpoint() -> None:
    required = ("llm.pt", "flow.pt", "hift.pt", "speech_tokenizer_v2.onnx", "campplus.onnx")
    if not all(os.path.isfile(os.path.join(COSYVOICE2_RAW_PATH, name)) for name in required):
        pytest.skip(f"raw CosyVoice2 checkpoint not found: {COSYVOICE2_RAW_PATH}")


def _require_ref_wav() -> None:
    if not os.path.isfile(REF_WAV):
        pytest.skip(f"reference wav not found: {REF_WAV}")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ------------------------------------------------------------------ text frontend
def test_text_frontend_helpers() -> None:
    from tinyinfer.audio.cosyvoice2_synthesizer import (
        contains_chinese,
        is_only_punctuation,
        remove_bracket,
        replace_blank,
        replace_corner_mark,
        spell_out_number,
    )

    assert contains_chinese("你好abc") and not contains_chinese("hello 123")
    assert replace_blank("你 好 hello world 再 见") == "你好hello world再见"
    assert replace_blank("  你 好  ") == "你好"
    assert replace_corner_mark("x² + y³") == "x平方 + y立方"
    assert remove_bracket("你好（世界）【测试】`代码`——结束") == "你好世界测试代码 结束"
    assert is_only_punctuation("，。！？…—")
    assert not is_only_punctuation("你好。")
    assert spell_out_number("2 apples") == "two apples"
    assert spell_out_number("123") == "one hundred and twenty-three"
    assert spell_out_number("1000") == "one thousand"
    assert spell_out_number("42") == "forty-two"
    assert spell_out_number("no digits") == "no digits"


def test_split_paragraph_and_normalize_text() -> None:
    from tinyinfer.audio.cosyvoice2_synthesizer import normalize_text, split_paragraph

    def tokenize(text: str) -> list[str]:
        return text.split()

    text = "第一句。第二句！第三句？"
    chunks = split_paragraph(text, tokenize, "zh", token_max_n=8, token_min_n=4, merge_len=2)
    assert len(chunks) >= 2
    assert "".join(chunks) == text
    # Short utterances are merged when the last chunk is below merge_len.
    merged = split_paragraph("短。句。", tokenize, "zh", token_max_n=80, token_min_n=60, merge_len=4)
    assert merged == ["短。句。"]
    # Missing trailing punctuation is added; empty input returns [].
    assert split_paragraph("你好", tokenize, "zh") == ["你好。"]
    assert split_paragraph("hello", tokenize, "en") == ["hello."]
    assert split_paragraph("", tokenize, "zh") == []

    zh = normalize_text("你好, 世界。\n今天 天气 很好。", tokenize, split=True)
    assert isinstance(zh, list) and len(zh) >= 1
    assert all("\n" not in chunk for chunk in zh)
    assert "".join(zh).startswith("你好")
    assert normalize_text("hello world", tokenize, split=False) == "hello world"
    assert normalize_text("I have 2 cats.", tokenize, split=False) == "I have two cats."
    assert normalize_text("", tokenize, split=True) == [""]
    assert normalize_text("你好。", tokenize, split=True, text_frontend=False) == ["你好。"]


# ------------------------------------------------------------------ flow tiny
def _tiny_flow_config():
    from tinyinfer.models.cosyvoice2_flow import CosyVoice2FlowConfig

    return CosyVoice2FlowConfig(
        input_size=16,
        output_size=4,
        vocab_size=16,
        spk_embed_dim=8,
        encoder_output_size=16,
        encoder_heads=2,
        encoder_linear_units=24,
        encoder_num_blocks=1,
        encoder_num_up_blocks=1,
        pre_lookahead_len=2,
        decoder_in_channels=16,
        decoder_out_channels=4,
        decoder_channels=(8,),
        decoder_attention_head_dim=4,
        decoder_n_blocks=1,
        decoder_num_mid_blocks=1,
        decoder_num_heads=2,
        n_timesteps=3,
        inference_cfg_rate=0.7,
        rand_noise_frames=64,
    )


def _tiny_flow_model(seed: int = 0):
    from tinyinfer.models.cosyvoice2_flow import CosyVoice2Flow

    torch.manual_seed(seed)
    model = CosyVoice2Flow(_tiny_flow_config(), dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "pos_bias" in name or "norm" in name or "pos_enc" in name:
                continue
            parameter.normal_(0.0, 0.1)
    model.eval()
    return model


def test_flow_tiny_inference() -> None:
    from tinyinfer.models.cosyvoice2_flow import CausalConv1d, RelPositionalEncoding

    model = _tiny_flow_model()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert "rand_noise" in state and tuple(state["rand_noise"].shape) == (1, 4, 64)

    fresh = _tiny_flow_model(seed=1)
    loaded = fresh.load_weights(iter(state.items()))
    assert loaded == set(state)
    fresh.eval()
    with pytest.raises(RuntimeError, match="missing"):
        fresh.load_weights(iter(list(state.items())[1:]))
    with pytest.raises(KeyError):
        fresh.load_weights(iter([*state.items(), ("encoder.nope.weight", torch.zeros(1))]))

    generator = torch.Generator().manual_seed(3)
    token = torch.tensor([[1, 2, 3]])
    prompt_token = torch.tensor([[4, 5]])
    prompt_feat = torch.randn(1, 4, 4, generator=generator)
    embedding = torch.randn(1, 8, generator=generator)
    with torch.no_grad():
        out = fresh.inference(token, prompt_token, prompt_feat, embedding, n_timesteps=3)
        again = model.inference(token, prompt_token, prompt_feat, embedding, n_timesteps=3)
        other = model.inference(token, prompt_token, prompt_feat, embedding, n_timesteps=3, cfg_rate=0.0)
    assert out.shape == (1, 4, 6)  # 5 tokens -> 10 mel frames, 4 prompt frames -> 6 new
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, again)
    assert not torch.allclose(out, other)

    # Relative positional encoding: x * sqrt(d), sin/cos pairs in fp32.
    enc = RelPositionalEncoding(8, max_len=16)
    x = torch.ones(1, 5, 8)
    scaled, pe = enc(x)
    torch.testing.assert_close(scaled, x * (8**0.5))
    assert pe.shape == (1, 5, 8)
    position = torch.arange(5, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, 8, 2, dtype=torch.float32) * -(np.log(10000.0) / 8))
    torch.testing.assert_close(pe[0, :, 0::2], torch.sin(position * div), atol=1e-6, rtol=0)
    torch.testing.assert_close(pe[0, :, 1::2], torch.cos(position * div), atol=1e-6, rtol=0)

    # CausalConv1d only depends on current and past frames.
    conv = CausalConv1d(2, 3, 3)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(3, 2, 3, generator=generator))
        conv.bias.copy_(torch.randn(3, generator=generator))
        a = torch.randn(1, 2, 6, generator=generator)
        b = a.clone()
        b[:, :, -1] += 5.0
        ya, yb = conv(a), conv(b)
    assert ya.shape == (1, 3, 6)
    torch.testing.assert_close(ya[:, :, :-1], yb[:, :, :-1])
    assert not torch.allclose(ya[:, :, -1], yb[:, :, -1])


# ------------------------------------------------------------------ LM tiny
def _tiny_qwen_config():
    from tinyinfer.models.qwen2 import Qwen2Config

    return Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=64,
    )


def _tiny_cosyvoice_lm(seed: int = 0, speech_token_size: int = 16):
    from tinyinfer.models.qwen2 import CosyVoice2LM

    torch.manual_seed(seed)
    model = CosyVoice2LM(
        _tiny_qwen_config(),
        speech_token_size=speech_token_size,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.fill_(1.0)
            else:
                parameter.normal_(0.0, 0.05)
    model.eval()
    return model


def test_qwen2_tiny_forward_and_cache() -> None:
    from tinyinfer.models.qwen2 import KVCache

    model = _tiny_cosyvoice_lm()
    generator = torch.Generator().manual_seed(11)
    text = torch.randint(0, 64, (1, 9), generator=generator)
    with torch.no_grad():
        embeds = model.model.embed_tokens(text)
        full = model.forward_one_step(embeds, 0, None)
        cache = KVCache()
        parts = [model.forward_one_step(embeds[:, :4], 0, cache)]
        for pos in range(4, 9):
            parts.append(model.forward_one_step(embeds[:, pos : pos + 1], pos, cache))
        incremental = torch.cat(parts, dim=1)
        logits = model.llm_decoder(full)
    assert full.shape == (1, 9, 32)
    assert logits.shape == (1, 9, 19)
    torch.testing.assert_close(incremental, full, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(logits).all()


def test_qwen2_tiny_generate() -> None:
    model = _tiny_cosyvoice_lm()
    with torch.no_grad():
        model.llm_decoder.bias.fill_(0.0)
        model.llm_decoder.bias[16] = 50.0  # eos dominates once allowed
        model.llm_decoder.bias[3] = 10.0  # second best token

    prompt_text = torch.tensor([[1, 2, 3, 4]])
    gen_text = torch.tensor([[5, 6]])
    text_ids = torch.cat((prompt_text, gen_text), dim=1)
    prompt_speech = torch.tensor([[7, 8, 9]])

    tokens = model.generate(text_ids, prompt_text.shape[1], prompt_speech, seed=0)
    # min_len = int(2 * 2) = 4: eos is ignored for the first 4 tokens; the 5th
    # step samples eos and stops. Token 3 is picked first, then RAS suppresses
    # repeated top tokens.
    assert len(tokens) == 4
    assert tokens[0] == 3
    assert all(t < 16 for t in tokens)
    assert model.generate(text_ids, prompt_text.shape[1], prompt_speech, seed=0) == tokens

    # Without prompt speech tokens the prompt speech span is simply empty.
    no_speech = model.generate(text_ids, prompt_text.shape[1], torch.zeros(1, 0, dtype=torch.long), seed=0)
    assert len(no_speech) == 4


# ------------------------------------------------------------------ HiFT tiny
def _tiny_hift_config():
    from tinyinfer.models.hift import HiFTConfig

    return HiFTConfig(
        in_channels=8,
        base_channels=16,
        nb_harmonics=2,
        sampling_rate=24000,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        istft_n_fft=8,
        istft_hop_len=2,
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1,),),
        source_resblock_kernel_sizes=(3, 3),
        source_resblock_dilation_sizes=((1,), (1,)),
        f0_cond_channels=8,
    )


def test_hift_tiny_inference() -> None:
    from tinyinfer.models.hift import ConvRNNF0Predictor, HiFTGenerator, ResBlock, Snake

    torch.manual_seed(0)
    config = _tiny_hift_config()
    model = HiFTGenerator(config, device=torch.device("cpu"))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
        # keep Snake alpha away from zero
        for module in model.modules():
            if isinstance(module, Snake):
                module.alpha.fill_(1.0)
    model.eval()

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fresh = HiFTGenerator(config, device=torch.device("cpu"))
    loaded = fresh.load_weights(iter(state.items()))
    assert loaded == set(state)
    assert "stft_window" in state and tuple(state["stft_window"].shape) == (8,)
    fresh.eval()
    with pytest.raises(RuntimeError, match="missing"):
        fresh.load_weights(iter(list(state.items())[1:]))
    with pytest.raises(KeyError):
        fresh.load_weights(iter([*state.items(), ("conv_pre.nope", torch.zeros(1))]))

    generator = torch.Generator().manual_seed(4)
    mel = torch.randn(1, 8, 12, generator=generator)
    with torch.no_grad():
        wav = fresh.inference(mel, seed=5)
        again = model.inference(mel, seed=5)
    hop = int(np.prod(config.upsample_rates)) * config.istft_hop_len
    assert wav.shape == (1, 12 * hop)
    assert torch.isfinite(wav).all()
    assert float(wav.abs().max()) <= config.audio_limit
    torch.testing.assert_close(wav, again)

    # Snake activation formula: x + 1/alpha * sin^2(x * alpha).
    snake = Snake(4)
    with torch.no_grad():
        snake.alpha.copy_(torch.tensor([0.5, 1.0, 2.0, 3.0]))
        x = torch.randn(1, 4, 5, generator=generator)
        expected = x + (1.0 / snake.alpha.view(1, 4, 1)) * torch.sin(x * snake.alpha.view(1, 4, 1)) ** 2
    torch.testing.assert_close(snake(x), expected)

    block = ResBlock(8, 3, (1, 3))
    with torch.no_grad():
        y = block(x[:, :4].repeat(1, 2, 1))
    assert y.shape == (1, 8, 5)

    f0 = ConvRNNF0Predictor(8, 8)
    with torch.no_grad():
        f0_out = f0(mel)
    assert f0_out.shape == (1, 12) and torch.isfinite(f0_out).all() and float(f0_out.min()) >= 0.0


# ------------------------------------------------------------------ converter
def test_convert_hift_weight_norm(tmp_path: Path) -> None:
    from torch.nn.utils.parametrizations import weight_norm

    from tools.convert_cosyvoice2_checkpoint import convert_hift

    class _Mini(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = weight_norm(torch.nn.Conv1d(3, 4, 3))
            self.deconv = weight_norm(torch.nn.ConvTranspose1d(4, 2, 4, 2, 1))
            self.linear = weight_norm(torch.nn.Linear(5, 2))
            self.plain = torch.nn.Conv1d(2, 2, 1)

    torch.manual_seed(0)
    mini = _Mini()
    with torch.no_grad():
        mini.conv.bias.normal_()
        mini.deconv.bias.normal_()
        mini.linear.bias.normal_()
    path = tmp_path / "hift.pt"
    torch.save(mini.state_dict(), path)

    tensors = convert_hift(str(path), n_fft=8)
    assert "stft_window" in tensors and tuple(tensors["stft_window"].shape) == (8,)
    assert not any("parametrizations" in key for key in tensors)
    torch.testing.assert_close(tensors["conv.weight"], mini.conv.weight.detach())
    torch.testing.assert_close(tensors["deconv.weight"], mini.deconv.weight.detach())
    torch.testing.assert_close(tensors["linear.weight"], mini.linear.weight.detach())
    torch.testing.assert_close(tensors["conv.bias"], mini.conv.bias.detach())
    torch.testing.assert_close(tensors["plain.weight"], mini.plain.weight.detach())


def test_convert_llm_and_flow(tmp_path: Path) -> None:
    from tools.convert_cosyvoice2_checkpoint import convert_flow, convert_llm

    llm_path = tmp_path / "llm.pt"
    torch.save(
        {
            "llm_embedding.weight": torch.randn(2, 4),
            "speech_embedding.weight": torch.randn(8, 4),
            "llm_decoder.weight": torch.randn(8, 4),
            "llm_decoder.bias": torch.randn(8),
            "llm.model.model.embed_tokens.weight": torch.randn(16, 4),
            "llm.model.model.layers.0.self_attn.q_proj.weight": torch.randn(4, 4),
            "llm.model.model.norm.weight": torch.ones(4),
            "llm.model.lm_head.weight": torch.randn(16, 4),
        },
        llm_path,
    )
    tensors = convert_llm(str(llm_path))
    assert set(tensors) == {
        "llm_embedding.weight",
        "speech_embedding.weight",
        "llm_decoder.weight",
        "llm_decoder.bias",
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    }
    assert all(v.dtype == torch.float32 for v in tensors.values())

    bad_path = tmp_path / "bad_llm.pt"
    torch.save({"llm.model.other.weight": torch.randn(2, 2)}, bad_path)
    with pytest.raises(KeyError):
        convert_llm(str(bad_path))

    flow_path = tmp_path / "flow.pt"
    torch.save({"input_embedding.weight": torch.randn(8, 4), "encoder.proj.bias": torch.randn(4)}, flow_path)
    flow = convert_flow(str(flow_path))
    assert set(flow) == {"input_embedding.weight", "encoder.proj.bias", "rand_noise"}
    assert tuple(flow["rand_noise"].shape) == (1, 80, 15000)
    generator = torch.Generator().manual_seed(0)
    torch.testing.assert_close(flow["rand_noise"], torch.randn(1, 80, 15000, generator=generator))


# ------------------------------------------------------------------ real checkpoint
def _real_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_cosyvoice2_real_tokenizer_and_campplus() -> None:
    """Speech tokenizer and CAM++ weights match their ONNX graphs via onnxruntime."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    _require_ref_wav()
    ort = pytest.importorskip("onnxruntime")

    from tinyinfer.models.campplus import CAMPPlus, CAMPPlusConfig
    from tinyinfer.models.s3tokenizer import SpeechTokenizerV2, SpeechTokenizerV2Config
    from tinyinfer.server.whisper_http import decode_wav_bytes
    from tinyinfer.utils.weights import iter_safetensors

    with open(REF_WAV, "rb") as f:
        wave16, sr = decode_wav_bytes(f.read(), target_rate=16000)
    assert sr == 16000
    wave = torch.from_numpy(wave16)
    device = torch.device("cpu")

    tokenizer = SpeechTokenizerV2(SpeechTokenizerV2Config(), dtype=torch.float32, device=device)
    tokenizer.load_weights(
        iter_safetensors(os.path.join(COSYVOICE2_MODEL_PATH, "speech_tokenizer"))
    )
    tokenizer.eval()
    mel = tokenizer.mel_spectrogram(wave[None])
    assert mel.shape[:2] == (1, 128)
    assert mel.shape[2] == (wave16.size + 480000) // 160
    ours = tokenizer.encode_mel(mel)[0].numpy()
    sess = ort.InferenceSession(
        os.path.join(COSYVOICE2_RAW_PATH, "speech_tokenizer_v2.onnx"),
        providers=["CPUExecutionProvider"],
    )
    ref = sess.run(
        None, {"feats": mel.numpy(), "feats_length": np.array([mel.shape[2]], dtype=np.int32)}
    )[0][0]
    assert ours.shape == ref.shape and ours.size > 0
    assert np.array_equal(ours, ref), f"{(ours != ref).sum()} mismatched tokens"

    campplus = CAMPPlus(CAMPPlusConfig(), dtype=torch.float32, device=device)
    campplus.load_weights(iter_safetensors(os.path.join(COSYVOICE2_MODEL_PATH, "campplus")))
    campplus.eval()
    feat = campplus.extract_fbank(wave)
    assert feat.shape == (1 + (wave16.size - 400) // 160, 80)
    emb_ours = campplus.embed_fbank(feat)[0].numpy()
    sess = ort.InferenceSession(
        os.path.join(COSYVOICE2_RAW_PATH, "campplus.onnx"), providers=["CPUExecutionProvider"]
    )
    emb_ref = sess.run(None, {sess.get_inputs()[0].name: feat[None].numpy()})[0][0]
    assert emb_ours.shape == emb_ref.shape == (192,)
    assert _cosine(emb_ours, emb_ref) > 0.999
    assert float(np.abs(emb_ours - emb_ref).max()) < 5e-2
    # embed() runs the same path on raw waveforms.
    torch.testing.assert_close(campplus.embed(wave), campplus.embed_fbank(feat), atol=1e-5, rtol=1e-5)


def test_cosyvoice2_real_llm_matches_transformers() -> None:
    """Qwen2.5-0.5B speech LM hidden states match transformers Qwen2ForCausalLM."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    if not os.path.isfile(os.path.join(COSYVOICE2_RAW_PATH, "CosyVoice-BlankEN", "config.json")):
        pytest.skip("CosyVoice-BlankEN reference model missing")
    transformers = pytest.importorskip("transformers")

    from tinyinfer.models.qwen2 import CosyVoice2LM, Qwen2Config
    from tinyinfer.utils.weights import iter_safetensors

    torch.manual_seed(0)
    config = Qwen2Config.from_pretrained(COSYVOICE2_MODEL_PATH)
    model = CosyVoice2LM(
        config, speech_token_size=6561, dtype=torch.float32, device=torch.device("cpu")
    )
    model.load_weights(iter_safetensors(os.path.join(COSYVOICE2_MODEL_PATH, "llm")))
    model.eval()

    hf = transformers.Qwen2ForCausalLM.from_pretrained(
        os.path.join(COSYVOICE2_RAW_PATH, "CosyVoice-BlankEN"), torch_dtype=torch.float32
    )
    llm_state = torch.load(
        os.path.join(COSYVOICE2_RAW_PATH, "llm.pt"), map_location="cpu", weights_only=True
    )
    hf.load_state_dict(
        {
            key[len("llm.model.") :]: value.float()
            for key, value in llm_state.items()
            if key.startswith("llm.model.")
        },
        strict=True,
    )
    hf.eval()

    generator = torch.Generator().manual_seed(1)
    text = torch.randint(0, 150000, (1, 10), generator=generator)
    speech = torch.randint(0, 6561, (1, 6), generator=generator)
    with torch.no_grad():
        embeds = torch.cat(
            (
                model.llm_embedding.weight[0].reshape(1, 1, -1),
                model.model.embed_tokens(text),
                model.llm_embedding.weight[1].reshape(1, 1, -1),
                model.speech_embedding(speech),
            ),
            dim=1,
        )
        ref_hidden = hf(inputs_embeds=embeds, output_hidden_states=True).hidden_states[-1]
        our_hidden = model.forward_one_step(embeds, 0, None)
    assert our_hidden.shape == ref_hidden.shape == (1, 18, config.hidden_size)
    assert float((our_hidden - ref_hidden).abs().max()) < 1e-3
    del model, hf
    _release_cuda()


def test_cosyvoice2_real_synthesizer_and_server() -> None:
    _require_converted_checkpoint()
    _require_ref_wav()
    from fastapi.testclient import TestClient

    from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer
    from tinyinfer.server.tts_http import create_tts_app

    device, dtype = _real_device_and_dtype()
    try:
        synth = CosyVoice2Synthesizer(
            COSYVOICE2_MODEL_PATH,
            device=device,
            dtype=dtype,
            served_model_name="cosyvoice2",
            ref_audio=REF_WAV,
            ref_text=REF_TEXT,
        )
        assert synth.voices == ["default"] and synth.sample_rate == 24000
        voice = synth._voices["default"]
        assert voice.prompt_feat.shape[0] == 1 and voice.prompt_feat.shape[2] == 80
        assert voice.prompt_feat.shape[1] == 2 * voice.speech_token.shape[0]
        assert voice.embedding.shape == (1, 192)

        audio, sr = synth.synthesize("你好，世界。", seed=0)
        assert sr == 24000 and audio.dtype == np.float32
        duration = audio.size / sr
        assert 0.3 < duration < 8.0
        assert np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 0.01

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
            assert client.get("/v1/models").json()["data"][0]["id"] == "cosyvoice2"
            assert [v["id"] for v in client.get("/v1/audio/voices").json()["data"]] == ["default"]
            response = client.post(
                "/v1/audio/speech",
                json={"model": "cosyvoice2", "input": "你好。", "voice": "default", "seed": 0},
            )
            assert response.status_code == 200, response.text
            assert response.content[:4] == b"RIFF"
            with wave.open(io.BytesIO(response.content), "rb") as w:
                assert w.getframerate() == 24000 and w.getnframes() > 2400
        del synth
    finally:
        _release_cuda()


def test_cosyvoice2_real_w8a8() -> None:
    _require_converted_checkpoint()
    _require_ref_wav()
    from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer

    device, _ = _real_device_and_dtype()
    try:
        synth = CosyVoice2Synthesizer(
            COSYVOICE2_MODEL_PATH,
            device=device,
            dtype=torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32,
            quantization="w8a8",
            ref_audio=REF_WAV,
            ref_text=REF_TEXT,
        )
        assert synth.llm.quantize_weights() == 169
        audio, sr = synth.synthesize("你好，世界。", seed=0)
        assert sr == 24000 and audio.size > 0 and np.isfinite(audio).all()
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
