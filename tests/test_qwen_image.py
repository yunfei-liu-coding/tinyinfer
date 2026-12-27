"""Qwen-Image 2.1-Turbo verification: tiny models vs official code, converter, pipeline, server.

Tiny (synthetic) models are compared against diffusers / transformers in fp32;
the converter and the HTTP server are tested on a fake checkpoint directory.
Tests that need the real ``Qwen-Image-2.1-Turbo`` checkpoint are skipped when the
raw directory (``TINYINFER_QWEN_IMAGE_RAW_PATH``, default
``D:\\models\\Qwen-Image-2.1-Turbo``) or the converted directory
(``TINYINFER_QWEN_IMAGE_MODEL_PATH``, default
``D:\\models\\Qwen-Image-2.1-Turbo-tinyinfer-w8a8``) is missing.
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import sys
from pathlib import Path

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

QWEN_IMAGE_RAW_PATH = os.environ.get(
    "TINYINFER_QWEN_IMAGE_RAW_PATH", r"D:\models\Qwen-Image-2.1-Turbo"
)
QWEN_IMAGE_MODEL_PATH = os.environ.get(
    "TINYINFER_QWEN_IMAGE_MODEL_PATH", r"D:\models\Qwen-Image-2.1-Turbo-tinyinfer-w8a8"
)

# Tiny architectures (head_dim 32 because tinyops.attention_prefill only supports
# 32/64/72/128/256; axes_dims_rope sums to attention_head_dim).
TINY_TEXT = {
    "vocab_size": 512,  # byte-level tiny tokenizer (256 bytes + specials)
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 1024,
}
TINY_DIT = {
    "patch_size": 1,
    "in_channels": 8,
    "out_channels": 8,
    "num_layers": 2,
    "attention_head_dim": 32,
    "num_attention_heads": 2,
    "context_in_dim": 16,
    "mlp_ratio": 2,
    "axes_dims_rope": (8, 12, 12),
    "eps": 1e-6,
    "causal_condition": True,
}
TINY_VAE = {
    "z_dim": 8,
    "decoder_base_dim": 8,
    "dim_mult": [1, 2, 2],
    "num_res_blocks": 1,
    "temperal_downsample": [False, True],
    "out_channels": 4,
    "is_residual": True,
    "latents_mean": [0.1, -0.2, 0.3, 0.4, 0.5, -0.6, 0.7, -0.8],
    "latents_std": [1.5, 1.2, 0.8, 1.1, 1.3, 0.9, 1.0, 1.4],
}
TINY_SIGMAS = [1.0, 0.75, 0.5, 0.25]
TINY_VAE_SCALE = 4  # 2 ** (len(dim_mult) - 1)


def _require_converted_checkpoint() -> None:
    required = (
        "config.json",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/model.safetensors",
        "processor/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(QWEN_IMAGE_MODEL_PATH, name)) for name in required):
        pytest.skip(f"converted Qwen-Image checkpoint not found: {QWEN_IMAGE_MODEL_PATH}")


def _require_raw_checkpoint() -> None:
    required = (
        "model_index.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "processor/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(QWEN_IMAGE_RAW_PATH, name)) for name in required):
        pytest.skip(f"raw Qwen-Image checkpoint not found: {QWEN_IMAGE_RAW_PATH}")
    if not any(
        name.endswith(".safetensors") for name in os.listdir(os.path.join(QWEN_IMAGE_RAW_PATH, "transformer"))
    ):
        pytest.skip(f"raw transformer shards missing: {QWEN_IMAGE_RAW_PATH}")


def _cosine(a, b) -> float:
    a = torch.as_tensor(a, dtype=torch.float64).reshape(-1)
    b = torch.as_tensor(b, dtype=torch.float64).reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _best_cuda_device() -> tuple[str, int]:
    """Pick the GPU with the most memory (returns (device, total bytes))."""
    best = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    return f"cuda:{best}", int(torch.cuda.get_device_properties(best).total_memory)


# ------------------------------------------------------------------ tiny model helpers
def _tiny_dit(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.qwen_image21 import QwenImage21Config, QwenImage21Transformer

    torch.manual_seed(seed)
    model = QwenImage21Transformer(QwenImage21Config.from_dict(TINY_DIT), dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("text_norm.weight"):
                param.uniform_(-0.1, 0.1)
            elif name.endswith(("norm_q.weight", "norm_k.weight")):
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.2)
    model.eval()
    return model


def _tiny_text(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

    torch.manual_seed(seed)
    model = Qwen3VLTextModel(Qwen3VLTextConfig.from_dict(TINY_TEXT), dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.05)
    model.eval()
    return model


def _tiny_vae(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.qwen_image_vae import QwenImageVAEConfig, QwenImageVAEDecoder

    torch.manual_seed(seed)
    model = QwenImageVAEDecoder(QwenImageVAEConfig.from_dict(TINY_VAE), dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "gamma" in name:
                param.fill_(1.0)
            elif name.endswith("weight"):
                param.normal_(0.0, 0.1)
            else:
                param.zero_()
    model.eval()
    return model


# ------------------------------------------------------------------ tiny parity tests
def test_dit_tiny_matches_diffusers() -> None:
    """Tiny DiT: prefill, prefix-extract and cached decode match diffusers exactly."""
    diffusers = pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    ours = _tiny_dit()
    ref = diffusers.QwenImage21Transformer2DModel(
        patch_size=TINY_DIT["patch_size"],
        in_channels=TINY_DIT["in_channels"],
        out_channels=TINY_DIT["out_channels"],
        num_layers=TINY_DIT["num_layers"],
        attention_head_dim=TINY_DIT["attention_head_dim"],
        num_attention_heads=TINY_DIT["num_attention_heads"],
        context_in_dim=TINY_DIT["context_in_dim"],
        mlp_ratio=TINY_DIT["mlp_ratio"],
        axes_dims_rope=TINY_DIT["axes_dims_rope"],
        eps=TINY_DIT["eps"],
        causal_condition=True,
    )
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not missing and not unexpected
    ref.eval()

    torch.manual_seed(1)
    batch, text_len, height, width = 1, 5, 4, 2
    tokens = height * width
    latents = torch.randn(batch, tokens, TINY_DIT["in_channels"])
    text = torch.randn(batch, text_len, TINY_DIT["context_in_dim"])
    timestep = torch.tensor([0.7])
    img_shapes = [[(1, height, width)]]
    img_mask = torch.cat(
        [torch.zeros(batch, text_len, dtype=torch.bool), torch.ones(batch, tokens // 4, dtype=torch.bool)],
        dim=1,
    )
    with torch.no_grad():
        ref_prefill = ref(latents, text, timestep, img_shapes, img_mask, return_dict=False)[0][:, -tokens:]
        our_prefill = ours(latents, text, timestep, (height, width))
        torch.testing.assert_close(our_prefill, ref_prefill, atol=2e-4, rtol=2e-4)

        ref_cache = QwenImage21KVCache(len(ref.transformer_blocks))
        ref_step0 = ref(
            latents, text, timestep, img_shapes, img_mask,
            kv_cache=ref_cache, kv_cache_mode="extract", return_dict=False,
        )[0][:, -tokens:]
        ref_step1 = ref(
            latents, text, torch.tensor([0.3]), img_shapes, img_mask,
            kv_cache=ref_cache, kv_cache_mode="cached", return_dict=False,
        )[0]

        our_cache = [[None, None] for _ in range(len(ours.transformer_blocks))]
        our_step0 = ours(latents, text, timestep, (height, width), kv_cache=our_cache, kv_mode="extract")
        our_step1 = ours(
            latents, text, torch.tensor([0.3]), (height, width), kv_cache=our_cache, kv_mode="cached"
        )
        torch.testing.assert_close(our_step0, ref_step0, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(our_step1, ref_step1, atol=2e-4, rtol=2e-4)

        # The cached step equals a full prefill at the same timestep (text rows use t = 0).
        our_full_step1 = ours(latents, text, torch.tensor([0.3]), (height, width))
        torch.testing.assert_close(our_step1, our_full_step1, atol=2e-4, rtol=2e-4)

        # Different text lengths / non-square grids keep the same equivalence.
        latents2 = torch.randn(batch, 8, TINY_DIT["in_channels"])
        text2 = torch.randn(batch, 9, TINY_DIT["context_in_dim"])
        full2 = ours(latents2, text2, torch.tensor([0.4]), (4, 2))
        cache2 = [[None, None] for _ in range(len(ours.transformer_blocks))]
        ours(latents2, text2, torch.tensor([0.4]), (4, 2), kv_cache=cache2, kv_mode="extract")
        cached2 = ours(latents2, text2, torch.tensor([0.9]), (4, 2), kv_cache=cache2, kv_mode="cached")
        torch.testing.assert_close(
            cached2, ours(latents2, text2, torch.tensor([0.9]), (4, 2)), atol=2e-4, rtol=2e-4
        )
        assert full2.shape == (1, 8, 8)


def test_dit_tiny_w8a8_and_strict_loading() -> None:
    from tinyinfer.models.qwen_image21 import QwenImage21Config, QwenImage21Transformer

    model = _tiny_dit()
    torch.manual_seed(2)
    latents = torch.randn(1, 16, TINY_DIT["in_channels"])
    text = torch.randn(1, 4, TINY_DIT["context_in_dim"])
    timestep = torch.tensor([0.5])
    with torch.no_grad():
        reference = model(latents, text, timestep, (4, 4))

    quantized = QwenImage21Transformer(
        QwenImage21Config.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
    )
    quantized.load_weights(model.state_dict().items())
    count = quantized.quantize_weights()
    from tinyinfer.layers.linear import LinearBase

    linears = [m for m in quantized.modules() if isinstance(m, LinearBase)]
    assert count == len(linears) > 0
    assert all(m.is_quantized and m.weight is None for m in linears)
    quantized.eval()
    with torch.no_grad():
        out = quantized(latents, text, timestep, (4, 4))
    assert _cosine(out, reference) > 0.98

    # Pre-quantized tensors (int8 weight + weight_scale) load without bfloat16 weights.
    prequant = QwenImage21Transformer(
        QwenImage21Config.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
    )
    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith(".weight") and value.ndim == 2 and name not in ("img_in.weight",):
            import tinyops

            weight_q, scale = tinyops.quantize_per_channel(value.contiguous())
            tensors[name] = weight_q
            tensors[name[: -len("weight")] + "weight_scale"] = scale
        else:
            tensors[name] = value
    prequant.load_weights(tensors.items())
    assert prequant.img_in.weight is not None and not prequant.img_in.is_quantized

    # Strict loading: unexpected keys and missing keys raise.
    bad = dict(model.state_dict())
    bad["nonexistent.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        QwenImage21Transformer(QwenImage21Config.from_dict(TINY_DIT)).load_weights(bad.items())
    partial = {k: v for k, v in model.state_dict().items() if k != "proj_out.weight"}
    with pytest.raises(RuntimeError):
        QwenImage21Transformer(QwenImage21Config.from_dict(TINY_DIT)).load_weights(partial.items())


def test_text_tower_tiny_matches_transformers() -> None:
    transformers = pytest.importorskip("transformers")
    ours = _tiny_text()
    hf_config = transformers.Qwen3VLTextConfig(
        vocab_size=TINY_TEXT["vocab_size"],
        hidden_size=TINY_TEXT["hidden_size"],
        intermediate_size=TINY_TEXT["intermediate_size"],
        num_hidden_layers=TINY_TEXT["num_hidden_layers"],
        num_attention_heads=TINY_TEXT["num_attention_heads"],
        num_key_value_heads=TINY_TEXT["num_key_value_heads"],
        head_dim=TINY_TEXT["head_dim"],
        rms_norm_eps=TINY_TEXT["rms_norm_eps"],
        rope_theta=TINY_TEXT["rope_theta"],
        max_position_embeddings=TINY_TEXT["max_position_embeddings"],
        hidden_act="silu",
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    ref = transformers.Qwen3VLTextModel(hf_config)
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert missing == ["norm.weight"] and not unexpected
    ref.eval()

    torch.manual_seed(3)
    ids = torch.randint(0, TINY_TEXT["vocab_size"], (1, 11))
    # transformers 5.x ties hidden_states[-1] to the final RMSNorm output; the
    # Qwen-Image pipeline neutralizes the norm with a forward hook to read the
    # last decoder layer output, which is what our model returns.
    handle = ref.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.no_grad():
            ref_hidden = ref(ids, output_hidden_states=True).hidden_states[-1]
            our_hidden = ours(ids)
    finally:
        handle.remove()
    torch.testing.assert_close(our_hidden, ref_hidden, atol=2e-4, rtol=2e-4)

    batch_ids = torch.randint(0, TINY_TEXT["vocab_size"], (3, 6))
    handle = ref.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.no_grad():
            ref_batch = ref(batch_ids, output_hidden_states=True).hidden_states[-1]
            our_batch = ours(batch_ids)
    finally:
        handle.remove()
    torch.testing.assert_close(our_batch, ref_batch, atol=2e-4, rtol=2e-4)


def test_vae_tiny_matches_diffusers() -> None:
    diffusers = pytest.importorskip("diffusers")
    ours = _tiny_vae()
    ref = diffusers.AutoencoderKLQwenImage21(
        base_dim=TINY_VAE["decoder_base_dim"],
        decoder_base_dim=TINY_VAE["decoder_base_dim"],
        z_dim=TINY_VAE["z_dim"],
        dim_mult=TINY_VAE["dim_mult"],
        num_res_blocks=TINY_VAE["num_res_blocks"],
        temperal_downsample=TINY_VAE["temperal_downsample"],
        in_channels=4,
        out_channels=TINY_VAE["out_channels"],
        is_residual=TINY_VAE["is_residual"],
        latents_mean=TINY_VAE["latents_mean"],
        latents_std=TINY_VAE["latents_std"],
    )
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected
    # Only the encoder half and the temporal upsampler convolutions are unused for one frame.
    assert all(
        key.startswith(("encoder.", "quant_conv.")) or ".time_conv." in key for key in missing
    )
    ref.eval()

    torch.manual_seed(4)
    for shape in ((1, TINY_VAE["z_dim"], 4, 3), (2, TINY_VAE["z_dim"], 5, 5)):
        z = torch.randn(*shape)
        with torch.no_grad():
            ref_out = ref.decode(z.unsqueeze(2), return_dict=False)[0][:, :, 0]
            our_out = ours.decode(z)
        assert our_out.shape == ref_out.shape == (shape[0], 4, shape[2] * TINY_VAE_SCALE, shape[3] * TINY_VAE_SCALE)
        torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)

    # bf16 path: the chunked fp32 normalization matches the unchunked reference
    # (300 * 300 spatial positions span two chunks of 65536).
    from tinyinfer.models.qwen_image_vae import QwenImage21RMSNorm

    torch.manual_seed(5)
    norm = QwenImage21RMSNorm(4, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.gamma.uniform_(0.5, 1.5)
        x = torch.randn(1, 4, 300, 300, dtype=torch.bfloat16)
        expected = (
            torch.nn.functional.normalize(x.float(), dim=1).to(torch.bfloat16)
            * norm.scale
            * norm.gamma.view(-1, 1, 1)
        )
        actual = norm(x)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


# ------------------------------------------------------------------ fake checkpoint
def _build_tiny_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {"<unk>": 0}
    for index, char in enumerate(alphabet):
        vocab[char] = index + 1
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tokenizer.save(str(path))


def _build_tiny_source(root: Path) -> None:
    from safetensors.torch import save_file

    for sub in ("transformer", "text_encoder", "vae", "processor"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline", "sample_sigmas": TINY_SIGMAS}), encoding="utf-8"
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps({**TINY_DIT, "axes_dims_rope": list(TINY_DIT["axes_dims_rope"])}), encoding="utf-8"
    )
    (root / "text_encoder" / "config.json").write_text(
        json.dumps({"text_config": TINY_TEXT}), encoding="utf-8"
    )
    (root / "vae" / "config.json").write_text(json.dumps(TINY_VAE), encoding="utf-8")
    _build_tiny_tokenizer(root / "processor" / "tokenizer.json")

    dit = _tiny_dit()
    save_file(
        {k: v.to(torch.bfloat16) for k, v in dit.state_dict().items()},
        str(root / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    text = _tiny_text()
    text_state = {f"model.language_model.{k}": v.to(torch.bfloat16) for k, v in text.state_dict().items()}
    text_state["model.language_model.norm.weight"] = torch.ones(
        TINY_TEXT["hidden_size"], dtype=torch.bfloat16
    )
    text_state["lm_head.weight"] = torch.zeros(
        TINY_TEXT["vocab_size"], TINY_TEXT["hidden_size"], dtype=torch.bfloat16
    )
    text_state["model.visual.merger.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(text_state, str(root / "text_encoder" / "model.safetensors"))
    vae = _tiny_vae()
    vae_state = {k: v.to(torch.bfloat16) for k, v in vae.state_dict().items()}
    vae_state["decoder.up_blocks.0.upsampler.time_conv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    vae_state["encoder.conv_in.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    vae_state["quant_conv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(vae_state, str(root / "vae" / "diffusion_pytorch_model.safetensors"))


@pytest.fixture(scope="module")
def tiny_converted(tmp_path_factory) -> Path:
    from tools.convert_qwen_image_checkpoint import convert

    base = tmp_path_factory.mktemp("qwen_image")
    source = base / "source"
    output = base / "converted"
    _build_tiny_source(source)
    convert(str(source), str(output), quantize=None)
    return output


@pytest.fixture(scope="module")
def tiny_converted_w8a8(tmp_path_factory, tiny_converted) -> Path:
    from tools.convert_qwen_image_checkpoint import convert

    output = tiny_converted.parent / "converted-w8a8"
    convert(str(tiny_converted.parent / "source"), str(output), quantize="w8a8")
    return output


def test_convert_tiny_checkpoint(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from safetensors import safe_open

    config = json.loads((tiny_converted / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "qwen_image21"
    assert config["sample_sigmas"] == TINY_SIGMAS
    assert config["vae_scale_factor"] == TINY_VAE_SCALE
    assert config["latent_channels"] == TINY_VAE["z_dim"]
    assert config["quantization"] is None
    assert config["text_encoder"]["hidden_size"] == TINY_TEXT["hidden_size"]
    assert config["transformer"]["num_layers"] == TINY_DIT["num_layers"]
    assert config["vae"]["latents_std"] == TINY_VAE["latents_std"]
    assert (tiny_converted / "processor" / "tokenizer.json").is_file()

    def keys(directory: str) -> dict[str, str]:
        with safe_open(os.path.join(directory, "model.safetensors"), framework="pt", device="cpu") as f:
            return {name: f.get_slice(name).get_dtype() for name in f.keys()}  # noqa: SIM118

    text_keys = keys(str(tiny_converted / "text_encoder"))
    assert "embed_tokens.weight" in text_keys
    assert not any(k.startswith(("model.", "lm_head", "visual")) for k in text_keys)
    assert not any(k.endswith("norm.weight") and k == "norm.weight" for k in text_keys)
    assert "layers.0.self_attn.q_norm.weight" in text_keys

    vae_keys = keys(str(tiny_converted / "vae"))
    assert "post_quant_conv.weight" in vae_keys
    assert not any(k.startswith(("encoder.", "quant_conv.")) for k in vae_keys)
    assert not any(".time_conv." in k for k in vae_keys)

    w8a8_keys = keys(str(tiny_converted_w8a8 / "transformer"))
    assert w8a8_keys["img_in.weight"] == "I8"
    assert w8a8_keys["img_in.weight_scale"] == "F32"
    assert w8a8_keys["txt_in.text_norm.weight"] == "BF16"
    assert w8a8_keys["transformer_blocks.0.attn.norm_q.weight"] == "BF16"
    w8a8_config = json.loads((tiny_converted_w8a8 / "config.json").read_text(encoding="utf-8"))
    assert w8a8_config["quantization"] == "w8a8"
    w8a8_text = keys(str(tiny_converted_w8a8 / "text_encoder"))
    assert w8a8_text["embed_tokens.weight"] == "BF16"
    assert w8a8_text["layers.0.mlp.gate_proj.weight"] == "I8"
    assert w8a8_text["layers.0.mlp.gate_proj.weight_scale"] == "F32"
    w8a8_vae = keys(str(tiny_converted_w8a8 / "vae"))
    assert w8a8_vae["post_quant_conv.weight"] == "BF16"

    with pytest.raises(FileNotFoundError):
        from tools.convert_qwen_image_checkpoint import convert

        convert(str(tiny_converted.parent / "missing"), str(tiny_converted.parent / "x"))
    with pytest.raises(ValueError):
        from tools.convert_qwen_image_checkpoint import convert

        convert(str(tiny_converted.parent / "source"), str(tiny_converted.parent / "y"), quantize="int4")


# ------------------------------------------------------------------ tiny pipeline
def _tiny_synthesizer(path: Path, **kwargs):
    from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

    return QwenImageSynthesizer(str(path), device="cpu", dtype=torch.float32, **kwargs)


def test_synthesizer_tiny_generate(tiny_converted: Path) -> None:
    synth = _tiny_synthesizer(tiny_converted)
    assert synth.model_name == "converted"
    assert synth.quantization is None
    assert synth.sigmas == TINY_SIGMAS

    images = synth.generate("a tiny cat", height=16, width=16, seed=7)
    assert len(images) == 1
    image = images[0]
    assert image.size == (16, 16) and image.mode == "RGBA"

    # Same seed -> identical pixels; different seed -> different pixels.
    again = synth.generate("a tiny cat", height=16, width=16, seed=7)[0]
    assert image.tobytes() == again.tobytes()
    other = synth.generate("a tiny cat", height=16, width=16, seed=8)[0]
    assert image.tobytes() != other.tobytes()

    # num_images uses seed + i; sizes are floored to a multiple of 2 * vae_scale_factor.
    pair = synth.generate("a tiny cat", height=24, width=33, seed=5, num_images=2)
    assert len(pair) == 2
    assert pair[0].size == (32, 24) and pair[1].size == (32, 24)
    assert pair[0].tobytes() != pair[1].tobytes()
    assert synth.generate("a tiny cat", height=24, width=32, seed=5)[0].tobytes() == pair[0].tobytes()

    # KV cache off gives a numerically close result.
    cached = synth.generate("a tiny cat", height=16, width=16, seed=7, use_kv_cache=True)[0]
    uncached = synth.generate("a tiny cat", height=16, width=16, seed=7, use_kv_cache=False)[0]
    assert _cosine(
        torch.frombuffer(bytearray(cached.tobytes()), dtype=torch.uint8),
        torch.frombuffer(bytearray(uncached.tobytes()), dtype=torch.uint8),
    ) > 0.99

    # Explicit latents override the noise.
    embeds = synth.encode_prompt("a tiny cat")
    assert embeds.shape[0] == 1 and embeds.shape[2] == TINY_TEXT["hidden_size"]
    latents = torch.zeros(1, 16, TINY_VAE["z_dim"])
    final, shape = synth.sample_latents(embeds, 16, 16, latents=latents)
    assert shape == (4, 4) and final.shape == (1, 16, TINY_VAE["z_dim"])

    for kwargs in (
        {"height": 0, "width": 16},
        {"height": 16, "width": -8},
        {"height": 4, "width": 16},
        {"height": 16, "width": 16, "num_images": 0},
    ):
        with pytest.raises(ValueError):
            synth.generate("a tiny cat", **kwargs)
    with pytest.raises(TypeError):
        synth.generate(123)  # type: ignore[arg-type]


def test_synthesizer_tiny_w8a8(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

    float_synth = _tiny_synthesizer(tiny_converted)
    quant_synth = QwenImageSynthesizer(
        str(tiny_converted_w8a8), device="cpu", dtype=torch.float32
    )
    assert quant_synth.quantization == "w8a8"
    embeds_float = float_synth.encode_prompt("a tiny cat")
    embeds_quant = quant_synth.encode_prompt("a tiny cat")
    assert _cosine(embeds_float, embeds_quant) > 0.99

    latents = torch.randn(1, 16, TINY_VAE["z_dim"], generator=torch.Generator().manual_seed(0))
    out_float, _ = float_synth.sample_latents(embeds_float, 16, 16, latents=latents.clone())
    out_quant, _ = quant_synth.sample_latents(embeds_quant, 16, 16, latents=latents.clone())
    assert _cosine(out_float, out_quant) > 0.95

    # On-the-fly quantization from the float checkpoint matches the pre-quantized one.
    inline = QwenImageSynthesizer(
        str(tiny_converted), device="cpu", dtype=torch.float32, quantization="w8a8"
    )
    assert inline.quantization == "w8a8"
    out_inline, _ = inline.sample_latents(
        inline.encode_prompt("a tiny cat"), 16, 16, latents=latents.clone()
    )
    assert _cosine(out_quant, out_inline) > 0.999

    image = quant_synth.generate("a tiny cat", height=16, width=16, seed=1)[0]
    assert image.size == (16, 16) and image.mode == "RGBA"


# ------------------------------------------------------------------ HTTP server
def test_image_http_tiny(tiny_converted: Path) -> None:
    from fastapi.testclient import TestClient
    from PIL import Image

    from tinyinfer.server.image_http import create_image_app, parse_size

    assert parse_size("auto") == (1024, 1024)
    assert parse_size("512x256") == (256, 512)
    for bad in ("", "abc", "512", "0x512", "100x100", "512x-32"):
        with pytest.raises(ValueError):
            parse_size(bad)

    synth = _tiny_synthesizer(tiny_converted)
    app = create_image_app(synth)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        models = client.get("/v1/models").json()
        assert models["data"][0]["id"] == "converted"

        response = client.post(
            "/v1/images/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "seed": 3},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["data"] and "b64_json" in payload["data"][0]
        image = Image.open(io.BytesIO(base64.b64decode(payload["data"][0]["b64_json"])))
        assert image.size == (32, 32) and image.mode == "RGBA"
        assert image.format == "PNG"

        # Same seed -> same bytes; n=2 -> two different images.
        repeat = client.post(
            "/v1/images/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "seed": 3, "model": "anything"},
        ).json()
        assert repeat["data"][0]["b64_json"] == payload["data"][0]["b64_json"]
        pair = client.post(
            "/v1/images/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "seed": 3, "n": 2},
        ).json()
        assert len(pair["data"]) == 2
        assert pair["data"][0]["b64_json"] == payload["data"][0]["b64_json"]
        assert pair["data"][1]["b64_json"] != payload["data"][0]["b64_json"]

        png = client.post(
            "/v1/images/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "seed": 3, "response_format": "png"},
        )
        assert png.status_code == 200
        assert png.headers["content-type"] == "image/png"
        assert png.content == base64.b64decode(payload["data"][0]["b64_json"])

        assert client.post("/v1/images/generations", json={"prompt": "   "}).status_code == 400
        assert client.post("/v1/images/generations", json={"prompt": "x", "size": "100x100"}).status_code == 400
        assert client.post("/v1/images/generations", json={"prompt": "x", "n": 0}).status_code == 400
        assert client.post("/v1/images/generations", json={"prompt": "x", "n": 5}).status_code == 400
        assert (
            client.post(
                "/v1/images/generations", json={"prompt": "x", "response_format": "url"}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/images/generations", json={"prompt": "x", "response_format": "png", "n": 2}
            ).status_code
            == 400
        )
    del synth, app
    _release_cuda()


# ------------------------------------------------------------------ real checkpoint
def _raw_text_config(layers: int | None = None) -> dict:
    with open(
        os.path.join(QWEN_IMAGE_RAW_PATH, "text_encoder", "config.json"), encoding="utf-8"
    ) as f:
        raw = json.load(f)
    text_config = dict(raw.get("text_config", raw))
    if layers is not None:
        text_config["num_hidden_layers"] = layers
    return text_config


def test_qwen_image_real_vae_matches_diffusers() -> None:
    """Real VAE decoder matches diffusers AutoencoderKLQwenImage21 in fp32."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    diffusers = pytest.importorskip("diffusers")

    from tinyinfer.models.qwen_image_vae import QwenImageVAEConfig, QwenImageVAEDecoder
    from tinyinfer.utils.weights import iter_safetensors

    ours = QwenImageVAEDecoder(QwenImageVAEConfig.from_pretrained(QWEN_IMAGE_MODEL_PATH))
    ours.load_weights(iter_safetensors(os.path.join(QWEN_IMAGE_MODEL_PATH, "vae")))
    ours.eval()
    ref = diffusers.AutoencoderKLQwenImage21.from_pretrained(
        os.path.join(QWEN_IMAGE_RAW_PATH, "vae"), torch_dtype=torch.float32
    )
    ref.eval()
    torch.manual_seed(0)
    z = torch.randn(1, 64, 3, 2)
    with torch.no_grad():
        ref_out = ref.decode(z.unsqueeze(2), return_dict=False)[0][:, :, 0]
        our_out = ours.decode(z)
    assert our_out.shape == ref_out.shape == (1, 4, 48, 32)
    assert _cosine(our_out, ref_out) > 0.99999
    assert float((our_out - ref_out).abs().max()) < 5e-3
    del ours, ref
    _release_cuda()


def test_qwen_image_real_text_encoder_matches_transformers() -> None:
    """Real Qwen3-VL text tower (first two layers, fp32) matches transformers."""
    _require_raw_checkpoint()
    transformers = pytest.importorskip("transformers")

    from safetensors import safe_open

    from tinyinfer.image.qwen_image_synthesizer import PROMPT_TEMPLATE, SYSTEM_PREFIX
    from tinyinfer.models.qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel
    from tinyinfer.utils.weights import resolve_safetensors_files

    raw_text_dir = os.path.join(QWEN_IMAGE_RAW_PATH, "text_encoder")
    text_config = _raw_text_config(layers=2)
    ours = Qwen3VLTextModel(Qwen3VLTextConfig.from_dict(text_config), dtype=torch.float32)
    prefix = "model.language_model."

    def remapped():
        for path in resolve_safetensors_files(raw_text_dir):
            with safe_open(path, framework="pt", device="cpu") as f:
                for name in f.keys():  # noqa: SIM118
                    if not name.startswith(prefix):
                        continue
                    clean = name[len(prefix) :]
                    if clean == "embed_tokens.weight" or clean.startswith(("layers.0.", "layers.1.")):
                        yield clean, f.get_tensor(name)

    ours.load_weights(remapped())
    ours.eval()
    ref = transformers.Qwen3VLTextModel(transformers.Qwen3VLTextConfig(**text_config))
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert missing == ["norm.weight"] and not unexpected
    ref.eval()

    torch.manual_seed(0)
    ids = torch.randint(0, 1000, (1, 13))
    # transformers 5.x ties hidden_states[-1] to the final RMSNorm output; the
    # Qwen-Image pipeline neutralizes the norm with a hook to read the last
    # decoder layer output (what our model returns).
    handle = ref.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.no_grad():
            ref_hidden = ref(ids, output_hidden_states=True).hidden_states[-1]
            our_hidden = ours(ids)
    finally:
        handle.remove()
    assert _cosine(our_hidden, ref_hidden) > 0.999999
    assert float((our_hidden - ref_hidden).abs().max()) < 5e-3

    # Prompt template tokenization: the system prefix is exactly 14 tokens and
    # the template matches the tokenizer's own encoding.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(QWEN_IMAGE_RAW_PATH, "processor", "tokenizer.json"))
    prompt = "A red apple on a wooden table, studio photo"
    ids_full = tokenizer.encode(PROMPT_TEMPLATE.format(prompt=prompt)).ids
    assert len(tokenizer.encode(SYSTEM_PREFIX).ids) == 14
    assert ids_full[:14] == tokenizer.encode(SYSTEM_PREFIX).ids
    assert len(ids_full) > 14
    del ours, ref
    _release_cuda()


def test_qwen_image_real_dit_matches_diffusers() -> None:
    """Real DiT matches diffusers: exact fp32 slice on CPU, bf16 full model on a big GPU."""
    _require_raw_checkpoint()
    diffusers = pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    from tinyinfer.models.qwen_image21 import QwenImage21Config, QwenImage21Transformer
    from tinyinfer.utils.weights import iter_safetensors

    transformer_dir = os.path.join(QWEN_IMAGE_RAW_PATH, "transformer")
    with open(os.path.join(transformer_dir, "config.json"), encoding="utf-8") as f:
        raw_config = json.load(f)

    # (1) First two layers in fp32: exact comparison of every block component.
    slice_config = {**raw_config, "num_layers": 2}
    ours = QwenImage21Transformer(QwenImage21Config.from_dict(slice_config), dtype=torch.float32)
    shared = (
        "img_in.",
        "txt_in.",
        "time_text_embed.",
        "modulation.",
        "norm_out.",
        "proj_out.",
        "transformer_blocks.0.",
        "transformer_blocks.1.",
    )
    ours.load_weights(
        (name, tensor) for name, tensor in iter_safetensors(transformer_dir) if name.startswith(shared)
    )
    ours.eval()
    ref = diffusers.QwenImage21Transformer2DModel(**{**raw_config, "num_layers": 2})
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not missing and not unexpected
    ref.eval()

    torch.manual_seed(0)
    batch, text_len, height, width = 1, 17, 4, 2
    tokens = height * width
    latents = torch.randn(batch, tokens, raw_config["in_channels"]) * 0.5
    text = torch.randn(batch, text_len, raw_config["context_in_dim"]) * 0.1
    img_shapes = [[(1, height, width)]]
    img_mask = torch.cat(
        [torch.zeros(batch, text_len, dtype=torch.bool), torch.ones(batch, tokens // 4, dtype=torch.bool)],
        dim=1,
    )
    with torch.no_grad():
        ref_prefill = ref(latents, text, torch.tensor([0.7]), img_shapes, img_mask, return_dict=False)[0][:, -tokens:]
        our_prefill = ours(latents, text, torch.tensor([0.7]), (height, width))
        torch.testing.assert_close(our_prefill, ref_prefill, atol=2e-4, rtol=2e-4)

        ref_cache = QwenImage21KVCache(len(ref.transformer_blocks))
        ref(
            latents, text, torch.tensor([0.7]), img_shapes, img_mask,
            kv_cache=ref_cache, kv_cache_mode="extract", return_dict=False,
        )
        ref_cached = ref(
            latents, text, torch.tensor([0.3]), img_shapes, img_mask,
            kv_cache=ref_cache, kv_cache_mode="cached", return_dict=False,
        )[0]
        our_cache = [[None, None] for _ in range(len(ours.transformer_blocks))]
        ours(latents, text, torch.tensor([0.7]), (height, width), kv_cache=our_cache, kv_mode="extract")
        our_cached = ours(latents, text, torch.tensor([0.3]), (height, width), kv_cache=our_cache, kv_mode="cached")
        torch.testing.assert_close(our_cached, ref_cached, atol=2e-4, rtol=2e-4)
    del ours, ref
    _release_cuda()

    # (2) Full 32-layer model in bf16 on a GPU that can hold 14 GiB of DiT weights.
    if not torch.cuda.is_available():
        return
    device, total = _best_cuda_device()
    if total < 15.5 * 2**30:
        return
    config = QwenImage21Config.from_dict(raw_config)
    torch.manual_seed(1)
    latents = (torch.randn(1, 16, 64) * 0.5).to(torch.bfloat16)
    text = (torch.randn(1, 17, 4096) * 0.1).to(torch.bfloat16)
    with torch.no_grad():
        ref = diffusers.QwenImage21Transformer2DModel.from_pretrained(
            transformer_dir, torch_dtype=torch.bfloat16
        ).to(device)
        ref.eval()
        img_shapes = [[(1, 4, 4)]]
        img_mask = torch.cat(
            [torch.zeros(1, 17, dtype=torch.bool), torch.ones(1, 4, dtype=torch.bool)], dim=1
        ).to(device)
        ref_out = ref(
            latents.to(device), text.to(device), torch.tensor([0.7], device=device),
            img_shapes, img_mask, return_dict=False,
        )[0][:, -16:].float().cpu()
        del ref
        _release_cuda()
        ours = QwenImage21Transformer(config, dtype=torch.bfloat16, device=device)
        ours.load_weights(iter_safetensors(transformer_dir))
        ours.eval()
        our_out = ours(
            latents.to(device), text.to(device), torch.tensor([0.7], device=device), (4, 4)
        ).float().cpu()
        del ours
        _release_cuda()
    # bf16 rounding accumulates over 32 layers: cosine 0.99945, max diff 0.28
    # (values up to 3.8), mean diff 0.022.
    assert _cosine(our_out, ref_out) > 0.999
    assert float((our_out - ref_out).abs().max()) < 0.5


def test_qwen_image_real_full_checkpoint_loads() -> None:
    """Full real weights load strictly into all three models (no forward pass)."""
    _require_converted_checkpoint()
    from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

    synthesizer = QwenImageSynthesizer(
        QWEN_IMAGE_MODEL_PATH, device="cpu", dtype=torch.bfloat16, quantization="w8a8"
    )
    assert synthesizer.quantization == "w8a8"
    assert len(synthesizer.transformer.transformer_blocks) == 32
    assert len(synthesizer.text_encoder.layers) == 36
    assert synthesizer.transformer.img_in.is_quantized
    assert synthesizer.text_encoder.layers[0].mlp.gate_proj.is_quantized
    assert synthesizer.transformer.txt_in.text_norm.weight.is_floating_point()
    assert synthesizer.sigmas == [
        1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
    ]
    assert synthesizer.vae.config.z_dim == 64
    del synthesizer
    _release_cuda()


def test_qwen_image_real_w8a8_dit_accuracy() -> None:
    """W8A8 DiT on GPU stays close to the bfloat16 reference (needs a 16 GiB card)."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the W8A8 DiT test")
    device, total = _best_cuda_device()
    if total < 15.5 * 2**30:
        pytest.skip("bfloat16 DiT (~14.2 GiB) needs a GPU with at least 16 GiB")

    from tinyinfer.models.qwen_image21 import QwenImage21Config, QwenImage21Transformer
    from tinyinfer.utils.weights import iter_safetensors

    with open(os.path.join(QWEN_IMAGE_MODEL_PATH, "config.json"), encoding="utf-8") as f:
        converted_config = json.load(f)
    if converted_config.get("quantization") != "w8a8":
        pytest.skip("converted checkpoint is not W8A8")

    torch.manual_seed(0)
    latents = (torch.randn(1, 16, 64) * 0.5).to(torch.bfloat16)
    text = (torch.randn(1, 17, 4096) * 0.1).to(torch.bfloat16)

    reference = QwenImage21Transformer(QwenImage21Config.from_dict(converted_config["transformer"]), dtype=torch.bfloat16, device=device)
    reference.load_weights(iter_safetensors(os.path.join(QWEN_IMAGE_RAW_PATH, "transformer")))
    reference.eval()
    with torch.no_grad():
        ref_out = reference(latents.to(device), text.to(device), torch.tensor([0.7], device=device), (4, 4)).float().cpu()
    del reference
    _release_cuda()

    quantized = QwenImage21Transformer(
        QwenImage21Config.from_dict(converted_config["transformer"]),
        dtype=torch.bfloat16,
        quantization="w8a8",
    )
    quantized.load_weights(iter_safetensors(os.path.join(QWEN_IMAGE_MODEL_PATH, "transformer")))
    quantized.to(device)
    quantized.eval()
    with torch.no_grad():
        our_out = quantized(latents.to(device), text.to(device), torch.tensor([0.7], device=device), (4, 4)).float().cpu()
    # Random Gaussian text is harsher than real prompt embeddings: the full
    # pipeline reaches velocity cosine 0.999 / image pixel cosine 0.998 vs bf16.
    assert _cosine(our_out, ref_out) > 0.975
    del quantized, our_out
    _release_cuda()


def test_qwen_image_real_synthesizer_and_server() -> None:
    """W8A8 checkpoint on the GPU: deterministic synthesis, HTTP parity, memory budget."""
    _require_converted_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the real synthesizer test")
    from fastapi.testclient import TestClient

    from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer
    from tinyinfer.server.image_http import create_image_app

    device, _ = _best_cuda_device()
    torch_device = int(device.split(":")[1])
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(torch_device)
    synth = QwenImageSynthesizer(
        QWEN_IMAGE_MODEL_PATH,
        device=device,
        dtype=torch.bfloat16,
        served_model_name="qwen-image-2.1-turbo",
        offload=True,
    )
    assert synth.model_name == "qwen-image-2.1-turbo"
    prompt = "A red apple on a wooden table, studio photo"
    images = synth.generate(prompt, height=256, width=256, seed=42)
    assert len(images) == 1
    image = images[0]
    assert image.size == (256, 256) and image.mode == "RGBA"
    repeat = synth.generate(prompt, height=256, width=256, seed=42)[0]
    assert image.tobytes() == repeat.tobytes()
    other = synth.generate(prompt, height=256, width=256, seed=43)[0]
    assert image.tobytes() != other.tobytes()
    peak = torch.cuda.max_memory_allocated(torch_device)
    assert peak < 12 * 2**30, f"peak GPU memory {peak / 2**30:.2f} GiB exceeds the 12 GiB budget"

    app = create_image_app(synth)
    with TestClient(app) as client:
        response = client.post(
            "/v1/images/generations",
            json={"prompt": prompt, "size": "256x256", "seed": 42, "response_format": "png"},
        )
        assert response.status_code == 200, response.text
        assert response.content[:8] == b"\x89PNG\r\n\x1a\n"
        from PIL import Image as PILImage

        served = PILImage.open(io.BytesIO(response.content))
        assert served.size == (256, 256) and served.mode == "RGBA"
        assert served.tobytes() == image.tobytes()
    del app, synth
    _release_cuda()
