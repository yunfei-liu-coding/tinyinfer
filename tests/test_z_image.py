"""Z-Image-Turbo verification: tiny models vs official code, converter, pipeline, server.

Tiny (synthetic) models are compared against diffusers / transformers in fp32;
the converter and the HTTP server are tested on a fake checkpoint directory.
Tests that need the real ``Z-Image-Turbo`` checkpoint are skipped when the raw
directory (``TINYINFER_ZIMAGE_RAW_PATH``, default ``D:\\models\\Z-Image-Turbo``)
or the converted directory (``TINYINFER_ZIMAGE_MODEL_PATH``, default
``D:\\models\\Z-Image-Turbo-tinyinfer-w8a8``) is missing.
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

ZIMAGE_RAW_PATH = os.environ.get(
    "TINYINFER_ZIMAGE_RAW_PATH", r"D:\models\Z-Image-Turbo"
)
ZIMAGE_MODEL_PATH = os.environ.get(
    "TINYINFER_ZIMAGE_MODEL_PATH", r"D:\models\Z-Image-Turbo-tinyinfer-w8a8"
)

# Tiny architectures. head_dim = dim / n_heads = 32 (tinyops.attention_prefill
# supports 32/64/72/128/256) and must equal sum(axes_dims).
TINY_TEXT = {
    "vocab_size": 512,  # byte-level tiny tokenizer (256 bytes + specials)
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,  # used layers (source has 3; the last one is dropped)
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 1024,
}
TINY_DIT = {
    "all_patch_size": (2,),
    "all_f_patch_size": (1,),
    "in_channels": 4,
    "dim": 64,
    "n_layers": 2,
    "n_refiner_layers": 1,
    "n_heads": 2,
    "n_kv_heads": 2,
    "norm_eps": 1e-5,
    "qk_norm": True,
    "cap_feat_dim": 16,
    "rope_theta": 256.0,
    "t_scale": 1000.0,
    "axes_dims": (8, 12, 12),
    "axes_lens": (128, 32, 32),
}
TINY_VAE = {
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 4,
    "block_out_channels": (8, 8),
    "layers_per_block": 1,
    "norm_num_groups": 2,
    "mid_block_add_attention": True,
    "use_post_quant_conv": False,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
}
TINY_VAE_SCALE = 2  # 2 ** (len(block_out_channels) - 1)
TINY_PIXEL_MULTIPLE = 4  # vae_scale_factor * patch_size


def _require_converted_checkpoint() -> None:
    required = (
        "config.json",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/model.safetensors",
        "tokenizer/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(ZIMAGE_MODEL_PATH, name)) for name in required):
        pytest.skip(f"converted Z-Image checkpoint not found: {ZIMAGE_MODEL_PATH}")


def _require_raw_checkpoint() -> None:
    required = (
        "model_index.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "tokenizer/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(ZIMAGE_RAW_PATH, name)) for name in required):
        pytest.skip(f"raw Z-Image checkpoint not found: {ZIMAGE_RAW_PATH}")
    if not any(
        name.endswith(".safetensors")
        for name in os.listdir(os.path.join(ZIMAGE_RAW_PATH, "transformer"))
    ):
        pytest.skip(f"raw transformer shards missing: {ZIMAGE_RAW_PATH}")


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
    best = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return f"cuda:{best}", int(torch.cuda.get_device_properties(best).total_memory)


# ------------------------------------------------------------------ tiny model helpers
def _init_norm_weights(model: torch.nn.Module, scale: float = 0.1) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(
                (
                    "attention_norm1.weight",
                    "attention_norm2.weight",
                    "ffn_norm1.weight",
                    "ffn_norm2.weight",
                    "norm_q.weight",
                    "norm_k.weight",
                    "cap_embedder.0.weight",
                )
            ):
                param.fill_(1.0)
            else:
                param.normal_(0.0, scale)


def _tiny_dit(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.z_image import ZImageConfig, ZImageTransformer

    torch.manual_seed(seed)
    model = ZImageTransformer(ZImageConfig.from_dict(TINY_DIT), dtype=dtype)
    _init_norm_weights(model)
    model.eval()
    return model


def _tiny_text(seed: int = 0, layers: int = TINY_TEXT["num_hidden_layers"], dtype: torch.dtype = torch.float32):
    from tinyinfer.models.qwen3 import Qwen3Config, Qwen3TextModel

    torch.manual_seed(seed)
    config = Qwen3Config.from_dict({**TINY_TEXT, "num_hidden_layers": layers})
    model = Qwen3TextModel(config, dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.05)
    model.eval()
    return model


def _tiny_vae(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.flux_vae import FluxVAEConfig, FluxVAEDecoder

    torch.manual_seed(seed)
    model = FluxVAEDecoder(FluxVAEConfig.from_dict(TINY_VAE), dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".norm" in name or name.endswith("group_norm.weight"):
                param.fill_(1.0)
            elif name.endswith("weight"):
                param.normal_(0.0, 0.1)
            else:
                param.zero_()
    model.eval()
    return model


# ------------------------------------------------------------------ tiny parity tests
def test_dit_tiny_matches_diffusers() -> None:
    """Tiny Z-Image DiT matches diffusers exactly (incl. 32-token padding + RoPE)."""
    diffusers = pytest.importorskip("diffusers")

    ours = _tiny_dit()
    ref = diffusers.ZImageTransformer2DModel(**TINY_DIT)
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not missing and not unexpected
    ref.eval()

    for seed, cap_len, height, width, t_value in (
        (1, 5, 8, 8, 0.3),
        (2, 40, 8, 8, 0.9),
        (3, 32, 16, 8, 0.0),
    ):
        torch.manual_seed(seed)
        latents = torch.randn(1, TINY_DIT["in_channels"], height, width) * 0.5
        cap = torch.randn(1, cap_len, TINY_DIT["cap_feat_dim"]) * 0.1
        t_in = torch.tensor([t_value])
        with torch.no_grad():
            ref_out = ref([latents[0].unsqueeze(1)], t_in, [cap[0]], return_dict=False)[0][0]
            ref_out = ref_out.squeeze(1)  # (C, H, W)
            our_out = ours(latents, cap, t_in)[0]
        torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)

    # 3-D latents / 2-D caption are accepted too.
    latents = torch.randn(TINY_DIT["in_channels"], 8, 8)
    cap = torch.randn(5, TINY_DIT["cap_feat_dim"])
    with torch.no_grad():
        assert torch.allclose(ours(latents, cap, torch.tensor(0.3)), ours(latents[None], cap[None], torch.tensor([0.3])))


def test_dit_tiny_w8a8_and_strict_loading() -> None:
    from tinyinfer.layers.linear import LinearBase
    from tinyinfer.models.z_image import KEEP_FP_PREFIXES, ZImageConfig, ZImageTransformer

    model = _tiny_dit()
    torch.manual_seed(2)
    latents = torch.randn(1, TINY_DIT["in_channels"], 8, 8) * 0.5
    cap = torch.randn(1, 5, TINY_DIT["cap_feat_dim"]) * 0.1
    t_in = torch.tensor([0.5])
    with torch.no_grad():
        reference = model(latents, cap, t_in)

    quantized = ZImageTransformer(
        ZImageConfig.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
    )
    quantized.load_weights(model.state_dict().items())
    count = quantized.quantize_weights()

    skipped = [
        name
        for name, module in quantized.named_modules()
        if isinstance(module, LinearBase) and name.startswith(KEEP_FP_PREFIXES)
    ]
    linears = [m for m in quantized.modules() if isinstance(m, LinearBase)]
    assert skipped and count == len(linears) - len(skipped)
    assert all(m.is_quantized and m.weight is None for m in linears if m not in [
        quantized.get_submodule(name) for name in skipped
    ])
    assert quantized.t_embedder.mlp[0].weight is not None
    assert not quantized.t_embedder.mlp[0].is_quantized
    assert not quantized.cap_embedder[1].is_quantized
    assert quantized.x_pad_token.dtype == torch.float32
    quantized.eval()
    with torch.no_grad():
        out = quantized(latents, cap, t_in)
    assert _cosine(out, reference) > 0.97

    # Pre-quantized tensors (int8 weight + weight_scale) load without bf16 weights.
    import tinyops

    prequant = ZImageTransformer(
        ZImageConfig.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
    )
    tensors = {}
    for name, value in model.state_dict().items():
        if (
            name.endswith(".weight")
            and value.ndim == 2
            and not name.startswith(KEEP_FP_PREFIXES)
        ):
            weight_q, scale = tinyops.quantize_per_channel(value.contiguous())
            tensors[name] = weight_q
            tensors[name[: -len("weight")] + "weight_scale"] = scale
        else:
            tensors[name] = value
    prequant.load_weights(tensors.items())
    assert prequant.t_embedder.mlp[0].weight is not None and not prequant.t_embedder.mlp[0].is_quantized
    assert prequant.layers[0].attention.to_q.is_quantized
    with torch.no_grad():
        assert torch.allclose(prequant(latents, cap, t_in), out, atol=1e-5)

    # Strict loading: unexpected keys and missing keys raise.
    bad = dict(model.state_dict())
    bad["nonexistent.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        ZImageTransformer(ZImageConfig.from_dict(TINY_DIT)).load_weights(bad.items())
    partial = {k: v for k, v in model.state_dict().items() if k != "x_pad_token"}
    with pytest.raises(RuntimeError):
        ZImageTransformer(ZImageConfig.from_dict(TINY_DIT)).load_weights(partial.items())


def test_text_tower_tiny_matches_transformers() -> None:
    """Qwen3TextModel (2 layers) == hidden_states[-2] of a 3-layer Qwen3 (layer 1)."""
    transformers = pytest.importorskip("transformers")

    source_layers = 3
    used_layers = TINY_TEXT["num_hidden_layers"]
    source = _tiny_text(seed=3, layers=source_layers)
    hf_config = transformers.Qwen3Config(
        **{
            **TINY_TEXT,
            "num_hidden_layers": source_layers,
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "tie_word_embeddings": True,
        }
    )
    ref = transformers.Qwen3Model(hf_config)
    state = {k: v.clone() for k, v in source.state_dict().items()}
    state["norm.weight"] = torch.ones(TINY_TEXT["hidden_size"])
    missing, unexpected = ref.load_state_dict(state, strict=False)
    assert not missing and not unexpected
    ref.eval()

    ours = _tiny_text(seed=0, layers=used_layers)
    kept = {
        k: v
        for k, v in state.items()
        if k == "embed_tokens.weight"
        or k.startswith(tuple(f"layers.{i}." for i in range(used_layers)))
    }
    ours.load_weights(kept.items())
    ours.eval()

    torch.manual_seed(3)
    ids = torch.randint(0, TINY_TEXT["vocab_size"], (1, 11))
    with torch.no_grad():
        ref_hidden = ref(ids, output_hidden_states=True).hidden_states[-2]
        our_hidden = ours(ids)
    torch.testing.assert_close(our_hidden, ref_hidden, atol=2e-4, rtol=2e-4)

    batch_ids = torch.randint(0, TINY_TEXT["vocab_size"], (3, 6))
    with torch.no_grad():
        ref_batch = ref(batch_ids, output_hidden_states=True).hidden_states[-2]
        our_batch = ours(batch_ids)
    torch.testing.assert_close(our_batch, ref_batch, atol=2e-4, rtol=2e-4)


def test_vae_tiny_matches_diffusers() -> None:
    diffusers = pytest.importorskip("diffusers")
    ours = _tiny_vae()
    ref = diffusers.AutoencoderKL(
        in_channels=TINY_VAE["in_channels"],
        out_channels=TINY_VAE["out_channels"],
        latent_channels=TINY_VAE["latent_channels"],
        block_out_channels=TINY_VAE["block_out_channels"],
        layers_per_block=TINY_VAE["layers_per_block"],
        norm_num_groups=TINY_VAE["norm_num_groups"],
        mid_block_add_attention=TINY_VAE["mid_block_add_attention"],
        down_block_types=("DownEncoderBlock2D",) * len(TINY_VAE["block_out_channels"]),
        up_block_types=("UpDecoderBlock2D",) * len(TINY_VAE["block_out_channels"]),
        use_post_quant_conv=False,
        use_quant_conv=False,
    )
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected
    assert all(key.startswith("encoder.") for key in missing)
    ref.eval()

    torch.manual_seed(4)
    for shape in ((1, TINY_VAE["latent_channels"], 8, 8), (2, TINY_VAE["latent_channels"], 5, 5)):
        z = torch.randn(*shape)
        with torch.no_grad():
            ref_out = ref.decode(z, return_dict=False)[0]
            our_out = ours.decode(z)
        assert our_out.shape == ref_out.shape == (
            shape[0],
            TINY_VAE["out_channels"],
            shape[2] * TINY_VAE_SCALE,
            shape[3] * TINY_VAE_SCALE,
        )
        torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)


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

    for sub in ("transformer", "text_encoder", "vae", "tokenizer", "scheduler"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "ZImagePipeline"}), encoding="utf-8"
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps({**TINY_DIT, "axes_dims": list(TINY_DIT["axes_dims"]), "axes_lens": list(TINY_DIT["axes_lens"])}),
        encoding="utf-8",
    )
    (root / "text_encoder" / "config.json").write_text(
        json.dumps(
            {
                **TINY_TEXT,
                "num_hidden_layers": 3,
                "hidden_act": "silu",
                "attention_bias": False,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "vae" / "config.json").write_text(
        json.dumps({**TINY_VAE, "block_out_channels": list(TINY_VAE["block_out_channels"])}),
        encoding="utf-8",
    )
    (root / "scheduler" / "scheduler_config.json").write_text(
        json.dumps(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "shift": 3.0,
                "use_dynamic_shifting": False,
            }
        ),
        encoding="utf-8",
    )
    _build_tiny_tokenizer(root / "tokenizer" / "tokenizer.json")

    dit = _tiny_dit()
    save_file(
        {k: v.to(torch.bfloat16) for k, v in dit.state_dict().items()},
        str(root / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    text = _tiny_text(seed=0, layers=3)
    text_state = {f"model.{k}": v.to(torch.bfloat16) for k, v in text.state_dict().items()}
    text_state["model.norm.weight"] = torch.ones(
        TINY_TEXT["hidden_size"], dtype=torch.bfloat16
    )
    save_file(text_state, str(root / "text_encoder" / "model.safetensors"))
    vae = _tiny_vae()
    vae_state = {k: v.to(torch.bfloat16) for k, v in vae.state_dict().items()}
    vae_state["encoder.conv_in.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    vae_state["quant_conv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(vae_state, str(root / "vae" / "diffusion_pytorch_model.safetensors"))


@pytest.fixture(scope="module")
def tiny_converted(tmp_path_factory) -> Path:
    from tools.convert_z_image_checkpoint import convert

    base = tmp_path_factory.mktemp("z_image")
    source = base / "source"
    output = base / "converted"
    _build_tiny_source(source)
    convert(str(source), str(output), quantize=None)
    return output


@pytest.fixture(scope="module")
def tiny_converted_w8a8(tmp_path_factory, tiny_converted) -> Path:
    from tools.convert_z_image_checkpoint import convert

    output = tiny_converted.parent / "converted-w8a8"
    convert(str(tiny_converted.parent / "source"), str(output), quantize="w8a8")
    return output


def test_convert_tiny_checkpoint(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from safetensors import safe_open

    config = json.loads((tiny_converted / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "z_image"
    assert config["vae_scale_factor"] == TINY_VAE_SCALE
    assert config["latent_channels"] == TINY_VAE["latent_channels"]
    assert config["quantization"] is None
    assert config["shift"] == 3.0
    assert config["num_inference_steps"] == 8
    assert config["guidance_scale"] == 0.0
    assert config["text_encoder"]["num_hidden_layers"] == TINY_TEXT["num_hidden_layers"]
    assert config["transformer"]["n_layers"] == TINY_DIT["n_layers"]
    assert config["vae"]["block_out_channels"] == list(TINY_VAE["block_out_channels"])
    assert (tiny_converted / "tokenizer" / "tokenizer.json").is_file()

    def keys(directory: str) -> dict[str, str]:
        with safe_open(os.path.join(directory, "model.safetensors"), framework="pt", device="cpu") as f:
            return {name: f.get_slice(name).get_dtype() for name in f.keys()}  # noqa: SIM118

    dit_keys = keys(str(tiny_converted / "transformer"))
    assert "all_x_embedder.2-1.weight" in dit_keys
    assert "all_final_layer.2-1.linear.weight" in dit_keys
    assert "x_pad_token" in dit_keys and "cap_pad_token" in dit_keys
    assert "noise_refiner.0.adaLN_modulation.0.weight" in dit_keys
    assert "context_refiner.0.adaLN_modulation.0.weight" not in dit_keys
    assert all(dtype == "BF16" for dtype in dit_keys.values())

    text_keys = keys(str(tiny_converted / "text_encoder"))
    assert text_keys["embed_tokens.weight"] == "BF16"
    assert "layers.0.self_attn.q_proj.weight" in text_keys
    assert "layers.1.mlp.gate_proj.weight" in text_keys
    # The last decoder layer (layers.2) and the final norm are dropped.
    assert not any(k.startswith(("model.", "layers.2.", "norm.")) for k in text_keys)
    assert "norm.weight" not in text_keys

    vae_keys = keys(str(tiny_converted / "vae"))
    assert "decoder.conv_in.weight" in vae_keys
    assert "decoder.mid_block.attentions.0.to_q.weight" in vae_keys
    assert not any(k.startswith(("encoder.", "quant_conv.")) for k in vae_keys)

    w8a8_keys = keys(str(tiny_converted_w8a8 / "transformer"))
    assert w8a8_keys["layers.0.attention.to_q.weight"] == "I8"
    assert w8a8_keys["layers.0.attention.to_q.weight_scale"] == "F32"
    assert w8a8_keys["layers.0.feed_forward.w1.weight"] == "I8"
    assert w8a8_keys["layers.0.attention_norm1.weight"] == "BF16"
    assert w8a8_keys["layers.0.attention.norm_q.weight"] == "BF16"
    assert w8a8_keys["all_x_embedder.2-1.weight"] == "I8"
    # precision-sensitive embedders stay bfloat16
    assert w8a8_keys["t_embedder.mlp.0.weight"] == "BF16"
    assert w8a8_keys["t_embedder.mlp.2.weight"] == "BF16"
    assert w8a8_keys["cap_embedder.1.weight"] == "BF16"
    assert w8a8_keys["x_pad_token"] == "BF16"
    w8a8_config = json.loads((tiny_converted_w8a8 / "config.json").read_text(encoding="utf-8"))
    assert w8a8_config["quantization"] == "w8a8"
    w8a8_text = keys(str(tiny_converted_w8a8 / "text_encoder"))
    assert w8a8_text["embed_tokens.weight"] == "BF16"
    assert w8a8_text["layers.0.mlp.gate_proj.weight"] == "I8"
    assert w8a8_text["layers.0.mlp.gate_proj.weight_scale"] == "F32"
    assert w8a8_text["layers.0.input_layernorm.weight"] == "BF16"
    w8a8_vae = keys(str(tiny_converted_w8a8 / "vae"))
    assert w8a8_vae["decoder.conv_in.weight"] == "BF16"

    with pytest.raises(FileNotFoundError):
        from tools.convert_z_image_checkpoint import convert

        convert(str(tiny_converted.parent / "missing"), str(tiny_converted.parent / "x"))
    with pytest.raises(ValueError):
        from tools.convert_z_image_checkpoint import convert

        convert(str(tiny_converted.parent / "source"), str(tiny_converted.parent / "y"), quantize="int4")


# ------------------------------------------------------------------ tiny pipeline
def _tiny_synthesizer(path: Path, **kwargs):
    from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

    return ZImageSynthesizer(str(path), device="cpu", dtype=torch.float32, **kwargs)


def test_synthesizer_tiny_generate(tiny_converted: Path) -> None:
    synth = _tiny_synthesizer(tiny_converted)
    assert synth.model_name == "converted"
    assert synth.quantization is None
    assert synth.num_inference_steps == 8
    assert synth.shift == 3.0
    assert synth.guidance_scale == 0.0
    assert synth.vae_scale_factor == TINY_VAE_SCALE
    assert synth.pixel_multiple == TINY_PIXEL_MULTIPLE

    sigmas = synth._sigmas(8)
    expected = [1.0, 0.9545454545, 0.9, 0.8333333333, 0.75, 0.6428571429, 0.5, 0.3, 0.0]
    assert sigmas.shape == (9,) and sigmas.dtype == torch.float32
    assert torch.allclose(sigmas, torch.tensor(expected), atol=1e-5)

    images = synth.generate("a tiny cat", height=16, width=16, seed=7)
    assert len(images) == 1
    image = images[0]
    assert image.size == (16, 16) and image.mode == "RGB"

    # Same seed -> identical pixels; different seed -> different pixels.
    again = synth.generate("a tiny cat", height=16, width=16, seed=7)[0]
    assert image.tobytes() == again.tobytes()
    other = synth.generate("a tiny cat", height=16, width=16, seed=8)[0]
    assert image.tobytes() != other.tobytes()

    # steps override changes the result; invalid steps raise.
    short = synth.generate("a tiny cat", height=16, width=16, seed=7, steps=3)[0]
    assert short.tobytes() != image.tobytes()
    assert synth.generate("a tiny cat", height=16, width=16, seed=7, steps=3)[0].tobytes() == short.tobytes()
    for bad_steps in (0, -2):
        with pytest.raises(ValueError):
            synth.generate("a tiny cat", height=16, width=16, seed=7, steps=bad_steps)

    # num_images uses seed + i; sizes are floored to a multiple of 4.
    pair = synth.generate("a tiny cat", height=17, width=19, seed=5, num_images=2)
    assert len(pair) == 2
    assert pair[0].size == (16, 16) and pair[1].size == (16, 16)
    assert pair[0].tobytes() != pair[1].tobytes()
    assert synth.generate("a tiny cat", height=16, width=16, seed=5)[0].tobytes() == pair[0].tobytes()

    # Explicit latents override the noise.
    embeds = synth.encode_prompt("a tiny cat")
    assert embeds.shape == (1, embeds.shape[1], TINY_TEXT["hidden_size"])
    latents = torch.zeros(1, TINY_VAE["latent_channels"], 8, 8)
    final, shape = synth.sample_latents(embeds, 16, 16, latents=latents)
    assert shape == (8, 8) and final.shape == (1, TINY_VAE["latent_channels"], 8, 8)

    # Optional CFG branch: positive scale changes the result and needs negatives.
    cfg = synth.generate(
        "a tiny cat", height=16, width=16, seed=7, steps=3, guidance_scale=2.0, negative_prompt="blurry"
    )[0]
    assert cfg.tobytes() != short.tobytes()
    with pytest.raises(ValueError):
        synth.sample_latents(embeds, 16, 16, steps=2, guidance_scale=2.0)

    for kwargs in (
        {"height": 0, "width": 16},
        {"height": 16, "width": -8},
        {"height": 2, "width": 16},
        {"height": 16, "width": 16, "num_images": 0},
    ):
        with pytest.raises(ValueError):
            synth.generate("a tiny cat", **kwargs)
    with pytest.raises(TypeError):
        synth.generate(123)  # type: ignore[arg-type]


def test_synthesizer_tiny_cfg_matches_diffusers_reference(tiny_converted: Path) -> None:
    """Tiny sampler (sigmas / Euler / CFG normalization + truncation) vs diffusers model."""
    diffusers = pytest.importorskip("diffusers")

    synth = _tiny_synthesizer(tiny_converted)
    ref = diffusers.ZImageTransformer2DModel(**TINY_DIT)
    missing, unexpected = ref.load_state_dict(synth.transformer.state_dict(), strict=False)
    assert not missing and not unexpected
    ref.eval()

    prompt = "a tiny cat"
    pos_embeds = synth.encode_prompt(prompt)
    neg_embeds = synth.encode_prompt("blurry")

    def reference_latents(steps: int, guidance: float, cfg_norm: float, cfg_trunc: float):
        sigmas = synth._sigmas(steps)
        latents = synth._initial_latents(8, 8, seed=5)
        for index in range(steps):
            sigma = sigmas[index]
            sigma_next = sigmas[index + 1]
            t = sigma * 1000.0
            t_in = (1000.0 - t) / 1000.0
            g = guidance
            if g > 0.0 and cfg_trunc <= 1.0 and float(t_in) > cfg_trunc:
                g = 0.0
            model_in = latents.to(torch.float32).unsqueeze(2)
            with torch.no_grad():
                pos = ref([model_in[0]], t_in.expand(1), [pos_embeds[0]], return_dict=False)[0][0].squeeze(1)
                pos = pos.float()
                if g > 0.0:
                    neg = ref([model_in[0]], t_in.expand(1), [neg_embeds[0]], return_dict=False)[0][0].squeeze(1)
                    pred = pos + g * (pos - neg.float())
                    if cfg_norm > 0.0:
                        ori_norm = torch.linalg.vector_norm(pos)
                        new_norm = torch.linalg.vector_norm(pred)
                        max_norm = ori_norm * cfg_norm
                        if new_norm > max_norm:
                            pred = pred * (max_norm / new_norm)
                else:
                    pred = pos
            latents = latents + (sigma_next - sigma) * (-pred)
        return latents

    latents_init = synth._initial_latents(8, 8, seed=5)
    # Plain 3-step schedule.
    ref_out = reference_latents(3, 0.0, 0.0, 1.0)
    our_out, _ = synth.sample_latents(pos_embeds, 16, 16, steps=3, seed=5, latents=latents_init.clone())
    torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)

    # CFG with normalization clipping + truncation (step 2 has t_norm 0.4 > 0.2 -> CFG off).
    ref_cfg = reference_latents(3, 2.0, 0.5, 0.2)
    our_cfg, _ = synth.sample_latents(
        pos_embeds,
        16,
        16,
        steps=3,
        seed=5,
        latents=latents_init.clone(),
        negative_prompt_embeds=neg_embeds,
        guidance_scale=2.0,
        cfg_normalization=0.5,
        cfg_truncation=0.2,
    )
    torch.testing.assert_close(our_cfg, ref_cfg, atol=2e-4, rtol=2e-4)


def test_synthesizer_tiny_w8a8(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

    float_synth = _tiny_synthesizer(tiny_converted)
    quant_synth = ZImageSynthesizer(
        str(tiny_converted_w8a8), device="cpu", dtype=torch.float32
    )
    assert quant_synth.quantization == "w8a8"
    assert quant_synth.transformer.layers[0].attention.to_q.is_quantized
    assert quant_synth.text_encoder.layers[0].mlp.gate_proj.is_quantized
    assert not quant_synth.transformer.t_embedder.mlp[0].is_quantized

    embeds_float = float_synth.encode_prompt("a tiny cat")
    embeds_quant = quant_synth.encode_prompt("a tiny cat")
    assert _cosine(embeds_float, embeds_quant) > 0.99

    latents = torch.randn(1, TINY_VAE["latent_channels"], 8, 8, generator=torch.Generator().manual_seed(0))
    out_float, _ = float_synth.sample_latents(embeds_float, 16, 16, latents=latents.clone())
    out_quant, _ = quant_synth.sample_latents(embeds_quant, 16, 16, latents=latents.clone())
    assert _cosine(out_float, out_quant) > 0.95

    # On-the-fly quantization from the float checkpoint matches the pre-quantized one.
    inline = ZImageSynthesizer(
        str(tiny_converted), device="cpu", dtype=torch.float32, quantization="w8a8"
    )
    assert inline.quantization == "w8a8"
    out_inline, _ = inline.sample_latents(
        inline.encode_prompt("a tiny cat"), 16, 16, latents=latents.clone()
    )
    assert _cosine(out_quant, out_inline) > 0.999

    image = quant_synth.generate("a tiny cat", height=16, width=16, seed=1)[0]
    assert image.size == (16, 16) and image.mode == "RGB"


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
        assert image.size == (32, 32) and image.mode == "RGB"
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

        # steps overrides the denoising step count.
        stepped = client.post(
            "/v1/images/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "seed": 3, "steps": 3},
        ).json()
        assert stepped["data"][0]["b64_json"] != payload["data"][0]["b64_json"]
        assert (
            client.post(
                "/v1/images/generations",
                json={"prompt": "a tiny cat", "size": "32x32", "seed": 3, "steps": 0},
            ).status_code
            == 400
        )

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
def test_z_image_real_vae_matches_diffusers() -> None:
    """Real Flux VAE decoder matches diffusers AutoencoderKL in fp32."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    diffusers = pytest.importorskip("diffusers")

    from tinyinfer.models.flux_vae import FluxVAEConfig, FluxVAEDecoder
    from tinyinfer.utils.weights import iter_safetensors

    ours = FluxVAEDecoder(FluxVAEConfig.from_pretrained(ZIMAGE_MODEL_PATH), dtype=torch.float32)
    ours.load_weights(iter_safetensors(os.path.join(ZIMAGE_MODEL_PATH, "vae")))
    ours.eval()
    ref = diffusers.AutoencoderKL.from_pretrained(
        os.path.join(ZIMAGE_RAW_PATH, "vae"), dtype=torch.float32
    )
    ref.eval()
    torch.manual_seed(0)
    z = torch.randn(1, 16, 16, 16)
    with torch.no_grad():
        ref_out = ref.decode(z, return_dict=False)[0]
        our_out = ours.decode(z)
    assert our_out.shape == ref_out.shape == (1, 3, 128, 128)
    assert _cosine(our_out, ref_out) > 0.99999
    assert float((our_out - ref_out).abs().max()) < 5e-3
    del ours, ref
    _release_cuda()


def test_z_image_real_text_encoder_matches_transformers() -> None:
    """Real Qwen3 text tower: 2-layer fp32 slice == hidden_states[-2] of 3-layer HF model."""
    _require_raw_checkpoint()
    transformers = pytest.importorskip("transformers")

    from safetensors import safe_open

    from tinyinfer.image.z_image_synthesizer import PROMPT_TEMPLATE
    from tinyinfer.models.qwen3 import Qwen3Config, Qwen3TextModel
    from tinyinfer.utils.weights import resolve_safetensors_files

    raw_text_dir = os.path.join(ZIMAGE_RAW_PATH, "text_encoder")
    with open(os.path.join(raw_text_dir, "config.json"), encoding="utf-8") as f:
        raw_config = json.load(f)
    slice_layers = 3
    text_config = {**raw_config, "num_hidden_layers": slice_layers}
    ours = Qwen3TextModel(
        Qwen3Config.from_dict({**raw_config, "num_hidden_layers": 2}), dtype=torch.float32
    )

    # Single pass over the shards: embed + layers 0..2 + final norm (fp32 CPU).
    state: dict[str, torch.Tensor] = {}
    for path in resolve_safetensors_files(raw_text_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118
                if not name.startswith("model."):
                    continue
                clean = name[len("model.") :]
                if clean == "embed_tokens.weight" or clean == "norm.weight" or (
                    clean.startswith("layers.") and int(clean.split(".")[1]) < slice_layers
                ):
                    state[clean] = f.get_tensor(name).to(torch.float32)

    # 2-layer tinyinfer text tower gets embed + layers 0..1.
    ours.load_weights(
        (name, value)
        for name, value in state.items()
        if name == "embed_tokens.weight"
        or (name.startswith("layers.") and int(name.split(".")[1]) < 2)
    )
    ours.eval()

    # 3-layer transformers model gets embed + layers 0..2 + norm; hidden_states[-2]
    # is layer 1 output (the second-to-last hidden state Z-Image uses).
    ref = transformers.Qwen3Model(transformers.Qwen3Config(**text_config))
    missing, unexpected = ref.load_state_dict(state, strict=False)
    assert not missing and not unexpected
    ref.eval()

    ids = torch.tensor(
        [[151644, 872, 198, 100, 200, 300, 151645, 198, 151644, 77091, 198]],
        dtype=torch.long,
    )
    with torch.no_grad():
        ref_hidden = ref(ids, output_hidden_states=True).hidden_states[-2]
        our_hidden = ours(ids)
    assert _cosine(our_hidden, ref_hidden) > 0.99999
    assert float((our_hidden - ref_hidden).abs().max()) < 5e-3
    del ours, ref
    _release_cuda()

    # Prompt template tokenization matches the checkpoint tokenizer.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(ZIMAGE_RAW_PATH, "tokenizer", "tokenizer.json"))
    prompt = "A red apple on a wooden table, studio photo"
    text = PROMPT_TEMPLATE.format(prompt=prompt)
    ids_ours = tokenizer.encode(text, add_special_tokens=False).ids
    assert ids_ours[0] == 151644  # <|im_start|>
    assert 151645 in ids_ours  # <|im_end|>
    assert ids_ours[-2:] == [77091, 198]  # assistant + newline
    assert len(ids_ours) < 512


def test_z_image_real_dit_matches_diffusers() -> None:
    """Real DiT slice (2 main + 1 noise/context refiner, fp32) matches diffusers."""
    _require_raw_checkpoint()
    diffusers = pytest.importorskip("diffusers")

    from tinyinfer.models.z_image import ZImageConfig, ZImageTransformer
    from tinyinfer.utils.weights import iter_safetensors

    transformer_dir = os.path.join(ZIMAGE_RAW_PATH, "transformer")
    with open(os.path.join(transformer_dir, "config.json"), encoding="utf-8") as f:
        raw_config = json.load(f)
    slice_config = {**raw_config, "n_layers": 2, "n_refiner_layers": 1}
    if torch.cuda.is_available():
        device, total = _best_cuda_device()
        if total < 9 * 2**30:
            device = "cpu"
    else:
        device = "cpu"

    ours = ZImageTransformer(
        ZImageConfig.from_dict(slice_config), dtype=torch.float32, device=torch.device(device)
    )
    shared = (
        "all_x_embedder.",
        "cap_embedder.",
        "t_embedder.",
        "all_final_layer.",
        "x_pad_token",
        "cap_pad_token",
        "noise_refiner.0.",
        "context_refiner.0.",
        "layers.0.",
        "layers.1.",
    )
    ours.load_weights(
        (name, tensor.to(torch.float32))
        for name, tensor in iter_safetensors(transformer_dir)
        if name.startswith(shared)
    )
    ours.eval()
    ref_keys = (
        "all_patch_size",
        "all_f_patch_size",
        "in_channels",
        "dim",
        "n_layers",
        "n_refiner_layers",
        "n_heads",
        "n_kv_heads",
        "norm_eps",
        "qk_norm",
        "cap_feat_dim",
        "rope_theta",
        "t_scale",
        "axes_dims",
        "axes_lens",
    )
    ref = diffusers.ZImageTransformer2DModel(**{k: slice_config[k] for k in ref_keys})
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert not missing and not unexpected
    ref.to(device).eval()

    torch.manual_seed(0)
    latents = (torch.randn(1, raw_config["in_channels"], 8, 8) * 0.5).to(device)
    cap = (torch.randn(1, 40, raw_config["cap_feat_dim"]) * 0.1).to(device)
    t_in = torch.tensor([0.3], device=device)
    with torch.no_grad():
        ref_out = ref([latents[0].unsqueeze(1)], t_in, [cap[0]], return_dict=False)[0][0]
        ref_out = ref_out.squeeze(1).float().cpu()
        our_out = ours(latents, cap, t_in)[0].float().cpu()
    torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)
    del ours, ref
    _release_cuda()


def test_z_image_real_full_checkpoint_loads() -> None:
    """Full real weights load strictly into all three models (no forward pass)."""
    _require_converted_checkpoint()
    from tinyinfer.layers.linear import LinearBase
    from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

    synthesizer = ZImageSynthesizer(
        ZIMAGE_MODEL_PATH, device="cpu", dtype=torch.bfloat16, quantization="w8a8"
    )
    assert synthesizer.quantization == "w8a8"
    assert synthesizer.num_inference_steps == 8
    assert synthesizer.shift == 3.0
    assert len(synthesizer.transformer.layers) == 30
    assert len(synthesizer.transformer.noise_refiner) == 2
    assert len(synthesizer.transformer.context_refiner) == 2
    assert len(synthesizer.text_encoder.layers) == 35
    assert synthesizer.transformer.layers[0].attention.to_q.is_quantized
    assert synthesizer.transformer.layers[0].feed_forward.w1.is_quantized
    assert not synthesizer.transformer.t_embedder.mlp[0].is_quantized
    assert not synthesizer.transformer.cap_embedder[1].is_quantized
    assert synthesizer.transformer.x_pad_token.dtype == torch.bfloat16
    assert synthesizer.text_encoder.layers[0].mlp.gate_proj.is_quantized
    assert synthesizer.text_encoder.embed_tokens.weight.dtype == torch.bfloat16
    assert synthesizer.vae.config.block_out_channels == (128, 256, 512, 512)
    assert synthesizer.vae_scale_factor == 8

    dit_linears = [m for m in synthesizer.transformer.modules() if isinstance(m, LinearBase)]
    quantized_dit = [m for m in dit_linears if m.is_quantized]
    # 30 main + 2 noise-refiner blocks (8 linears each) + 2 context-refiner blocks
    # (7 linears each) + x_embedder + final linear + final adaLN = 273 quantized;
    # the 3 t_embedder/cap_embedder linears stay bfloat16.
    assert len(dit_linears) == 276 and len(quantized_dit) == 273
    text_linears = [m for m in synthesizer.text_encoder.modules() if isinstance(m, LinearBase)]
    assert all(m.is_quantized for m in text_linears)

    sigmas = synthesizer._sigmas(8)
    expected = [1.0, 0.9545454545, 0.9, 0.8333333333, 0.75, 0.6428571429, 0.5, 0.3, 0.0]
    assert torch.allclose(sigmas, torch.tensor(expected), atol=1e-5)
    del synthesizer
    _release_cuda()


def test_z_image_real_w8a8_dit_accuracy() -> None:
    """W8A8 DiT on GPU stays close to the bfloat16 reference (needs a 16 GiB card)."""
    _require_converted_checkpoint()
    _require_raw_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the W8A8 DiT test")
    device, total = _best_cuda_device()
    if total < 15.5 * 2**30:
        pytest.skip("bfloat16 DiT (~11.5 GiB) needs a GPU with at least 16 GiB")

    from tinyinfer.models.z_image import ZImageConfig, ZImageTransformer
    from tinyinfer.utils.weights import iter_safetensors

    with open(os.path.join(ZIMAGE_MODEL_PATH, "config.json"), encoding="utf-8") as f:
        converted_config = json.load(f)
    if converted_config.get("quantization") != "w8a8":
        pytest.skip("converted checkpoint is not W8A8")

    torch.manual_seed(0)
    latents = (torch.randn(1, 16, 8, 8) * 0.5).to(torch.bfloat16)
    cap = (torch.randn(1, 17, 2560) * 0.1).to(torch.bfloat16)

    reference = ZImageTransformer(
        ZImageConfig.from_dict(converted_config["transformer"]),
        dtype=torch.bfloat16,
        device=torch.device(device),
    )
    reference.load_weights(
        (name, tensor.to(torch.bfloat16))
        for name, tensor in iter_safetensors(os.path.join(ZIMAGE_RAW_PATH, "transformer"))
    )
    reference.eval()
    with torch.no_grad():
        ref_out = reference(
            latents.to(device), cap.to(device), torch.tensor(0.7, device=device)
        ).float().cpu()
    del reference
    _release_cuda()

    quantized = ZImageTransformer(
        ZImageConfig.from_dict(converted_config["transformer"]),
        dtype=torch.bfloat16,
        quantization="w8a8",
    )
    quantized.load_weights(iter_safetensors(os.path.join(ZIMAGE_MODEL_PATH, "transformer")))
    quantized.to(device)
    quantized.eval()
    with torch.no_grad():
        our_out = quantized(
            latents.to(device), cap.to(device), torch.tensor(0.7, device=device)
        ).float().cpu()
    # Random Gaussian caption embeddings are harsher than real prompts: cosine
    # 0.968 here; the full pipeline reaches latents cosine 0.991 / image 0.998.
    assert _cosine(our_out, ref_out) > 0.95
    del quantized, our_out
    _release_cuda()


def test_z_image_real_synthesizer_and_server() -> None:
    """W8A8 checkpoint on the GPU: deterministic synthesis, steps, HTTP parity, memory."""
    _require_converted_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the real synthesizer test")
    from fastapi.testclient import TestClient

    from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer
    from tinyinfer.server.image_http import create_image_app

    device, _ = _best_cuda_device()
    torch_device = int(device.split(":")[1])
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(torch_device)
    synth = ZImageSynthesizer(
        ZIMAGE_MODEL_PATH,
        device=device,
        dtype=torch.bfloat16,
        served_model_name="z-image-turbo",
        offload=True,
    )
    assert synth.model_name == "z-image-turbo"
    prompt = "A red apple on a wooden table, studio photo"
    images = synth.generate(prompt, height=256, width=256, seed=42)
    assert len(images) == 1
    image = images[0]
    assert image.size == (256, 256) and image.mode == "RGB"
    repeat = synth.generate(prompt, height=256, width=256, seed=42)[0]
    assert image.tobytes() == repeat.tobytes()
    other = synth.generate(prompt, height=256, width=256, seed=43)[0]
    assert image.tobytes() != other.tobytes()
    fewer = synth.generate(prompt, height=256, width=256, seed=42, steps=4)[0]
    assert fewer.tobytes() != image.tobytes()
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
        assert served.size == (256, 256) and served.mode == "RGB"
        assert served.tobytes() == image.tobytes()
        stepped = client.post(
            "/v1/images/generations",
            json={"prompt": prompt, "size": "256x256", "seed": 42, "steps": 4, "response_format": "png"},
        )
        assert stepped.status_code == 200
        assert stepped.content != response.content
    del app, synth
    _release_cuda()
