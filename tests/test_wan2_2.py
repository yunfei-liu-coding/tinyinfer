"""Wan2.2-TI2V-5B verification: tiny models vs official code, converter, pipeline.

Tiny (synthetic) models are compared against diffusers / transformers in fp32;
the converter and the synthesizer are tested on a fake checkpoint directory.
Tests that need the real ``Wan2.2-TI2V-5B-Diffusers`` checkpoint are skipped
when the raw directory (``TINYINFER_WAN22_RAW_PATH``, default
``D:\\models\\Wan2.2-TI2V-5B-Diffusers``) or the converted directory
(``TINYINFER_WAN22_MODEL_PATH``, default
``D:\\models\\Wan2.2-TI2V-5B-tinyinfer-w8a8``) is missing.
"""
from __future__ import annotations

import gc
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

WAN22_RAW_PATH = os.environ.get(
    "TINYINFER_WAN22_RAW_PATH", r"D:\models\Wan2.2-TI2V-5B-Diffusers"
)
WAN22_MODEL_PATH = os.environ.get(
    "TINYINFER_WAN22_MODEL_PATH", r"D:\models\Wan2.2-TI2V-5B-tinyinfer-w8a8"
)

# Tiny architectures (head dims 32/16 are supported by tinyops attention kernels).
TINY_TEXT = {
    "vocab_size": 512,
    "d_model": 32,
    "d_ff": 64,
    "d_kv": 16,
    "num_layers": 2,
    "num_heads": 2,
    "layer_norm_epsilon": 1e-6,
    "relative_attention_num_buckets": 8,
    "relative_attention_max_distance": 16,
    "feed_forward_proj": "gated-gelu",
    "dense_act_fn": "gelu_new",
    "is_gated_act": True,
    "dtype": "bfloat16",
}
TINY_DIT = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 2,
    "attention_head_dim": 32,
    "in_channels": 8,
    "out_channels": 8,
    "text_dim": 32,
    "freq_dim": 16,
    "ffn_dim": 64,
    "num_layers": 2,
    "cross_attn_norm": True,
    "qk_norm": "rms_norm_across_heads",
    "eps": 1e-6,
    "image_dim": None,
    "added_kv_proj_dim": None,
    "rope_max_seq_len": 32,
    "pos_embed_seq_len": None,
    "dtype": "bfloat16",
}
TINY_VAE = {
    "base_dim": 8,
    "decoder_base_dim": 8,
    "z_dim": 8,
    "dim_mult": [1, 1],
    "num_res_blocks": 1,
    "attn_scales": [],
    "temperal_downsample": [True],
    "out_channels": 12,
    "in_channels": 12,
    "patch_size": 2,
    "scale_factor_spatial": 4,
    "scale_factor_temporal": 2,
    "is_residual": True,
    "latents_mean": [0.1] * 8,
    "latents_std": [1.5] * 8,
    "dtype": "bfloat16",
}
TINY_PIXEL_MULTIPLE = 8  # vae_scale_factor_spatial * patch_size[1] = 4 * 2
TINY_LATENT_CHANNELS = 8
TINY_MAX_SEQ = 512
TINY_SCHEDULER = {
    "_class_name": "UniPCMultistepScheduler",
    "num_train_timesteps": 1000,
    "flow_shift": 5.0,
    "solver_order": 2,
    "solver_type": "bh2",
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "use_flow_sigmas": True,
    "final_sigmas_type": "zero",
    "lower_order_final": True,
    "timestep_spacing": "linspace",
    "steps_offset": 0,
    "thresholding": False,
    "disable_corrector": [],
    "use_dynamic_shifting": False,
}


def _require_converted_checkpoint() -> None:
    required = (
        "config.json",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/model.safetensors",
        "tokenizer/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(WAN22_MODEL_PATH, name)) for name in required):
        pytest.skip(f"converted Wan2.2 checkpoint not found: {WAN22_MODEL_PATH}")


def _require_raw_checkpoint() -> None:
    required = (
        "model_index.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "vae/config.json",
        "tokenizer/tokenizer.json",
    )
    if not all(os.path.isfile(os.path.join(WAN22_RAW_PATH, name)) for name in required):
        pytest.skip(f"raw Wan2.2 checkpoint not found: {WAN22_RAW_PATH}")
    if not any(
        name.endswith(".safetensors")
        for name in os.listdir(os.path.join(WAN22_RAW_PATH, "transformer"))
    ):
        pytest.skip(f"raw transformer shards missing: {WAN22_RAW_PATH}")


def _cosine(a, b) -> float:
    a = torch.as_tensor(a, dtype=torch.float64).reshape(-1)
    b = torch.as_tensor(b, dtype=torch.float64).reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ tiny model helpers
def _init_tiny_weights(model: torch.nn.Module, scale: float = 0.05) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("norm.weight", "layer_norm.weight", "norm_q.weight", "norm_k.weight")) or (
                name.endswith(".gamma")
            ):
                param.fill_(1.0)
            elif name.endswith(".bias") or name == "bias":
                param.zero_()
            elif name.endswith(("scale_shift_table", "relative_attention_bias.weight")):
                param.normal_(0.0, scale)
            else:
                param.normal_(0.0, scale)


def _tiny_dit(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.wan2_2 import Wan22Transformer, Wan22TransformerConfig

    torch.manual_seed(seed)
    model = Wan22Transformer(Wan22TransformerConfig.from_dict(TINY_DIT), dtype=dtype)
    _init_tiny_weights(model)
    model.eval()
    return model


def _tiny_umt5(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.umt5 import UMT5Config, UMT5EncoderModel

    torch.manual_seed(seed)
    model = UMT5EncoderModel(UMT5Config.from_dict(TINY_TEXT), dtype=dtype)
    _init_tiny_weights(model)
    model.eval()
    return model


def _tiny_vae(seed: int = 0, dtype: torch.dtype = torch.float32):
    from tinyinfer.models.wan_vae import WanVAE, WanVAEConfig

    torch.manual_seed(seed)
    model = WanVAE(WanVAEConfig.from_dict(TINY_VAE), dtype=dtype)
    _init_tiny_weights(model)
    model.eval()
    return model


# ------------------------------------------------------------------ tiny parity tests
def test_umt5_tiny_matches_transformers() -> None:
    transformers = pytest.importorskip("transformers")

    ours = _tiny_umt5(seed=1)
    hf_cfg = transformers.UMT5Config(
        **TINY_TEXT, pad_token_id=0, eos_token_id=1, is_encoder_decoder=True
    )
    ref = transformers.UMT5EncoderModel(hf_cfg).eval()
    ref_state = ref.state_dict()
    # HF state_dict repeats the tied embedding under encoder.embed_tokens.weight.
    expected = {k: v for k, v in ref_state.items() if k != "encoder.embed_tokens.weight"}
    assert set(expected.keys()) == set(ours.state_dict().keys())
    ours.load_weights(ref_state.items())

    torch.manual_seed(0)
    ids = torch.randint(0, TINY_TEXT["vocab_size"], (2, 7))
    mask = torch.ones_like(ids)
    mask[1, 5:] = 0
    with torch.no_grad():
        ref_masked = ref(input_ids=ids, attention_mask=mask).last_hidden_state
        ref_plain = ref(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        our_masked = ours(ids, attention_mask=mask)
        our_plain = ours(ids)
    torch.testing.assert_close(our_masked, ref_masked, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(our_plain, ref_plain, atol=2e-4, rtol=2e-4)


def test_umt5_tiny_w8a8_and_strict_loading() -> None:
    from tinyinfer.layers.linear import LinearBase
    from tinyinfer.models.umt5 import UMT5Config, UMT5EncoderModel

    model = _tiny_umt5(seed=2)
    ids = torch.tensor([[5, 17, 3, 9, 1]])
    with torch.no_grad():
        reference = model(ids)

    quantized = UMT5EncoderModel(
        UMT5Config.from_dict(TINY_TEXT), dtype=torch.float32, quantization="w8a8"
    )
    quantized.load_weights(model.state_dict().items())
    count = quantized.quantize_weights()
    linears = [m for m in quantized.modules() if isinstance(m, LinearBase)]
    assert count == len(linears) == TINY_TEXT["num_layers"] * 7
    assert all(m.is_quantized and m.weight is None for m in linears)
    assert quantized.shared.weight is not None and quantized.shared.weight.dtype == torch.float32
    quantized.eval()
    with torch.no_grad():
        out = quantized(ids)
    assert _cosine(out, reference) > 0.98

    # Pre-quantized tensors (int8 weight + weight_scale) load without bf16 weights.
    import tinyops

    prequant = UMT5EncoderModel(
        UMT5Config.from_dict(TINY_TEXT), dtype=torch.float32, quantization="w8a8"
    )
    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith(".weight") and value.ndim == 2 and name != "shared.weight" and not name.endswith(
            "relative_attention_bias.weight"
        ):
            weight_q, scale = tinyops.quantize_per_channel(value.contiguous())
            tensors[name] = weight_q
            tensors[name[: -len("weight")] + "weight_scale"] = scale
        else:
            tensors[name] = value
    prequant.load_weights(tensors.items())
    assert prequant.encoder.block[0].layer[0].SelfAttention.q.is_quantized
    assert prequant.shared.weight is not None and prequant.shared.weight.dtype == torch.float32
    with torch.no_grad():
        assert torch.allclose(prequant(ids), out, atol=1e-5)

    bad = dict(model.state_dict())
    bad["nonexistent.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        UMT5EncoderModel(UMT5Config.from_dict(TINY_TEXT)).load_weights(bad.items())
    partial = {k: v for k, v in model.state_dict().items() if k != "shared.weight"}
    with pytest.raises(RuntimeError):
        UMT5EncoderModel(UMT5Config.from_dict(TINY_TEXT)).load_weights(partial.items())


def test_wan_transformer_tiny_matches_diffusers() -> None:
    diffusers = pytest.importorskip("diffusers")

    ours = _tiny_dit(seed=3)
    ref = diffusers.WanTransformer3DModel(
        patch_size=tuple(TINY_DIT["patch_size"]),
        num_attention_heads=TINY_DIT["num_attention_heads"],
        attention_head_dim=TINY_DIT["attention_head_dim"],
        in_channels=TINY_DIT["in_channels"],
        out_channels=TINY_DIT["out_channels"],
        text_dim=TINY_DIT["text_dim"],
        freq_dim=TINY_DIT["freq_dim"],
        ffn_dim=TINY_DIT["ffn_dim"],
        num_layers=TINY_DIT["num_layers"],
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=TINY_DIT["rope_max_seq_len"],
    )
    ref.load_state_dict(ours.state_dict(), strict=True)
    ref.eval()

    torch.manual_seed(4)
    latents = torch.randn(2, TINY_DIT["in_channels"], 2, 8, 8) * 0.5
    encoder_hidden_states = torch.randn(2, 5, TINY_DIT["text_dim"]) * 0.1
    timestep_1d = torch.tensor([500.0, 300.0])
    with torch.no_grad():
        ref_1d = ref(latents, timestep_1d, encoder_hidden_states, return_dict=False)[0]
        our_1d = ours(latents, timestep_1d, encoder_hidden_states)
    torch.testing.assert_close(our_1d, ref_1d, atol=2e-4, rtol=2e-4)

    # TI2V expand_timesteps path: per-token timestep (B, num_tokens).
    seq_len = 2 * (8 // 2) * (8 // 2)
    timestep_2d = torch.full((2, seq_len), 500.0)
    with torch.no_grad():
        ref_2d = ref(latents, timestep_2d, encoder_hidden_states, return_dict=False)[0]
        our_2d = ours(latents, timestep_2d, encoder_hidden_states)
    torch.testing.assert_close(our_2d, ref_2d, atol=2e-4, rtol=2e-4)

    # Non-square / single-frame latents.
    latents2 = torch.randn(1, TINY_DIT["in_channels"], 1, 4, 6) * 0.5
    enc2 = torch.randn(1, 3, TINY_DIT["text_dim"]) * 0.1
    ts2 = torch.full((1, 1 * (4 // 2) * (6 // 2)), 123.0)
    with torch.no_grad():
        ref2 = ref(latents2, ts2, enc2, return_dict=False)[0]
        our2 = ours(latents2, ts2, enc2)
    torch.testing.assert_close(our2, ref2, atol=2e-4, rtol=2e-4)


def test_wan_transformer_tiny_w8a8_and_strict_loading() -> None:
    from tinyinfer.layers.linear import LinearBase
    from tinyinfer.models.wan2_2 import (
        KEEP_FP_PREFIXES,
        Wan22Transformer,
        Wan22TransformerConfig,
    )

    model = _tiny_dit(seed=5)
    torch.manual_seed(6)
    latents = torch.randn(1, TINY_DIT["in_channels"], 2, 8, 8) * 0.5
    enc = torch.randn(1, 5, TINY_DIT["text_dim"]) * 0.1
    timestep = torch.full((1, 2 * 4 * 4), 500.0)
    with torch.no_grad():
        reference = model(latents, timestep, enc)

    quantized = Wan22Transformer(
        Wan22TransformerConfig.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
    )
    quantized.load_weights(model.state_dict().items())
    count = quantized.quantize_weights()
    skipped = [
        name
        for name, module in quantized.named_modules()
        if isinstance(module, LinearBase)
        and (name == "proj_out" or name.startswith(KEEP_FP_PREFIXES))
    ]
    linears = [m for m in quantized.modules() if isinstance(m, LinearBase)]
    assert skipped and count == len(linears) - len(skipped)
    assert quantized.blocks[0].attn1.to_q.is_quantized
    assert quantized.blocks[0].attn2.to_out[0].is_quantized
    assert quantized.blocks[0].ffn.net[0].proj.is_quantized
    assert quantized.blocks[0].ffn.net[2].is_quantized
    assert not quantized.condition_embedder.time_embedder.linear_1.is_quantized
    assert not quantized.condition_embedder.time_proj.is_quantized
    assert not quantized.condition_embedder.text_embedder.linear_1.is_quantized
    assert not quantized.proj_out.is_quantized
    assert quantized.patch_embedding.weight.dtype == torch.float32
    quantized.eval()
    with torch.no_grad():
        out = quantized(latents, timestep, enc)
    assert _cosine(out, reference) > 0.98

    # Pre-quantized tensors load without bf16 weights.
    import tinyops

    prequant = Wan22Transformer(
        Wan22TransformerConfig.from_dict(TINY_DIT), dtype=torch.float32, quantization="w8a8"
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
    assert prequant.blocks[0].attn1.to_q.is_quantized
    assert not prequant.condition_embedder.time_proj.is_quantized
    with torch.no_grad():
        assert torch.allclose(prequant(latents, timestep, enc), out, atol=1e-5)

    bad = dict(model.state_dict())
    bad["nonexistent.weight"] = torch.zeros(1)
    with pytest.raises(KeyError):
        Wan22Transformer(Wan22TransformerConfig.from_dict(TINY_DIT)).load_weights(bad.items())
    partial = {k: v for k, v in model.state_dict().items() if k != "scale_shift_table"}
    with pytest.raises(RuntimeError):
        Wan22Transformer(Wan22TransformerConfig.from_dict(TINY_DIT)).load_weights(partial.items())


def test_wan_vae_tiny_matches_diffusers() -> None:
    diffusers = pytest.importorskip("diffusers")

    ours = _tiny_vae(seed=7)
    ref = diffusers.AutoencoderKLWan(
        base_dim=TINY_VAE["base_dim"],
        decoder_base_dim=TINY_VAE["decoder_base_dim"],
        z_dim=TINY_VAE["z_dim"],
        dim_mult=list(TINY_VAE["dim_mult"]),
        num_res_blocks=TINY_VAE["num_res_blocks"],
        attn_scales=list(TINY_VAE["attn_scales"]),
        temperal_downsample=list(TINY_VAE["temperal_downsample"]),
        latents_mean=list(TINY_VAE["latents_mean"]),
        latents_std=list(TINY_VAE["latents_std"]),
        is_residual=True,
        in_channels=TINY_VAE["in_channels"],
        out_channels=TINY_VAE["out_channels"],
        patch_size=TINY_VAE["patch_size"],
        scale_factor_spatial=TINY_VAE["scale_factor_spatial"],
        scale_factor_temporal=TINY_VAE["scale_factor_temporal"],
    ).eval()
    ref.load_state_dict(ours.state_dict(), strict=True)

    for frames in (1, 2, 3):
        torch.manual_seed(frames)
        z = torch.randn(1, TINY_VAE["z_dim"], frames, 4, 4)
        with torch.no_grad():
            ref_out = ref.decode(z, return_dict=False)[0]
            our_out = ours.decode(z)
        assert our_out.shape == ref_out.shape == (1, 3, 2 * frames - 1, 16, 16)
        torch.testing.assert_close(our_out, ref_out, atol=2e-4, rtol=2e-4)

    # Encoder: T=1 (I2V condition) and multi-chunk T=5.
    for frames in (1, 5):
        torch.manual_seed(10 + frames)
        x = torch.randn(1, 3, frames, 16, 24).clamp(-1.0, 1.0)
        with torch.no_grad():
            ref_enc = ref.encode(x, return_dict=False)[0].mode()
            our_enc = ours.encode(x)
        assert our_enc.shape == ref_enc.shape == (1, TINY_VAE["z_dim"], (frames - 1) // 2 + 1, 4, 6)
        torch.testing.assert_close(our_enc, ref_enc, atol=2e-4, rtol=2e-4)


def test_unipc_scheduler_matches_diffusers() -> None:
    diffusers = pytest.importorskip("diffusers")
    from tinyinfer.sampling.unipc import UniPCConfig, UniPCMultistepScheduler

    for steps in (1, 4, 7):
        raw = {k: v for k, v in TINY_SCHEDULER.items() if k != "_class_name"}
        ref = diffusers.UniPCMultistepScheduler(**raw)
        ref.set_timesteps(steps, device="cpu")
        ref.set_begin_index(0)
        ours = UniPCMultistepScheduler(UniPCConfig.from_dict(TINY_SCHEDULER))
        ours.set_timesteps(steps, device="cpu")
        assert torch.equal(ours.timesteps, ref.timesteps)
        torch.testing.assert_close(ours.sigmas, ref.sigmas, atol=0.0, rtol=0.0)
        torch.manual_seed(steps)
        latents = torch.randn(1, 4, 2, 4, 4)
        ref_lat = latents.clone()
        our_lat = latents.clone()
        for t in ref.timesteps:
            pred = torch.randn_like(latents)
            ref_lat = ref.step(pred, t, ref_lat, return_dict=False)[0]
            our_lat = ours.step(pred, t, our_lat)
        torch.testing.assert_close(our_lat, ref_lat, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        UniPCConfig.from_dict({**TINY_SCHEDULER, "prediction_type": "epsilon"})
    with pytest.raises(ValueError):
        UniPCConfig.from_dict({**TINY_SCHEDULER, "use_flow_sigmas": False})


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
    tokenizer.add_special_tokens(["<pad>", "</s>"])
    tokenizer.save(str(path))


def _build_tiny_source(root: Path) -> None:
    from safetensors.torch import save_file

    for sub in ("transformer", "text_encoder", "vae", "tokenizer", "scheduler"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "boundary_ratio": None,
                "expand_timesteps": True,
            }
        ),
        encoding="utf-8",
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps(TINY_DIT), encoding="utf-8"
    )
    (root / "text_encoder" / "config.json").write_text(
        json.dumps({**TINY_TEXT, "torch_dtype": "bfloat16"}), encoding="utf-8"
    )
    (root / "vae" / "config.json").write_text(
        json.dumps(
            {
                **{k: v for k, v in TINY_VAE.items() if k != "dtype"},
                "dropout": 0.0,
                "clip_output": False,
            }
        ),
        encoding="utf-8",
    )
    (root / "scheduler" / "scheduler_config.json").write_text(
        json.dumps(TINY_SCHEDULER), encoding="utf-8"
    )
    _build_tiny_tokenizer(root / "tokenizer" / "tokenizer.json")

    dit = _tiny_dit(seed=0)
    save_file(
        {k: v.to(torch.bfloat16) for k, v in dit.state_dict().items()},
        str(root / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    text = _tiny_umt5(seed=0)
    save_file(
        {k: v.to(torch.bfloat16) for k, v in text.state_dict().items()},
        str(root / "text_encoder" / "model.safetensors"),
    )
    vae = _tiny_vae(seed=0)
    vae_state = {k: v.to(torch.bfloat16) for k, v in vae.state_dict().items()}
    save_file(vae_state, str(root / "vae" / "diffusion_pytorch_model.safetensors"))


@pytest.fixture(scope="module")
def tiny_converted(tmp_path_factory) -> Path:
    from tools.convert_wan2_2_checkpoint import convert

    base = tmp_path_factory.mktemp("wan2_2")
    source = base / "source"
    output = base / "converted"
    _build_tiny_source(source)
    convert(str(source), str(output), quantize=None)
    return output


@pytest.fixture(scope="module")
def tiny_converted_w8a8(tmp_path_factory, tiny_converted) -> Path:
    from tools.convert_wan2_2_checkpoint import convert

    output = tiny_converted.parent / "converted-w8a8"
    convert(str(tiny_converted.parent / "source"), str(output), quantize="w8a8")
    return output


def test_convert_tiny_checkpoint(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from safetensors import safe_open

    config = json.loads((tiny_converted / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "wan2_2"
    assert config["quantization"] is None
    assert config["vae_scale_factor_temporal"] == TINY_VAE["scale_factor_temporal"]
    assert config["vae_scale_factor_spatial"] == TINY_VAE["scale_factor_spatial"]
    assert config["latent_channels"] == TINY_VAE["z_dim"]
    assert config["patch_size"] == TINY_DIT["patch_size"]
    assert config["flow_shift"] == 5.0
    assert config["num_frames"] == 81
    assert config["num_inference_steps"] == 50
    assert config["guidance_scale"] == 5.0
    assert config["max_sequence_length"] == 512
    assert config["scheduler"]["flow_shift"] == 5.0
    assert config["scheduler"]["solver_type"] == "bh2"
    assert config["text_encoder"]["d_model"] == TINY_TEXT["d_model"]
    assert config["transformer"]["num_layers"] == TINY_DIT["num_layers"]
    assert config["vae"]["dim_mult"] == TINY_VAE["dim_mult"]
    assert (tiny_converted / "tokenizer" / "tokenizer.json").is_file()

    def keys(directory: str) -> dict[str, str]:
        with safe_open(os.path.join(directory, "model.safetensors"), framework="pt", device="cpu") as f:
            return {name: f.get_slice(name).get_dtype() for name in f.keys()}  # noqa: SIM118

    dit_keys = keys(str(tiny_converted / "transformer"))
    assert dit_keys["patch_embedding.weight"] == "BF16"
    assert dit_keys["blocks.0.attn1.to_q.weight"] == "BF16"
    assert dit_keys["blocks.0.attn1.norm_q.weight"] == "BF16"
    assert dit_keys["condition_embedder.time_embedder.linear_1.weight"] == "BF16"
    assert dit_keys["proj_out.weight"] == "BF16"
    assert "blocks.0.attn1.to_q.weight_scale" not in dit_keys

    text_keys = keys(str(tiny_converted / "text_encoder"))
    assert text_keys["shared.weight"] == "BF16"
    assert text_keys["encoder.block.0.layer.0.SelfAttention.q.weight"] == "BF16"
    assert text_keys["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] == "BF16"
    assert text_keys["encoder.final_layer_norm.weight"] == "BF16"
    assert "encoder.embed_tokens.weight" not in text_keys

    vae_keys = keys(str(tiny_converted / "vae"))
    assert vae_keys["encoder.conv_in.weight"] == "BF16"
    assert vae_keys["encoder.conv_out.weight"] == "BF16"
    assert vae_keys["encoder.down_blocks.0.downsampler.time_conv.weight"] == "BF16"
    assert vae_keys["quant_conv.weight"] == "BF16"
    assert vae_keys["post_quant_conv.weight"] == "BF16"
    assert vae_keys["decoder.conv_in.weight"] == "BF16"
    assert vae_keys["decoder.mid_block.attentions.0.to_qkv.weight"] == "BF16"

    w8a8_dit = keys(str(tiny_converted_w8a8 / "transformer"))
    assert w8a8_dit["blocks.0.attn1.to_q.weight"] == "I8"
    assert w8a8_dit["blocks.0.attn1.to_q.weight_scale"] == "F32"
    assert w8a8_dit["blocks.0.attn2.to_out.0.weight"] == "I8"
    assert w8a8_dit["blocks.0.ffn.net.0.proj.weight"] == "I8"
    assert w8a8_dit["blocks.0.ffn.net.2.weight"] == "I8"
    # precision-sensitive DiT modules stay bfloat16
    assert w8a8_dit["blocks.0.attn1.norm_q.weight"] == "BF16"
    assert w8a8_dit["blocks.0.scale_shift_table"] == "BF16"
    assert w8a8_dit["blocks.0.norm2.weight"] == "BF16"
    assert w8a8_dit["condition_embedder.time_embedder.linear_1.weight"] == "BF16"
    assert w8a8_dit["condition_embedder.time_proj.weight"] == "BF16"
    assert w8a8_dit["condition_embedder.text_embedder.linear_1.weight"] == "BF16"
    assert w8a8_dit["patch_embedding.weight"] == "BF16"
    assert w8a8_dit["proj_out.weight"] == "BF16"
    assert w8a8_dit["scale_shift_table"] == "BF16"

    w8a8_text = keys(str(tiny_converted_w8a8 / "text_encoder"))
    assert w8a8_text["shared.weight"] == "BF16"
    assert w8a8_text["encoder.block.0.layer.0.SelfAttention.q.weight"] == "I8"
    assert w8a8_text["encoder.block.0.layer.0.SelfAttention.q.weight_scale"] == "F32"
    assert w8a8_text["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"] == "I8"
    assert w8a8_text["encoder.block.0.layer.1.DenseReluDense.wo.weight"] == "I8"
    assert (
        w8a8_text["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] == "BF16"
    )
    assert w8a8_text["encoder.block.0.layer.0.layer_norm.weight"] == "BF16"
    assert w8a8_text["encoder.final_layer_norm.weight"] == "BF16"

    w8a8_vae = keys(str(tiny_converted_w8a8 / "vae"))
    assert all(dtype == "BF16" for dtype in w8a8_vae.values())
    w8a8_config = json.loads((tiny_converted_w8a8 / "config.json").read_text(encoding="utf-8"))
    assert w8a8_config["quantization"] == "w8a8"

    from tools.convert_wan2_2_checkpoint import convert

    with pytest.raises(FileNotFoundError):
        convert(str(tiny_converted.parent / "missing"), str(tiny_converted.parent / "x"))
    with pytest.raises(ValueError):
        convert(str(tiny_converted.parent / "source"), str(tiny_converted.parent / "y"), quantize="int4")


# ------------------------------------------------------------------ tiny pipeline
def _tiny_synthesizer(path: Path, **kwargs):
    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    return Wan22Synthesizer(str(path), device="cpu", dtype=torch.float32, **kwargs)


def test_synthesizer_tiny_generate(tiny_converted: Path) -> None:
    from tinyinfer.video.wan2_2_synthesizer import prompt_clean

    assert prompt_clean("  a   tiny\ncat &amp; dog  ") == "a tiny cat & dog"

    synth = _tiny_synthesizer(tiny_converted)
    assert synth.model_name == "converted"
    assert synth.quantization is None
    assert synth.num_inference_steps == 50
    assert synth.guidance_scale == 5.0
    assert synth.scheduler_config.flow_shift == 5.0
    assert synth.vae_scale_factor_temporal == TINY_VAE["scale_factor_temporal"]
    assert synth.vae_scale_factor_spatial == TINY_VAE["scale_factor_spatial"]
    assert synth.pixel_multiple == TINY_PIXEL_MULTIPLE
    assert synth.latent_channels == TINY_LATENT_CHANNELS
    assert synth.max_sequence_length == TINY_MAX_SEQ
    assert synth.eos_token_id == synth.tokenizer.token_to_id("</s>")

    embeds = synth.encode_prompt("a tiny cat")
    assert embeds.shape == (1, TINY_MAX_SEQ, TINY_TEXT["d_model"])
    assert embeds.dtype == torch.float32
    real_len = len(synth.tokenizer.encode("a tiny cat", add_special_tokens=False).ids) + 1
    assert torch.all(embeds[:, real_len:] == 0)
    assert torch.any(embeds[:, :real_len] != 0)

    frames = synth.generate("a tiny cat", height=16, width=16, num_frames=5, seed=7, steps=2)
    assert len(frames) == 5
    for frame in frames:
        assert frame.size == (16, 16) and frame.mode == "RGB"

    # Same seed -> identical pixels; different seed -> different pixels.
    again = synth.generate("a tiny cat", height=16, width=16, num_frames=5, seed=7, steps=2)
    assert [f.tobytes() for f in frames] == [f.tobytes() for f in again]
    other = synth.generate("a tiny cat", height=16, width=16, num_frames=5, seed=8, steps=2)
    assert [f.tobytes() for f in frames] != [f.tobytes() for f in other]

    # steps override changes the result.
    short = synth.generate("a tiny cat", height=16, width=16, num_frames=5, seed=7, steps=1)
    assert [f.tobytes() for f in short] != [f.tobytes() for f in frames]
    assert [f.tobytes() for f in synth.generate("a tiny cat", height=16, width=16, num_frames=5, seed=7, steps=1)] == [
        f.tobytes() for f in short
    ]

    # num_frames is rounded to temporal * k + 1 (2k + 1 for the tiny VAE).
    assert len(synth.generate("a tiny cat", height=16, width=16, num_frames=2, seed=7, steps=1)) == 3
    assert len(synth.generate("a tiny cat", height=16, width=16, num_frames=4, seed=7, steps=1)) == 5
    assert len(synth.generate("a tiny cat", height=16, width=16, num_frames=6, seed=7, steps=1)) == 7

    # Explicit latents override the noise.
    latents = torch.zeros(1, TINY_LATENT_CHANNELS, 3, 4, 4)
    final, shape = synth.sample_latents(
        embeds, 16, 16, 5, steps=1, latents=latents, guidance_scale=1.0
    )
    assert shape == (3, 4, 4) and final.shape == (1, TINY_LATENT_CHANNELS, 3, 4, 4)
    decoded = synth.decode_latents(final)
    assert len(decoded) == 5 and decoded[0].size == (16, 16)

    # CFG branch: guidance_scale > 1 needs negative embeddings and changes output.
    cfg = synth.generate(
        "a tiny cat",
        height=16,
        width=16,
        num_frames=5,
        seed=7,
        steps=1,
        guidance_scale=2.0,
        negative_prompt="blurry",
    )
    assert [f.tobytes() for f in cfg] != [f.tobytes() for f in short]
    with pytest.raises(ValueError):
        synth.sample_latents(embeds, 16, 16, 5, steps=1, guidance_scale=2.0)

    # I2V: first-frame image conditioning (resized to the output size).
    from PIL import Image

    image = Image.new("RGB", (24, 12), (200, 120, 40))
    frames_i2v = synth.generate(
        "a tiny cat", image=image, height=16, width=16, num_frames=5, seed=7, steps=2
    )
    assert len(frames_i2v) == 5
    for frame in frames_i2v:
        assert frame.size == (16, 16) and frame.mode == "RGB"
    again_i2v = synth.generate(
        "a tiny cat", image=image, height=16, width=16, num_frames=5, seed=7, steps=2
    )
    assert [f.tobytes() for f in frames_i2v] == [f.tobytes() for f in again_i2v]
    assert [f.tobytes() for f in frames_i2v] != [f.tobytes() for f in frames]
    # RGBA / non-RGB inputs are converted, and latent frame 0 is pinned to the condition.
    condition = synth.encode_image_condition(image.convert("L"), 16, 16)
    assert condition.shape == (1, TINY_LATENT_CHANNELS, 1, 4, 4)
    i2v_lat, _ = synth.sample_latents(
        embeds,
        16,
        16,
        5,
        steps=1,
        latents=torch.zeros(1, TINY_LATENT_CHANNELS, 3, 4, 4),
        guidance_scale=1.0,
        condition=condition,
    )
    torch.testing.assert_close(i2v_lat[:, :, 0], condition[:, :, 0], atol=0.0, rtol=0.0)
    with pytest.raises(ValueError):
        synth.sample_latents(
            embeds, 16, 16, 5, steps=1, guidance_scale=1.0,
            condition=torch.zeros(1, TINY_LATENT_CHANNELS, 2, 4, 4),
        )
    with pytest.raises(TypeError):
        synth.generate("a tiny cat", image="not-an-image", height=16, width=16, num_frames=5, steps=1)  # type: ignore[arg-type]

    for kwargs in (
        {"height": 0, "width": 16},
        {"height": 16, "width": -8},
        {"height": 4, "width": 16},
        {"height": 16, "width": 16, "num_frames": 0},
        {"height": 16, "width": 16, "steps": 0},
    ):
        with pytest.raises(ValueError):
            synth.generate("a tiny cat", **kwargs)
    with pytest.raises(TypeError):
        synth.generate(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        synth.generate("a tiny cat", height=16, width=16, num_frames=5, steps=1, guidance_scale=2.0, negative_prompt=3)  # type: ignore[arg-type]


def test_synthesizer_tiny_matches_diffusers_reference(tiny_converted: Path) -> None:
    """Tiny pipeline (UMT5 -> DiT -> UniPC -> VAE) vs diffusers components."""
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")

    synth = _tiny_synthesizer(tiny_converted)
    config = synth.config

    # Reference text encoder.
    hf_t5 = transformers.UMT5EncoderModel(
        transformers.UMT5Config(
            **TINY_TEXT, pad_token_id=0, eos_token_id=1, is_encoder_decoder=True
        )
    ).eval()
    missing, unexpected = hf_t5.load_state_dict(synth.text_encoder.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) <= {"encoder.embed_tokens.weight"}
    hf_t5.eval()

    prompt, negative = "a tiny cat", "blurry"
    ids = synth.tokenizer.encode(prompt, add_special_tokens=False).ids + [synth.eos_token_id]
    seq = len(ids)
    padded_ids = torch.tensor([ids + [0] * (TINY_MAX_SEQ - seq)])
    mask = torch.zeros_like(padded_ids)
    mask[:, :seq] = 1
    with torch.no_grad():
        ref_embeds = hf_t5(input_ids=padded_ids, attention_mask=mask).last_hidden_state[:, :seq]
        ref_embeds = torch.nn.functional.pad(ref_embeds, (0, 0, 0, TINY_MAX_SEQ - seq))
        our_embeds = synth.encode_prompt(prompt)
        neg_embeds = synth.encode_prompt(negative)
    torch.testing.assert_close(our_embeds, ref_embeds, atol=2e-4, rtol=2e-4)

    # Reference DiT.
    hf_dit = diffusers.WanTransformer3DModel(
        patch_size=tuple(TINY_DIT["patch_size"]),
        num_attention_heads=TINY_DIT["num_attention_heads"],
        attention_head_dim=TINY_DIT["attention_head_dim"],
        in_channels=TINY_DIT["in_channels"],
        out_channels=TINY_DIT["out_channels"],
        text_dim=TINY_DIT["text_dim"],
        freq_dim=TINY_DIT["freq_dim"],
        ffn_dim=TINY_DIT["ffn_dim"],
        num_layers=TINY_DIT["num_layers"],
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=TINY_DIT["rope_max_seq_len"],
    )
    hf_dit.load_state_dict(synth.transformer.state_dict(), strict=True)
    hf_dit.eval()

    # Reference VAE.
    hf_vae = diffusers.AutoencoderKLWan(
        base_dim=TINY_VAE["base_dim"],
        decoder_base_dim=TINY_VAE["decoder_base_dim"],
        z_dim=TINY_VAE["z_dim"],
        dim_mult=list(TINY_VAE["dim_mult"]),
        num_res_blocks=TINY_VAE["num_res_blocks"],
        attn_scales=list(TINY_VAE["attn_scales"]),
        temperal_downsample=list(TINY_VAE["temperal_downsample"]),
        latents_mean=list(TINY_VAE["latents_mean"]),
        latents_std=list(TINY_VAE["latents_std"]),
        is_residual=True,
        in_channels=TINY_VAE["in_channels"],
        out_channels=TINY_VAE["out_channels"],
        patch_size=TINY_VAE["patch_size"],
        scale_factor_spatial=TINY_VAE["scale_factor_spatial"],
        scale_factor_temporal=TINY_VAE["scale_factor_temporal"],
    ).eval()
    hf_vae.load_state_dict(synth.vae.state_dict(), strict=True)

    # Reference denoising loop.
    steps, guidance = 3, 2.0
    height, width, num_frames = 16, 16, 5
    raw_sched = {k: v for k, v in config["scheduler"].items() if k != "_class_name"}
    ref_sched = diffusers.UniPCMultistepScheduler(**raw_sched)
    ref_sched.set_timesteps(steps, device="cpu")
    ref_sched.set_begin_index(0)
    latents = synth._initial_latents(3, 4, 4, seed=5)
    ref_lat = latents.clone()
    seq_len = 3 * 2 * 2
    for t in ref_sched.timesteps:
        timestep = torch.full((1, seq_len), float(t), dtype=torch.float32)
        with torch.no_grad():
            pos = hf_dit(ref_lat.to(torch.float32), timestep, our_embeds, return_dict=False)[0].float()
            neg = hf_dit(ref_lat.to(torch.float32), timestep, neg_embeds, return_dict=False)[0].float()
        noise_pred = neg + guidance * (pos - neg)
        ref_lat = ref_sched.step(noise_pred, t, ref_lat, return_dict=False)[0]

    our_lat, shape = synth.sample_latents(
        our_embeds,
        height,
        width,
        num_frames,
        steps=steps,
        seed=5,
        negative_prompt_embeds=neg_embeds,
        guidance_scale=guidance,
    )
    assert shape == (3, 4, 4)
    torch.testing.assert_close(our_lat, ref_lat, atol=2e-4, rtol=2e-4)

    mean = torch.tensor(TINY_VAE["latents_mean"], dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(TINY_VAE["latents_std"], dtype=torch.float32).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        ref_video = hf_vae.decode(ref_lat / (1.0 / std) + mean, return_dict=False)[0]
    ref_frames = [
        ((ref_video[0, :, i] * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() * 255.0)
        .round()
        .astype("uint8")
        for i in range(ref_video.shape[2])
    ]
    our_frames = synth.decode_latents(our_lat)
    assert len(our_frames) == len(ref_frames) == 5
    import numpy as np

    for frame, ref_frame in zip(our_frames, ref_frames):
        ours_np = np.asarray(frame)
        assert int(np.abs(ours_np.astype(int) - ref_frame.astype(int)).max()) <= 1

    # ---- I2V: first-frame condition + masked denoising loop.
    from PIL import Image

    torch.manual_seed(21)
    pixels = torch.randint(0, 256, (16, 16, 3), dtype=torch.uint8).numpy()
    image = Image.fromarray(pixels, mode="RGB")
    image_tensor = torch.from_numpy(pixels.astype("float32") / 255.0).permute(2, 0, 1)
    image_tensor = (image_tensor * 2.0 - 1.0).unsqueeze(0).unsqueeze(2)
    with torch.no_grad():
        ref_condition = hf_vae.encode(image_tensor, return_dict=False)[0].mode()
    ref_condition = (ref_condition - mean) / std
    our_condition = synth.encode_image_condition(image, height, width)
    assert our_condition.shape == ref_condition.shape == (1, TINY_LATENT_CHANNELS, 1, 4, 4)
    torch.testing.assert_close(our_condition, ref_condition, atol=2e-4, rtol=2e-4)

    ref_sched_i2v = diffusers.UniPCMultistepScheduler(**raw_sched)
    ref_sched_i2v.set_timesteps(steps, device="cpu")
    ref_sched_i2v.set_begin_index(0)
    ref_lat = latents.clone()
    mask = torch.ones(1, 1, 3, 4, 4)
    mask[:, :, 0] = 0
    p_t, p_h, p_w = TINY_DIT["patch_size"]
    for t in ref_sched_i2v.timesteps:
        model_input = (1 - mask) * ref_condition + mask * ref_lat
        temp_ts = (mask[0][0][:, ::p_h, ::p_w] * t).flatten()
        timestep = temp_ts.unsqueeze(0)
        with torch.no_grad():
            pos = hf_dit(model_input.to(torch.float32), timestep, our_embeds, return_dict=False)[0].float()
            neg = hf_dit(model_input.to(torch.float32), timestep, neg_embeds, return_dict=False)[0].float()
        noise_pred = neg + guidance * (pos - neg)
        ref_lat = ref_sched_i2v.step(noise_pred, t, ref_lat, return_dict=False)[0]
    ref_lat = (1 - mask) * ref_condition + mask * ref_lat

    our_i2v_lat, _ = synth.sample_latents(
        our_embeds,
        height,
        width,
        num_frames,
        steps=steps,
        seed=5,
        negative_prompt_embeds=neg_embeds,
        guidance_scale=guidance,
        condition=our_condition,
    )
    torch.testing.assert_close(our_i2v_lat, ref_lat, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(our_i2v_lat[:, :, 0], our_condition[:, :, 0], atol=0.0, rtol=0.0)

    our_i2v_frames = synth.generate(
        prompt,
        image=image,
        height=height,
        width=width,
        num_frames=num_frames,
        seed=5,
        steps=steps,
        guidance_scale=guidance,
        negative_prompt=negative,
    )
    assert [f.tobytes() for f in our_i2v_frames] == [
        f.tobytes() for f in synth.decode_latents(our_i2v_lat)
    ]


def test_synthesizer_tiny_w8a8(tiny_converted: Path, tiny_converted_w8a8: Path) -> None:
    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    float_synth = _tiny_synthesizer(tiny_converted)
    quant_synth = Wan22Synthesizer(
        str(tiny_converted_w8a8), device="cpu", dtype=torch.float32
    )
    assert quant_synth.quantization == "w8a8"
    assert quant_synth.transformer.blocks[0].attn1.to_q.is_quantized
    assert quant_synth.text_encoder.encoder.block[0].layer[0].SelfAttention.q.is_quantized
    assert not quant_synth.transformer.condition_embedder.time_proj.is_quantized
    assert not quant_synth.transformer.proj_out.is_quantized
    assert quant_synth.text_encoder.shared.weight is not None
    assert quant_synth.vae.decoder.conv_in.weight.dtype == torch.float32

    embeds_float = float_synth.encode_prompt("a tiny cat")
    embeds_quant = quant_synth.encode_prompt("a tiny cat")
    assert _cosine(embeds_float, embeds_quant) > 0.98

    latents = torch.randn(
        1, TINY_LATENT_CHANNELS, 3, 4, 4, generator=torch.Generator().manual_seed(0)
    )
    out_float, _ = float_synth.sample_latents(
        embeds_float, 16, 16, 5, steps=2, latents=latents.clone(), guidance_scale=1.0
    )
    out_quant, _ = quant_synth.sample_latents(
        embeds_quant, 16, 16, 5, steps=2, latents=latents.clone(), guidance_scale=1.0
    )
    assert _cosine(out_float, out_quant) > 0.95

    # On-the-fly quantization from the float checkpoint matches the pre-quantized one.
    inline = Wan22Synthesizer(
        str(tiny_converted), device="cpu", dtype=torch.float32, quantization="w8a8"
    )
    assert inline.quantization == "w8a8"
    out_inline, _ = inline.sample_latents(
        inline.encode_prompt("a tiny cat"),
        16,
        16,
        5,
        steps=2,
        latents=latents.clone(),
        guidance_scale=1.0,
    )
    torch.testing.assert_close(out_inline, out_quant, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------ HTTP server
def test_video_http_tiny(tiny_converted: Path) -> None:
    import base64
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from tinyinfer.server.video_http import build_contact_sheet, create_video_app, encode_mp4

    frames = [Image.new("RGB", (32, 32), (i * 40 % 256, 60, 120)) for i in range(5)]
    sheet = build_contact_sheet(frames)
    assert sheet.mode == "RGB" and sheet.size[0] == 320 * 3
    mp4 = encode_mp4(frames, fps=24)
    assert mp4[4:8] == b"ftyp" and len(mp4) > 100

    synth = _tiny_synthesizer(tiny_converted)
    app = create_video_app(synth)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/models").json()["data"][0]["id"] == "converted"

        response = client.post(
            "/v1/videos/generations",
            json={"prompt": "a tiny cat", "size": "32x32", "num_frames": 5, "steps": 2, "seed": 3},
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "video/mp4"
        assert response.headers["x-num-frames"] == "5"
        assert response.headers["x-width"] == "32" and response.headers["x-height"] == "32"
        assert response.content[4:8] == b"ftyp"

        payload = client.post(
            "/v1/videos/generations",
            json={
                "prompt": "a tiny cat",
                "size": "32x32",
                "num_frames": 5,
                "steps": 2,
                "seed": 3,
                "response_format": "json",
            },
        )
        assert payload.status_code == 200, payload.text
        item = payload.json()["data"][0]
        assert item["num_frames"] == 5 and item["width"] == 32 and item["height"] == 32
        assert item["fps"] == 24
        assert base64.b64decode(item["b64_json"])[4:8] == b"ftyp"
        decoded_sheet = Image.open(io.BytesIO(base64.b64decode(item["contact_sheet"])))
        assert decoded_sheet.mode == "RGB"

        # Different steps change the output frames.
        stepped = client.post(
            "/v1/videos/generations",
            json={
                "prompt": "a tiny cat",
                "size": "32x32",
                "num_frames": 5,
                "steps": 1,
                "seed": 3,
                "response_format": "json",
            },
        ).json()["data"][0]
        assert stepped["b64_json"] != item["b64_json"]

        # I2V: base64 / data URL first frame is accepted and changes the output.
        first_frame = Image.new("RGB", (32, 32), (200, 100, 40))
        buffer = io.BytesIO()
        first_frame.save(buffer, format="PNG")
        raw_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        i2v = client.post(
            "/v1/videos/generations",
            json={
                "prompt": "a tiny cat",
                "size": "32x32",
                "num_frames": 5,
                "steps": 2,
                "seed": 3,
                "image": f"data:image/png;base64,{raw_b64}",
                "response_format": "json",
            },
        )
        assert i2v.status_code == 200, i2v.text
        i2v_item = i2v.json()["data"][0]
        assert i2v_item["num_frames"] == 5 and i2v_item["width"] == 32 and i2v_item["height"] == 32
        assert i2v_item["b64_json"] != item["b64_json"]
        raw_i2v = client.post(
            "/v1/videos/generations",
            json={
                "prompt": "a tiny cat",
                "size": "32x32",
                "num_frames": 5,
                "steps": 2,
                "seed": 3,
                "image": raw_b64,
                "response_format": "json",
            },
        )
        assert raw_i2v.status_code == 200, raw_i2v.text
        assert raw_i2v.json()["data"][0]["b64_json"] == i2v_item["b64_json"]
        assert (
            client.post(
                "/v1/videos/generations",
                json={"prompt": "x", "size": "32x32", "num_frames": 5, "steps": 1, "image": "not-base64!!"},
            ).status_code
            == 400
        )

        assert client.post("/v1/videos/generations", json={"prompt": "   "}).status_code == 400
        assert client.post("/v1/videos/generations", json={"prompt": "x", "size": "100x100"}).status_code == 400
        assert client.post("/v1/videos/generations", json={"prompt": "x", "num_frames": 0}).status_code == 400
        assert client.post("/v1/videos/generations", json={"prompt": "x", "steps": 0}).status_code == 400
        assert client.post("/v1/videos/generations", json={"prompt": "x", "guidance_scale": 0}).status_code == 400
        assert (
            client.post(
                "/v1/videos/generations", json={"prompt": "x", "response_format": "url"}
            ).status_code
            == 400
        )


# ------------------------------------------------------------------ real checkpoint
def _best_cuda_device() -> tuple[str, int]:
    best = max(
        range(torch.cuda.device_count()),
        key=lambda i: torch.cuda.get_device_properties(i).total_memory,
    )
    return f"cuda:{best}", int(torch.cuda.get_device_properties(best).total_memory)


def test_wan_real_vae_matches_diffusers() -> None:
    _require_raw_checkpoint()
    diffusers = pytest.importorskip("diffusers")
    from safetensors import safe_open

    from tinyinfer.models.wan_vae import WanVAE, WanVAEConfig

    raw = Path(WAN22_RAW_PATH)
    raw_cfg = json.loads((raw / "vae" / "config.json").read_text(encoding="utf-8"))
    cfg = WanVAEConfig.from_dict(raw_cfg)
    device = _best_cuda_device()[0] if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    ours = WanVAE(cfg, dtype=dtype, device=device).eval()
    weights = []
    with safe_open(
        str(raw / "vae" / "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu"
    ) as f:
        for name in f.keys():  # noqa: SIM118
            weights.append((name, f.get_tensor(name).to(dtype)))
    ours.load_weights(weights)

    ref = diffusers.AutoencoderKLWan.from_pretrained(
        str(raw / "vae"), torch_dtype=torch.float32
    ).eval().to(device)
    torch.manual_seed(0)
    z = torch.randn(1, cfg.z_dim, 3, 8, 8, device=device, dtype=torch.float32)
    with torch.no_grad():
        ref_out = ref.decode(z, return_dict=False)[0]
        our_out = ours.decode(z.to(dtype)).float()
    assert our_out.shape == ref_out.shape == (1, 3, 9, 128, 128)
    assert _cosine(our_out, ref_out) > 0.999

    # Encoder (first-frame condition, T=1).
    torch.manual_seed(1)
    x = torch.randn(1, 3, 1, 64, 64, device=device, dtype=torch.float32).clamp(-1.0, 1.0)
    with torch.no_grad():
        ref_enc = ref.encode(x, return_dict=False)[0].mode()
        our_enc = ours.encode(x.to(dtype)).float()
    assert our_enc.shape == ref_enc.shape == (1, cfg.z_dim, 1, 4, 4)
    assert _cosine(our_enc, ref_enc) > 0.999
    del ref, ours
    _release_cuda()


def test_wan_real_text_encoder_matches_transformers() -> None:
    _require_raw_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("real UMT5 parity needs a CUDA GPU")
    device, total = _best_cuda_device()
    if total < 14 * 2**30:
        pytest.skip(f"real UMT5 parity needs >=14 GiB VRAM (have {total / 2**30:.1f} GiB)")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer

    from tinyinfer.models.umt5 import UMT5Config, UMT5EncoderModel

    raw = Path(WAN22_RAW_PATH)
    tokenizer = Tokenizer.from_file(str(raw / "tokenizer" / "tokenizer.json"))
    prompt = "A cat and a dog baking a cake together in a kitchen."
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids + [1]

    hf_t5 = transformers.UMT5EncoderModel.from_pretrained(
        str(raw / "text_encoder"), torch_dtype=torch.bfloat16
    ).eval().to(device)
    input_ids = torch.tensor([ids], device=device)
    with torch.no_grad():
        ref = hf_t5(input_ids=input_ids).last_hidden_state.float().cpu()
    del hf_t5
    _release_cuda()

    raw_text_cfg = json.loads(
        (raw / "text_encoder" / "config.json").read_text(encoding="utf-8")
    )
    cfg = UMT5Config.from_dict(raw_text_cfg)
    from tinyinfer.utils.weights import iter_safetensors

    # Tier 1: the bf16 implementation must match Transformers tightly. This
    # guards weight-name mapping, the gated-GELU FFN, relative-attention bias
    # and the layer loop independently of quantization numerics.
    ours_fp = UMT5EncoderModel(cfg, dtype=torch.bfloat16, device=device, quantization=None)
    ours_fp.load_weights(iter_safetensors(str(raw / "text_encoder")))
    ours_fp.eval()
    with torch.no_grad():
        out_fp = ours_fp(input_ids).float().cpu()
    fp_cos = _cosine(out_fp, ref)
    assert fp_cos > 0.999, f"bf16 UMT5 parity cosine={fp_cos:.6f}"
    del ours_fp
    _release_cuda()

    # Tier 2: the W8A8 path. UMT5 has strong activation outliers, so per-token
    # activation quantization error compounds across the 24 layers and the whole
    # hidden-state cosine is lower (~0.97 on this prompt). Every quantized linear
    # itself matches a float W8A8 emulation at cosine ~1.0, and the converted
    # W8A8 checkpoint drives the real Wan2.2 480x832 / 49-frame / CFG=5 pipeline
    # to correct, prompt-aligned video. Use a functional bound that still catches
    # gross quantization/kernel regressions instead of the bf16-grade 0.99.
    ours = UMT5EncoderModel(cfg, dtype=torch.bfloat16, device=device, quantization="w8a8")
    ours.load_weights(iter_safetensors(str(raw / "text_encoder")))
    ours.quantize_weights()
    ours.eval()
    with torch.no_grad():
        out = ours(input_ids).float().cpu()
    q_cos = _cosine(out, ref)
    assert q_cos > 0.95, f"w8a8 UMT5 parity cosine={q_cos:.6f}"
    del ours
    _release_cuda()


def test_wan_real_dit_matches_diffusers() -> None:
    _require_raw_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("real DiT parity needs a CUDA GPU")
    device, total = _best_cuda_device()
    if total < 14 * 2**30:
        pytest.skip(f"real DiT parity needs >=14 GiB VRAM (have {total / 2**30:.1f} GiB)")
    diffusers = pytest.importorskip("diffusers")

    from tinyinfer.models.wan2_2 import Wan22Transformer, Wan22TransformerConfig

    raw = Path(WAN22_RAW_PATH)
    ref = diffusers.WanTransformer3DModel.from_pretrained(
        str(raw / "transformer"), torch_dtype=torch.bfloat16
    ).eval().to(device)
    torch.manual_seed(0)
    latents = torch.randn(1, 48, 2, 8, 8, device=device, dtype=torch.bfloat16)
    text = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    timestep = torch.full((1, 2 * 4 * 4), 500.0, device=device)
    with torch.no_grad():
        ref_out = ref(latents, timestep, text, return_dict=False)[0].float().cpu()
    del ref
    _release_cuda()

    raw_dit_cfg = json.loads(
        (raw / "transformer" / "config.json").read_text(encoding="utf-8")
    )
    cfg = Wan22TransformerConfig.from_dict(raw_dit_cfg)
    ours = Wan22Transformer(cfg, dtype=torch.bfloat16, device=device, quantization="w8a8")
    from tinyinfer.utils.weights import iter_safetensors

    ours.load_weights(iter_safetensors(str(raw / "transformer")))
    ours.quantize_weights()
    ours.eval()
    with torch.no_grad():
        out = ours(latents, timestep, text).float().cpu()
    assert _cosine(out, ref_out) > 0.99
    del ours
    _release_cuda()


def test_wan_real_full_checkpoint_loads() -> None:
    _require_converted_checkpoint()
    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    device = _best_cuda_device()[0] if torch.cuda.is_available() else "cpu"
    synth = Wan22Synthesizer(WAN22_MODEL_PATH, device=device)
    assert synth.quantization == "w8a8"
    assert synth.transformer.blocks[0].attn1.to_q.is_quantized
    assert synth.text_encoder.encoder.block[0].layer[0].SelfAttention.q.is_quantized
    assert synth.max_sequence_length == 512
    assert synth.latent_channels == 48
    assert synth.vae_scale_factor_temporal == 4
    assert synth.vae_scale_factor_spatial == 16
    del synth
    _release_cuda()


def test_wan_real_synthesizer_generate() -> None:
    _require_converted_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("real Wan2.2 generation needs a CUDA GPU")
    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    device, _ = _best_cuda_device()
    synth = Wan22Synthesizer(WAN22_MODEL_PATH, device=device)
    frames = synth.generate(
        "A cat and a dog baking a cake together in a kitchen.",
        height=256,
        width=256,
        num_frames=5,
        steps=2,
        seed=0,
        guidance_scale=5.0,
        negative_prompt="",
    )
    assert len(frames) == 5
    for frame in frames:
        assert frame.size == (256, 256) and frame.mode == "RGB"
    del synth
    _release_cuda()


def test_wan_real_synthesizer_i2v() -> None:
    _require_converted_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("real Wan2.2 generation needs a CUDA GPU")
    import numpy as np
    from PIL import Image

    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    device, _ = _best_cuda_device()
    synth = Wan22Synthesizer(WAN22_MODEL_PATH, device=device)
    # Smooth gradient first frame; latent frame 0 is pinned to the condition,
    # so decoded frame 0 reconstructs the (resized) input image.
    ramp = np.linspace(0, 255, 256, dtype=np.float32)
    pixels = np.stack(
        [np.tile(ramp, (256, 1)), np.tile(ramp[:, None], (1, 256)), np.full((256, 256), 128.0)],
        axis=-1,
    ).astype(np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    frames = synth.generate(
        "The camera slowly pans to the right.",
        image=image,
        height=256,
        width=256,
        num_frames=5,
        steps=2,
        seed=0,
        guidance_scale=5.0,
        negative_prompt="",
    )
    assert len(frames) == 5
    for frame in frames:
        assert frame.size == (256, 256) and frame.mode == "RGB"
    ref = np.asarray(image.resize((256, 256), resample=Image.Resampling.LANCZOS), dtype=np.float32)
    first = np.asarray(frames[0], dtype=np.float32)
    diff = float(np.abs(first - ref).mean())
    assert diff < 12.0, f"I2V first frame deviates from input (mean abs diff {diff:.2f}/255)"
    del synth
    _release_cuda()
