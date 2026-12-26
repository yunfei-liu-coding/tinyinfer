"""M0 verification: config parsing, weight loading coverage and HF reference comparison.

Run directly::

    python tests/test_weights.py

or with pytest::

    pytest tests/test_weights.py -q

Set ``TINYINFER_MODEL_PATH`` to override the checkpoint directory.
"""
from __future__ import annotations

import os
import sys
import time

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.config import ModelConfig
from tinyinfer.models.qwen3_5 import Qwen3_5ForCausalLM
from tinyinfer.utils.weights import iter_safetensors, list_checkpoint_keys

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}")


def _map_hf_name(hf_name: str, config: ModelConfig):
    """Map a HF text-model parameter name to (tinyinfer param name, row slice or None)."""
    if hf_name == "embed_tokens.weight":
        return "embed_tokens.weight", None
    if hf_name == "norm.weight":
        return "norm.weight", None
    if not hf_name.startswith("layers."):
        raise KeyError(f"unmapped HF parameter: {hf_name}")
    parts = hf_name.split(".")
    layer_id = int(parts[1])
    rest = ".".join(parts[2:])
    prefix = f"layers.{layer_id}."
    if rest in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        return prefix + rest, None
    inter = config.intermediate_size
    if rest == "mlp.gate_proj.weight":
        return prefix + "mlp.gate_up_proj.weight", (0, inter)
    if rest == "mlp.up_proj.weight":
        return prefix + "mlp.gate_up_proj.weight", (inter, 2 * inter)
    if rest == "mlp.down_proj.weight":
        return prefix + "mlp.down_proj.weight", None
    if rest.startswith("linear_attn."):
        sub = rest[len("linear_attn."):]
        conv_dim = config.gdn_conv_dim
        value_dim = config.gdn_value_dim
        nv = config.linear_num_value_heads
        if sub == "in_proj_qkv.weight":
            return prefix + "linear_attn.in_proj_qkvz.weight", (0, conv_dim)
        if sub == "in_proj_z.weight":
            return prefix + "linear_attn.in_proj_qkvz.weight", (conv_dim, conv_dim + value_dim)
        if sub == "in_proj_b.weight":
            return prefix + "linear_attn.in_proj_ba.weight", (0, nv)
        if sub == "in_proj_a.weight":
            return prefix + "linear_attn.in_proj_ba.weight", (nv, 2 * nv)
        return prefix + rest, None
    if rest.startswith("self_attn."):
        sub = rest[len("self_attn."):]
        q_out = config.q_size * (2 if config.attn_output_gate else 1)
        kv = config.kv_size
        if sub == "q_proj.weight":
            return prefix + "self_attn.qkv_proj.weight", (0, q_out)
        if sub == "k_proj.weight":
            return prefix + "self_attn.qkv_proj.weight", (q_out, q_out + kv)
        if sub == "v_proj.weight":
            return prefix + "self_attn.qkv_proj.weight", (q_out + kv, q_out + 2 * kv)
        return prefix + rest, None
    raise KeyError(f"unmapped HF parameter: {hf_name}")


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        tie_word_embeddings=True,
        layer_types=["linear_attention", "full_attention"],
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        max_position_embeddings=128,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
    )


def _synthetic_checkpoint(config: ModelConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    ckpt: dict[str, torch.Tensor] = {}

    def add(name: str, shape, dtype: torch.dtype = torch.float32) -> None:
        ckpt[name] = torch.randn(shape, dtype=dtype)

    prefix = "model.language_model."
    add(prefix + "embed_tokens.weight", (config.vocab_size, config.hidden_size))
    add(prefix + "norm.weight", (config.hidden_size,))
    for layer_id, layer_type in enumerate(config.layer_types):
        lp = f"{prefix}layers.{layer_id}."
        add(lp + "input_layernorm.weight", (config.hidden_size,))
        add(lp + "post_attention_layernorm.weight", (config.hidden_size,))
        add(lp + "mlp.gate_proj.weight", (config.intermediate_size, config.hidden_size))
        add(lp + "mlp.up_proj.weight", (config.intermediate_size, config.hidden_size))
        add(lp + "mlp.down_proj.weight", (config.hidden_size, config.intermediate_size))
        if layer_type == "linear_attention":
            lp += "linear_attn."
            add(lp + "in_proj_qkv.weight", (config.gdn_conv_dim, config.hidden_size))
            add(lp + "in_proj_z.weight", (config.gdn_value_dim, config.hidden_size))
            add(lp + "in_proj_b.weight", (config.linear_num_value_heads, config.hidden_size))
            add(lp + "in_proj_a.weight", (config.linear_num_value_heads, config.hidden_size))
            add(lp + "conv1d.weight", (config.gdn_conv_dim, 1, config.linear_conv_kernel_dim))
            add(lp + "A_log", (config.linear_num_value_heads,))
            add(lp + "dt_bias", (config.linear_num_value_heads,), dtype=torch.bfloat16)
            add(lp + "norm.weight", (config.linear_value_head_dim,))
            add(lp + "out_proj.weight", (config.hidden_size, config.gdn_value_dim))
        else:
            lp += "self_attn."
            q_out = config.q_size * (2 if config.attn_output_gate else 1)
            add(lp + "q_proj.weight", (q_out, config.hidden_size))
            add(lp + "k_proj.weight", (config.kv_size, config.hidden_size))
            add(lp + "v_proj.weight", (config.kv_size, config.hidden_size))
            add(lp + "o_proj.weight", (config.hidden_size, config.q_size))
            add(lp + "q_norm.weight", (config.head_dim,))
            add(lp + "k_norm.weight", (config.head_dim,))
    # Vision tower / MTP tensors present in the VL checkpoint but not loaded.
    ckpt["model.visual.blocks.0.attn.qkv.weight"] = torch.randn(4, 4)
    ckpt["mtp.fc.weight"] = torch.randn(4, 4)
    return ckpt


def test_load_weights_synthetic() -> None:
    """Exercise the name mapping and shard merging without the real checkpoint."""
    config = _tiny_config()
    ckpt = _synthetic_checkpoint(config)
    model = Qwen3_5ForCausalLM(config, dtype=torch.float32, device="cpu")
    loaded = model.load_weights(iter(ckpt.items()))
    expected = set(dict(model.named_parameters(remove_duplicate=False))) - {"lm_head.weight"}
    assert loaded == expected, sorted(expected ^ loaded)
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()

    p = "model.language_model.layers.0.linear_attn."
    gdn = model.layers[0].linear_attn
    conv_dim = config.gdn_conv_dim
    assert torch.equal(gdn.in_proj_qkvz.weight[:conv_dim], ckpt[p + "in_proj_qkv.weight"])
    assert torch.equal(gdn.in_proj_qkvz.weight[conv_dim:], ckpt[p + "in_proj_z.weight"])
    nv = config.linear_num_value_heads
    assert torch.equal(gdn.in_proj_ba.weight[:nv], ckpt[p + "in_proj_b.weight"])
    assert torch.equal(gdn.in_proj_ba.weight[nv:], ckpt[p + "in_proj_a.weight"])
    assert torch.equal(gdn.dt_bias, ckpt[p + "dt_bias"].float())
    assert torch.equal(gdn.conv1d.weight, ckpt[p + "conv1d.weight"])

    q = "model.language_model.layers.1.self_attn."
    attn = model.layers[1].self_attn
    q_out = config.q_size * (2 if config.attn_output_gate else 1)
    kv = config.kv_size
    assert torch.equal(attn.qkv_proj.weight[:q_out], ckpt[q + "q_proj.weight"])
    assert torch.equal(attn.qkv_proj.weight[q_out : q_out + kv], ckpt[q + "k_proj.weight"])
    assert torch.equal(attn.qkv_proj.weight[q_out + kv :], ckpt[q + "v_proj.weight"])

    m = "model.language_model.layers.0.mlp."
    mlp = model.layers[0].mlp
    inter = config.intermediate_size
    assert torch.equal(mlp.gate_up_proj.weight[:inter], ckpt[m + "gate_proj.weight"])
    assert torch.equal(mlp.gate_up_proj.weight[inter:], ckpt[m + "up_proj.weight"])

    # The small working forwards (embedding / norm / MLP) run through tinyops.
    h = model.embed_tokens(torch.tensor([0, 3], dtype=torch.int64))
    assert h.shape == (2, config.hidden_size)
    assert model.layers[0].mlp(h).shape == h.shape
    print("synthetic weight loading ok")


def test_config() -> None:
    _require_checkpoint()
    config = ModelConfig.from_pretrained(MODEL_PATH)
    assert config.model_type == "qwen3_5_text"
    assert (config.hidden_size, config.intermediate_size, config.num_hidden_layers) == (2560, 9216, 32)
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (16, 4, 256)
    assert config.vocab_size == 248320
    assert config.tie_word_embeddings is True
    assert config.rotary_dim == 64
    assert config.rope_theta == 10000000.0
    assert config.attn_output_gate is True
    assert config.layer_types.count("linear_attention") == 24
    assert config.layer_types.count("full_attention") == 8
    assert config.gdn_key_dim == 2048
    assert config.gdn_value_dim == 4096
    assert config.gdn_conv_dim == 8192
    print("config ok")


def _load_hf_reference(model_path: str, dtype: torch.dtype):
    from transformers import Qwen3_5ForConditionalGeneration

    try:
        hf = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=dtype, low_cpu_mem_usage=True
        )
    except TypeError:
        hf = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=dtype, low_cpu_mem_usage=True
        )
    hf.eval()
    return hf


def _assert_matches_hf(tiny: Qwen3_5ForCausalLM, hf, config: ModelConfig) -> int:
    """Compare every HF text parameter against the tinyinfer parameter/slice."""
    tiny_params = dict(tiny.named_parameters(remove_duplicate=False))
    hf_sd = hf.model.language_model.state_dict()
    seen: set[str] = set()
    checked = 0
    for hf_name, hf_tensor in hf_sd.items():
        if "rotary_emb" in hf_name:
            continue
        ti_name, row_slice = _map_hf_name(hf_name, config)
        assert ti_name in tiny_params, f"{hf_name} -> {ti_name} not found"
        ti_tensor = tiny_params[ti_name].detach()
        if row_slice is not None:
            ti_tensor = ti_tensor[row_slice[0] : row_slice[1]]
        assert tuple(ti_tensor.shape) == tuple(hf_tensor.shape), (
            f"{hf_name}: shape {tuple(ti_tensor.shape)} vs {tuple(hf_tensor.shape)}"
        )
        ti_cpu = ti_tensor.to(device="cpu")
        if ti_cpu.dtype != hf_tensor.dtype:
            # A_log / dt_bias are kept in fp32; the upcast of bf16 values is exact.
            ti_cpu = ti_cpu.to(hf_tensor.dtype)
        if not torch.equal(ti_cpu, hf_tensor):
            max_diff = (ti_cpu.float() - hf_tensor.float()).abs().max().item()
            raise AssertionError(f"{hf_name} -> {ti_name}: max abs diff {max_diff}")
        seen.add(ti_name)
        checked += 1
    expected = set(tiny_params) - {"lm_head.weight"}
    missing = expected - seen
    assert not missing, f"tinyinfer params not covered by HF reference: {sorted(missing)[:8]}"
    assert torch.equal(
        tiny.lm_head.weight.detach().to(device="cpu"),
        hf.model.language_model.embed_tokens.weight.detach().to(device="cpu"),
    )
    return checked


def test_hf_roundtrip_synthetic() -> None:
    """Save a tiny HF Qwen3.5 VL checkpoint, load it with tinyinfer and compare."""
    import tempfile

    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )

    torch.manual_seed(0)
    text = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attn_output_gate=True,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [4, 4, 4],
            "rope_type": "default",
        },
    )
    vision = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        in_channels=3,
    )
    hf_config = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    hf_model = Qwen3_5ForConditionalGeneration(hf_config)
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        assert config.tie_word_embeddings is True
        assert config.layer_types == ["linear_attention", "full_attention"]
        tiny = Qwen3_5ForCausalLM(config, dtype=torch.float32, device="cpu")
        loaded = tiny.load_weights(iter_safetensors(tmp))
        expected = set(dict(tiny.named_parameters(remove_duplicate=False))) - {"lm_head.weight"}
        assert loaded == expected
        hf = _load_hf_reference(tmp, torch.float32)
        checked = _assert_matches_hf(tiny, hf, config)
        assert checked == 27, checked  # 2 layers: 14 GDN + 11 attn keys + embed + norm
    print("tiny HF roundtrip ok")


def test_weights_match_hf_reference() -> None:
    _require_checkpoint()
    config = ModelConfig.from_pretrained(MODEL_PATH)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    # 1. Build tinyinfer model and load weights from the checkpoint stream.
    t0 = time.perf_counter()
    tiny = Qwen3_5ForCausalLM(config, dtype=dtype, device=device)
    loaded = tiny.load_weights(iter_safetensors(MODEL_PATH))
    tiny.eval()
    print(f"tinyinfer loaded {len(loaded)} params in {time.perf_counter() - t0:.1f}s on {device}")
    assert len(loaded) == 330
    assert tiny.lm_head.weight.data_ptr() == tiny.embed_tokens.weight.data_ptr()

    # 2. Checkpoint key coverage: 738 keys = 426 text keys + 312 visual/mtp keys.
    all_keys = list_checkpoint_keys(MODEL_PATH)
    text_keys = [k for k in all_keys if k.startswith("model.language_model.")]
    skipped_keys = [k for k in all_keys if k not in set(text_keys)]
    assert len(all_keys) == 738, len(all_keys)
    assert len(text_keys) == 426, len(text_keys)
    assert all("visual" in k or k.startswith("mtp.") for k in skipped_keys)

    # 3. HF reference: load the checkpoint with transformers and compare every
    #    text parameter against the corresponding tinyinfer parameter/slice.
    t1 = time.perf_counter()
    hf = _load_hf_reference(MODEL_PATH, dtype)
    print(f"HF reference loaded in {time.perf_counter() - t1:.1f}s")
    checked = _assert_matches_hf(tiny, hf, config)
    assert checked == 426, checked
    print(f"weights match HF reference: {checked} tensors checked, lm_head tied ok")


def main() -> int:
    test_load_weights_synthetic()
    test_hf_roundtrip_synthetic()
    if not os.path.isdir(MODEL_PATH):
        print(f"checkpoint not found: {MODEL_PATH}")
        return 1
    test_config()
    test_weights_match_hf_reference()
    print("M0 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
