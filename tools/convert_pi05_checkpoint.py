"""Convert a pi0.5 orbax checkpoint into a tinyinfer safetensors directory.

Run with an environment that has ``jax`` / ``orbax.checkpoint`` installed
(for example the openpi virtualenv):

    python tools/convert_pi05_checkpoint.py \
        --checkpoint <...>/panda_gripper/pi05/params \
        --assets <...>/panda_gripper/pi05/assets/rbench-pi05-mixed-v2-h50 \
        --tokenizer <...>/paligemma_tokenizer.model \
        --output d:/work2027/models/pi05-rbench-panda

The output directory contains ``model.safetensors`` (bfloat16, torch layout),
``config.json``, ``norm_stats.json`` and ``paligemma_tokenizer.model``.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
from safetensors.numpy import save_file


def _restore_params(params_dir: Path) -> dict[str, np.ndarray]:
    """Restore the flattened ``params`` tree as numpy arrays (no ``value`` suffix)."""
    mesh = jax.sharding.Mesh(jax.devices(), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_dir)
        item = {"params": metadata["params"]}
        restore_args = jax.tree.map(
            lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=np.ndarray),
            item,
        )
        tree = ckptr.restore(params_dir, ocp.args.PyTreeRestore(item=item, restore_args=restore_args))["params"]
    flat: dict[str, np.ndarray] = {}
    for key, value in _flatten(tree):
        flat[key] = np.asarray(value)
    return flat


def _flatten(node, prefix: str = ""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _flatten(v, f"{prefix}/{k}" if prefix else k)
    elif prefix.endswith("/value"):
        yield prefix[: -len("/value")], node
    else:
        yield prefix, node


def _bf16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=ml_dtypes.bfloat16))


def _vision_attn_weight(kernel: np.ndarray) -> np.ndarray:
    # (width, heads, head_dim) -> (heads * head_dim, width)
    width, heads, head_dim = kernel.shape
    return np.asarray(kernel, dtype=np.float32).transpose(1, 2, 0).reshape(heads * head_dim, width)


def _vision_attn_out(kernel: np.ndarray) -> np.ndarray:
    # (heads, head_dim, width) -> (width, heads * head_dim)
    heads, head_dim, width = kernel.shape
    return np.asarray(kernel, dtype=np.float32).reshape(heads * head_dim, width).T


def _gemma_qkv(q: np.ndarray, kv: np.ndarray) -> np.ndarray:
    # q: (heads, width, head_dim), kv: (2, kv_heads, width, head_dim)
    q = np.asarray(q, dtype=np.float32)
    kv = np.asarray(kv, dtype=np.float32)
    heads, width, head_dim = q.shape
    q_w = q.transpose(0, 2, 1).reshape(heads * head_dim, width)
    kv_heads = kv.shape[1]
    k_w = kv[0].transpose(0, 2, 1).reshape(kv_heads * head_dim, width)
    v_w = kv[1].transpose(0, 2, 1).reshape(kv_heads * head_dim, width)
    return np.concatenate([q_w, k_w, v_w], axis=0)


def _gemma_out(kernel: np.ndarray) -> np.ndarray:
    # (heads, head_dim, width) -> (width, heads * head_dim)
    heads, head_dim, width = kernel.shape
    return np.asarray(kernel, dtype=np.float32).reshape(heads * head_dim, width).T


def _gemma_gate_up(gating: np.ndarray) -> np.ndarray:
    # (2, width, mlp) -> (2 * mlp, width) with [gate | up]
    gating = np.asarray(gating, dtype=np.float32)
    return np.concatenate([gating[0].T, gating[1].T], axis=0)


def _convert(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    p = params

    # --- SigLIP vision tower ---
    patch_kernel = p["PaliGemma/img/embedding/kernel"].transpose(3, 2, 0, 1)  # (out, C, kh, kw)
    out["vision.patch_embed.weight"] = _bf16(np.asarray(patch_kernel, dtype=np.float32).reshape(patch_kernel.shape[0], -1))
    out["vision.patch_embed.bias"] = _bf16(p["PaliGemma/img/embedding/bias"])
    out["vision.pos_embed"] = _bf16(p["PaliGemma/img/pos_embedding"])

    depth = p["PaliGemma/img/Transformer/encoderblock/LayerNorm_0/scale"].shape[0]
    ln0_s = p["PaliGemma/img/Transformer/encoderblock/LayerNorm_0/scale"]
    ln0_b = p["PaliGemma/img/Transformer/encoderblock/LayerNorm_0/bias"]
    ln1_s = p["PaliGemma/img/Transformer/encoderblock/LayerNorm_1/scale"]
    ln1_b = p["PaliGemma/img/Transformer/encoderblock/LayerNorm_1/bias"]
    attn_prefix = "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0"
    q_w = p[f"{attn_prefix}/query/kernel"]
    q_b = p[f"{attn_prefix}/query/bias"]
    k_w = p[f"{attn_prefix}/key/kernel"]
    k_b = p[f"{attn_prefix}/key/bias"]
    v_w = p[f"{attn_prefix}/value/kernel"]
    v_b = p[f"{attn_prefix}/value/bias"]
    o_w = p[f"{attn_prefix}/out/kernel"]
    o_b = p[f"{attn_prefix}/out/bias"]
    mlp_prefix = "PaliGemma/img/Transformer/encoderblock/MlpBlock_0"
    fc1_w = p[f"{mlp_prefix}/Dense_0/kernel"]
    fc1_b = p[f"{mlp_prefix}/Dense_0/bias"]
    fc2_w = p[f"{mlp_prefix}/Dense_1/kernel"]
    fc2_b = p[f"{mlp_prefix}/Dense_1/bias"]
    for i in range(depth):
        name = f"vision.blocks.{i}"
        out[f"{name}.norm1.weight"] = _bf16(ln0_s[i])
        out[f"{name}.norm1.bias"] = _bf16(ln0_b[i])
        out[f"{name}.attn.qkv.weight"] = _bf16(
            np.concatenate([_vision_attn_weight(q_w[i]), _vision_attn_weight(k_w[i]), _vision_attn_weight(v_w[i])], axis=0)
        )
        out[f"{name}.attn.qkv.bias"] = _bf16(np.concatenate([q_b[i].reshape(-1), k_b[i].reshape(-1), v_b[i].reshape(-1)]))
        out[f"{name}.attn.proj.weight"] = _bf16(_vision_attn_out(o_w[i]))
        out[f"{name}.attn.proj.bias"] = _bf16(o_b[i])
        out[f"{name}.norm2.weight"] = _bf16(ln1_s[i])
        out[f"{name}.norm2.bias"] = _bf16(ln1_b[i])
        out[f"{name}.mlp.fc1.weight"] = _bf16(np.asarray(fc1_w[i], dtype=np.float32).T)
        out[f"{name}.mlp.fc1.bias"] = _bf16(fc1_b[i])
        out[f"{name}.mlp.fc2.weight"] = _bf16(np.asarray(fc2_w[i], dtype=np.float32).T)
        out[f"{name}.mlp.fc2.bias"] = _bf16(fc2_b[i])
    out["vision.norm.weight"] = _bf16(p["PaliGemma/img/Transformer/encoder_norm/scale"])
    out["vision.norm.bias"] = _bf16(p["PaliGemma/img/Transformer/encoder_norm/bias"])
    out["vision.head.weight"] = _bf16(np.asarray(p["PaliGemma/img/head/kernel"], dtype=np.float32).T)
    out["vision.head.bias"] = _bf16(p["PaliGemma/img/head/bias"])

    # --- Gemma language model with action expert ---
    llm = "PaliGemma/llm"
    out["embed_tokens.weight"] = _bf16(p[f"{llm}/embedder/input_embedding"])
    layers = f"{llm}/layers"
    pre_attn_scale = p[f"{layers}/pre_attention_norm/scale"]
    pre_ffw_scale = p[f"{layers}/pre_ffw_norm/scale"]
    pre_attn_mod_w = p[f"{layers}/pre_attention_norm_1/Dense_0/kernel"]
    pre_attn_mod_b = p[f"{layers}/pre_attention_norm_1/Dense_0/bias"]
    pre_ffw_mod_w = p[f"{layers}/pre_ffw_norm_1/Dense_0/kernel"]
    pre_ffw_mod_b = p[f"{layers}/pre_ffw_norm_1/Dense_0/bias"]
    q0 = p[f"{layers}/attn/q_einsum/w"]
    kv0 = p[f"{layers}/attn/kv_einsum/w"]
    o0 = p[f"{layers}/attn/attn_vec_einsum/w"]
    gate0 = p[f"{layers}/mlp/gating_einsum"]
    down0 = p[f"{layers}/mlp/linear"]
    q1 = p[f"{layers}/attn/q_einsum_1/w"]
    kv1 = p[f"{layers}/attn/kv_einsum_1/w"]
    o1 = p[f"{layers}/attn/attn_vec_einsum_1/w"]
    gate1 = p[f"{layers}/mlp_1/gating_einsum"]
    down1 = p[f"{layers}/mlp_1/linear"]
    num_layers = pre_attn_scale.shape[0]
    for i in range(num_layers):
        name = f"layers.{i}"
        out[f"{name}.prefix_norm.weight"] = _bf16(pre_attn_scale[i])
        out[f"{name}.prefix_qkv.weight"] = _bf16(_gemma_qkv(q0[i], kv0[i]))
        out[f"{name}.prefix_o.weight"] = _bf16(_gemma_out(o0[i]))
        out[f"{name}.prefix_ffw_norm.weight"] = _bf16(pre_ffw_scale[i])
        out[f"{name}.prefix_gate_up.weight"] = _bf16(_gemma_gate_up(gate0[i]))
        out[f"{name}.prefix_down.weight"] = _bf16(np.asarray(down0[i], dtype=np.float32).T)
        out[f"{name}.suffix_attn_mod.weight"] = _bf16(np.asarray(pre_attn_mod_w[i], dtype=np.float32).T)
        out[f"{name}.suffix_attn_mod.bias"] = _bf16(pre_attn_mod_b[i])
        out[f"{name}.suffix_qkv.weight"] = _bf16(_gemma_qkv(q1[i], kv1[i]))
        out[f"{name}.suffix_o.weight"] = _bf16(_gemma_out(o1[i]))
        out[f"{name}.suffix_ffw_mod.weight"] = _bf16(np.asarray(pre_ffw_mod_w[i], dtype=np.float32).T)
        out[f"{name}.suffix_ffw_mod.bias"] = _bf16(pre_ffw_mod_b[i])
        out[f"{name}.suffix_gate_up.weight"] = _bf16(_gemma_gate_up(gate1[i]))
        out[f"{name}.suffix_down.weight"] = _bf16(np.asarray(down1[i], dtype=np.float32).T)
    out["final_norm.weight"] = _bf16(p[f"{llm}/final_norm/scale"])
    out["final_norm_mod.weight"] = _bf16(np.asarray(p[f"{llm}/final_norm_1/Dense_0/kernel"], dtype=np.float32).T)
    out["final_norm_mod.bias"] = _bf16(p[f"{llm}/final_norm_1/Dense_0/bias"])

    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        out[f"{name}.weight"] = _bf16(np.asarray(p[f"{name}/kernel"], dtype=np.float32).T)
        out[f"{name}.bias"] = _bf16(p[f"{name}/bias"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="orbax params directory")
    parser.add_argument("--assets", type=Path, required=True, help="directory containing norm_stats.json")
    parser.add_argument("--tokenizer", type=Path, required=True, help="paligemma_tokenizer.model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    params = _restore_params(args.checkpoint)
    tensors = _convert(params)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output / "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(args.assets / "norm_stats.json", args.output / "norm_stats.json")
    shutil.copyfile(args.tokenizer, args.output / "paligemma_tokenizer.model")
    config = {
        "model_type": "pi05",
        "vision": {
            "hidden_size": 1152,
            "num_hidden_layers": 27,
            "intermediate_size": 4304,
            "num_attention_heads": 16,
            "head_dim": 72,
            "patch_size": 14,
            "image_size": 224,
            "output_dim": 2048,
        },
        "prefix": {"hidden_size": 2048, "intermediate_size": 16384},
        "suffix": {"hidden_size": 1024, "intermediate_size": 4096},
        "num_hidden_layers": 18,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 257152,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "action_dim": 32,
        "action_horizon": 50,
        "max_token_len": 200,
        "num_steps": 10,
        "dtype": "bfloat16",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    total = sum(v.nbytes for v in tensors.values())
    print(f"wrote {len(tensors)} tensors, {total / 1e9:.2f} GB -> {args.output}")


if __name__ == "__main__":
    main()
