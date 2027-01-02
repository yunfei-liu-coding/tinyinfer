"""Convert a Wan2.2-TI2V-5B diffusers checkpoint into tinyinfer format.

Input (``--source``) is the HuggingFace ``Wan-AI/Wan2.2-TI2V-5B-Diffusers``
directory:

* ``model_index.json``              ``WanPipeline`` defaults (``expand_timesteps``)
* ``transformer/``                  ``WanTransformer3DModel`` shards (fp32, ~20 GiB)
* ``text_encoder/``                 ``UMT5EncoderModel`` shards (bf16, ~11 GiB)
* ``vae/``                          ``AutoencoderKLWan`` (full encoder + decoder kept)
* ``tokenizer/``                    T5 tokenizer files
* ``scheduler/``                    ``UniPCMultistepScheduler`` config (flow sigmas)

Output (``--output``):

* ``transformer/model.safetensors``  DiT weights, names unchanged
* ``text_encoder/model.safetensors`` UMT5 encoder weights, names unchanged
* ``vae/model.safetensors``          encoder + ``quant_conv`` + ``post_quant_conv`` + decoder
* ``tokenizer/``                     tokenizer files copied
* ``config.json``                    tinyinfer config (``model_type=wan2_2``)

With ``--quantize w8a8`` (default) every 2-D linear weight of the DiT blocks
and the UMT5 tower is stored as int8 ``weight`` + fp32 per-output-channel
``weight_scale`` (``tinyops.quantize_per_channel``).  Precision-sensitive DiT
modules (``condition_embedder.*``, ``proj_out.*``), the patch-embedding conv3d,
norms, scale/shift tables, the UMT5 embedding / relative-attention biases and
the whole VAE stay in bfloat16.

Usage::

    python tools/convert_wan2_2_checkpoint.py \
        --source D:/models/Wan2.2-TI2V-5B-Diffusers \
        --output D:/models/Wan2.2-TI2V-5B-tinyinfer --quantize w8a8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import tinyops

from tinyinfer.models.umt5 import UMT5Config
from tinyinfer.models.wan2_2 import KEEP_FP_PREFIXES, Wan22TransformerConfig
from tinyinfer.models.wan_vae import WanVAEConfig
from tinyinfer.sampling.unipc import UniPCConfig

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",
)
_DEFAULT_HEIGHT = 480
_DEFAULT_WIDTH = 832
_DEFAULT_NUM_FRAMES = 81
_DEFAULT_STEPS = 50
_DEFAULT_GUIDANCE = 5.0
_DEFAULT_MAX_SEQ_LEN = 512


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _source_safetensors(component_dir: str) -> list[str]:
    """Sharded (``*.index.json``) or single-file safetensors list of a HF component."""
    index_name = None
    for candidate in (
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
    ):
        if os.path.isfile(os.path.join(component_dir, candidate)):
            index_name = candidate
            break
    if index_name is not None:
        weight_map = _read_json(os.path.join(component_dir, index_name))["weight_map"]
        return [os.path.join(component_dir, name) for name in sorted(set(weight_map.values()))]
    files = sorted(f for f in os.listdir(component_dir) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files under {component_dir}")
    return [os.path.join(component_dir, name) for name in files]


def _iter_source(component_dir: str):
    for path in _source_safetensors(component_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                yield name, f.get_tensor(name)


def _quantize_weight(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight_q, weight_scale = tinyops.quantize_per_channel(tensor.contiguous())
    return weight_q, weight_scale


def _store_weight(
    tensors: dict[str, torch.Tensor],
    name: str,
    tensor: torch.Tensor,
    quantize: str | None,
    *,
    quantizable: bool,
) -> None:
    if quantize == "w8a8" and quantizable and name.endswith(".weight") and tensor.ndim == 2:
        weight_q, weight_scale = _quantize_weight(tensor.to(torch.bfloat16))
        tensors[name] = weight_q
        tensors[f"{name[: -len('weight')]}weight_scale"] = weight_scale
    else:
        tensors[name] = tensor.to(torch.bfloat16).contiguous()


def convert_transformer(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "transformer")
    raw = _read_json(os.path.join(component, "config.json"))
    cfg = Wan22TransformerConfig.from_dict(raw)
    if cfg.qk_norm != "rms_norm_across_heads":
        raise ValueError(f"unsupported transformer qk_norm: {cfg.qk_norm!r}")
    if cfg.image_dim is not None or cfg.added_kv_proj_dim is not None:
        raise ValueError("only text-to-video Wan2.2-TI2V-5B transformer checkpoints are supported")
    if cfg.pos_embed_seq_len is not None:
        raise ValueError("pos_embed_seq_len is not supported")
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        quantizable = not name.startswith(KEEP_FP_PREFIXES)
        _store_weight(tensors, name, tensor, quantize, quantizable=quantizable)
        count += 1
    required = (
        "patch_embedding.weight",
        "condition_embedder.time_proj.weight",
        "blocks.0.attn1.to_q.weight",
        "blocks.0.ffn.net.0.proj.weight",
        "proj_out.weight",
        "scale_shift_table",
    )
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"transformer weights not found under {component}: {missing}")
    out = os.path.join(output_dir, "transformer")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "patch_size": list(cfg.patch_size),
        "num_attention_heads": cfg.num_attention_heads,
        "attention_head_dim": cfg.attention_head_dim,
        "in_channels": cfg.in_channels,
        "out_channels": cfg.out_channels,
        "text_dim": cfg.text_dim,
        "freq_dim": cfg.freq_dim,
        "ffn_dim": cfg.ffn_dim,
        "num_layers": cfg.num_layers,
        "cross_attn_norm": cfg.cross_attn_norm,
        "qk_norm": cfg.qk_norm,
        "eps": cfg.eps,
        "image_dim": None,
        "added_kv_proj_dim": None,
        "rope_max_seq_len": cfg.rope_max_seq_len,
        "pos_embed_seq_len": None,
        "dtype": "bfloat16",
    }
    return config, count


def convert_text_encoder(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "text_encoder")
    raw = _read_json(os.path.join(component, "config.json"))
    cfg = UMT5Config.from_dict(raw)
    if not cfg.is_gated_act or cfg.dense_act_fn not in ("gelu_new", "gelu_pytorch_tanh"):
        raise ValueError(
            f"unsupported UMT5 feed-forward: {cfg.feed_forward_proj!r} / {cfg.dense_act_fn!r}"
        )
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if name == "encoder.embed_tokens.weight":
            continue  # tied embedding; checkpoint files store shared.weight
        if name == "shared.weight":
            quantizable = False
        elif name.endswith("relative_attention_bias.weight"):
            quantizable = False
        elif name.startswith("encoder."):
            quantizable = True
        else:
            raise ValueError(f"unexpected text encoder weight: {name}")
        _store_weight(tensors, name, tensor, quantize, quantizable=quantizable)
        count += 1
    required = (
        "shared.weight",
        "encoder.block.0.layer.0.SelfAttention.q.weight",
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        "encoder.block.0.layer.1.DenseReluDense.wi_0.weight",
        "encoder.final_layer_norm.weight",
    )
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"text encoder weights not found under {component}: {missing}")
    out = os.path.join(output_dir, "text_encoder")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "vocab_size": cfg.vocab_size,
        "d_model": cfg.d_model,
        "d_ff": cfg.d_ff,
        "d_kv": cfg.d_kv,
        "num_layers": cfg.num_layers,
        "num_heads": cfg.num_heads,
        "layer_norm_epsilon": cfg.layer_norm_epsilon,
        "relative_attention_num_buckets": cfg.relative_attention_num_buckets,
        "relative_attention_max_distance": cfg.relative_attention_max_distance,
        "feed_forward_proj": cfg.feed_forward_proj,
        "dense_act_fn": cfg.dense_act_fn,
        "is_gated_act": cfg.is_gated_act,
        "dtype": "bfloat16",
    }
    return config, count


def convert_vae(source_dir: str, output_dir: str) -> tuple[dict, int]:
    component = os.path.join(source_dir, "vae")
    raw = _read_json(os.path.join(component, "config.json"))
    cfg = WanVAEConfig.from_dict(raw)
    if not cfg.is_residual:
        raise ValueError("only is_residual=True Wan2.2 VAE checkpoints are supported")
    patch_size = cfg.patch_size if cfg.patch_size is not None else 1
    if patch_size not in (1, 2):
        raise ValueError(f"unsupported VAE patch_size: {cfg.patch_size}")
    if cfg.out_channels % (patch_size * patch_size) != 0 or cfg.out_channels // (
        patch_size * patch_size
    ) != 3:
        raise ValueError(
            f"unsupported VAE out_channels={cfg.out_channels} with patch_size={patch_size} "
            "(expected 3 RGB channels after unpatchify)"
        )
    expected_temporal = 2 ** sum(1 for v in cfg.temperal_downsample if v)
    expected_spatial = (2 ** (len(cfg.dim_mult) - 1)) * patch_size
    if cfg.scale_factor_temporal != expected_temporal:
        raise ValueError(
            f"VAE scale_factor_temporal={cfg.scale_factor_temporal} does not match "
            f"temperal_downsample ({expected_temporal})"
        )
    if cfg.scale_factor_spatial != expected_spatial:
        raise ValueError(
            f"VAE scale_factor_spatial={cfg.scale_factor_spatial} does not match "
            f"dim_mult/patch_size ({expected_spatial})"
        )
    if len(cfg.latents_mean) != cfg.z_dim or len(cfg.latents_std) != cfg.z_dim:
        raise ValueError(f"VAE latents_mean/latents_std must have z_dim={cfg.z_dim} entries")
    if cfg.in_channels % (patch_size * patch_size) != 0 or cfg.in_channels // (
        patch_size * patch_size
    ) != 3:
        raise ValueError(
            f"unsupported VAE in_channels={cfg.in_channels} with patch_size={patch_size} "
            "(expected 3 RGB channels before patchify)"
        )
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if not name.startswith(("encoder.", "quant_conv.", "decoder.", "post_quant_conv.")):
            continue
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
        count += 1
    required = (
        "encoder.conv_in.weight",
        "encoder.conv_out.weight",
        "quant_conv.weight",
        "post_quant_conv.weight",
        "decoder.conv_in.weight",
    )
    missing = [name for name in required if name not in tensors]
    if missing:
        raise ValueError(f"VAE weights not found under {component}: {missing}")
    out = os.path.join(output_dir, "vae")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "base_dim": cfg.base_dim,
        "decoder_base_dim": cfg.decoder_base_dim,
        "z_dim": cfg.z_dim,
        "dim_mult": list(cfg.dim_mult),
        "num_res_blocks": cfg.num_res_blocks,
        "attn_scales": list(cfg.attn_scales),
        "temperal_downsample": list(cfg.temperal_downsample),
        "out_channels": cfg.out_channels,
        "in_channels": cfg.in_channels,
        "patch_size": cfg.patch_size,
        "scale_factor_spatial": cfg.scale_factor_spatial,
        "scale_factor_temporal": cfg.scale_factor_temporal,
        "is_residual": cfg.is_residual,
        "latents_mean": list(cfg.latents_mean),
        "latents_std": list(cfg.latents_std),
        "dtype": "bfloat16",
    }
    return config, count


def convert_scheduler(source_dir: str) -> dict:
    component = os.path.join(source_dir, "scheduler")
    path = os.path.join(component, "scheduler_config.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing scheduler_config.json under {component}")
    raw = _read_json(path)
    class_name = raw.get("_class_name")
    if class_name not in (None, "UniPCMultistepScheduler"):
        raise ValueError(f"unsupported scheduler: {class_name!r}")
    cfg = UniPCConfig.from_dict(raw)
    return {
        "num_train_timesteps": cfg.num_train_timesteps,
        "flow_shift": cfg.flow_shift,
        "solver_order": cfg.solver_order,
        "solver_type": cfg.solver_type,
        "predict_x0": cfg.predict_x0,
        "prediction_type": cfg.prediction_type,
        "use_flow_sigmas": cfg.use_flow_sigmas,
        "final_sigmas_type": cfg.final_sigmas_type,
        "lower_order_final": cfg.lower_order_final,
        "timestep_spacing": cfg.timestep_spacing,
        "steps_offset": cfg.steps_offset,
        "thresholding": cfg.thresholding,
        "disable_corrector": list(cfg.disable_corrector),
        "use_dynamic_shifting": cfg.use_dynamic_shifting,
    }


def convert(source_dir: str, output_dir: str, quantize: str | None = "w8a8") -> dict:
    if quantize not in (None, "none", "w8a8"):
        raise ValueError(f"unsupported quantization: {quantize!r} (supported: 'w8a8')")
    if quantize == "none":
        quantize = None
    model_index_path = os.path.join(source_dir, "model_index.json")
    if not os.path.isfile(model_index_path):
        raise FileNotFoundError(f"missing model_index.json under {source_dir}")
    model_index = _read_json(model_index_path)
    if model_index.get("boundary_ratio") is not None:
        raise ValueError("two-expert Wan2.2 checkpoints (boundary_ratio) are not supported")
    if not model_index.get("expand_timesteps", False):
        raise ValueError("only Wan2.2 TI2V checkpoints with expand_timesteps=True are supported")
    tokenizer_src = os.path.join(source_dir, "tokenizer")
    if not os.path.isfile(os.path.join(tokenizer_src, "tokenizer.json")):
        raise FileNotFoundError(f"missing tokenizer/tokenizer.json under {source_dir}")

    scheduler_cfg = convert_scheduler(source_dir)

    os.makedirs(output_dir, exist_ok=True)
    started = time.time()
    transformer_cfg, transformer_count = convert_transformer(source_dir, output_dir, quantize)
    print(f"transformer: {transformer_count} tensors ({time.time() - started:.1f}s)", flush=True)
    started = time.time()
    text_cfg, text_count = convert_text_encoder(source_dir, output_dir, quantize)
    print(f"text_encoder: {text_count} tensors ({time.time() - started:.1f}s)", flush=True)
    started = time.time()
    vae_cfg, vae_count = convert_vae(source_dir, output_dir)
    print(f"vae: {vae_count} tensors ({time.time() - started:.1f}s)", flush=True)

    tokenizer_dst = os.path.join(output_dir, "tokenizer")
    os.makedirs(tokenizer_dst, exist_ok=True)
    for name in _TOKENIZER_FILES:
        src = os.path.join(tokenizer_src, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(tokenizer_dst, name))

    config = {
        "model_type": "wan2_2",
        "architectures": ["Wan22Synthesizer"],
        "torch_dtype": "bfloat16",
        "vae_scale_factor_temporal": vae_cfg["scale_factor_temporal"],
        "vae_scale_factor_spatial": vae_cfg["scale_factor_spatial"],
        "latent_channels": vae_cfg["z_dim"],
        "patch_size": transformer_cfg["patch_size"],
        "height": _DEFAULT_HEIGHT,
        "width": _DEFAULT_WIDTH,
        "num_frames": _DEFAULT_NUM_FRAMES,
        "num_inference_steps": _DEFAULT_STEPS,
        "guidance_scale": _DEFAULT_GUIDANCE,
        "negative_prompt": "",
        "max_sequence_length": _DEFAULT_MAX_SEQ_LEN,
        "flow_shift": scheduler_cfg["flow_shift"],
        "quantization": quantize,
        "text_encoder_dir": "text_encoder",
        "transformer_dir": "transformer",
        "vae_dir": "vae",
        "tokenizer_dir": "tokenizer",
        "text_encoder": text_cfg,
        "transformer": transformer_cfg,
        "vae": vae_cfg,
        "scheduler": scheduler_cfg,
    }
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return {
        "transformer": transformer_count,
        "text_encoder": text_count,
        "vae": vae_count,
        "quantization": quantize,
        "output": output_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Wan2.2-TI2V-5B checkpoint to tinyinfer format")
    parser.add_argument("--source", required=True, help="Wan2.2-TI2V-5B diffusers directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    parser.add_argument(
        "--quantize",
        choices=("none", "w8a8"),
        default="w8a8",
        help="quantize DiT + UMT5 linears to int8 (default: w8a8)",
    )
    args = parser.parse_args()
    info = convert(args.source, args.output, args.quantize)
    print(
        f"wrote {info['transformer']} transformer + {info['text_encoder']} text encoder + "
        f"{info['vae']} vae tensors (quantization={info['quantization']}) to {info['output']}"
    )


if __name__ == "__main__":
    main()
