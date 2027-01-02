"""Convert a Z-Image-Turbo diffusers checkpoint into tinyinfer format.

Input (``--source``) is the ``Tongyi-MAI/Z-Image-Turbo`` directory:

* ``model_index.json``              pipeline metadata
* ``transformer/``                  ``ZImageTransformer2DModel`` shards (fp32)
* ``text_encoder/``                 ``Qwen3Model`` shards (bf16, ``model.`` prefix)
* ``vae/``                          Flux ``AutoencoderKL`` (bf16, 16-channel)
* ``tokenizer/``                    Qwen2 BPE tokenizer files
* ``scheduler/``                    ``FlowMatchEulerDiscreteScheduler`` config (shift 3)

Output (``--output``):

* ``transformer/model.safetensors``  DiT weights, names unchanged (fp32 cast to
  bf16; with ``w8a8`` every 2-D linear weight except the precision-sensitive
  ``t_embedder.*`` / ``cap_embedder.*`` becomes int8 + fp32 per-output-channel
  ``weight_scale``)
* ``text_encoder/model.safetensors`` Qwen3-4B text tower (``model.`` prefix
  stripped, ``norm`` and the last decoder layer ``layers.35`` dropped: the
  pipeline reads ``hidden_states[-2]``, i.e. layer 34 output without final
  norm; with ``w8a8`` every 2-D linear weight except ``embed_tokens.weight``
  becomes int8 + scale)
* ``vae/model.safetensors``          decoder only (``decoder.*``, encoder dropped)
* ``tokenizer/``                     tokenizer files copied
* ``config.json``                    tinyinfer config (``model_type=z_image``)

``--quantize`` defaults to ``w8a8`` (text tower included); the written
``config.json`` records ``"quantization": "w8a8"`` so the loader picks the int8
path automatically.

Usage::

    python tools/convert_z_image_checkpoint.py \
        --source D:/models/Z-Image-Turbo \
        --output D:/models/Z-Image-Turbo-tinyinfer-w8a8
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

from tinyinfer.models.z_image import KEEP_FP_PREFIXES

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)
_TEXT_PREFIX = "model."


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
    tensors: dict[str, torch.Tensor], name: str, tensor: torch.Tensor, quantize: str | None
) -> None:
    if quantize == "w8a8" and name.endswith(".weight") and tensor.ndim == 2:
        weight_q, weight_scale = _quantize_weight(tensor.to(torch.bfloat16))
        tensors[name] = weight_q
        tensors[f"{name[: -len('weight')]}weight_scale"] = weight_scale
    else:
        tensors[name] = tensor.to(torch.bfloat16).contiguous()


def convert_transformer(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "transformer")
    raw = _read_json(os.path.join(component, "config.json"))
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if name.startswith(KEEP_FP_PREFIXES):
            # precision-sensitive layers stay bfloat16 even in W8A8 checkpoints
            tensors[name] = tensor.to(torch.bfloat16).contiguous()
        else:
            _store_weight(tensors, name, tensor, quantize)
        count += 1
    if "all_x_embedder.2-1.weight" not in tensors or "t_embedder.mlp.0.weight" not in tensors:
        raise ValueError(f"transformer weights not found under {component}")
    out = os.path.join(output_dir, "transformer")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "all_patch_size": [int(v) for v in raw.get("all_patch_size", (2,))],
        "all_f_patch_size": [int(v) for v in raw.get("all_f_patch_size", (1,))],
        "in_channels": int(raw.get("in_channels", 16)),
        "dim": int(raw.get("dim", 3840)),
        "n_layers": int(raw.get("n_layers", 30)),
        "n_refiner_layers": int(raw.get("n_refiner_layers", 2)),
        "n_heads": int(raw.get("n_heads", 30)),
        "n_kv_heads": int(raw.get("n_kv_heads", 30)),
        "norm_eps": float(raw.get("norm_eps", 1e-5)),
        "qk_norm": bool(raw.get("qk_norm", True)),
        "cap_feat_dim": int(raw.get("cap_feat_dim", 2560)),
        "rope_theta": float(raw.get("rope_theta", 256.0)),
        "t_scale": float(raw.get("t_scale", 1000.0)),
        "axes_dims": [int(a) for a in raw.get("axes_dims", (32, 48, 48))],
        "axes_lens": [int(a) for a in raw.get("axes_lens", (1536, 512, 512))],
        "dtype": "bfloat16",
    }
    return config, count


def convert_text_encoder(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "text_encoder")
    raw = _read_json(os.path.join(component, "config.json"))
    total_layers = int(raw["num_hidden_layers"])
    # Z-Image reads ``hidden_states[-2]``: layer ``total_layers - 2`` output with
    # no final norm, so the last decoder layer and ``norm`` are unused.
    used_layers = total_layers - 1
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if not name.startswith(_TEXT_PREFIX):
            raise ValueError(f"unexpected text encoder weight: {name}")
        clean = name[len(_TEXT_PREFIX) :]
        if clean == "norm.weight":
            continue
        if clean != "embed_tokens.weight" and not clean.startswith("layers."):
            raise ValueError(f"unexpected text encoder weight: {name}")
        if clean.startswith("layers."):
            layer_index = int(clean.split(".")[1])
            if layer_index >= used_layers:
                continue  # last layer is unused
        if clean != "embed_tokens.weight":
            _store_weight(tensors, clean, tensor, quantize)
        else:
            tensors[clean] = tensor.to(torch.bfloat16).contiguous()
        count += 1
    if "embed_tokens.weight" not in tensors:
        raise ValueError(f"text encoder weights not found under {component}")
    out = os.path.join(output_dir, "text_encoder")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "vocab_size": int(raw.get("vocab_size", 151936)),
        "hidden_size": int(raw.get("hidden_size", 2560)),
        "intermediate_size": int(raw.get("intermediate_size", 9728)),
        "num_hidden_layers": used_layers,
        "num_attention_heads": int(raw.get("num_attention_heads", 32)),
        "num_key_value_heads": int(raw.get("num_key_value_heads", 8)),
        "head_dim": int(raw.get("head_dim") or int(raw["hidden_size"]) // int(raw["num_attention_heads"])),
        "rms_norm_eps": float(raw.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(raw.get("rope_theta", 1_000_000.0)),
        "max_position_embeddings": int(raw.get("max_position_embeddings", 40960)),
        "dtype": "bfloat16",
    }
    return config, count


def convert_vae(source_dir: str, output_dir: str) -> tuple[dict, int]:
    component = os.path.join(source_dir, "vae")
    raw = _read_json(os.path.join(component, "config.json"))
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if not name.startswith("decoder."):
            continue  # encoder / quant_conv
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
        count += 1
    if "decoder.conv_in.weight" not in tensors:
        raise ValueError(f"VAE decoder weights not found under {component}")
    out = os.path.join(output_dir, "vae")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "in_channels": int(raw.get("in_channels", 3)),
        "out_channels": int(raw.get("out_channels", 3)),
        "latent_channels": int(raw.get("latent_channels", 16)),
        "block_out_channels": [int(c) for c in raw.get("block_out_channels", (128, 256, 512, 512))],
        "layers_per_block": int(raw.get("layers_per_block", 2)),
        "norm_num_groups": int(raw.get("norm_num_groups", 32)),
        "mid_block_add_attention": bool(raw.get("mid_block_add_attention", True)),
        "use_post_quant_conv": bool(raw.get("use_post_quant_conv", False)),
        "scaling_factor": float(raw.get("scaling_factor", 0.3611)),
        "shift_factor": float(raw.get("shift_factor", 0.1159)),
        "dtype": "bfloat16",
    }
    return config, count


def convert(source_dir: str, output_dir: str, quantize: str | None = "w8a8") -> dict:
    if quantize not in (None, "none", "w8a8"):
        raise ValueError(f"unsupported quantization: {quantize!r} (supported: 'w8a8')")
    if quantize == "none":
        quantize = None
    if not os.path.isfile(os.path.join(source_dir, "model_index.json")):
        raise FileNotFoundError(f"missing model_index.json under {source_dir}")
    tokenizer_src = os.path.join(source_dir, "tokenizer")
    if not os.path.isfile(os.path.join(tokenizer_src, "tokenizer.json")):
        raise FileNotFoundError(f"missing tokenizer/tokenizer.json under {source_dir}")
    scheduler_cfg = _read_json(os.path.join(source_dir, "scheduler", "scheduler_config.json"))
    if scheduler_cfg.get("use_dynamic_shifting"):
        raise ValueError("dynamic shifting is not supported")
    shift = float(scheduler_cfg.get("shift", 3.0))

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
        "model_type": "z_image",
        "architectures": ["ZImageSynthesizer"],
        "torch_dtype": "bfloat16",
        "vae_scale_factor": 2 ** (len(vae_cfg["block_out_channels"]) - 1),
        "latent_channels": vae_cfg["latent_channels"],
        "patch_size": transformer_cfg["all_patch_size"][0],
        "f_patch_size": transformer_cfg["all_f_patch_size"][0],
        "num_inference_steps": 8,
        "guidance_scale": 0.0,
        "shift": shift,
        "max_sequence_length": 512,
        "quantization": quantize,
        "text_encoder_dir": "text_encoder",
        "transformer_dir": "transformer",
        "vae_dir": "vae",
        "tokenizer_dir": "tokenizer",
        "text_encoder": text_cfg,
        "transformer": transformer_cfg,
        "vae": vae_cfg,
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
    parser = argparse.ArgumentParser(description="Convert Z-Image-Turbo checkpoint to tinyinfer format")
    parser.add_argument("--source", required=True, help="Z-Image-Turbo diffusers directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    parser.add_argument(
        "--quantize",
        choices=("none", "w8a8"),
        default="w8a8",
        help="quantize transformer + text tower linears to int8 (default: w8a8)",
    )
    args = parser.parse_args()
    info = convert(args.source, args.output, args.quantize)
    print(
        f"wrote {info['transformer']} transformer + {info['text_encoder']} text encoder + "
        f"{info['vae']} vae tensors (quantization={info['quantization']}) to {info['output']}"
    )


if __name__ == "__main__":
    main()
