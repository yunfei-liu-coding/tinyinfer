"""Convert a Qwen-Image 2.1-Turbo diffusers checkpoint into tinyinfer format.

Input (``--source``) is the HuggingFace ``Qwen/Qwen-Image-2.1-Turbo`` directory:

* ``model_index.json``              pipeline defaults (``sample_sigmas``)
* ``transformer/``                  ``QwenImage21Transformer2DModel`` shards
* ``text_encoder/``                 ``Qwen3VLForConditionalGeneration`` (text tower kept)
* ``vae/``                          ``AutoencoderKLQwenImage21`` (decoder kept)
* ``processor/``                    tokenizer files

Output (``--output``):

* ``transformer/model.safetensors``  DiT weights, names unchanged
* ``text_encoder/model.safetensors`` Qwen3-VL text tower (``model.language_model.``
  stripped, ``norm`` / ``lm_head`` / vision tower dropped)
* ``vae/model.safetensors``          decoder + ``post_quant_conv`` only (the
  temporal ``time_conv`` layers are dropped: single-frame decode never uses them)
* ``processor/``                     tokenizer files copied
* ``config.json``                    tinyinfer config (``model_type=qwen_image21``)

With ``--quantize w8a8`` every 2-D linear weight of the transformer and the text
tower is stored as int8 ``weight`` + fp32 per-output-channel ``weight_scale``
(``tinyops.quantize_per_channel``); the VAE stays in bfloat16.  The written
``config.json`` then records ``"quantization": "w8a8"`` so the loader picks the
int8 path automatically.  On a 12 GiB card the W8A8 checkpoint is required:
bfloat16 text tower (~15.1 GiB) and DiT (~14.2 GiB) do not fit on their own.

Usage::

    python tools/convert_qwen_image_checkpoint.py \
        --source D:/models/Qwen-Image-2.1-Turbo \
        --output D:/models/Qwen-Image-2.1-Turbo-tinyinfer --quantize w8a8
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

from tinyinfer.models.qwen3_vl import Qwen3VLTextConfig

# Class defaults of diffusers' ``AutoencoderKLQwenImage21`` config (the released
# ``vae/config.json`` does not repeat them).
_LATENTS_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]
_LATENTS_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791,
    3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
    3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959,
    3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
]
_PROCESSOR_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)
_TEXT_PREFIX = "model.language_model."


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


def convert_transformer(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "transformer")
    raw = _read_json(os.path.join(component, "config.json"))
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if quantize == "w8a8" and name.endswith(".weight") and tensor.ndim == 2:
            weight_q, weight_scale = _quantize_weight(tensor)
            tensors[name] = weight_q
            tensors[f"{name[: -len('weight')]}weight_scale"] = weight_scale
        else:
            tensors[name] = tensor.contiguous()
        count += 1
    out = os.path.join(output_dir, "transformer")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "patch_size": int(raw.get("patch_size", 1)),
        "in_channels": int(raw["in_channels"]),
        "out_channels": int(raw.get("out_channels") or raw["in_channels"]),
        "num_layers": int(raw["num_layers"]),
        "attention_head_dim": int(raw["attention_head_dim"]),
        "num_attention_heads": int(raw["num_attention_heads"]),
        "context_in_dim": int(raw["context_in_dim"]),
        "mlp_ratio": int(raw.get("mlp_ratio", 3)),
        "axes_dims_rope": [int(a) for a in raw["axes_dims_rope"]],
        "eps": float(raw.get("eps", 1e-6)),
        "causal_condition": bool(raw.get("causal_condition", True)),
        "dtype": "bfloat16",
    }
    return config, count


def convert_text_encoder(source_dir: str, output_dir: str, quantize: str | None) -> tuple[dict, int]:
    component = os.path.join(source_dir, "text_encoder")
    raw = _read_json(os.path.join(component, "config.json"))
    text_config = Qwen3VLTextConfig.from_dict(raw)
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if not name.startswith(_TEXT_PREFIX):
            continue  # vision tower, lm_head
        clean = name[len(_TEXT_PREFIX) :]
        if clean == "norm.weight":
            continue  # the pipeline reads the pre-final-norm hidden states
        if clean != "embed_tokens.weight" and not clean.startswith("layers."):
            raise ValueError(f"unexpected text encoder weight: {name}")
        if (
            quantize == "w8a8"
            and clean != "embed_tokens.weight"
            and clean.endswith(".weight")
            and tensor.ndim == 2
        ):
            weight_q, weight_scale = _quantize_weight(tensor)
            tensors[clean] = weight_q
            tensors[f"{clean[: -len('weight')]}weight_scale"] = weight_scale
        else:
            tensors[clean] = tensor.contiguous()
        count += 1
    if not any(name == "embed_tokens.weight" for name in tensors):
        raise ValueError(f"text encoder weights not found under {component}")
    out = os.path.join(output_dir, "text_encoder")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    config = {
        "vocab_size": text_config.vocab_size,
        "hidden_size": text_config.hidden_size,
        "intermediate_size": text_config.intermediate_size,
        "num_hidden_layers": text_config.num_hidden_layers,
        "num_attention_heads": text_config.num_attention_heads,
        "num_key_value_heads": text_config.num_key_value_heads,
        "head_dim": text_config.head_dim,
        "rms_norm_eps": text_config.rms_norm_eps,
        "rope_theta": text_config.rope_theta,
        "max_position_embeddings": text_config.max_position_embeddings,
        "dtype": "bfloat16",
    }
    return config, count


def convert_vae(source_dir: str, output_dir: str) -> tuple[dict, int]:
    component = os.path.join(source_dir, "vae")
    raw = _read_json(os.path.join(component, "config.json"))
    tensors: dict[str, torch.Tensor] = {}
    count = 0
    for name, tensor in _iter_source(component):
        if not name.startswith(("decoder.", "post_quant_conv.")):
            continue  # encoder / quant_conv
        if ".time_conv." in name:
            continue  # temporal convolutions are unused for single-frame decode
        tensors[name] = tensor.contiguous()
        count += 1
    if "post_quant_conv.weight" not in tensors:
        raise ValueError(f"VAE decoder weights not found under {component}")
    out = os.path.join(output_dir, "vae")
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    z_dim = int(raw.get("z_dim", 64))
    latents_mean = [float(v) for v in raw.get("latents_mean", _LATENTS_MEAN)]
    latents_std = [float(v) for v in raw.get("latents_std", _LATENTS_STD)]
    if len(latents_mean) != z_dim or len(latents_std) != z_dim:
        raise ValueError(
            f"vae latents_mean/latents_std must have z_dim={z_dim} entries; pass them explicitly "
            "in vae/config.json for non-default z_dim"
        )
    config = {
        "z_dim": z_dim,
        "decoder_base_dim": int(raw.get("decoder_base_dim") or raw.get("base_dim", 144)),
        "dim_mult": [int(m) for m in raw.get("dim_mult", [1, 2, 4, 8, 8])],
        "num_res_blocks": int(raw.get("num_res_blocks", 2)),
        "temperal_downsample": [bool(v) for v in raw.get("temperal_downsample", [False, True, True, True])],
        "out_channels": int(raw.get("out_channels", 4)),
        "is_residual": bool(raw.get("is_residual", True)),
        "latents_mean": latents_mean,
        "latents_std": latents_std,
        "dtype": "bfloat16",
    }
    return config, count


def convert(source_dir: str, output_dir: str, quantize: str | None = None) -> dict:
    if quantize not in (None, "none", "w8a8"):
        raise ValueError(f"unsupported quantization: {quantize!r} (supported: 'w8a8')")
    if quantize == "none":
        quantize = None
    if not os.path.isfile(os.path.join(source_dir, "model_index.json")):
        raise FileNotFoundError(f"missing model_index.json under {source_dir}")
    model_index = _read_json(os.path.join(source_dir, "model_index.json"))
    sample_sigmas = model_index.get("sample_sigmas")
    if not sample_sigmas:
        raise ValueError("model_index.json has no sample_sigmas")
    processor_src = os.path.join(source_dir, "processor")
    if not os.path.isfile(os.path.join(processor_src, "tokenizer.json")):
        raise FileNotFoundError(f"missing processor/tokenizer.json under {source_dir}")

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

    processor_dst = os.path.join(output_dir, "processor")
    os.makedirs(processor_dst, exist_ok=True)
    for name in _PROCESSOR_FILES:
        src = os.path.join(processor_src, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(processor_dst, name))

    config = {
        "model_type": "qwen_image21",
        "architectures": ["QwenImageSynthesizer"],
        "torch_dtype": "bfloat16",
        "vae_scale_factor": 2 ** (len(vae_cfg["dim_mult"]) - 1),
        "latent_channels": vae_cfg["z_dim"],
        "sample_sigmas": [float(s) for s in sample_sigmas],
        "quantization": quantize,
        "text_encoder_dir": "text_encoder",
        "transformer_dir": "transformer",
        "vae_dir": "vae",
        "processor_dir": "processor",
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
    parser = argparse.ArgumentParser(description="Convert Qwen-Image 2.1-Turbo checkpoint to tinyinfer format")
    parser.add_argument("--source", required=True, help="Qwen-Image 2.1-Turbo diffusers directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    parser.add_argument(
        "--quantize",
        choices=("none", "w8a8"),
        default="none",
        help="quantize transformer + text tower linears to int8 (default: keep bfloat16)",
    )
    args = parser.parse_args()
    info = convert(args.source, args.output, args.quantize)
    print(
        f"wrote {info['transformer']} transformer + {info['text_encoder']} text encoder + "
        f"{info['vae']} vae tensors (quantization={info['quantization']}) to {info['output']}"
    )


if __name__ == "__main__":
    main()
