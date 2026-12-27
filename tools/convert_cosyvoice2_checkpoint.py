"""Convert a CosyVoice2-0.5B checkpoint into tinyinfer format.

Input directory (e.g. ModelScope ``iic/CosyVoice2-0.5B``):

* ``llm.pt``                   Qwen2.5-0.5B speech LM state dict (``llm.*`` keys)
* ``flow.pt``                  flow-matching model state dict
* ``hift.pt``                  HiFTNet vocoder state dict (weight-norm parametrized)
* ``speech_tokenizer_v2.onnx`` speech tokenizer (s3tokenizer v2)
* ``campplus.onnx``            CAM++ speaker encoder
* ``CosyVoice-BlankEN/``       Qwen2 tokenizer files

Output directory:

* ``llm/model.safetensors``             LM weights (``model.*`` + speech head tables)
* ``flow/model.safetensors``            flow weights + fixed ``rand_noise`` buffer
* ``hift/model.safetensors``            vocoder weights (weight-norm folded) + ``stft_window``
* ``speech_tokenizer/model.safetensors`` tokenizer weights + mel filterbank
* ``campplus/model.safetensors``        speaker encoder weights
* ``tokenizer/``                        copied Qwen2 tokenizer files
* ``config.json``                       tinyinfer CosyVoice2 config

Usage::

    python tools/convert_cosyvoice2_checkpoint.py \
        --model-dir D:/models/CosyVoice2-0.5B \
        --output D:/models/CosyVoice2-tinyinfer
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from safetensors.torch import save_file

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tinyinfer.models.cosyvoice2_flow import CosyVoice2FlowConfig
from tinyinfer.models.hift import HiFTConfig
from tinyinfer.models.qwen2 import Qwen2Config
from tinyinfer.models.s3tokenizer import slaney_mel_fb

_TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json", "generation_config.json", "config.json")


def convert_llm(llm_path: str) -> dict[str, torch.Tensor]:
    state = torch.load(llm_path, map_location="cpu", weights_only=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if name.startswith("llm.model.model."):
            key = "model." + name[len("llm.model.model.") :]
        elif name.startswith("llm.model."):
            # lm_head is only used during Qwen2 pretraining; CosyVoice2 decodes
            # speech tokens with llm_decoder instead.
            if name == "llm.model.lm_head.weight":
                continue
            raise KeyError(f"unexpected llm key: {name}")
        elif name.startswith(("llm_embedding.", "speech_embedding.", "llm_decoder.")):
            key = name
        else:
            raise KeyError(f"unexpected llm key: {name}")
        tensors[key] = value.float().contiguous()
    return tensors


def convert_flow(flow_path: str) -> dict[str, torch.Tensor]:
    state = torch.load(flow_path, map_location="cpu", weights_only=True)
    tensors = {name: value.float().contiguous() for name, value in state.items()}
    # CausalConditionalCFM fixes its initial noise buffer with manual_seed(0)
    # and shape (1, 80, 50 * 300).
    generator = torch.Generator().manual_seed(0)
    tensors["rand_noise"] = torch.randn(1, 80, 15000, generator=generator).contiguous()
    return tensors


def convert_hift(hift_path: str, n_fft: int = 16) -> dict[str, torch.Tensor]:
    state = torch.load(hift_path, map_location="cpu", weights_only=True)
    tensors: dict[str, torch.Tensor] = {}
    norm_parts: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in state.items():
        if ".parametrizations.weight.original" in name:
            prefix, suffix = name.rsplit(".parametrizations.weight.original", 1)
            norm_parts.setdefault(prefix, {})[suffix] = value.float()
        else:
            tensors[name] = value.float().contiguous()
    for prefix, parts in norm_parts.items():
        if set(parts) != {"0", "1"}:
            raise ValueError(f"incomplete weight norm for {prefix}: {sorted(parts)}")
        magnitude, direction = parts["0"], parts["1"]
        norm = direction.norm(dim=tuple(range(1, direction.ndim)), keepdim=True)
        tensors[f"{prefix}.weight"] = (magnitude * direction / norm).contiguous()
    tensors["stft_window"] = torch.hann_window(n_fft, periodic=True).contiguous()
    return tensors


def _onnx_arrays(onnx_path: str):
    model = onnx.load(onnx_path, load_external_data=True)
    inits = {i.name: i for i in model.graph.initializer}
    consts: dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)

    def get(name: str, transpose: bool = False) -> torch.Tensor | None:
        if name in inits:
            arr = numpy_helper.to_array(inits[name]).copy()
        elif name in consts:
            arr = consts[name].copy()
        else:
            return None
        arr.flags.writeable = True
        tensor = torch.from_numpy(arr)
        if transpose and tensor.ndim == 2:
            tensor = tensor.t()
        return tensor

    def bias_of(node) -> torch.Tensor | None:
        for inp in node.input:
            tensor = get(inp)
            if tensor is not None:
                return tensor
        return None

    return model, inits, get, bias_of


def convert_speech_tokenizer(onnx_path: str) -> dict[str, torch.Tensor]:
    """Extract SpeechTokenizerV2 weights from ``speech_tokenizer_v2.onnx``."""
    model, inits, get, bias_of = _onnx_arrays(onnx_path)
    weights: dict[str, torch.Tensor] = {}
    for node in model.graph.node:
        name, op, inputs = node.name, node.op_type, node.input
        if name == "/conv1/Conv":
            weights["encoder.conv1.weight"] = get(inputs[1])
            weights["encoder.conv1.bias"] = get(inputs[2])
        elif name == "/conv2/Conv":
            weights["encoder.conv2.weight"] = get(inputs[1])
            weights["encoder.conv2.bias"] = get(inputs[2])
        elif name.startswith("/blocks."):
            parts = name.split("/")
            prefix = f"encoder.{parts[1]}"
            if op == "LayerNormalization":
                # ONNX LayerNormalization keeps weight/bias as generic initializers.
                weights[f"{prefix}.{parts[2]}.weight"] = get(inputs[1])
                weights[f"{prefix}.{parts[2]}.bias"] = get(inputs[2])
            elif "attn_ln/Mul" in name:
                weights[f"{prefix}.attn_ln.weight"] = get(inputs[1])
            elif "attn_ln/Add" in name:
                tensor = bias_of(node)
                if tensor is not None and tensor.numel() > 1:
                    weights[f"{prefix}.attn_ln.bias"] = tensor
            elif "mlp_ln/Mul" in name:
                weights[f"{prefix}.mlp_ln.weight"] = get(inputs[1])
            elif "mlp_ln/Add" in name:
                tensor = bias_of(node)
                if tensor is not None and tensor.numel() > 1:
                    weights[f"{prefix}.mlp_ln.bias"] = tensor
            elif "attn/query/MatMul" in name:
                weights[f"{prefix}.attn.query.weight"] = get(inputs[1], transpose=True)
            elif "attn/query/Add" in name:
                weights[f"{prefix}.attn.query.bias"] = bias_of(node)
            elif "attn/key/MatMul" in name:
                weights[f"{prefix}.attn.key.weight"] = get(inputs[1], transpose=True)
            elif "attn/key/Add" in name:
                weights[f"{prefix}.attn.key.bias"] = bias_of(node)
            elif "attn/value/MatMul" in name:
                weights[f"{prefix}.attn.value.weight"] = get(inputs[1], transpose=True)
            elif "attn/value/Add" in name:
                weights[f"{prefix}.attn.value.bias"] = bias_of(node)
            elif "attn/out/MatMul" in name:
                weights[f"{prefix}.attn.out.weight"] = get(inputs[1], transpose=True)
            elif "attn/out/Add" in name:
                weights[f"{prefix}.attn.out.bias"] = bias_of(node)
            elif "mlp/mlp.0/MatMul" in name:
                weights[f"{prefix}.mlp.0.weight"] = get(inputs[1], transpose=True)
            elif "mlp/mlp.0/Add" in name:
                weights[f"{prefix}.mlp.0.bias"] = bias_of(node)
            elif "mlp/mlp.2/MatMul" in name:
                weights[f"{prefix}.mlp.2.weight"] = get(inputs[1], transpose=True)
            elif "mlp/mlp.2/Add" in name:
                weights[f"{prefix}.mlp.2.bias"] = bias_of(node)
        if "quantizer" in name and op == "MatMul":
            weights["quantizer.project_down.weight"] = get(inputs[1], transpose=True)
    for init_name in inits:
        if "fsmn_block.weight" in init_name:
            weights[f"encoder.{init_name}"] = get(init_name)
        if "quantizer.project_in.bias" in init_name:
            weights["quantizer.project_down.bias"] = get(init_name)
    weights = {k: v.float().contiguous() for k, v in weights.items() if v is not None}
    weights["mel_filters"] = torch.from_numpy(
        slaney_mel_fb(16000, 400, 128, 0.0, 8000.0)
    ).float().contiguous()
    return weights


def convert_campplus(onnx_path: str) -> dict[str, torch.Tensor]:
    """Extract CAM++ weights from ``campplus.onnx``."""
    model, _inits, get, _bias_of = _onnx_arrays(onnx_path)
    weights: dict[str, torch.Tensor] = {}
    for node in model.graph.node:
        name, op, inputs = node.name, node.op_type, node.input
        if op == "Conv":
            parts = [p for p in name.split("/") if p]
            if parts[-1] != "Conv":
                continue
            parts = parts[:-1]
            if parts[:1] == ["head"]:
                if len(parts) == 2 and parts[1] in ("conv1", "conv2"):
                    key = f"head.{parts[1]}"
                elif parts[1].startswith("layer") and parts[2].startswith("layer"):
                    block = parts[2].split(".")[1]
                    key = f"head.{parts[1]}.{block}.{parts[3]}"
                else:
                    raise ValueError(name)
            elif parts[:2] == ["xvector", "tdnn"]:
                key = "xvector.tdnn"
            elif parts[0] == "xvector" and parts[1].startswith("block"):
                layer = int(parts[2][5:]) - 1
                if parts[3] == "cam_layer":
                    key = f"xvector.{parts[1]}.{layer}.cam_layer.{parts[4]}"
                else:
                    key = f"xvector.{parts[1]}.{layer}.{parts[3]}"
            elif parts[0] == "xvector" and parts[1].startswith("transit"):
                key = f"xvector.{parts[1]}.{parts[2]}"
            elif parts[0] == "xvector" and parts[1] == "dense":
                key = "xvector.dense.linear"
            else:
                raise ValueError(name)
            weights[f"{key}.weight"] = get(inputs[1])
            if len(inputs) > 2:
                weights[f"{key}.bias"] = get(inputs[2])
        elif op == "BatchNormalization":
            parts = [p for p in name.split("/") if p]
            if parts[-2:] != ["batchnorm", "BatchNormalization"]:
                continue
            parts = parts[:-2]
            if parts[1].startswith("block"):
                layer = int(parts[2][5:]) - 1
                key = f"xvector.{parts[1]}.{layer}.nonlinear1"
            elif parts[1].startswith("transit"):
                key = f"xvector.{parts[1]}.nonlinear.0"
            elif parts[1] == "dense":
                key = "xvector.dense.nonlinear"
            else:
                raise ValueError(name)
            if parts[1] == "dense":
                # affine=False: only running statistics are exported.
                weights[f"{key}.running_mean"] = get(inputs[3])
                weights[f"{key}.running_var"] = get(inputs[4])
            else:
                weights[f"{key}.weight"] = get(inputs[1])
                weights[f"{key}.bias"] = get(inputs[2])
                weights[f"{key}.running_mean"] = get(inputs[3])
                weights[f"{key}.running_var"] = get(inputs[4])
    return {k: v.float().contiguous() for k, v in weights.items()}


def convert(model_dir: str, output_dir: str) -> dict:
    llm_path = os.path.join(model_dir, "llm.pt")
    flow_path = os.path.join(model_dir, "flow.pt")
    hift_path = os.path.join(model_dir, "hift.pt")
    tokenizer_onnx = os.path.join(model_dir, "speech_tokenizer_v2.onnx")
    campplus_onnx = os.path.join(model_dir, "campplus.onnx")
    blank_dir = os.path.join(model_dir, "CosyVoice-BlankEN")
    for path in (llm_path, flow_path, hift_path, tokenizer_onnx, campplus_onnx):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing CosyVoice2 file: {path}")

    llm_tensors = convert_llm(llm_path)
    flow_tensors = convert_flow(flow_path)
    hift_tensors = convert_hift(hift_path)
    tokenizer_tensors = convert_speech_tokenizer(tokenizer_onnx)
    campplus_tensors = convert_campplus(campplus_onnx)

    qwen_config = Qwen2Config.from_json_file(os.path.join(blank_dir, "config.json"))
    flow_config = CosyVoice2FlowConfig()
    hift_config = HiFTConfig()
    config_dict = {
        "model_type": "cosyvoice2",
        "architectures": ["CosyVoice2"],
        "sample_rate": 24000,
        "speech_token_size": 6561,
        "token_frame_rate": 25,
        "token_mel_ratio": 2,
        "llm": {**qwen_config.to_dict(), "torch_dtype": "bfloat16"},
        "flow": dataclasses.asdict(flow_config),
        "hift": dataclasses.asdict(hift_config),
        "llm_file": "llm/model.safetensors",
        "flow_file": "flow/model.safetensors",
        "hift_file": "hift/model.safetensors",
        "speech_tokenizer_file": "speech_tokenizer/model.safetensors",
        "campplus_file": "campplus/model.safetensors",
        "tokenizer_dir": "tokenizer",
        "torch_dtype": "float32",
    }

    os.makedirs(output_dir, exist_ok=True)
    for subdir, tensors in (
        ("llm", llm_tensors),
        ("flow", flow_tensors),
        ("hift", hift_tensors),
        ("speech_tokenizer", tokenizer_tensors),
        ("campplus", campplus_tensors),
    ):
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
        save_file(tensors, os.path.join(output_dir, subdir, "model.safetensors"))

    tokenizer_out = os.path.join(output_dir, "tokenizer")
    os.makedirs(tokenizer_out, exist_ok=True)
    for filename in _TOKENIZER_FILES:
        src = os.path.join(blank_dir, filename)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(tokenizer_out, filename))

    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return {
        "llm": len(llm_tensors),
        "flow": len(flow_tensors),
        "hift": len(hift_tensors),
        "speech_tokenizer": len(tokenizer_tensors),
        "campplus": len(campplus_tensors),
        "output": output_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CosyVoice2-0.5B checkpoint to tinyinfer format")
    parser.add_argument("--model-dir", required=True, help="CosyVoice2-0.5B directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    args = parser.parse_args()
    info = convert(args.model_dir, args.output)
    print(
        "wrote tensors "
        + ", ".join(f"{k}={v}" for k, v in info.items() if k != "output")
        + f" to {info['output']}"
    )


if __name__ == "__main__":
    main()
