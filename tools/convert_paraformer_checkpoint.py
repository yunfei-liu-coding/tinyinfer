"""Convert a FunASR Paraformer checkpoint into tinyinfer format.

Input directory (e.g. ModelScope ``iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch``):

* ``model.pt``     FunASR state dict (``encoder.*`` / ``predictor.*`` / ``decoder.*``)
* ``config.yaml``  FunASR training config (encoder / decoder / predictor / frontend)
* ``am.mvn``       kaldi CMVN statistics (``<AddShift>`` / ``<Rescale>``)
* ``tokens.json``  vocab list (8404 entries, index == token id)

Output directory:

* ``model.safetensors``  same tensor names, plus ``frontend.cmvn`` (2, 560);
                         training-only ``decoder.embed.0.weight`` (unused by the
                         NAR inference path) is dropped
* ``config.json``        architecture + frontend config consumed by tinyinfer
* ``tokens.json``        copied vocab list

Usage::

    python tools/convert_paraformer_checkpoint.py \
        --input D:/models/paraformer-large --output D:/models/paraformer-large-tinyinfer
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
import yaml
from safetensors.torch import save_file

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tinyinfer.audio.fbank import load_cmvn

# Tensors present in the FunASR state dict but unused by NAR inference.
_DROPPED_KEYS = ("decoder.embed.0.weight",)


def build_config(raw: dict, cmvn_dim: int, vocab_size: int = 8404) -> dict:
    """Translate FunASR ``config.yaml`` into a tinyinfer ``config.json`` dict."""
    expected = {
        "encoder": "SANMEncoder",
        "decoder": "ParaformerSANMDecoder",
        "predictor": "CifPredictorV2",
        "frontend": "WavFrontend",
    }
    for key, name in expected.items():
        if raw.get(key) != name:
            raise ValueError(f"unsupported {key}: {raw.get(key)!r} (expected {name})")
    enc = raw.get("encoder_conf", {})
    dec = raw.get("decoder_conf", {})
    pred = raw.get("predictor_conf", {})
    frontend = raw.get("frontend_conf", {})
    hidden = int(enc.get("output_size", 512))
    heads = int(enc.get("attention_heads", 4))
    if hidden % heads != 0:
        raise ValueError(f"hidden_size {hidden} not divisible by attention_heads {heads}")
    num_blocks = int(enc.get("num_blocks", 50))
    att_layer_num = int(dec.get("att_layer_num", dec.get("num_blocks", 16)))
    if att_layer_num != int(dec.get("num_blocks", att_layer_num)):
        raise ValueError("decoder layers without cross-attention (decoders2) are not supported")
    lfr_m = int(frontend.get("lfr_m", 1))
    n_mels = int(frontend.get("n_mels", 80))
    input_size = int(raw.get("input_size", n_mels * lfr_m))
    if input_size != n_mels * lfr_m or cmvn_dim != input_size:
        raise ValueError(
            f"frontend feature dim mismatch: input_size={input_size}, "
            f"n_mels*lfr_m={n_mels * lfr_m}, cmvn={cmvn_dim}"
        )
    return {
        "model_type": "paraformer",
        "architectures": ["ParaformerModel"],
        "vocab_size": int(vocab_size),
        "hidden_size": hidden,
        "intermediate_size": int(enc.get("linear_units", 2048)),
        "num_attention_heads": heads,
        "head_dim": hidden // heads,
        "num_encoder_layers": num_blocks,
        "num_decoder_layers": att_layer_num,
        "num_decoder_ffn_layers": int(dec.get("num_blocks", att_layer_num)) - att_layer_num + 1,
        "fsmn_kernel_size": int(enc.get("kernel_size", 11)),
        "decoder_fsmn_kernel_size": int(dec.get("kernel_size", 11)),
        "predictor_kernel_size": int(pred.get("l_order", 1)) + int(pred.get("r_order", 1)) + 1,
        "predictor_threshold": float(pred.get("threshold", 1.0)),
        "predictor_tail_threshold": float(pred.get("tail_threshold", 0.45)),
        "blank_id": 0,
        "sos_id": 1,
        "eos_id": 2,
        "frontend": {
            "fs": int(frontend.get("fs", 16000)),
            "window": str(frontend.get("window", "hamming")),
            "n_mels": n_mels,
            "frame_length": float(frontend.get("frame_length", 25)),
            "frame_shift": float(frontend.get("frame_shift", 10)),
            "lfr_m": lfr_m,
            "lfr_n": int(frontend.get("lfr_n", 1)),
            "dither": 0.0,
            "snip_edges": True,
            "upscale_samples": True,
        },
        "tokens_file": "tokens.json",
        "dtype": "float32",
        "torch_dtype": "float32",
    }


def convert(input_dir: str, output_dir: str) -> dict:
    config_path = os.path.join(input_dir, "config.yaml")
    model_path = os.path.join(input_dir, "model.pt")
    cmvn_path = os.path.join(input_dir, "am.mvn")
    tokens_path = os.path.join(input_dir, "tokens.json")
    for path in (config_path, model_path, cmvn_path, tokens_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing FunASR checkpoint file: {path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"unexpected model.pt content: {type(state)}")
    cmvn = load_cmvn(cmvn_path)
    with open(tokens_path, "r", encoding="utf-8") as f:
        tokens = json.load(f)
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("tokens.json must be a non-empty list of token strings")
    config = build_config(raw_config, cmvn.shape[1], vocab_size=len(tokens))

    tensors = {k: v.contiguous() for k, v in state.items() if k not in _DROPPED_KEYS}
    tensors["frontend.cmvn"] = cmvn.contiguous()

    os.makedirs(output_dir, exist_ok=True)
    save_file(tensors, os.path.join(output_dir, "model.safetensors"))
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    shutil.copyfile(tokens_path, os.path.join(output_dir, "tokens.json"))
    return {
        "tensors": len(tensors),
        "dropped": [k for k in _DROPPED_KEYS if k in state],
        "output": output_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FunASR Paraformer checkpoint to tinyinfer format")
    parser.add_argument("--input", required=True, help="FunASR checkpoint directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    args = parser.parse_args()
    info = convert(args.input, args.output)
    print(f"wrote {info['tensors']} tensors to {info['output']} (dropped: {info['dropped']})")


if __name__ == "__main__":
    main()
