"""Convert an F5-TTS checkpoint (+ Vocos vocoder) into tinyinfer format.

Inputs:

* ``--f5``      ``F5TTS_v1_Base/model_1250000.safetensors`` (``ema_model.*`` keys)
* ``--vocab``   ``F5TTS_v1_Base/vocab.txt`` (2545 entries, one char/pinyin per line)
* ``--vocos``   directory with the ``charactr/vocos-mel-24khz`` files
                (``pytorch_model.bin`` + ``config.yaml``)

Output directory:

* ``model.safetensors``   F5-TTS DiT weights (``ema_model.`` stripped)
* ``vocos/model.safetensors``  Vocos backbone / head weights + mel filterbank and windows
* ``vocab.txt``           copied text vocabulary
* ``config.json``         tinyinfer F5-TTS + Vocos config consumed by
                          ``F5TTSConfig`` / ``VocosConfig``

Usage::

    python tools/convert_f5tts_checkpoint.py \
        --f5 D:/models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors \
        --vocab D:/models/F5-TTS/F5TTS_v1_Base/vocab.txt \
        --vocos D:/models/vocos-mel-24khz \
        --output D:/models/F5-TTS-tinyinfer
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tinyinfer.models.f5_tts import F5TTSConfig
from tinyinfer.models.vocos import VocosConfig

# Config of the released F5TTS_v1_Base checkpoint.
_F5_ARCH = {
    "dim": 1024,
    "depth": 22,
    "heads": 16,
    "dim_head": 64,
    "ff_mult": 2,
    "mel_dim": 100,
    "text_dim": 512,
    "conv_layers": 4,
    "conv_mult": 2,
    "text_mask_padding": True,
}


def convert_vocos_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep backbone / head weights and the mel filterbank + windows as tensors."""
    tensors: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if name.startswith(("backbone.", "head.")):
            tensors[name] = value.contiguous()
    fb_key = "feature_extractor.mel_spec.mel_scale.fb"
    win_key = "feature_extractor.mel_spec.spectrogram.window"
    if fb_key not in state:
        raise KeyError(f"vocos checkpoint missing {fb_key}")
    tensors[fb_key] = state[fb_key].contiguous()
    tensors[win_key] = state[win_key].contiguous()
    return tensors


def build_vocos_config(raw: dict) -> dict:
    backbone = raw["backbone"]["init_args"]
    head = raw["head"]["init_args"]
    fe = raw["feature_extractor"]["init_args"]
    config = VocosConfig(
        input_channels=int(backbone["input_channels"]),
        dim=int(backbone["dim"]),
        intermediate_dim=int(backbone["intermediate_dim"]),
        num_layers=int(backbone["num_layers"]),
        n_fft=int(head["n_fft"]),
        hop_length=int(head["hop_length"]),
        win_length=int(head["n_fft"]),
        sample_rate=int(fe["sample_rate"]),
        n_mels=int(fe["n_mels"]),
    )
    if fe.get("padding", "center") != "center" or head.get("padding", "center") != "center":
        raise ValueError("only center padding is supported for vocos")
    return config.to_dict()


def convert(f5_path: str, vocab_path: str, vocos_dir: str, output_dir: str) -> dict:
    if not os.path.isfile(f5_path):
        raise FileNotFoundError(f"missing F5-TTS checkpoint: {f5_path}")
    if not os.path.isfile(vocab_path):
        raise FileNotFoundError(f"missing F5-TTS vocab: {vocab_path}")
    vocos_bin = os.path.join(vocos_dir, "pytorch_model.bin")
    vocos_cfg_path = os.path.join(vocos_dir, "config.yaml")
    for path in (vocos_bin, vocos_cfg_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing vocos file: {path}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_size = sum(1 for _ in f)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(f5_path, framework="pt", device="cpu") as f:
        for name in f.keys():  # noqa: SIM118 (safe_open is not iterable)
            if name in ("initted", "step"):
                continue
            if not name.startswith("ema_model."):
                raise ValueError(f"unexpected F5-TTS checkpoint key: {name}")
            clean = name[len("ema_model.") :]
            if not clean.startswith("transformer."):
                continue
            tensor = f.get_tensor(name)
            if not tensor.is_floating_point():
                continue
            tensors[clean] = tensor.float().contiguous()
    if not tensors:
        raise ValueError("no transformer weights found in F5-TTS checkpoint")

    with open(vocos_cfg_path, "r", encoding="utf-8") as f:
        vocos_raw = yaml.safe_load(f)
    vocos_state = torch.load(vocos_bin, map_location="cpu", weights_only=True)
    vocos_tensors = convert_vocos_state(vocos_state)

    config = F5TTSConfig(
        text_num_embeds=vocab_size,
        vocos=build_vocos_config(vocos_raw),
        **_F5_ARCH,
    )
    config_dict = {
        "model_type": config.model_type,
        "architectures": ["F5TTSModel"],
        "dim": config.dim,
        "depth": config.depth,
        "heads": config.heads,
        "dim_head": config.dim_head,
        "ff_mult": config.ff_mult,
        "mel_dim": config.mel_dim,
        "text_dim": config.text_dim,
        "text_num_embeds": config.text_num_embeds,
        "conv_layers": config.conv_layers,
        "conv_mult": config.conv_mult,
        "text_mask_padding": config.text_mask_padding,
        "sample_rate": config.sample_rate,
        "hop_length": config.hop_length,
        "n_fft": config.n_fft,
        "win_length": config.win_length,
        "n_mels": config.n_mels,
        "target_rms": config.target_rms,
        "cross_fade_duration": config.cross_fade_duration,
        "nfe_step": config.nfe_step,
        "cfg_strength": config.cfg_strength,
        "sway_sampling_coef": config.sway_sampling_coef,
        "vocab_file": config.vocab_file,
        "vocoder_file": config.vocoder_file,
        "vocos": config.vocos,
        "torch_dtype": "float32",
    }

    os.makedirs(output_dir, exist_ok=True)
    save_file(tensors, os.path.join(output_dir, "model.safetensors"))
    vocos_dir_out = os.path.dirname(os.path.join(output_dir, config.vocoder_file))
    os.makedirs(vocos_dir_out, exist_ok=True)
    save_file(vocos_tensors, os.path.join(output_dir, config.vocoder_file))
    shutil.copyfile(vocab_path, os.path.join(output_dir, config.vocab_file))
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return {
        "tensors": len(tensors),
        "vocos_tensors": len(vocos_tensors),
        "vocab_size": vocab_size,
        "output": output_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert F5-TTS + Vocos checkpoint to tinyinfer format")
    parser.add_argument("--f5", required=True, help="F5-TTS model_1250000.safetensors path")
    parser.add_argument("--vocab", required=True, help="F5-TTS vocab.txt path")
    parser.add_argument("--vocos", required=True, help="vocos-mel-24khz directory")
    parser.add_argument("--output", required=True, help="output directory for tinyinfer format")
    args = parser.parse_args()
    info = convert(args.f5, args.vocab, args.vocos, args.output)
    print(
        f"wrote {info['tensors']} F5-TTS tensors + {info['vocos_tensors']} vocos tensors "
        f"(vocab {info['vocab_size']}) to {info['output']}"
    )


if __name__ == "__main__":
    main()
