"""Launch the tinyinfer TTS server (OpenAI-compatible ``/v1/audio/speech``)."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.audio.cosyvoice2_synthesizer import CosyVoice2Synthesizer
from tinyinfer.audio.f5tts_synthesizer import F5TTSSynthesizer
from tinyinfer.audio.qwen3_tts_synthesizer import Qwen3TTSSynthesizer
from tinyinfer.server.tts_http import create_tts_app


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer TTS server")
    parser.add_argument("--backend", required=True, choices=["f5", "cosyvoice2", "qwen3_tts"])
    parser.add_argument(
        "--model-path",
        required=True,
        help="converted tinyinfer checkpoint directory, or HF Qwen3-TTS directory for --backend qwen3_tts",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8784)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--quantization", default=None, choices=["w8a8"])
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--ref-audio", default=None, help="reference voice WAV path (default voice)")
    parser.add_argument("--ref-text", default=None, help="transcript of --ref-audio")
    parser.add_argument("--steps", type=int, default=None, help="flow sampling steps (F5-TTS)")
    parser.add_argument(
        "--language",
        default="Auto",
        help="target language for Qwen3-TTS (e.g. Chinese, English; default: Auto)",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype):
        parser.error(f"unknown dtype: {args.dtype}")

    common = {
        "device": args.device,
        "dtype": dtype,
        "quantization": args.quantization,
        "served_model_name": args.served_model_name,
        "seed": args.seed,
        "ref_audio": args.ref_audio,
        "ref_text": args.ref_text,
    }
    if args.backend == "f5":
        synthesizer = F5TTSSynthesizer(args.model_path, steps=args.steps, **common)
    elif args.backend == "cosyvoice2":
        synthesizer = CosyVoice2Synthesizer(args.model_path, **common)
    else:
        synthesizer = Qwen3TTSSynthesizer(
            args.model_path, language=args.language, **common
        )
    app = create_tts_app(synthesizer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
