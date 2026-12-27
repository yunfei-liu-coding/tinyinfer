"""Launch the tinyinfer Paraformer ASR server (OpenAI-compatible)."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.audio.paraformer_transcriber import ParaformerTranscriber
from tinyinfer.server.asr_http import create_asr_app


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer Paraformer ASR server")
    parser.add_argument(
        "--model-path", required=True, help="converted tinyinfer Paraformer checkpoint directory"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8783)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--quantization", default=None, choices=["w8a8"])
    parser.add_argument("--served-model-name", default=None)
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype):
        parser.error(f"unknown dtype: {args.dtype}")

    transcriber = ParaformerTranscriber(
        args.model_path,
        device=args.device,
        dtype=dtype,
        quantization=args.quantization,
        served_model_name=args.served_model_name,
    )
    app = create_asr_app(transcriber)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
