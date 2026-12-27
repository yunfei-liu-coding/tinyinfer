"""Launch the tinyinfer image generation server (OpenAI-compatible ``/v1/images/generations``)."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer
from tinyinfer.server.image_http import create_image_app


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer image generation server")
    parser.add_argument(
        "--model-path", required=True, help="converted tinyinfer checkpoint directory"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--quantization",
        default=None,
        choices=["w8a8"],
        help="quantize linear layers at load time (default: use the checkpoint as stored)",
    )
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--no-offload",
        action="store_true",
        help="keep the text tower and DiT on the GPU (needs a larger card)",
    )
    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="recompute the text prefix every denoising step",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype):
        parser.error(f"unknown dtype: {args.dtype}")

    synthesizer = QwenImageSynthesizer(
        args.model_path,
        device=args.device,
        dtype=dtype,
        quantization=args.quantization,
        served_model_name=args.served_model_name,
        seed=args.seed,
        offload=not args.no_offload,
        use_kv_cache=not args.no_kv_cache,
    )
    app = create_image_app(synthesizer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
