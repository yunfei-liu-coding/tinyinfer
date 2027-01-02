"""Launch the tinyinfer image generation server (OpenAI-compatible ``/v1/images/generations``).

Supports converted Qwen-Image 2.1-Turbo (``model_type=qwen_image21``) and
Z-Image / Z-Image-Turbo (``model_type=z_image``) checkpoints; the pipeline is
selected from ``config.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
        "--steps",
        type=int,
        default=None,
        help="default denoising steps (Z-Image; default: checkpoint config, 8)",
    )
    parser.add_argument(
        "--no-offload",
        action="store_true",
        help="keep the text tower and DiT on the GPU (needs a larger card)",
    )
    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="Qwen-Image only: recompute the text prefix every denoising step",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype):
        parser.error(f"unknown dtype: {args.dtype}")

    with open(os.path.join(args.model_path, "config.json"), "r", encoding="utf-8") as f:
        model_type = json.load(f).get("model_type", "qwen_image21")
    common = dict(
        device=args.device,
        dtype=dtype,
        quantization=args.quantization,
        served_model_name=args.served_model_name,
        seed=args.seed,
        offload=not args.no_offload,
    )
    if model_type == "z_image":
        from tinyinfer.image.z_image_synthesizer import ZImageSynthesizer

        synthesizer = ZImageSynthesizer(
            args.model_path, num_inference_steps=args.steps, **common
        )
    elif model_type == "qwen_image21":
        if args.steps is not None:
            parser.error("--steps is not supported for qwen_image21 (fixed 8-step schedule)")
        from tinyinfer.image.qwen_image_synthesizer import QwenImageSynthesizer

        synthesizer = QwenImageSynthesizer(
            args.model_path, use_kv_cache=not args.no_kv_cache, **common
        )
    else:
        raise SystemExit(f"unsupported model_type: {model_type!r}")

    app = create_image_app(synthesizer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
