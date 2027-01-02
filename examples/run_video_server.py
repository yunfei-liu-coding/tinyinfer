"""Launch the tinyinfer video generation server (``POST /v1/videos/generations``).

Serves a converted Wan2.2-TI2V-5B checkpoint (``model_type=wan2_2``): W8A8
UMT5 + W8A8 DiT + bf16 VAE, decoded to H.264 MP4 (24 fps).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.server.video_http import create_video_app


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer video generation server")
    parser.add_argument(
        "--model-path", required=True, help="converted tinyinfer checkpoint directory"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8786)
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
        "--steps", type=int, default=None, help="default denoising steps (default: 50)"
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="default CFG scale (default: 5.0; 1.0 disables CFG)",
    )
    parser.add_argument(
        "--no-offload",
        action="store_true",
        help="keep the text encoder and DiT on the GPU (needs a larger card)",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype, None)
    if not isinstance(dtype, torch.dtype):
        parser.error(f"unknown dtype: {args.dtype}")

    with open(os.path.join(args.model_path, "config.json"), "r", encoding="utf-8") as f:
        model_type = json.load(f).get("model_type", "wan2_2")
    if model_type != "wan2_2":
        raise SystemExit(f"unsupported model_type: {model_type!r}")

    from tinyinfer.video.wan2_2_synthesizer import Wan22Synthesizer

    synthesizer = Wan22Synthesizer(
        args.model_path,
        device=args.device,
        dtype=dtype,
        quantization=args.quantization,
        served_model_name=args.served_model_name,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        offload=not args.no_offload,
    )
    app = create_video_app(synthesizer)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
