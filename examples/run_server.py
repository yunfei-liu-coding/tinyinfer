"""Launch the tinyinfer OpenAI-compatible server."""
from __future__ import annotations

import argparse
import os
import sys

import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.config import ServerArgs
from tinyinfer.server.engine import Engine
from tinyinfer.server.http import create_app


def parse_args() -> ServerArgs:
    parser = argparse.ArgumentParser(description="tinyinfer OpenAI-compatible server")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--quantization", default=None, choices=["w8a8", "fp8"])
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--max-running-reqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--kv-cache-mb", type=int, default=1024)
    parser.add_argument("--max-context-len", type=int, default=32768)
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="capture decode-only batches with CUDA Graph (CUDA, tp=pp=1)",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="vLLM-style block-hash prefix cache (KV blocks + sparse GDN state checkpoints)",
    )
    parser.add_argument("--prefix-cache-state-interval", type=int, default=256)
    parser.add_argument("--prefix-cache-max-states", type=int, default=4)
    parser.add_argument(
        "--prefix-cache-state-dtype",
        default="int8",
        choices=["int8", "bfloat16", "float32"],
        help="GDN state checkpoint dtype (int8 quantized or raw bfloat16/float32)",
    )
    ns = parser.parse_args()
    return ServerArgs(
        model_path=ns.model_path,
        device=ns.device,
        dtype=ns.dtype,
        quantization=ns.quantization,
        host=ns.host,
        port=ns.port,
        max_running_reqs=ns.max_running_reqs,
        max_num_batched_tokens=ns.max_num_batched_tokens,
        block_size=ns.block_size,
        kv_cache_mb=ns.kv_cache_mb,
        max_context_len=ns.max_context_len,
        served_model_name=ns.served_model_name,
        cuda_graph=ns.cuda_graph,
        enable_prefix_caching=ns.enable_prefix_caching,
        prefix_cache_state_interval=ns.prefix_cache_state_interval,
        prefix_cache_max_states=ns.prefix_cache_max_states,
        prefix_cache_state_dtype=ns.prefix_cache_state_dtype,
    )


def main() -> None:
    args = parse_args()
    engine = Engine(args)
    engine.start()
    app = create_app(engine)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
