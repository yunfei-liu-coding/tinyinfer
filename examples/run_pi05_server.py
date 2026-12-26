"""Launch the tinyinfer pi0.5 policy server (RUABench ``ruabench.pi05.v1`` protocol)."""
from __future__ import annotations

import argparse
import os
import sys

import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.server.pi05_http import create_pi05_app
from tinyinfer.vla.pi05_policy import Pi05Policy


def main() -> None:
    parser = argparse.ArgumentParser(description="tinyinfer pi0.5 policy server")
    parser.add_argument("--model-path", required=True, help="converted pi05 directory (model.safetensors)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-steps", type=int, default=None, help="flow-matching Euler steps (default 10)")
    args = parser.parse_args()

    policy = Pi05Policy(args.model_path, device=args.device, num_steps=args.num_steps)
    app = create_pi05_app(policy)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
