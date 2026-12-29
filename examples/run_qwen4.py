"""Run Qwen4 text generation locally with a quantized W4A8 checkpoint.

Example::

    python examples/run_qwen4.py --model-path D:\\models\\Qwen4-35B-A3B-w4a8 ^
        --devices cuda:0,cuda:1 --prompt "用一句话介绍杭州。" --max-new-tokens 128
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyinfer.models.qwen4 import (
    DFlash2Config,
    Qwen4Config,
    Qwen4ForCausalLM,
    load_dflash2_checkpoint,
    load_qwen4_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen4 text generation locally")
    parser.add_argument("--model-path", default=r"D:\models\Qwen4-35B-A3B-w4a8")
    parser.add_argument("--devices", default="cuda:0,cuda:1", help="comma separated devices for the layer split")
    parser.add_argument("--prompt", default="用一句话介绍杭州。")
    parser.add_argument("--system", default=None)
    parser.add_argument("--raw-prompt", action="store_true", help="use the prompt as-is without the chat template")
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        choices=["off", "low", "high", "xhigh"],
        help="chat template thinking budget",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--hybrid-moe",
        action="store_true",
        help="keep hot experts on the GPU and compute the remaining experts on the CPU",
    )
    parser.add_argument(
        "--gpu-experts",
        type=int,
        default=None,
        help="GPU-resident expert slots per layer for hybrid MoE / expert cache (default: auto-fit)",
    )
    parser.add_argument(
        "--expert-cache",
        action="store_true",
        help="GPU LRU expert cache: all experts live in pinned host RAM and stream into GPU slots on misses",
    )
    parser.add_argument(
        "--preload-ple",
        action="store_true",
        help="read PLE n-gram tables into OS page cache at load time (slower load, avoids disk faults per token)",
    )
    parser.add_argument(
        "--dense-quantized",
        action="store_true",
        help="quantize dense linears (GDN projections, o_proj, shared expert, lm_head) to W8A8 int8 on load",
    )
    parser.add_argument(
        "--mtp-steps",
        type=int,
        default=0,
        help="MTP speculative decoding draft tokens per verify step (greedy only; loads checkpoint mtp.* weights)",
    )
    parser.add_argument(
        "--dflash2-path",
        default=None,
        help="path to a dedicated DFlash2 draft model (e.g. D:\\models\\Qwen4-35B-A3B-DFlash2); greedy only",
    )
    parser.add_argument(
        "--dflash2-bf16",
        action="store_true",
        help="keep the DFlash2 draft in BF16 (default: quantize dense linears to W8A8 + int8 codebooks)",
    )
    parser.add_argument(
        "--dflash2-drafts",
        type=int,
        default=None,
        help="number of DFlash2 draft tokens to verify per round (default: 3)",
    )
    parser.add_argument("--verbose", action="store_true", help="print shard loading progress")
    return parser.parse_args()


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    if os.path.isdir(os.path.join(model_path, "tokenizer-compat")):
        return AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer-compat")
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def build_prompt_ids(tokenizer, args: argparse.Namespace) -> list[int]:
    if args.raw_prompt:
        return list(tokenizer.encode(args.prompt, add_special_tokens=False))
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    kwargs = {"add_generation_prompt": True, "tokenize": True, "return_dict": True}
    try:
        rendered = tokenizer.apply_chat_template(
            messages, reasoning_effort=args.reasoning_effort, preserve_thinking=True, **kwargs
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    ids = rendered if isinstance(rendered, (list, tuple)) else rendered["input_ids"]
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(token) for token in ids]


def load_eos_ids(model_path: str, config: Qwen4Config) -> list[int]:
    ids: set[int] = set()
    gen_path = os.path.join(model_path, "generation_config.json")
    if os.path.exists(gen_path):
        with open(gen_path, "r", encoding="utf-8") as f:
            eos = json.load(f).get("eos_token_id")
        if isinstance(eos, (list, tuple)):
            ids.update(int(token) for token in eos)
        elif eos is not None:
            ids.add(int(eos))
    if not ids:
        ids.add(config.eos_token_id)
    return sorted(ids)


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    config = Qwen4Config.from_pretrained(args.model_path)
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if args.mtp_steps > 0 and len(devices) != 1:
        raise SystemExit(
            "--mtp-steps requires a single CUDA device, e.g. "
            "--devices cuda:1 --expert-cache --mtp-steps 1"
        )
    if args.dflash2_path and args.mtp_steps > 0:
        raise SystemExit("--dflash2-path and --mtp-steps cannot be used together")
    dflash2_config = None
    if args.dflash2_path:
        dflash2_config = DFlash2Config.from_pretrained(args.dflash2_path)
    gpu_experts = None
    if args.hybrid_moe or args.expert_cache or args.gpu_experts is not None:
        gpu_experts = args.gpu_experts if args.gpu_experts is not None else "auto"
    started = time.time()
    model = Qwen4ForCausalLM(
        config,
        dtype=torch.bfloat16,
        devices=devices,
        quantized=True,
        gpu_experts=gpu_experts,
        expert_cache=args.expert_cache,
        dense_quantized=True if args.dense_quantized else None,
        mtp=args.mtp_steps > 0,
        dflash2_config=dflash2_config,
        dflash2_quantized=bool(dflash2_config is not None and not args.dflash2_bf16),
    )
    load_qwen4_checkpoint(
        model, args.model_path, verbose=args.verbose, preload_ple=args.preload_ple
    )
    if dflash2_config is not None:
        load_dflash2_checkpoint(model.dflash2, args.dflash2_path, verbose=args.verbose)
        if not args.dflash2_bf16:
            model.dflash2.convert_to_w8a8()
    if args.verbose:
        print(f"model loaded in {time.time() - started:.1f}s", flush=True)
        if model.expert_cache_moe:
            slots = model.gpu_experts[0]
            print(
                f"expert cache: {slots}/{config.num_experts} GPU LRU slots on {devices[0]}, "
                f"{config.num_experts - slots} experts streamed from pinned host memory",
                flush=True,
            )
        elif model.hybrid_moe:
            slots = model.gpu_experts[0]
            print(
                f"hybrid MoE: {slots}/{config.num_experts} hot experts on {devices[0]}, "
                f"{config.num_experts - slots} experts computed on CPU",
                flush=True,
            )
        if model.mtp is not None:
            print(f"MTP draft head loaded: {args.mtp_steps} draft tokens per verify step", flush=True)
        if model.dflash2 is not None:
            dc = model.dflash2.config
            print(
                f"DFlash2 draft loaded: {dc.num_hidden_layers} layers, block={dc.block_size}, "
                f"taps={dc.target_layer_ids}",
                flush=True,
            )
    tokenizer = load_tokenizer(args.model_path)
    prompt_ids = build_prompt_ids(tokenizer, args)
    eos_ids = load_eos_ids(args.model_path, config)
    state = model.new_state()
    started = time.time()
    generated = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_ids=eos_ids,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        state=state,
        mtp_steps=args.mtp_steps,
        dflash2=args.dflash2_path is not None,
        dflash2_drafts=args.dflash2_drafts,
    )
    elapsed = max(1e-6, time.time() - started)
    print("=" * 60)
    print(tokenizer.decode(generated, skip_special_tokens=False))
    print("=" * 60)
    print(
        f"prompt_tokens={len(prompt_ids)} generated_tokens={len(generated)} "
        f"elapsed={elapsed:.2f}s speed={len(generated) / elapsed:.2f} tok/s"
    )
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(index) / 2**30
            peak = torch.cuda.max_memory_allocated(index) / 2**30
            if peak > 0:
                print(f"cuda:{index} allocated={allocated:.2f} GiB peak={peak:.2f} GiB")
    if args.verbose and model._spec_runner is not None:
        print(f"spec stats: {model._spec_runner.stats}", flush=True)


if __name__ == "__main__":
    main()
