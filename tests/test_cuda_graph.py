"""CUDA Graph decode tests: eager-vs-graph parity on a tiny model and Qwen3.5-4B.

Run directly::

    python tests/test_cuda_graph.py

or with pytest::

    pytest tests/test_cuda_graph.py -q

Tests needing CUDA are skipped on CPU-only machines; the real-checkpoint test is
skipped when ``TINYINFER_MODEL_PATH`` does not exist.
"""
from __future__ import annotations

import gc
import os
import sys
import tempfile
import time

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers import make_tiny_hf_model

from tinyinfer.cache.scheduler import Scheduler
from tinyinfer.config import ModelConfig
from tinyinfer.executor.model_runner import ModelRunner
from tinyinfer.models.registry import load_model
from tinyinfer.sampling.sampler import SamplingParams

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")


def _require_cuda() -> None:
    if torch.cuda.is_available():
        return
    try:
        import pytest

        pytest.skip("CUDA not available")
    except ImportError:
        raise RuntimeError("CUDA not available") from None


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}") from None


def _greedy(runner: ModelRunner, prompt_ids: torch.Tensor, num_new: int):
    tokens: list[int] = []
    logits_list: list[torch.Tensor] = []
    logits = runner.prefill(prompt_ids)
    for _ in range(num_new):
        logits_list.append(logits.float().cpu())
        token = logits.argmax(dim=-1)
        tokens.append(int(token.item()))
        logits = runner.decode(token)
    return tokens, logits_list


def _hf_greedy_tokens(model, prompt_ids: torch.Tensor, num_new: int) -> list[int]:
    tokens: list[int] = []
    out = model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    logits = out.logits[:, -1, :]
    for _ in range(num_new):
        token = logits.argmax(dim=-1)
        tokens.append(int(token.item()))
        out = model(
            input_ids=token[:, None], past_key_values=past, use_cache=True, logits_to_keep=1
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]
    return tokens


def _bench_decode(runner: ModelRunner, prompt: torch.Tensor, steps: int = 40) -> float:
    """Wall-clock ms per greedy decode step (prefill excluded)."""
    runner.reset()
    with torch.no_grad():
        token = runner.prefill(prompt).argmax(dim=-1)
        for _ in range(5):
            token = runner.decode(token).argmax(dim=-1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            token = runner.decode(token).argmax(dim=-1)
            _ = token.item()
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / steps * 1000.0


def test_cuda_graph_synthetic() -> None:
    _require_cuda()
    device = torch.device("cuda:0")
    prompts = [
        [1, 5, 9, 3, 7, 2, 11, 4, 8, 6],
        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
    ]
    num_new = 8
    hf_model = make_tiny_hf_model()
    with torch.no_grad():
        refs = [
            _hf_greedy_tokens(hf_model, torch.tensor([prompt], dtype=torch.long), num_new)
            for prompt in prompts
        ]
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)

        # CPU runners ignore cuda_graph=True and stay eager.
        cpu_model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        cpu_model.eval()
        cpu_runner = ModelRunner(
            cpu_model, config, max_seq_len=64, block_size=4, num_slots=2, cuda_graph=True
        )
        assert not cpu_runner.cuda_graph
        cpu_tokens, _ = _greedy(cpu_runner, torch.tensor(prompts[0]), 4)
        assert cpu_tokens == refs[0][:4]

        model = load_model(tmp, device=device, dtype=torch.float32)
        model.eval()
        prompt = torch.tensor(prompts[0], dtype=torch.int64, device=device)

        # 1) M1 runner: captured graph matches both eager tinyinfer and HF greedy.
        graph_runner = ModelRunner(
            model, config, max_seq_len=64, block_size=4, num_slots=2, cuda_graph=True
        )
        assert graph_runner.cuda_graph
        graph_tokens, graph_logits = _greedy(graph_runner, prompt, num_new)
        assert graph_tokens == refs[0], (graph_tokens, refs[0])
        assert list(graph_runner._decode_graphs) == [1]
        eager_runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=2)
        eager_tokens, eager_logits = _greedy(eager_runner, prompt, num_new)
        assert eager_tokens == refs[0]
        worst = max(
            (a - b).abs().max().item() for a, b in zip(eager_logits, graph_logits, strict=True)
        )
        assert worst <= 1e-5, f"graph vs eager logits diff {worst}"

        # 2) Scheduler with three concurrent requests: prefills stay eager, decode
        #    batches of 3 then 2 (after the short request finishes) replay graphs.
        scheduler_runner = ModelRunner(
            model, config, max_seq_len=64, block_size=4, num_slots=3, cuda_graph=True
        )
        scheduler = Scheduler(
            scheduler_runner,
            config,
            max_running_reqs=3,
            max_num_batched_tokens=64,
            max_context_len=64,
        )
        reqs = [
            scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=3)),
            scheduler.add_request(prompts[1], SamplingParams(max_new_tokens=num_new)),
            scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=num_new)),
        ]
        while scheduler.has_unfinished_requests():
            scheduler.step()
        assert reqs[0].output_ids == refs[0][:3]
        assert reqs[1].output_ids == refs[1]
        assert reqs[2].output_ids == refs[0]
        assert sorted(scheduler_runner._decode_graphs) == [2, 3], list(
            scheduler_runner._decode_graphs
        )
        # Scratch KV blocks are returned after capture, so pool accounting stays exact.
        assert scheduler_runner.kv_pool.num_free_blocks == scheduler_runner.kv_pool.num_blocks
        assert len(scheduler.free_slots) == 3
    print("cuda graph synthetic ok")


def test_cuda_graph_w8a8_synthetic() -> None:
    _require_cuda()
    device = torch.device("cuda:0")
    prompt_ids = [1, 5, 9, 3, 7, 2, 11, 4, 8, 6]
    num_new = 8
    with tempfile.TemporaryDirectory() as tmp:
        make_tiny_hf_model().save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=device, dtype=torch.float32, quantization="w8a8")
        model.eval()
        prompt = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
        eager_runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=2)
        eager_tokens, eager_logits = _greedy(eager_runner, prompt, num_new)
        graph_runner = ModelRunner(
            model, config, max_seq_len=64, block_size=4, num_slots=2, cuda_graph=True
        )
        graph_tokens, graph_logits = _greedy(graph_runner, prompt, num_new)
        assert graph_tokens == eager_tokens
        worst = max(
            (a - b).abs().max().item() for a, b in zip(eager_logits, graph_logits, strict=True)
        )
        assert worst <= 1e-5, f"w8a8 graph vs eager logits diff {worst}"
    print("cuda graph w8a8 synthetic ok")


def test_cuda_graph_real() -> None:
    """Qwen3.5-4B bf16: graph decode matches eager tokens and speeds up decode."""
    _require_checkpoint()
    _require_cuda()
    from transformers import AutoTokenizer

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids[0].to(device)
    config = ModelConfig.from_pretrained(MODEL_PATH)
    model = load_model(MODEL_PATH, device=device, dtype=torch.bfloat16)
    model.eval()
    num_new = 16
    try:
        eager_runner = ModelRunner(model, config, max_seq_len=512, block_size=16, num_slots=2)
        graph_runner = ModelRunner(
            model, config, max_seq_len=512, block_size=16, num_slots=2, cuda_graph=True
        )
        eager_tokens, eager_logits = _greedy(eager_runner, prompt, num_new)
        graph_tokens, graph_logits = _greedy(graph_runner, prompt, num_new)
        assert graph_tokens == eager_tokens, (graph_tokens, eager_tokens)
        worst = max(
            (a - b).abs().max().item() for a, b in zip(eager_logits, graph_logits, strict=True)
        )
        assert worst <= 0.05, f"real graph vs eager logits diff {worst}"

        eager_ms = _bench_decode(eager_runner, prompt)
        graph_ms = _bench_decode(graph_runner, prompt)
        print(
            f"real cuda graph ok: tokens={graph_tokens}, worst diff {worst:.4f}, "
            f"eager {eager_ms:.2f} ms/tok -> graph {graph_ms:.2f} ms/tok "
            f"({eager_ms / graph_ms:.2f}x)"
        )
        assert graph_ms < eager_ms
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    test_cuda_graph_synthetic()
    test_cuda_graph_w8a8_synthetic()
    if os.path.isdir(MODEL_PATH):
        test_cuda_graph_real()
    else:
        print(f"checkpoint not found: {MODEL_PATH}")
    print("CUDA Graph OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
