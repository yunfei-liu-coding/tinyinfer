"""M2 verification: sampling params, KV/GDN pool management and continuous batching.

Run directly::

    python tests/test_scheduler.py

or with pytest::

    pytest tests/test_scheduler.py -q
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers import make_tiny_hf_model

from tinyinfer.cache.gdn_state_pool import GDNStatePool
from tinyinfer.cache.kv_pool import KVCachePool
from tinyinfer.cache.scheduler import Scheduler
from tinyinfer.config import ModelConfig
from tinyinfer.executor.model_runner import ModelRunner
from tinyinfer.models.registry import load_model
from tinyinfer.sampling.sampler import Sampler, SamplingParams

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}") from None


def test_sampler_params() -> None:
    sampler = Sampler()
    logits = torch.tensor([[0.1, 3.0, 2.0, 1.0, -1.0, 0.5, 0.2, 0.0]])
    assert sampler.sample(logits, [SamplingParams()]) == [1]
    assert sampler.sample(logits, [SamplingParams(temperature=0.7, top_k=1)]) == [1]
    # Token 1 holds > 50% of the probability mass, so top_p=0.5 keeps only it.
    assert sampler.sample(logits, [SamplingParams(temperature=1.0, top_p=0.5)]) == [1]
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        token = sampler.sample(
            logits, [SamplingParams(temperature=1.0, top_k=2)], [generator]
        )[0]
        assert token in (1, 2), token
    params = SamplingParams(temperature=1.0)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    assert sampler.sample(logits, [params], [g1]) == sampler.sample(logits, [params], [g2])

    batch = torch.tensor([[0.0, 1.0, 5.0], [4.0, 0.0, 1.0]])
    assert sampler.sample(batch, [SamplingParams(), SamplingParams()]) == [2, 0]

    for bad in (
        {"temperature": -1.0},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"max_new_tokens": -1},
    ):
        try:
            SamplingParams(**bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")
    print("sampler params ok")


def test_pool_management() -> None:
    pool = KVCachePool(
        layer_ids=[3, 7],
        num_kv_heads=2,
        head_dim=4,
        num_blocks=8,
        block_size=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert pool.num_free_blocks == 8
    blocks = pool.allocate(3)
    assert len(set(blocks)) == 3 and pool.num_free_blocks == 5
    try:
        pool.allocate(6)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected out-of-blocks error")

    # Two tokens at positions 2 and 5 of sequence row 0 (block 0 and block 1).
    block_tables = torch.tensor([[blocks[0], blocks[1], -1]], dtype=torch.int32)
    k = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4)
    v = k + 100.0
    pool.write(
        layer_id=7,
        k=k,
        v=v,
        positions=torch.tensor([2, 5], dtype=torch.int64),
        token_seq_ids=torch.tensor([0, 0], dtype=torch.int64),
        block_tables=block_tables,
    )
    k_cache, v_cache = pool.layer_kv(7)
    assert torch.equal(k_cache[blocks[0], :, 2, :], k[0])
    assert torch.equal(k_cache[blocks[1], :, 1, :], k[1])
    assert torch.equal(v_cache[blocks[1], :, 1, :], v[1])
    pool.free(blocks)
    assert pool.num_free_blocks == 8

    gdn = GDNStatePool(
        layer_ids=[0, 1],
        conv_dim=6,
        conv_kernel_size=4,
        num_v_heads=2,
        head_k_dim=3,
        head_v_dim=3,
        num_slots=3,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    gdn.conv_state.fill_(1.0)
    gdn.recurrent_state.fill_(2.0)
    gdn.reset_slots([1])
    assert gdn.conv_state[:, 1].abs().sum().item() == 0.0
    assert gdn.recurrent_state[:, 1].abs().sum().item() == 0.0
    assert gdn.conv_state[:, 0].abs().sum().item() > 0.0
    assert gdn.recurrent_state[:, 2].abs().sum().item() > 0.0
    print("pool management ok")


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


def _drain(scheduler: Scheduler) -> list[tuple[str, int | None, bool, str | None]]:
    events: list[tuple[str, int | None, bool, str | None]] = []
    while scheduler.has_unfinished_requests():
        for out in scheduler.step():
            events.append((out.request_id, out.token_id, out.finished, out.finish_reason))
    return events


def test_scheduler_synthetic() -> None:
    prompts = [
        [1, 5, 9, 3, 7, 2, 11, 4, 8, 6],
        [2, 4, 6, 8, 10],
        [12, 7, 3, 9, 1, 14, 5, 2],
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
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        # 1. Single request through the scheduler matches the HF greedy reference.
        runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=4)
        scheduler = Scheduler(
            runner, config, max_running_reqs=4, max_num_batched_tokens=64, max_context_len=64
        )
        req = scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=num_new))
        _drain(scheduler)
        assert req.finish_reason == "length"
        assert req.output_ids == refs[0], (req.output_ids, refs[0])
        assert runner.kv_pool.num_free_blocks == runner.kv_pool.num_blocks
        assert len(scheduler.free_slots) == 4

        # 2. Concurrent requests: an early finisher frees a slot so a waiting
        #    request is admitted while others decode -> mixed prefill+decode step.
        runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=3)
        scheduler = Scheduler(
            runner, config, max_running_reqs=3, max_num_batched_tokens=64, max_context_len=64
        )
        batches: list[tuple[int, int]] = []
        original_execute = runner.execute

        def spy(input_ids, positions, forward_batch):
            batches.append((forward_batch.num_decode_seqs, forward_batch.num_prefill_seqs))
            return original_execute(input_ids, positions, forward_batch)

        runner.execute = spy
        reqs = [
            scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=2), request_id="a"),
            scheduler.add_request(
                prompts[1], SamplingParams(max_new_tokens=num_new), request_id="b"
            ),
            scheduler.add_request(
                prompts[2], SamplingParams(max_new_tokens=num_new), request_id="c"
            ),
            scheduler.add_request(
                prompts[1], SamplingParams(max_new_tokens=num_new), request_id="d"
            ),
        ]
        events = _drain(scheduler)
        assert any(decode > 0 and prefill > 0 for decode, prefill in batches), batches
        assert reqs[0].output_ids == refs[0][:2]
        assert reqs[1].output_ids == refs[1]
        assert reqs[2].output_ids == refs[2]
        assert reqs[3].output_ids == refs[1]
        assert all(request.finish_reason == "length" for request in reqs)
        assert runner.kv_pool.num_free_blocks == runner.kv_pool.num_blocks
        assert len(scheduler.free_slots) == 3
        finished_ids = {req_id for req_id, _, finished, _ in events if finished}
        assert finished_ids == {"a", "b", "c", "d"}

        # 3. Tight token budget delays prefill admission of the second prompt.
        runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=2)
        scheduler = Scheduler(
            runner, config, max_running_reqs=2, max_num_batched_tokens=11, max_context_len=64
        )
        reqs = [
            scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=4)),
            scheduler.add_request(prompts[1], SamplingParams(max_new_tokens=4)),
        ]
        _drain(scheduler)
        assert reqs[0].output_ids == refs[0][:4]
        assert reqs[1].output_ids == refs[1][:4]

        # 4. Stop token ends generation early; invalid requests finish immediately.
        eos = refs[0][0]
        runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=2)
        scheduler = Scheduler(
            runner,
            config,
            max_running_reqs=2,
            max_num_batched_tokens=64,
            max_context_len=64,
            eos_token_ids=[eos],
        )
        req = scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=num_new))
        _drain(scheduler)
        assert req.finish_reason == "stop"
        assert req.output_ids == refs[0][:1]
        req2 = scheduler.add_request(
            prompts[0], SamplingParams(max_new_tokens=4, ignore_eos=True)
        )
        _drain(scheduler)
        assert req2.finish_reason == "length" and len(req2.output_ids) == 4
        req3 = scheduler.add_request(
            prompts[0], SamplingParams(max_new_tokens=4, stop_token_ids=[eos])
        )
        _drain(scheduler)
        assert req3.finish_reason == "stop" and req3.output_ids == [eos]
        zero = scheduler.add_request(prompts[0], SamplingParams(max_new_tokens=0))
        assert zero.is_finished and zero.finish_reason == "length" and zero.output_ids == []
        too_long = scheduler.add_request([1] * 65, SamplingParams(max_new_tokens=1))
        assert too_long.is_finished and too_long.finish_reason == "error"
    print("scheduler synthetic ok")


def test_scheduler_prefix_cache() -> None:
    block_size = 4
    interval = 8
    shared = [1, 5, 9, 3, 7, 2, 11, 4]
    prompt_a = shared + [8, 6, 10, 12]
    prompt_b = shared + [13, 14, 15, 16, 17]
    num_new = 4
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        def run(prompts: list[list[int]], enable: bool):
            runner = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=2
            )
            scheduler = Scheduler(
                runner,
                config,
                max_running_reqs=2,
                max_num_batched_tokens=64,
                max_context_len=64,
                prefix_cache=enable,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=4,
            )
            reqs = [
                scheduler.add_request(prompt, SamplingParams(max_new_tokens=num_new))
                for prompt in prompts
            ]
            _drain(scheduler)
            return reqs, scheduler, runner

        ref_a, _, _ = run([prompt_a], False)
        ref_b, _, _ = run([prompt_b], False)

        # Sequential requests sharing a prefix: the second reuses the cached KV
        # blocks and the GDN state checkpoint captured at the 8-token boundary.
        runner = ModelRunner(
            model, config, max_seq_len=64, block_size=block_size, num_slots=2
        )
        scheduler = Scheduler(
            runner,
            config,
            max_running_reqs=2,
            max_num_batched_tokens=64,
            max_context_len=64,
            prefix_cache=True,
            prefix_cache_state_interval=interval,
            prefix_cache_max_states=4,
        )
        req_a = scheduler.add_request(prompt_a, SamplingParams(max_new_tokens=num_new))
        _drain(scheduler)
        assert req_a.output_ids == ref_a[0].output_ids
        assert scheduler.prefix_cache_stats["hits"] == 0
        assert scheduler.prefix_cache.num_states >= 1

        req_b = scheduler.add_request(prompt_b, SamplingParams(max_new_tokens=num_new))
        _drain(scheduler)
        assert req_b.output_ids == ref_b[0].output_ids
        stats = scheduler.prefix_cache_stats
        assert stats["queries"] == 2
        assert stats["hits"] == 1
        assert stats["matched_tokens"] == 8
        assert stats["checkpoint_hits"] == 1
        assert stats["prefill_tokens"] == len(prompt_a) + (len(prompt_b) - 8)
        # Cached blocks stay evictable, so no blocks are leaked.
        assert runner.kv_pool.num_available_blocks == runner.kv_pool.num_blocks
        assert len(scheduler.free_slots) == 2
    print("scheduler prefix cache ok")


def test_scheduler_prefix_cache_batched() -> None:
    block_size = 4
    interval = 8
    shared = [1, 5, 9, 3, 7, 2, 11, 4, 8, 6, 10, 12, 13, 14, 15, 16]
    prompt_a = shared  # 16 tokens: tail checkpoint at 16 plus interval checkpoint at 8
    prompt_b1 = shared + [21, 22]  # hit 16, suffix 2 tokens: no new capture boundary
    prompt_b2 = shared + [23, 24]
    prompt_c = [40, 41]  # fresh short prompt: no full block, no capture boundary
    num_new = 4
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        def run(prompts: list[list[int]], enable: bool, state_dtype: str = "int8"):
            runner = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=2
            )
            scheduler = Scheduler(
                runner,
                config,
                max_running_reqs=2,
                max_num_batched_tokens=64,
                max_context_len=64,
                prefix_cache=enable,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=4,
                prefix_cache_state_dtype=state_dtype,
            )
            reqs = [
                scheduler.add_request(prompt, SamplingParams(max_new_tokens=num_new))
                for prompt in prompts
            ]
            _drain(scheduler)
            return reqs, scheduler, runner

        ref_a, _, _ = run([prompt_a], False)
        ref_b1, _, _ = run([prompt_b1], False)
        ref_b2, _, _ = run([prompt_b2], False)
        ref_c, _, _ = run([prompt_c], False)

        from tinyinfer.layers.linear_attn import Qwen3_5GatedDeltaNet

        batched_calls = 0
        original_batched = Qwen3_5GatedDeltaNet._prefill_batched

        def spy_batched(self, *args, **kwargs):
            nonlocal batched_calls
            batched_calls += 1
            return original_batched(self, *args, **kwargs)

        Qwen3_5GatedDeltaNet._prefill_batched = spy_batched
        try:
            runner = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=2
            )
            scheduler = Scheduler(
                runner,
                config,
                max_running_reqs=2,
                max_num_batched_tokens=64,
                max_context_len=64,
                prefix_cache=True,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=4,
            )
            req_a = scheduler.add_request(prompt_a, SamplingParams(max_new_tokens=1))
            _drain(scheduler)
            assert req_a.output_ids == ref_a[0].output_ids[:1]
            assert scheduler.prefix_cache_stats["hits"] == 0

            # Two prefix hits in one prefill batch with a suffix shorter than a
            # block: no capture boundary, so the batched ragged GDN path runs
            # (one call per GDN layer instead of per-sequence chunks).
            req_b1 = scheduler.add_request(prompt_b1, SamplingParams(max_new_tokens=num_new))
            req_b2 = scheduler.add_request(prompt_b2, SamplingParams(max_new_tokens=num_new))
            _drain(scheduler)
            assert req_b1.output_ids == ref_b1[0].output_ids, (
                req_b1.output_ids,
                ref_b1[0].output_ids,
            )
            assert req_b2.output_ids == ref_b2[0].output_ids, (
                req_b2.output_ids,
                ref_b2[0].output_ids,
            )
            stats = scheduler.prefix_cache_stats
            assert stats["hits"] == 2, stats
            assert stats["matched_tokens"] == 32, stats
            assert stats["checkpoint_hits"] == 2, stats
            assert batched_calls == 1, batched_calls

            # Mixed batch: one prefix hit plus a fresh short prompt (zero prefix)
            # in the same batched ragged call.
            req_b3 = scheduler.add_request(prompt_b1, SamplingParams(max_new_tokens=num_new))
            req_c = scheduler.add_request(prompt_c, SamplingParams(max_new_tokens=num_new))
            _drain(scheduler)
            assert req_b3.output_ids == ref_b1[0].output_ids, (
                req_b3.output_ids,
                ref_b1[0].output_ids,
            )
            assert req_c.output_ids == ref_c[0].output_ids, (req_c.output_ids, ref_c[0].output_ids)
            stats = scheduler.prefix_cache_stats
            assert stats["hits"] == 3, stats
            assert stats["matched_tokens"] == 48, stats
            assert stats["checkpoint_hits"] == 3, stats
            assert batched_calls == 2, batched_calls
            assert runner.kv_pool.num_available_blocks == runner.kv_pool.num_blocks
            assert len(scheduler.free_slots) == 2
        finally:
            Qwen3_5GatedDeltaNet._prefill_batched = original_batched

        # Configurable checkpoint dtype: raw bfloat16 / float32 restore too.
        for state_dtype in ("bfloat16", "float32"):
            runner_d = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=2
            )
            scheduler_d = Scheduler(
                runner_d,
                config,
                max_running_reqs=2,
                max_num_batched_tokens=64,
                max_context_len=64,
                prefix_cache=True,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=4,
                prefix_cache_state_dtype=state_dtype,
            )
            req_da = scheduler_d.add_request(prompt_a, SamplingParams(max_new_tokens=1))
            _drain(scheduler_d)
            assert req_da.output_ids == ref_a[0].output_ids[:1]
            req_db = scheduler_d.add_request(prompt_b1, SamplingParams(max_new_tokens=num_new))
            _drain(scheduler_d)
            assert req_db.output_ids == ref_b1[0].output_ids, (
                state_dtype,
                req_db.output_ids,
                ref_b1[0].output_ids,
            )
            stats_d = scheduler_d.prefix_cache_stats
            assert stats_d["hits"] == 1 and stats_d["checkpoint_hits"] == 1, stats_d
            assert stats_d["matched_tokens"] == 16, stats_d
            assert runner_d.kv_pool.num_available_blocks == runner_d.kv_pool.num_blocks
    print("scheduler prefix cache batched ok")


def test_scheduler_prefix_cache_multiturn() -> None:
    block_size = 4
    interval = 8
    prompt_a = [1, 5, 9, 3, 7, 2, 11, 4]  # 8 tokens: 2 prompt blocks
    num_new = 12  # generated tokens fill 3 more blocks (16 tokens total in KV)
    turn2_new = 4
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        def make_scheduler(enable: bool, state_dtype: str = "int8"):
            runner = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=2
            )
            scheduler = Scheduler(
                runner,
                config,
                max_running_reqs=2,
                max_num_batched_tokens=64,
                max_context_len=64,
                prefix_cache=enable,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=8,
                prefix_cache_state_dtype=state_dtype,
            )
            return runner, scheduler

        # Reference: no prefix cache, two turns with the second prompt extending
        # the first turn's prompt + generated tokens.
        _, ref_sched = make_scheduler(False)
        turn1_ref = ref_sched.add_request(prompt_a, SamplingParams(max_new_tokens=num_new))
        _drain(ref_sched)
        prompt_b = prompt_a + turn1_ref.output_ids
        turn2_ref = ref_sched.add_request(prompt_b, SamplingParams(max_new_tokens=turn2_new))
        _drain(ref_sched)

        for state_dtype in ("int8", "bfloat16"):
            runner, scheduler = make_scheduler(True, state_dtype)
            turn1 = scheduler.add_request(prompt_a, SamplingParams(max_new_tokens=num_new))
            _drain(scheduler)
            assert turn1.output_ids == turn1_ref.output_ids, (
                state_dtype,
                turn1.output_ids,
                turn1_ref.output_ids,
            )
            assert scheduler.prefix_cache_stats["hits"] == 0
            # Decode-time capture: the last full generated block (16 tokens in KV)
            # has a GDN state checkpoint even though it was not a prefill boundary.
            turn2 = scheduler.add_request(prompt_b, SamplingParams(max_new_tokens=turn2_new))
            _drain(scheduler)
            assert turn2.output_ids == turn2_ref.output_ids, (
                state_dtype,
                turn2.output_ids,
                turn2_ref.output_ids,
            )
            stats = scheduler.prefix_cache_stats
            assert stats["queries"] == 2, stats
            assert stats["hits"] == 1, stats
            assert stats["matched_tokens"] == 16, stats
            assert stats["checkpoint_hits"] == 1, stats
            assert stats["prefill_tokens"] == len(prompt_a) + len(prompt_b) - 16, stats
            assert runner.kv_pool.num_available_blocks == runner.kv_pool.num_blocks
            assert len(scheduler.free_slots) == 2
    print("scheduler prefix cache multiturn ok")


def test_scheduler_chunked_prefill() -> None:
    block_size = 4
    interval = 8
    prompt = [1, 5, 9, 3, 7, 2, 11, 4, 13, 6, 10, 8, 14, 12, 15, 0, 17, 19, 21, 23]
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        def make_scheduler(enable: bool, budget: int, max_running: int = 2):
            runner = ModelRunner(
                model, config, max_seq_len=64, block_size=block_size, num_slots=max_running
            )
            scheduler = Scheduler(
                runner,
                config,
                max_running_reqs=max_running,
                max_num_batched_tokens=budget,
                max_context_len=64,
                prefix_cache=enable,
                prefix_cache_state_interval=interval,
                prefix_cache_max_states=8,
            )
            return runner, scheduler

        def run_sequence(enable: bool, budget: int, specs):
            runner, scheduler = make_scheduler(enable, budget)
            reqs = [
                scheduler.add_request(p, SamplingParams(max_new_tokens=n))
                for p, n in specs
            ]
            _drain(scheduler)
            assert runner.kv_pool.num_available_blocks == runner.kv_pool.num_blocks
            assert len(scheduler.free_slots) == 2
            return [r.output_ids for r in reqs], scheduler

        # 1. Single long prompt split across steps (no prefix cache).
        ref1, _ = run_sequence(False, 64, [(prompt, 4)])
        out1, _ = run_sequence(False, 6, [(prompt, 4)])
        assert out1 == ref1

        # 2. Chunked prefill with prefix cache: captures across chunks feed a
        #    later request whose prefix matches a mid-prompt interval boundary.
        runner, sched = make_scheduler(True, 6)
        req_a = sched.add_request(prompt, SamplingParams(max_new_tokens=4))
        _drain(sched)
        assert req_a.output_ids == ref1[0]
        extra = [31, 33, 35, 37, 39]
        prompt_b = prompt[:16] + extra
        ref_b, _ = run_sequence(False, 64, [(prompt_b, 3)])
        req_b = sched.add_request(prompt_b, SamplingParams(max_new_tokens=3))
        _drain(sched)
        assert req_b.output_ids == ref_b[0]
        stats = sched.prefix_cache_stats
        assert stats["hits"] == 1 and stats["matched_tokens"] == 16, stats
        assert stats["checkpoint_hits"] == 1, stats
        assert runner.kv_pool.num_available_blocks == runner.kv_pool.num_blocks

        # 3. Chunked suffix on top of a prefix hit, mixed with a running decode.
        prompt_c = prompt[:16] + [41, 43, 45, 47, 49, 51, 53, 55, 57, 59]
        ref_c, _ = run_sequence(False, 64, [([2, 4, 6, 8], 6), (prompt_c, 3)])
        runner2, sched2 = make_scheduler(True, 6)
        req_small = sched2.add_request([2, 4, 6, 8], SamplingParams(max_new_tokens=6))
        req_c = sched2.add_request(prompt_c, SamplingParams(max_new_tokens=3))
        _drain(sched2)
        assert [req_small.output_ids, req_c.output_ids] == ref_c, (
            req_small.output_ids,
            req_c.output_ids,
            ref_c,
        )
        assert runner2.kv_pool.num_available_blocks == runner2.kv_pool.num_blocks
        assert len(sched2.free_slots) == 2
    print("scheduler chunked prefill ok")


def test_scheduler_prefix_cache_policy() -> None:
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()

        # 1. Interval checkpoints spread evenly between the earliest boundary and tail.
        runner = ModelRunner(model, config, max_seq_len=128, block_size=4, num_slots=2)
        scheduler = Scheduler(
            runner,
            config,
            max_running_reqs=2,
            max_num_batched_tokens=128,
            max_context_len=128,
            prefix_cache=True,
            prefix_cache_state_interval=4,
            prefix_cache_max_states=4,
        )
        prompt = list(range(64))
        request = scheduler.add_request(prompt, SamplingParams(max_new_tokens=1))
        hashes = scheduler.prefix_cache.block_hashes(prompt)
        request.block_hashes = list(hashes)
        request.prefill_offset = 0
        request.seq_len = len(prompt)
        plan, keys = scheduler._plan_prefix_captures([request])
        chosen = sorted(pos for _, pos in keys)
        assert chosen == [4, 32, 60, 64], chosen
        assert keys[(0, 64)] == hashes[15] and keys[(0, 4)] == hashes[0]
        assert len(plan) == 4

        # 2. Evicting a KV block also drops its GDN state checkpoint.
        runner2 = ModelRunner(
            model, config, max_seq_len=32, block_size=4, num_slots=2, num_blocks=6
        )
        scheduler2 = Scheduler(
            runner2,
            config,
            max_running_reqs=2,
            max_num_batched_tokens=32,
            max_context_len=32,
            prefix_cache=True,
            prefix_cache_state_interval=4,
            prefix_cache_max_states=4,
        )
        r1 = scheduler2.add_request([1, 2, 3, 4, 5, 6, 7, 8], SamplingParams(max_new_tokens=2))
        _drain(scheduler2)
        assert scheduler2.prefix_cache.num_states > 0
        r2 = scheduler2.add_request(
            list(range(1, 21)), SamplingParams(max_new_tokens=2)
        )
        _drain(scheduler2)
        assert r1.output_ids and r2.output_ids
        live_hashes = set(runner2.kv_pool._hash_to_block)
        assert set(scheduler2.prefix_cache._states).issubset(live_hashes)
        assert runner2.kv_pool.num_available_blocks == runner2.kv_pool.num_blocks
        assert len(scheduler2.free_slots) == 2
    print("scheduler prefix cache policy ok")


def test_scheduler_real() -> None:
    _require_checkpoint()
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = [
        tokenizer(text, return_tensors="pt").input_ids[0].tolist()
        for text in ("The capital of France is", "1 + 1 =")
    ]
    num_new = 16
    config = ModelConfig.from_pretrained(MODEL_PATH)
    model = load_model(MODEL_PATH, device=device, dtype=dtype)
    model.eval()

    def run(specs: list[tuple[list[int], int]], max_running: int):
        runner = ModelRunner(model, config, max_seq_len=256, block_size=16, num_slots=max_running)
        scheduler = Scheduler(
            runner,
            config,
            max_running_reqs=max_running,
            max_num_batched_tokens=128,
            max_context_len=256,
        )
        batches: list[tuple[int, int]] = []
        original_execute = runner.execute

        def spy(input_ids, positions, forward_batch):
            batches.append((forward_batch.num_decode_seqs, forward_batch.num_prefill_seqs))
            return original_execute(input_ids, positions, forward_batch)

        runner.execute = spy
        reqs = [
            scheduler.add_request(prompt, SamplingParams(max_new_tokens=max_new))
            for prompt, max_new in specs
        ]
        _drain(scheduler)
        assert runner.kv_pool.num_free_blocks == runner.kv_pool.num_blocks
        assert len(scheduler.free_slots) == max_running
        return [request.output_ids for request in reqs], batches

    sequential_refs = [run([(prompt, num_new)], max_running=1)[0][0] for prompt in prompts]

    specs = [
        (prompts[0], num_new),
        (prompts[1], num_new),
        (prompts[0], 4),
        (prompts[1], num_new),
    ]
    outputs, batches = run(specs, max_running=3)
    assert any(decode > 0 and prefill > 0 for decode, prefill in batches), batches
    assert outputs[0] == sequential_refs[0], (outputs[0], sequential_refs[0])
    assert outputs[1] == sequential_refs[1], (outputs[1], sequential_refs[1])
    assert outputs[2] == sequential_refs[0][:4], (outputs[2], sequential_refs[0][:4])
    assert outputs[3] == sequential_refs[1], (outputs[3], sequential_refs[1])
    print(f"real scheduler concurrency ok: batches={batches}")


def main() -> int:
    test_sampler_params()
    test_pool_management()
    test_scheduler_synthetic()
    test_scheduler_prefix_cache()
    test_scheduler_prefix_cache_batched()
    test_scheduler_prefix_cache_multiturn()
    test_scheduler_chunked_prefill()
    test_scheduler_prefix_cache_policy()
    if not os.path.isdir(MODEL_PATH):
        print(f"checkpoint not found: {MODEL_PATH}")
        return 1
    test_scheduler_real()
    print("M2 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
