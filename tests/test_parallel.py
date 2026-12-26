"""M4 verification: ParallelContext, CommBackend (local + gloo), sharded layers, PP proxy.

Run directly::

    python tests/test_parallel.py

or with pytest::

    pytest tests/test_parallel.py -q
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (_ROOT, _WORKSPACE, _TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers import make_tiny_hf_model

from tinyinfer.config import ModelConfig
from tinyinfer.executor.forward_batch import ForwardBatch
from tinyinfer.executor.model_runner import ModelRunner
from tinyinfer.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ParallelLMHead,
    ReplicatedLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from tinyinfer.models.qwen3_5 import Qwen3_5ForCausalLM
from tinyinfer.models.registry import get_model_class, load_model
from tinyinfer.parallel import (
    LocalCommBackend,
    ParallelContext,
    PPProxyTensors,
    get_comm,
    init_comm,
    make_pp_layers,
    set_comm,
    set_parallel,
)
from tinyinfer.utils.weights import iter_safetensors


def _file_init_method(path: str) -> str:
    return "file:///" + os.path.abspath(path).replace("\\", "/").lstrip("/")


def _reset_parallel() -> None:
    set_parallel(ParallelContext())
    set_comm(LocalCommBackend())


def test_parallel_context_and_pp_proxy() -> None:
    ctx = ParallelContext()
    assert (ctx.tp_rank, ctx.tp_size, ctx.pp_rank, ctx.pp_size) == (0, 1, 0, 1)
    assert ctx.is_first_rank and ctx.is_last_rank
    assert ctx.layer_range(32) == (0, 32)

    ctx = ParallelContext(pp_rank=1, pp_size=4)
    assert not ctx.is_first_rank and not ctx.is_last_rank
    assert ctx.layer_range(32) == (8, 16)
    try:
        ctx.layer_range(30)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-divisible layers")

    for bad in (
        {"tp_rank": 1, "tp_size": 1},
        {"tp_size": 0},
        {"pp_rank": 2, "pp_size": 2},
    ):
        try:
            ParallelContext(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")

    assert make_pp_layers(32, 4, 0) == list(range(8))
    assert make_pp_layers(32, 4, 3) == list(range(24, 32))
    assert make_pp_layers(2, 2, 1) == [1]
    for args in ((32, 3, 0), (32, 2, 2), (32, 0, 0)):
        try:
            make_pp_layers(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {args}")

    tensor = torch.arange(6, dtype=torch.float32).view(2, 3)
    proxy = PPProxyTensors({"hidden_states": tensor})
    assert "hidden_states" in proxy and len(proxy) == 1
    assert list(proxy.keys()) == ["hidden_states"]
    assert torch.equal(proxy["hidden_states"], tensor)
    item_key, item_value = next(iter(proxy.items()))
    assert item_key == "hidden_states" and torch.equal(item_value, tensor)
    proxy["extra"] = tensor + 1
    assert len(proxy) == 2
    moved = proxy.to("cpu")
    assert isinstance(moved, PPProxyTensors) and len(moved) == 2
    assert torch.equal(moved["extra"], tensor + 1)
    assert "hidden_states" in repr(proxy)
    assert len(PPProxyTensors()) == 0

    comm = get_comm()
    assert isinstance(comm, LocalCommBackend)
    assert comm.rank == 0 and comm.world_size == 1
    reduced = comm.all_reduce(tensor.clone())
    assert torch.equal(reduced, tensor)
    gathered = comm.all_gather(tensor)
    assert torch.equal(gathered, tensor)
    broadcast = comm.broadcast(tensor.clone(), src=0)
    assert torch.equal(broadcast, tensor)
    comm.send(tensor, dst=0)
    assert torch.equal(comm.recv(tensor.clone(), src=0), tensor)
    comm.barrier()
    comm.close()
    print("parallel context/pp proxy ok")


def test_sharded_layers_tp2() -> None:
    torch.manual_seed(0)
    x_full = torch.randn(5, 8)
    full_col = torch.randn(6, 8)
    full_row = torch.randn(6, 8)
    row_bias = torch.randn(6)
    merged0 = torch.randn(4, 8)
    merged1 = torch.randn(2, 8)
    full_embed = torch.randn(8, 4)
    ids = torch.tensor([0, 3, 5, 7])

    try:
        local_outputs = {}
        for rank in (0, 1):
            set_parallel(ParallelContext(tp_rank=rank, tp_size=2))
            col = ColumnParallelLinear(8, 6, gather_output=False)
            assert tuple(col.weight.shape) == (3, 8)
            col.load_weight("weight", full_col)
            assert torch.equal(col.weight.data, full_col[rank * 3 : (rank + 1) * 3])
            col_out = col(x_full)
            assert torch.allclose(col_out, x_full @ col.weight.data.T, atol=1e-6)

            row = RowParallelLinear(8, 6, bias=True)
            assert tuple(row.weight.shape) == (6, 4)
            row.load_weight("weight", full_row)
            row.load_weight("bias", row_bias)
            assert torch.equal(row.weight.data, full_row[:, rank * 4 : (rank + 1) * 4])
            assert torch.equal(row.bias.data, row_bias)
            row_out = row(x_full[:, rank * 4 : (rank + 1) * 4])
            expected_row = x_full[:, rank * 4 : (rank + 1) * 4] @ row.weight.data.T + row_bias
            assert torch.allclose(row_out, expected_row, atol=1e-6)

            merged = MergedColumnParallelLinear(8, [4, 2])
            assert tuple(merged.weight.shape) == (3, 8)
            assert merged.shard_range(0) == (0, 2) and merged.shard_range(1) == (2, 3)
            merged.load_shard(0, merged0)
            merged.load_shard(1, merged1)
            assert torch.equal(merged.weight.data[0:2], merged0[rank * 2 : (rank + 1) * 2])
            assert torch.equal(merged.weight.data[2:3], merged1[rank : rank + 1])
            assert torch.allclose(merged(x_full), x_full @ merged.weight.data.T, atol=1e-6)

            embed = VocabParallelEmbedding(8, 4)
            assert tuple(embed.weight.shape) == (4, 4)
            embed.load_weight("weight", full_embed)
            assert torch.equal(embed.weight.data, full_embed[rank * 4 : (rank + 1) * 4])
            embed_out = embed(ids)
            local_ids = ids - rank * 4
            valid = (local_ids >= 0) & (local_ids < 4)
            expected_embed = torch.zeros(4, 4)
            expected_embed[valid] = full_embed[ids[valid]]
            assert torch.equal(embed_out, expected_embed)

            lm_head = ParallelLMHead(4, 8)
            assert tuple(lm_head.weight.shape) == (4, 4)
            lm_head.load_weight("weight", full_embed)
            lm_head.weight = embed.weight
            head_out = lm_head(x_full[:, :4])
            expected_head = x_full[:, :4] @ embed.weight.data.T
            assert torch.allclose(head_out, expected_head, atol=1e-6)

            replicated = ReplicatedLinear(8, 6)
            replicated.load_weight("weight", full_col)
            assert torch.equal(replicated.weight.data, full_col)

            local_outputs[rank] = (col_out, row.weight.data.clone(), merged.weight.data.clone())
        # Column-parallel outputs from both ranks reconstruct the full projection.
        both_col = torch.cat([local_outputs[0][0], local_outputs[1][0]], dim=-1)
        assert torch.allclose(both_col, x_full @ full_col.T, atol=1e-6)
    finally:
        _reset_parallel()
    print("sharded layers tp2 ok")


def _gloo_comm_worker(rank: int, init_method: str, out_dir: str) -> None:
    comm = init_comm(rank, 2, init_method=init_method, backend="gloo")
    try:
        tensor = torch.tensor([float(rank + 1), 10.0 + rank])
        comm.all_reduce(tensor)
        gathered = comm.all_gather(torch.tensor([rank * 10.0, rank * 10.0 + 1.0]), dim=-1)
        broadcast = torch.tensor([7.0, 8.0]) if rank == 0 else torch.zeros(2)
        comm.broadcast(broadcast, src=0)
        if rank == 0:
            comm.send(torch.tensor([42.0, 43.0]), dst=1, tag=5)
            received = torch.empty(2)
            comm.recv(received, src=1, tag=6)
        else:
            received = torch.empty(2)
            comm.recv(received, src=0, tag=5)
            comm.send(torch.tensor([52.0, 53.0]), dst=0, tag=6)
        comm.barrier()
        torch.save(
            {"reduced": tensor, "gathered": gathered, "broadcast": broadcast, "recv": received},
            os.path.join(out_dir, f"comm_{rank}.pt"),
        )
    finally:
        comm.close()


def test_gloo_comm_two_processes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        init_method = _file_init_method(os.path.join(tmp, "gloo_init"))
        torch.multiprocessing.spawn(
            _gloo_comm_worker,
            args=(init_method, tmp),
            nprocs=2,
            join=True,
        )
        rank0 = torch.load(os.path.join(tmp, "comm_0.pt"), weights_only=True)
        rank1 = torch.load(os.path.join(tmp, "comm_1.pt"), weights_only=True)
        expected_reduced = torch.tensor([3.0, 21.0])
        expected_gathered = torch.tensor([0.0, 1.0, 10.0, 11.0])
        expected_broadcast = torch.tensor([7.0, 8.0])
        for result in (rank0, rank1):
            assert torch.equal(result["reduced"], expected_reduced)
            assert torch.equal(result["gathered"], expected_gathered)
            assert torch.equal(result["broadcast"], expected_broadcast)
        assert torch.equal(rank0["recv"], torch.tensor([52.0, 53.0]))
        assert torch.equal(rank1["recv"], torch.tensor([42.0, 43.0]))
    print("gloo comm two processes ok")


def _tiny_tp_worker(
    rank: int,
    checkpoint_dir: str,
    init_method: str,
    input_ids: list[int],
    next_id: int,
    out_dir: str,
) -> None:
    set_parallel(ParallelContext(tp_rank=rank, tp_size=2))
    comm = init_comm(rank, 2, init_method=init_method, backend="gloo")
    try:
        config = ModelConfig.from_pretrained(checkpoint_dir)
        model_cls = get_model_class(config.model_type)
        model = model_cls(config, dtype=torch.float32, device=torch.device("cpu"))
        model.load_weights(iter_safetensors(checkpoint_dir))
        # Every sharded parameter must be smaller than the full model's.
        assert tuple(model.embed_tokens.weight.shape) == (config.vocab_size // 2, config.hidden_size)
        runner = ModelRunner(model, config, max_seq_len=32, block_size=4, num_slots=1, num_blocks=16)
        prefill_logits = runner.prefill(torch.tensor(input_ids, dtype=torch.int64))
        decode_logits = runner.decode(torch.tensor([next_id], dtype=torch.int64))
        torch.save(
            {"prefill": prefill_logits, "decode": decode_logits},
            os.path.join(out_dir, f"tp_{rank}.pt"),
        )
    finally:
        comm.close()
        _reset_parallel()


def test_tiny_model_tp2_matches_tp1() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        hf_model = make_tiny_hf_model(vocab_size=64)
        hf_model.save_pretrained(tmp)
        input_ids = [3, 5, 7, 9, 11]
        next_id = 6

        try:
            _reset_parallel()
            config = ModelConfig.from_pretrained(tmp)
            reference_model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
            reference_runner = ModelRunner(
                reference_model, config, max_seq_len=32, block_size=4, num_slots=1, num_blocks=16
            )
            ref_prefill = reference_runner.prefill(torch.tensor(input_ids, dtype=torch.int64))
            ref_decode = reference_runner.decode(torch.tensor([next_id], dtype=torch.int64))
        finally:
            _reset_parallel()

        init_method = _file_init_method(os.path.join(tmp, "tp_init"))
        torch.multiprocessing.spawn(
            _tiny_tp_worker,
            args=(tmp, init_method, input_ids, next_id, tmp),
            nprocs=2,
            join=True,
        )
        results = [
            torch.load(os.path.join(tmp, f"tp_{rank}.pt"), weights_only=True) for rank in (0, 1)
        ]
        for result in results:
            assert tuple(result["prefill"].shape) == (1, 64)
            assert tuple(result["decode"].shape) == (1, 64)
            assert torch.allclose(result["prefill"], ref_prefill, atol=1e-4, rtol=1e-4), (
                result["prefill"] - ref_prefill
            ).abs().max()
            assert torch.allclose(result["decode"], ref_decode, atol=1e-4, rtol=1e-4), (
                result["decode"] - ref_decode
            ).abs().max()
        assert torch.allclose(results[0]["prefill"], results[1]["prefill"], atol=1e-5)
        assert torch.allclose(results[0]["decode"], results[1]["decode"], atol=1e-5)
    print("tiny model tp2 matches tp1 ok")


def test_tiny_model_pp2_sequential() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        hf_model = make_tiny_hf_model(vocab_size=64)
        hf_model.save_pretrained(tmp)
        input_ids = torch.tensor([3, 5, 7, 9, 11], dtype=torch.int64)
        num_tokens = int(input_ids.shape[0])

        try:
            _reset_parallel()
            config = ModelConfig.from_pretrained(tmp)
            full_model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
            full_runner = ModelRunner(
                full_model, config, max_seq_len=32, block_size=4, num_slots=1, num_blocks=16
            )
            reference_logits = full_runner.prefill(input_ids)

            # Stage 0: embed_tokens + layer 0 (GDN); no norm / lm_head.
            set_parallel(ParallelContext(pp_rank=0, pp_size=2))
            stage0 = Qwen3_5ForCausalLM(config, dtype=torch.float32, device=torch.device("cpu"))
            stage0.load_weights(iter_safetensors(tmp))
            assert stage0.local_layer_ids == [0]
            assert stage0.embed_tokens is not None
            assert stage0.norm is None and stage0.lm_head is None
            runner0 = ModelRunner(
                stage0, config, max_seq_len=32, block_size=4, num_slots=1, num_blocks=16
            )

            # Stage 1: layer 1 (full attention) + norm + lm_head (tied to embed table).
            set_parallel(ParallelContext(pp_rank=1, pp_size=2))
            stage1 = Qwen3_5ForCausalLM(config, dtype=torch.float32, device=torch.device("cpu"))
            stage1.load_weights(iter_safetensors(tmp))
            assert stage1.local_layer_ids == [1]
            assert stage1.embed_tokens is None
            assert stage1.norm is not None and stage1.lm_head is not None
            assert torch.equal(stage1.lm_head.weight.data, stage0.embed_tokens.weight.data)
            runner1 = ModelRunner(
                stage1, config, max_seq_len=32, block_size=4, num_slots=1, num_blocks=16
            )

            def make_batch(runner: ModelRunner) -> tuple[torch.Tensor, ForwardBatch]:
                runner._ensure_blocks(0, num_tokens)
                runner.slot_seq_lens[0] = num_tokens
                positions = torch.arange(num_tokens, dtype=torch.int64)
                batch = ForwardBatch(
                    seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
                    req_slots=torch.tensor([0], dtype=torch.int64),
                    block_tables=runner.block_tables,
                    token_seq_ids=torch.zeros(num_tokens, dtype=torch.int64),
                    cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32),
                    num_decode_seqs=0,
                    num_prefill_seqs=1,
                )
                return positions, batch

            positions0, batch0 = make_batch(runner0)
            proxy = runner0.execute(input_ids, positions0, batch0)
            assert isinstance(proxy, PPProxyTensors)
            assert "hidden_states" in proxy
            assert tuple(proxy["hidden_states"].shape) == (num_tokens, config.hidden_size)

            positions1, batch1 = make_batch(runner1)
            logits = runner1.execute(
                torch.empty(0, dtype=torch.int64),
                positions1,
                batch1,
                pp_proxy_tensors=proxy,
            )
            assert isinstance(logits, torch.Tensor)
            assert tuple(logits.shape) == (1, config.vocab_size)
            assert torch.allclose(logits, reference_logits, atol=1e-5, rtol=1e-5), (
                logits - reference_logits
            ).abs().max()
        finally:
            _reset_parallel()
    print("tiny model pp2 sequential ok")


def main() -> None:
    test_parallel_context_and_pp_proxy()
    test_sharded_layers_tp2()
    test_gloo_comm_two_processes()
    test_tiny_model_tp2_matches_tp1()
    test_tiny_model_pp2_sequential()
    print("M4 OK")


if __name__ == "__main__":
    main()
