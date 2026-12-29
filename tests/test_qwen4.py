"""Qwen4-35B-A3B (qwen4_exp) tests: hash params, int4 repack, tiny fp32 parity, checkpoint smoke.

Run directly::

    python tests/test_qwen4.py

or with pytest::

    pytest tests/test_qwen4.py -q

The tiny fp32 parity tests compare ``tinyinfer.models.qwen4.Qwen4ForCausalLM``
against ``transformers.Qwen4ExpForCausalLM`` (prefill + cached decode + PLE eos
handling). The real-checkpoint test is skipped when the quantized checkpoint
directory (``TINYINFER_QWEN4_MODEL_PATH``, default
``D:\\models\\Qwen4-35B-A3B-w4a8``) is missing or fewer than two CUDA GPUs
are available.
"""
from __future__ import annotations

import gc
import json
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.models.qwen4 import (
    DFlash2Config,
    Qwen4Config,
    Qwen4ForCausalLM,
    build_layer_multipliers,
    build_ngram_head_vocab,
    load_qwen4_checkpoint,
    repack_expert_int4_to_awq,
)

MODEL_PATH = os.environ.get("TINYINFER_QWEN4_MODEL_PATH", r"D:\models\Qwen4-35B-A3B-w4a8")

# Tiny architecture for fp32 parity tests against transformers.
TINY_RAW_CONFIG = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ],
    "rope_parameters": {
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [1, 1, 1],
        "mrope_interleaved": True,
    },
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "hc_count": 4,
    "hc_lowrank": 16,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 100,
    "make_ngram_vocab_size_divisible_by": 512,
    "split_ngram_parts": 1,
    "seed": 1234,
    "eos_token_id": 2,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
}

_TINY_CACHE: dict = {}


def _checkpoint_ready() -> bool:
    index_path = os.path.join(MODEL_PATH, "quant_model_weights.safetensors.index.json")
    if not os.path.isfile(index_path):
        return False
    with open(index_path, "r", encoding="utf-8") as f:
        shards = sorted(set(json.load(f).get("weight_map", {}).values()))
    return bool(shards) and all(os.path.isfile(os.path.join(MODEL_PATH, shard)) for shard in shards)


def _require_checkpoint() -> None:
    if _checkpoint_ready():
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found or incomplete: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found or incomplete: {MODEL_PATH}") from None


def _require_two_gpus() -> None:
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        return
    try:
        import pytest

        pytest.skip("Qwen4 checkpoint smoke test needs two CUDA GPUs")
    except ImportError:
        raise RuntimeError("Qwen4 checkpoint smoke test needs two CUDA GPUs") from None


def _randomize_hf_model(model: torch.nn.Module, seed: int = 0) -> None:
    """Deterministically randomize every parameter (HF leaves norms/conv at 0)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
            else:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)


def _tiny_pair():
    """Build (HF reference model, tinyinfer model) with identical random weights."""
    if "pair" in _TINY_CACHE:
        return _TINY_CACHE["pair"]
    from transformers import Qwen4ExpForCausalLM as HFQwen4ForCausalLM
    from transformers import Qwen4ExpTextConfig

    torch.manual_seed(1234)
    hf_config = Qwen4ExpTextConfig(**TINY_RAW_CONFIG)
    hf_model = HFQwen4ForCausalLM(hf_config).eval()
    _randomize_hf_model(hf_model)
    config = Qwen4Config.from_dict({"text_config": TINY_RAW_CONFIG})
    model = Qwen4ForCausalLM(config, dtype=torch.float32, devices=["cpu"], quantized=False)
    model.load_float_state_dict(hf_model.state_dict())
    model.eval()
    _TINY_CACHE["pair"] = (hf_model, model)
    return hf_model, model


def test_qwen4_hash_parameters() -> None:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        _build_layer_multipliers,
    )

    for ple_index in range(3):
        expected = _build_layer_multipliers(248320, 3, ple_index, 1234).tolist()
        actual = build_layer_multipliers(248320, 3, ple_index, 1234)
        assert actual == expected, (ple_index, actual, expected)

    sizes, offsets, total = build_ngram_head_vocab(10_000_000, 16, 0)
    assert len(sizes) == len(offsets) == 16
    assert offsets[0] == 0 and total == sum(sizes)
    assert all(offset == sum(sizes[:index]) for index, offset in enumerate(offsets))
    assert all(size > 9_999_999 for size in sizes)
    assert sizes == sorted(sizes) and len(set(sizes)) == 16
    for size in sizes:
        for divisor in range(2, int(size**0.5) + 1):
            assert size % divisor != 0, f"{size} is not prime"
    assert total == 160_003_086
    # Padded to the 512-row multiple used by the checkpoint: 128 shards x 1,250,028 rows.
    padded = -(-total // 512) * 512
    assert padded == 160_003_584
    assert padded == 128 * 1_250_028


def test_qwen4_int4_repack_matches_reference() -> None:
    torch.manual_seed(0)
    num_experts, out_features, k = 3, 16, 64
    q = torch.randint(-8, 8, (num_experts, out_features, k), dtype=torch.int8)
    scales = torch.rand(num_experts, out_features) * 0.05

    # Encode into the checkpoint layout: int8 (E, N // 2, K) with the even output
    # channel in the low nibble and the odd channel in the high nibble (two's complement).
    nibbles = (q.view(torch.uint8) & 0x0F).reshape(num_experts, out_features // 2, 2, k)
    packed = (nibbles[:, :, 0, :] | (nibbles[:, :, 1, :] << 4)).view(torch.int8)

    qweight, awq_scales = repack_expert_int4_to_awq(packed, scales, torch.device("cpu"))
    assert qweight.shape == (num_experts, k, out_features // 8)
    assert qweight.dtype == torch.int32
    assert torch.equal(awq_scales, scales)

    # Reference AWQ dequant: q' = q + 8 stored in AWQ nibble order, zp = 8, per-channel scale.
    awq_bytes = qweight.unsqueeze(-1).expand(num_experts, k, out_features // 8, 8)
    shifts = torch.arange(8, dtype=torch.int32) * 4
    nibble = ((awq_bytes >> shifts) & 0xF).reshape(num_experts, k, out_features).to(torch.int32)
    # AWQ column c lives in nibble (c & 1) * 4 + (c >> 1) -> undo that permutation.
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    nibble = nibble.reshape(num_experts, k, out_features // 8, 8)[..., order].reshape(
        num_experts, k, out_features
    )
    scale_nk = scales.unsqueeze(-1)
    dequant = (nibble.transpose(1, 2) - 8).float() * scale_nk
    reference = q.float() * scale_nk
    assert torch.equal(dequant, reference)


def test_qwen4_tiny_parity_prefill_and_decode() -> None:
    hf_model, model = _tiny_pair()
    # Includes the eos token (2) to exercise PLE's eos-aware n-gram context.
    prompt = torch.tensor([5, 2, 17, 33, 2, 2, 9], dtype=torch.int64)
    with torch.no_grad():
        ref = hf_model(prompt.view(1, -1), use_cache=False).logits[0]
    logits = model.forward(prompt)
    assert logits.shape == ref.shape
    diff = (logits - ref).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(logits.reshape(-1), ref.reshape(-1), dim=0).item()
    assert diff < 2e-3, f"prefill max abs diff {diff}"
    assert cosine > 0.9999, f"prefill cosine {cosine}"

    # Cached decode parity against the HF reference.
    with torch.no_grad():
        out = hf_model(prompt.view(1, -1), use_cache=True)
        past = out.past_key_values
        state = model.new_state()
        model.forward(prompt, state)
        for token in (41, 7, 2, 200):
            step = torch.tensor([[token]], dtype=torch.int64)
            ref_step = hf_model(step, past_key_values=past, use_cache=True).logits[0, -1]
            our_step = model.forward(torch.tensor([token], dtype=torch.int64), state)[-1]
            step_diff = (our_step - ref_step).abs().max().item()
            assert step_diff < 2e-3, f"decode max abs diff {step_diff} at token {token}"
    assert state.seq_len == prompt.numel() + 4

    # Incremental decode must match a single full-sequence forward.
    full_ids = torch.cat([prompt, torch.tensor([41, 7, 2, 200], dtype=torch.int64)])
    with torch.no_grad():
        full_logits = model.forward(full_ids)[-4:]
        state2 = model.new_state()
        model.forward(prompt, state2)
        incremental = torch.stack(
            [model.forward(torch.tensor([token], dtype=torch.int64), state2)[-1] for token in (41, 7, 2, 200)]
        )
    assert (incremental - full_logits).abs().max().item() < 5e-3

    # generate() runs prefill + decode with greedy sampling.
    generated = model.generate(prompt, max_new_tokens=5, eos_token_ids=(2,))
    assert len(generated) <= 5


def test_qwen4_tiny_gqa_cached_decode_matches_prefill() -> None:
    raw = dict(TINY_RAW_CONFIG)
    raw["num_attention_heads"] = 4
    raw["num_key_value_heads"] = 2
    raw["layer_types"] = [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ]
    raw["ple_layer_ids"] = []
    config = Qwen4Config.from_dict({"text_config": raw})
    model = Qwen4ForCausalLM(config, dtype=torch.float32, devices=["cpu"], quantized=False)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
            else:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    model.eval()
    prompt = torch.tensor([5, 2, 17, 33, 2, 2, 9], dtype=torch.int64)
    tail = (41, 7, 2, 200)
    full_ids = torch.cat([prompt, torch.tensor(tail, dtype=torch.int64)])
    with torch.no_grad():
        full_logits = model.forward(full_ids)[-len(tail) :]
        state = model.new_state()
        model.forward(prompt, state)
        incremental = torch.stack(
            [model.forward(torch.tensor([token], dtype=torch.int64), state)[-1] for token in tail]
        )
    diff = (incremental - full_logits).abs().max().item()
    assert diff < 5e-3, f"cached decode max abs diff {diff}"


def test_qwen4_rejects_sequences_beyond_dense_limit() -> None:
    _, model = _tiny_pair()
    limit = model.config.max_dense_tokens
    assert limit == 11  # indexer_budget 8 // compress_ratio 4 -> 2 blocks * 4 + 3
    state = model.new_state()
    assert state.max_seq_len == limit
    model.forward(torch.zeros(limit, dtype=torch.int64), state)
    try:
        model.forward(torch.zeros(1, dtype=torch.int64), state)
    except ValueError as exc:
        assert "dense-attention limit" in str(exc)
    else:
        raise AssertionError("expected ValueError beyond the dense-attention limit")


def test_qwen4_cuda_graph_decode_matches_eager() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("CUDA decode graph test needs a GPU")
        except ImportError:
            return
    hf_model, _ = _tiny_pair()
    config = Qwen4Config.from_dict({"text_config": TINY_RAW_CONFIG})
    model = Qwen4ForCausalLM(config, dtype=torch.float32, devices=["cuda:0"], quantized=False).eval()
    model.load_float_state_dict(hf_model.state_dict())
    prompt = torch.tensor([5, 2, 17, 33, 9], dtype=torch.int64)

    eager_state = model.new_state()
    eager = model.generate(prompt, max_new_tokens=6, eos_token_ids=(), state=eager_state)
    graph_state = model.new_state()
    graph = model.generate(prompt, max_new_tokens=6, eos_token_ids=(), state=graph_state)
    assert graph == eager
    assert model._decode_graph is not None and model._decode_graph.state is graph_state
    assert graph_state.seq_len == eager_state.seq_len

    # Reusing the same state keeps the captured graph and stays consistent.
    again = model.generate(torch.tensor([graph[-1]], dtype=torch.int64), max_new_tokens=3, state=graph_state)
    eager_again = model.generate(
        torch.tensor([eager[-1]], dtype=torch.int64), max_new_tokens=3, state=eager_state
    )
    assert again == eager_again
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _fill_quantized_tiny(model: Qwen4ForCausalLM, device: torch.device, seed: int = 0) -> None:
    """Fill a tiny quantized Qwen4 model with deterministic synthetic weights."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, param in model.named_parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
        for name, buf in model.named_buffers():
            if buf is None:
                continue
            if name.endswith("weight_q"):
                buf.copy_(
                    torch.randint(-60, 60, buf.shape, generator=generator, dtype=torch.int8).to(buf.device)
                )
            elif name.endswith("weight_scale"):
                buf.copy_((torch.rand(buf.shape, generator=generator) * 0.02 + 0.005).to(buf.device))
        for layer in model.layers:
            if layer.ple is not None and layer.ple.ngram_table is None:
                ple = layer.ple
                ple.ngram_table = torch.nn.Parameter(
                    torch.randn(ple.padded_vocab, ple.head_dim, generator=generator)
                    .mul(0.05)
                    .to(device=ple.device, dtype=torch.bfloat16),
                    requires_grad=False,
                )
        quant_gen = torch.Generator().manual_seed(seed + 1000)

        def rand_nibbles(shape):
            out = torch.zeros(shape, dtype=torch.int32)
            for i in range(8):
                out |= torch.randint(0, 16, shape, generator=quant_gen, dtype=torch.int32) << (4 * i)
            return out

        fill_layers = list(model.layers)
        if getattr(model, "mtp", None) is not None:
            fill_layers.append(model.mtp.layer)
        for layer in fill_layers:
            ex = layer.mlp.experts
            e_count, k_dim, j_gu = ex.num_experts, ex.hidden, 2 * ex.intermediate // 8
            j_dn, k_dn = ex.hidden // 8, ex.intermediate
            gu_qw = rand_nibbles((e_count, k_dim, j_gu))
            gu_sc = torch.rand(e_count, 1, 2 * ex.intermediate, generator=quant_gen) * 0.05
            dn_qw = rand_nibbles((e_count, k_dn, j_dn))
            dn_sc = torch.rand(e_count, 1, ex.hidden, generator=quant_gen) * 0.05
            if ex.hybrid:
                ex.host_gate_up_qweight.copy_(gu_qw.transpose(1, 2).contiguous())
                ex.host_gate_up_scales.copy_(gu_sc.squeeze(1))
                ex.host_down_qweight.copy_(dn_qw.transpose(1, 2).contiguous())
                ex.host_down_scales.copy_(dn_sc.squeeze(1))
                hot = torch.arange(ex.gpu_slots)
                ex.gate_up_qweight.index_copy_(0, hot.to(device), gu_qw[hot].to(device))
                ex.gate_up_scales.index_copy_(0, hot.to(device), gu_sc[hot].to(device))
                ex.down_qweight.index_copy_(0, hot.to(device), dn_qw[hot].to(device))
                ex.down_scales.index_copy_(0, hot.to(device), dn_sc[hot].to(device))
            elif ex.cache:
                ex.host_gate_up_qweight.copy_(gu_qw)
                ex.host_gate_up_scales.copy_(gu_sc.squeeze(1))
                ex.host_down_qweight.copy_(dn_qw)
                ex.host_down_scales.copy_(dn_sc.squeeze(1))
                slots = ex.gpu_slots
                ex.gate_up_qweight[:slots].copy_(gu_qw[:slots].to(device))
                ex.gate_up_scales[:slots].copy_(gu_sc[:slots].to(device))
                ex.down_qweight[:slots].copy_(dn_qw[:slots].to(device))
                ex.down_scales[:slots].copy_(dn_sc[:slots].to(device))
            else:
                ex.gate_up_qweight.copy_(gu_qw.to(device))
                ex.gate_up_scales.copy_(gu_sc.to(device))
                ex.down_qweight.copy_(dn_qw.to(device))
                ex.down_scales.copy_(dn_sc.to(device))


def test_qwen4_hybrid_moe_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("hybrid MoE test needs a GPU")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    device = torch.device("cuda:0")
    config = Qwen4Config.from_dict({"text_config": TINY_RAW_CONFIG})
    normal = Model(config, dtype=torch.bfloat16, devices=[device], quantized=True).eval()
    hybrid = Model(config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=2).eval()
    allcpu = Model(config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=0).eval()
    _fill_quantized_tiny(normal, device, seed=0)
    _fill_quantized_tiny(hybrid, device, seed=0)
    _fill_quantized_tiny(allcpu, device, seed=0)
    assert hybrid.hybrid_moe and allcpu.hybrid_moe and not normal.hybrid_moe
    ex = hybrid.layers[0].mlp.experts
    assert ex.hybrid and ex.gpu_slots == 2 and ex.num_slots == 3
    assert ex.hot_ids == [0, 1] and ex.slot_of_id_cpu.tolist() == [0, 1, -1, -1]
    assert ex.slot_of_id.tolist() == [0, 1, 2, 2]

    prompt = torch.tensor([5, 2, 17, 33, 9], dtype=torch.int64)
    logits_n = normal.forward(prompt)
    logits_h = hybrid.forward(prompt)
    logits_c = allcpu.forward(prompt)
    # GPU W4A8 reference (atomic reduction order) vs hybrid: close but not bitwise.
    torch.testing.assert_close(logits_h.float(), logits_n.float(), rtol=5e-2, atol=5e-2)
    # Hybrid and all-CPU paths use the same deterministic kernels and reduction.
    assert torch.equal(logits_h, logits_c)

    # Cached decode steps match both references.
    sn, sh, sc = normal.new_state(), hybrid.new_state(), allcpu.new_state()
    normal.forward(prompt, sn)
    hybrid.forward(prompt, sh)
    allcpu.forward(prompt, sc)
    for token in (7, 11, 2, 3):
        step = torch.tensor([token], dtype=torch.int64)
        ln = normal.forward(step, sn)[-1]
        lh = hybrid.forward(step, sh)[-1]
        lc = allcpu.forward(step, sc)[-1]
        torch.testing.assert_close(lh.float(), ln.float(), rtol=5e-2, atol=5e-2)
        assert torch.equal(lh, lc)

    # Forced rebalancing twice with different targets must keep slot mapping and
    # weights consistent (guards against hot_ids ordering bugs).
    for preferred in ((2, 3), (0, 3), (1, 2)):
        for layer in hybrid.layers:
            layer_ex = layer.mlp.experts
            layer_ex.hit_counts.zero_()
            layer_ex.hit_counts[preferred[0]] = 100
            layer_ex.hit_counts[preferred[1]] = 90
        hybrid.rebalance_experts()
        for layer in hybrid.layers:
            layer_ex = layer.mlp.experts
            assert sorted(layer_ex.hot_ids) == sorted(preferred)
            for expert in range(layer_ex.num_experts):
                slot = int(layer_ex.slot_of_id_cpu[expert])
                if slot >= 0:
                    assert layer_ex.hot_ids[slot] == expert
                    assert int(layer_ex.slot_of_id[expert]) == slot
                    assert torch.equal(
                        layer_ex.gate_up_qweight[slot].cpu(),
                        layer_ex.host_gate_up_qweight[expert].t().contiguous(),
                    )
                    assert torch.equal(
                        layer_ex.down_qweight[slot].cpu(),
                        layer_ex.host_down_qweight[expert].t().contiguous(),
                    )
                    assert torch.equal(
                        layer_ex.gate_up_scales[slot, 0].cpu(),
                        layer_ex.host_gate_up_scales[expert],
                    )
                    assert torch.equal(
                        layer_ex.down_scales[slot, 0].cpu(),
                        layer_ex.host_down_scales[expert],
                    )
                else:
                    assert int(layer_ex.slot_of_id[expert]) == layer_ex.gpu_slots
        logits_h2 = hybrid.forward(prompt)
        assert torch.equal(logits_h2, allcpu.forward(prompt))

    # Greedy generation with the hybrid decode graph matches the all-CPU path.
    generated_h = hybrid.generate(prompt, max_new_tokens=5, eos_token_ids=())
    generated_c = allcpu.generate(prompt, max_new_tokens=5, eos_token_ids=())
    assert generated_h == generated_c

    # Validation: hybrid requires quantized weights and a single device.
    try:
        Model(config, dtype=torch.float32, devices=["cpu"], quantized=False, gpu_experts=1)
    except ValueError as exc:
        assert "quantized=True" in str(exc)
    else:
        raise AssertionError("expected hybrid MoE to require quantized=True")
    try:
        Model(
            config,
            dtype=torch.float32,
            devices=["cpu", "cpu"],
            quantized=True,
            gpu_experts=1,
        )
    except ValueError as exc:
        assert "single device" in str(exc)
    else:
        raise AssertionError("expected hybrid MoE to require a single device")
    full_gpu = Model(config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=4)
    assert not full_gpu.hybrid_moe

    del normal, hybrid, allcpu, full_gpu
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_expert_cache_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("expert cache test needs a GPU")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    device = torch.device("cuda:0")
    config = Qwen4Config.from_dict({"text_config": TINY_RAW_CONFIG})
    normal = Model(
        config, dtype=torch.bfloat16, devices=[device], quantized=True, dense_quantized=True
    ).eval()
    cached = Model(
        config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=2, expert_cache=True
    ).eval()
    _fill_quantized_tiny(normal, device, seed=0)
    _fill_quantized_tiny(cached, device, seed=0)
    assert cached.expert_cache_moe and not cached.hybrid_moe and not normal.expert_cache_moe
    ex = cached.layers[0].mlp.experts
    assert ex.cache and not ex.hybrid and ex.gpu_slots == 2 and ex.num_slots == 2
    assert ex.host_gate_up_qweight.is_pinned() and ex.host_down_scales.is_pinned()
    assert ex.cache_ctl.tolist() == [0, 2, 0, 0]

    prompt = torch.tensor([5, 2, 17, 33, 9], dtype=torch.int64)
    logits_n = normal.forward(prompt)
    logits_c = cached.forward(prompt)
    torch.testing.assert_close(logits_c.float(), logits_n.float(), rtol=3e-2, atol=3e-2)
    assert int(ex.cache_stats.sum()) > 0
    # Cache metadata stays consistent and every resident slot matches its host expert.
    for layer in cached.layers:
        layer_ex = layer.mlp.experts
        for slot in range(layer_ex.gpu_slots):
            expert = int(layer_ex.cache_slot_expert[slot])
            if expert < 0:
                continue
            assert int(layer_ex.cache_expert_slot[expert]) == slot
            assert torch.equal(
                layer_ex.gate_up_qweight[slot].cpu(), layer_ex.host_gate_up_qweight[expert]
            )
            assert torch.equal(
                layer_ex.gate_up_scales[slot, 0].cpu(), layer_ex.host_gate_up_scales[expert]
            )
            assert torch.equal(layer_ex.down_qweight[slot].cpu(), layer_ex.host_down_qweight[expert])
            assert torch.equal(
                layer_ex.down_scales[slot, 0].cpu(), layer_ex.host_down_scales[expert]
            )

    # Cached decode steps and graph generation match the full-GPU reference.
    sn, sc = normal.new_state(), cached.new_state()
    normal.forward(prompt, sn)
    cached.forward(prompt, sc)
    for token in (7, 11, 2, 3):
        step = torch.tensor([token], dtype=torch.int64)
        ln = normal.forward(step, sn)[-1]
        lc = cached.forward(step, sc)[-1]
        torch.testing.assert_close(lc.float(), ln.float(), rtol=3e-2, atol=3e-2)
    generated_n = normal.generate(prompt, max_new_tokens=5, eos_token_ids=())
    generated_c = cached.generate(prompt, max_new_tokens=5, eos_token_ids=())
    assert generated_c == generated_n

    # Validation: cache mode needs quantized weights, one device and enough slots.
    try:
        Model(config, dtype=torch.float32, devices=["cpu"], quantized=False, expert_cache=True)
    except ValueError as exc:
        assert "quantized=True" in str(exc)
    else:
        raise AssertionError("expected expert cache to require quantized=True")
    try:
        Model(config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=1, expert_cache=True)
    except ValueError as exc:
        assert "gpu_experts >= top_k" in str(exc)
    else:
        raise AssertionError("expected expert cache to require gpu_experts >= top_k")

    del normal, cached
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_expert_cache_chunked_prefill_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("expert cache chunked prefill test needs a GPU")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    device = torch.device("cuda:0")
    raw = dict(TINY_RAW_CONFIG)
    raw["num_experts"] = 6
    config = Qwen4Config.from_dict({"text_config": raw})
    normal = Model(
        config, dtype=torch.bfloat16, devices=[device], quantized=True, dense_quantized=True
    ).eval()
    cached = Model(
        config, dtype=torch.bfloat16, devices=[device], quantized=True, gpu_experts=4, expert_cache=True
    ).eval()
    _fill_quantized_tiny(normal, device, seed=0)
    _fill_quantized_tiny(cached, device, seed=0)
    ex = cached.layers[0].mlp.experts
    assert ex.cache and ex.gpu_slots == 4 and ex.num_slots == 4

    # top_k=2 with 4 slots -> chunk size 2; 7 prompt tokens exercise chunk > 1
    # plus a shorter final chunk.
    prompt = torch.tensor([5, 2, 17, 33, 9, 11, 7], dtype=torch.int64)
    logits_n = normal.forward(prompt)
    logits_c = cached.forward(prompt)
    torch.testing.assert_close(logits_c.float(), logits_n.float(), rtol=3e-2, atol=3e-2)
    assert int(ex.cache_stats[1]) > 0

    sn, sc = normal.new_state(), cached.new_state()
    normal.forward(prompt, sn)
    cached.forward(prompt, sc)
    for token in (3, 11, 2):
        step = torch.tensor([token], dtype=torch.int64)
        ln = normal.forward(step, sn)[-1]
        lc = cached.forward(step, sc)[-1]
        torch.testing.assert_close(lc.float(), ln.float(), rtol=3e-2, atol=3e-2)

    del normal, cached
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_mtp_speculative_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("MTP speculative test needs a GPU")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    device = torch.device("cuda:0")
    raw = dict(TINY_RAW_CONFIG)
    raw["mtp"] = {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
    raw["indexer_budget"] = 32
    config = Qwen4Config.from_dict({"text_config": raw})
    assert config.mtp_num_hidden_layers == 1
    model = Model(
        config,
        dtype=torch.bfloat16,
        devices=[device],
        quantized=True,
        dense_quantized=True,
        mtp=True,
    ).eval()
    _fill_quantized_tiny(model, device, seed=0)
    prompt = torch.tensor([5, 2, 17, 33, 9], dtype=torch.int64)

    plain_state = model.new_state()
    plain = model.generate(prompt, max_new_tokens=8, eos_token_ids=(), state=plain_state)
    spec_state = model.new_state()
    spec = model.generate(
        prompt, max_new_tokens=8, eos_token_ids=(), state=spec_state, mtp_steps=2
    )
    assert spec == plain
    # State consistency after a max-token stop (the last emitted token is not
    # yet consumed in both paths): feed it back and compare the next tokens.
    tail_plain = model.generate(
        torch.tensor([plain[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=plain_state,
    )
    tail_spec = model.generate(
        torch.tensor([spec[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=spec_state,
        mtp_steps=2,
    )
    assert tail_spec == tail_plain

    # EOS inside the accepted/verified span must stop exactly like plain decode.
    eos_id = spec[2]
    plain_eos_state = model.new_state()
    plain_eos = model.generate(
        prompt, max_new_tokens=8, eos_token_ids=(eos_id,), state=plain_eos_state
    )
    spec_eos_state = model.new_state()
    spec_eos = model.generate(
        prompt,
        max_new_tokens=8,
        eos_token_ids=(eos_id,),
        state=spec_eos_state,
        mtp_steps=2,
    )
    assert spec_eos == plain_eos == spec[:2]

    del model
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_mtp_accept_commit_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("MTP acceptance test needs a GPU")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    device = torch.device("cuda:0")
    raw = dict(TINY_RAW_CONFIG)
    raw["mtp"] = {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
    raw["indexer_budget"] = 32
    config = Qwen4Config.from_dict({"text_config": raw})
    model = Model(
        config,
        dtype=torch.bfloat16,
        devices=[device],
        quantized=True,
        dense_quantized=True,
        mtp=True,
    ).eval()
    _fill_quantized_tiny(model, device, seed=0)
    prompt = torch.tensor([5, 2, 17, 33, 9], dtype=torch.int64)
    prompt_len = int(prompt.numel())

    # True greedy tokens t0..t3 and plain states after processing prefixes.
    plain_state = model.new_state()
    logits, _ = model.forward(prompt, plain_state, return_hidden=True)
    tokens = [int(torch.argmax(logits[-1]))]
    for _ in range(3):
        logits, _ = model.forward(
            torch.tensor([tokens[-1]], dtype=torch.int64), plain_state, return_hidden=True
        )
        tokens.append(int(torch.argmax(logits[-1])))

    def run_verify(runner, ids: list[int]) -> tuple[list[list[int]], list[int]]:
        runner.ids_buf.copy_(torch.tensor(ids, dtype=torch.int64, device=device))
        for layer_id, buffer in runner.ple_buffers.items():
            ple = runner.model.layers[layer_id].ple
            hist = runner.state.layers[layer_id].ple.history
            full = torch.cat([hist, torch.tensor(ids, dtype=torch.int64)])
            contexts = torch.stack(
                [full[0 : runner.m], full[1 : runner.m + 1], full[2 : runner.m + 2]], dim=-1
            ).contiguous()
            buffer.copy_(ple._embedding(contexts))
        runner._snapshot()
        runner.pos_buf.copy_(runner._arange_m + prompt_len)
        runner.multi_seq_lens.copy_(runner._arange_m_i32 + (prompt_len + 1))
        runner.verify_graph.replay()
        pred = torch.argmax(runner.logits_buf, dim=-1).to(torch.int64)
        vals = torch.stack([pred, runner.ids_buf], dim=1).cpu().tolist()
        return vals, ids

    for keep, accepted in ((3, 2), (2, 1)):
        state = model.new_state()
        runner = model._get_spec_runner(state, 2)
        assert runner is not None
        assert runner.prefill(prompt.tolist()) == tokens[0]
        vals, ids_host = run_verify(runner, tokens[:3])
        assert [row[0] for row in vals] == tokens[1:4]
        assert all(vals[j][0] == vals[j + 1][1] for j in range(2))
        next_tok = tokens[3]
        runner._commit(
            prompt_len,
            keep,
            accepted,
            next_tok,
            ids_host,
            advance_mtp=keep == 3,
        )
        # Reference state after consuming ``keep`` verified tokens.
        ref_state = model.new_state()
        model.forward(prompt, ref_state, return_hidden=True)
        for tok in tokens[:keep]:
            model.forward(
                torch.tensor([tok], dtype=torch.int64), ref_state, return_hidden=True
            )
        assert state.seq_len == ref_state.seq_len == prompt_len + keep
        for layer_id, layer in enumerate(model.layers):
            e1 = ref_state.layers[layer_id]
            e2 = state.layers[layer_id]
            if e1.gdn is not None:
                assert torch.equal(e1.gdn.conv_state, e2.gdn.conv_state)
                assert torch.equal(e1.gdn.recurrent, e2.gdn.recurrent)
            if e1.ple is not None:
                assert torch.equal(e1.ple.conv_state, e2.ple.conv_state)
                assert torch.equal(e1.ple.history, e2.ple.history)
            if e1.attn is not None:
                n = state.seq_len
                assert torch.equal(e1.attn.k_cache[:, :, :n], e2.attn.k_cache[:, :, :n])
                assert torch.equal(e1.attn.v_cache[:, :, :n], e2.attn.v_cache[:, :, :n])
        probe = torch.tensor([next_tok], dtype=torch.int64)
        ref_logits, _ = model.forward(probe, ref_state, return_hidden=True)
        got_logits, _ = model.forward(probe, state, return_hidden=True)
        assert torch.equal(torch.argmax(ref_logits[-1]), torch.argmax(got_logits[-1]))
        assert torch.equal(ref_logits, got_logits)
        runner.close()
        del runner, state

    del model
    gc.collect()
    torch.cuda.empty_cache()


DFLASH2_TINY_RAW = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 128,
    "rope_theta": 10000.0,
    "sliding_window": 8,
    "use_sliding_window": True,
    "is_causal": True,
    "block_size": 4,
    "dflash_config": {
        "block_size": 4,
        "mask_token_id": 255,
        "target_layer_ids": [0, 2],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
        "output_multiplier": 1.0,
        "final_logit_softcapping": None,
    },
}


def _fill_dflash2(draft, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in draft.named_parameters():
            if name.endswith("base_kernel"):
                values = torch.randn(param.shape, generator=generator) * 0.05
                values[:, 0] = 1.0
                param.copy_(values.to(param.device))
            else:
                param.copy_(
                    (torch.randn(param.shape, generator=generator) * 0.05).to(param.device)
                )


def _make_tiny_dflash2_model(device: torch.device, expert_cache: bool = False):
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    raw = dict(TINY_RAW_CONFIG)
    raw["indexer_budget"] = 64
    config = Qwen4Config.from_dict({"text_config": raw})
    draft_config = DFlash2Config.from_dict(DFLASH2_TINY_RAW)
    model = Model(
        config,
        dtype=torch.bfloat16,
        devices=[device],
        quantized=True,
        dense_quantized=True,
        expert_cache=expert_cache,
        dflash2_config=draft_config,
    ).eval()
    _fill_quantized_tiny(model, device, seed=0)
    _fill_dflash2(model.dflash2, seed=7)
    return model


def test_qwen4_dflash2_host_embed_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("DFlash2 host-embed test needs a GPU")
        except ImportError:
            return
    device = torch.device("cuda:0")
    model = _make_tiny_dflash2_model(device, expert_cache=True)
    assert model.embed_on_host
    assert model.embed_tokens.device.type == "cpu"
    prompt = torch.tensor([5, 2, 17, 33, 9, 11, 4, 8, 6], dtype=torch.int64)
    plain_state = model.new_state()
    plain = model.generate(prompt, max_new_tokens=10, eos_token_ids=(), state=plain_state)
    spec_state = model.new_state()
    spec = model.generate(
        prompt, max_new_tokens=10, eos_token_ids=(), state=spec_state, dflash2=True
    )
    assert spec == plain
    del model
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_dflash2_speculative_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("DFlash2 speculative test needs a GPU")
        except ImportError:
            return
    device = torch.device("cuda:0")
    model = _make_tiny_dflash2_model(device)
    prompt = torch.tensor([5, 2, 17, 33, 9, 11, 4, 8, 6], dtype=torch.int64)
    prompt_list = prompt.tolist()
    plain_state = model.new_state()
    plain = model.generate(prompt, max_new_tokens=10, eos_token_ids=(), state=plain_state)

    # Draft forward smoke: shape, range and determinism.
    draft = model.dflash2
    draft_state = draft.new_state(plain_state.max_seq_len)
    logits = model.forward(prompt)
    tokens0 = draft.propose(
        draft_state, model.embed_tokens, model.lm_head, int(torch.argmax(logits[-1])), len(prompt_list)
    )
    tokens1 = draft.propose(
        draft_state, model.embed_tokens, model.lm_head, int(torch.argmax(logits[-1])), len(prompt_list)
    )
    assert tokens0.shape == (3,) and torch.equal(tokens0, tokens1)
    assert bool((tokens0 >= 0).all() and (tokens0 < model.config.vocab_size).all())

    # The tiny model has random draft weights, so proposals are usually wrong;
    # correctness still requires exact equality with plain greedy decoding.
    spec_state = model.new_state()
    spec = model.generate(
        prompt, max_new_tokens=10, eos_token_ids=(), state=spec_state, dflash2=True
    )
    assert spec == plain
    tail_plain = model.generate(
        torch.tensor([plain[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=plain_state,
    )
    tail_spec = model.generate(
        torch.tensor([spec[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=spec_state,
        dflash2=True,
    )
    assert tail_spec == tail_plain

    # EOS inside the verified span stops exactly like plain decode.
    eos_id = spec[2]
    plain_eos_state = model.new_state()
    plain_eos = model.generate(
        prompt, max_new_tokens=10, eos_token_ids=(eos_id,), state=plain_eos_state
    )
    spec_eos_state = model.new_state()
    spec_eos = model.generate(
        prompt,
        max_new_tokens=10,
        eos_token_ids=(eos_id,),
        state=spec_eos_state,
        dflash2=True,
    )
    assert spec_eos == plain_eos == spec[:2]

    # W8A8 draft linears must keep the speculative invariant.
    converted = draft.convert_to_w8a8()
    assert converted > 0
    model._spec_runner = None
    w8_state = model.new_state()
    w8 = model.generate(
        prompt, max_new_tokens=10, eos_token_ids=(), state=w8_state, dflash2=True
    )
    assert w8 == plain

    del model
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_dflash2_multidevice_tiny() -> None:
    if not (torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        try:
            import pytest

            pytest.skip("multi-device DFlash2 test needs two GPUs")
        except ImportError:
            return
    from tinyinfer.models.qwen4 import Qwen4ForCausalLM as Model

    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    raw = dict(TINY_RAW_CONFIG)
    raw["indexer_budget"] = 64
    config = Qwen4Config.from_dict({"text_config": raw})
    draft_config = DFlash2Config.from_dict(DFLASH2_TINY_RAW)
    model = Model(
        config,
        dtype=torch.bfloat16,
        devices=devices,
        quantized=True,
        dense_quantized=True,
        dflash2_config=draft_config,
    ).eval()
    _fill_quantized_tiny(model, devices[0], seed=0)
    _fill_dflash2(model.dflash2, seed=7)
    layer_devices = {layer.device for layer in model.layers}
    assert layer_devices == set(devices)
    prompt = torch.tensor([5, 2, 17, 33, 9, 11, 4, 8, 6], dtype=torch.int64)
    plain_state = model.new_state()
    plain = model.generate(prompt, max_new_tokens=10, eos_token_ids=(), state=plain_state)
    spec_state = model.new_state()
    spec = model.generate(
        prompt, max_new_tokens=10, eos_token_ids=(), state=spec_state, dflash2=True
    )
    assert spec == plain
    runner = model._spec_runner
    assert runner is not None and len(runner.devices) == 2
    assert runner.draft_device == devices[-1]
    # Continue from the speculative state: tail tokens must match plain decode.
    tail_plain = model.generate(
        torch.tensor([plain[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=plain_state,
    )
    tail_spec = model.generate(
        torch.tensor([spec[-1]], dtype=torch.int64),
        max_new_tokens=3,
        eos_token_ids=(),
        state=spec_state,
        dflash2=True,
    )
    assert tail_spec == tail_plain
    runner.close()
    del model
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_dflash2_accept_commit_tiny() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("DFlash2 acceptance test needs a GPU")
        except ImportError:
            return
    device = torch.device("cuda:0")
    model = _make_tiny_dflash2_model(device)
    prompt = torch.tensor([5, 2, 17, 33, 9, 11, 4], dtype=torch.int64)
    prompt_list = prompt.tolist()
    prompt_len = len(prompt_list)

    # True greedy tokens and the taps they were produced from.
    plain_state = model.new_state()
    logits = model.forward(prompt, plain_state)
    tokens = [int(torch.argmax(logits[-1]))]
    for _ in range(4):
        logits = model.forward(
            torch.tensor([tokens[-1]], dtype=torch.int64), plain_state
        )
        tokens.append(int(torch.argmax(logits[-1])))

    def run_verify(runner, ids: list[int]) -> list[list[int]]:
        runner.ids_buf.copy_(torch.tensor(ids, dtype=torch.int64, device=device))
        for layer_id, buffer in runner.ple_buffers.items():
            ple = runner.model.layers[layer_id].ple
            hist = runner.state.layers[layer_id].ple.history
            full = torch.cat([hist, torch.tensor(ids, dtype=torch.int64)])
            contexts = torch.stack(
                [full[0 : runner.m], full[1 : runner.m + 1], full[2 : runner.m + 2]], dim=-1
            ).contiguous()
            buffer.copy_(ple._embedding(contexts))
        runner._snapshot()
        runner.pos_buf.copy_(runner._arange_m + prompt_len)
        runner.multi_seq_lens.copy_(runner._arange_m_i32 + (prompt_len + 1))
        runner.verify_graph.replay()
        pred = torch.argmax(runner.logits_buf, dim=-1).to(torch.int64)
        return torch.stack([pred, runner.ids_buf], dim=1).cpu().tolist()

    # Force full/partial acceptance by patching the captured draft block.
    original_forward_block = model.dflash2.forward_block
    tokens_t = torch.tensor(tokens, dtype=torch.int64, device=device)

    def make_forward_block(partial: bool):
        def patched(state, embed, lm_head, block_ids, prefix_t, num_draft_tokens=None):
            offset = prefix_t.reshape(1) - prompt_len
            idx = torch.clamp(
                offset + torch.arange(1, 4, dtype=torch.int64, device=device),
                0,
                len(tokens) - 1,
            )
            out = torch.index_select(tokens_t, 0, idx)
            if partial:
                out = torch.cat(
                    [out[:2], torch.ones(1, dtype=torch.int64, device=device)]
                )
            return out

        return patched

    ref_state = model.new_state()
    ref = model.generate(prompt, max_new_tokens=6, eos_token_ids=(), state=ref_state)
    for partial in (False, True):
        model.dflash2.forward_block = make_forward_block(partial)
        if model._spec_runner is not None:
            model._spec_runner.close()
        model._spec_runner = None
        state = model.new_state()
        spec = model.generate(
            prompt, max_new_tokens=6, eos_token_ids=(), state=state, dflash2=True
        )
        assert spec == ref
        stats = model._spec_runner.stats
        assert stats["rounds"] >= 1
        assert stats["accepted"] >= (2 if partial else 3)
    model.dflash2.forward_block = original_forward_block
    if model._spec_runner is not None:
        model._spec_runner.close()
    model._spec_runner = None

    # Verify graph taps + commit_taps must reconstruct the draft KV cache that a
    # plain forward would produce for the same committed tokens.
    for keep, accepted in ((1, 0), (3, 2), (4, 3)):
        state = model.new_state()
        runner = model._get_spec_runner(state, 0, dflash2=True)
        assert runner is not None
        assert runner.prefill(prompt_list) == tokens[0]
        ids = [tokens[0]] + tokens[1:4]
        ids = ids[: runner.m]
        vals = run_verify(runner, ids)
        assert [row[0] for row in vals][: len(tokens) - 1] == tokens[1:]
        runner._commit(prompt_len, keep, accepted, tokens[keep], ids, advance_mtp=True)

        # Reference main state and draft KV cache after consuming prompt + keep tokens.
        ref_state = model.new_state()
        ref_taps = torch.empty(
            prompt_len + keep, runner.tap_cols, dtype=torch.bfloat16, device=device
        )
        model.forward(prompt, ref_state, tap_out=ref_taps[:prompt_len])
        for i in range(keep):
            tok = torch.tensor([ids[i]], dtype=torch.int64)
            model.forward(tok, ref_state, tap_out=ref_taps[prompt_len + i : prompt_len + i + 1])
        ref_draft_state = model.dflash2.new_state(state.max_seq_len)
        model.dflash2.commit_taps(ref_draft_state, ref_taps, 0)
        assert state.seq_len == ref_state.seq_len == prompt_len + keep
        for layer_id in range(len(model.layers)):
            e1 = ref_state.layers[layer_id]
            e2 = state.layers[layer_id]
            if e1.gdn is not None:
                assert torch.equal(e1.gdn.conv_state, e2.gdn.conv_state)
                assert torch.equal(e1.gdn.recurrent, e2.gdn.recurrent)
            if e1.ple is not None:
                assert torch.equal(e1.ple.conv_state, e2.ple.conv_state)
                assert torch.equal(e1.ple.history, e2.ple.history)
            if e1.attn is not None:
                n = state.seq_len
                assert torch.equal(e1.attn.k_cache[:, :, :n], e2.attn.k_cache[:, :, :n])
                assert torch.equal(e1.attn.v_cache[:, :, :n], e2.attn.v_cache[:, :, :n])
        assert runner.draft_state.length == ref_draft_state.length == prompt_len + keep
        assert torch.equal(
            runner.draft_state.k_cache[:, : prompt_len + keep],
            ref_draft_state.k_cache[:, : prompt_len + keep],
        )
        assert torch.equal(
            runner.draft_state.v_cache[:, : prompt_len + keep],
            ref_draft_state.v_cache[:, : prompt_len + keep],
        )
        probe = torch.tensor([tokens[keep]], dtype=torch.int64)
        assert torch.equal(model.forward(probe, ref_state), model.forward(probe, state))
        runner.close()
        del runner, state

    del model
    gc.collect()
    torch.cuda.empty_cache()


def test_qwen4_checkpoint_smoke() -> None:
    _require_checkpoint()
    _require_two_gpus()
    from transformers import AutoTokenizer

    config = Qwen4Config.from_pretrained(MODEL_PATH)
    assert config.max_dense_tokens == 2051
    devices = ["cuda:0", "cuda:1"]
    torch.cuda.empty_cache()
    model = Qwen4ForCausalLM(config, dtype=torch.bfloat16, devices=devices, quantized=True)
    layer_devices = {layer.device for layer in model.layers}
    assert layer_devices == {torch.device("cuda:0"), torch.device("cuda:1")}
    load_qwen4_checkpoint(model, MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, subfolder="tokenizer-compat")
    prompt_ids = tokenizer.encode("The capital of France is", add_special_tokens=False)
    state = model.new_state()
    logits = model.forward(torch.tensor(prompt_ids, dtype=torch.int64), state, logits_to_keep=1)
    assert logits.shape == (1, config.vocab_size)
    assert torch.isfinite(logits).all()
    gen_state = model.new_state()
    generated = model.generate(
        prompt_ids, max_new_tokens=8, eos_token_ids=(248046, 248044), temperature=0.0, state=gen_state
    )
    text = tokenizer.decode(generated)
    assert len(generated) >= 1
    assert "Paris" in text, f"unexpected greedy continuation: {text!r}"
    del model, state, gen_state
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    test_qwen4_hash_parameters()
    test_qwen4_int4_repack_matches_reference()
    test_qwen4_tiny_parity_prefill_and_decode()
    test_qwen4_rejects_sequences_beyond_dense_limit()
    test_qwen4_cuda_graph_decode_matches_eager()
    if torch.cuda.is_available():
        test_qwen4_hybrid_moe_tiny()
        test_qwen4_expert_cache_tiny()
        test_qwen4_expert_cache_chunked_prefill_tiny()
        test_qwen4_mtp_speculative_tiny()
        test_qwen4_mtp_accept_commit_tiny()
    if _checkpoint_ready() and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        test_qwen4_checkpoint_smoke()
    else:
        print(f"skipping checkpoint smoke test (checkpoint or 2 GPUs missing): {MODEL_PATH}")
    print("qwen4 OK")


if __name__ == "__main__":
    main()
