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
    generated = model.generate(
        prompt_ids, max_new_tokens=8, eos_token_ids=(248046, 248044), temperature=0.0, state=state
    )
    text = tokenizer.decode(generated)
    assert len(generated) >= 1
    assert "Paris" in text, f"unexpected greedy continuation: {text!r}"
    del model, state
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    test_qwen4_hash_parameters()
    test_qwen4_int4_repack_matches_reference()
    test_qwen4_tiny_parity_prefill_and_decode()
    test_qwen4_rejects_sequences_beyond_dense_limit()
    test_qwen4_cuda_graph_decode_matches_eager()
    if _checkpoint_ready() and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        test_qwen4_checkpoint_smoke()
    else:
        print(f"skipping checkpoint smoke test (checkpoint or 2 GPUs missing): {MODEL_PATH}")
    print("qwen4 OK")


if __name__ == "__main__":
    main()
