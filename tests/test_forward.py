"""M1 verification: prefill/decode forward vs HuggingFace Qwen3.5 reference.

Run directly::

    python tests/test_forward.py

or with pytest::

    pytest tests/test_forward.py -q
"""
from __future__ import annotations

import gc
import os
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.config import ModelConfig
from tinyinfer.executor.model_runner import ModelRunner
from tinyinfer.models.registry import load_model

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}") from None


def _tiny_hf_config():
    from transformers.models.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )

    text = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attn_output_gate=True,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "rope_type": "default",
        },
    )
    vision = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        in_channels=3,
    )
    return Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)


def _hf_greedy(model, input_ids: torch.Tensor, num_new_tokens: int):
    """Greedy decode with HF incremental cache; returns CPU float32 logits and token ids."""
    ref_logits: list[torch.Tensor] = []
    ref_tokens: list[int] = []
    out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    logits = out.logits[:, -1, :].float().cpu()
    ref_logits.append(logits[0])
    token = logits.argmax(dim=-1, keepdim=True)
    ref_tokens.append(int(token.item()))
    for _ in range(num_new_tokens - 1):
        out = model(
            input_ids=token.to(input_ids.device),
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :].float().cpu()
        ref_logits.append(logits[0])
        token = logits.argmax(dim=-1, keepdim=True)
        ref_tokens.append(int(token.item()))
    return ref_logits, ref_tokens


def _tinyinfer_greedy(runner: ModelRunner, prompt_ids: torch.Tensor, num_new_tokens: int):
    test_logits: list[torch.Tensor] = []
    test_tokens: list[int] = []
    logits = runner.prefill(prompt_ids).float().cpu()
    test_logits.append(logits[0])
    token = logits.argmax(dim=-1)
    test_tokens.append(int(token.item()))
    for _ in range(num_new_tokens - 1):
        logits = runner.decode(token).float().cpu()
        test_logits.append(logits[0])
        token = logits.argmax(dim=-1)
        test_tokens.append(int(token.item()))
    return test_logits, test_tokens


def _compare_logits(
    ref_logits: list[torch.Tensor],
    test_logits: list[torch.Tensor],
    ref_tokens: list[int],
    test_tokens: list[int],
    *,
    max_diff_limit: float,
    cos_limit: float,
) -> tuple[float, float, list[int]]:
    assert len(ref_logits) == len(test_logits)
    worst_diff = 0.0
    worst_cos = 1.0
    for step, (ref, test) in enumerate(zip(ref_logits, test_logits)):
        ref_f, test_f = ref.float(), test.float()
        max_diff = (ref_f - test_f).abs().max().item()
        cos = F.cosine_similarity(ref_f.unsqueeze(0), test_f.unsqueeze(0)).item()
        worst_diff = max(worst_diff, max_diff)
        worst_cos = min(worst_cos, cos)
        assert max_diff <= max_diff_limit, (
            f"step {step}: logits max diff {max_diff:.5f} > {max_diff_limit}"
        )
        assert cos >= cos_limit, f"step {step}: cosine {cos:.6f} < {cos_limit}"
    mismatches = [
        step for step, (ref, test) in enumerate(zip(ref_tokens, test_tokens)) if ref != test
    ]
    return worst_diff, worst_cos, mismatches


def test_forward_matches_hf_synthetic() -> None:
    """Full forward (GDN + paged attention + decode loop) vs HF on a tiny model."""
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    hf_model = Qwen3_5ForConditionalGeneration(_tiny_hf_config()).eval()
    prompt = torch.tensor([[1, 5, 9, 3, 7, 2, 11, 4, 8, 6]], dtype=torch.long)
    num_new = 8
    with torch.no_grad():
        ref_logits, ref_tokens = _hf_greedy(hf_model, prompt, num_new)
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        model.eval()
        runner = ModelRunner(model, config, max_seq_len=64, block_size=4, num_slots=1)
        test_logits, test_tokens = _tinyinfer_greedy(runner, prompt[0], num_new)
        worst_diff, worst_cos, mismatches = _compare_logits(
            ref_logits, test_logits, ref_tokens, test_tokens,
            max_diff_limit=2e-3, cos_limit=0.9999,
        )
        assert mismatches == [], f"greedy token mismatch at steps {mismatches}"
    print(
        f"synthetic forward ok: {num_new} steps, worst logit diff {worst_diff:.2e}, "
        f"min cosine {worst_cos:.7f}, tokens={test_tokens}"
    )


def test_forward_matches_hf_real() -> None:
    """Qwen3.5-4B prefill + 31 decode steps vs HF greedy reference."""
    _require_checkpoint()
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    num_new = 32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids
    print(f"prompt tokens: {prompt.shape[1]}: {prompt[0].tolist()}")

    t0 = time.perf_counter()
    try:
        hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH, dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
    except TypeError:
        hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
    hf_model.eval()
    with torch.no_grad():
        ref_logits, ref_tokens = _hf_greedy(hf_model, prompt.to(device), num_new)
    print(f"HF reference done in {time.perf_counter() - t0:.1f}s: {ref_tokens}")
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    config = ModelConfig.from_pretrained(MODEL_PATH)
    t1 = time.perf_counter()
    model = load_model(MODEL_PATH, device=device, dtype=dtype)
    model.eval()
    runner = ModelRunner(model, config, max_seq_len=1024, block_size=16, num_slots=1)
    test_logits, test_tokens = _tinyinfer_greedy(runner, prompt[0].to(device), num_new)
    print(f"tinyinfer done in {time.perf_counter() - t1:.1f}s: {test_tokens}")
    worst_diff, worst_cos, mismatches = _compare_logits(
        ref_logits,
        test_logits,
        ref_tokens,
        test_tokens,
        max_diff_limit=1.0,
        cos_limit=0.999,
    )
    assert mismatches == [], f"greedy token mismatch at steps {mismatches}"
    print(
        f"real forward ok: {num_new} steps, worst logit diff {worst_diff:.3f}, "
        f"min cosine {worst_cos:.6f}"
    )
    print("generated:", tokenizer.decode(test_tokens))


def main() -> int:
    test_forward_matches_hf_synthetic()
    if not os.path.isdir(MODEL_PATH):
        print(f"checkpoint not found: {MODEL_PATH}")
        return 1
    test_forward_matches_hf_real()
    print("M1 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
