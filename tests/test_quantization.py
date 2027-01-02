"""W8A8 int8 quantization tests: layer structure, fused MLP path and accuracy.

Run directly::

    python tests/test_quantization.py

or with pytest::

    pytest tests/test_quantization.py -q

The real-checkpoint test is skipped when ``TINYINFER_MODEL_PATH`` does not exist.
"""
from __future__ import annotations

import gc
import os
import sys
import tempfile
import time

import tinyops
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from helpers import make_tiny_hf_model

from tinyinfer.config import ModelConfig
from tinyinfer.executor.model_runner import ModelRunner
from tinyinfer.layers.linear import LinearBase
from tinyinfer.layers.linear_attn import Qwen3_5GatedDeltaNet
from tinyinfer.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MLP
from tinyinfer.models.registry import detect_checkpoint_quantization, load_model
from tinyinfer.utils.weights import iter_safetensors

MODEL_PATH = os.environ.get("TINYINFER_MODEL_PATH", r"D:\models\Qwen3.5-4B")
MODEL_PATH_W8A8 = os.environ.get("TINYINFER_W8A8_MODEL_PATH", r"D:\models\Qwen3.5-4B-W8A8")
MODEL_PATH_FP8 = os.environ.get("TINYINFER_FP8_MODEL_PATH", r"D:\models\Qwen3.5-4B-FP8-dynamic")


def _require_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH):
        return
    try:
        import pytest

        pytest.skip(f"checkpoint not found: {MODEL_PATH}")
    except ImportError:
        raise RuntimeError(f"checkpoint not found: {MODEL_PATH}") from None


def _require_w8a8_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH_W8A8):
        return
    try:
        import pytest

        pytest.skip(f"w8a8 checkpoint not found: {MODEL_PATH_W8A8}")
    except ImportError:
        raise RuntimeError(f"w8a8 checkpoint not found: {MODEL_PATH_W8A8}") from None


def _require_fp8_checkpoint() -> None:
    if os.path.isdir(MODEL_PATH_FP8):
        return
    try:
        import pytest

        pytest.skip(f"fp8 checkpoint not found: {MODEL_PATH_FP8}")
    except ImportError:
        raise RuntimeError(f"fp8 checkpoint not found: {MODEL_PATH_FP8}") from None


def _model_bytes(model: torch.nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return total


def _greedy(runner: ModelRunner, prompt: torch.Tensor, num_new: int):
    logits = runner.prefill(prompt).float().cpu()
    ref_logits = [logits[0]]
    token = logits[0].argmax()
    tokens = [int(token)]
    for _ in range(num_new - 1):
        logits = runner.decode(token.to(prompt.device)).float().cpu()
        ref_logits.append(logits[0])
        token = logits[0].argmax()
        tokens.append(int(token))
    return ref_logits, tokens


def _compare(ref_logits, test_logits, ref_tokens, test_tokens, *, max_diff_limit: float, cos_limit: float):
    worst_diff = 0.0
    worst_cos = 1.0
    for ref, test in zip(ref_logits, test_logits, strict=True):
        diff = (ref - test).abs().max().item()
        cos = F.cosine_similarity(ref.unsqueeze(0), test.unsqueeze(0)).item()
        worst_diff = max(worst_diff, diff)
        worst_cos = min(worst_cos, cos)
    assert worst_diff <= max_diff_limit, f"logits max diff {worst_diff:.4f} > {max_diff_limit}"
    assert worst_cos >= cos_limit, f"logits cosine {worst_cos:.6f} < {cos_limit}"
    mismatches = [i for i, (a, b) in enumerate(zip(ref_tokens, test_tokens, strict=True)) if a != b]
    return worst_diff, worst_cos, mismatches


def test_w8a8_rejects_unknown_quantization() -> None:
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
        try:
            Qwen3_5ForCausalLM(config, dtype=torch.float32, quantization="int4")
        except ValueError as exc:
            assert "int4" in str(exc)
        else:
            raise AssertionError("unknown quantization should raise")


def test_w8a8_mlp_fused_matches_unfused() -> None:
    torch.manual_seed(0)
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
    mlp = Qwen3_5MLP(config, torch.float32, torch.device("cpu"), quantization="w8a8")
    with torch.no_grad():
        for param in mlp.parameters():
            param.normal_(0.0, 0.1)
        mlp.gate_up_proj.quantize_weights()
        mlp.down_proj.quantize_weights()
    assert mlp.gate_up_proj.is_quantized and mlp.down_proj.is_quantized
    assert mlp.gate_up_proj.weight is None and mlp.down_proj.weight is None

    x = torch.randn(5, config.hidden_size)
    with torch.no_grad():
        fused = mlp(x)
        x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
        gate_up = tinyops.linear_w8a8(
            x_q,
            x_scale,
            mlp.gate_up_proj.weight_q,
            mlp.gate_up_proj.weight_scale,
            None,
            out_dtype=torch.float32,
        )
        activated = tinyops.gated_activation(gate_up, "silu")
        act_q, act_scale = tinyops.quantize_per_token(activated.contiguous())
        unfused = mlp.down_proj.forward_quantized(act_q, act_scale, out_dtype=torch.float32)
    assert fused.shape == unfused.shape == (5, config.hidden_size)
    torch.testing.assert_close(fused, unfused, atol=1e-4, rtol=1e-4)


def test_w8a8_gdn_merged_projection_matches_unfused() -> None:
    torch.manual_seed(0)
    hf_model = make_tiny_hf_model()
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)
    gdn = Qwen3_5GatedDeltaNet(
        config, 0, torch.float32, torch.device("cpu"), quantization="w8a8"
    )
    with torch.no_grad():
        for param in gdn.parameters():
            param.normal_(0.0, 0.1)
        gdn.in_proj_qkvz.quantize_weights()
        gdn.in_proj_ba.quantize_weights()
    qkvz_w, qkvz_s = gdn.in_proj_qkvz.weight_q.clone(), gdn.in_proj_qkvz.weight_scale.clone()
    ba_w, ba_s = gdn.in_proj_ba.weight_q.clone(), gdn.in_proj_ba.weight_scale.clone()

    x = torch.randn(5, config.hidden_size)
    with torch.no_grad():
        gdn._merge_quantized_proj()
        x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
        merged = tinyops.linear_w8a8(
            x_q,
            x_scale,
            gdn._merged_weight_q,
            gdn._merged_weight_scale,
            None,
            out_dtype=torch.float32,
        )
        qkvz_ref = tinyops.linear_w8a8(
            x_q, x_scale, qkvz_w, qkvz_s, None, out_dtype=torch.float32
        )
        ba_ref = tinyops.linear_w8a8(x_q, x_scale, ba_w, ba_s, None, out_dtype=torch.float32)
    rows = gdn._qkvz_rows
    torch.testing.assert_close(merged[:, :rows], qkvz_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(merged[:, rows:], ba_ref, atol=1e-5, rtol=1e-5)
    # The per-module buffers stay valid views onto the merged weight.
    assert torch.equal(gdn.in_proj_qkvz.weight_q, qkvz_w)
    assert torch.equal(gdn.in_proj_ba.weight_q, ba_w)


def _is_linear_weight(name: str, tensor: torch.Tensor) -> bool:
    return (
        ".layers." in name
        and name.endswith(".weight")
        and tensor.ndim == 2
        and ".visual." not in name
    )


def _write_w8a8_checkpoint(
    src_dir: str, dst_dir: str, skip_quantize: tuple[str, ...] = ()
) -> None:
    """Write a compressed-tensors style W8A8 copy of a tiny bf16 HF checkpoint."""
    import json
    import shutil

    from safetensors.torch import load_file, save_file

    os.makedirs(dst_dir, exist_ok=True)
    state = load_file(os.path.join(src_dir, "model.safetensors"))
    out = {}
    for name, tensor in state.items():
        if not _is_linear_weight(name, tensor) or any(key in name for key in skip_quantize):
            out[name] = tensor
            continue
        weight_q, weight_scale = tinyops.quantize_per_channel(tensor.float().contiguous())
        out[name] = weight_q
        out[name[: -len(".weight")] + ".weight_scale"] = weight_scale.reshape(-1, 1)
    save_file(out, os.path.join(dst_dir, "model.safetensors"))
    with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "format": "int-quantized",
                "input_activations": {
                    "dynamic": True,
                    "num_bits": 8,
                    "strategy": "token",
                    "symmetric": True,
                    "type": "int",
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "dynamic": False,
                    "num_bits": 8,
                    "observer": "memoryless_minmax",
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "int",
                },
            }
        },
        "format": "int-quantized",
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
    }
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    for extra in ("generation_config.json",):
        if os.path.isfile(os.path.join(src_dir, extra)):
            shutil.copy(os.path.join(src_dir, extra), os.path.join(dst_dir, extra))


def test_w8a8_load_prequantized_checkpoint() -> None:
    hf_model = make_tiny_hf_model(seed=1)
    prompt = torch.tensor([1, 5, 9, 3, 7, 2, 11, 4], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmp:
        bf16_dir = os.path.join(tmp, "bf16")
        q_dir = os.path.join(tmp, "w8a8")
        hf_model.save_pretrained(bf16_dir)
        _write_w8a8_checkpoint(bf16_dir, q_dir)
        config = ModelConfig.from_pretrained(bf16_dir)
        assert detect_checkpoint_quantization(bf16_dir) is None
        assert detect_checkpoint_quantization(q_dir) == "w8a8"

        # int8 checkpoint cannot be loaded into a float model
        raw = Qwen3_5ForCausalLM(config, dtype=torch.float32)
        weights = iter_safetensors(q_dir)
        try:
            raw.load_weights(weights)
        except RuntimeError as exc:
            assert "quantization='w8a8'" in str(exc)
        else:
            raise AssertionError("int8 checkpoint requires quantization='w8a8'")
        finally:
            weights.close()
            del raw
            gc.collect()

        ref = load_model(bf16_dir, device=torch.device("cpu"), dtype=torch.float32, quantization="w8a8")
        pre = load_model(q_dir, device=torch.device("cpu"), dtype=torch.float32)
        ref.eval()
        pre.eval()
        ref_linears = [m for m in ref.modules() if isinstance(m, LinearBase)]
        pre_linears = [m for m in pre.modules() if isinstance(m, LinearBase)]
        assert len(ref_linears) == len(pre_linears) == 10
        for expected, loaded in zip(ref_linears, pre_linears, strict=True):
            assert loaded.is_quantized and loaded.weight is None
            assert loaded.weight_q.dtype == torch.int8
            assert loaded.weight_scale.dtype == torch.float32
            assert torch.equal(expected.weight_q, loaded.weight_q)
            torch.testing.assert_close(expected.weight_scale, loaded.weight_scale)
        assert pre.embed_tokens.weight.dtype == torch.float32

        ref_runner = ModelRunner(ref, config, max_seq_len=64, block_size=4, num_slots=1)
        pre_runner = ModelRunner(pre, config, max_seq_len=64, block_size=4, num_slots=1)
        ref_logits, _ = _greedy(ref_runner, prompt, 4)
        pre_logits, _ = _greedy(pre_runner, prompt, 4)
        for a, b in zip(ref_logits, pre_logits, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def _write_fp8_checkpoint(
    src_dir: str, dst_dir: str, skip_quantize: tuple[str, ...] = ()
) -> None:
    """Write a compressed-tensors style FP8 copy of a tiny bf16 HF checkpoint."""
    import json
    import shutil

    from safetensors.torch import load_file, save_file

    os.makedirs(dst_dir, exist_ok=True)
    state = load_file(os.path.join(src_dir, "model.safetensors"))
    out = {}
    for name, tensor in state.items():
        if not _is_linear_weight(name, tensor) or any(key in name for key in skip_quantize):
            out[name] = tensor
            continue
        weight = tensor.float().contiguous()
        weight_q, weight_scale = tinyops.per_token_group_quant_fp8(
            weight, group_size=weight.shape[1]
        )
        out[name] = weight_q
        out[name[: -len(".weight")] + ".weight_scale"] = weight_scale.reshape(-1, 1)
    save_file(out, os.path.join(dst_dir, "model.safetensors"))
    with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "input_activations": {
                    "dynamic": True,
                    "num_bits": 8,
                    "strategy": "token",
                    "symmetric": True,
                    "type": "float",
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "dynamic": False,
                    "num_bits": 8,
                    "observer": "memoryless_minmax",
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "float",
                },
            }
        },
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
    }
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    for extra in ("generation_config.json",):
        if os.path.isfile(os.path.join(src_dir, extra)):
            shutil.copy(os.path.join(src_dir, extra), os.path.join(dst_dir, extra))


def test_fp8_load_prequantized_checkpoint() -> None:
    hf_model = make_tiny_hf_model(seed=1)
    prompt = torch.tensor([1, 5, 9, 3, 7, 2, 11, 4], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmp:
        bf16_dir = os.path.join(tmp, "bf16")
        fp8_dir = os.path.join(tmp, "fp8")
        hf_model.save_pretrained(bf16_dir)
        _write_fp8_checkpoint(bf16_dir, fp8_dir)
        config = ModelConfig.from_pretrained(bf16_dir)
        assert detect_checkpoint_quantization(fp8_dir) == "fp8"

        # fp8 checkpoint cannot be loaded into a float model
        raw = Qwen3_5ForCausalLM(config, dtype=torch.float32)
        weights = iter_safetensors(fp8_dir)
        try:
            raw.load_weights(weights)
        except RuntimeError as exc:
            assert "quantization='fp8'" in str(exc)
        else:
            raise AssertionError("fp8 checkpoint requires quantization='fp8'")
        finally:
            weights.close()
            del raw
            gc.collect()

        pre = load_model(fp8_dir, device=torch.device("cpu"), dtype=torch.float32)
        online = load_model(
            bf16_dir, device=torch.device("cpu"), dtype=torch.float32, quantization="fp8"
        )
        ref = load_model(bf16_dir, device=torch.device("cpu"), dtype=torch.float32)
        pre.eval()
        online.eval()
        ref.eval()
        pre_linears = [m for m in pre.modules() if isinstance(m, LinearBase)]
        assert len(pre_linears) == 10
        for module in pre_linears:
            assert module.is_quantized and module.weight is None
            assert module.weight_q.dtype == torch.float8_e4m3fn
            assert module.weight_scale.dtype == torch.float32
            assert tuple(module.weight_q.shape) == (module.output_size, module.input_size)
            assert tuple(module.weight_scale.shape) == (module.output_size,)
        assert pre.embed_tokens.weight.dtype == torch.float32

        ref_runner = ModelRunner(ref, config, max_seq_len=64, block_size=4, num_slots=1)
        pre_runner = ModelRunner(pre, config, max_seq_len=64, block_size=4, num_slots=1)
        on_runner = ModelRunner(online, config, max_seq_len=64, block_size=4, num_slots=1)
        ref_logits, ref_tokens = _greedy(ref_runner, prompt, 4)
        pre_logits, pre_tokens = _greedy(pre_runner, prompt, 4)
        on_logits, _ = _greedy(on_runner, prompt, 4)
        for a, b in zip(pre_logits, on_logits, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        _compare(
            ref_logits,
            pre_logits,
            ref_tokens,
            pre_tokens,
            max_diff_limit=0.05,
            cos_limit=0.999,
        )


def test_w8a8_load_mixed_checkpoint() -> None:
    """Checkpoints that quantize only some linears get the rest quantized on the fly."""
    hf_model = make_tiny_hf_model(seed=2)
    prompt = torch.tensor([1, 5, 9, 3, 7, 2, 11, 4], dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmp:
        bf16_dir = os.path.join(tmp, "bf16")
        q_dir = os.path.join(tmp, "w8a8")
        hf_model.save_pretrained(bf16_dir)
        # Keep attention (linear_attn + self_attn) in float like RedHatAI's W8A8 recipe.
        _write_w8a8_checkpoint(bf16_dir, q_dir, skip_quantize=("linear_attn", "self_attn"))
        config = ModelConfig.from_pretrained(bf16_dir)
        ref = load_model(bf16_dir, device=torch.device("cpu"), dtype=torch.float32, quantization="w8a8")
        pre = load_model(q_dir, device=torch.device("cpu"), dtype=torch.float32)
        ref.eval()
        pre.eval()
        for module in pre.modules():
            if isinstance(module, LinearBase):
                assert module.is_quantized and module.weight is None
        ref_runner = ModelRunner(ref, config, max_seq_len=64, block_size=4, num_slots=1)
        pre_runner = ModelRunner(pre, config, max_seq_len=64, block_size=4, num_slots=1)
        ref_logits, _ = _greedy(ref_runner, prompt, 4)
        pre_logits, _ = _greedy(pre_runner, prompt, 4)
        for a, b in zip(ref_logits, pre_logits, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


def test_w8a8_synthetic_matches_bf16() -> None:
    hf_model = make_tiny_hf_model(seed=0)
    prompt = torch.tensor([1, 5, 9, 3, 7, 2, 11, 4, 8, 6], dtype=torch.long)
    num_new = 8
    with tempfile.TemporaryDirectory() as tmp:
        hf_model.save_pretrained(tmp)
        config = ModelConfig.from_pretrained(tmp)

        ref_model = load_model(tmp, device=torch.device("cpu"), dtype=torch.float32)
        ref_model.eval()
        ref_runner = ModelRunner(ref_model, config, max_seq_len=64, block_size=4, num_slots=1)
        ref_logits, ref_tokens = _greedy(ref_runner, prompt, num_new)
        ref_bytes = _model_bytes(ref_model)

        q_model = load_model(
            tmp, device=torch.device("cpu"), dtype=torch.float32, quantization="w8a8"
        )
        q_model.eval()
        linears = [m for m in q_model.modules() if isinstance(m, LinearBase)]
        # GDN layer: qkvz + ba + out + gate_up + down; attention layer: qkv + o + gate_up + down; lm_head.
        assert len(linears) == 10
        for module in linears:
            assert module.is_quantized and module.weight is None
            assert module.weight_q.dtype == torch.int8
            assert module.weight_scale.dtype == torch.float32
            assert tuple(module.weight_q.shape) == (module.output_size, module.input_size)
            assert tuple(module.weight_scale.shape) == (module.output_size,)
        # The embedding table stays in the model dtype; lm_head is a separate int8 copy.
        assert q_model.embed_tokens.weight.dtype == torch.float32
        q_bytes = _model_bytes(q_model)
        assert q_bytes < ref_bytes * 0.7, (q_bytes, ref_bytes)

        q_runner = ModelRunner(q_model, config, max_seq_len=64, block_size=4, num_slots=1)
        q_logits, q_tokens = _greedy(q_runner, prompt, num_new)
    worst_diff, worst_cos, mismatches = _compare(
        ref_logits, q_logits, ref_tokens, q_tokens, max_diff_limit=0.05, cos_limit=0.999
    )
    assert mismatches == [], f"greedy token mismatch at steps {mismatches}"
    print(
        f"w8a8 synthetic ok: worst diff {worst_diff:.4f}, min cos {worst_cos:.6f}, "
        f"bytes {ref_bytes} -> {q_bytes}"
    )


def _logits_teacher_forced(runner: ModelRunner, prompt: torch.Tensor, tokens: list[int]):
    """Logits at each step while feeding the reference tokens (isolates logit drift)."""
    logits = runner.prefill(prompt).float().cpu()[0]
    out = [logits]
    for token in tokens[:-1]:
        logits = runner.decode(torch.tensor(token, device=prompt.device)).float().cpu()[0]
        out.append(logits)
    return out


def test_w8a8_real_matches_bf16() -> None:
    _require_checkpoint()
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    num_new = 16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids[0].to(device)
    config = ModelConfig.from_pretrained(MODEL_PATH)

    ref_model = load_model(MODEL_PATH, device=device, dtype=dtype)
    ref_model.eval()
    ref_bytes = _model_bytes(ref_model)
    ref_runner = ModelRunner(ref_model, config, max_seq_len=1024, block_size=16, num_slots=1)
    ref_logits, ref_tokens = _greedy(ref_runner, prompt, num_new)
    del ref_runner, ref_model
    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    q_model = load_model(MODEL_PATH, device=device, dtype=dtype, quantization="w8a8")
    q_model.eval()
    load_s = time.perf_counter() - t0
    q_bytes = _model_bytes(q_model)
    q_runner = ModelRunner(q_model, config, max_seq_len=1024, block_size=16, num_slots=1)
    q_logits = _logits_teacher_forced(q_runner, prompt, ref_tokens)
    del q_runner, q_model
    gc.collect()
    torch.cuda.empty_cache()

    worst_diff = max((a - b).abs().max().item() for a, b in zip(ref_logits, q_logits, strict=True))
    worst_cos = min(
        F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        for a, b in zip(ref_logits, q_logits, strict=True)
    )
    top1_match = sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(ref_logits, q_logits, strict=True))
    print(
        f"w8a8 real: load {load_s:.1f}s, bytes {ref_bytes / 2**30:.2f} GiB -> "
        f"{q_bytes / 2**30:.2f} GiB, worst logit diff {worst_diff:.3f}, min cos {worst_cos:.5f}, "
        f"teacher-forced top-1 match {top1_match}/{num_new}, "
        f"greedy first token match {int(ref_logits[0].argmax()) == int(q_logits[0].argmax())}"
    )
    assert q_bytes < ref_bytes * 0.7, (q_bytes, ref_bytes)
    assert worst_cos >= 0.97, worst_cos
    assert worst_diff <= 3.0, worst_diff
    assert int(ref_logits[0].argmax()) == int(q_logits[0].argmax())
    assert top1_match >= 12, top1_match


def test_w8a8_prequantized_real_matches_onthefly() -> None:
    """ModelScope W8A8 checkpoint vs quantizing the bf16 checkpoint on the fly."""
    _require_checkpoint()
    _require_w8a8_checkpoint()
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    num_new = 16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids[0].to(device)
    config = ModelConfig.from_pretrained(MODEL_PATH)
    assert detect_checkpoint_quantization(MODEL_PATH) is None
    assert detect_checkpoint_quantization(MODEL_PATH_W8A8) == "w8a8"

    # Teacher-force both W8A8 models on the bf16 greedy tokens: the GDN state
    # amplifies 1-LSB weight differences at some steps, so a shared prefix
    # from the unquantized model keeps the comparison well-conditioned.
    bf_model = load_model(MODEL_PATH, device=device, dtype=dtype)
    bf_model.eval()
    bf_runner = ModelRunner(bf_model, config, max_seq_len=1024, block_size=16, num_slots=1)
    _, bf_tokens = _greedy(bf_runner, prompt, num_new)
    del bf_runner, bf_model
    gc.collect()
    torch.cuda.empty_cache()

    ref_model = load_model(MODEL_PATH, device=device, dtype=dtype, quantization="w8a8")
    ref_model.eval()
    ref_bytes = _model_bytes(ref_model)
    ref_runner = ModelRunner(ref_model, config, max_seq_len=1024, block_size=16, num_slots=1)
    ref_logits = _logits_teacher_forced(ref_runner, prompt, bf_tokens)
    del ref_runner, ref_model
    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    pre_model = load_model(MODEL_PATH_W8A8, device=device, dtype=dtype)
    pre_model.eval()
    load_s = time.perf_counter() - t0
    pre_bytes = _model_bytes(pre_model)
    pre_runner = ModelRunner(pre_model, config, max_seq_len=1024, block_size=16, num_slots=1)
    pre_logits = _logits_teacher_forced(pre_runner, prompt, bf_tokens)
    del pre_runner, pre_model
    gc.collect()
    torch.cuda.empty_cache()

    worst_diff = max((a - b).abs().max().item() for a, b in zip(ref_logits, pre_logits, strict=True))
    worst_cos = min(
        F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        for a, b in zip(ref_logits, pre_logits, strict=True)
    )
    top1_match = sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(ref_logits, pre_logits, strict=True))
    print(
        f"w8a8 prequantized: load {load_s:.1f}s, bytes {pre_bytes / 2**30:.2f} GiB, "
        f"worst logit diff {worst_diff:.3f}, min cos {worst_cos:.5f}, "
        f"teacher-forced top-1 match {top1_match}/{num_new}"
    )
    assert pre_bytes == ref_bytes
    assert worst_cos >= 0.95, worst_cos
    assert worst_diff <= 4.0, worst_diff
    assert top1_match >= 12, top1_match


def test_fp8_real_matches_bf16() -> None:
    """RedHatAI Qwen3.5-4B-FP8-dynamic vs the bf16 checkpoint."""
    _require_checkpoint()
    _require_fp8_checkpoint()
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("fp8 real test needs a GPU")
        except ImportError:
            return
    from transformers import AutoTokenizer

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    num_new = 8
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids[0].to(device)
    config = ModelConfig.from_pretrained(MODEL_PATH)
    assert detect_checkpoint_quantization(MODEL_PATH_FP8) == "fp8"

    bf_model = load_model(MODEL_PATH, device=device, dtype=dtype)
    bf_model.eval()
    bf_bytes = _model_bytes(bf_model)
    bf_runner = ModelRunner(bf_model, config, max_seq_len=512, block_size=16, num_slots=1)
    bf_logits, bf_tokens = _greedy(bf_runner, prompt, num_new)
    del bf_runner, bf_model
    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    fp8_model = load_model(MODEL_PATH_FP8, device=device, dtype=dtype)
    fp8_model.eval()
    load_s = time.perf_counter() - t0
    fp8_bytes = _model_bytes(fp8_model)
    fp8_runner = ModelRunner(fp8_model, config, max_seq_len=512, block_size=16, num_slots=1)
    fp8_logits, fp8_tokens = _greedy(fp8_runner, prompt, num_new)
    del fp8_runner, fp8_model
    gc.collect()
    torch.cuda.empty_cache()

    worst_diff, worst_cos, mismatches = _compare(
        bf_logits,
        fp8_logits,
        bf_tokens,
        fp8_tokens,
        max_diff_limit=3.0,
        cos_limit=0.98,
    )
    print(
        f"fp8 real: load {load_s:.1f}s, bytes {bf_bytes / 2**30:.2f} GiB -> "
        f"{fp8_bytes / 2**30:.2f} GiB, worst diff {worst_diff:.4f}, min cos {worst_cos:.6f}, "
        f"token mismatches {mismatches}"
    )
    assert fp8_bytes < bf_bytes * 0.8, (fp8_bytes, bf_bytes)
    assert mismatches == [], mismatches


def main() -> None:
    test_w8a8_rejects_unknown_quantization()
    test_w8a8_mlp_fused_matches_unfused()
    test_w8a8_gdn_merged_projection_matches_unfused()
    test_w8a8_load_prequantized_checkpoint()
    test_fp8_load_prequantized_checkpoint()
    test_w8a8_load_mixed_checkpoint()
    test_w8a8_synthetic_matches_bf16()
    if os.path.isdir(MODEL_PATH):
        test_w8a8_real_matches_bf16()
        if os.path.isdir(MODEL_PATH_W8A8):
            test_w8a8_prequantized_real_matches_onthefly()
        if os.path.isdir(MODEL_PATH_FP8):
            test_fp8_real_matches_bf16()
    else:
        print(f"checkpoint not found: {MODEL_PATH}")
    print("quantization OK")


if __name__ == "__main__":
    main()
