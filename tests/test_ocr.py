"""PaddleOCR-VL verification: config, M-RoPE ids, weight loading, incremental decoding,
W8A8 quantization, recognizer pipeline and the ``/v1/ocr`` HTTP API.

Run directly::

    python tests/test_ocr.py

or with pytest::

    pytest tests/test_ocr.py -q

Tests that need the real ``PaddleOCR-VL`` checkpoint are skipped when it is not
present under ``TINYINFER_PADDLEOCR_MODEL_PATH`` (default
``D:\\models\\PaddleOCR-VL``).
"""
from __future__ import annotations

import gc
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.models.paddleocr_vl import (
    PaddleOCRVisionConfig,
    PaddleOCRVLConfig,
    PaddleOCRVLModel,
    build_mrope_position_ids,
)
from tinyinfer.ocr.paddleocr_vl import TASK_PROMPTS, PaddleOCRVLRecognizer, _to_pil_rgb
from tinyinfer.server.ocr_http import create_ocr_app

MODEL_PATH = os.environ.get("TINYINFER_PADDLEOCR_MODEL_PATH", r"D:\models\PaddleOCR-VL")

OCR_TEXT = "The quick brown fox jumps over the lazy dog.\nInvoice No. 2025-0042\nTotal: $128.50"


def _skip(message: str) -> None:
    try:
        import pytest

        pytest.skip(message)
    except ImportError:
        raise RuntimeError(message) from None


def _require_model() -> None:
    if not os.path.isfile(os.path.join(MODEL_PATH, "model.safetensors")):
        _skip(f"paddleocr-vl checkpoint not found: {MODEL_PATH}")


def _tiny_config() -> PaddleOCRVLConfig:
    vision = PaddleOCRVisionConfig(
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_channels=3,
        image_size=8,
        patch_size=4,
        layer_norm_eps=1e-6,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    return PaddleOCRVLConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        max_position_embeddings=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        mrope_section=(4, 8, 4),
        image_token_id=100,
        vision_start_token_id=101,
        vision_end_token_id=102,
        eos_token_id=2,
        pad_token_id=0,
        vision_config=vision,
        dtype="float32",
    )


def _tiny_model(seed: int = 0, quantization: str | None = None) -> PaddleOCRVLModel:
    torch.manual_seed(seed)
    config = _tiny_config()
    model = PaddleOCRVLModel(
        config, dtype=torch.float32, device=torch.device("cpu"), quantization=quantization
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.02)
    model.eval()
    return model


def _checkpoint_style_state(model: PaddleOCRVLModel) -> dict[str, torch.Tensor]:
    """Convert local parameter names to the official checkpoint naming scheme."""
    config = model.config
    state: dict[str, torch.Tensor] = {}
    patch = model.visual.embeddings.patch_embedding
    state["visual.vision_model.embeddings.patch_embedding.weight"] = patch.weight.reshape(
        config.vision_config.hidden_size,
        config.vision_config.num_channels,
        config.vision_config.patch_size,
        config.vision_config.patch_size,
    ).clone()
    for name, param in model.named_parameters():
        if name == "visual.embeddings.patch_embedding.weight":
            continue
        if name == "visual.embeddings.position_embedding":
            state["visual.vision_model.embeddings.position_embedding.weight"] = param.detach().clone()
            continue
        if name.startswith("visual."):
            if name.startswith(("visual.embeddings.", "visual.post_layernorm.")):
                new = "visual.vision_model." + name[len("visual.") :]
            else:
                new = "visual.vision_model.encoder." + name[len("visual.") :]
            state[new] = param.detach().clone()
            continue
        if ".qkv_proj.weight" in name:
            prefix = name[: -len("qkv_proj.weight")]
            sizes = (config.q_size, config.kv_size, config.kv_size)
            for shard, suffix in zip(param.split(sizes, dim=0), ("q", "k", "v"), strict=True):
                state[f"{prefix}{suffix}_proj.weight"] = shard.clone()
            continue
        if ".gate_up_proj.weight" in name:
            prefix = name[: -len("gate_up_proj.weight")]
            gate, up = param.chunk(2, dim=0)
            state[f"{prefix}gate_proj.weight"] = gate.clone()
            state[f"{prefix}up_proj.weight"] = up.clone()
            continue
        state[name] = param.detach().clone()
    # Unused checkpoint tensors that must be tolerated and skipped.
    state["visual.vision_model.embeddings.packing_position_embedding.weight"] = torch.zeros(
        8, config.vision_config.hidden_size
    )
    state["visual.vision_model.head.probe"] = torch.zeros(1, 1, config.vision_config.hidden_size)
    return state


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def _render_text(text: str, width: int = 640, height: int = 200) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(candidate):
            font = ImageFont.truetype(candidate, 22)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.multiline_text((20, 20), text, fill="black", font=font, spacing=10)
    return image


# --------------------------------------------------------------------- unit tests
def test_paddleocr_vl_config_from_pretrained(tmp_path: Path) -> None:
    raw = {
        "model_type": "paddleocr_vl",
        "vocab_size": 103424,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "rope_scaling": {"rope_type": "default", "mrope_section": [16, 24, 24]},
        "image_token_id": 100295,
        "vision_start_token_id": 101305,
        "vision_end_token_id": 101306,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vision_config": {
            "model_type": "paddleocr_vl",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 384,
            "patch_size": 14,
            "layer_norm_eps": 1e-6,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    config = PaddleOCRVLConfig.from_pretrained(str(tmp_path))
    assert config.hidden_size == 1024
    assert config.q_size == 2048 and config.kv_size == 256
    assert config.mrope_section == (16, 24, 24)
    assert config.vision_config.hidden_size == 1152
    assert config.vision_config.num_hidden_layers == 27
    assert config.vision_config.patch_size == 14
    assert config.image_token_id == 100295
    assert config.dtype == "bfloat16"

    # Missing head_dim falls back to hidden / heads.
    del raw["head_dim"]
    fallback = PaddleOCRVLConfig.from_dict(raw)
    assert fallback.head_dim == 64


def test_paddleocr_vl_mrope_position_ids() -> None:
    # text-only: plain 1-D positions, zero delta.
    ids = torch.tensor([1, 2, 3, 4, 5])
    positions, delta = build_mrope_position_ids(ids, [], image_token_id=100, merge_size=2)
    assert positions.shape == (3, 5)
    assert positions.tolist() == [[0, 1, 2, 3, 4]] * 3
    assert delta == 0

    # 2 text tokens + 4 image tokens (grid 4x4 patches -> 2x2 merged) + 3 text tokens.
    ids = torch.tensor([1, 101, 100, 100, 100, 100, 102, 5, 6])
    positions, delta = build_mrope_position_ids(
        ids, [(1, 4, 4)], image_token_id=100, merge_size=2
    )
    assert positions.tolist() == [
        [0, 1, 2, 2, 2, 2, 4, 5, 6],
        [0, 1, 2, 2, 3, 3, 4, 5, 6],
        [0, 1, 2, 3, 2, 3, 4, 5, 6],
    ]
    assert delta == 6 + 1 - 9

    # Two images: the second image resumes right after the text between them.
    ids = torch.tensor([1, 101, 100, 100, 100, 100, 102, 7, 101, 100, 100, 100, 100, 102, 8])
    positions, delta = build_mrope_position_ids(
        ids, [(1, 4, 4), (1, 4, 4)], image_token_id=100, merge_size=2
    )
    assert positions[0].tolist() == [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9, 10]
    assert positions[1].tolist() == [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10]
    assert delta == 10 + 1 - 15

    # Placeholder count mismatch raises.
    try:
        build_mrope_position_ids(torch.tensor([1, 101, 100, 100]), [(1, 4, 4)], image_token_id=100, merge_size=2)
    except ValueError as exc:
        assert "consecutive image placeholder" in str(exc)
    else:
        raise AssertionError("short image placeholder run should raise")

    try:
        build_mrope_position_ids(torch.tensor([1, 2, 3]), [(1, 4, 4)], image_token_id=100, merge_size=2)
    except ValueError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("missing image placeholder should raise")


def test_paddleocr_vl_mrope_cos_sin_layout() -> None:
    model = _tiny_model()
    config = model.config
    inv_freq = model.mrope_inv_freq
    # Text-only positions (all axes equal) reduce to standard RoPE.
    positions = torch.tensor([[0, 1, 2, 7]] * 3)
    cos, sin = model.mrope_cos_sin(positions)
    freqs = positions[0].float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    torch.testing.assert_close(cos, emb.cos())
    torch.testing.assert_close(sin, emb.sin())

    # Image positions: channel blocks pick their own axis.
    positions = torch.tensor([[5, 5], [3, 4], [1, 2]])
    cos, sin = model.mrope_cos_sin(positions)
    s0, s1, s2 = config.mrope_section
    freqs = positions.float().unsqueeze(-1) * inv_freq  # (3, 2, head_dim/2)
    blocks = [freqs[0][..., :s0], freqs[1][..., s0 : s0 + s1], freqs[2][..., s0 + s1 : s0 + s1 + s2]]
    expected = torch.cat(blocks, dim=-1)
    expected = torch.cat((expected, expected), dim=-1)
    torch.testing.assert_close(cos, expected.cos())
    torch.testing.assert_close(sin, expected.sin())


def test_paddleocr_vl_weight_loading_and_vision_shapes() -> None:
    model = _tiny_model()
    state = _checkpoint_style_state(model)

    fresh = PaddleOCRVLModel(_tiny_config(), dtype=torch.float32, device=torch.device("cpu"))
    loaded = fresh.load_weights(iter(state.items()))
    assert loaded == set(dict(fresh.named_parameters()))
    fresh.eval()

    # Loaded weights reproduce the original model's vision + text forward exactly.
    generator = torch.Generator().manual_seed(3)
    pixel_values = torch.randn(16, 3, 4, 4, generator=generator)
    input_ids = torch.tensor([1, 101, 100, 100, 100, 100, 102, 5, 6])
    with torch.no_grad():
        ref_embeds = model.encode_images(pixel_values, [(1, 4, 4)])
        embeds = fresh.encode_images(pixel_values, [(1, 4, 4)])
        assert ref_embeds.shape == embeds.shape == (4, 64)
        torch.testing.assert_close(embeds, ref_embeds, atol=1e-6, rtol=1e-6)
        ref_logits, _, _, _ = model.prefill(input_ids, pixel_values, [(1, 4, 4)])
        logits, _, _, _ = fresh.prefill(input_ids, pixel_values, [(1, 4, 4)])
        torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)

    # Missing tensor raises.
    try:
        PaddleOCRVLModel(_tiny_config(), dtype=torch.float32, device=torch.device("cpu")).load_weights(
            iter(list(state.items())[1:])
        )
    except RuntimeError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("missing weights should raise")

    # Unexpected tensor raises.
    try:
        fresh.load_weights(iter([*state.items(), ("model.no_such.weight", torch.zeros(1))]))
    except KeyError:
        pass
    else:
        raise AssertionError("unexpected weights should raise")

    # Vision geometry errors are reported.
    try:
        model.encode_images(torch.randn(15, 3, 4, 4), [(1, 4, 4)])
    except ValueError as exc:
        assert "covers" in str(exc) or "asks for" in str(exc)
    else:
        raise AssertionError("patch count mismatch should raise")


def test_paddleocr_vl_incremental_decode_matches_full_prefill() -> None:
    model = _tiny_model(seed=1)
    generator = torch.Generator().manual_seed(4)
    pixel_values = torch.randn(16, 3, 4, 4, generator=generator)
    grid = [(1, 4, 4)]
    prompt = torch.tensor([1, 101, 100, 100, 100, 100, 102, 5, 6])
    with torch.no_grad():
        logits0, kv, rope_delta, prompt_len = model.prefill(prompt, pixel_values, grid)
        assert logits0.shape == (1, 128)
        assert prompt_len == 9 and rope_delta == -2
        tok1 = int(logits0[0].argmax())
        logits1, kv = model.decode_step(tok1, prompt_len + rope_delta, kv)
        tok2 = int(logits1[0].argmax())
        logits2, _ = model.decode_step(tok2, prompt_len + rope_delta + 1, kv)

        full1, _, _, _ = model.prefill(torch.cat((prompt, torch.tensor([tok1]))), pixel_values, grid)
        full2, _, _, _ = model.prefill(
            torch.cat((prompt, torch.tensor([tok1, tok2]))), pixel_values, grid
        )
    torch.testing.assert_close(logits1, full1, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(logits2, full2, atol=4e-4, rtol=4e-4)

    # Text-only prompts decode with 1-D positions as well.
    with torch.no_grad():
        logits0, kv, rope_delta, prompt_len = model.prefill(prompt)
        assert rope_delta == 0
        tok = int(logits0[0].argmax())
        logits1, _ = model.decode_step(tok, prompt_len, kv)
        full, _, _, _ = model.prefill(torch.cat((prompt, torch.tensor([tok]))))
    torch.testing.assert_close(logits1, full, atol=2e-4, rtol=2e-4)


def test_paddleocr_vl_vision_position_interpolation() -> None:
    model = _tiny_model()
    embeddings = model.visual.embeddings
    # Native 2x2 grid: interpolation is the identity.
    native = embeddings._interpolated_pos(2, 2)
    torch.testing.assert_close(native, embeddings.position_embedding, atol=1e-6, rtol=1e-6)
    # 4x4 grid: corners keep the learned corner values (bilinear, align_corners=False
    # is not exact at the borders, so check finite + cached reuse only).
    upsampled = embeddings._interpolated_pos(4, 4)
    assert upsampled.shape == (16, 64)
    assert torch.isfinite(upsampled).all()
    assert embeddings._interpolated_pos(4, 4) is upsampled

    # Single-token image: 2-D RoPE of position (0, 0) is the identity.
    cos, sin = model.visual._rope_cos_sin([(1, 2, 2)], torch.device("cpu"))
    assert cos.shape == (4, 32) and sin.shape == (4, 32)
    assert cos[0].tolist() == [1.0] * 32 and sin[0].tolist() == [0.0] * 32


def test_paddleocr_vl_w8a8_tiny() -> None:
    fp32 = _tiny_model(seed=2)
    state = _checkpoint_style_state(fp32)
    quant = PaddleOCRVLModel(
        _tiny_config(), dtype=torch.float32, device=torch.device("cpu"), quantization="w8a8"
    )
    quant.load_weights(iter(state.items()))
    # vision: patch embed 1 + 2 layers * (4 attn + 2 mlp) = 13
    # projector: 2; text: 2 layers * (qkv + o + gate_up + down) = 8; lm_head: 1
    assert quant.quantize_weights() == 24
    quant.eval()

    generator = torch.Generator().manual_seed(5)
    pixel_values = torch.randn(16, 3, 4, 4, generator=generator)
    input_ids = torch.tensor([1, 101, 100, 100, 100, 100, 102, 5, 6])
    with torch.no_grad():
        ref_logits, _, _, _ = fp32.prefill(input_ids, pixel_values, [(1, 4, 4)])
        q_logits, _, _, _ = quant.prefill(input_ids, pixel_values, [(1, 4, 4)])
    assert torch.isfinite(q_logits).all()
    assert _cosine(ref_logits, q_logits) > 0.95


def test_paddleocr_vl_image_input_conversion() -> None:
    image = _render_text("OCR 123", width=200, height=80)
    assert _to_pil_rgb(image).mode == "RGB"

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    from_bytes = _to_pil_rgb(buffer.getvalue())
    assert from_bytes.mode == "RGB" and from_bytes.size == image.size

    array = np.asarray(image)
    assert _to_pil_rgb(array).size == image.size
    assert _to_pil_rgb(array.astype(np.float32) / 255.0).size == image.size
    gray = np.asarray(image.convert("L"))
    assert _to_pil_rgb(gray).mode == "RGB"
    chw = torch.from_numpy(array).permute(2, 0, 1)
    assert _to_pil_rgb(chw).size == image.size


class _StubRecognizer:
    model_name = "paddleocr-vl-stub"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def recognize(self, image, *, task="ocr", prompt=None, max_new_tokens=1024):
        self.calls.append(
            {
                "size": image.size,
                "mode": image.mode,
                "task": task,
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
            }
        )
        return {
            "text": "hello ocr",
            "task": "custom" if prompt else task,
            "prompt": prompt or TASK_PROMPTS[task],
            "tokens": [1, 2],
        }


def test_paddleocr_vl_server_endpoint() -> None:
    from fastapi.testclient import TestClient

    stub = _StubRecognizer()
    client = TestClient(create_ocr_app(stub))
    image = _render_text("OCR 123", width=200, height=80)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()

    assert client.get("/health").json() == {"status": "ok"}
    models = client.get("/v1/models").json()
    assert models["data"][0]["id"] == "paddleocr-vl-stub"

    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png, "image/png")},
        data={"model": "paddleocr-vl-stub", "task": "ocr"},
    )
    assert response.status_code == 200
    assert response.json() == {"text": "hello ocr", "task": "ocr", "prompt": "OCR:"}
    assert stub.calls[-1]["size"] == (200, 80)
    assert stub.calls[-1]["mode"] == "RGB"
    assert stub.calls[-1]["max_new_tokens"] == 1024

    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png, "image/png")},
        data={"task": "table", "response_format": "text", "max_new_tokens": "64"},
    )
    assert response.status_code == 200
    assert response.text == "hello ocr"
    assert response.headers["content-type"].startswith("text/plain")
    assert stub.calls[-1]["task"] == "table"
    assert stub.calls[-1]["prompt"] is None
    assert stub.calls[-1]["max_new_tokens"] == 64

    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png, "image/png")},
        data={"prompt": "Formula Recognition:"},
    )
    assert response.status_code == 200
    assert response.json()["task"] == "custom"
    assert stub.calls[-1]["prompt"] == "Formula Recognition:"

    # Error paths.
    assert (
        client.post(
            "/v1/ocr",
            files={"file": ("page.png", png, "image/png")},
            data={"task": "summarize"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/ocr",
            files={"file": ("page.png", png, "image/png")},
            data={"response_format": "srt"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/ocr",
            files={"file": ("page.png", png, "image/png")},
            data={"max_new_tokens": "0"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/ocr",
            files={"file": ("page.png", b"not an image", "image/png")},
        ).status_code
        == 400
    )


# ---------------------------------------------------------------- real checkpoint
_RECOGNIZERS: dict[str | None, PaddleOCRVLRecognizer] = {}


def _real_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    return "cpu", torch.float32


def _get_recognizer(quantization: str | None = None) -> PaddleOCRVLRecognizer:
    _require_model()
    recognizer = _RECOGNIZERS.get(quantization)
    if recognizer is None:
        device, dtype = _real_device_and_dtype()
        recognizer = PaddleOCRVLRecognizer(
            MODEL_PATH, device=device, dtype=dtype, quantization=quantization
        )
        _RECOGNIZERS[quantization] = recognizer
    return recognizer


def _release_recognizers() -> None:
    _RECOGNIZERS.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_paddleocr_vl_real_recognize() -> None:
    _require_model()
    recognizer = _get_recognizer()
    try:
        image = _render_text(OCR_TEXT)
        result = recognizer.recognize(image, task="ocr", max_new_tokens=128)
        assert result["task"] == "ocr"
        assert result["prompt"] == "OCR:"
        text = result["text"].lower()
        assert "quick brown fox" in text
        assert "2025" in text
        assert result["tokens"], "expected generated tokens"
        assert recognizer.eos_token_id not in result["tokens"]

        # Deterministic greedy decoding.
        again = recognizer.recognize(image, task="ocr", max_new_tokens=128)
        assert again["tokens"] == result["tokens"]

        # max_new_tokens caps the output.
        short = recognizer.recognize(image, prompt="OCR:", max_new_tokens=4)
        assert short["task"] == "custom"
        assert len(short["tokens"]) <= 4

        # Unsupported task is rejected before inference.
        try:
            recognizer.recognize(image, task="summarize")
        except ValueError as exc:
            assert "unsupported task" in str(exc)
        else:
            raise AssertionError("unsupported task should raise")
    finally:
        _release_recognizers()


def test_paddleocr_vl_real_matches_hf() -> None:
    _require_model()
    try:
        import einops  # noqa: F401
    except ImportError:
        _skip("einops is required to load the HF reference model")
    from transformers import AutoModelForCausalLM

    device, dtype = _real_device_and_dtype()
    recognizer = _get_recognizer()
    hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, dtype=dtype)
    hf = hf.to(device).eval()
    try:
        image = _render_text(OCR_TEXT)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "OCR:"}],
            }
        ]
        inputs = recognizer.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(device)
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        image_grid_thw = inputs["image_grid_thw"].to(device)

        with torch.no_grad():
            hf_logits = hf(
                input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
            ).logits[0, -1].float()
            our_logits, past_kvs, rope_delta, prompt_len = recognizer.model.prefill(
                input_ids[0], pixel_values, inputs["image_grid_thw"].tolist()
            )
            our_logits = our_logits[0].float()
        assert _cosine(our_logits, hf_logits) > 0.99
        assert int(our_logits.argmax()) == int(hf_logits.argmax())

        # Greedy tokens match HF generate for a few steps.
        generated = hf.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            max_new_tokens=12,
            do_sample=False,
        )
        hf_tokens = [int(t) for t in generated[0, input_ids.shape[1] :].tolist()]
        next_id = int(our_logits.argmax())
        position = prompt_len + rope_delta
        our_tokens: list[int] = []
        with torch.no_grad():
            for _ in range(12):
                our_tokens.append(next_id)
                step_logits, past_kvs = recognizer.model.decode_step(next_id, position, past_kvs)
                position += 1
                next_id = int(step_logits[0].float().argmax())
        assert our_tokens == hf_tokens
    finally:
        del hf
        _release_recognizers()


def test_paddleocr_vl_real_w8a8() -> None:
    _require_model()
    recognizer = _get_recognizer("w8a8")
    try:
        image = _render_text(OCR_TEXT)
        result = recognizer.recognize(image, task="ocr", max_new_tokens=128)
        text = result["text"].lower()
        assert "quick brown fox" in text
        assert "2025" in text
    finally:
        _release_recognizers()


def test_paddleocr_vl_real_server() -> None:
    _require_model()
    from fastapi.testclient import TestClient

    recognizer = _get_recognizer()
    try:
        with TestClient(create_ocr_app(recognizer)) as client:
            assert client.get("/health").status_code == 200
            buffer = io.BytesIO()
            _render_text("Hello OCR 2025").save(buffer, format="PNG")
            response = client.post(
                "/v1/ocr",
                files={"file": ("page.png", buffer.getvalue(), "image/png")},
                data={"model": recognizer.model_name, "task": "ocr", "max_new_tokens": "64"},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["task"] == "ocr"
            assert "hello ocr" in payload["text"].lower()
    finally:
        del recognizer
        _release_recognizers()


if __name__ == "__main__":
    import tempfile

    print("run via pytest for full coverage; executing real-checkpoint smoke test")
    test_paddleocr_vl_config_from_pretrained(Path(tempfile.mkdtemp()))
    test_paddleocr_vl_mrope_position_ids()
    test_paddleocr_vl_mrope_cos_sin_layout()
    test_paddleocr_vl_weight_loading_and_vision_shapes()
    test_paddleocr_vl_incremental_decode_matches_full_prefill()
    test_paddleocr_vl_vision_position_interpolation()
    test_paddleocr_vl_w8a8_tiny()
    test_paddleocr_vl_image_input_conversion()
    test_paddleocr_vl_server_endpoint()
    print("unit tests ok")
    if os.path.isfile(os.path.join(MODEL_PATH, "model.safetensors")):
        test_paddleocr_vl_real_recognize()
        test_paddleocr_vl_real_w8a8()
        test_paddleocr_vl_real_server()
        print("real checkpoint tests ok")
