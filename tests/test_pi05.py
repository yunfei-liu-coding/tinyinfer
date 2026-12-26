"""pi0.5 verification: model, preprocessing, streaming RNG and RUABench HTTP protocol.

Run directly::

    python tests/test_pi05.py

or with pytest::

    pytest tests/test_pi05.py -q

Tests that need the converted checkpoint (``model.safetensors``) and the openpi
reference sample (``ref.npz``) are skipped when they are not present under
``TINYINFER_PI05_MODEL_PATH`` (default ``<workspace>/models/pi05-rbench-panda``).
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_ROOT)
for _path in (_ROOT, _WORKSPACE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tinyinfer.models.pi05 import Pi05Config, Pi05Model
from tinyinfer.server.pi05_http import create_pi05_app, panda_metadata
from tinyinfer.vla.pi05_policy import (
    Pi05Policy,
    Pi05StreamRng,
    Pi05Tokenizer,
    normalize_quantile,
    resize_with_pad,
    unnormalize_quantile,
)

PI05_MODEL_PATH = os.environ.get(
    "TINYINFER_PI05_MODEL_PATH", os.path.join(_WORKSPACE, "models", "pi05-rbench-panda")
)
REF_PATH = os.environ.get(
    "TINYINFER_PI05_REF_PATH", os.path.join(PI05_MODEL_PATH, "ref.npz")
)


def _require_reference() -> dict[str, np.ndarray]:
    if not os.path.isfile(REF_PATH):
        _skip(f"pi05 reference not found: {REF_PATH}")
    return dict(np.load(REF_PATH, allow_pickle=False))


def _require_checkpoint() -> None:
    if not os.path.isfile(os.path.join(PI05_MODEL_PATH, "model.safetensors")):
        _skip(f"converted pi05 checkpoint not found: {PI05_MODEL_PATH}")


def _skip(message: str) -> None:
    try:
        import pytest

        pytest.skip(message)
    except ImportError:
        raise RuntimeError(message) from None


def _tiny_config() -> Pi05Config:
    return Pi05Config(
        vision_hidden_size=64,
        vision_num_layers=2,
        vision_intermediate_size=96,
        vision_num_heads=2,
        vision_head_dim=32,
        vision_patch_size=4,
        vision_image_size=8,
        vision_output_dim=64,
        prefix_hidden_size=64,
        prefix_intermediate_size=96,
        suffix_hidden_size=32,
        suffix_intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=64,
        action_dim=4,
        action_horizon=6,
        max_token_len=8,
        num_steps=2,
    )


def _init_tiny_model(seed: int = 0) -> Pi05Model:
    torch.manual_seed(seed)
    model = Pi05Model(_tiny_config(), dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith("weight") and "mod" not in name:
                param.normal_(0.0, 0.1)
            else:
                param.normal_(0.0, 0.05)
    return model


def test_pi05_quantile_stats_roundtrip() -> None:
    stats = {
        "state": {
            "q01": np.linspace(-2.0, -0.5, 8, dtype=np.float32),
            "q99": np.linspace(1.5, 0.5, 8, dtype=np.float32),
        },
        "actions": {
            "q01": np.linspace(-0.8, 0.0, 8, dtype=np.float32),
            "q99": np.linspace(0.8, 0.08, 8, dtype=np.float32),
        },
    }
    rng = np.random.default_rng(0)
    state = rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float32)
    normed = normalize_quantile(state, stats["state"])
    assert normed.dtype == np.float32
    restored = unnormalize_quantile(normed, stats["state"])
    np.testing.assert_allclose(restored, state, atol=1e-5)

    actions = rng.uniform(-1.0, 1.0, size=(5, 32)).astype(np.float32)
    unnorm = unnormalize_quantile(actions, stats["actions"])
    assert unnorm.shape == (5, 32)
    # Dimensions beyond the 8 native ones pass through untouched.
    np.testing.assert_array_equal(unnorm[:, 8:], actions[:, 8:])
    np.testing.assert_allclose(
        (unnorm[:, :8] - stats["actions"]["q01"])
        / (stats["actions"]["q99"] - stats["actions"]["q01"] + 1e-6)
        * 2.0
        - 1.0,
        actions[:, :8],
        atol=1e-5,
    )


def test_pi05_config_roundtrip(tmp_path: Path) -> None:
    config = _tiny_config()
    config.dtype = "float32"
    raw = {
        "model_type": config.model_type,
        "vision": {
            "hidden_size": config.vision_hidden_size,
            "num_hidden_layers": config.vision_num_layers,
            "intermediate_size": config.vision_intermediate_size,
            "num_attention_heads": config.vision_num_heads,
            "head_dim": config.vision_head_dim,
            "patch_size": config.vision_patch_size,
            "image_size": config.vision_image_size,
            "output_dim": config.vision_output_dim,
        },
        "prefix": {
            "hidden_size": config.prefix_hidden_size,
            "intermediate_size": config.prefix_intermediate_size,
        },
        "suffix": {
            "hidden_size": config.suffix_hidden_size,
            "intermediate_size": config.suffix_intermediate_size,
        },
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "vocab_size": config.vocab_size,
        "action_dim": config.action_dim,
        "action_horizon": config.action_horizon,
        "max_token_len": config.max_token_len,
        "num_steps": config.num_steps,
        "dtype": "float32",
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    loaded = Pi05Config.from_pretrained(str(tmp_path))
    assert loaded == config


def test_pi05_tiny_model_forward_and_weights() -> None:
    model = _init_tiny_model()
    model.eval()
    config = model.config
    image = torch.randn(1, 3, config.vision_image_size, config.vision_image_size)
    with torch.no_grad():
        embed = model.vision(image)
        assert embed.shape == (1, 4, config.vision_output_dim)
        assert torch.isfinite(embed).all()

        noise = torch.randn(config.action_horizon, config.action_dim)
        lang_tokens = torch.tensor([2, 7, 11, 5], dtype=torch.int64)
        actions = model.sample_actions([embed[0]], lang_tokens, noise)
        assert actions.shape == (config.action_horizon, config.action_dim)
        assert torch.isfinite(actions).all()
        # The sampler must actually depend on its inputs.
        actions_other = model.sample_actions([embed[0] * 0.0], lang_tokens, noise)
        assert not torch.allclose(actions, actions_other)

    # Strict weight loading: every parameter must be provided exactly once.
    tensors = [(name, param.detach().clone()) for name, param in model.named_parameters()]
    loaded = model.load_weights(iter(tensors))
    assert loaded == {name for name, _ in tensors}
    try:
        model.load_weights(iter(tensors[1:]))
    except RuntimeError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("missing weights should raise")
    try:
        model.load_weights(iter([*tensors, ("no_such.weight", torch.zeros(1))]))
    except KeyError:
        pass
    else:
        raise AssertionError("unexpected weights should raise")


def test_pi05_preprocessing_matches_reference() -> None:
    ref = _require_reference()
    tokenizer_path = os.path.join(PI05_MODEL_PATH, "paligemma_tokenizer.model")
    if not os.path.isfile(tokenizer_path):
        _skip(f"tokenizer not found: {tokenizer_path}")
    stats = json.loads(Path(os.path.join(PI05_MODEL_PATH, "norm_stats.json")).read_text())["norm_stats"]
    stats = {k: {n: np.asarray(v, dtype=np.float32) for n, v in f.items()} for k, f in stats.items()}

    state = ref["state"].astype(np.float32)
    state_norm = normalize_quantile(state, stats["state"])
    np.testing.assert_allclose(state_norm, ref["state_norm32"][:8], atol=1e-5)

    tokenizer = Pi05Tokenizer(tokenizer_path, max_len=200)
    tokens, mask = tokenizer.tokenize(str(ref["prompt"]), state_norm)
    valid = int(ref["tokenized_prompt_mask"].sum())
    assert int(mask.sum()) == valid
    np.testing.assert_array_equal(tokens[:valid], ref["tokenized_prompt"][:valid])
    assert np.array_equal(mask, ref["tokenized_prompt_mask"])

    np.testing.assert_array_equal(resize_with_pad(ref["main_rgb"], 224, 224), ref["resized_main"])
    np.testing.assert_array_equal(resize_with_pad(ref["wrist_rgb"], 224, 224), ref["resized_wrist"])


def test_pi05_stream_rng() -> None:
    rng = Pi05StreamRng(50, 32)
    obs = {"env_id": 0, "episode_id": "ep", "request_id": 0}
    first = rng.noise(obs)
    assert first.shape == (50, 32) and first.dtype == np.float32
    # A fresh instance replays the same sequence for the same stream.
    replay = Pi05StreamRng(50, 32)
    np.testing.assert_array_equal(replay.noise(obs), first)
    second = rng.noise({**obs, "request_id": 1})
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(replay.noise({**obs, "request_id": 1}), second)
    # Explicit stream/first protocol used by newer RUABench clients.
    third = rng.noise({"env_id": 0, "episode_id": "ep2", "request_id": 0, "stream": "s1", "first": True})
    assert third.shape == (50, 32)


def test_pi05_http_protocol_stub() -> None:
    from fastapi.testclient import TestClient
    from PIL import Image

    class StubPolicy:
        config = _tiny_config()
        action_dim = 8

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def infer(self, observation: dict, noise: np.ndarray | None = None) -> dict:
            self.calls.append({"observation": observation, "noise": noise})
            return {"actions": np.zeros((50, 8), dtype=np.float32), "model_inference_s": 0.01}

    policy = StubPolicy()
    app = create_pi05_app(policy)
    client = TestClient(app)

    metadata = client.get("/metadata").json()
    expected = panda_metadata()
    assert metadata["protocol"] == expected["protocol"]
    assert metadata["contract"] == expected["contract"]
    assert metadata["contract"]["arms"][0]["joint_names"] == [f"panda_joint{i}" for i in range(1, 8)]
    assert metadata["contract"]["execute_steps"] == 50
    assert metadata["contract"]["clip_gripper_width"] is True

    def png_payload(array: np.ndarray) -> dict:
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        return {"encoding": "png", "data": base64.b64encode(buffer.getvalue()).decode("ascii")}

    main = np.random.default_rng(0).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    wrist = np.random.default_rng(1).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    payload = {
        "env_id": 0,
        "episode_id": "ep",
        "request_id": 0,
        "main_rgb": png_payload(main),
        "wrist_rgb": png_payload(wrist),
        "state": [0.1] * 8,
        "prompt": "pick up the cube",
    }
    response = client.post("/infer", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["actions"]) == 50 and len(body["actions"][0]) == 8
    assert body["model_inference_s"] >= 0.0
    assert (body["env_id"], body["episode_id"], body["request_id"]) == (0, "ep", 0)
    call = policy.calls[0]
    assert call["observation"]["prompt"] == "pick up the cube"
    np.testing.assert_array_equal(call["observation"]["main_rgb"], main)
    np.testing.assert_array_equal(call["observation"]["wrist_rgb"], wrist)
    np.testing.assert_allclose(call["observation"]["state"], np.full(8, 0.1, dtype=np.float32))
    assert call["noise"].shape == (policy.config.action_horizon, policy.config.action_dim)

    # Missing wrist image is passed through as None (policy fills zeros).
    payload_no_wrist = {**payload, "request_id": 1, "wrist_rgb": None}
    assert client.post("/infer", json=payload_no_wrist).status_code == 200
    assert policy.calls[1]["observation"]["wrist_rgb"] is None

    bad = client.post("/infer", json={"env_id": 0, "episode_id": "ep", "request_id": 0})
    assert bad.status_code == 400 and "error" in bad.json()
    bad_state = client.post("/infer", json={**payload, "state": ["x"] * 8})
    assert bad_state.status_code == 400 and "error" in bad_state.json()
    short_state = client.post("/infer", json={**payload, "state": [0.1] * 7})
    assert short_state.status_code == 400 and "error" in short_state.json()
    bad_image = client.post(
        "/infer", json={**payload, "main_rgb": {"encoding": "png", "data": "AAAA"}}
    )
    assert bad_image.status_code == 400 and "error" in bad_image.json()
    no_main = client.post("/infer", json={**payload, "main_rgb": None})
    assert no_main.status_code == 400 and "error" in no_main.json()
    bad_prompt = client.post("/infer", json={**payload, "prompt": "  "})
    assert bad_prompt.status_code == 400 and "error" in bad_prompt.json()

    assert client.post("/reset", json={}).json() == {"reset": True}


def test_pi05_reference_actions() -> None:
    _require_checkpoint()
    ref = _require_reference()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = Pi05Policy(PI05_MODEL_PATH, device=device)
    try:
        obs = {
            "main_rgb": ref["main_rgb"],
            "wrist_rgb": ref["wrist_rgb"],
            "state": ref["state"],
            "prompt": str(ref["prompt"]),
        }
        result = policy.infer(obs, noise=ref["noise"])
        actions = result["actions"]
        assert actions.shape == (50, 8) and actions.dtype == np.float32
        diff = np.abs(actions - ref["actions"])
        print(f"pi05 actions max diff {diff.max():.5f} mean {diff.mean():.6f}")
        np.testing.assert_allclose(actions, ref["actions"], atol=1e-2, rtol=1e-2)
    finally:
        del policy
        gc.collect()
        torch.cuda.empty_cache()


def test_pi05_http_real_reference() -> None:
    from fastapi.testclient import TestClient
    from PIL import Image

    _require_checkpoint()
    ref = _require_reference()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = Pi05Policy(PI05_MODEL_PATH, device=device)

    class PolicyProxy:
        # FastAPI caches endpoint callables globally, so the route closure must
        # not capture the policy (and its GPU tensors) directly.
        def __init__(self, inner: Pi05Policy) -> None:
            self._inner: Pi05Policy | None = inner

        @property
        def config(self) -> Pi05Config:
            assert self._inner is not None
            return self._inner.config

        @property
        def action_dim(self) -> int:
            assert self._inner is not None
            return self._inner.action_dim

        def infer(self, observation: dict, noise: np.ndarray | None = None) -> dict:
            assert self._inner is not None
            return self._inner.infer(observation, noise=noise)

        def release(self) -> None:
            self._inner = None

    class FixedRng:
        def noise(self, _obs: dict) -> np.ndarray:
            return ref["noise"]

    proxy = PolicyProxy(policy)
    app = create_pi05_app(proxy, rng=FixedRng())  # type: ignore[arg-type]
    client = TestClient(app)
    try:
        def png_payload(array: np.ndarray) -> dict:
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
            return {"encoding": "png", "data": base64.b64encode(buffer.getvalue()).decode("ascii")}

        payload = {
            "env_id": 0,
            "episode_id": "ep",
            "request_id": 0,
            "main_rgb": png_payload(ref["main_rgb"]),
            "wrist_rgb": png_payload(ref["wrist_rgb"]),
            "state": ref["state"].tolist(),
            "prompt": str(ref["prompt"]),
        }
        response = client.post("/infer", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        actions = np.asarray(body["actions"], dtype=np.float32)
        assert actions.shape == (50, 8)
        np.testing.assert_allclose(actions, ref["actions"], atol=1e-2, rtol=1e-2)
    finally:
        proxy.release()
        del client, app, proxy, policy
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    test_pi05_quantile_stats_roundtrip()
    test_pi05_tiny_model_forward_and_weights()
    test_pi05_preprocessing_matches_reference()
    test_pi05_stream_rng()
    test_pi05_http_protocol_stub()
    test_pi05_reference_actions()
    test_pi05_http_real_reference()
    print("pi05 OK")


if __name__ == "__main__":
    main()
