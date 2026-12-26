"""pi0.5 policy HTTP server compatible with RUABench's ``ruabench.pi05.v1`` protocol.

Wire format (matching RUABench's ``policy.common.transport.make_server``):

* ``GET /metadata`` -> ``{"protocol", "contract", "backend"}``
* ``POST /infer`` -> JSON observation with PNG base64 images, ``state``,
  ``prompt`` and the request ids; returns ``{"actions", "model_inference_s",
  "env_id", "episode_id", "request_id"}``
* ``POST /reset`` -> ``{"reset": true}``
"""
from __future__ import annotations

import base64
import io
import threading
from typing import Any

import numpy as np
from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse
from PIL import Image

from ..vla.pi05_policy import Pi05Policy, Pi05StreamRng

PANDA_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
MAX_IMAGE_PIXELS = 4096 * 4096
PROTOCOL = "ruabench.pi05.v1"


def panda_metadata(backend: str = "tinyinfer") -> dict[str, Any]:
    """Contract metadata for the single-arm Panda 50-step pi0.5 recipe."""
    return {
        "protocol": PROTOCOL,
        "contract": {
            "control_hz": 20,
            "execute_steps": 50,
            "clip_gripper_width": True,
            "arms": [
                {
                    "arm_id": "panda",
                    "joint_names": list(PANDA_JOINTS),
                    "hand_joint_names": [],
                    "wrist_view": "wrist",
                    "gripper_encoding": "width_m",
                }
            ],
        },
        "backend": backend,
    }


def decode_png_image(value: Any) -> np.ndarray | None:
    """Decode ``{"encoding": "png", "data": <base64>}`` into an HxWx3 uint8 RGB array."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"encoding", "data"} or value["encoding"] != "png":
        raise ValueError("image must be a PNG encoding object")
    if not isinstance(value["data"], str):
        raise TypeError("image data must be a base64 string")
    raw = base64.b64decode(value["data"], validate=True)
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError("invalid PNG data")
    width = int.from_bytes(raw[16:20], "big")
    height = int.from_bytes(raw[20:24], "big")
    if not 0 < width * height <= MAX_IMAGE_PIXELS:
        raise ValueError("image exceeds the size limit")
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape != (height, width, 3):
        raise ValueError("image must be an 8-bit RGB image")
    return rgb


def _decode_observation(payload: dict[str, Any], state_dim: int) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError("observation must be a JSON object")
    for key in ("env_id", "episode_id", "request_id", "prompt", "state"):
        if key not in payload:
            raise ValueError(f"missing observation field: {key}")
    prompt = payload["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    state = np.asarray(payload["state"], dtype=np.float32)
    if state.shape != (state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"state must contain {state_dim} finite values")
    main_rgb = decode_png_image(payload.get("main_rgb"))
    if main_rgb is None:
        raise ValueError("main_rgb is required")
    return {
        "main_rgb": main_rgb,
        "wrist_rgb": decode_png_image(payload.get("wrist_rgb")),
        "state": state,
        "prompt": prompt,
    }


def create_pi05_app(
    policy: Pi05Policy,
    metadata: dict[str, Any] | None = None,
    rng: Pi05StreamRng | None = None,
) -> FastAPI:
    """Build the FastAPI app serving ``policy`` with the RUABench pi05 protocol."""
    metadata = metadata if metadata is not None else panda_metadata()
    if rng is None:
        rng = Pi05StreamRng(policy.config.action_horizon, policy.config.action_dim)
    lock = threading.Lock()
    app = FastAPI()

    @app.get("/metadata")
    def get_metadata() -> dict[str, Any]:
        return metadata

    @app.post("/reset")
    def reset() -> dict[str, bool]:
        return {"reset": True}

    @app.post("/infer")
    def infer(payload: dict[str, Any] = Body(...)) -> JSONResponse:  # noqa: B008
        try:
            observation = _decode_observation(payload, policy.action_dim)
            ids = {key: payload[key] for key in ("env_id", "episode_id", "request_id")}
            rng_fields = {key: payload[key] for key in ("stream", "first") if key in payload}
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        try:
            with lock:
                noise = rng.noise({**ids, **rng_fields})
                result = policy.infer(observation, noise=noise)
        except Exception as exc:  # noqa: BLE001 - surface inference errors to the client
            return JSONResponse(
                status_code=500, content={"error": f"{type(exc).__name__}: {str(exc)[:2000]}"}
            )
        return JSONResponse(
            content={
                "actions": result["actions"].tolist(),
                "model_inference_s": float(result["model_inference_s"]),
                **ids,
            }
        )

    return app
