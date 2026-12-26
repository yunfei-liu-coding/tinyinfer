"""Generate a pi0.5 reference sample with openpi (JAX) for tinyinfer tests.

Run with the openpi virtualenv (has ``jax`` / ``orbax``):

    python tools/gen_pi05_reference.py \
        --openpi-src <...>/upstream_deps/openpi/src \
        --checkpoint <...>/panda_gripper/pi05 \
        --output d:/work2027/models/pi05-rbench-panda/ref.npz

The npz stores one deterministic observation (two camera frames, state,
prompt), the fixed noise, the transformed model inputs and the openpi
reference actions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-src", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.openpi_src))
    import jax
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    policy = create_trained_policy(get_config("pi05_rbench_panda"), args.checkpoint)

    rng = np.random.default_rng(1234)
    main_rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    wrist_rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    state = np.array([0.1, -0.6, 0.05, -2.3, 0.02, 1.6, 0.7, 0.06], dtype=np.float32)
    prompt = "pick up the red cube and place it in the bowl"
    noise = np.random.default_rng(7).standard_normal((50, 32)).astype(np.float32)

    obs = {
        "observation/image": main_rgb,
        "observation/wrist_image": wrist_rgb,
        "observation/state": state,
        "prompt": prompt,
    }

    # Reproduce Policy.infer's input transform to capture the exact model inputs.
    inputs = jax.tree.map(lambda x: x, obs)
    inputs = policy._input_transform(inputs)

    out = policy.infer(obs, noise=noise)
    actions = np.asarray(out["actions"], dtype=np.float32)
    print("actions", actions.shape, actions.dtype, float(actions.min()), float(actions.max()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        main_rgb=main_rgb,
        wrist_rgb=wrist_rgb,
        state=state,
        prompt=np.array(prompt),
        noise=noise,
        resized_main=np.asarray(inputs["image"]["base_0_rgb"]),
        resized_wrist=np.asarray(inputs["image"]["left_wrist_0_rgb"]),
        state_norm32=np.asarray(inputs["state"], dtype=np.float32),
        tokenized_prompt=np.asarray(inputs["tokenized_prompt"], dtype=np.int32),
        tokenized_prompt_mask=np.asarray(inputs["tokenized_prompt_mask"], dtype=bool),
        actions=actions,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
