"""Streaming safetensors loading helpers."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator

import torch
from safetensors import safe_open


def resolve_safetensors_files(model_path: str) -> list[str]:
    """Return the checkpoint's safetensors files in deterministic order."""
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return [os.path.join(model_path, name) for name in sorted(set(weight_map.values()))]
    files = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files under {model_path}")
    return [os.path.join(model_path, name) for name in files]


def iter_safetensors(model_path: str) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, cpu_tensor)`` one tensor at a time from mmap-backed files."""
    for path in resolve_safetensors_files(model_path):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                yield name, f.get_tensor(name)


def list_checkpoint_keys(model_path: str) -> list[str]:
    """List every tensor name in the checkpoint without reading tensor data."""
    keys: list[str] = []
    for path in resolve_safetensors_files(model_path):
        with safe_open(path, framework="pt", device="cpu") as f:
            keys.extend(f.keys())
    return keys


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Copy a checkpoint tensor into a parameter, checking the shape first."""
    if tuple(param.shape) != tuple(loaded_weight.shape):
        raise ValueError(
            f"shape mismatch: param {tuple(param.shape)} vs weight {tuple(loaded_weight.shape)}"
        )
    param.copy_(loaded_weight)
