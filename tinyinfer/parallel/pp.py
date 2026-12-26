"""Pipeline-parallel helpers: layer splitting and inter-stage tensor proxy."""
from __future__ import annotations

from collections.abc import Iterator, Mapping

import torch


class PPProxyTensors:
    """Dict-like container passed between pipeline stages (sglang convention)."""

    def __init__(self, tensors: Mapping[str, torch.Tensor] | None = None) -> None:
        self.tensors: dict[str, torch.Tensor] = dict(tensors) if tensors is not None else {}

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.tensors[key]

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        self.tensors[key] = value

    def __contains__(self, key: object) -> bool:
        return key in self.tensors

    def __iter__(self) -> Iterator[str]:
        return iter(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)

    def keys(self):
        return self.tensors.keys()

    def items(self):
        return self.tensors.items()

    def values(self):
        return self.tensors.values()

    def get(self, key: str, default: torch.Tensor | None = None) -> torch.Tensor | None:
        return self.tensors.get(key, default)

    def to(self, device: torch.device | str) -> PPProxyTensors:
        return PPProxyTensors({key: value.to(device) for key, value in self.tensors.items()})

    def __repr__(self) -> str:
        return f"PPProxyTensors(keys={list(self.tensors)})"


def make_pp_layers(num_layers: int, pp_size: int, pp_rank: int) -> list[int]:
    """Contiguous layer ids owned by ``pp_rank`` (requires an equal split)."""
    if pp_size < 1:
        raise ValueError(f"pp_size must be >= 1, got {pp_size}")
    if not (0 <= pp_rank < pp_size):
        raise ValueError(f"pp_rank {pp_rank} outside [0, {pp_size})")
    if num_layers % pp_size != 0:
        raise ValueError(f"num_layers={num_layers} not divisible by pp_size={pp_size}")
    per_stage = num_layers // pp_size
    start = pp_rank * per_stage
    return list(range(start, start + per_stage))
