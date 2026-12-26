"""Parallel rank layout for tensor parallelism (TP) and pipeline parallelism (PP)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelContext:
    tp_rank: int = 0
    tp_size: int = 1
    pp_rank: int = 0
    pp_size: int = 1

    def __post_init__(self) -> None:
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {self.tp_size}")
        if self.pp_size < 1:
            raise ValueError(f"pp_size must be >= 1, got {self.pp_size}")
        if not (0 <= self.tp_rank < self.tp_size):
            raise ValueError(f"tp_rank {self.tp_rank} outside [0, {self.tp_size})")
        if not (0 <= self.pp_rank < self.pp_size):
            raise ValueError(f"pp_rank {self.pp_rank} outside [0, {self.pp_size})")

    @property
    def is_first_rank(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_rank(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    def layer_range(self, num_layers: int) -> tuple[int, int]:
        """Contiguous layer range ``[start, end)`` owned by this PP stage."""
        if num_layers % self.pp_size != 0:
            raise ValueError(f"num_layers={num_layers} not divisible by pp_size={self.pp_size}")
        per_stage = num_layers // self.pp_size
        start = self.pp_rank * per_stage
        return start, start + per_stage


_CONTEXT = ParallelContext()


def get_parallel() -> ParallelContext:
    return _CONTEXT


def set_parallel(context: ParallelContext) -> None:
    global _CONTEXT
    _CONTEXT = context
