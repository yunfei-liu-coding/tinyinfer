"""Collective communication backend abstraction (local no-op + gloo)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

_REDUCE_OPS = ("sum", "max", "min")


class CommBackend(ABC):
    """Collective ops over the default process group (TP group when pp_size == 1)."""

    rank: int = 0
    world_size: int = 1

    @abstractmethod
    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        """In-place reduce across ranks; returns ``tensor``."""

    @abstractmethod
    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Concatenate equally-shaped tensors from every rank along ``dim``."""

    @abstractmethod
    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """In-place broadcast from ``src``; returns ``tensor``."""

    @abstractmethod
    def send(self, tensor: torch.Tensor, dst: int, tag: int = 0) -> None:
        """Send ``tensor`` to rank ``dst``."""

    @abstractmethod
    def recv(self, tensor: torch.Tensor, src: int, tag: int = 0) -> torch.Tensor:
        """Receive into ``tensor`` from rank ``src``; returns ``tensor``."""

    @abstractmethod
    def barrier(self) -> None:
        """Block until every rank reaches the barrier."""

    def close(self) -> None:
        """Release process-group resources (no-op for single-rank)."""


class LocalCommBackend(CommBackend):
    """Single-rank no-op backend used for tp = pp = 1."""

    rank = 0
    world_size = 1

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        return tensor

    def send(self, tensor: torch.Tensor, dst: int, tag: int = 0) -> None:
        return None

    def recv(self, tensor: torch.Tensor, src: int, tag: int = 0) -> torch.Tensor:
        return tensor

    def barrier(self) -> None:
        return None


class GlooCommBackend(CommBackend):
    """``torch.distributed`` backend using gloo (works on Windows CPU tensors)."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        init_method: str = "env://",
        backend: str = "gloo",
    ) -> None:
        import torch.distributed as dist

        self.rank = int(rank)
        self.world_size = int(world_size)
        self._dist = dist
        self._initialized_here = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method=init_method,
                rank=self.rank,
                world_size=self.world_size,
            )
            self._initialized_here = True
        self._group = dist.group.WORLD

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        if op not in _REDUCE_OPS:
            raise ValueError(f"unsupported reduce op: {op}")
        reduce_op = {
            "sum": self._dist.ReduceOp.SUM,
            "max": self._dist.ReduceOp.MAX,
            "min": self._dist.ReduceOp.MIN,
        }[op]
        self._dist.all_reduce(tensor, op=reduce_op, group=self._group)
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        tensor = tensor.contiguous()
        gathered = [torch.empty_like(tensor) for _ in range(self.world_size)]
        self._dist.all_gather(gathered, tensor, group=self._group)
        return torch.cat(gathered, dim=dim)

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        self._dist.broadcast(tensor, src=src, group=self._group)
        return tensor

    def send(self, tensor: torch.Tensor, dst: int, tag: int = 0) -> None:
        self._dist.send(tensor.contiguous(), dst=dst, group=self._group, tag=tag)

    def recv(self, tensor: torch.Tensor, src: int, tag: int = 0) -> torch.Tensor:
        self._dist.recv(tensor, src=src, group=self._group, tag=tag)
        return tensor

    def barrier(self) -> None:
        if self.world_size > 1:
            self._dist.barrier(group=self._group)

    def close(self) -> None:
        if self._initialized_here and self._dist.is_initialized():
            self._dist.destroy_process_group()
        self._initialized_here = False


_COMM: CommBackend = LocalCommBackend()


def get_comm() -> CommBackend:
    return _COMM


def set_comm(comm: CommBackend) -> None:
    global _COMM
    _COMM = comm


def init_comm(
    rank: int,
    world_size: int,
    init_method: str = "env://",
    backend: str = "gloo",
) -> CommBackend:
    """Create a distributed comm backend and install it as the global comm."""
    if world_size == 1:
        comm: CommBackend = LocalCommBackend()
    else:
        comm = GlooCommBackend(rank, world_size, init_method=init_method, backend=backend)
    set_comm(comm)
    return comm
