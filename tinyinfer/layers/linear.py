"""Linear and embedding layers backed by tinyops, with tensor-parallel sharding.

Every layer degenerates to the plain replicated module when ``tp_size == 1``.
"""
from __future__ import annotations

from collections.abc import Sequence

import tinyops
import torch
from torch import nn

from ..parallel.comm import get_comm
from ..parallel.context import get_parallel


class LinearBase(nn.Module):
    """``y = x @ weight.T + bias`` with ``weight`` shaped ``(output_size, input_size)``."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size, dtype=dtype, device=device))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.linear(x.contiguous(), self.weight, self.bias)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        """Copy a replicated checkpoint tensor into ``weight`` / ``bias``."""
        param = getattr(self, param_name, None)
        if param is None:
            raise KeyError(f"unknown parameter {param_name!r} for {type(self).__name__}")
        if tuple(param.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                f"{param_name} shape mismatch: {tuple(param.shape)} vs {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)


class ReplicatedLinear(LinearBase):
    pass


class ColumnParallelLinear(LinearBase):
    """Column-parallel linear: output rows are split across TP ranks."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        gather_output: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        ctx = get_parallel()
        self.tp_rank = ctx.tp_rank
        self.tp_size = ctx.tp_size
        self.full_output_size = int(output_size)
        if self.full_output_size % self.tp_size != 0:
            raise ValueError(
                f"output_size {output_size} not divisible by tp_size {self.tp_size}"
            )
        self.output_size_per_partition = self.full_output_size // self.tp_size
        self.gather_output = gather_output
        super().__init__(input_size, self.output_size_per_partition, bias=bias, dtype=dtype, device=device)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        per = self.output_size_per_partition
        start = self.tp_rank * per
        if param_name == "weight":
            expected = (self.full_output_size, self.input_size)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(f"weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}")
            self.weight.data.copy_(loaded_weight[start : start + per])
        elif param_name == "bias":
            if self.bias is None:
                raise KeyError("bias is not defined")
            if tuple(loaded_weight.shape) != (self.full_output_size,):
                raise ValueError(
                    f"bias shape mismatch: {tuple(loaded_weight.shape)} vs ({self.full_output_size},)"
                )
            self.bias.data.copy_(loaded_weight[start : start + per])
        else:
            raise KeyError(f"unknown parameter {param_name!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = tinyops.linear(x.contiguous(), self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = get_comm().all_gather(out, dim=-1)
        return out


class RowParallelLinear(LinearBase):
    """Row-parallel linear: input columns are split, outputs are all-reduced."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        reduce_results: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        ctx = get_parallel()
        self.tp_rank = ctx.tp_rank
        self.tp_size = ctx.tp_size
        self.full_input_size = int(input_size)
        if self.full_input_size % self.tp_size != 0:
            raise ValueError(
                f"input_size {input_size} not divisible by tp_size {self.tp_size}"
            )
        self.input_size_per_partition = self.full_input_size // self.tp_size
        self.reduce_results = reduce_results
        super().__init__(self.input_size_per_partition, output_size, bias=bias, dtype=dtype, device=device)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        if param_name == "weight":
            expected = (self.output_size, self.full_input_size)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(f"weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}")
            per = self.input_size_per_partition
            start = self.tp_rank * per
            self.weight.data.copy_(loaded_weight[:, start : start + per])
        elif param_name == "bias":
            if self.bias is None:
                raise KeyError("bias is not defined")
            if tuple(loaded_weight.shape) != (self.output_size,):
                raise ValueError(
                    f"bias shape mismatch: {tuple(loaded_weight.shape)} vs ({self.output_size},)"
                )
            self.bias.data.copy_(loaded_weight)
        else:
            raise KeyError(f"unknown parameter {param_name!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The bias is added once after the reduction to avoid counting it per rank.
        local_bias = self.bias if self.tp_size == 1 else None
        out = tinyops.linear(x.contiguous(), self.weight, local_bias)
        if self.tp_size > 1 and self.reduce_results:
            out = get_comm().all_reduce(out, op="sum")
        if self.bias is not None and self.tp_size > 1:
            out = out + self.bias
        return out


class MergedColumnParallelLinear(LinearBase):
    """Linear over concatenated output shards stored as one merged weight.

    Checkpoint tensors for each shard are copied into ``weight`` by
    :meth:`load_shard`; with TP each shard is split evenly across ranks and the
    forward pass runs a single local GEMM on the merged local rows.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: Sequence[int],
        bias: bool = False,
        gather_output: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        ctx = get_parallel()
        self.tp_rank = ctx.tp_rank
        self.tp_size = ctx.tp_size
        self.gather_output = gather_output
        self.full_output_sizes = tuple(int(size) for size in output_sizes)
        for size in self.full_output_sizes:
            if size % self.tp_size != 0:
                raise ValueError(f"shard size {size} not divisible by tp_size {self.tp_size}")
        self.output_sizes = tuple(size // self.tp_size for size in self.full_output_sizes)
        super().__init__(input_size, sum(self.output_sizes), bias=bias, dtype=dtype, device=device)

    def shard_range(self, shard_id: int) -> tuple[int, int]:
        if shard_id < 0 or shard_id >= len(self.output_sizes):
            raise ValueError(f"shard_id {shard_id} out of range for {len(self.output_sizes)} shards")
        start = sum(self.output_sizes[:shard_id])
        return start, start + self.output_sizes[shard_id]

    def load_shard(self, shard_id: int, loaded_weight: torch.Tensor) -> None:
        if shard_id < 0 or shard_id >= len(self.full_output_sizes):
            raise ValueError(f"shard_id {shard_id} out of range for {len(self.full_output_sizes)} shards")
        full_size = self.full_output_sizes[shard_id]
        expected = (full_size, self.input_size)
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(
                f"shard {shard_id} shape mismatch: {tuple(loaded_weight.shape)} vs {expected}"
            )
        per = full_size // self.tp_size
        start_full = self.tp_rank * per
        start, end = self.shard_range(shard_id)
        self.weight.data[start:end].copy_(loaded_weight[start_full : start_full + per])

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        if param_name != "bias":
            raise KeyError(f"unknown parameter {param_name!r}; use load_shard() for weights")
        if self.bias is None:
            raise KeyError("bias is not defined")
        full_total = sum(self.full_output_sizes)
        if tuple(loaded_weight.shape) != (full_total,):
            raise ValueError(f"bias shape mismatch: {tuple(loaded_weight.shape)} vs ({full_total},)")
        offset = 0
        for shard_id, full_size in enumerate(self.full_output_sizes):
            per = full_size // self.tp_size
            start_full = offset + self.tp_rank * per
            start, end = self.shard_range(shard_id)
            self.bias.data[start:end].copy_(loaded_weight[start_full : start_full + per])
            offset += full_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = tinyops.linear(x.contiguous(), self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = get_comm().all_gather(out, dim=-1)
        return out


class Embedding(nn.Module):
    """Token embedding lookup backed by ``tinyops.embedding``."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=dtype, device=device))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return tinyops.embedding(self.weight, input_ids)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        param = getattr(self, param_name, None)
        if param is None:
            raise KeyError(f"unknown parameter {param_name!r}")
        if tuple(param.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                f"{param_name} shape mismatch: {tuple(param.shape)} vs {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)


class VocabParallelEmbedding(Embedding):
    """Embedding table split along the vocabulary dimension across TP ranks."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        ctx = get_parallel()
        self.tp_rank = ctx.tp_rank
        self.tp_size = ctx.tp_size
        self.full_num_embeddings = int(num_embeddings)
        if self.full_num_embeddings % self.tp_size != 0:
            raise ValueError(
                f"vocab_size {num_embeddings} not divisible by tp_size {self.tp_size}"
            )
        self.vocab_per_partition = self.full_num_embeddings // self.tp_size
        self.vocab_start = self.tp_rank * self.vocab_per_partition
        self.vocab_end = self.vocab_start + self.vocab_per_partition
        super().__init__(self.vocab_per_partition, embedding_dim, dtype=dtype, device=device)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        if param_name != "weight":
            raise KeyError(f"unknown parameter {param_name!r}")
        expected = (self.full_num_embeddings, self.embedding_dim)
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(f"weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}")
        self.weight.data.copy_(loaded_weight[self.vocab_start : self.vocab_end])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return tinyops.embedding(self.weight, input_ids)
        masked_ids = input_ids - self.vocab_start
        valid = (masked_ids >= 0) & (masked_ids < self.vocab_per_partition)
        safe_ids = torch.where(valid, masked_ids, torch.zeros_like(masked_ids))
        out = tinyops.embedding(self.weight, safe_ids)
        out = out * valid.unsqueeze(-1).to(out.dtype)
        return get_comm().all_reduce(out, op="sum")


class ParallelLMHead(ColumnParallelLinear):
    """Vocabulary-parallel output projection that gathers logits on every rank."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            hidden_size,
            vocab_size,
            bias=False,
            gather_output=True,
            dtype=dtype,
            device=device,
        )
