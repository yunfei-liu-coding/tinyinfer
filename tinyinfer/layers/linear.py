"""Linear and embedding layers backed by tinyops, with tensor-parallel sharding.

Every layer degenerates to the plain replicated module when ``tp_size == 1``.
With ``quantization="w8a8"`` a linear layer stores its weights as symmetric
per-output-channel int8 (``weight_q`` / ``weight_scale``) after
:meth:`LinearBase.quantize_weights` and quantizes activations per token before
each ``tinyops.linear_w8a8`` call. With ``quantization="fp8"`` weights are
symmetric per-output-channel float8 E4M3FN and activations are quantized
dynamically per token before each ``tinyops.fp8_scaled_mm`` call.
"""
from __future__ import annotations

from collections.abc import Sequence

import tinyops
import torch
from torch import nn

from ..parallel.comm import get_comm
from ..parallel.context import get_parallel

_SELF_BIAS = object()


class LinearBase(nn.Module):
    """``y = x @ weight.T + bias`` with ``weight`` shaped ``(output_size, input_size)``."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.quantization = quantization
        self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=dtype, device=device))
        self._out_dtype = self.weight.dtype
        self._device = self.weight.device
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size, dtype=dtype, device=device))
        else:
            self.bias = None
        self.register_buffer("weight_q", None, persistent=False)
        self.register_buffer("weight_scale", None, persistent=False)
        self._out_reuse = False
        self._out_cache: dict[tuple, torch.Tensor] = {}

    def enable_out_reuse(self) -> None:
        """Reuse a static output buffer for repeated same-shape calls (decode).

        Only safe for internal layers whose output is consumed within the same
        forward step (e.g. decoder layer projections); do not enable it on
        layers whose output is returned to the caller (e.g. the LM head).
        """
        self._out_reuse = True

    def _out_buffer(
        self, x_q: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor | None:
        if not self._out_reuse:
            return None
        shape = (*x_q.shape[:-1], self.output_size)
        key = (shape, out_dtype, x_q.device)
        buf = self._out_cache.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=out_dtype, device=x_q.device)
            self._out_cache[key] = buf
        return buf

    @property
    def is_quantized(self) -> bool:
        return self.weight_q is not None

    def _init_quantized_buffers(self, weight_dtype: torch.dtype) -> None:
        """Allocate quantized weight buffers for a pre-quantized checkpoint layer."""
        expected = {torch.int8: "w8a8", torch.float8_e4m3fn: "fp8"}.get(weight_dtype)
        if expected is None:
            raise ValueError(f"unsupported quantized weight dtype: {weight_dtype}")
        if self.quantization != expected:
            raise RuntimeError(
                f"checkpoint contains {expected} weights; build the model with quantization={expected!r}"
            )
        if self.is_quantized:
            if self.weight_q.dtype != weight_dtype:
                raise ValueError(
                    f"cannot load {weight_dtype} weights into a {self.weight_q.dtype} layer"
                )
            return
        self.weight_q = torch.empty(
            self.output_size, self.input_size, dtype=weight_dtype, device=self._device
        )
        self.weight_scale = torch.empty(self.output_size, dtype=torch.float32, device=self._device)
        self.weight = None

    def _prepare_weight_tensor(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        """Return the destination tensor for a checkpoint ``weight`` (float or quantized)."""
        if loaded_weight.dtype in (torch.int8, torch.float8_e4m3fn):
            self._init_quantized_buffers(loaded_weight.dtype)
            return self.weight_q
        if self.is_quantized:
            raise ValueError("cannot load a floating-point weight into a quantized layer")
        return self.weight.data

    def _prepare_scale_tensor(self) -> torch.Tensor:
        if self.quantization == "fp8":
            self._init_quantized_buffers(torch.float8_e4m3fn)
        elif self.quantization == "w8a8":
            self._init_quantized_buffers(torch.int8)
        else:
            raise RuntimeError(
                "checkpoint contains quantized weights; build the model with quantization='w8a8' or 'fp8'"
            )
        return self.weight_scale

    @staticmethod
    def _flatten_scale(loaded_scale: torch.Tensor, size: int) -> torch.Tensor:
        """Compressed-tensors stores per-channel scales as ``(N,)`` or ``(N, 1)``."""
        scale = loaded_scale.reshape(-1)
        if scale.numel() != size:
            raise ValueError(
                f"weight_scale shape mismatch: {tuple(loaded_scale.shape)} vs ({size},)"
            )
        return scale

    @torch.no_grad()
    def quantize_weights(self) -> None:
        """Convert ``weight`` to int8 (w8a8) or float8 (fp8) per-output-channel and free bf16."""
        if self.quantization not in ("w8a8", "fp8") or self.is_quantized:
            return
        if self.weight is None:
            raise RuntimeError("quantize_weights() called before loading weights")
        if self.quantization == "fp8":
            weight = self.weight.data.contiguous()
            weight_q, weight_scale = tinyops.per_token_group_quant_fp8(
                weight, group_size=weight.shape[1]
            )
            self.weight_q = weight_q
            self.weight_scale = weight_scale.reshape(-1)
        else:
            weight_q, weight_scale = tinyops.quantize_per_channel(self.weight.data.contiguous())
            self.weight_q = weight_q
            self.weight_scale = weight_scale
        self.weight = None

    def _apply_linear_fp8(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        x_2d = x.contiguous().reshape(-1, self.input_size)
        out = tinyops.fp8_scaled_mm_quant(
            x_2d,
            self.weight_q,
            self.weight_scale,
            bias,
            out_dtype=x.dtype,
        )
        return out.reshape(*x.shape[:-1], self.output_size)

    def _apply_linear(
        self, x: torch.Tensor, bias: torch.Tensor | None | object = _SELF_BIAS
    ) -> torch.Tensor:
        if bias is _SELF_BIAS:
            bias = self.bias
        if self.is_quantized:
            if self.quantization == "fp8":
                return self._apply_linear_fp8(x, bias)
            x_q, x_scale = tinyops.quantize_per_token(x.contiguous())
            return tinyops.linear_w8a8(
                x_q,
                x_scale,
                self.weight_q,
                self.weight_scale,
                bias,
                out_dtype=x.dtype,
                out=self._out_buffer(x_q, x.dtype),
            )
        return tinyops.linear(x.contiguous(), self.weight, bias)

    def _apply_linear_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        bias: torch.Tensor | None | object = _SELF_BIAS,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """W8A8 GEMM on an already-quantized activation (fused MLP path)."""
        if not self.is_quantized:
            raise RuntimeError(f"{type(self).__name__} is not quantized")
        if bias is _SELF_BIAS:
            bias = self.bias
        if out_dtype is None:
            out_dtype = self._out_dtype
        return tinyops.linear_w8a8(
            x_q,
            x_scale,
            self.weight_q,
            self.weight_scale,
            bias,
            out_dtype=out_dtype,
            out=self._out_buffer(x_q, out_dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_linear(x)

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        """Copy a replicated checkpoint tensor into ``weight`` / ``bias`` / ``weight_scale``."""
        if param_name == "weight":
            target = self._prepare_weight_tensor(loaded_weight)
            if tuple(target.shape) != tuple(loaded_weight.shape):
                raise ValueError(
                    f"weight shape mismatch: {tuple(target.shape)} vs {tuple(loaded_weight.shape)}"
                )
            target.copy_(loaded_weight)
            return
        if param_name == "weight_scale":
            self._prepare_scale_tensor().copy_(self._flatten_scale(loaded_weight, self.output_size))
            return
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
        quantization: str | None = None,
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
        super().__init__(
            input_size,
            self.output_size_per_partition,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        per = self.output_size_per_partition
        start = self.tp_rank * per
        if param_name == "weight":
            expected = (self.full_output_size, self.input_size)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(f"weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}")
            target = self._prepare_weight_tensor(loaded_weight)
            target.copy_(loaded_weight[start : start + per])
        elif param_name == "weight_scale":
            scale = self._flatten_scale(loaded_weight, self.full_output_size)
            self._prepare_scale_tensor().copy_(scale[start : start + per])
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
        out = self._apply_linear(x)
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
        quantization: str | None = None,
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
        super().__init__(
            self.input_size_per_partition,
            output_size,
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        if param_name == "weight":
            expected = (self.output_size, self.full_input_size)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(f"weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}")
            per = self.input_size_per_partition
            start = self.tp_rank * per
            target = self._prepare_weight_tensor(loaded_weight)
            target.copy_(loaded_weight[:, start : start + per])
        elif param_name == "weight_scale":
            self._prepare_scale_tensor().copy_(self._flatten_scale(loaded_weight, self.output_size))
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
        out = self._apply_linear(x, local_bias)
        if self.tp_size > 1 and self.reduce_results:
            out = get_comm().all_reduce(out, op="sum")
        if self.bias is not None and self.tp_size > 1:
            out = out + self.bias
        return out

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """W8A8 path for an already-quantized activation (fused SwiGLU MLP)."""
        local_bias = self.bias if self.tp_size == 1 else None
        out = self._apply_linear_quantized(x_q, x_scale, local_bias, out_dtype)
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
        quantization: str | None = None,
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
        super().__init__(
            input_size,
            sum(self.output_sizes),
            bias=bias,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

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
        target = self._prepare_weight_tensor(loaded_weight)
        target[start:end].copy_(loaded_weight[start_full : start_full + per])

    def load_scale_shard(self, shard_id: int, loaded_scale: torch.Tensor) -> None:
        if shard_id < 0 or shard_id >= len(self.full_output_sizes):
            raise ValueError(f"shard_id {shard_id} out of range for {len(self.full_output_sizes)} shards")
        full_size = self.full_output_sizes[shard_id]
        scale = self._flatten_scale(loaded_scale, full_size)
        per = full_size // self.tp_size
        start_full = self.tp_rank * per
        start, end = self.shard_range(shard_id)
        self._prepare_scale_tensor()[start:end].copy_(scale[start_full : start_full + per])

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
        out = self._apply_linear(x)
        if self.gather_output and self.tp_size > 1:
            out = get_comm().all_gather(out, dim=-1)
        return out

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """W8A8 path on an already-quantized activation (shared input quantization)."""
        if not self.is_quantized:
            raise RuntimeError(f"{type(self).__name__} is not quantized")
        out = self._apply_linear_quantized(x_q, x_scale, self.bias, out_dtype)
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
        quantization: str | None = None,
    ) -> None:
        super().__init__(
            hidden_size,
            vocab_size,
            bias=False,
            gather_output=True,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """W8A8 path on an already-quantized activation (fused final norm + quant)."""
        out = self._apply_linear_quantized(x_q, x_scale, None, out_dtype)
        if self.gather_output and self.tp_size > 1:
            out = get_comm().all_gather(out, dim=-1)
        return out
