"""GatedDeltaNet (linear attention) layer for Qwen3.5."""
from __future__ import annotations

from typing import TYPE_CHECKING

import tinyops
import torch
from torch import nn

from ..cache.gdn_state_pool import GDNStatePool
from ..config import ModelConfig
from ..parallel.context import get_parallel
from .linear import MergedColumnParallelLinear, RowParallelLinear
from .norm import RMSNormGated

if TYPE_CHECKING:
    from ..executor.forward_batch import ForwardBatch


class _GDNInputProjection(MergedColumnParallelLinear):
    """``in_proj_qkvz`` merged projection with head-aware TP sharding.

    Shard 0 holds ``[q | k | v]`` rows; with TP each of q/k/v is split by its
    own head count (q/k use key heads, v uses value heads).  Shard 1 (``z``) is
    split evenly by value heads.
    """

    def __init__(
        self,
        hidden_size: int,
        full_key_dim: int,
        full_value_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        self._full_key_dim = full_key_dim
        self._full_value_dim = full_value_dim
        super().__init__(
            hidden_size,
            [2 * full_key_dim + full_value_dim, full_value_dim],
            dtype=dtype,
            device=device,
            quantization=quantization,
        )

    def _local_rows(self, tensor: torch.Tensor, shard_id: int) -> torch.Tensor:
        """Select this rank's q/k/v (shard 0) or z (shard 1) rows."""
        key_per = self._full_key_dim // self.tp_size
        value_per = self._full_value_dim // self.tp_size
        if shard_id == 0:
            q_start = self.tp_rank * key_per
            k_start = self._full_key_dim + q_start
            v_start = 2 * self._full_key_dim + self.tp_rank * value_per
            return torch.cat(
                [
                    tensor[q_start : q_start + key_per],
                    tensor[k_start : k_start + key_per],
                    tensor[v_start : v_start + value_per],
                ],
                dim=0,
            )
        if shard_id == 1:
            start_full = self.tp_rank * value_per
            return tensor[start_full : start_full + value_per]
        raise ValueError(f"shard_id {shard_id} out of range for 2 shards")

    def _full_shard_rows(self, shard_id: int) -> int:
        if shard_id == 0:
            return 2 * self._full_key_dim + self._full_value_dim
        if shard_id == 1:
            return self._full_value_dim
        raise ValueError(f"shard_id {shard_id} out of range for 2 shards")

    def load_shard(self, shard_id: int, loaded_weight: torch.Tensor) -> None:
        expected = (self._full_shard_rows(shard_id), self.input_size)
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(
                f"shard {shard_id} shape mismatch: {tuple(loaded_weight.shape)} vs {expected}"
            )
        start, end = self.shard_range(shard_id)
        target = self._prepare_weight_tensor(loaded_weight)
        target[start:end].copy_(self._local_rows(loaded_weight, shard_id))

    def load_scale_shard(self, shard_id: int, loaded_scale: torch.Tensor) -> None:
        scale = self._flatten_scale(loaded_scale, self._full_shard_rows(shard_id))
        start, end = self.shard_range(shard_id)
        self._prepare_scale_tensor()[start:end].copy_(self._local_rows(scale, shard_id))


class DepthwiseConv1d(nn.Module):
    """Holds the depthwise causal conv1d weight ``(channels, 1, kernel)``."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size, dtype=dtype, device=device))


class Qwen3_5GatedDeltaNet(nn.Module):
    """Qwen3.5 GatedDeltaNet layer (conv1d + gated delta rule + gated RMSNorm)."""

    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
        quantization: str | None = None,
    ) -> None:
        super().__init__()
        ctx = get_parallel()
        self.layer_id = layer_id
        self.tp_rank = ctx.tp_rank
        self.tp_size = ctx.tp_size
        if (
            config.linear_num_key_heads % self.tp_size != 0
            or config.linear_num_value_heads % self.tp_size != 0
        ):
            raise ValueError(
                f"GDN heads ({config.linear_num_key_heads} key / "
                f"{config.linear_num_value_heads} value) not divisible by tp_size {self.tp_size}"
            )
        self._full_key_dim = config.gdn_key_dim
        self._full_value_dim = config.gdn_value_dim
        self.num_k_heads = config.linear_num_key_heads // self.tp_size
        self.num_v_heads = config.linear_num_value_heads // self.tp_size
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.l2norm_eps = 1e-6
        self.scale = self.head_k_dim**-0.5

        self.conv1d = DepthwiseConv1d(
            self.conv_dim, self.conv_kernel_size, dtype=dtype, device=device
        )
        # Merged projections: in_proj_qkvz = [qkv | z], in_proj_ba = [b | a].
        self.in_proj_qkvz = _GDNInputProjection(
            config.hidden_size,
            self._full_key_dim,
            self._full_value_dim,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.in_proj_ba = MergedColumnParallelLinear(
            config.hidden_size,
            [config.linear_num_value_heads, config.linear_num_value_heads],
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        # Decay parameters stay float32 (exact upcast of the bf16 checkpoint values).
        self.A_log = nn.Parameter(
            torch.empty(self.num_v_heads, dtype=torch.float32, device=device)
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.num_v_heads, dtype=torch.float32, device=device)
        )
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, dtype=dtype, device=device)
        self.out_proj = RowParallelLinear(
            self._full_value_dim,
            config.hidden_size,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.state_pool: GDNStatePool | None = None
        # W8A8 only: one int8 GEMM serves both projections (built lazily on first use).
        self._qkvz_rows = self.conv_dim + self.value_dim
        self._merged_weight_q: torch.Tensor | None = None
        self._merged_weight_scale: torch.Tensor | None = None
        self._merged_out_cache: dict[tuple, torch.Tensor] = {}

    def _merged_out_buffer(
        self, num_tokens: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Static output buffer for the merged W8A8 projection (same-shape reuse)."""
        key = (num_tokens, dtype, device)
        buf = self._merged_out_cache.get(key)
        if buf is None:
            assert self._merged_weight_q is not None
            buf = torch.empty(
                (num_tokens, self._merged_weight_q.shape[0]), dtype=dtype, device=device
            )
            self._merged_out_cache[key] = buf
        return buf

    def _merge_quantized_proj(self) -> None:
        """Pack the quantized qkvz and ba projections into one int8 weight buffer."""
        qkvz, ba = self.in_proj_qkvz, self.in_proj_ba
        assert qkvz.weight_q is not None and ba.weight_q is not None
        assert qkvz.weight_scale is not None and ba.weight_scale is not None
        weight_q = torch.cat([qkvz.weight_q, ba.weight_q], dim=0)
        weight_scale = torch.cat([qkvz.weight_scale, ba.weight_scale], dim=0)
        qkvz.weight_q = weight_q[: self._qkvz_rows]
        qkvz.weight_scale = weight_scale[: self._qkvz_rows]
        ba.weight_q = weight_q[self._qkvz_rows :]
        ba.weight_scale = weight_scale[self._qkvz_rows :]
        self._merged_weight_q = weight_q
        self._merged_weight_scale = weight_scale

    def load_weight(self, param_name: str, loaded_weight: torch.Tensor) -> None:
        """Load GDN-specific checkpoint tensors with head-aware TP slicing."""
        key_per = self._full_key_dim // self.tp_size
        value_per = self._full_value_dim // self.tp_size
        if param_name == "conv1d.weight":
            full_conv_dim = 2 * self._full_key_dim + self._full_value_dim
            expected = (full_conv_dim, 1, self.conv_kernel_size)
            if tuple(loaded_weight.shape) != expected:
                raise ValueError(
                    f"conv1d.weight shape mismatch: {tuple(loaded_weight.shape)} vs {expected}"
                )
            q_start = self.tp_rank * key_per
            k_start = self._full_key_dim + q_start
            v_start = 2 * self._full_key_dim + self.tp_rank * value_per
            local = torch.cat(
                [
                    loaded_weight[q_start : q_start + key_per],
                    loaded_weight[k_start : k_start + key_per],
                    loaded_weight[v_start : v_start + value_per],
                ],
                dim=0,
            )
            self.conv1d.weight.data.copy_(local)
        elif param_name in ("A_log", "dt_bias"):
            full_heads = self.num_v_heads * self.tp_size
            if tuple(loaded_weight.shape) != (full_heads,):
                raise ValueError(
                    f"{param_name} shape mismatch: {tuple(loaded_weight.shape)} vs ({full_heads},)"
                )
            start = self.tp_rank * self.num_v_heads
            getattr(self, param_name).data.copy_(loaded_weight[start : start + self.num_v_heads])
        elif param_name == "norm.weight":
            if tuple(loaded_weight.shape) != (self.head_v_dim,):
                raise ValueError(
                    f"norm.weight shape mismatch: {tuple(loaded_weight.shape)} vs ({self.head_v_dim},)"
                )
            self.norm.weight.data.copy_(loaded_weight)
        else:
            raise KeyError(f"unknown parameter {param_name!r}")

    def _write_prefill_conv_state(
        self,
        conv_state: torch.Tensor,
        mixed_qkv: torch.Tensor,
        forward_batch: ForwardBatch,
        row_offset: int,
    ) -> None:
        """Store the last ``K - 1`` raw conv inputs of each prefill sequence."""
        k_state = self.conv_kernel_size - 1
        cu_seqlens = forward_batch.cu_seqlens_q.tolist()
        for seq_idx in range(forward_batch.num_prefill_seqs):
            start, end = cu_seqlens[seq_idx], cu_seqlens[seq_idx + 1]
            seq = mixed_qkv[start:end]
            length = end - start
            if length >= k_state:
                tail = seq[-k_state:]
            else:
                tail = torch.zeros(
                    (k_state, self.conv_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device
                )
                tail[k_state - length :] = seq
            slot = int(forward_batch.req_slots[row_offset + seq_idx])
            conv_state[slot].copy_(tail.t())

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        x_q: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.state_pool is None:
            raise RuntimeError("GDN state pool is not bound; call model.bind_cache() first")
        num_tokens = hidden_states.shape[0]
        if self.in_proj_qkvz.is_quantized:
            # W8A8: one quantize + one int8 GEMM serves both qkvz and ba.
            if self._merged_weight_q is None:
                self._merge_quantized_proj()
            if x_q is None or x_scale is None:
                x_q, x_scale = tinyops.quantize_per_token(hidden_states.contiguous())
            merged = tinyops.linear_w8a8(
                x_q,
                x_scale,
                self._merged_weight_q,
                self._merged_weight_scale,
                None,
                out_dtype=hidden_states.dtype,
                out=self._merged_out_buffer(
                    num_tokens, hidden_states.dtype, hidden_states.device
                ),
            )
            qkvz = merged[:, : self._qkvz_rows]
            ba = merged[:, self._qkvz_rows :]
        else:
            qkvz = self.in_proj_qkvz(hidden_states)
            ba = self.in_proj_ba(hidden_states)
        mixed_qkv, z = qkvz.split((self.conv_dim, self.value_dim), dim=-1)
        b, a = ba.split((self.num_v_heads, self.num_v_heads), dim=-1)
        mixed_qkv = mixed_qkv.contiguous()
        a = a.contiguous()
        b = b.contiguous()
        z = z.reshape(num_tokens, self.num_v_heads, self.head_v_dim).contiguous()

        conv_state, rec_state = self.state_pool.layer_state(self.layer_id)
        conv_weight = self.conv1d.weight
        split_sizes = (self.key_dim, self.key_dim, self.value_dim)
        num_decode = forward_batch.num_decode_seqs
        num_prefill = forward_batch.num_prefill_seqs

        if num_prefill == 0:
            # Decode-only: conv state pool + GDN state pool, no output assembly copies.
            q, k, v = tinyops.causal_conv_decode(
                mixed_qkv,
                conv_state,
                conv_weight,
                split_sizes,
                "silu",
                state_indices=forward_batch.req_slots,
            )
            q = q.view(num_tokens, self.num_k_heads, self.head_k_dim)
            k = k.view(num_tokens, self.num_k_heads, self.head_k_dim)
            v = v.view(num_tokens, self.num_v_heads, self.head_v_dim)
            # Decode uses the padded 4-D layout with a single step per sequence.
            out_dec, _ = tinyops.attention_gdn(
                q.unsqueeze(1),
                k.unsqueeze(1),
                v.unsqueeze(1),
                a.unsqueeze(1),
                b.unsqueeze(1),
                self.A_log,
                self.dt_bias,
                scale=self.scale,
                use_qk_l2norm=True,
                l2norm_eps=self.l2norm_eps,
                initial_state=rec_state,
                state_indices=forward_batch.req_slots,
            )
            out = out_dec.squeeze(1)
        elif num_decode == 0:
            # Prefill-only: ragged causal_conv + GDN cu_seqlens path, no assembly copies.
            qp, kp, vp = tinyops.causal_conv(
                mixed_qkv,
                conv_weight,
                split_sizes,
                "silu",
                cu_seqlens=forward_batch.cu_seqlens_q,
            )
            self._write_prefill_conv_state(conv_state, mixed_qkv, forward_batch, 0)
            q = qp.view(num_tokens, self.num_k_heads, self.head_k_dim)
            k = kp.view(num_tokens, self.num_k_heads, self.head_k_dim)
            v = vp.view(num_tokens, self.num_v_heads, self.head_v_dim)
            output_state = torch.empty(
                (num_prefill, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            out, _ = tinyops.attention_gdn(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                scale=self.scale,
                use_qk_l2norm=True,
                l2norm_eps=self.l2norm_eps,
                output_state=output_state,
                cu_seqlens=forward_batch.cu_seqlens_q,
            )
            rec_state[forward_batch.req_slots.to(torch.int64)] = output_state
        else:
            # Mixed batch: decode rows first, then ragged prefill rows.
            q = torch.empty(
                (num_tokens, self.key_dim), dtype=hidden_states.dtype, device=hidden_states.device
            )
            k = torch.empty(
                (num_tokens, self.key_dim), dtype=hidden_states.dtype, device=hidden_states.device
            )
            v = torch.empty(
                (num_tokens, self.value_dim), dtype=hidden_states.dtype, device=hidden_states.device
            )
            qd, kd, vd = tinyops.causal_conv_decode(
                mixed_qkv[:num_decode],
                conv_state,
                conv_weight,
                split_sizes,
                "silu",
                state_indices=forward_batch.req_slots[:num_decode],
            )
            q[:num_decode] = qd
            k[:num_decode] = kd
            v[:num_decode] = vd
            prefill_qkv = mixed_qkv[num_decode:]
            qp, kp, vp = tinyops.causal_conv(
                prefill_qkv,
                conv_weight,
                split_sizes,
                "silu",
                cu_seqlens=forward_batch.cu_seqlens_q,
            )
            q[num_decode:] = qp
            k[num_decode:] = kp
            v[num_decode:] = vp
            self._write_prefill_conv_state(conv_state, prefill_qkv, forward_batch, num_decode)

            q = q.view(num_tokens, self.num_k_heads, self.head_k_dim)
            k = k.view(num_tokens, self.num_k_heads, self.head_k_dim)
            v = v.view(num_tokens, self.num_v_heads, self.head_v_dim)

            out = torch.empty(
                (num_tokens, self.num_v_heads, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            out_dec, _ = tinyops.attention_gdn(
                q[:num_decode].unsqueeze(1),
                k[:num_decode].unsqueeze(1),
                v[:num_decode].unsqueeze(1),
                a[:num_decode].unsqueeze(1),
                b[:num_decode].unsqueeze(1),
                self.A_log,
                self.dt_bias,
                scale=self.scale,
                use_qk_l2norm=True,
                l2norm_eps=self.l2norm_eps,
                initial_state=rec_state,
                state_indices=forward_batch.req_slots[:num_decode],
            )
            out[:num_decode] = out_dec.squeeze(1)
            output_state = torch.empty(
                (num_prefill, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            out_pre, _ = tinyops.attention_gdn(
                q[num_decode:],
                k[num_decode:],
                v[num_decode:],
                a[num_decode:],
                b[num_decode:],
                self.A_log,
                self.dt_bias,
                scale=self.scale,
                use_qk_l2norm=True,
                l2norm_eps=self.l2norm_eps,
                output_state=output_state,
                cu_seqlens=forward_batch.cu_seqlens_q,
            )
            out[num_decode:] = out_pre
            slots = forward_batch.req_slots[num_decode:].to(torch.int64)
            rec_state[slots] = output_state

        if self.out_proj.is_quantized:
            # Fuse the gated norm with the out_proj input quantization: norm per
            # head over head_v_dim, per-token scale over the flattened value_dim.
            q, scale = self.norm.forward_quant(out, z)
            return self.out_proj.forward_quantized(
                q.view(num_tokens, self.value_dim), scale, out_dtype=hidden_states.dtype
            )
        out_2d = out.reshape(num_tokens * self.num_v_heads, self.head_v_dim)
        z_2d = z.reshape(num_tokens * self.num_v_heads, self.head_v_dim)
        normed = self.norm(out_2d, z_2d)
        return self.out_proj(normed.view(num_tokens, self.value_dim))
