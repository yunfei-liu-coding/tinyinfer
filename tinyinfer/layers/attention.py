"""Paged attention backend and the Qwen3.5 full-attention layer."""
from __future__ import annotations

from typing import TYPE_CHECKING

import tinyops
import torch
from torch import nn

from ..cache.kv_pool import KVCachePool
from ..config import ModelConfig
from ..parallel.context import get_parallel
from .linear import MergedColumnParallelLinear, RowParallelLinear
from .norm import GemmaRMSNorm

if TYPE_CHECKING:
    from ..executor.forward_batch import ForwardBatch


class PagedAttentionBackend:
    """Paged KV attention: prefill via ``attention_prefill``, decode via ``attention_decode``."""

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sm_scale: float | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sm_scale = (head_dim**-0.5) if sm_scale is None else sm_scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        kv_pool: KVCachePool,
    ) -> torch.Tensor:
        """Write K/V for every token, then attend per group.

        ``q`` is ``(T, Hq, D)``, ``k`` / ``v`` are ``(T, Hk, D)``. Decode tokens
        occupy rows ``[0, num_decode_seqs)`` and prefill tokens the remaining rows.
        Pure decode and pure prefill batches skip the output assembly copy.

        When ``forward_batch.pending_kv`` is set, the scatter write is deferred to
        the step end (all full-attention layers flushed by one kernel); decode
        attention then reads the current token from ``k`` / ``v`` directly
        (``k_new`` / ``v_new``) instead of from the cache.
        """
        block_ids = forward_batch.kv_block_ids
        offsets = forward_batch.kv_offsets
        if block_ids is None or offsets is None:
            block_ids, offsets = kv_pool.token_indices(
                positions, forward_batch.token_seq_ids, forward_batch.block_tables
            )
            forward_batch.kv_block_ids = block_ids
            forward_batch.kv_offsets = offsets
        pending = forward_batch.pending_kv
        if pending is not None:
            pending.append((layer_id, k, v))
        else:
            kv_pool.write(layer_id, k, v, block_ids=block_ids, offsets=offsets)
        num_decode = forward_batch.num_decode_seqs
        k_cache, v_cache = kv_pool.layer_kv(layer_id)
        if num_decode == 0:
            return self._prefill_attention(
                q, k, v, layer_id, forward_batch, kv_pool, row_offset=0
            )
        k_new = k[:num_decode] if pending is not None else None
        v_new = v[:num_decode] if pending is not None else None
        if forward_batch.num_prefill_seqs == 0:
            return tinyops.attention_decode(
                q,
                k_cache,
                v_cache,
                forward_batch.block_tables[:num_decode],
                forward_batch.seq_lens[:num_decode],
                sm_scale=self.sm_scale,
                k_new=k_new,
                v_new=v_new,
            )
        attn_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        attn_out[:num_decode] = tinyops.attention_decode(
            q[:num_decode],
            k_cache,
            v_cache,
            forward_batch.block_tables[:num_decode],
            forward_batch.seq_lens[:num_decode],
            sm_scale=self.sm_scale,
            k_new=k_new,
            v_new=v_new,
        )
        attn_out[num_decode:] = self._prefill_attention(
            q[num_decode:],
            k[num_decode:],
            v[num_decode:],
            layer_id,
            forward_batch,
            kv_pool,
            row_offset=num_decode,
        )
        return attn_out

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        forward_batch: ForwardBatch,
        kv_pool: KVCachePool,
        row_offset: int,
    ) -> torch.Tensor:
        """Prefill attention over ragged suffix tokens, reading cached prefix KV in place."""
        prefix_lens = forward_batch.prefix_lens
        if prefix_lens is None or not any(prefix_lens):
            return tinyops.attention_prefill(
                q,
                k,
                v,
                is_causal=True,
                sm_scale=self.sm_scale,
                cu_seqlens_q=forward_batch.cu_seqlens_q,
            )
        k_cache, v_cache = kv_pool.layer_kv(layer_id)
        num_prefill = len(prefix_lens)
        prefix_lens_tensor = forward_batch.prefix_lens_tensor
        if prefix_lens_tensor is None:
            prefix_lens_tensor = torch.tensor(prefix_lens, dtype=torch.int32, device=q.device)
            forward_batch.prefix_lens_tensor = prefix_lens_tensor
        # Short suffix over a long cached prefix leaves the default grid far below
        # full occupancy; split the KV tiles across CTAs and reduce afterwards.
        kv_splits = 0
        if q.shape[0] <= 64:
            cu_q = forward_batch.cu_seqlens_q_host()
            max_k = max(
                int(prefix_lens[seq_index]) + cu_q[seq_index + 1] - cu_q[seq_index]
                for seq_index in range(num_prefill)
            )
            kv_splits = min(8, max(1, (max_k + 255) // 256))
            if kv_splits <= 1:
                kv_splits = 0
        return tinyops.attention_prefill(
            q,
            k,
            v,
            is_causal=True,
            sm_scale=self.sm_scale,
            cu_seqlens_q=forward_batch.cu_seqlens_q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=forward_batch.block_tables[row_offset : row_offset + num_prefill],
            prefix_lens=prefix_lens_tensor,
            kv_splits=kv_splits,
        )


class Qwen3_5Attention(nn.Module):
    """Full-attention layer with output gate, q/k GemmaRMSNorm and partial RoPE."""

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
        if config.num_attention_heads % self.tp_size != 0:
            raise ValueError(
                f"num_attention_heads {config.num_attention_heads} not divisible by tp_size {self.tp_size}"
            )
        if config.num_key_value_heads % self.tp_size != 0:
            raise NotImplementedError(
                f"tp_size={self.tp_size} exceeds num_key_value_heads={config.num_key_value_heads}; "
                "KV head replication is not supported yet"
            )
        self.num_heads = config.num_attention_heads // self.tp_size
        self.num_kv_heads = config.num_key_value_heads // self.tp_size
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.attn_output_gate = config.attn_output_gate
        full_q_size = config.q_size
        full_kv_size = config.kv_size
        full_q_out_size = full_q_size * (2 if self.attn_output_gate else 1)

        # qkv_proj = [q (with output gate) | k | v]; shards are split per TP rank.
        self.qkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [full_q_out_size, full_kv_size, full_kv_size],
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        self.o_proj = RowParallelLinear(
            full_q_size, config.hidden_size, dtype=dtype, device=device, quantization=quantization
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=dtype, device=device)
        self.attn_backend = PagedAttentionBackend(self.num_heads, self.num_kv_heads, self.head_dim)
        self.kv_pool: KVCachePool | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        x_q: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.kv_pool is None:
            raise RuntimeError("KV cache pool is not bound; call model.bind_cache() first")
        num_tokens = hidden_states.shape[0]
        if x_q is not None and x_scale is not None and self.qkv_proj.is_quantized:
            qkv = self.qkv_proj.forward_quantized(
                x_q, x_scale, out_dtype=hidden_states.dtype
            )
        else:
            qkv = self.qkv_proj(hidden_states)
        if (
            self.attn_output_gate
            and cos_sin_cache is not None
            and cos_sin_cache.numel() > 0
        ):
            # Fused q/k GemmaRMSNorm + partial RoPE + gate split on the merged
            # qkv projection slices (no intermediate copies).
            q_gate = qkv[:, : 2 * self.q_size]
            k_in = qkv[:, 2 * self.q_size : 2 * self.q_size + self.kv_size]
            v = qkv[:, 2 * self.q_size + self.kv_size :]
            q, k, gate = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
                q_gate,
                k_in,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin_cache,
                positions,
                self.q_norm.eps,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_dim,
                has_gate=True,
            )
            q = q.view(num_tokens, self.num_heads, self.head_dim)
            k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            gate = gate.reshape(num_tokens, self.q_size)
            v = v.reshape(num_tokens, self.num_kv_heads, self.head_dim).contiguous()
        else:
            if self.attn_output_gate:
                q_gate, k, v = qkv.split((2 * self.q_size, self.kv_size, self.kv_size), dim=-1)
                q, gate = q_gate.view(num_tokens, self.num_heads, 2 * self.head_dim).chunk(
                    2, dim=-1
                )
                gate = gate.reshape(num_tokens, self.q_size).contiguous()
            else:
                q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
                gate = None

            q = self.q_norm(q.reshape(num_tokens * self.num_heads, self.head_dim)).view(
                num_tokens, self.num_heads, self.head_dim
            )
            k = self.k_norm(k.reshape(num_tokens * self.num_kv_heads, self.head_dim)).view(
                num_tokens, self.num_kv_heads, self.head_dim
            )
            v = v.reshape(num_tokens, self.num_kv_heads, self.head_dim).contiguous()

            cos, sin = cos_sin
            q, k = tinyops.apply_rope(q, k, cos, sin)
        attn_out = self.attn_backend.forward(
            q, k, v, self.layer_id, positions, forward_batch, self.kv_pool
        )
        attn_out = attn_out.reshape(num_tokens, self.q_size).contiguous()
        if self.o_proj.is_quantized and self.o_proj.quantization == "w8a8":
            # Fuse the output gate with the o_proj input quantization.
            if gate is not None:
                q, scale = tinyops.sigmoid_gate_mul_quant(attn_out, gate)
            else:
                q, scale = tinyops.quantize_per_token(attn_out)
            return self.o_proj.forward_quantized(q, scale, out_dtype=hidden_states.dtype)
        if gate is not None:
            attn_out = tinyops.sigmoid_gate_mul(attn_out, gate)
        return self.o_proj(attn_out)
