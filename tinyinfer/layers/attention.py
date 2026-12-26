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
        """
        kv_pool.write(
            layer_id,
            k,
            v,
            positions,
            forward_batch.token_seq_ids,
            forward_batch.block_tables,
        )
        num_decode = forward_batch.num_decode_seqs
        attn_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        if num_decode > 0:
            k_cache, v_cache = kv_pool.layer_kv(layer_id)
            attn_out[:num_decode] = tinyops.attention_decode(
                q[:num_decode],
                k_cache,
                v_cache,
                forward_batch.block_tables[:num_decode],
                forward_batch.seq_lens[:num_decode],
                sm_scale=self.sm_scale,
            )
        if forward_batch.num_prefill_seqs > 0:
            attn_out[num_decode:] = tinyops.attention_prefill(
                q[num_decode:],
                k[num_decode:],
                v[num_decode:],
                is_causal=True,
                sm_scale=self.sm_scale,
                cu_seqlens_q=forward_batch.cu_seqlens_q,
            )
        return attn_out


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
    ) -> torch.Tensor:
        if self.kv_pool is None:
            raise RuntimeError("KV cache pool is not bound; call model.bind_cache() first")
        num_tokens = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        if self.attn_output_gate:
            q_gate, k, v = qkv.split((2 * self.q_size, self.kv_size, self.kv_size), dim=-1)
            q, gate = q_gate.view(num_tokens, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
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
        if gate is not None:
            attn_out = tinyops.sigmoid_gate_mul(attn_out, gate)
        return self.o_proj(attn_out)
