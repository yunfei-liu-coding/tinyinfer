"""Paged KV cache pool for the full-attention layers (no radix / prefix sharing)."""
from __future__ import annotations

from collections.abc import Sequence

import tinyops
import torch


class KVCachePool:
    """Fixed-size paged KV cache indexed by model layer id.

    Storage layout per layer: ``(num_blocks, num_kv_heads, block_size, head_dim)``,
    matching ``tinyops.attention_decode``.
    """

    def __init__(
        self,
        layer_ids: Sequence[int],
        num_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.layer_ids = tuple(layer_ids)
        self._layer_index = {layer_id: i for i, layer_id in enumerate(self.layer_ids)}
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        shape = (len(self.layer_ids), num_blocks, num_kv_heads, block_size, head_dim)
        self.k_cache = torch.empty(shape, dtype=dtype, device=device)
        self.v_cache = torch.empty(shape, dtype=dtype, device=device)
        self._free_blocks = list(range(num_blocks - 1, -1, -1))

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    def allocate(self, num_blocks: int) -> list[int]:
        if num_blocks > len(self._free_blocks):
            raise RuntimeError(
                f"KV cache out of blocks: requested {num_blocks}, free {len(self._free_blocks)}"
            )
        return [self._free_blocks.pop() for _ in range(num_blocks)]

    def free(self, block_ids: Sequence[int]) -> None:
        self._free_blocks.extend(int(block_id) for block_id in block_ids)

    def layer_kv(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = self._layer_index[layer_id]
        return self.k_cache[index], self.v_cache[index]

    def token_indices(
        self,
        positions: torch.Tensor,
        token_seq_ids: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token ``(block_id, offset)`` in the paged cache.

        Shared by every full-attention layer of a forward step so the index math
        runs once per step instead of once per layer.
        """
        pos = positions.to(torch.int64)
        rows = token_seq_ids.to(torch.int64)
        block_ids = block_tables[rows, pos // self.block_size].to(torch.int64)
        offsets = pos % self.block_size
        return block_ids, offsets

    def write(
        self,
        layer_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor | None = None,
        token_seq_ids: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None,
        *,
        block_ids: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> None:
        """Scatter per-token K/V into one layer's paged cache (one kernel for K and V).

        ``k`` / ``v``: ``(T, num_kv_heads, head_dim)``. Either pass precomputed
        ``block_ids`` / ``offsets`` (from :meth:`token_indices`) or the raw
        ``positions`` / ``token_seq_ids`` / ``block_tables`` to compute them.
        """
        if block_ids is None or offsets is None:
            assert positions is not None and token_seq_ids is not None and block_tables is not None
            block_ids, offsets = self.token_indices(positions, token_seq_ids, block_tables)
        tinyops.paged_kv_write(
            self.k_cache,
            self.v_cache,
            [k],
            [v],
            block_ids,
            offsets,
            layer_ids=[self._layer_index[layer_id]],
        )

    def flush_pending(
        self,
        pending: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
        block_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> None:
        """Write all deferred per-layer K/V writes of one step in a single kernel.

        ``pending`` holds ``(layer_id, k, v)`` entries appended by the
        full-attention layers during the forward step (``k`` / ``v`` are the
        post-RoPE / post-norm ``(T, num_kv_heads, head_dim)`` tensors).
        """
        if not pending:
            return
        tinyops.paged_kv_write(
            self.k_cache,
            self.v_cache,
            [k for _, k, _ in pending],
            [v for _, _, v in pending],
            block_ids,
            offsets,
            layer_ids=[self._layer_index[layer_id] for layer_id, _, _ in pending],
        )
