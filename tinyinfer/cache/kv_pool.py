"""Paged KV cache pool for the full-attention layers (no radix / prefix sharing)."""
from __future__ import annotations

from collections.abc import Sequence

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

    def write(
        self,
        layer_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        token_seq_ids: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> None:
        """Scatter per-token K/V into the paged cache.

        ``k`` / ``v``: ``(T, num_kv_heads, head_dim)``; ``positions``: ``(T,)``;
        ``token_seq_ids``: ``(T,)`` rows into ``block_tables`` ``(B, max_blocks)``.
        """
        k_cache, v_cache = self.layer_kv(layer_id)
        pos = positions.to(torch.int64)
        rows = token_seq_ids.to(torch.int64)
        block_ids = block_tables[rows, pos // self.block_size].to(torch.int64)
        offsets = pos % self.block_size
        k_cache[block_ids, :, offsets, :] = k
        v_cache[block_ids, :, offsets, :] = v
