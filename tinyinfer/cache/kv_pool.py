"""Paged KV cache pool with vLLM-style block-hash prefix sharing."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

import tinyops
import torch


class KVCachePool:
    """Fixed-size paged KV cache indexed by model layer id.

    Storage layout per layer: ``(num_blocks, num_kv_heads, block_size, head_dim)``,
    matching ``tinyops.attention_decode``.

    Blocks are reference counted. A full block can be registered under a content
    hash (chain hash of the token prefix); registered blocks stay cached after
    their request releases them and are evicted LRU only when a new allocation
    needs a block. Unhashed (partial/private) blocks return to the free list.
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
        self._ref_count = [0] * num_blocks
        self._block_hash: list[str | None] = [None] * num_blocks
        self._hash_to_block: dict[str, int] = {}
        # Cached blocks with ref_count == 0, oldest first (LRU eviction order).
        self._cache_lru: OrderedDict[int, None] = OrderedDict()
        # Bumped on any mutation so callers can cache lookup results.
        self._version = 0
        # Optional callback invoked with the hash of an evicted cached block.
        self._eviction_listener: Callable[[str], None] | None = None

    def set_eviction_listener(self, listener: Callable[[str], None] | None) -> None:
        self._eviction_listener = listener

    @property
    def version(self) -> int:
        return self._version

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_available_blocks(self) -> int:
        """Free blocks plus cached blocks that can be evicted."""
        return len(self._free_blocks) + len(self._cache_lru)

    @property
    def num_cached_blocks(self) -> int:
        return len(self._hash_to_block)

    def allocate(self, num_blocks: int) -> list[int]:
        result: list[int] = []
        for _ in range(num_blocks):
            if self._free_blocks:
                block_id = self._free_blocks.pop()
            elif self._cache_lru:
                block_id, _ = self._cache_lru.popitem(last=False)
                self._unregister_block(block_id)
            else:
                # Roll back a partially satisfied request.
                for block_id in result:
                    self._ref_count[block_id] -= 1
                    self._free_blocks.append(block_id)
                raise RuntimeError(
                    f"KV cache out of blocks: requested {num_blocks}, "
                    f"available {len(self._free_blocks)}"
                )
            self._ref_count[block_id] = 1
            result.append(block_id)
        self._version += 1
        return result

    def free(self, block_ids: Sequence[int]) -> None:
        """Release one reference per block (cached full blocks stay evictable)."""
        for raw_id in block_ids:
            block_id = int(raw_id)
            if self._ref_count[block_id] > 0:
                self._ref_count[block_id] -= 1
            if self._ref_count[block_id] != 0:
                continue
            if self._block_hash[block_id] is not None:
                self._cache_lru[block_id] = None
                self._cache_lru.move_to_end(block_id)
            else:
                self._free_blocks.append(block_id)
        self._version += 1

    def acquire(self, block_id: int) -> None:
        """Pin an existing (cached) block for a new request."""
        block_id = int(block_id)
        self._ref_count[block_id] += 1
        self._cache_lru.pop(block_id, None)
        self._version += 1

    def acquire_many(self, block_ids: Sequence[int]) -> None:
        """Pin several cached blocks for a new request in one call."""
        ref_count = self._ref_count
        lru = self._cache_lru
        for raw_id in block_ids:
            block_id = int(raw_id)
            ref_count[block_id] += 1
            lru.pop(block_id, None)
        self._version += 1

    def count_evictable(self, block_ids: Sequence[int]) -> int:
        """Number of ``block_ids`` currently evictable (cached, unreferenced)."""
        lru = self._cache_lru
        return sum(1 for raw_id in block_ids if int(raw_id) in lru)

    def lookup(self, block_hash: str) -> int | None:
        return self._hash_to_block.get(block_hash)

    def block_hash(self, block_id: int) -> str | None:
        return self._block_hash[int(block_id)]

    def is_evictable(self, block_id: int) -> bool:
        return int(block_id) in self._cache_lru

    def register_full(self, block_id: int, block_hash: str) -> bool:
        """Register a full block under ``block_hash``.

        Returns False when the same hash is already cached by another block (the
        duplicate stays private to its request and is freed on release).
        """
        block_id = int(block_id)
        if self._block_hash[block_id] is not None:
            return self._block_hash[block_id] == block_hash
        if block_hash in self._hash_to_block:
            return False
        self._block_hash[block_id] = block_hash
        self._hash_to_block[block_hash] = block_id
        if self._ref_count[block_id] == 0:
            self._cache_lru[block_id] = None
        self._version += 1
        return True

    def _unregister_block(self, block_id: int) -> None:
        block_hash = self._block_hash[block_id]
        if block_hash is not None and self._hash_to_block.get(block_hash) == block_id:
            del self._hash_to_block[block_hash]
        self._block_hash[block_id] = None
        self._version += 1
        if block_hash is not None and self._eviction_listener is not None:
            self._eviction_listener(block_hash)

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
