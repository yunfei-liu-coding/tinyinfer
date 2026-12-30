"""vLLM-style block-hash prefix cache for hybrid (full-attention + GDN) models.

Full-attention KV blocks are content-addressed by a chain hash over token blocks
(``hash(parent_hash, block_tokens)``) and managed by :class:`KVCachePool`.
Linear-attention (GDN) recurrent / conv states cannot be reconstructed from the
KV cache, so they are snapshotted at coarse ``state_interval`` token boundaries
(quantized int8 for the recurrent state, native dtype for the small conv state)
and restored into the request's active GDN slot on a prefix hit.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .gdn_state_pool import GDNStatePool
from .kv_pool import KVCachePool


def _hash_block(parent: str | None, tokens: Sequence[int]) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(b"root" if parent is None else parent.encode("ascii"))
    for token in tokens:
        digest.update(int(token).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


@dataclass
class PrefixMatch:
    prefix_len: int = 0
    block_ids: list[int] = field(default_factory=list)
    block_hashes: list[str] = field(default_factory=list)
    checkpoint_key: str | None = None


@dataclass
class StateCheckpoint:
    """GDN states at one prefix boundary (all GDN layers, one active slot)."""

    conv_state: torch.Tensor  # (L, conv_dim, keep) model dtype
    rec_q: torch.Tensor  # (L, HV, Dv, Dk) int8
    rec_scale: torch.Tensor  # (L, HV, 1, Dk) float32


class StateCaptureBuffer(StateCheckpoint):
    """Temporary buffer filled layer-by-layer during one prefill forward."""

    def __init__(self, conv_state: torch.Tensor, rec_q: torch.Tensor, rec_scale: torch.Tensor) -> None:
        super().__init__(conv_state=conv_state, rec_q=rec_q, rec_scale=rec_scale)
        self.filled = [False] * conv_state.shape[0]

    @torch.no_grad()
    def write_layer(self, layer_index: int, conv_slot: torch.Tensor, rec_slot: torch.Tensor) -> None:
        """Store one GDN layer's conv state and int8-quantized recurrent state."""
        self.conv_state[layer_index].copy_(conv_slot)
        fp32 = rec_slot.float()
        amax = fp32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
        scale = amax / 127.0
        q = torch.round(fp32 / scale).clamp(-127, 127).to(torch.int8)
        self.rec_q[layer_index].copy_(q)
        self.rec_scale[layer_index].copy_(scale)
        self.filled[layer_index] = True

    def complete(self) -> bool:
        return all(self.filled)


class PrefixCache:
    """Block-hash lookup plus sparse GDN state checkpoints."""

    def __init__(
        self,
        kv_pool: KVCachePool,
        gdn_pool: GDNStatePool | None,
        *,
        block_size: int,
        state_interval: int,
        max_states: int,
    ) -> None:
        if state_interval <= 0 or state_interval % block_size != 0:
            raise ValueError(
                f"prefix_cache_state_interval must be a positive multiple of block_size "
                f"({block_size}), got {state_interval}"
            )
        if max_states <= 0:
            raise ValueError(f"prefix_cache_max_states must be positive, got {max_states}")
        self.kv_pool = kv_pool
        self.gdn_pool = gdn_pool
        self.block_size = block_size
        self.state_interval = state_interval
        self.max_states = max_states
        self.has_gdn = gdn_pool is not None and len(gdn_pool.layer_ids) > 0
        self._states: OrderedDict[str, StateCheckpoint] = OrderedDict()

    # ------------------------------------------------------------------ hashing
    def _hash_block(self, parent: str | None, tokens: Sequence[int]) -> str:
        return _hash_block(parent, tokens)

    def block_hashes(self, token_ids: Sequence[int]) -> list[str]:
        """Chain hashes for all full blocks of ``token_ids``."""
        bs = self.block_size
        num_full = len(token_ids) // bs
        hashes: list[str] = []
        parent: str | None = None
        for block_index in range(num_full):
            start = block_index * bs
            parent = self._hash_block(parent, token_ids[start : start + bs])
            hashes.append(parent)
        return hashes

    # ------------------------------------------------------------------ lookup
    def match(self, token_ids: Sequence[int]) -> PrefixMatch:
        """Longest cached prefix whose KV blocks and GDN state are both present."""
        bs = self.block_size
        if len(token_ids) <= 1:
            return PrefixMatch()
        hashes = self.block_hashes(token_ids)
        max_blocks = min(len(hashes), (len(token_ids) - 1) // bs)
        matched = 0
        for block_index in range(max_blocks):
            if self.kv_pool.lookup(hashes[block_index]) is None:
                break
            matched = block_index + 1
        if matched == 0:
            return PrefixMatch()

        checkpoint_key: str | None = None
        if self.has_gdn:
            stride_blocks = self.state_interval // bs
            matched = (matched // stride_blocks) * stride_blocks
            while matched > 0:
                key = hashes[matched - 1]
                if key in self._states:
                    checkpoint_key = key
                    break
                matched -= stride_blocks
            if matched == 0:
                return PrefixMatch()
        else:
            checkpoint_key = hashes[matched - 1]

        block_ids = [int(self.kv_pool.lookup(hashes[i])) for i in range(matched)]
        return PrefixMatch(
            prefix_len=matched * bs,
            block_ids=block_ids,
            block_hashes=hashes[:matched],
            checkpoint_key=checkpoint_key,
        )

    # ------------------------------------------------------------------ state cache
    def capture_positions(self, prompt_len: int, prefix_len: int) -> list[int]:
        """Token boundaries (multiples of ``state_interval``) to snapshot."""
        if not self.has_gdn:
            return []
        interval = self.state_interval
        first = ((prefix_len // interval) + 1) * interval
        return [pos for pos in range(first, prompt_len + 1, interval)]

    def new_capture_buffer(self) -> StateCaptureBuffer:
        assert self.gdn_pool is not None
        pool = self.gdn_pool
        num_layers = pool.conv_state.shape[0]
        conv_dim = pool.conv_state.shape[2]
        keep = pool.conv_state.shape[3]
        num_v_heads = pool.recurrent_state.shape[2]
        head_v_dim = pool.recurrent_state.shape[3]
        head_k_dim = pool.recurrent_state.shape[4]
        device = pool.conv_state.device
        return StateCaptureBuffer(
            conv_state=torch.empty(
                (num_layers, conv_dim, keep), dtype=pool.conv_state.dtype, device=device
            ),
            rec_q=torch.empty(
                (num_layers, num_v_heads, head_v_dim, head_k_dim),
                dtype=torch.int8,
                device=device,
            ),
            rec_scale=torch.empty(
                (num_layers, num_v_heads, 1, head_k_dim), dtype=torch.float32, device=device
            ),
        )

    def commit_capture(self, key: str, buffer: StateCaptureBuffer) -> bool:
        """Move a completed capture into the LRU state cache."""
        if not buffer.complete():
            return False
        if key in self._states:
            self._states.move_to_end(key)
            return False
        self._states[key] = buffer
        while len(self._states) > self.max_states:
            self._states.popitem(last=False)
        return True

    def has_state(self, key: str) -> bool:
        return key in self._states

    @torch.no_grad()
    def restore_state(self, key: str, slot: int) -> bool:
        """Dequantize a cached checkpoint into the active GDN slot ``slot``."""
        checkpoint = self._states.get(key)
        if checkpoint is None or self.gdn_pool is None:
            return False
        self._states.move_to_end(key)
        pool = self.gdn_pool
        pool.conv_state[:, slot].copy_(checkpoint.conv_state)
        rec = checkpoint.rec_q.float() * checkpoint.rec_scale
        pool.recurrent_state[:, slot].copy_(rec)
        return True

    @property
    def num_states(self) -> int:
        return len(self._states)
