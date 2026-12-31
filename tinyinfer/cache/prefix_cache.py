"""vLLM-style block-hash prefix cache for hybrid (full-attention + GDN) models.

Full-attention KV blocks are content-addressed by a chain hash over token blocks
(``hash(parent_hash, block_tokens)``) and managed by :class:`KVCachePool`.
Linear-attention (GDN) recurrent / conv states cannot be reconstructed from the
KV cache, so they are snapshotted at ``state_interval`` token boundaries and at
the tail block boundary of each prompt (configurable dtype: int8-quantized or
raw bfloat16/float32 for the recurrent state, native dtype for the small conv
state) and restored into the request's active GDN slot on a prefix hit.
"""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .gdn_state_pool import GDNStatePool
from .kv_pool import KVCachePool

_STATE_DTYPES = {
    "int8": torch.int8,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _resolve_state_dtype(name: str) -> torch.dtype:
    try:
        return _STATE_DTYPES[name.lower()]
    except KeyError:
        raise ValueError(
            f"unsupported prefix_cache_state_dtype {name!r}; "
            f"expected one of {sorted(_STATE_DTYPES)}"
        ) from None


def _hash_block(parent: str | None, tokens: Sequence[int]) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(b"root" if parent is None else parent.encode("ascii"))
    digest.update(struct.pack(f"<{len(tokens)}q", *tokens))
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
    rec_state: torch.Tensor  # (L, HV, Dv, Dk) int8-quantized or raw state dtype
    rec_scale: torch.Tensor | None  # (L, HV, 1, Dk) float32; None for raw dtypes


class StateCaptureBuffer(StateCheckpoint):
    """Temporary buffer filled layer-by-layer during one prefill forward."""

    def __init__(
        self,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        rec_scale: torch.Tensor | None,
    ) -> None:
        super().__init__(conv_state=conv_state, rec_state=rec_state, rec_scale=rec_scale)
        self.filled = [False] * conv_state.shape[0]

    @torch.no_grad()
    def write_layer(self, layer_index: int, conv_slot: torch.Tensor, rec_slot: torch.Tensor) -> None:
        """Store one GDN layer's conv state and recurrent state (quantized or raw)."""
        self.conv_state[layer_index].copy_(conv_slot)
        if self.rec_scale is not None:
            fp32 = rec_slot.float()
            amax = fp32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
            scale = amax / 127.0
            q = torch.round(fp32 / scale).clamp(-127, 127).to(torch.int8)
            self.rec_state[layer_index].copy_(q)
            self.rec_scale[layer_index].copy_(scale)
        else:
            self.rec_state[layer_index].copy_(rec_slot)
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
        state_dtype: str = "int8",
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
        self.state_dtype = _resolve_state_dtype(state_dtype)
        self.quantize_state = self.state_dtype == torch.int8
        self.has_gdn = gdn_pool is not None and len(gdn_pool.layer_ids) > 0
        self._states: OrderedDict[str, StateCheckpoint] = OrderedDict()
        self._buffer_pool: list[StateCaptureBuffer] = []
        # Bumped when the checkpoint key set changes (new capture / eviction).
        self._version = 0

    @property
    def version(self) -> int:
        return self._version

    # ------------------------------------------------------------------ hashing
    def _hash_block(self, parent: str | None, tokens: Sequence[int]) -> str:
        return _hash_block(parent, tokens)

    def block_hashes(self, token_ids: Sequence[int]) -> list[str]:
        """Chain hashes for all full blocks of ``token_ids``."""
        bs = self.block_size
        num_full = len(token_ids) // bs
        if num_full == 0:
            return []
        packed = struct.pack(f"<{num_full * bs}q", *token_ids[: num_full * bs])
        step = bs * 8
        hashes: list[str] = []
        parent = "root"
        for block_index in range(num_full):
            digest = hashlib.blake2b(digest_size=16)
            digest.update(parent.encode("ascii"))
            digest.update(packed[block_index * step : (block_index + 1) * step])
            parent = digest.hexdigest()
            hashes.append(parent)
        return hashes

    # ------------------------------------------------------------------ lookup
    def match(
        self, token_ids: Sequence[int], hashes: Sequence[str] | None = None
    ) -> PrefixMatch:
        """Longest cached prefix whose KV blocks and GDN state are both present.

        ``hashes`` may pass a precomputed chain from :meth:`block_hashes` to skip
        re-hashing. GDN checkpoints are keyed by the hash of the last matched block,
        so any cached block boundary can hit (interval and tail boundaries alike).
        """
        bs = self.block_size
        if len(token_ids) <= 1:
            return PrefixMatch()
        if hashes is None:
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
            for block_count in range(matched, 0, -1):
                key = hashes[block_count - 1]
                if key in self._states:
                    matched = block_count
                    checkpoint_key = key
                    break
            if checkpoint_key is None:
                return PrefixMatch()
        else:
            checkpoint_key = hashes[matched - 1]

        block_ids = [int(self.kv_pool.lookup(hashes[i])) for i in range(matched)]
        return PrefixMatch(
            prefix_len=matched * bs,
            block_ids=block_ids,
            block_hashes=list(hashes[:matched]),
            checkpoint_key=checkpoint_key,
        )

    # ------------------------------------------------------------------ state cache
    def capture_positions(self, prompt_len: int, prefix_len: int) -> list[int]:
        """Token boundaries to snapshot: interval multiples plus the tail block boundary."""
        if not self.has_gdn:
            return []
        interval = self.state_interval
        first = ((prefix_len // interval) + 1) * interval
        positions = [pos for pos in range(first, prompt_len + 1, interval)]
        tail = (prompt_len // self.block_size) * self.block_size
        if tail > prefix_len and (not positions or positions[-1] < tail):
            positions.append(tail)
        return positions

    def new_capture_buffer(self) -> StateCaptureBuffer:
        assert self.gdn_pool is not None
        if self._buffer_pool:
            buffer = self._buffer_pool.pop()
            buffer.filled = [False] * len(buffer.filled)
            return buffer
        pool = self.gdn_pool
        num_layers = pool.conv_state.shape[0]
        conv_dim = pool.conv_state.shape[2]
        keep = pool.conv_state.shape[3]
        num_v_heads = pool.recurrent_state.shape[2]
        head_v_dim = pool.recurrent_state.shape[3]
        head_k_dim = pool.recurrent_state.shape[4]
        device = pool.conv_state.device
        rec_state = torch.empty(
            (num_layers, num_v_heads, head_v_dim, head_k_dim),
            dtype=self.state_dtype,
            device=device,
        )
        rec_scale = (
            torch.empty(
                (num_layers, num_v_heads, 1, head_k_dim), dtype=torch.float32, device=device
            )
            if self.quantize_state
            else None
        )
        return StateCaptureBuffer(
            conv_state=torch.empty(
                (num_layers, conv_dim, keep), dtype=pool.conv_state.dtype, device=device
            ),
            rec_state=rec_state,
            rec_scale=rec_scale,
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
            _, evicted = self._states.popitem(last=False)
            if len(self._buffer_pool) < self.max_states:
                self._buffer_pool.append(evicted)
        self._version += 1
        return True

    @torch.no_grad()
    def capture_slot(self, key: str, slot: int) -> bool:
        """Snapshot a live GDN state slot into the cache (decode-time capture)."""
        if not self.has_gdn or self.gdn_pool is None:
            return False
        if key in self._states:
            self._states.move_to_end(key)
            return False
        pool = self.gdn_pool
        buffer = self.new_capture_buffer()
        buffer.conv_state.copy_(pool.conv_state[:, slot])
        rec = pool.recurrent_state[:, slot].float()
        if buffer.rec_scale is not None:
            amax = rec.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
            scale = amax / 127.0
            buffer.rec_state.copy_(torch.round(rec / scale).clamp(-127, 127).to(torch.int8))
            buffer.rec_scale.copy_(scale)
        else:
            buffer.rec_state.copy_(rec)
        buffer.filled = [True] * len(buffer.filled)
        return self.commit_capture(key, buffer)

    def drop_state(self, key: str) -> None:
        """Drop the checkpoint for ``key`` (e.g. its KV block was evicted)."""
        state = self._states.pop(key, None)
        if state is not None:
            if len(self._buffer_pool) < self.max_states:
                self._buffer_pool.append(state)
            self._version += 1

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
        rec = pool.recurrent_state[:, slot]
        rec.copy_(checkpoint.rec_state)
        if checkpoint.rec_scale is not None:
            rec.mul_(checkpoint.rec_scale)
        return True

    @property
    def num_states(self) -> int:
        return len(self._states)
