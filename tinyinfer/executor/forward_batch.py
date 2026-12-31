"""Per-step execution metadata shared by layers."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ForwardBatch:
    """Metadata for one forward step.

    Token layout: rows ``[0, num_decode_seqs)`` are one decode token per sequence
    (one token per row); the remaining rows are ragged prefill tokens described by
    ``cu_seqlens_q``. Sequence rows ``[0, num_decode_seqs + num_prefill_seqs)``
    index ``seq_lens``, ``req_slots`` and ``block_tables`` (decode sequences
    first, then prefill sequences).
    """

    seq_lens: torch.Tensor  # (B,) int32: KV length after this step
    req_slots: torch.Tensor  # (B,) int64: KV / GDN state pool slot per sequence
    block_tables: torch.Tensor  # (B, max_blocks) int32
    token_seq_ids: torch.Tensor  # (T,) int64: sequence row per token
    cu_seqlens_q: torch.Tensor | None = None  # (num_prefill_seqs + 1,) int32
    num_decode_seqs: int = 0
    num_prefill_seqs: int = 0
    # Per-token KV write indices, filled once per step and reused by every layer.
    kv_block_ids: torch.Tensor | None = None  # (T,) int64 physical block id
    kv_offsets: torch.Tensor | None = None  # (T,) int64 slot inside the block
    # Deferred per-layer KV writes ``(layer_id, k, v)`` for the current step: the
    # model forward sets a fresh list, full-attention layers append to it instead
    # of scattering immediately, and the step end flushes all layers in one kernel.
    pending_kv: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None
    # Prefix-cache metadata for the ragged prefill sequences (aligned with the
    # prefill group after the decode rows).
    prefix_lens: list[int] | None = None  # matched prefix tokens per prefill seq
    # ``(prefill_seq_idx, global_end_pos) -> StateCaptureBuffer`` for GDN snapshots.
    prefix_capture: dict[tuple[int, int], object] | None = None
    # Cached row gather stripping prepended conv history in the batched
    # prefix-hit prefill path (built once per step by the first GDN layer).
    prefill_conv_index: torch.Tensor | None = None
    # Cached (num_prefill_seqs,) int32 prefix lengths for paged prefix attention.
    prefix_lens_tensor: torch.Tensor | None = None
    # Host-side copies cached once per step so layers never call ``.tolist()``
    # or index with 0-dim device tensors (both sync GPU -> CPU once per layer).
    cu_seqlens_q_list: list[int] | None = None
    req_slots_list: list[int] | None = None
    prefill_conv_cu: list[int] | None = None
    prefill_conv_cu_tensor: torch.Tensor | None = None

    @property
    def num_seqs(self) -> int:
        return self.num_decode_seqs + self.num_prefill_seqs

    def cu_seqlens_q_host(self) -> list[int]:
        """Host ``cu_seqlens_q`` list, computed lazily at most once per step."""
        if self.cu_seqlens_q_list is None:
            assert self.cu_seqlens_q is not None
            self.cu_seqlens_q_list = self.cu_seqlens_q.tolist()
        return self.cu_seqlens_q_list

    def req_slots_host(self) -> list[int]:
        """Host ``req_slots`` list, computed lazily at most once per step."""
        if self.req_slots_list is None:
            self.req_slots_list = self.req_slots.tolist()
        return self.req_slots_list
