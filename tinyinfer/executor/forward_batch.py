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

    @property
    def num_seqs(self) -> int:
        return self.num_decode_seqs + self.num_prefill_seqs
