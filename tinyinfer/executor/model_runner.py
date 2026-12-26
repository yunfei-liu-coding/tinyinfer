"""Forward driver over the paged KV pool and GDN state pool (single-slot M1 API)."""
from __future__ import annotations

import math

import torch

from ..cache.gdn_state_pool import GDNStatePool
from ..cache.kv_pool import KVCachePool
from ..config import ModelConfig
from ..parallel.pp import PPProxyTensors
from .forward_batch import ForwardBatch


class ModelRunner:
    """Runs prefill / decode forwards for a model with bound paged caches.

    M1 supports one active sequence per slot; the scheduler in M2 builds on the
    same pools and ``ForwardBatch`` layout.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: ModelConfig,
        *,
        max_seq_len: int = 8192,
        block_size: int = 16,
        num_slots: int = 1,
        num_blocks: int | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.block_size = block_size
        self.num_slots = num_slots
        self.max_blocks = math.ceil(max_seq_len / block_size)
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.tp_size = int(getattr(model, "tp_size", 1))
        self.pp_rank = int(getattr(model, "pp_rank", 0))
        self.pp_size = int(getattr(model, "pp_size", 1))
        layer_ids = getattr(model, "local_layer_ids", list(range(config.num_hidden_layers)))
        full_attn_layers = [
            i for i in layer_ids if config.layer_types[i] == "full_attention"
        ]
        gdn_layers = [i for i in layer_ids if config.layer_types[i] == "linear_attention"]
        if config.num_key_value_heads % self.tp_size != 0:
            raise ValueError(
                f"num_key_value_heads {config.num_key_value_heads} not divisible by tp_size {self.tp_size}"
            )
        if (
            config.linear_num_key_heads % self.tp_size != 0
            or config.linear_num_value_heads % self.tp_size != 0
        ):
            raise ValueError(
                f"GDN heads ({config.linear_num_key_heads} key / "
                f"{config.linear_num_value_heads} value) not divisible by tp_size {self.tp_size}"
            )
        num_kv_heads = config.num_key_value_heads // self.tp_size
        gdn_key_dim = config.gdn_key_dim // self.tp_size
        gdn_value_dim = config.gdn_value_dim // self.tp_size
        gdn_conv_dim = 2 * gdn_key_dim + gdn_value_dim
        gdn_num_v_heads = config.linear_num_value_heads // self.tp_size
        if num_blocks is None:
            num_blocks = max(self.max_blocks * num_slots, 16)
        self.kv_pool = KVCachePool(
            layer_ids=full_attn_layers,
            num_kv_heads=num_kv_heads,
            head_dim=config.head_dim,
            num_blocks=num_blocks,
            block_size=block_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.gdn_pool = GDNStatePool(
            layer_ids=gdn_layers,
            conv_dim=gdn_conv_dim,
            conv_kernel_size=config.linear_conv_kernel_dim,
            num_v_heads=gdn_num_v_heads,
            head_k_dim=config.linear_key_head_dim,
            head_v_dim=config.linear_value_head_dim,
            num_slots=num_slots,
            dtype=self.dtype,
            device=self.device,
        )
        self.block_tables = torch.full(
            (num_slots, self.max_blocks), -1, dtype=torch.int32, device=self.device
        )
        self.slot_blocks: list[list[int]] = [[] for _ in range(num_slots)]
        self.slot_seq_lens = [0] * num_slots
        self.model.bind_cache(self.kv_pool, self.gdn_pool)

    def _ensure_blocks(self, slot: int, seq_len: int) -> None:
        needed = math.ceil(seq_len / self.block_size)
        if needed > self.max_blocks:
            raise RuntimeError(
                f"sequence length {seq_len} exceeds max_seq_len={self.max_blocks * self.block_size}"
            )
        blocks = self.slot_blocks[slot]
        if needed > len(blocks):
            blocks.extend(self.kv_pool.allocate(needed - len(blocks)))
            row = torch.tensor(blocks, dtype=torch.int32, device=self.device)
            self.block_tables[slot, : len(blocks)] = row

    def reset(self) -> None:
        for slot in range(self.num_slots):
            if self.slot_blocks[slot]:
                self.kv_pool.free(self.slot_blocks[slot])
                self.slot_blocks[slot] = []
            self.block_tables[slot].fill_(-1)
            self.slot_seq_lens[slot] = 0
        self.gdn_pool.reset_slots(range(self.num_slots))

    @staticmethod
    def _last_token_indices(forward_batch: ForwardBatch, device: torch.device) -> torch.Tensor:
        """Hidden-state rows holding the last token of each sequence (decode rows first)."""
        indices = list(range(forward_batch.num_decode_seqs))
        if forward_batch.num_prefill_seqs > 0:
            cu_seqlens = forward_batch.cu_seqlens_q.tolist()
            offset = forward_batch.num_decode_seqs
            indices.extend(
                offset + cu_seqlens[j + 1] - 1 for j in range(forward_batch.num_prefill_seqs)
            )
        return torch.tensor(indices, dtype=torch.int64, device=device)

    @torch.no_grad()
    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor | PPProxyTensors:
        """Run one forward step.

        Returns logits ``(B, vocab)`` in sequence-row order on the last PP stage,
        or a :class:`PPProxyTensors` hand-off on earlier stages.
        """
        hidden = self.model(
            input_ids,
            positions,
            forward_batch,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(hidden, PPProxyTensors):
            return hidden
        last_indices = self._last_token_indices(forward_batch, input_ids.device)
        return self.model.lm_head(hidden[last_indices])

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, slot: int = 0) -> torch.Tensor:
        """Prefill a whole prompt on ``slot``; returns logits ``(1, vocab)`` of the last token."""
        if slot != 0:
            raise NotImplementedError("M1 ModelRunner supports prefill on slot 0 only")
        input_ids = input_ids.to(device=self.device, dtype=torch.int64).reshape(-1)
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            raise ValueError("prompt must not be empty")
        if self.slot_seq_lens[slot] != 0:
            raise RuntimeError("slot already holds a sequence; call reset() first")
        self._ensure_blocks(slot, num_tokens)
        self.slot_seq_lens[slot] = num_tokens
        positions = torch.arange(num_tokens, dtype=torch.int64, device=self.device)
        batch = ForwardBatch(
            seq_lens=torch.tensor([num_tokens], dtype=torch.int32, device=self.device),
            req_slots=torch.tensor([slot], dtype=torch.int64, device=self.device),
            block_tables=self.block_tables,
            token_seq_ids=torch.zeros(num_tokens, dtype=torch.int64, device=self.device),
            cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32, device=self.device),
            num_decode_seqs=0,
            num_prefill_seqs=1,
        )
        return self.execute(input_ids, positions, batch)

    @torch.no_grad()
    def decode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Append one token per active slot (``(B,)``); returns logits ``(B, vocab)``."""
        token_ids = token_ids.to(device=self.device, dtype=torch.int64).reshape(-1)
        num_seqs = token_ids.shape[0]
        if num_seqs == 0 or num_seqs > self.num_slots:
            raise ValueError(f"decode batch size {num_seqs} outside [1, {self.num_slots}]")
        positions_list = []
        for slot in range(num_seqs):
            if self.slot_seq_lens[slot] == 0:
                raise RuntimeError(f"slot {slot} has no prefilled sequence")
            self._ensure_blocks(slot, self.slot_seq_lens[slot] + 1)
            positions_list.append(self.slot_seq_lens[slot])
            self.slot_seq_lens[slot] += 1
        positions = torch.tensor(positions_list, dtype=torch.int64, device=self.device)
        seq_lens = torch.tensor(
            [self.slot_seq_lens[slot] for slot in range(num_seqs)],
            dtype=torch.int32,
            device=self.device,
        )
        batch = ForwardBatch(
            seq_lens=seq_lens,
            req_slots=torch.arange(num_seqs, dtype=torch.int64, device=self.device),
            block_tables=self.block_tables[:num_seqs],
            token_seq_ids=torch.arange(num_seqs, dtype=torch.int64, device=self.device),
            cu_seqlens_q=None,
            num_decode_seqs=num_seqs,
            num_prefill_seqs=0,
        )
        return self.execute(token_ids, positions, batch)
