"""Forward driver over the paged KV pool and GDN state pool (single-slot M1 API)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..cache.gdn_state_pool import GDNStatePool
from ..cache.kv_pool import KVCachePool
from ..config import ModelConfig
from ..parallel.pp import PPProxyTensors
from .forward_batch import ForwardBatch


@dataclass
class _DecodeGraph:
    """Captured decode-only step for one batch size plus its static input buffers."""

    batch_size: int
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    seq_lens: torch.Tensor
    req_slots: torch.Tensor
    block_tables: torch.Tensor
    token_seq_ids: torch.Tensor
    batch: ForwardBatch


class ModelRunner:
    """Runs prefill / decode forwards for a model with bound paged caches.

    M1 supports one active sequence per slot; the scheduler in M2 builds on the
    same pools and ``ForwardBatch`` layout. With ``cuda_graph=True`` (CUDA only,
    ``tp_size == pp_size == 1``) pure-decode batches replay a captured CUDA
    Graph per batch size; prefill and mixed batches stay eager.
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
        cuda_graph: bool = False,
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
        self.cuda_graph = (
            bool(cuda_graph)
            and self.device.type == "cuda"
            and self.tp_size == 1
            and self.pp_size == 1
        )
        # CUDA Graph capture runs on a dedicated extra GDN slot (and temporary KV
        # blocks) so warmup/capture never touches live request state.
        self._scratch_slot: int | None = num_slots if self.cuda_graph else None
        self._decode_graphs: dict[int, _DecodeGraph] = {}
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
            num_slots=num_slots + (1 if self.cuda_graph else 0),
            dtype=self.dtype,
            device=self.device,
        )
        self.block_tables = torch.full(
            (num_slots, self.max_blocks), -1, dtype=torch.int32, device=self.device
        )
        self.slot_blocks: list[list[int]] = [[] for _ in range(num_slots)]
        self.slot_seq_lens = [0] * num_slots
        self.model.bind_cache(self.kv_pool, self.gdn_pool)
        # Prebuild the RoPE table up to max_seq_len so eager steps can skip the
        # per-step ``positions.max().item()`` host sync.
        self._static_rope = False
        rotary = getattr(self.model, "rotary", None)
        if rotary is not None:
            try:
                rotary.ensure_capacity(self.max_blocks * self.block_size)
                self._static_rope = True
            except ValueError:
                self._static_rope = False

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
            cu_seqlens = forward_batch.cu_seqlens_q_host()
            offset = forward_batch.num_decode_seqs
            indices.extend(
                offset + cu_seqlens[j + 1] - 1 for j in range(forward_batch.num_prefill_seqs)
            )
        return torch.tensor(indices, dtype=torch.int64, device=device)

    def _execute_eager(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> torch.Tensor | PPProxyTensors:
        if self.kv_pool.layer_ids and forward_batch.kv_block_ids is None:
            (
                forward_batch.kv_block_ids,
                forward_batch.kv_offsets,
            ) = self.kv_pool.token_indices(
                positions, forward_batch.token_seq_ids, forward_batch.block_tables
            )
        hidden = self.model(
            input_ids,
            positions,
            forward_batch,
            pp_proxy_tensors=pp_proxy_tensors,
            static_rope=self._static_rope,
        )
        if isinstance(hidden, PPProxyTensors):
            return hidden
        if isinstance(hidden, tuple):
            # Quantized final norm output ``(q, scale)`` feeds the W8A8 lm_head directly.
            return self._lm_head_quantized(
                hidden, forward_batch, input_ids.device
            )
        if forward_batch.num_prefill_seqs == 0:
            # Decode-only rows are all last tokens; skip the gather.
            return self.model.lm_head(hidden)
        last_indices = self._last_token_indices(forward_batch, input_ids.device)
        return self.model.lm_head(hidden[last_indices])

    def _lm_head_quantized(
        self,
        hidden: tuple[torch.Tensor, torch.Tensor],
        forward_batch: ForwardBatch,
        device: torch.device,
    ) -> torch.Tensor:
        q, scale = hidden
        out_dtype = getattr(self.model, "dtype", torch.float32)
        if forward_batch.num_prefill_seqs == 0:
            return self.model.lm_head.forward_quantized(q, scale, out_dtype=out_dtype)
        last_indices = self._last_token_indices(forward_batch, device)
        return self.model.lm_head.forward_quantized(
            q[last_indices], scale[last_indices], out_dtype=out_dtype
        )

    def _decode_graph_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Decode-only step: one token per row, so every hidden row is a last token."""
        if self.kv_pool.layer_ids:
            (
                forward_batch.kv_block_ids,
                forward_batch.kv_offsets,
            ) = self.kv_pool.token_indices(
                positions, forward_batch.token_seq_ids, forward_batch.block_tables
            )
        hidden = self.model(input_ids, positions, forward_batch, static_rope=True)
        if isinstance(hidden, tuple):
            return self._lm_head_quantized(hidden, forward_batch, input_ids.device)
        return self.model.lm_head(hidden)

    def _capture_decode_graph(self, batch_size: int) -> _DecodeGraph | None:
        """Capture a decode-only graph for ``batch_size`` using scratch state."""
        if not self.cuda_graph or self._scratch_slot is None:
            return None
        try:
            scratch_blocks = self.kv_pool.allocate(batch_size)
        except RuntimeError:
            # Not enough spare KV blocks right now; fall back to eager this step.
            return None
        try:
            device = self.device
            rotary = getattr(self.model, "rotary", None)
            if rotary is not None:
                rotary.ensure_capacity(self.max_blocks * self.block_size)
            input_ids = torch.zeros(batch_size, dtype=torch.int64, device=device)
            positions = torch.zeros(batch_size, dtype=torch.int64, device=device)
            seq_lens = torch.ones(batch_size, dtype=torch.int32, device=device)
            req_slots = torch.full(
                (batch_size,), self._scratch_slot, dtype=torch.int64, device=device
            )
            block_tables = torch.full(
                (batch_size, self.max_blocks), -1, dtype=torch.int32, device=device
            )
            block_tables[:, 0] = torch.tensor(scratch_blocks, dtype=torch.int32, device=device)
            token_seq_ids = torch.arange(batch_size, dtype=torch.int64, device=device)
            batch = ForwardBatch(
                seq_lens=seq_lens,
                req_slots=req_slots,
                block_tables=block_tables,
                token_seq_ids=token_seq_ids,
                cu_seqlens_q=None,
                num_decode_seqs=batch_size,
                num_prefill_seqs=0,
            )
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._decode_graph_forward(input_ids, positions, batch)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self._decode_graph_forward(input_ids, positions, batch)
            return _DecodeGraph(
                batch_size=batch_size,
                graph=graph,
                output=output,
                input_ids=input_ids,
                positions=positions,
                seq_lens=seq_lens,
                req_slots=req_slots,
                block_tables=block_tables,
                token_seq_ids=token_seq_ids,
                batch=batch,
            )
        finally:
            # The scratch blocks are only referenced by the captured buffer, which
            # is overwritten with live block tables before every replay.
            self.kv_pool.free(scratch_blocks)

    def _run_decode_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        batch_size = forward_batch.num_decode_seqs
        entry = self._decode_graphs.get(batch_size)
        if entry is None:
            entry = self._capture_decode_graph(batch_size)
            if entry is None:
                return self._execute_eager(input_ids, positions, forward_batch)
            self._decode_graphs[batch_size] = entry
        entry.input_ids.copy_(input_ids)
        entry.positions.copy_(positions)
        entry.seq_lens.copy_(forward_batch.seq_lens)
        entry.req_slots.copy_(forward_batch.req_slots)
        entry.block_tables.copy_(forward_batch.block_tables)
        # token_seq_ids is always arange(B) for a decode-only batch; the static buffer holds it.
        entry.graph.replay()
        return entry.output.clone()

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
        or a :class:`PPProxyTensors` hand-off on earlier stages. Decode-only
        batches replay a CUDA Graph when enabled.
        """
        if (
            self.cuda_graph
            and pp_proxy_tensors is None
            and forward_batch.num_prefill_seqs == 0
            and forward_batch.num_decode_seqs > 0
            and tuple(forward_batch.block_tables.shape)
            == (forward_batch.num_decode_seqs, self.max_blocks)
        ):
            return self._run_decode_graph(input_ids, positions, forward_batch)
        return self._execute_eager(input_ids, positions, forward_batch, pp_proxy_tensors)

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
