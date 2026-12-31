"""Continuous batching scheduler: KV block allocation, state slots and request lifecycle."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import torch

from ..config import ModelConfig
from ..executor.forward_batch import ForwardBatch
from ..executor.model_runner import ModelRunner
from ..sampling.sampler import Sampler, SamplingParams
from .prefix_cache import PrefixCache


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    sampling_params: SamplingParams
    output_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    finish_reason: str | None = None
    error: str | None = None
    # Scheduler-managed state.
    slot: int | None = None
    block_ids: list[int] = field(default_factory=list)
    seq_len: int = 0  # tokens currently stored in the KV cache
    prefilled: bool = False
    generator: torch.Generator | None = None
    # Prefix-cache / chunked-prefill state.
    prefix_len: int = 0  # matched cached prefix tokens skipped during prefill
    prefill_offset: int = 0  # prompt tokens already processed (KV / GDN state ready)
    block_hashes: list[str | None] = field(default_factory=list)
    prompt_hashes: list[str] | None = None  # lazily cached chain hashes of prompt blocks
    registered_blocks: int = 0  # leading blocks already registered in the prefix cache
    match_cache: tuple[int, int, object, int] | None = None  # (kv_ver, state_ver, match, evictable)

    @property
    def is_finished(self) -> bool:
        return self.status == RequestStatus.FINISHED


@dataclass
class StepOutput:
    request_id: str
    token_id: int | None
    finished: bool
    finish_reason: str | None = None
    error: str | None = None


class Scheduler:
    """FIFO continuous batching scheduler.

    Each step batches all running sequences as decode tokens (one token each,
    rows ``[0, num_decode_seqs)``) plus newly admitted prompts as a ragged
    prefill group (rows ``[num_decode_seqs, num_seqs)``). No chunked prefill and
    no preemption in v1: a prompt is admitted only when it fits the remaining
    token budget and the free KV blocks / state slots.
    """

    def __init__(
        self,
        runner: ModelRunner,
        config: ModelConfig,
        *,
        max_running_reqs: int = 8,
        max_num_batched_tokens: int = 8192,
        max_context_len: int = 32768,
        eos_token_ids: Sequence[int] = (),
        prefix_cache: bool = False,
        prefix_cache_state_interval: int = 256,
        prefix_cache_max_states: int = 4,
        prefix_cache_state_dtype: str = "int8",
    ) -> None:
        if max_running_reqs <= 0:
            raise ValueError("max_running_reqs must be positive")
        if runner.gdn_pool.num_slots < max_running_reqs:
            raise ValueError(
                f"GDN state pool has {runner.gdn_pool.num_slots} slots, "
                f"need max_running_reqs={max_running_reqs}"
            )
        self.runner = runner
        self.config = config
        self.kv_pool = runner.kv_pool
        self.gdn_pool = runner.gdn_pool
        self.block_size = runner.block_size
        self.max_blocks = runner.max_blocks
        self.device = runner.device
        self.max_running_reqs = max_running_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_context_len = min(max_context_len, self.max_blocks * self.block_size)
        self.eos_token_ids = {int(token_id) for token_id in eos_token_ids}
        self.sampler = Sampler()
        self.block_tables = torch.full(
            (max_running_reqs, self.max_blocks), -1, dtype=torch.int32, device=self.device
        )
        self.free_slots: list[int] = list(range(max_running_reqs - 1, -1, -1))
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self._next_request_id = 0
        self._token_seq_ids_cache: dict[int, torch.Tensor] = {}
        self.prefix_cache_enabled = bool(prefix_cache)
        self.prefix_cache: PrefixCache | None = (
            PrefixCache(
                self.kv_pool,
                self.gdn_pool,
                block_size=self.block_size,
                state_interval=prefix_cache_state_interval,
                max_states=prefix_cache_max_states,
                state_dtype=prefix_cache_state_dtype,
            )
            if self.prefix_cache_enabled
            else None
        )
        if self.prefix_cache is not None:
            self.kv_pool.set_eviction_listener(self.prefix_cache.drop_state)
        self.prefix_cache_stats = {
            "queries": 0,
            "hits": 0,
            "matched_tokens": 0,
            "prefill_tokens": 0,
            "checkpoint_hits": 0,
        }

    # ------------------------------------------------------------------ requests
    def add_request(
        self,
        prompt_ids: Sequence[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
    ) -> Request:
        prompt = [int(token_id) for token_id in prompt_ids]
        if not prompt:
            raise ValueError("prompt must not be empty")
        params = sampling_params if sampling_params is not None else SamplingParams()
        if request_id is None:
            request_id = f"req-{self._next_request_id}"
            self._next_request_id += 1
        request = Request(request_id=request_id, prompt_ids=prompt, sampling_params=params)

        if params.max_new_tokens == 0:
            request.status = RequestStatus.FINISHED
            request.finish_reason = "length"
            return request
        error = None
        if len(prompt) > self.max_context_len:
            error = f"prompt length {len(prompt)} exceeds max_context_len {self.max_context_len}"
        elif math.ceil(len(prompt) / self.block_size) > self.kv_pool.num_blocks:
            error = "prompt does not fit in the KV cache pool"
        if error is not None:
            request.status = RequestStatus.FINISHED
            request.finish_reason = "error"
            request.error = error
            return request

        if params.seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(params.seed))
            request.generator = generator
        self.waiting.append(request)
        return request

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def abort(self, request_id: str) -> bool:
        """Abort a waiting or running request and release its resources."""
        for request in self.waiting:
            if request.request_id == request_id:
                self.waiting.remove(request)
                request.status = RequestStatus.FINISHED
                request.finish_reason = "abort"
                return True
        for request in self.running:
            if request.request_id == request_id:
                self._finish_request(request, "abort")
                return True
        return False

    # ----------------------------------------------------------- resources
    def _allocate_slot(self, request: Request) -> int:
        slot = self.free_slots.pop()
        request.slot = slot
        self.block_tables[slot].fill_(-1)
        self.gdn_pool.reset_slots([slot])
        return slot

    def _ensure_blocks(self, request: Request, seq_len: int) -> bool:
        needed = math.ceil(seq_len / self.block_size)
        old_len = len(request.block_ids)
        if needed > old_len:
            extra = needed - old_len
            if extra > self.kv_pool.num_available_blocks:
                return False
            new_blocks = self.kv_pool.allocate(extra)
            request.block_ids.extend(new_blocks)
            if self.prefix_cache_enabled:
                request.block_hashes.extend([None] * extra)
            row = torch.tensor(new_blocks, dtype=torch.int32, device=self.device)
            self.block_tables[request.slot, old_len:needed] = row
        return True

    def _free_request_resources(self, request: Request) -> None:
        if request.block_ids:
            self.kv_pool.free(request.block_ids)
            request.block_ids = []
        if self.prefix_cache_enabled:
            request.block_hashes = []
        if request.slot is not None:
            self.block_tables[request.slot].fill_(-1)
            self.free_slots.append(request.slot)
            request.slot = None

    def _register_prefix_blocks(self, requests: Sequence[Request]) -> None:
        """Register blocks that became full in this step under their chain hashes."""
        if self.prefix_cache is None:
            return
        block_size = self.block_size
        for request in requests:
            # Tokens present in KV after this step's forward: processed prompt
            # tokens for (partial) prefills, plus the new decode token.
            written_len = request.seq_len + (1 if request.prefilled else 0)
            full_blocks = min(written_len // block_size, len(request.block_ids))
            start = request.registered_blocks
            if full_blocks <= start:
                continue
            tokens: list[int] | None = None
            for block_index in range(start, full_blocks):
                block_hash = (
                    request.block_hashes[block_index]
                    if block_index < len(request.block_hashes)
                    else None
                )
                if block_hash is None:
                    if tokens is None:
                        tokens = request.prompt_ids + request.output_ids
                    parent = request.block_hashes[block_index - 1] if block_index > 0 else None
                    block_hash = self.prefix_cache._hash_block(
                        parent,
                        tokens[block_index * block_size : (block_index + 1) * block_size],
                    )
                    request.block_hashes[block_index] = block_hash
                self.kv_pool.register_full(request.block_ids[block_index], block_hash)
            request.registered_blocks = full_blocks

    def _block_hash_at(self, request: Request, block_index: int) -> str:
        """Chain hash of ``block_index`` over prompt + generated tokens, cached on the request."""
        assert self.prefix_cache is not None
        hashes = request.block_hashes
        while len(hashes) <= block_index:
            hashes.append(None)
        if hashes[block_index] is None:
            tokens = request.prompt_ids + request.output_ids
            bs = self.block_size
            for i in range(block_index + 1):
                if hashes[i] is not None:
                    continue
                parent = hashes[i - 1] if i > 0 else None
                hashes[i] = self.prefix_cache._hash_block(
                    parent, tokens[i * bs : (i + 1) * bs]
                )
        return hashes[block_index]

    def _plan_decode_captures(self, decode_reqs: Sequence[Request]) -> dict[int, str]:
        """Plan GDN state snapshots for decode sequences that complete a full block."""
        if self.prefix_cache is None or not self.prefix_cache.has_gdn or not decode_reqs:
            return {}
        block_size = self.block_size
        cache = self.prefix_cache
        plan: dict[int, str] = {}
        planned: set[str] = set()
        for row, request in enumerate(decode_reqs):
            written_len = request.seq_len + 1
            if written_len % block_size != 0:
                continue
            block_index = written_len // block_size - 1
            if block_index >= len(request.block_ids):
                continue
            key = self._block_hash_at(request, block_index)
            if key in planned or cache.has_state(key):
                continue
            planned.add(key)
            plan[row] = key
            if len(plan) >= cache.max_states:
                break
        return plan

    def _plan_prefix_captures(
        self, prefill_reqs: Sequence[Request]
    ) -> tuple[dict[tuple[int, int], object], dict[tuple[int, int], str]]:
        """Choose GDN state snapshot boundaries for this step's prefill requests."""
        if self.prefix_cache is None or not self.prefix_cache.has_gdn or not prefill_reqs:
            return {}, {}
        block_size = self.block_size
        per_request: list[tuple[int, Request, list[int]]] = []
        for seq_index, request in enumerate(prefill_reqs):
            positions = self.prefix_cache.capture_positions(
                len(request.prompt_ids), request.prefill_offset
            )
            valid = [
                pos
                for pos in positions
                if pos <= request.seq_len
                and pos % block_size == 0
                and pos // block_size <= len(request.block_hashes)
                and request.block_hashes[pos // block_size - 1] is not None
            ]
            per_request.append((seq_index, request, valid))
        # Per request: tail boundary first, then evenly spread interval boundaries
        # (always keeping the earliest one for shared system prompts). Candidates
        # are interleaved across requests so one long prompt cannot starve others.
        max_states = self.prefix_cache.max_states
        budget = max_states - 1
        candidates: list[list[tuple[int, Request, int]]] = []
        for seq_index, request, valid in per_request:
            if not valid:
                candidates.append([])
                continue
            intervals = valid[:-1]
            if budget <= 0:
                chosen: list[int] = []
            elif len(intervals) <= budget:
                chosen = list(intervals)
            elif budget == 1:
                chosen = [intervals[0]]
            else:
                idxs = sorted(
                    {round(i * (len(intervals) - 1) / (budget - 1)) for i in range(budget)}
                )
                chosen = [intervals[j] for j in idxs]
            candidates.append([(seq_index, request, pos) for pos in [valid[-1]] + chosen])
        ordered: list[tuple[int, Request, int]] = []
        depth = 0
        while any(depth < len(cands) for cands in candidates):
            for cands in candidates:
                if depth < len(cands):
                    ordered.append(cands[depth])
            depth += 1
        capture_plan: dict[tuple[int, int], object] = {}
        capture_keys: dict[tuple[int, int], str] = {}
        planned_keys: set[str] = set()
        for seq_index, request, pos in ordered:
            if len(capture_plan) >= self.prefix_cache.max_states:
                break
            key = request.block_hashes[pos // block_size - 1]
            assert key is not None
            if key in planned_keys or self.prefix_cache.has_state(key):
                continue
            planned_keys.add(key)
            capture_plan[(seq_index, pos)] = self.prefix_cache.new_capture_buffer()
            capture_keys[(seq_index, pos)] = key
        return capture_plan, capture_keys

    def _finish_request(
        self, request: Request, finish_reason: str, error: str | None = None
    ) -> None:
        request.status = RequestStatus.FINISHED
        request.finish_reason = finish_reason
        if error is not None:
            request.error = error
        if request in self.running:
            self.running.remove(request)
        self._free_request_resources(request)

    def _check_finish(self, request: Request, token_id: int) -> tuple[bool, str | None]:
        params = request.sampling_params
        stop_ids = {int(stop_id) for stop_id in params.stop_token_ids}
        if not params.ignore_eos:
            stop_ids |= self.eos_token_ids
        if token_id in stop_ids:
            return True, "stop"
        if len(request.output_ids) >= params.max_new_tokens:
            return True, "length"
        if request.seq_len >= self.max_context_len:
            return True, "length"
        return False, None

    def _prompt_block_hashes(self, request: Request) -> list[str]:
        """Chain hashes of the request's prompt blocks, computed once per request."""
        if request.prompt_hashes is None:
            assert self.prefix_cache is not None
            request.prompt_hashes = self.prefix_cache.block_hashes(request.prompt_ids)
        return request.prompt_hashes

    # ------------------------------------------------------------------ stepping
    def step(self) -> list[StepOutput]:
        # 1. Decode group: running sequences that already prefilled.
        decode_reqs = [request for request in self.running if request.prefilled]
        budget = self.max_num_batched_tokens - len(decode_reqs)

        # 2. Prefill group: continue partially prefilled running requests first,
        # then admit waiting requests FIFO; long prompts are split across steps.
        prefill_reqs: list[Request] = []
        for request in self.running:
            if request.prefilled or budget <= 0:
                continue
            remaining = len(request.prompt_ids) - request.prefill_offset
            if remaining <= 0:
                continue
            chunk = min(remaining, budget)
            request.seq_len = request.prefill_offset + chunk
            prefill_reqs.append(request)
            budget -= chunk
        while self.waiting and self.free_slots and budget > 0:
            request = self.waiting[0]
            prompt_len = len(request.prompt_ids)
            hashes = (
                self._prompt_block_hashes(request) if self.prefix_cache is not None else None
            )
            if self.prefix_cache is not None:
                kv_version = self.kv_pool.version
                state_version = self.prefix_cache.version
                cached = request.match_cache
                if (
                    cached is not None
                    and cached[0] == kv_version
                    and cached[1] == state_version
                ):
                    match = cached[2]
                    matched_evictable = cached[3]
                else:
                    match = self.prefix_cache.match(request.prompt_ids, hashes)
                    matched_evictable = (
                        self.kv_pool.count_evictable(match.block_ids)
                        if match is not None
                        else 0
                    )
                    request.match_cache = (kv_version, state_version, match, matched_evictable)
            else:
                match = None
                matched_evictable = 0
            prefix_len = match.prefix_len if match is not None else 0
            new_tokens = prompt_len - prefix_len
            matched_blocks = len(match.block_ids) if match is not None else 0
            total_blocks = math.ceil(prompt_len / self.block_size)
            if total_blocks - matched_blocks > self.kv_pool.num_available_blocks - matched_evictable:
                break
            self.waiting.popleft()
            self._allocate_slot(request)
            request.prefix_len = prefix_len
            if match is not None and prefix_len > 0:
                self.kv_pool.acquire_many(match.block_ids)
                request.block_ids = list(match.block_ids)
                request.block_hashes = list(match.block_hashes)
                request.registered_blocks = len(request.block_ids)
                row = torch.tensor(request.block_ids, dtype=torch.int32, device=self.device)
                self.block_tables[request.slot, : len(request.block_ids)] = row
                if self.prefix_cache is not None:
                    self.prefix_cache_stats["hits"] += 1
                    self.prefix_cache_stats["matched_tokens"] += prefix_len
                    if match.checkpoint_key is not None and self.prefix_cache.has_gdn:
                        if self.prefix_cache.restore_state(match.checkpoint_key, request.slot):
                            self.prefix_cache_stats["checkpoint_hits"] += 1
            else:
                request.block_ids = []
                request.block_hashes = []
                request.registered_blocks = 0
            assert self._ensure_blocks(request, prompt_len)
            if self.prefix_cache is not None:
                assert hashes is not None
                for block_index in range(min(len(hashes), len(request.block_hashes))):
                    request.block_hashes[block_index] = hashes[block_index]
                self.prefix_cache_stats["queries"] += 1
                self.prefix_cache_stats["prefill_tokens"] += new_tokens
            chunk = min(new_tokens, budget)
            request.prefill_offset = prefix_len
            request.seq_len = prefix_len + chunk
            request.prefilled = False
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            prefill_reqs.append(request)
            budget -= chunk

        # 3. Make sure each decode sequence has room for its new token.
        outputs: list[StepOutput] = []
        active_decode_reqs: list[Request] = []
        for request in decode_reqs:
            if self._ensure_blocks(request, request.seq_len + 1):
                active_decode_reqs.append(request)
            else:
                self._finish_request(request, "abort", error="KV cache out of blocks")
                outputs.append(StepOutput(request.request_id, None, True, "abort", request.error))
        decode_reqs = active_decode_reqs
        if not decode_reqs and not prefill_reqs:
            return outputs
        decode_capture_plan: dict[int, str] = (
            self._plan_decode_captures(decode_reqs) if decode_reqs else {}
        )

        # 4. Build the mixed batch: decode tokens first, then ragged prefill tokens.
        num_decode = len(decode_reqs)
        num_prefill = len(prefill_reqs)
        batch_reqs = decode_reqs + prefill_reqs
        req_slots_list = [request.slot for request in batch_reqs]
        req_slots = torch.tensor(req_slots_list, dtype=torch.int64, device=self.device)
        block_tables = self.block_tables[req_slots]

        input_ids: list[int] = [request.output_ids[-1] for request in decode_reqs]
        positions: list[int] = [request.seq_len for request in decode_reqs]
        seq_lens: list[int] = [request.seq_len + 1 for request in decode_reqs]
        token_seq_ids: list[int] = list(range(num_decode))
        cu_seqlens_q: list[int] = [0]
        prefix_lens: list[int] | None = (
            [request.prefill_offset for request in prefill_reqs]
            if num_prefill > 0
            else None
        )
        for j, request in enumerate(prefill_reqs):
            prompt = request.prompt_ids
            start = request.prefill_offset
            end = request.seq_len
            suffix = prompt[start:end]
            input_ids.extend(suffix)
            positions.extend(range(start, end))
            seq_lens.append(len(prompt))
            token_seq_ids.extend([num_decode + j] * len(suffix))
            cu_seqlens_q.append(cu_seqlens_q[-1] + len(suffix))

        capture_plan: dict[tuple[int, int], object] = {}
        capture_keys: dict[tuple[int, int], str] = {}
        if num_prefill > 0 and self.prefix_cache is not None:
            capture_plan, capture_keys = self._plan_prefix_captures(prefill_reqs)

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
        positions_tensor = torch.tensor(positions, dtype=torch.int64, device=self.device)
        if num_prefill == 0:
            # Pure decode always uses rows 0..B-1; reuse the cached arange tensor.
            token_seq_ids_tensor = self._token_seq_ids_cache.get(num_decode)
            if token_seq_ids_tensor is None:
                token_seq_ids_tensor = torch.arange(
                    num_decode, dtype=torch.int64, device=self.device
                )
                self._token_seq_ids_cache[num_decode] = token_seq_ids_tensor
        else:
            token_seq_ids_tensor = torch.tensor(
                token_seq_ids, dtype=torch.int64, device=self.device
            )
        forward_batch = ForwardBatch(
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=self.device),
            req_slots=req_slots,
            req_slots_list=req_slots_list,
            block_tables=block_tables,
            token_seq_ids=token_seq_ids_tensor,
            cu_seqlens_q=(
                torch.tensor(cu_seqlens_q, dtype=torch.int32, device=self.device)
                if num_prefill > 0
                else None
            ),
            cu_seqlens_q_list=cu_seqlens_q if num_prefill > 0 else None,
            num_decode_seqs=num_decode,
            num_prefill_seqs=num_prefill,
            prefix_lens=prefix_lens,
            prefix_capture=capture_plan or None,
        )
        logits = self.runner.execute(input_ids_tensor, positions_tensor, forward_batch)
        self._register_prefix_blocks(batch_reqs)
        if capture_plan and self.prefix_cache is not None:
            for capture_slot, buffer in capture_plan.items():
                self.prefix_cache.commit_capture(capture_keys[capture_slot], buffer)
        if decode_capture_plan and self.prefix_cache is not None:
            for row, key in decode_capture_plan.items():
                self.prefix_cache.capture_slot(key, batch_reqs[row].slot)
        tokens = self.sampler.sample(
            logits,
            [request.sampling_params for request in batch_reqs],
            [request.generator for request in batch_reqs],
        )

        # 5. Commit sampled tokens and finish completed requests.
        for request, token_id in zip(batch_reqs, tokens, strict=True):
            if request in prefill_reqs:
                if request.seq_len < len(request.prompt_ids):
                    # Partial prefill chunk: state is ready, no token sampled yet.
                    request.prefill_offset = request.seq_len
                    continue
                request.prefilled = True
            else:
                request.seq_len += 1
            request.output_ids.append(token_id)
            finished, finish_reason = self._check_finish(request, token_id)
            if finished:
                self._finish_request(request, finish_reason)
            outputs.append(
                StepOutput(
                    request.request_id,
                    token_id,
                    finished,
                    finish_reason,
                    request.error if finished else None,
                )
            )
        return outputs

    def _ensure_blocks_preview(self, request: Request, seq_len: int) -> bool:
        """Check whether ``seq_len`` tokens fit without mutating state."""
        needed = math.ceil(seq_len / self.block_size)
        return needed - len(request.block_ids) <= self.kv_pool.num_free_blocks
