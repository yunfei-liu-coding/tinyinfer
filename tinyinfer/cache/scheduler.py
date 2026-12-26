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
        elif len(prompt) > self.max_num_batched_tokens:
            error = (
                f"prompt length {len(prompt)} exceeds "
                f"max_num_batched_tokens {self.max_num_batched_tokens}"
            )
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
        if needed > len(request.block_ids):
            extra = needed - len(request.block_ids)
            if extra > self.kv_pool.num_free_blocks:
                return False
            request.block_ids.extend(self.kv_pool.allocate(extra))
            row = torch.tensor(request.block_ids, dtype=torch.int32, device=self.device)
            self.block_tables[request.slot, : len(request.block_ids)] = row
        return True

    def _free_request_resources(self, request: Request) -> None:
        if request.block_ids:
            self.kv_pool.free(request.block_ids)
            request.block_ids = []
        if request.slot is not None:
            self.block_tables[request.slot].fill_(-1)
            self.free_slots.append(request.slot)
            request.slot = None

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

    # ------------------------------------------------------------------ stepping
    def step(self) -> list[StepOutput]:
        # 1. Decode group: running sequences that already prefilled.
        decode_reqs = [request for request in self.running if request.prefilled]
        budget = self.max_num_batched_tokens - len(decode_reqs)

        # 2. Admit waiting requests as the prefill group (FIFO, no chunked prefill).
        prefill_reqs: list[Request] = []
        while self.waiting and self.free_slots and budget > 0:
            request = self.waiting[0]
            prompt_len = len(request.prompt_ids)
            if prompt_len > budget:
                break
            if not self._ensure_blocks_preview(request, prompt_len):
                break
            self.waiting.popleft()
            self._allocate_slot(request)
            assert self._ensure_blocks(request, prompt_len)
            request.seq_len = prompt_len
            request.prefilled = False
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            prefill_reqs.append(request)
            budget -= prompt_len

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

        # 4. Build the mixed batch: decode tokens first, then ragged prefill tokens.
        num_decode = len(decode_reqs)
        num_prefill = len(prefill_reqs)
        batch_reqs = decode_reqs + prefill_reqs
        req_slots = torch.tensor(
            [request.slot for request in batch_reqs], dtype=torch.int64, device=self.device
        )
        block_tables = self.block_tables[req_slots]

        input_ids: list[int] = [request.output_ids[-1] for request in decode_reqs]
        positions: list[int] = [request.seq_len for request in decode_reqs]
        seq_lens: list[int] = [request.seq_len + 1 for request in decode_reqs]
        token_seq_ids: list[int] = list(range(num_decode))
        cu_seqlens_q: list[int] = [0]
        for j, request in enumerate(prefill_reqs):
            prompt = request.prompt_ids
            input_ids.extend(prompt)
            positions.extend(range(len(prompt)))
            seq_lens.append(len(prompt))
            token_seq_ids.extend([num_decode + j] * len(prompt))
            cu_seqlens_q.append(cu_seqlens_q[-1] + len(prompt))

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
            block_tables=block_tables,
            token_seq_ids=token_seq_ids_tensor,
            cu_seqlens_q=(
                torch.tensor(cu_seqlens_q, dtype=torch.int32, device=self.device)
                if num_prefill > 0
                else None
            ),
            num_decode_seqs=num_decode,
            num_prefill_seqs=num_prefill,
        )
        logits = self.runner.execute(input_ids_tensor, positions_tensor, forward_batch)
        tokens = self.sampler.sample(
            logits,
            [request.sampling_params for request in batch_reqs],
            [request.generator for request in batch_reqs],
        )

        # 5. Commit sampled tokens and finish completed requests.
        for request, token_id in zip(batch_reqs, tokens, strict=True):
            if request in prefill_reqs:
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
