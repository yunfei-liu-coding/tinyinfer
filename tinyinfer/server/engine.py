"""Background engine: loads model/tokenizer and drives the scheduler loop."""
from __future__ import annotations

import queue
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from ..cache.scheduler import Scheduler
from ..config import ModelConfig, ServerArgs
from ..executor.model_runner import ModelRunner
from ..models.registry import load_model
from ..sampling.sampler import SamplingParams
from .tokenizer import Tokenizer


@dataclass
class EngineEvent:
    request_id: str
    token_id: int | None = None
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None


@dataclass
class _PendingRequest:
    request_id: str
    prompt_ids: list[int]
    sampling_params: SamplingParams
    notify: Callable[[EngineEvent], None]


def _noop_notify(event: EngineEvent) -> None:
    return None


class Engine:
    """Owns the model, the scheduler and a background generation thread."""

    def __init__(
        self,
        args: ServerArgs,
        *,
        eos_token_ids: Sequence[int] | None = None,
    ) -> None:
        self.args = args
        self.device = torch.device(args.device)
        self.dtype = args.torch_dtype
        self.model_name = args.model_name
        self.config = ModelConfig.from_pretrained(args.model_path)
        self.tokenizer = Tokenizer(args.model_path)
        self.model = load_model(
            args.model_path, device=self.device, dtype=self.dtype, quantization=args.quantization
        )
        self.model.eval()

        num_full_layers = len(
            getattr(
                self.model,
                "full_attention_layer_ids",
                [
                    i
                    for i, layer_type in enumerate(self.config.layer_types)
                    if layer_type == "full_attention"
                ],
            )
        )
        num_kv_heads = int(getattr(self.model, "num_kv_heads", self.config.num_key_value_heads))
        dtype_bytes = torch.empty((), dtype=self.dtype).element_size()
        bytes_per_block = (
            num_full_layers
            * 2
            * num_kv_heads
            * args.block_size
            * self.config.head_dim
            * dtype_bytes
        )
        if bytes_per_block > 0:
            num_blocks = max(1, int(args.kv_cache_mb) * 1024 * 1024 // bytes_per_block)
        else:
            num_blocks = 1
        self.runner = ModelRunner(
            self.model,
            self.config,
            max_seq_len=args.max_context_len,
            block_size=args.block_size,
            num_slots=args.max_running_reqs,
            num_blocks=num_blocks,
            cuda_graph=args.cuda_graph,
        )
        if eos_token_ids is None:
            eos_token_ids = self.tokenizer.eos_token_ids
        self.scheduler = Scheduler(
            self.runner,
            self.config,
            max_running_reqs=args.max_running_reqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_context_len=args.max_context_len,
            eos_token_ids=eos_token_ids,
            prefix_cache=args.enable_prefix_caching,
            prefix_cache_state_interval=args.prefix_cache_state_interval,
            prefix_cache_max_states=args.prefix_cache_max_states,
            prefix_cache_state_dtype=args.prefix_cache_state_dtype,
        )
        self._incoming: queue.Queue = queue.Queue()
        self._pending: dict[str, _PendingRequest] = {}
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="tinyinfer-engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def close(self) -> None:
        """Stop the background thread and drop model/cache references."""
        self.stop()
        self._pending.clear()
        self.model = None  # type: ignore[assignment]
        self.runner = None  # type: ignore[assignment]
        self.scheduler = None  # type: ignore[assignment]

    # ------------------------------------------------------------------ public API
    def add_request(
        self,
        prompt_ids: Sequence[int],
        sampling_params: SamplingParams | None = None,
        notify: Callable[[EngineEvent], None] | None = None,
        request_id: str | None = None,
    ) -> str:
        if notify is None:
            notify = _noop_notify
        if request_id is None:
            request_id = f"req-{uuid.uuid4().hex[:12]}"
        pending = _PendingRequest(
            request_id=request_id,
            prompt_ids=[int(token_id) for token_id in prompt_ids],
            sampling_params=sampling_params if sampling_params is not None else SamplingParams(),
            notify=notify,
        )
        self._incoming.put(("add", pending))
        self._wake_event.set()
        return request_id

    def abort(self, request_id: str) -> None:
        self._incoming.put(("abort", request_id))
        self._wake_event.set()

    # ------------------------------------------------------------------ loop internals
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._drain_incoming()
            if self.scheduler.has_unfinished_requests():
                try:
                    outputs = self.scheduler.step()
                except Exception as exc:  # noqa: BLE001 - keep server alive, fail active requests
                    self._fail_active(exc)
                    continue
                for output in outputs:
                    pending = self._pending.get(output.request_id)
                    if pending is None:
                        continue
                    if output.finished:
                        self._pending.pop(output.request_id, None)
                    pending.notify(
                        EngineEvent(
                            request_id=output.request_id,
                            token_id=output.token_id,
                            finished=output.finished,
                            finish_reason=output.finish_reason,
                            error=output.error,
                        )
                    )
            else:
                self._wake_event.wait(timeout=0.05)
                self._wake_event.clear()

    def _drain_incoming(self) -> None:
        while True:
            try:
                kind, payload = self._incoming.get_nowait()
            except queue.Empty:
                break
            if kind == "add":
                self._handle_add(payload)
            elif kind == "abort":
                self._handle_abort(payload)

    def _handle_add(self, pending: _PendingRequest) -> None:
        self._pending[pending.request_id] = pending
        request = self.scheduler.add_request(pending.prompt_ids, pending.sampling_params, request_id=pending.request_id)
        if request.is_finished:
            self._pending.pop(pending.request_id, None)
            pending.notify(
                EngineEvent(
                    request_id=pending.request_id,
                    finished=True,
                    finish_reason=request.finish_reason,
                    error=request.error,
                )
            )

    def _handle_abort(self, request_id: str) -> None:
        pending = self._pending.pop(request_id, None)
        if pending is None:
            return
        self.scheduler.abort(request_id)
        pending.notify(EngineEvent(request_id=request_id, finished=True, finish_reason="abort"))

    def _fail_active(self, exc: Exception) -> None:
        for request_id, pending in list(self._pending.items()):
            self.scheduler.abort(request_id)
            pending.notify(
                EngineEvent(
                    request_id=request_id,
                    finished=True,
                    finish_reason="error",
                    error=str(exc),
                )
            )
        self._pending.clear()
