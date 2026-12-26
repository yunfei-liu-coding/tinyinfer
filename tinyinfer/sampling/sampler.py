"""Token sampling with temperature / top-k / top-p."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = 128
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")


class Sampler:
    """Per-row sampling from logits ``(B, vocab)``."""

    @torch.no_grad()
    def sample(
        self,
        logits: torch.Tensor,
        params: Sequence[SamplingParams],
        generators: Sequence[torch.Generator | None] | None = None,
    ) -> list[int]:
        if logits.shape[0] != len(params):
            raise ValueError(
                f"logits batch {logits.shape[0]} does not match {len(params)} sampling params"
            )
        if generators is None:
            generators = [None] * len(params)
        return [
            _sample_row(row, param, generator)
            for row, param, generator in zip(logits, params, generators, strict=True)
        ]


def _sample_row(
    logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None
) -> int:
    if params.temperature <= 0:
        return int(torch.argmax(logits).item())
    scores = logits.float() / params.temperature
    if 0 < params.top_k < scores.shape[-1]:
        top_values = torch.topk(scores, params.top_k).values
        scores = scores.masked_fill(scores < top_values[-1], float("-inf"))
    if params.top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # Keep tokens while the probability mass before them is within top_p.
        remove = (cumulative - probs) > params.top_p
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.empty_like(scores)
        scores.scatter_(0, sorted_indices, sorted_scores)
    probs = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())
