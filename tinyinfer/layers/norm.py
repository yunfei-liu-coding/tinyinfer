"""RMSNorm variants backed by tinyops."""
from __future__ import annotations

import tinyops
import torch
from torch import nn


class GemmaRMSNorm(nn.Module):
    """``y = x * rsqrt(mean(x^2) + eps) * (1 + weight)`` (Qwen3.5 RMSNorm)."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tinyops.gemma_rmsnorm(x.contiguous(), self.weight, self.eps)


class RMSNormGated(nn.Module):
    """``y = rmsnorm(x, weight, eps) * silu(gate)`` (Qwen3.5 GDN output norm)."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return tinyops.rmsnorm_silu_mul(x.contiguous(), gate.contiguous(), self.weight, self.eps)
