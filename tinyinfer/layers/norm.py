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

    def forward_add(
        self, x: torch.Tensor, residual: torch.Tensor, *, inplace: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused residual add + norm: returns ``(x + residual, norm(x + residual))``.

        With ``inplace=True`` the residual stream is updated in place (no
        residual allocation), which is safe when ``residual`` is not reused.
        """
        return tinyops.add_gemma_rmsnorm(
            x.contiguous(), residual.contiguous(), self.weight, self.eps, inplace=inplace
        )

    def forward_quant(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused norm + per-token int8 quantization: returns ``(q, scale)``."""
        return tinyops.gemma_rmsnorm_quant(x.contiguous(), self.weight, self.eps)

    def forward_add_quant(
        self, x: torch.Tensor, residual: torch.Tensor, *, inplace: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused residual add + norm + per-token int8 quantization."""
        return tinyops.add_gemma_rmsnorm_quant(
            x.contiguous(), residual.contiguous(), self.weight, self.eps, inplace=inplace
        )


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

    def forward_quant(
        self, x: torch.Tensor, gate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused gated norm + per-token int8 quantization: returns ``(q, scale)``.

        ``x`` / ``gate`` shaped ``(T, num_v_heads, head_v_dim)``: the norm runs per
        head over ``head_v_dim`` and the int8 scale is per token over the flattened
        ``num_v_heads * head_v_dim`` row, matching ``quantize_per_token(norm(...))``.
        """
        return tinyops.rmsnorm_silu_mul_quant(
            x.contiguous(), gate.contiguous(), self.weight, self.eps
        )
