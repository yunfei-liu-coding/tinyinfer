"""1D RoPE cos/sin cache for partial rotary embeddings (text-only positions)."""
from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Builds cos/sin tables in the half-repeat layout expected by ``tinyops.apply_rope``."""

    def __init__(
        self,
        rotary_dim: int,
        base: float,
        max_position_embeddings: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
        self.rotary_dim = rotary_dim
        self.base = base
        self.max_position_embeddings = max_position_embeddings
        inv_freq = 1.0 / (
            base
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer(
            "cos_cache",
            torch.empty(0, rotary_dim, dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "sin_cache",
            torch.empty(0, rotary_dim, dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "cos_sin_cache",
            torch.empty(0, rotary_dim, dtype=torch.float32, device=device),
            persistent=False,
        )

    @torch.no_grad()
    def _build_cache(self, length: int) -> None:
        positions = torch.arange(length, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cache = emb.cos().contiguous()
        self.sin_cache = emb.sin().contiguous()
        half = self.rotary_dim // 2
        self.cos_sin_cache = torch.cat(
            (self.cos_cache[:, :half], self.sin_cache[:, :half]), dim=-1
        ).contiguous()

    @torch.no_grad()
    def ensure_capacity(self, length: int) -> None:
        """Prebuild the cos/sin tables up to ``length`` positions (no host sync afterwards)."""
        if length > self.max_position_embeddings:
            raise ValueError(
                f"position {length - 1} exceeds max_position_embeddings={self.max_position_embeddings}"
            )
        if length > self.cos_cache.shape[0]:
            self._build_cache(length)

    def forward(
        self, positions: torch.Tensor, *, static: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up cos/sin for ``positions``.

        ``static=True`` skips the ``max().item()`` capacity check so the lookup is
        safe inside CUDA Graph capture; the caller must have called
        :meth:`ensure_capacity` beforehand.
        """
        if positions.numel() == 0:
            raise ValueError("positions must not be empty")
        if not static:
            max_pos = int(positions.max().item()) + 1
            if max_pos > self.max_position_embeddings:
                raise ValueError(
                    f"position {max_pos - 1} exceeds max_position_embeddings={self.max_position_embeddings}"
                )
            self.ensure_capacity(max_pos)
        pos = positions.to(torch.int64)
        return self.cos_cache[pos], self.sin_cache[pos]
