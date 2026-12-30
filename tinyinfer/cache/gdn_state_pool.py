"""Per-layer conv / recurrent state slot pools for GatedDeltaNet layers."""
from __future__ import annotations

from collections.abc import Sequence

import torch


class GDNStatePool:
    """State slots for the GDN layers, indexed by model layer id.

    - ``conv_state``: ``(num_layers, num_slots, conv_dim, kernel_size - 1)`` in the
      model dtype (chronological, oldest first), matching ``causal_conv_decode``.
    - ``recurrent_state``: ``(num_layers, num_slots, num_v_heads, head_v_dim, head_k_dim)``
      in float32 (value-major rows), matching ``attention_gdn``.
    """

    def __init__(
        self,
        layer_ids: Sequence[int],
        conv_dim: int,
        conv_kernel_size: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        num_slots: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        self.layer_ids = tuple(layer_ids)
        self._layer_index = {layer_id: i for i, layer_id in enumerate(self.layer_ids)}
        self.num_slots = num_slots
        self.conv_state = torch.zeros(
            (len(self.layer_ids), num_slots, conv_dim, conv_kernel_size - 1),
            dtype=dtype,
            device=device,
        )
        self.recurrent_state = torch.zeros(
            (len(self.layer_ids), num_slots, num_v_heads, head_v_dim, head_k_dim),
            dtype=torch.float32,
            device=device,
        )

    def layer_index(self, layer_id: int) -> int:
        return self._layer_index[layer_id]

    def layer_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = self._layer_index[layer_id]
        return self.conv_state[index], self.recurrent_state[index]

    def reset_slots(self, slot_ids: Sequence[int]) -> None:
        slots = torch.tensor(list(slot_ids), dtype=torch.int64, device=self.conv_state.device)
        if slots.numel() == 0:
            return
        self.conv_state[:, slots] = 0
        self.recurrent_state[:, slots] = 0
