"""Base model interface."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


class BaseModel(nn.Module):
    """A model loads weights from a stream of ``(checkpoint_name, tensor)`` pairs."""

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        raise NotImplementedError
