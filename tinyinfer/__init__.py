"""tinyinfer: a small LLM inference framework for Qwen3.5."""
from __future__ import annotations

import os as _os
import sys as _sys

# tinyops lives in a sibling repository (../tinyops) whose inner package is
# ``tinyops/tinyops``. Prepend that repository so ``import tinyops`` resolves to
# the real package even when the workspace root (which also contains a
# ``tinyops`` directory without ``__init__.py``) is on sys.path.
_TINYOPS_REPO = _os.path.abspath(
    _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "..", "tinyops")
)
if _os.path.isfile(
    _os.path.join(_TINYOPS_REPO, "tinyops", "__init__.py")
) and _TINYOPS_REPO not in _sys.path:
    _sys.path.insert(0, _TINYOPS_REPO)

__version__ = "0.1.0"

from .config import ModelConfig, ServerArgs

__all__ = ["ModelConfig", "ServerArgs", "__version__"]
