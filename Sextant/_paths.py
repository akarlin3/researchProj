"""Path wiring for Sextant scripts and notebooks.

Adds ``sextant-core/`` and ``sextant-core/src/`` to ``sys.path`` so local
scripts can import :mod:`sextant` and :mod:`sextant_core` without installation.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../Sextant
_CORE = os.path.join(_HERE, "sextant-core")                  # sextant package
_SRC = os.path.join(_CORE, "src")                            # sextant_core src layout

for p in (_SRC, _CORE):
    if p not in sys.path:
        sys.path.insert(0, p)
