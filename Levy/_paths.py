"""Self-contained path wiring for Project Levy.

Ensures ``import levy`` resolves to ``Levy/levy`` from any working directory
without touching or importing any sibling project outside ``Levy/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

LEVY_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = LEVY_ROOT / "results"
FIGURES_DIR = LEVY_ROOT / "figures"
PAPER_DIR = LEVY_ROOT / "paper"


def ensure_levy_path() -> str:
    """Prepend ``Levy/`` to ``sys.path`` so ``import levy`` resolves locally."""
    root_str = str(LEVY_ROOT)
    if sys.path[:1] != [root_str]:
        if root_str in sys.path:
            sys.path.remove(root_str)
        sys.path.insert(0, root_str)
    return root_str
