"""Pytest configuration ensuring self-contained local ``levy`` resolution."""
from __future__ import annotations

import sys
from pathlib import Path

LEVY_ROOT = Path(__file__).resolve().parents[1]
if str(LEVY_ROOT) in sys.path:
    sys.path.remove(str(LEVY_ROOT))
sys.path.insert(0, str(LEVY_ROOT))
