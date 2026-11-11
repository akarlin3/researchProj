"""Project Levy: Identifiability of Fractional Diffusion Orders in Anomalous Diffusion MRI.

Self-contained theoretical and numerical package for studying parameter identifiability,
Fisher information geometry, boundary railing, and conformal uncertainty calibration in
stretched-exponential (Kohlrausch-Williams-Watts) and Continuous-Time Random Walk (CTRW /
Mittag-Leffler) diffusion MRI models.
"""
from __future__ import annotations

import importlib

from . import estimators, fim, forward

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "forward",
    "fim",
    "estimators",
    "invivo",
    "experiments",
]


def __getattr__(name: str):
    if name in ("experiments", "invivo"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
