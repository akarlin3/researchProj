"""Sextant Core — OSIPI-ready bi-exponential IVIM-DWI fitting and boundary-railing diagnostics.

Exposes the primary public API:
- :func:`fit_ivim` — two-step segmented and simultaneous bounded NLLS IVIM fitting
  for 1D, 2D, 3D, and NIfTI diffusion-weighted imaging data, with automatic
  boundary-railing classification for :math:`D^*`.
- :func:`generate_synthetic_phantom` — 1D/2D synthetic bi-exponential IVIM signal
  generator with configurable Rician or Gaussian noise.
"""
from __future__ import annotations

from .fitting import (
    DEFAULT_B_THRESH,
    DEFAULT_BOUNDS_D,
    DEFAULT_BOUNDS_D_STAR,
    DEFAULT_BOUNDS_F,
    DEFAULT_BVALS,
    DEFAULT_RAIL_TOL,
    IVIMFitResult,
    classify_railing,
    fit_ivim,
    fit_nlls_voxel,
    fit_segmented_voxel,
)
from .phantom import (
    DEFAULT_PHANTOM_BVALS,
    SyntheticPhantom,
    generate_synthetic_phantom,
    ivim_forward_model,
)

__all__ = [
    "DEFAULT_B_THRESH",
    "DEFAULT_BOUNDS_D",
    "DEFAULT_BOUNDS_D_STAR",
    "DEFAULT_BOUNDS_F",
    "DEFAULT_BVALS",
    "DEFAULT_PHANTOM_BVALS",
    "DEFAULT_RAIL_TOL",
    "IVIMFitResult",
    "SyntheticPhantom",
    "classify_railing",
    "fit_ivim",
    "fit_nlls_voxel",
    "fit_segmented_voxel",
    "generate_synthetic_phantom",
    "ivim_forward_model",
]
__version__ = "0.1.0"
