"""Sextant — boundary-railing as the primary, assumption-free IVIM diagnostic.

A *sextant* measures an angle to the horizon; here we measure how often a
conventional non-linear least-squares (NLLS) bi-exponential IVIM fit runs aground
on its own parameter *horizon* — the optimisation bounds. That a large fraction
of fits rail to a bound is a fact about the optimiser, not about any calibration
model, so it cannot be "overextended": it needs no ground truth and no
trust-in-our-noise-model argument.
"""
from __future__ import annotations

from sextant_core import fit_ivim, generate_synthetic_phantom
from .seeding import GLOBAL_SEED, make_rng

__all__ = ["GLOBAL_SEED", "make_rng", "fit_ivim", "generate_synthetic_phantom"]
__version__ = "1.0.0"
