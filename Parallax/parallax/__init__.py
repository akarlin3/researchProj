"""Parallax: Fisher-CRLB identifiability and misspecification aliasing in astrophysical inference."""
from __future__ import annotations

from .crlb_aliasing import (
    AliasingRegimeMetrics,
    compute_fisher_and_aliasing,
    fit_wls_astrophysical,
    run_parallax_benchmark,
)
from .obs_sim import (
    BAND_WAVELENGTHS_UM,
    DEFAULT_SEED,
    StellarObservationBatch,
    extinction_curve_cardelli_like,
    forward_observables,
    generate_astrophysical_batch,
)

__all__ = [
    "AliasingRegimeMetrics",
    "BAND_WAVELENGTHS_UM",
    "DEFAULT_SEED",
    "StellarObservationBatch",
    "compute_fisher_and_aliasing",
    "extinction_curve_cardelli_like",
    "fit_wls_astrophysical",
    "forward_observables",
    "generate_astrophysical_batch",
    "run_parallax_benchmark",
]
