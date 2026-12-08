"""Synapse: Coarse-graining coupled spiking/Wilson-Cowan networks to EEG/fMRI inverse walls."""
from __future__ import annotations

from .inverse_wall import (
    InverseWallMetrics,
    compute_fisher_crlb_metrics,
    evaluate_identifiability_wall,
    run_cp2_phase_sweep,
    solve_tikhonov_inverse,
)
from .neural_sim import (
    DEFAULT_SEED,
    NeuralForwardObservation,
    build_lead_field,
    generate_coupled_neural_observations,
    hemodynamic_hrf_kernel,
)

__all__ = [
    "DEFAULT_SEED",
    "InverseWallMetrics",
    "NeuralForwardObservation",
    "build_lead_field",
    "compute_fisher_crlb_metrics",
    "evaluate_identifiability_wall",
    "generate_coupled_neural_observations",
    "hemodynamic_hrf_kernel",
    "run_cp2_phase_sweep",
    "solve_tikhonov_inverse",
]
