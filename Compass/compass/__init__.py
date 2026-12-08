"""Compass v1.0: Rician-Aware Adaptive Fisher-Conformal IVIM Acquisition Designer."""

from compass.data_loader import (
    fetch_and_cache_ivim_protocols,
    load_ivim_protocols,
    verify_cache_integrity,
)
from compass.designer import (
    AdaptiveMeasurementDesigner,
    DesignResult,
    NextBRecommendation,
    compute_static_crlb_optimal_schedule,
    rician_expected_signal,
    rician_fisher_attenuation,
    rician_fisher_information,
)
from compass.forward import (
    IVIMParams,
    PARAM_BOUNDS,
    crlb_dstar_relative,
    fit_ivim_nlls,
    fisher_information,
    ivim_jacobian,
    ivim_signal,
    simulate_rician_signal,
)
from compass.benchmark import (
    DEFAULT_SEED,
    paired_bootstrap_ci,
    run_compass_benchmark,
    verify_consistency,
    write_results,
)
from compass.submodularity import (
    NEMHAUSER_WOLSEY_FLOOR,
    SUBMOD_N_BOOT,
    SUBMOD_SEED,
    bayesian_d_optimality_objective,
    compute_total_curvature,
    curvature_lower_bound,
    d_optimality_objective,
    exhaustive_d_optimal_subset,
    greedy_d_optimal_subset,
    rician_fisher_vectors,
    run_submodularity_tightness_benchmark,
    verify_submodularity_inequality,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SEED",
    "NEMHAUSER_WOLSEY_FLOOR",
    "SUBMOD_N_BOOT",
    "SUBMOD_SEED",
    "IVIMParams",
    "PARAM_BOUNDS",
    "AdaptiveMeasurementDesigner",
    "DesignResult",
    "NextBRecommendation",
    "compute_static_crlb_optimal_schedule",
    "rician_expected_signal",
    "rician_fisher_attenuation",
    "rician_fisher_information",
    "fetch_and_cache_ivim_protocols",
    "load_ivim_protocols",
    "verify_cache_integrity",
    "crlb_dstar_relative",
    "fit_ivim_nlls",
    "fisher_information",
    "ivim_jacobian",
    "ivim_signal",
    "simulate_rician_signal",
    "paired_bootstrap_ci",
    "run_compass_benchmark",
    "verify_consistency",
    "write_results",
    "bayesian_d_optimality_objective",
    "compute_total_curvature",
    "curvature_lower_bound",
    "d_optimality_objective",
    "exhaustive_d_optimal_subset",
    "greedy_d_optimal_subset",
    "rician_fisher_vectors",
    "run_submodularity_tightness_benchmark",
    "verify_submodularity_inequality",
]
