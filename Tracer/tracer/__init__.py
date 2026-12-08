"""Tracer: DCE-MRI pharmacokinetic AIF misspecification and temporal sampling-lag aliasing."""

from .pk_forward import (
    PKParams,
    dispersed_patient_aif,
    extended_tofts_concentration,
    parker_population_aif,
    simulate_dce_curve,
)
from .aif_aliasing import (
    ScenarioResult,
    compute_pk_crlb,
    evaluate_scenario,
    fit_extended_tofts,
    run_cp1_study,
)
from .cp2_sweep import (
    compute_theorem_decomposition,
    fast_extended_tofts_concentration,
    fit_extended_tofts_fast,
    fit_standard_tofts_fast,
    run_cp2_study,
)

from .data_loader import (
    BenchmarkSnapshot,
    ClinicalPatientData,
    QibaDroData,
    load_benchmark_snapshot,
    verify_cache_integrity,
)
from .empirical_validation import run_empirical_study

__all__ = [
    "PKParams",
    "parker_population_aif",
    "dispersed_patient_aif",
    "extended_tofts_concentration",
    "fast_extended_tofts_concentration",
    "simulate_dce_curve",
    "ScenarioResult",
    "compute_pk_crlb",
    "compute_theorem_decomposition",
    "fit_extended_tofts",
    "fit_extended_tofts_fast",
    "fit_standard_tofts_fast",
    "evaluate_scenario",
    "run_cp1_study",
    "run_cp2_study",
    "BenchmarkSnapshot",
    "ClinicalPatientData",
    "QibaDroData",
    "load_benchmark_snapshot",
    "verify_cache_integrity",
    "run_empirical_study",
]
