"""Project Quark: Jet tagging and calorimetry conformal UQ under generator shift."""

from quark.calibration import (
    DEFAULT_SEED,
    SUPPORTED_GENERATORS,
    JetEvent,
    conformal_jet_tagging_eval,
    conformal_mondrian_jet_tagging_eval,
    conformal_quantile,
    evaluate_calorimetry_conformal,
    evaluate_mondrian_calorimetry_conformal,
    evaluate_multi_generator_pileup_stress,
    generate_jet_dataset,
    generate_pileup_jet_dataset,
    sweep_mondrian_pt_rapidity_grid,
    sweep_pileup_mu_stress,
    weighted_conformal_quantile,
)
from quark.data_loader import load_quark_benchmark_data
from quark.shift_monitor import (
    ShiftReport,
    compute_ks_statistic,
    compute_psi,
    compute_wasserstein_1d,
    monitor_generator_shift,
    monitor_multi_regime_shifts,
)

__all__ = [
    "DEFAULT_SEED",
    "JetEvent",
    "SUPPORTED_GENERATORS",
    "ShiftReport",
    "compute_ks_statistic",
    "compute_psi",
    "compute_wasserstein_1d",
    "conformal_jet_tagging_eval",
    "conformal_mondrian_jet_tagging_eval",
    "conformal_quantile",
    "evaluate_calorimetry_conformal",
    "evaluate_mondrian_calorimetry_conformal",
    "evaluate_multi_generator_pileup_stress",
    "generate_jet_dataset",
    "generate_pileup_jet_dataset",
    "load_quark_benchmark_data",
    "monitor_generator_shift",
    "monitor_multi_regime_shifts",
    "sweep_mondrian_pt_rapidity_grid",
    "sweep_pileup_mu_stress",
    "weighted_conformal_quantile",
]
