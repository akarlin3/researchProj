"""Vector: Decision-making under reporting lag and regime-aware conformal outbreak calibration."""
from __future__ import annotations

from .lag_decision import (
    LagDecisionMetrics,
    evaluate_outbreak_decisions,
    run_vector_benchmark,
    run_vector_cp2_sweep,
)
from .outbreak_sim import (
    DEFAULT_SEED,
    OutbreakEnsemble,
    discrete_reporting_delay_pmf,
    simulate_seir_reporting_lag,
)

__all__ = [
    "DEFAULT_SEED",
    "LagDecisionMetrics",
    "OutbreakEnsemble",
    "discrete_reporting_delay_pmf",
    "evaluate_outbreak_decisions",
    "run_vector_benchmark",
    "run_vector_cp2_sweep",
    "simulate_seir_reporting_lag",
]
