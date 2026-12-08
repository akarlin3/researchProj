"""Stride: Causal macroeconomic regime segmentation and transition-window subpackage."""

from ledger.regimes.classifier import (
    MacroRegime,
    RegimeConfig,
    RegimeSplit,
    TupleList,
    classify_regime_series,
    label_records_with_regimes,
    leave_one_regime_out_splits,
    rolling_origin_regime_splits,
    stratified_regime_split,
)
from ledger.regimes.transitions import (
    RegimeEpisode,
    TransitionWindowSummary,
    audit_transition_causality,
    is_causal_transition_period,
    segment_regime_episodes,
    stress_test_policy_pivot_sensitivity,
    stress_test_transition_window_sweep,
    summarize_transition_windows,
)

__all__ = [
    "MacroRegime",
    "RegimeConfig",
    "RegimeSplit",
    "TupleList",
    "classify_regime_series",
    "label_records_with_regimes",
    "stratified_regime_split",
    "rolling_origin_regime_splits",
    "leave_one_regime_out_splits",
    "RegimeEpisode",
    "TransitionWindowSummary",
    "is_causal_transition_period",
    "segment_regime_episodes",
    "summarize_transition_windows",
    "audit_transition_causality",
    "stress_test_policy_pivot_sensitivity",
    "stress_test_transition_window_sweep",
]
