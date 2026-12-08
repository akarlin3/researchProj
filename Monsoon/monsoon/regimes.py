"""Strictly causal hydrological regime classifier and transition-window flagger (single- & multi-basin).

Classifies basin states into four hydroclimatic regimes using *only* observations
causally released on or before ``as_of_date`` at time ``t``:
- ``drought_dry``: Persistent subsurface storage and precipitation deficit.
- ``normal_baseline``: Near-climatological moisture and runoff balance.
- ``wet_surge``: Sustained monsoon / atmospheric-river wet anomaly without prior drought.
- ``whiplash_transition``: Non-equilibrium drought-to-flood hydroclimatic swing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

from monsoon.data import (
    AlignedHydroRecord,
    HydroObservation,
    assert_no_lookahead,
    select_causal_observations_as_of,
)

HYDRO_REGIMES: tuple[str, ...] = (
    "drought_dry",
    "normal_baseline",
    "wet_surge",
    "whiplash_transition",
)


@dataclass(frozen=True)
class RegimeClassifierConfig:
    """Hyperparameters for strictly causal hydroclimatic regime classification."""

    min_warmup_months: int = 8
    drought_threshold_z: float = -0.65
    wet_threshold_z: float = 0.75
    whiplash_jump_threshold_z: float = 1.45
    whiplash_precip_min_z: float = 0.85
    antecedent_dry_window: int = 6
    transition_window_months: int = 3


@dataclass(frozen=True)
class CausalRegimeState:
    """Causal regime diagnosis and standardized state indicators at a single origin period."""

    period: str
    as_of_date: str
    regime: str
    is_transition_window: bool
    precip_z_causal: float
    storage_z_causal: float
    composite_moisture_z: float
    whiplash_index: float
    basin_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_as_of_for_period(period: str, issue_lag_days: int = 15) -> str:
    year_s, month_s = period.split("-")
    year, month = int(year_s), int(month_s)
    month_end = date(year, 12, 31) if month == 12 else (date(year, month + 1, 1) - timedelta(days=1))
    return (month_end + timedelta(days=issue_lag_days)).isoformat()


def _causal_mean_std(values: Sequence[float], floor_std: float = 1e-3) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, floor_std
    mean = sum(values) / n
    if n < 2:
        return mean, floor_std
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, max(floor_std, math.sqrt(var))


def _evaluate_prefix_state(
    causal_prefix: Sequence[HydroObservation],
    as_of_date: str,
    prior_regimes: Sequence[str],
    cfg: RegimeClassifierConfig,
) -> CausalRegimeState:
    """Classify the final observation in ``causal_prefix`` using strictly causal history."""
    if not causal_prefix:
        raise ValueError("causal_prefix must contain at least one released observation.")

    for obs in causal_prefix:
        assert_no_lookahead(as_of_date, obs.release_date, context="regime_classifier")

    current = causal_prefix[-1]
    n = len(causal_prefix)

    ref_obs = causal_prefix[:-1] if n > cfg.min_warmup_months else causal_prefix
    p_mean, p_std = _causal_mean_std([o.precip_mm for o in ref_obs], floor_std=8.0)
    s_mean, s_std = _causal_mean_std([o.soil_storage_mm for o in ref_obs], floor_std=10.0)

    p_z = (current.precip_mm - p_mean) / p_std
    s_z = (current.soil_storage_mm - s_mean) / s_std

    recent_p_z = [(o.precip_mm - p_mean) / p_std for o in causal_prefix[max(0, n - 3) : n]]
    p3_z = sum(recent_p_z) / len(recent_p_z)
    composite_z = 0.55 * s_z + 0.45 * p3_z

    ant_slice = causal_prefix[max(0, n - 1 - cfg.antecedent_dry_window) : n - 1]
    if ant_slice:
        ant_storage_z = [(o.soil_storage_mm - s_mean) / s_std for o in ant_slice]
        min_ant_s_z = min(ant_storage_z)
        mean_ant_s_z = sum(ant_storage_z) / len(ant_storage_z)
        whiplash_idx = p_z - min_ant_s_z
        antecedent_was_dry = (
            min_ant_s_z <= cfg.drought_threshold_z
            or mean_ant_s_z <= 0.75 * cfg.drought_threshold_z
            or ("drought_dry" in prior_regimes[-cfg.antecedent_dry_window :])
        )
    else:
        whiplash_idx = 0.0
        antecedent_was_dry = False

    if n < cfg.min_warmup_months:
        if composite_z <= cfg.drought_threshold_z:
            regime = "drought_dry"
        elif composite_z >= cfg.wet_threshold_z:
            regime = "wet_surge"
        else:
            regime = "normal_baseline"
    elif (
        antecedent_was_dry
        and p_z >= cfg.whiplash_precip_min_z
        and whiplash_idx >= cfg.whiplash_jump_threshold_z
    ):
        regime = "whiplash_transition"
    elif composite_z <= cfg.drought_threshold_z:
        regime = "drought_dry"
    elif composite_z >= cfg.wet_threshold_z or p_z >= cfg.wet_threshold_z + 0.45:
        regime = "wet_surge"
    else:
        regime = "normal_baseline"

    recent_regimes = list(prior_regimes[-cfg.transition_window_months :]) + [regime]
    has_recent_shift = len(set(recent_regimes)) > 1 if len(recent_regimes) > 1 else False
    is_transition = (regime == "whiplash_transition") or has_recent_shift

    return CausalRegimeState(
        period=current.period,
        as_of_date=as_of_date,
        regime=regime,
        is_transition_window=is_transition,
        precip_z_causal=round(p_z, 6),
        storage_z_causal=round(s_z, 6),
        composite_moisture_z=round(composite_z, 6),
        whiplash_index=round(whiplash_idx, 6),
        basin_id=current.basin_id,
    )


def classify_hydro_regimes_causal(
    observations: Sequence[HydroObservation],
    as_of_by_period: Mapping[str, str] | None = None,
    config: RegimeClassifierConfig | None = None,
    basin_id: str | None = None,
) -> dict[str, CausalRegimeState]:
    """Classify each period for a single basin sequentially using strictly causal history up to ``t``."""
    cfg = config or RegimeClassifierConfig()
    basins_present = sorted({o.basin_id for o in observations})
    if not basins_present:
        raise ValueError("No observations supplied for causal regime classification.")

    resolved_basin = basin_id
    if resolved_basin is None:
        if len(basins_present) > 1:
            raise ValueError(
                f"Multiple basins present {basins_present!r}; pass basin_id or use classify_multi_basin_regimes_causal()."
            )
        resolved_basin = basins_present[0]

    periods = sorted({o.period for o in observations if o.basin_id == resolved_basin})
    if not periods:
        raise ValueError(f"No observations found for basin_id={resolved_basin!r}.")

    states: dict[str, CausalRegimeState] = {}
    prior_regimes: list[str] = []

    for period in periods:
        as_of = (
            as_of_by_period[period]
            if as_of_by_period and period in as_of_by_period
            else _default_as_of_for_period(period, issue_lag_days=15)
        )
        causal_obs = [
            o
            for o in select_causal_observations_as_of(
                observations, as_of, basin_id=resolved_basin
            )
            if o.period <= period
        ]
        if not causal_obs:
            continue
        state = _evaluate_prefix_state(causal_obs, as_of, prior_regimes, cfg)
        states[period] = state
        prior_regimes.append(state.regime)

    return states


def classify_multi_basin_regimes_causal(
    observations: Sequence[HydroObservation],
    config: RegimeClassifierConfig | None = None,
) -> dict[str, dict[str, CausalRegimeState]]:
    """Classify each basin independently using strictly causal history up to ``t``."""
    cfg = config or RegimeClassifierConfig()
    basins = sorted({o.basin_id for o in observations})
    if not basins:
        raise ValueError("No observations supplied for multi-basin regime classification.")
    return {
        b_id: classify_hydro_regimes_causal(observations, config=cfg, basin_id=b_id)
        for b_id in basins
    }


def label_aligned_records_causal(
    records: Sequence[AlignedHydroRecord],
    observations: Sequence[HydroObservation],
    config: RegimeClassifierConfig | None = None,
) -> list[AlignedHydroRecord]:
    """Attach strictly causal ``origin_regime`` and ``is_transition_window`` labels to records."""
    cfg = config or RegimeClassifierConfig()
    if not records:
        return []

    by_basin: dict[str, dict[str, str]] = {}
    for rec in records:
        basin_map = by_basin.setdefault(rec.forecast.basin_id, {})
        existing = basin_map.get(rec.forecast.origin_period)
        if existing is None or rec.forecast.as_of_date < existing:
            basin_map[rec.forecast.origin_period] = rec.forecast.as_of_date

    states_by_basin: dict[str, dict[str, CausalRegimeState]] = {}
    for b_id, as_of_map in by_basin.items():
        states_by_basin[b_id] = classify_hydro_regimes_causal(
            observations=observations,
            as_of_by_period=as_of_map,
            config=cfg,
            basin_id=b_id,
        )

    labeled: list[AlignedHydroRecord] = []
    for rec in records:
        st = states_by_basin[rec.forecast.basin_id].get(rec.forecast.origin_period)
        if st is None:
            raise ValueError(
                f"Missing causal regime state for basin={rec.forecast.basin_id!r}, "
                f"period={rec.forecast.origin_period!r}."
            )
        assert_no_lookahead(rec.forecast.as_of_date, st.as_of_date, context="label_aligned_records")
        labeled.append(
            replace(
                rec,
                origin_regime=st.regime,
                is_transition_window=st.is_transition_window,
            )
        )
    return labeled


def summarize_regime_transitions(
    states: Mapping[str, CausalRegimeState] | Sequence[CausalRegimeState],
) -> dict[str, Any]:
    """Summarize causal regime counts, transition frequencies, and whiplash episodes."""
    ordered = (
        [states[k] for k in sorted(states.keys())]
        if isinstance(states, Mapping)
        else sorted(states, key=lambda s: s.period)
    )
    if not ordered:
        return {
            "total_periods": 0,
            "regime_counts": {r: 0 for r in HYDRO_REGIMES},
            "transition_window_count": 0,
            "transition_window_fraction": 0.0,
            "max_whiplash_index": 0.0,
            "transition_matrix": {},
        }

    counts = {r: 0 for r in HYDRO_REGIMES}
    for st in ordered:
        counts[st.regime] = counts.get(st.regime, 0) + 1

    matrix: dict[str, dict[str, int]] = {
        src: {dst: 0 for dst in HYDRO_REGIMES} for src in HYDRO_REGIMES
    }
    for prev_st, next_st in zip(ordered[:-1], ordered[1:]):
        matrix.setdefault(prev_st.regime, {})
        matrix[prev_st.regime][next_st.regime] = (
            matrix[prev_st.regime].get(next_st.regime, 0) + 1
        )

    trans_count = sum(1 for st in ordered if st.is_transition_window)
    return {
        "total_periods": len(ordered),
        "regime_counts": counts,
        "transition_window_count": trans_count,
        "transition_window_fraction": round(trans_count / len(ordered), 6),
        "max_whiplash_index": round(max(st.whiplash_index for st in ordered), 6),
        "transition_matrix": matrix,
    }


def summarize_multi_basin_regimes(
    states_by_basin: Mapping[str, Mapping[str, CausalRegimeState]],
) -> dict[str, Any]:
    """Aggregate causal regime & transition-window statistics across a multi-basin panel."""
    per_basin = {
        b_id: summarize_regime_transitions(states_by_basin[b_id])
        for b_id in sorted(states_by_basin.keys())
    }
    total_periods = sum(s["total_periods"] for s in per_basin.values())
    pooled_counts = {
        r: sum(s["regime_counts"].get(r, 0) for s in per_basin.values()) for r in HYDRO_REGIMES
    }
    pooled_trans = sum(s["transition_window_count"] for s in per_basin.values())
    pooled_matrix: dict[str, dict[str, int]] = {
        src: {dst: 0 for dst in HYDRO_REGIMES} for src in HYDRO_REGIMES
    }
    for s in per_basin.values():
        for src, row in s["transition_matrix"].items():
            for dst, cnt in row.items():
                pooled_matrix[src][dst] += int(cnt)

    max_whip = max((s["max_whiplash_index"] for s in per_basin.values()), default=0.0)
    return {
        "n_basins": len(per_basin),
        "total_periods": total_periods,
        "regime_counts": pooled_counts,
        "transition_window_count": pooled_trans,
        "transition_window_fraction": round(pooled_trans / max(1, total_periods), 6),
        "max_whiplash_index": round(max_whip, 6),
        "transition_matrix": pooled_matrix,
        "by_basin": per_basin,
    }
