"""Plumb calibration module: strictly causal recalibration baselines, OOS comparisons, and multi-country stress tests."""

from __future__ import annotations

import datetime as dt
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ledger.data import (
    HORIZONS_YEARS,
    ExpectationPoint,
    MacroDataset,
    RealizedInflationPoint,
    add_months,
    align_expectations_with_realized,
    latest_known_realized_as_of,
    period_end_date,
)
from ledger.regimes import (
    audit_transition_causality,
    classify_regime_series,
    label_records_with_regimes,
)
from ledger.scoring.core import (
    apply_causal_historical_baseline,
    apply_causal_regime_calibration,
    compare_calibration_baselines,
    evaluate_out_of_sample_baselines,
    evaluate_records,
    verify_consistency,
)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class CountryStressProfile:
    """Deterministic macroeconomic regime & policy-rate profile for cross-country stress testing."""

    country_code: str
    anchored_target_pct: float
    surge_target_pct: float
    volatility_scale: float
    policy_reaction_speed: float
    policy_peak_pct: float
    pce_wedge_pp: float = -0.25
    release_lag_days: int = 14


DEFAULT_COUNTRY_STRESS_PROFILES: Dict[str, CountryStressProfile] = {
    "US": CountryStressProfile(
        country_code="US",
        anchored_target_pct=2.0,
        surge_target_pct=7.4,
        volatility_scale=1.00,
        policy_reaction_speed=0.18,
        policy_peak_pct=5.35,
        pce_wedge_pp=-0.25,
        release_lag_days=14,
    ),
    "EA": CountryStressProfile(
        country_code="EA",
        anchored_target_pct=1.7,
        surge_target_pct=8.4,
        volatility_scale=1.10,
        policy_reaction_speed=0.14,
        policy_peak_pct=4.50,
        pce_wedge_pp=-0.18,
        release_lag_days=16,
    ),
    "UK": CountryStressProfile(
        country_code="UK",
        anchored_target_pct=2.1,
        surge_target_pct=9.2,
        volatility_scale=1.25,
        policy_reaction_speed=0.20,
        policy_peak_pct=5.75,
        pce_wedge_pp=-0.30,
        release_lag_days=18,
    ),
    "JP": CountryStressProfile(
        country_code="JP",
        anchored_target_pct=0.8,
        surge_target_pct=4.1,
        volatility_scale=0.72,
        policy_reaction_speed=0.10,
        policy_peak_pct=1.25,
        pce_wedge_pp=-0.12,
        release_lag_days=20,
    ),
}


def build_country_stress_dataset(
    profile: CountryStressProfile,
    seed: int = 20261127,
    n_months: int = 180,
    start_period: str = "2008-01",
    nominal_level: float = 0.80,
    threshold_pct: float = 3.0,
) -> MacroDataset:
    """Generate a deterministic, vintage-safe macro dataset for a specific country stress profile."""
    if n_months < 144:
        raise ValueError("n_months must be >= 144 to support 1Y-10Y horizon alignment.")

    code_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(profile.country_code))
    rng = random.Random(seed + code_offset)
    periods = [add_months(start_period, i) for i in range(n_months)]

    mom_true: List[float] = []
    policy_rates: Dict[str, float] = {}
    state = profile.anchored_target_pct
    policy = max(0.10, profile.anchored_target_pct)

    for i, period in enumerate(periods):
        frac = i / n_months
        if frac < 0.35:
            target_pi = profile.anchored_target_pct
            target_r = max(0.10, profile.anchored_target_pct + 0.25)
            vol = 0.42 * profile.volatility_scale
        elif frac < 0.50:
            # Policy-rate tightening / pivot episode with subdued inflation
            target_pi = profile.anchored_target_pct + 0.15
            target_r = max(0.25, profile.anchored_target_pct + 1.85)
            vol = 0.45 * profile.volatility_scale
        elif frac < 0.68:
            # Anchored low-volatility stretch
            target_pi = profile.anchored_target_pct
            target_r = max(0.10, profile.anchored_target_pct - 0.35)
            vol = 0.40 * profile.volatility_scale
        elif frac < 0.84:
            # Inflation surge regime
            target_pi = profile.surge_target_pct
            target_r = (
                max(0.15, profile.anchored_target_pct)
                if frac < 0.78
                else profile.policy_peak_pct
            )
            vol = 1.05 * profile.volatility_scale
        else:
            # Disinflation and re-anchoring
            target_pi = profile.anchored_target_pct + 0.45
            target_r = max(0.15, profile.policy_peak_pct * 0.75)
            vol = 0.60 * profile.volatility_scale

        state = 0.76 * state + 0.24 * target_pi + rng.gauss(0.0, vol)
        speed = min(max(profile.policy_reaction_speed, 0.05), 0.50)
        policy = (1.0 - speed) * policy + speed * target_r + rng.gauss(0.0, 0.05)
        policy = max(0.05, policy)
        mom_true.append(state)
        policy_rates[period] = round(policy, 3)

    yoy_true: List[float] = []
    for i in range(n_months):
        w_start = max(0, i - 11)
        yoy_true.append(sum(mom_true[w_start : i + 1]) / (i - w_start + 1))

    realized: List[RealizedInflationPoint] = []
    lag = max(7, int(profile.release_lag_days))
    for i, period in enumerate(periods):
        end_dt = period_end_date(period)
        cpi_final = yoy_true[i]
        cpi_mom_final = mom_true[i]
        rev_noise = rng.gauss(0.0, 0.08 * profile.volatility_scale)
        realized.append(
            RealizedInflationPoint(
                series_id="CPIAUCSL",
                period=period,
                release_date=end_dt + dt.timedelta(days=lag),
                vintage_id="initial",
                yoy_pct=round(cpi_final + rev_noise, 4),
                mom_saar_pct=round(cpi_mom_final + rev_noise, 4),
            )
        )
        realized.append(
            RealizedInflationPoint(
                series_id="CPIAUCSL",
                period=period,
                release_date=end_dt + dt.timedelta(days=lag + 31),
                vintage_id="revised",
                yoy_pct=round(cpi_final, 4),
                mom_saar_pct=round(cpi_mom_final, 4),
            )
        )
        pce_final = cpi_final + profile.pce_wedge_pp + rng.gauss(0.0, 0.06)
        realized.append(
            RealizedInflationPoint(
                series_id="PCEPI",
                period=period,
                release_date=end_dt + dt.timedelta(days=lag + 14),
                vintage_id="revised",
                yoy_pct=round(pce_final, 4),
                mom_saar_pct=round(cpi_mom_final + profile.pce_wedge_pp, 4),
            )
        )

    cpi_obs = [o for o in realized if o.series_id == "CPIAUCSL"]
    sources: Tuple[Tuple[str, str, Tuple[int, ...], float, float, float], ...] = (
        ("BREAKEVEN_MKT", "market", (1, 5, 10), 0.48, 0.10, 0.85),
        ("SURVEY_CONSENSUS", "survey", (1, 3, 5), 0.60, 0.08, 0.95),
    )
    z_crit = 1.2815515655446004 if math.isclose(nominal_level, 0.80) else 1.6448536269514722

    expectations: List[ExpectationPoint] = []
    for i in range(12, n_months):
        origin = periods[i]
        as_of = period_end_date(origin)
        known = latest_known_realized_as_of(cpi_obs, "CPIAUCSL", as_of)
        known_yoy = known.yoy_pct if known is not None else profile.anchored_target_pct

        trailing = [
            o.yoy_pct
            for o in cpi_obs
            if o.release_date <= as_of and o.period >= add_months(origin, -7)
        ]
        if len(trailing) >= 2:
            m_t = sum(trailing) / len(trailing)
            t_vol = math.sqrt(sum((v - m_t) ** 2 for v in trailing) / len(trailing))
        else:
            t_vol = 0.40 * profile.volatility_scale

        for src_id, src_type, horizons, w_anchor_base, bias_shift, disp_scale in sources:
            for h_yr in horizons:
                boost = {1: 0.0, 3: 0.16, 5: 0.25, 10: 0.40}[h_yr]
                w_a = min(0.92, w_anchor_base + boost)
                pt = (
                    (1.0 - w_a) * known_yoy
                    + w_a * profile.anchored_target_pct
                    + bias_shift * (1.0 if h_yr == 1 else 0.4)
                    + rng.gauss(0.0, 0.12 / math.sqrt(h_yr))
                )
                base_std = {1: 0.82, 3: 0.70, 5: 0.62, 10: 0.52}[h_yr]
                std = max(0.20, disp_scale * (base_std + 0.28 * t_vol))
                half_w = z_crit * std
                p_exc = min(max(1.0 - _normal_cdf((threshold_pct - pt) / std), 1e-4), 1.0 - 1e-4)
                expectations.append(
                    ExpectationPoint(
                        source_id=f"{profile.country_code}_{src_id}",
                        source_type=src_type,
                        as_of_date=as_of,
                        origin_period=origin,
                        horizon_years=h_yr,
                        point_forecast=round(pt, 4),
                        uncertainty_std=round(std, 4),
                        lower_bound=round(pt - half_w, 4),
                        upper_bound=round(pt + half_w, 4),
                        nominal_level=nominal_level,
                        prob_above_threshold=round(p_exc, 6),
                        threshold_pct=threshold_pct,
                    )
                )

    return MacroDataset(
        realized=tuple(realized),
        expectations=tuple(expectations),
        policy_rates=policy_rates,
        metadata={
            "generator": "ledger.scoring.calibration.build_country_stress_dataset",
            "country_code": profile.country_code,
            "seed": seed,
            "n_months": n_months,
            "nominal_level": nominal_level,
            "threshold_pct": threshold_pct,
            "horizons_years": list(HORIZONS_YEARS),
        },
    )


def run_multi_country_calibration_stress(
    profiles: Optional[Sequence[CountryStressProfile]] = None,
    seed: int = 20261127,
    n_months: int = 180,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Run deterministic vintage-safe calibration stress tests across heterogeneous country profiles."""
    active_profiles = (
        list(profiles) if profiles is not None else list(DEFAULT_COUNTRY_STRESS_PROFILES.values())
    )
    if not active_profiles:
        raise ValueError("profiles must be non-empty.")

    by_country: Dict[str, Dict[str, object]] = {}
    all_gates_passed = True

    for prof in active_profiles:
        ds = build_country_stress_dataset(prof, seed=seed, n_months=n_months)
        aligned = align_expectations_with_realized(
            ds.expectations, ds.realized, "CPIAUCSL", strict_no_lookahead=True
        )
        cpi_final = {
            o.period: o.yoy_pct
            for o in ds.realized
            if o.series_id == "CPIAUCSL" and o.vintage_id == "revised"
        }
        regimes = classify_regime_series(cpi_final, ds.policy_rates)
        labeled = label_records_with_regimes(aligned, regimes, transition_window_months=3)
        trans_audit = audit_transition_causality(
            labeled, regimes, transition_window_months=3, raise_on_error=True
        )
        metrics = evaluate_records(labeled, n_bins=n_bins)
        gate = verify_consistency(labeled, metrics, n_bins=n_bins, raise_on_error=True)
        if not (gate["passed"] and trans_audit["passed"]):
            all_gates_passed = False

        by_country[prof.country_code] = {
            "country_code": prof.country_code,
            "record_count": len(labeled),
            "regimes_observed": sorted(metrics["by_origin_regime"].keys()),
            "overall": metrics["overall"],
            "by_transition_status": metrics["by_transition_status"],
            "consistency_passed": bool(gate["passed"]),
            "transition_causality_passed": bool(trans_audit["passed"]),
        }

    return {
        "seed": seed,
        "n_months": n_months,
        "countries": [p.country_code for p in active_profiles],
        "all_gates_passed": all_gates_passed,
        "by_country": by_country,
    }


__all__ = [
    "CountryStressProfile",
    "DEFAULT_COUNTRY_STRESS_PROFILES",
    "build_country_stress_dataset",
    "run_multi_country_calibration_stress",
    "apply_causal_regime_calibration",
    "apply_causal_historical_baseline",
    "compare_calibration_baselines",
    "evaluate_out_of_sample_baselines",
]
