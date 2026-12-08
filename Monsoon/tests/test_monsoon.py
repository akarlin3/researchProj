"""Unit and property tests for Project Monsoon (multi-basin panel, z>=1.35 tail calibration, and diagnostics bridge)."""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

MONSOON_ROOT = Path(__file__).resolve().parents[1]
if str(MONSOON_ROOT) not in sys.path:
    sys.path.insert(0, str(MONSOON_ROOT))

from monsoon.data import (  # noqa: E402
    DEFAULT_NOMINAL_LEVEL,
    DEFAULT_SEED,
    PUBLIC_BASIN_PANEL,
    HydroObservation,
    align_forecasts_with_realized,
    assert_no_lookahead,
    compute_cross_scale_diagnostics,
    generate_synthetic_monsoon_dataset,
    horizon_bucket,
    load_monsoon_dataset,
    load_multi_basin_monsoon_dataset,
    parse_usgs_daily_json,
    parse_usgs_ogc_json,
    select_causal_observations_as_of,
)
from monsoon.identifiability import (  # noqa: E402
    compute_boundary_railing_rates,
    compute_early_warning_signals,
    compute_multi_basin_early_warning_signals,
    compute_storage_recession_aliasing,
    diagnose_identifiability_by_regime,
    diagnose_multi_basin_identifiability,
    estimate_bounded_hydro_parameters,
)
from monsoon.regimes import (  # noqa: E402
    HYDRO_REGIMES,
    classify_hydro_regimes_causal,
    classify_multi_basin_regimes_causal,
    label_aligned_records_causal,
    summarize_multi_basin_regimes,
    summarize_regime_transitions,
)
from monsoon.scoring import (  # noqa: E402
    apply_causal_regime_recalibration,
    apply_causal_tail_probability_recalibration,
    brier_decomposition,
    brier_score,
    compute_effective_ensemble_size_from_errors,
    compute_ensemble_diagnostics,
    evaluate_delayed_feedback_baselines,
    evaluate_hydro_records,
    expected_calibration_error,
    interval_coverage,
    log_loss,
    mae,
    rmse,
    signed_probability_bias,
    verify_consistency,
)
from monsoon.diagnostics_bridge import (  # noqa: E402
    DIAGNOSTICS_THEME_KEYS,
    build_diagnostics_bridge_artifact,
    verify_diagnostics_bridge,
)


def test_deterministic_fixture_and_usgs_noaa_cache_loaders(tmp_path: Path) -> None:
    assert abs(DEFAULT_NOMINAL_LEVEL - 0.80) < 1e-9
    assert len(PUBLIC_BASIN_PANEL) >= 4

    ds1 = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=120)
    ds2 = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=120)
    assert ds1.observations == ds2.observations
    assert ds1.forecasts == ds2.forecasts
    assert ds1.metadata["nominal_level"] == 0.80

    live_fb, src = load_monsoon_dataset(
        source="live",
        seed=DEFAULT_SEED,
        n_months=72,
        cache_dir=tmp_path / "empty_cache",
        allow_network=False,
    )
    assert src == "live_fallback_fixture"
    assert live_fb.metadata["fallback_used"] is True

    ogc_mock = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "monitoring_location_id": "USGS-11266500",
                    "parameter_code": "00060",
                    "time": f"{2018 + m // 12:04d}-{(m % 12) + 1:02d}-{d:02d}",
                    "value": str(320.0 + 180.0 * math.sin(m / 2.5) + (380.0 if d == 10 else 0.0)),
                    "approval_status": "Approved" if m < 36 else "Provisional",
                },
            }
            for m in range(42)
            for d in (5, 10, 20)
        ],
    }
    noaa_pcp = {f"{2018 + m // 12:04d}-{(m % 12) + 1:02d}": 55.0 + 30.0 * math.sin(m / 3.0) for m in range(42)}
    noaa_phdi = {f"{2018 + m // 12:04d}-{(m % 12) + 1:02d}": -2.5 * math.cos(m / 6.0) for m in range(42)}

    ogc_obs, monthly_rows = parse_usgs_ogc_json(ogc_mock, noaa_pcp, noaa_phdi, basin_id="USGS-11266500")
    assert len(monthly_rows) == 42
    assert any(o.vintage_id == "provisional" for o in ogc_obs)
    assert any(o.vintage_id == "final" for o in ogc_obs)

    nwis_mock = {
        "value": {
            "timeSeries": [
                {
                    "values": [
                        {
                            "value": [
                                {
                                    "dateTime": f"{2015 + m // 12:04d}-{(m % 12) + 1:02d}-15T00:00",
                                    "value": str(450.0 + 180.0 * math.sin(m / 3.0)),
                                    "qualifiers": ["A"] if m < 24 else ["P"],
                                }
                                for m in range(36)
                            ]
                        }
                    ]
                }
            ]
        }
    }
    cache_dir = tmp_path / "usgs_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "usgs_11266500_dv.json").write_text(json.dumps(nwis_mock), encoding="utf-8")

    cached_ds, cached_src = load_monsoon_dataset(
        source="live",
        seed=DEFAULT_SEED,
        cache_dir=cache_dir,
        allow_network=False,
    )
    assert cached_src.startswith("live_cache:")
    assert cached_ds.metadata["fallback_used"] is False
    assert len(parse_usgs_daily_json(nwis_mock)) == 72


def test_multi_basin_panel_loader_and_causal_isolation(tmp_path: Path) -> None:
    by_basin, pooled, src = load_multi_basin_monsoon_dataset(
        basins=PUBLIC_BASIN_PANEL,
        seed=DEFAULT_SEED,
        n_months=96,
        cache_dir=tmp_path / "empty_panel_cache",
        allow_network=False,
    )
    assert src == "live_fallback_fixture"
    assert len(by_basin) == len(PUBLIC_BASIN_PANEL)
    assert pooled.metadata["n_basins"] == len(PUBLIC_BASIN_PANEL)
    assert pooled.metadata["n_months"] == 96 * len(PUBLIC_BASIN_PANEL)

    cs = compute_cross_scale_diagnostics(pooled.observations, vintage_id="final")
    assert cs["n_basins"] == len(PUBLIC_BASIN_PANEL)
    assert len(cs["by_basin"]) == len(PUBLIC_BASIN_PANEL)

    states_by_basin = classify_multi_basin_regimes_causal(pooled.observations)
    reg_sum = summarize_multi_basin_regimes(states_by_basin)
    assert reg_sum["total_periods"] == 96 * len(PUBLIC_BASIN_PANEL)

    ident = diagnose_multi_basin_identifiability(by_basin, states_by_basin)
    assert ident["n_basins"] == len(PUBLIC_BASIN_PANEL)
    assert set(ident["by_basin"].keys()) == {b.basin_id for b in PUBLIC_BASIN_PANEL}

    ews = compute_multi_basin_early_warning_signals(by_basin, states_by_basin, window=12)
    assert ews["n_basins"] == len(PUBLIC_BASIN_PANEL)

    # Zero-look-ahead across multi-basin panel: corrupting future periods > 2009-06 in all basins
    cutoff_period = "2009-06"
    corr_obs = [
        replace(o, precip_mm=o.precip_mm + 800.0, soil_storage_mm=350.0, runoff_anomaly_z=15.0)
        if o.period > cutoff_period
        else o
        for o in pooled.observations
    ]
    corr_states = classify_multi_basin_regimes_causal(corr_obs)
    for b_id, st_map in states_by_basin.items():
        for per, st_orig in st_map.items():
            if per <= cutoff_period:
                assert corr_states[b_id][per] == st_orig


def test_cross_scale_memory_and_variance_attenuation() -> None:
    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=240)
    cs = compute_cross_scale_diagnostics(ds.observations, vintage_id="final")

    s_mem = cs["subsurface_storage_memory"]["storage_efolding_months"]
    p_mem = cs["fine_scale_forcing"]["precip_efolding_months"]
    assert s_mem > p_mem
    assert cs["cross_scale_coupling"]["memory_amplification_storage_vs_precip"] > 1.2
    assert cs["subsurface_storage_memory"]["storage_variance_attenuation_ratio"] < 0.75
    assert cs["fine_scale_forcing"]["mean_daily_flashiness"] > 1.0


def test_zero_lookahead_truncation_invariance_and_tail_calibrator() -> None:
    with pytest.raises(ValueError, match="Look-ahead violation"):
        assert_no_lookahead("2020-03-15", "2020-03-16")

    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=140)
    cutoff_date = "2010-06-20"
    causal_sub = select_causal_observations_as_of(ds.observations, cutoff_date)
    assert all(o.release_date <= cutoff_date for o in causal_sub)

    aligned = align_forecasts_with_realized(ds.forecasts, ds.observations, strict_no_lookahead=True)
    labeled = label_aligned_records_causal(aligned, ds.observations)

    pivot_as_of = "2012-06-15"
    mutated = [
        replace(
            rec,
            realized_runoff_z=rec.realized_runoff_z + 25.0,
            realized_exceed_tail=1,
        )
        if rec.realized_release_date > pivot_as_of
        else rec
        for rec in labeled
    ]

    reg_orig = apply_causal_regime_recalibration(labeled, min_history=10, regime_min_history=6)
    reg_mut = apply_causal_regime_recalibration(mutated, min_history=10, regime_min_history=6)

    tail_orig = apply_causal_tail_probability_recalibration(labeled, min_history=10, regime_min_history=6)
    tail_mut = apply_causal_tail_probability_recalibration(mutated, min_history=10, regime_min_history=6)

    in_flight_checked = 0
    for r_o, r_m, t_o, t_m in zip(reg_orig, reg_mut, tail_orig, tail_mut):
        if r_o.forecast.as_of_date <= pivot_as_of:
            assert r_o.forecast == r_m.forecast
            assert t_o.forecast == t_m.forecast
            if r_o.realized_release_date > pivot_as_of:
                in_flight_checked += 1
    assert in_flight_checked >= 15


def test_non_equilibrium_regimes_and_transient_excursions() -> None:
    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=240)
    states = classify_hydro_regimes_causal(ds.observations)
    summary = summarize_regime_transitions(states)

    for reg in HYDRO_REGIMES:
        assert summary["regime_counts"][reg] > 0
    assert 0.05 <= summary["transition_window_fraction"] <= 0.80

    ews = compute_early_warning_signals(ds.observations, regime_states=states, window=12)
    audit = ews["transient_vs_transition_audit"]
    assert audit["true_transition_windows"] > 0
    assert audit["self_healing_transient_count"] > 0
    assert 0.0 < audit["self_healing_fraction"] < 1.0
    assert 0.0 <= audit["ews_transition_hit_rate"] <= 1.0
    assert 0.0 <= audit["ews_false_alarm_rate"] <= 1.0


def test_identifiability_aliasing_and_boundary_railing() -> None:
    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=240)
    states = classify_hydro_regimes_causal(ds.observations)
    report = diagnose_identifiability_by_regime(
        observations=ds.observations,
        regime_states=states,
        params=ds.true_parameters,
        include_boundary_railing=True,
    )

    overall = report["overall"]
    assert len(overall["singular_values"]) == 4
    assert overall["jacobian_condition_number"] >= 1.0
    assert 1.0 <= overall["effective_rank"] <= 4.0
    assert overall["collinearity_index"] >= 1.0

    drought_alias = report["by_regime"]["drought_dry"]["storage_recession_aliasing_ratio"]
    wet_alias = report["by_regime"]["wet_surge"]["storage_recession_aliasing_ratio"]
    assert drought_alias > wet_alias
    assert report["drought_to_wet_aliasing_amplification"] > 1.0

    rail = report["boundary_railing"]
    assert rail["evaluated_windows"] > 50
    assert 0.0 <= rail["overall_any_railing_rate"] <= 1.0

    railed_fit = estimate_bounded_hydro_parameters(
        precip_mm=[15.0] * 18,
        months_of_year=[(m % 12) + 1 for m in range(18)],
        target_runoff_mm=[85.0] * 18,
        initial_storage_mm=95.0,
    )
    assert railed_fit["any_railed"] is True

    collinear_jac = [[1.0 * i, 2.0 * i + 1e-4 * ((-1) ** i)] for i in range(1, 30)]
    alias_res = compute_storage_recession_aliasing(collinear_jac, 0, 1)
    assert alias_res["abs_cosine"] > 0.999
    assert alias_res["aliasing_ratio"] > 100.0


def test_dedicated_tail_calibration_and_multi_source_neff() -> None:
    assert horizon_bucket(1) == "short_1m_3m"
    assert horizon_bucket(12) == "multi_season_6m_12m"

    y_true = [0.0, 1.0, -1.0, 2.0]
    y_pred = [0.2, 0.8, -0.5, 1.5]
    assert rmse(y_true, y_pred) >= mae(y_true, y_pred) > 0.0

    cov80 = interval_coverage([0.0, 0.5, 2.5, -2.5], [-1.0] * 4, [1.0] * 4, nominal_level=0.80)
    assert cov80.nominal_level == 0.80
    assert cov80.empirical_coverage == 0.50

    rng = random.Random(DEFAULT_SEED)
    outcomes = [1 if rng.random() < 0.70 else 0 for _ in range(1500)]
    true_probs = [0.70] * len(outcomes)
    mis_probs = [0.35] * len(outcomes)
    assert brier_score(outcomes, true_probs) < brier_score(outcomes, mis_probs)
    assert log_loss(outcomes, true_probs) < log_loss(outcomes, mis_probs)
    assert signed_probability_bias(outcomes, mis_probs) < -0.25
    assert abs(brier_decomposition(outcomes, true_probs)["brier_binned"] - brier_score(outcomes, true_probs)) < 1e-6
    assert expected_calibration_error([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], n_bins=5).ece == 0.0

    identical_errors = [[math.sin(t * 0.3) for _ in range(15)] for t in range(60)]
    rho_one, n_eff_one = compute_effective_ensemble_size_from_errors(identical_errors)
    assert abs(rho_one - 1.0) < 1e-9
    assert abs(n_eff_one - 1.0) < 1e-9

    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=240)
    aligned = align_forecasts_with_realized(ds.forecasts, ds.observations)
    labeled = label_aligned_records_causal(aligned, ds.observations)

    ens_diag = compute_ensemble_diagnostics(labeled)
    assert ens_diag.n_sources == 3
    assert 1.0 <= ens_diag.source_n_eff <= 3.0
    assert 1.0 < ens_diag.n_eff < ds.metadata["n_members"]

    comp = evaluate_delayed_feedback_baselines(labeled, min_history=12)
    raw = comp["strategies"]["unadjusted_ensemble"]["overall"]
    reg_cal = comp["strategies"]["causal_regime_aware"]["overall"]
    tail_cal = comp["strategies"]["causal_tail_calibrated"]["overall"]

    # Dedicated tail calibrator preserves ~80%-86% interval coverage while improving tail Brier & log-loss
    assert 0.78 <= tail_cal["empirical_coverage"] <= 0.87
    assert tail_cal["brier_score"] < reg_cal["brier_score"]
    assert tail_cal["log_loss"] < reg_cal["log_loss"]
    assert abs(tail_cal["signed_probability_bias"]) < abs(reg_cal["signed_probability_bias"])
    assert tail_cal["ece"] < reg_cal["ece"]
    assert tail_cal["log_loss"] <= raw["log_loss"]


def test_diagnostics_bridge_and_consistency_gate(tmp_path: Path) -> None:
    ds = generate_synthetic_monsoon_dataset(seed=DEFAULT_SEED, n_months=120)
    aligned = align_forecasts_with_realized(ds.forecasts, ds.observations)
    labeled = label_aligned_records_causal(aligned, ds.observations)
    metrics = evaluate_hydro_records(labeled)

    md_file = tmp_path / "summary.md"
    ov = metrics["overall"]
    md_file.write_text(
        f"Coverage {ov['empirical_coverage']*100:.2f}% and Brier {ov['brier_score']:.4f}\n",
        encoding="utf-8",
    )

    gate = verify_consistency(labeled, {"metrics": metrics}, summary_path=md_file, raise_on_error=True)
    assert gate["passed"] is True

    # Build a full mini-payload to test diagnostics bridge construction & verification
    states = classify_hydro_regimes_causal(ds.observations)
    mini_payload = {
        "seed": DEFAULT_SEED,
        "requested_source": "fixture",
        "resolved_source": "fixture",
        "dataset": {**ds.metadata, "aligned_records": len(labeled)},
        "cross_scale_dynamics": compute_cross_scale_diagnostics(ds.observations),
        "regime_dynamics": summarize_regime_transitions(states),
        "identifiability": diagnose_identifiability_by_regime(ds.observations, states, ds.true_parameters),
        "early_warning_signals": compute_early_warning_signals(ds.observations, states),
        "metrics": metrics,
        "delayed_feedback_recalibration": evaluate_delayed_feedback_baselines(labeled, min_history=10),
    }
    bridge = build_diagnostics_bridge_artifact(mini_payload)
    assert bridge["bridge_verification"]["passed"] is True
    assert set(bridge["themes"].keys()) == set(DIAGNOSTICS_THEME_KEYS)

    # Tampered non-finite bridge must fail verification
    bad_bridge = {**bridge, "extra_nan": float("nan")}
    with pytest.raises(ValueError, match="Non-finite"):
        verify_diagnostics_bridge(bad_bridge, raise_on_error=True)


def test_saved_results_artifacts_exist_and_verify() -> None:
    live_p = MONSOON_ROOT / "results" / "monsoon_live_metrics.json"
    fix_p = MONSOON_ROOT / "results" / "monsoon_metrics.json"
    bridge_p = MONSOON_ROOT / "results" / "diagnostics_bridge.json"
    for p in (live_p, fix_p, bridge_p):
        assert p.is_file() and p.stat().st_size > 100
    bridge = json.loads(bridge_p.read_text(encoding="utf-8"))
    res = verify_diagnostics_bridge(bridge, raise_on_error=True)
    assert res["passed"] is True

