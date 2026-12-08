#!/usr/bin/env python3
"""Multi-basin & five-theme diagnostic runner for Project Monsoon (seed = 20261127).

Supports:
- ``--source fixture``: Deterministic synthetic benchmark writing
  ``results/monsoon_metrics.json``, ``results/monsoon_summary.md``, and ``results/diagnostics_bridge.json``.
- ``--source live``: 4-basin USGS Water Data OGC + NOAA NCEI hydroclimatic panel
  (``USGS-11266500``, ``USGS-06191500``, ``USGS-09498500``, ``USGS-03460000``; 240 months/basin)
  writing ``results/monsoon_live_metrics.json``, ``results/monsoon_live_summary.md``,
  and updating ``results/diagnostics_bridge.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

MONSOON_ROOT = Path(__file__).resolve().parents[1]
if str(MONSOON_ROOT) not in sys.path:
    sys.path.insert(0, str(MONSOON_ROOT))

from monsoon.data import (  # noqa: E402
    DEFAULT_NOMINAL_LEVEL,
    DEFAULT_SEED,
    HORIZON_MONTHS,
    PUBLIC_BASIN_PANEL,
    PUBLIC_HYDRO_SCHEMA,
    align_forecasts_with_realized,
    compute_cross_scale_diagnostics,
    load_monsoon_dataset,
    load_multi_basin_monsoon_dataset,
)
from monsoon.identifiability import (  # noqa: E402
    compute_early_warning_signals,
    compute_multi_basin_early_warning_signals,
    diagnose_identifiability_by_regime,
    diagnose_multi_basin_identifiability,
)
from monsoon.regimes import (  # noqa: E402
    HYDRO_REGIMES,
    RegimeClassifierConfig,
    classify_hydro_regimes_causal,
    classify_multi_basin_regimes_causal,
    label_aligned_records_causal,
    summarize_multi_basin_regimes,
    summarize_regime_transitions,
)
from monsoon.scoring import (  # noqa: E402
    evaluate_delayed_feedback_baselines,
    evaluate_hydro_records,
    verify_consistency,
)
from monsoon.diagnostics_bridge import (  # noqa: E402
    build_diagnostics_bridge_artifact,
    verify_diagnostics_bridge,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Project Monsoon multi-basin regime, identifiability, tail-calibration, and diagnostics bridge pipeline."
    )
    parser.add_argument(
        "--source",
        choices=("fixture", "live"),
        default="fixture",
        help="Dataset source: 'fixture' (deterministic synthetic) or 'live' (4-basin USGS/NOAA panel with cache/fallback).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-months", type=int, default=240)
    parser.add_argument("--n-members", type=int, default=20)
    parser.add_argument("--nominal-level", type=float, default=DEFAULT_NOMINAL_LEVEL)
    parser.add_argument("--min-history", type=int, default=12)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--single-basin",
        action="store_true",
        help="Evaluate only the primary USGS gauge (11266500) instead of the full 4-basin panel in --source live.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable outbound network calls when --source live is selected.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument(
        "--bridge-output",
        type=Path,
        default=MONSOON_ROOT / "results" / "diagnostics_bridge.json",
    )
    return parser


def _build_per_basin_overview(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Assemble compact per-basin diagnostic table across all 5 themes for multi-basin runs."""
    cs_by = payload["cross_scale_dynamics"].get("by_basin", {})
    reg_by = payload["regime_dynamics"].get("by_basin", {})
    ews_by = payload["early_warning_signals"].get("by_basin", {})
    id_by = payload["identifiability"].get("by_basin", {})
    raw_by = payload["delayed_feedback_recalibration"]["strategies"]["unadjusted_ensemble"]["by_basin"]
    tail_by = payload["delayed_feedback_recalibration"]["strategies"]["causal_tail_calibrated"]["by_basin"]

    basin_meta_lookup = {
        b["basin_id"]: b for b in payload["dataset"].get("basins", [])
    }

    overview: dict[str, dict[str, Any]] = {}
    for b_id in sorted(cs_by.keys()):
        b_meta = basin_meta_lookup.get(b_id, {})
        tr_aud = ews_by[b_id]["transient_vs_transition_audit"]
        id_b = id_by[b_id]
        r_b = raw_by[b_id]
        t_b = tail_by[b_id]
        overview[b_id] = {
            "name": b_meta.get("name", b_id),
            "hydro_archetype": b_meta.get("hydro_archetype", "empirical"),
            "n_months": cs_by[b_id]["n_months"],
            "storage_efolding_months": cs_by[b_id]["subsurface_storage_memory"]["storage_efolding_months"],
            "precip_efolding_months": cs_by[b_id]["fine_scale_forcing"]["precip_efolding_months"],
            "mean_daily_flashiness": cs_by[b_id]["fine_scale_forcing"]["mean_daily_flashiness"],
            "transition_window_fraction": reg_by[b_id]["transition_window_fraction"],
            "max_whiplash_index": reg_by[b_id]["max_whiplash_index"],
            "ews_hit_rate": tr_aud["ews_transition_hit_rate"],
            "ews_false_alarm_rate": tr_aud["ews_false_alarm_rate"],
            "jacobian_condition_number": id_b["overall"]["jacobian_condition_number"],
            "drought_aliasing_ratio": id_b["by_regime"]
            .get("drought_dry", {})
            .get("storage_recession_aliasing_ratio", id_b["overall"]["storage_recession_aliasing_ratio"]),
            "boundary_railing_rate": id_b["boundary_railing"]["overall_any_railing_rate"],
            "n_eff": r_b["n_eff"],
            "unadjusted_cov_80": r_b["empirical_coverage"],
            "tail_calibrated_cov_80": t_b["empirical_coverage"],
            "unadjusted_brier": r_b["brier_score"],
            "tail_calibrated_brier": t_b["brier_score"],
            "unadjusted_log_loss": r_b["log_loss"],
            "tail_calibrated_log_loss": t_b["log_loss"],
            "unadjusted_signed_prob_bias": r_b["signed_probability_bias"],
            "tail_calibrated_signed_prob_bias": t_b["signed_probability_bias"],
            "unadjusted_ece": r_b["ece"],
            "tail_calibrated_ece": t_b["ece"],
        }
    return overview


def _render_per_basin_table_lines(per_basin: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        "| Basin ID | Archetype | Months | Storage E-Fold (`M`) | Trans. Share | Max Whiplash | EWS Hit / FA | Jac. Cond | Drought Alias | Bound. Rail | `n_eff` | 80% Cov (Raw -> TailCal) | Tail Brier (Raw -> TailCal) | Tail LogLoss (Raw -> TailCal) | Tail ECE (Raw -> TailCal) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b_id, row in per_basin.items():
        lines.append(
            f"| `{b_id}` | `{row['hydro_archetype']}` | {row['n_months']} | "
            f"{row['storage_efolding_months']:.2f} | {row['transition_window_fraction']*100:.1f}% | "
            f"{row['max_whiplash_index']:.2f} | {row['ews_hit_rate']*100:.1f}% / {row['ews_false_alarm_rate']*100:.1f}% | "
            f"{row['jacobian_condition_number']:.2f} | {row['drought_aliasing_ratio']:.3f} | "
            f"{row['boundary_railing_rate']*100:.1f}% | {row['n_eff']:.2f} | "
            f"{row['unadjusted_cov_80']*100:.1f}% -> {row['tail_calibrated_cov_80']*100:.1f}% | "
            f"{row['unadjusted_brier']:.4f} -> {row['tail_calibrated_brier']:.4f} | "
            f"{row['unadjusted_log_loss']:.4f} -> {row['tail_calibrated_log_loss']:.4f} | "
            f"{row['unadjusted_ece']:.4f} -> {row['tail_calibrated_ece']:.4f} |"
        )
    return lines


def format_summary_markdown(
    payload: Mapping[str, Any],
    live_companion: Mapping[str, Any] | None = None,
) -> str:
    """Render clear five-theme Markdown tables (including multi-basin & dedicated z>=1.35 tail calibration)."""
    ds = payload["dataset"]
    cs = payload["cross_scale_dynamics"]
    reg_dyn = payload["regime_dynamics"]
    ews = payload["early_warning_signals"]
    tr_audit = ews["transient_vs_transition_audit"]
    ident = payload["identifiability"]
    ident_all = ident["overall"]
    rail = ident["boundary_railing"]
    metrics_raw = payload["metrics"]
    raw_overall = metrics_raw["overall"]
    df = payload["delayed_feedback_recalibration"]
    arms = df["strategies"]

    nom_pct = float(ds["nominal_level"]) * 100.0
    n_basins = int(ds.get("n_basins", 1))

    lines: list[str] = [
        "# Project Monsoon — Multi-Basin Hydrological Regime, Tail Calibration & Diagnostics Summary",
        "",
        f"- **Source**: `{payload['resolved_source']}` (`basins = {n_basins}`, `seed = {payload['seed']}`)",
        f"- **Aligned Forecast-Realization Pairs**: `{ds['aligned_records']}` (`OOS = {df['oos_evaluated_records']}`, horizons `{ds['horizons_months']}` months)",
        f"- **Nominal Prediction Interval**: `{nom_pct:.0f}%` | **Extreme-Tail Threshold**: `z >= {ds['tail_threshold_z']:.2f}` | **Consistency Gate**: `PASSED`",
        f"- **Full-Panel Unadjusted Baseline**: `{nom_pct:.0f}%` empirical coverage `{raw_overall['empirical_coverage']*100:.2f}%`, tail Brier `{raw_overall['brier_score']:.4f}`, `n_eff = {raw_overall['n_eff']:.2f}/{ds['n_members']}`",
        "",
    ]

    if "per_basin_summary" in payload and payload["per_basin_summary"]:
        lines.extend(
            [
                "## 0. Multi-Basin Hydroclimatic Panel Overview (`240` Months / Basin)",
                "",
                *_render_per_basin_table_lines(payload["per_basin_summary"]),
                "",
            ]
        )

    lines.extend(
        [
            "## 1. Cross-Scale Modeling & Subsurface Storage-Memory Decay",
            "",
            "| Hydrological Scale / Variable | Lag-1 Autocorr | Lag-3 Autocorr | E-Folding Memory (Months) | Key Coupling / Attenuation Diagnostic |",
            "| --- | ---: | ---: | ---: | --- |",
            f"| Fine-Scale Precipitation (`precip_mm`) | {cs['fine_scale_forcing']['precip_lag1_autocorr']:.4f} | {cs['fine_scale_forcing']['precip_lag3_autocorr']:.4f} | {cs['fine_scale_forcing']['precip_efolding_months']:.2f} | Mean daily flashiness = `{cs['fine_scale_forcing']['mean_daily_flashiness']:.2f}x` (`max = {cs['fine_scale_forcing']['max_daily_flashiness']:.2f}x`) |",
            f"| Subsurface Storage (`soil_storage_mm`) | {cs['subsurface_storage_memory']['storage_lag1_autocorr']:.4f} | {cs['subsurface_storage_memory']['storage_lag3_autocorr']:.4f} | {cs['subsurface_storage_memory']['storage_efolding_months']:.2f} | High-freq variance attenuation = `{cs['subsurface_storage_memory']['storage_variance_attenuation_ratio']:.4f}` (`{cs['cross_scale_coupling']['memory_amplification_storage_vs_precip']:.2f}x` memory gain) |",
            f"| Basin Streamflow (`runoff_anomaly_z`) | {cs['basin_scale_summaries']['runoff_lag1_autocorr']:.4f} | {cs['basin_scale_summaries']['runoff_lag3_autocorr']:.4f} | {cs['basin_scale_summaries']['runoff_efolding_months']:.2f} | `corr(P, Q) = {cs['cross_scale_coupling']['precip_to_runoff_corr']:.3f}`, `corr(S, Q) = {cs['cross_scale_coupling']['storage_to_runoff_corr']:.3f}` |",
            f"| Basin Drought Index (`climate_index`) | {cs['basin_scale_summaries']['drought_index_lag1_autocorr']:.4f} | — | {cs['basin_scale_summaries']['drought_index_efolding_months']:.2f} | `corr(S, drought_idx) = {cs['cross_scale_coupling']['storage_to_drought_index_corr']:.3f}` |",
            "",
            "## 2. Non-Equilibrium Regimes, 3-Month Transition Windows & Early-Warning Audit",
            "",
            f"- **3-Month Transition Window Share**: `{reg_dyn['transition_window_count']}/{reg_dyn['total_periods']}` basin-months (`{reg_dyn['transition_window_fraction']*100:.2f}%`), max whiplash index `{reg_dyn['max_whiplash_index']:.3f}`",
            f"- **Self-Healing Transient Excursions vs. True Shifts**: `{tr_audit['self_healing_transient_count']}/{tr_audit['weather_excursion_count']}` weather blips (`{tr_audit['self_healing_fraction']*100:.2f}%`) self-healed via storage buffering without regime tipping.",
            f"- **Early-Warning Discrimination**: pre-transition mean AR(1) = `{tr_audit['pre_transition_mean_ar1']:.4f}` (var `{tr_audit['pre_transition_mean_variance']:.4f}`) vs. self-healing transient AR(1) = `{tr_audit['self_healing_transient_mean_ar1']:.4f}` (var `{tr_audit['self_healing_transient_mean_variance']:.4f}`); EWS hit rate `{tr_audit['ews_transition_hit_rate']*100:.2f}%`, false-alarm rate `{tr_audit['ews_false_alarm_rate']*100:.2f}%`.",
            "",
            "| Causal Origin Regime | Months | OOS Pairs | Point RMSE | Unadj. 80% Cov | Tail-Cal 80% Cov | Tail Base Rate | Unadj. Tail Brier -> Tail-Cal Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    raw_by_reg = arms["unadjusted_ensemble"]["by_regime"]
    tcal_by_reg = arms["causal_tail_calibrated"]["by_regime"]
    for reg in HYDRO_REGIMES:
        m_cnt = reg_dyn["regime_counts"].get(reg, 0)
        if reg in raw_by_reg:
            r_sl = raw_by_reg[reg]
            t_sl = tcal_by_reg[reg]
            lines.append(
                f"| `{reg}` | {m_cnt} | {r_sl['count']} | {r_sl['rmse']:.4f} | "
                f"{r_sl['empirical_coverage']*100:.2f}% | {t_sl['empirical_coverage']*100:.2f}% | "
                f"{r_sl['tail_base_rate']*100:.2f}% | {r_sl['brier_score']:.4f} -> {t_sl['brier_score']:.4f} |"
            )
        else:
            lines.append(f"| `{reg}` | {m_cnt} | 0 | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 3. Identifiability, Storage-vs.-Recession Aliasing & Boundary-Railing Rates",
            "",
            f"- **Full-Trajectory Conditioning**: Jacobian condition number `{ident_all['jacobian_condition_number']:.3f}`, effective rank `{ident_all['effective_rank']:.3f}/4`, Brun collinearity index `{ident_all['collinearity_index']:.3f}` (`{ident_all['identifiability_status']}`).",
            f"- **Drought-to-Wet Aliasing Amplification**: `{ident['drought_to_wet_aliasing_amplification']:.3f}x` stronger directional storage-vs.-recession aliasing in `drought_dry` than in `wet_surge`.",
            f"- **Rolling Causal Bounded-NLLS Boundary Railing (`{rail['window_months']}M` windows)**: overall any-parameter railing `{rail['overall_any_railing_rate']*100:.2f}%` (`s_max_mm`: `{rail['per_parameter_railing_rate']['s_max_mm']*100:.2f}%`, `k_recession`: `{rail['per_parameter_railing_rate']['k_recession']*100:.2f}%`, `beta_nonlinear`: `{rail['per_parameter_railing_rate']['beta_nonlinear']*100:.2f}%`, `eta_evap`: `{rail['per_parameter_railing_rate']['eta_evap']*100:.2f}%`).",
            "",
            "| Slice / Regime | Jacobian Cond. | Effective Rank | Collinearity Index | Storage-Recession Cosine | Aliasing Ratio | Boundary-Railing Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `overall` | {ident_all['jacobian_condition_number']:.3f} | {ident_all['effective_rank']:.3f} | {ident_all['collinearity_index']:.3f} | {ident_all['storage_recession_abs_cosine']:.4f} | {ident_all['storage_recession_aliasing_ratio']:.4f} | {rail['overall_any_railing_rate']*100:.2f}% |",
        ]
    )

    for reg in HYDRO_REGIMES:
        r_rate = rail["railing_rate_by_regime"].get(reg, 0.0) * 100.0
        if reg in ident["by_regime"]:
            ir = ident["by_regime"][reg]
            lines.append(
                f"| `{reg}` | {ir['jacobian_condition_number']:.3f} | {ir['effective_rank']:.3f} | "
                f"{ir['collinearity_index']:.3f} | {ir['storage_recession_abs_cosine']:.4f} | "
                f"{ir['storage_recession_aliasing_ratio']:.4f} | {r_rate:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 4. Epistemic Reliability: Multi-Member & Multi-Source Independence (`n_eff`)",
            "",
            "| Slice | Count | Member Err. Corr | Effective Ensemble `n_eff` (`/20`) | Multi-Source Err. Corr | Source `n_eff` (`/3`) | Spread-Skill Ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `overall` | {raw_overall['count']} | {raw_overall['mean_error_correlation']:.4f} | {raw_overall['n_eff']:.2f} | {raw_overall['multi_source_error_correlation']:.4f} | {raw_overall['source_n_eff']:.2f} | {raw_overall['spread_skill_ratio']:.3f} |",
        ]
    )
    for t_key, t_sl in metrics_raw["by_transition_status"].items():
        lines.append(
            f"| `{t_key}` | {t_sl['count']} | {t_sl['mean_error_correlation']:.4f} | {t_sl['n_eff']:.2f} | "
            f"{t_sl['multi_source_error_correlation']:.4f} | {t_sl['source_n_eff']:.2f} | {t_sl['spread_skill_ratio']:.3f} |"
        )
    for reg, r_sl in metrics_raw["by_regime"].items():
        lines.append(
            f"| `regime:{reg}` | {r_sl['count']} | {r_sl['mean_error_correlation']:.4f} | {r_sl['n_eff']:.2f} | "
            f"{r_sl['multi_source_error_correlation']:.4f} | {r_sl['source_n_eff']:.2f} | {r_sl['spread_skill_ratio']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Interval (`80%`) & Dedicated Extreme-Tail (`z >= 1.35`) Calibration Under Delayed Feedback",
            "",
            "### 5A. Out-of-Sample 4-Way Calibration Benchmark (`OOS N = " + str(df["oos_evaluated_records"]) + "`)",
            "",
            "| Strategy | MAE | RMSE | 80% Coverage | Interval Width | Winkler Score | Tail Brier | Log Loss | Signed Prob Bias | ECE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_name in (
        "unadjusted_ensemble",
        "causal_pooled_conformal",
        "causal_regime_aware",
        "causal_tail_calibrated",
    ):
        ov = arms[arm_name]["overall"]
        lines.append(
            f"| `{arm_name}` | {ov['mae']:.4f} | {ov['rmse']:.4f} | {ov['empirical_coverage']*100:.2f}% | "
            f"{ov['mean_interval_width']:.3f} | {ov['winkler_score']:.3f} | {ov['brier_score']:.4f} | "
            f"{ov['log_loss']:.4f} | {ov['signed_probability_bias']:+.4f} | {ov['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 5B. Horizon & Lag-Bucket Breakdown (`unadjusted_ensemble` vs. `causal_tail_calibrated`)",
            "",
            "| Horizon / Lag Bucket | MAE | RMSE | Raw -> Tail-Cal 80% Cov | Raw -> Tail-Cal Brier | Raw -> Tail-Cal Log Loss | Raw -> Tail-Cal Signed Bias | Raw -> Tail-Cal ECE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for b_key in ("short_1m_3m", "multi_season_6m_12m"):
        if b_key in arms["unadjusted_ensemble"]["by_horizon_bucket"]:
            ru = arms["unadjusted_ensemble"]["by_horizon_bucket"][b_key]
            tc = arms["causal_tail_calibrated"]["by_horizon_bucket"][b_key]
            lines.append(
                f"| **`{b_key}`** | {ru['mae']:.4f} | {ru['rmse']:.4f} | "
                f"{ru['empirical_coverage']*100:.2f}% -> {tc['empirical_coverage']*100:.2f}% | "
                f"{ru['brier_score']:.4f} -> {tc['brier_score']:.4f} | "
                f"{ru['log_loss']:.4f} -> {tc['log_loss']:.4f} | "
                f"{ru['signed_probability_bias']:+.4f} -> {tc['signed_probability_bias']:+.4f} | "
                f"{ru['ece']:.4f} -> {tc['ece']:.4f} |"
            )
    for h_key, ru in arms["unadjusted_ensemble"]["by_horizon"].items():
        tc = arms["causal_tail_calibrated"]["by_horizon"][h_key]
        lines.append(
            f"| `{h_key}` | {ru['mae']:.4f} | {ru['rmse']:.4f} | "
            f"{ru['empirical_coverage']*100:.2f}% -> {tc['empirical_coverage']*100:.2f}% | "
            f"{ru['brier_score']:.4f} -> {tc['brier_score']:.4f} | "
            f"{ru['log_loss']:.4f} -> {tc['log_loss']:.4f} | "
            f"{ru['signed_probability_bias']:+.4f} -> {tc['signed_probability_bias']:+.4f} | "
            f"{ru['ece']:.4f} -> {tc['ece']:.4f} |"
        )

    if live_companion is not None and live_companion.get("resolved_source") != payload.get("resolved_source"):
        lds = live_companion["dataset"]
        l_arms = live_companion["delayed_feedback_recalibration"]["strategies"]
        lu = l_arms["unadjusted_ensemble"]["overall"]
        lt = l_arms["causal_tail_calibrated"]["overall"]
        lines.extend(
            [
                "",
                f"## 6. Multi-Basin USGS / NOAA Empirical Panel (`{live_companion['resolved_source']}`)",
                "",
                f"- **Pooled Empirical Panel**: `{lds.get('n_basins', 1)}` basins (`{lds['n_months']}` total basin-months, OOS `N = {live_companion['delayed_feedback_recalibration']['oos_evaluated_records']}`)",
                f"- **Pooled 80% Coverage & Extreme-Tail (`z >= 1.35`) Calibration**: unadjusted coverage `{lu['empirical_coverage']*100:.2f}%` -> `causal_tail_calibrated` `{lt['empirical_coverage']*100:.2f}%`; Brier `{lu['brier_score']:.4f} -> {lt['brier_score']:.4f}`, log-loss `{lu['log_loss']:.4f} -> {lt['log_loss']:.4f}`, signed bias `{lu['signed_probability_bias']:+.4f} -> {lt['signed_probability_bias']:+.4f}`, ECE `{lu['ece']:.4f} -> {lt['ece']:.4f}`.",
                "",
            ]
        )
        if "per_basin_summary" in live_companion and live_companion["per_basin_summary"]:
            lines.extend(_render_per_basin_table_lines(live_companion["per_basin_summary"]))

    lines.append("")
    return "\n".join(lines)


def run_pipeline(
    source: str = "fixture",
    seed: int = DEFAULT_SEED,
    n_months: int = 240,
    n_members: int = 20,
    nominal_level: float = DEFAULT_NOMINAL_LEVEL,
    min_history: int = 12,
    n_bins: int = 10,
    cache_dir: Path | None = None,
    allow_network: bool = True,
    multi_basin_live: bool = True,
) -> tuple[dict[str, Any], list[Any]]:
    """Execute full Project Monsoon pipeline (single-basin fixture or 4-basin live panel)."""
    cfg = RegimeClassifierConfig(transition_window_months=3)

    if source == "live" and multi_basin_live:
        by_basin_ds, dataset, resolved_source = load_multi_basin_monsoon_dataset(
            basins=PUBLIC_BASIN_PANEL,
            seed=seed,
            n_months=n_months,
            n_members=n_members,
            horizons=HORIZON_MONTHS,
            nominal_level=nominal_level,
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        aligned = align_forecasts_with_realized(
            forecasts=dataset.forecasts,
            observations=dataset.observations,
            target_vintage="final",
            strict_no_lookahead=True,
        )
        cross_scale = compute_cross_scale_diagnostics(
            observations=dataset.observations,
            vintage_id="final",
        )
        states_by_basin = classify_multi_basin_regimes_causal(
            observations=dataset.observations,
            config=cfg,
        )
        labeled = label_aligned_records_causal(
            records=aligned,
            observations=dataset.observations,
            config=cfg,
        )
        regime_summary = summarize_multi_basin_regimes(states_by_basin)
        identifiability = diagnose_multi_basin_identifiability(
            datasets_by_basin=by_basin_ds,
            states_by_basin=states_by_basin,
            vintage_id="final",
        )
        ews_summary = compute_multi_basin_early_warning_signals(
            datasets_by_basin=by_basin_ds,
            states_by_basin=states_by_basin,
            window=12,
            vintage_id="provisional",
        )
    else:
        dataset, resolved_source = load_monsoon_dataset(
            source=source,
            seed=seed,
            n_months=n_months,
            n_members=n_members,
            horizons=HORIZON_MONTHS,
            nominal_level=nominal_level,
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        aligned = align_forecasts_with_realized(
            forecasts=dataset.forecasts,
            observations=dataset.observations,
            target_vintage="final",
            strict_no_lookahead=True,
        )
        cross_scale = compute_cross_scale_diagnostics(
            observations=dataset.observations,
            vintage_id="final",
        )
        causal_states = classify_hydro_regimes_causal(
            observations=dataset.observations,
            config=cfg,
        )
        labeled = label_aligned_records_causal(
            records=aligned,
            observations=dataset.observations,
            config=cfg,
        )
        regime_summary = summarize_regime_transitions(causal_states)
        identifiability = diagnose_identifiability_by_regime(
            observations=dataset.observations,
            regime_states=causal_states,
            params=dataset.true_parameters,
            vintage_id="final",
            include_boundary_railing=True,
        )
        ews_full = compute_early_warning_signals(
            observations=dataset.observations,
            regime_states=causal_states,
            window=12,
            vintage_id="provisional",
        )
        ews_summary = {k: v for k, v in ews_full.items() if k != "series"}

    metrics = evaluate_hydro_records(labeled, n_bins=n_bins)
    delayed_feedback = evaluate_delayed_feedback_baselines(
        labeled,
        min_history=min_history,
        regime_min_history=8,
        rolling_window=48,
        n_bins=n_bins,
    )

    payload: dict[str, Any] = {
        "schema_version": "monsoon.metrics.v3",
        "project": "Monsoon",
        "seed": seed,
        "requested_source": source,
        "resolved_source": resolved_source,
        "public_data_schema": PUBLIC_HYDRO_SCHEMA,
        "dataset": {
            **dataset.metadata,
            "observation_rows": len(dataset.observations),
            "forecast_rows": len(dataset.forecasts),
            "aligned_records": len(labeled),
            "true_parameters": dataset.true_parameters,
        },
        "cross_scale_dynamics": cross_scale,
        "regime_dynamics": regime_summary,
        "identifiability": identifiability,
        "early_warning_signals": ews_summary,
        "metrics": metrics,
        "delayed_feedback_recalibration": delayed_feedback,
    }

    if source == "live" and multi_basin_live:
        payload["per_basin_summary"] = _build_per_basin_overview(payload)

    payload["consistency_gate"] = verify_consistency(
        labeled,
        payload,
        n_bins=n_bins,
        raise_on_error=True,
    )
    return payload, labeled


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload, labeled = run_pipeline(
        source=args.source,
        seed=args.seed,
        n_months=args.n_months,
        n_members=args.n_members,
        nominal_level=args.nominal_level,
        min_history=args.min_history,
        n_bins=args.n_bins,
        cache_dir=args.cache_dir,
        allow_network=not args.offline,
        multi_basin_live=not args.single_basin,
    )

    results_dir = MONSOON_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.output is not None:
        out_json = args.output
    elif args.source == "live":
        out_json = results_dir / "monsoon_live_metrics.json"
    else:
        out_json = results_dir / "monsoon_metrics.json"

    if args.summary_output is not None:
        out_md = args.summary_output
    elif args.source == "live":
        out_md = results_dir / "monsoon_live_summary.md"
    else:
        out_md = results_dir / "monsoon_summary.md"

    companion: Mapping[str, Any] | None = None
    companion_path = (
        results_dir / "monsoon_live_metrics.json"
        if args.source == "fixture"
        else results_dir / "monsoon_metrics.json"
    )
    if companion_path.is_file():
        try:
            companion = json.loads(companion_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            companion = None

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    summary_text = format_summary_markdown(
        payload,
        live_companion=companion if args.source == "fixture" else None,
    )
    out_md.write_text(summary_text, encoding="utf-8")

    payload["consistency_gate"] = verify_consistency(
        labeled,
        payload,
        n_bins=args.n_bins,
        summary_path=out_md,
        raise_on_error=True,
    )
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Emit and verify cross-theme diagnostics bridge artifact
    if args.bridge_output is not None:
        bridge = build_diagnostics_bridge_artifact(payload, companion_payload=companion)
        verify_diagnostics_bridge(bridge, raise_on_error=True)
        args.bridge_output.parent.mkdir(parents=True, exist_ok=True)
        args.bridge_output.write_text(
            json.dumps(bridge, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    raw_oos = payload["delayed_feedback_recalibration"]["strategies"]["unadjusted_ensemble"]["overall"]
    tail_oos = payload["delayed_feedback_recalibration"]["strategies"]["causal_tail_calibrated"]["overall"]
    ident = payload["identifiability"]["overall"]
    rail = payload["identifiability"]["boundary_railing"]["overall_any_railing_rate"]

    print(
        f"[Monsoon] seed={payload['seed']} | source={payload['resolved_source']} | "
        f"N={payload['dataset']['aligned_records']} | "
        f"n_eff={raw_oos['n_eff']:.2f}/{payload['dataset']['n_members']} | "
        f"80%_cov={raw_oos['empirical_coverage']:.3f}->{tail_oos['empirical_coverage']:.3f} | "
        f"brier={raw_oos['brier_score']:.4f}->{tail_oos['brier_score']:.4f} | "
        f"logloss={raw_oos['log_loss']:.4f}->{tail_oos['log_loss']:.4f} | "
        f"ece={raw_oos['ece']:.4f}->{tail_oos['ece']:.4f} | "
        f"jac_cond={ident['jacobian_condition_number']:.2f} | rail={rail*100:.1f}% | "
        f"consistency={payload['consistency_gate']['passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
