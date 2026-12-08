#!/usr/bin/env python3
"""Deterministic baseline pipeline for Project Ledger.

Supports two data modes:
- ``--source fixture`` (default): Generates the deterministic vintage-aware
  synthetic macro inflation panel (``seed = 20261127``).
- ``--source live``: Loads live or locally cached public FRED/survey series from
  ``Ledger/data/raw/``, automatically falling back to the deterministic synthetic
  fixture when network access and cache are unavailable.

In both modes, enforces strict vintage/publication-lag discipline with zero
look-ahead leakage, assigns causal macroeconomic regimes and transition flags,
runs a strictly out-of-sample 3-way baseline comparison (unadjusted, causal
regime-aware calibration, causal rolling historical), verifies all consistency
gates, writes ``Ledger/results/ledger_metrics.json``, and renders the traced
empirical summary ``Ledger/results/ledger_summary.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional

LEDGER_ROOT = Path(__file__).resolve().parent.parent
if str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

from ledger.data import (  # noqa: E402
    PUBLIC_SERIES_SCHEMA,
    align_expectations_with_realized,
    generate_synthetic_macro_dataset,
    load_public_macro_dataset,
)
from ledger.regimes import (  # noqa: E402
    classify_regime_series,
    label_records_with_regimes,
    leave_one_regime_out_splits,
    rolling_origin_regime_splits,
    stratified_regime_split,
)
from ledger.scoring import (  # noqa: E402
    apply_causal_historical_baseline,
    apply_causal_regime_calibration,
    compare_calibration_baselines,
    evaluate_asymmetric_decision_loss,
    evaluate_historical_episodes,
    evaluate_out_of_sample_baselines,
    evaluate_records,
    evaluate_threshold_cutoffs,
    verify_consistency,
)

SEED = 20261127
DEFAULT_OUTPUT = LEDGER_ROOT / "results" / "ledger_metrics.json"
DEFAULT_SUMMARY = LEDGER_ROOT / "results" / "ledger_summary.md"
DEFAULT_CACHE_DIR = LEDGER_ROOT / "data" / "raw"


def render_empirical_summary(payload: Mapping[str, object]) -> str:
    """Render ``Ledger/results/ledger_summary.md`` directly from ``ledger_metrics.json``."""
    metrics = payload["metrics"]
    overall = metrics["overall"]
    by_st = metrics["by_source_type"]
    by_reg = metrics["by_origin_regime"]
    by_hor = metrics["by_horizon"]
    by_trans = metrics["by_transition_status"]
    oos = payload["out_of_sample_comparison"]
    oos_b = oos["baselines"]
    gate = payload["consistency_gate"]

    lines: List[str] = [
        "# Project Ledger: Empirical Calibration Summary",
        "",
        "All values below are generated programmatically from `Ledger/results/ledger_metrics.json`.",
        "",
        "## 1. Run Configuration & Consistency Gate",
        "",
        f"- **Data source mode**: `{payload['data_source']}` (requested: `{payload['requested_source']}`)",
        f"- **Deterministic seed**: `{payload['seed']}`",
        f"- **Aligned evaluation records**: `{payload['dataset']['aligned_record_count']}` "
        f"(strict OOS subset: `{oos['oos_record_count']}` with `min_history={oos['min_history']}`, "
        f"`rolling_window={oos['rolling_window']}`)",
        f"- **Consistency gate**: `passed={gate['passed']}` "
        f"({sum(1 for v in gate['checks'].values() if v)}/{len(gate['checks'])} checks passed)",
        "",
        "## 2. Full-Sample Metrics by Expectation Slice, Regime, and Horizon",
        "",
        "### Expectation Slices (`market` vs. `survey` vs. Overall)",
        "",
        "| Slice | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in [
        ("`market`", by_st["market"]),
        ("`survey`", by_st["survey"]),
        ("**Overall**", overall),
    ]:
        lines.append(
            f"| {label} | {row['count']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['brier_score']:.4f} | {row['log_loss']:.4f} | "
            f"{row['empirical_coverage']:.4f} | {row['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Macroeconomic Regimes & Transition Stress",
            "",
            "| Slice | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for reg in ("anchored_low", "disinflation", "policy_pivot", "surge"):
        if reg in by_reg:
            row = by_reg[reg]
            lines.append(
                f"| `{reg}` | {row['count']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
                f"{row['brier_score']:.4f} | {row['log_loss']:.4f} | "
                f"{row['empirical_coverage']:.4f} | {row['ece']:.4f} |"
            )
    for tkey in ("steady_regime", "regime_transition"):
        if tkey in by_trans:
            row = by_trans[tkey]
            lines.append(
                f"| `{tkey}` | {row['count']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
                f"{row['brier_score']:.4f} | {row['log_loss']:.4f} | "
                f"{row['empirical_coverage']:.4f} | {row['ece']:.4f} |"
            )

    lines.extend(
        [
            "",
            "### Forecast Horizons (`1Y`, `3Y`, `5Y`, `10Y`)",
            "",
            "| Horizon | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | ECE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for hor in by_hor:
        row = by_hor[hor]
        lines.append(
            f"| `{hor}` | {row['count']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['brier_score']:.4f} | {row['log_loss']:.4f} | "
            f"{row['empirical_coverage']:.4f} | {row['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Strictly Out-of-Sample 3-Way Baseline Comparison (`N_oos = {oos['oos_record_count']}`)",
            "",
            "| Baseline | Count | MAE | RMSE | Brier | Log Loss | Coverage (80% nom.) | Winkler | ECE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, blabel in (
        ("unadjusted", "Unadjusted Expectations"),
        ("causal_regime_calibrated", "Causal Regime-Aware Calibrated"),
        ("causal_historical", "Causal Rolling Historical"),
    ):
        row = oos_b[bname]["overall"]
        lines.append(
            f"| {blabel} | {row['count']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['brier_score']:.4f} | {row['log_loss']:.4f} | "
            f"{row['empirical_coverage']:.4f} | {row['winkler_score']:.4f} | {row['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Out-of-Sample Transition vs. Steady Window Coverage & Brier",
            "",
            "| Baseline | Steady Coverage | Transition Coverage | Steady Brier | Transition Brier |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, blabel in (
        ("unadjusted", "Unadjusted Expectations"),
        ("causal_regime_calibrated", "Causal Regime-Aware Calibrated"),
        ("causal_historical", "Causal Rolling Historical"),
    ):
        bt = oos_b[bname]["by_transition_status"]
        st_row = bt.get("steady_regime", {})
        tr_row = bt.get("regime_transition", {})
        lines.append(
            f"| {blabel} | {st_row.get('empirical_coverage', 0.0):.4f} | "
            f"{tr_row.get('empirical_coverage', 0.0):.4f} | "
            f"{st_row.get('brier_score', 0.0):.4f} | {tr_row.get('brier_score', 0.0):.4f} |"
        )

    # Horizon-stratified OOS summary
    lines.extend(
        [
            "",
            "### Horizon-Stratified Out-of-Sample Breakdown (`1Y`, `3Y`, `5Y`, `10Y`)",
            "",
            "| Horizon | Baseline | Count | MAE | Coverage | Brier | Winkler |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for hor in ("1Y", "3Y", "5Y", "10Y"):
        for bname, blabel in (
            ("unadjusted", "Unadjusted"),
            ("causal_regime_calibrated", "Causal Regime-Aware"),
            ("causal_historical", "Causal Historical"),
        ):
            hrow = oos_b[bname].get("by_horizon", {}).get(hor)
            if hrow:
                lines.append(
                    f"| `{hor}` | {blabel} | {hrow['count']} | {hrow['mae']:.4f} | "
                    f"{hrow['empirical_coverage']:.4f} | {hrow['brier_score']:.4f} | {hrow['winkler_score']:.4f} |"
                )

    thr_sens = payload.get("threshold_sensitivity", {})
    if thr_sens:
        lines.extend(
            [
                "",
                "## 4. Multi-Threshold Calibration & Murphy Decomposition (`>2.0%`, `>3.0%`, `>4.0%`)",
                "",
                "| Threshold | Base Rate | Brier | Reliability | Resolution | Uncertainty | BSS | Log Loss | ECE |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tkey in ("gt_2.0pct", "gt_3.0pct", "gt_4.0pct"):
            if tkey in thr_sens:
                trow = thr_sens[tkey]
                lines.append(
                    f"| `>{trow['threshold_pct']:.1f}%` | {trow['event_base_rate']:.4f} | "
                    f"{trow['brier_score']:.4f} | {trow['brier_reliability']:.4f} | "
                    f"{trow['brier_resolution']:.4f} | {trow['brier_uncertainty']:.4f} | "
                    f"{trow['brier_skill_score']:+.4f} | {trow['log_loss']:.4f} | {trow['ece']:.4f} |"
                )

    episodes = payload.get("historical_episodes", {})
    if episodes:
        lines.extend(
            [
                "",
                "## 5. Historical Macroeconomic Episodes",
                "",
                "| Episode | Count | MAE | RMSE | Bias | Coverage | Brier |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ekey, erow in episodes.items():
            lines.append(
                f"| `{ekey}` | {erow['count']} | {erow['mae']:.4f} | {erow['rmse']:.4f} | "
                f"{erow['bias']:+.4f} | {erow['empirical_coverage']:.4f} | {erow['brier_score']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 6. Generated Figures",
            "",
            "- `Ledger/figures/fig1_regime_error_coverage.svg`",
            "- `Ledger/figures/fig2_horizon_threshold_calibration.svg`",
            "- `Ledger/figures/fig3_transition_stress_and_calibration.svg`",
            "- `Ledger/figures/fig4_oos_baseline_comparison.svg`",
            "",
        ]
    )
    return "\n".join(lines)


def run_baseline(
    seed: int = SEED,
    output_path: Path = DEFAULT_OUTPUT,
    summary_path: Optional[Path] = DEFAULT_SUMMARY,
    source: str = "fixture",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    allow_network: bool = True,
    timeout: float = 15.0,
    transition_window_months: int = 3,
    min_history: int = 12,
    rolling_window: int = 60,
) -> Dict[str, object]:
    """Execute the deterministic Ledger baseline evaluation."""
    if source not in ("fixture", "live"):
        raise ValueError(f"Unsupported source={source!r}; expected 'fixture' or 'live'.")

    ingestion_origin: Optional[str] = None
    if source == "live":
        dataset, raw_data_source = load_public_macro_dataset(
            cache_dir=cache_dir,
            allow_network=allow_network,
            fallback_seed=seed,
            timeout=timeout,
        )
        ingestion_origin = raw_data_source
        if allow_network and raw_data_source in ("live_public", "cached_public"):
            data_source = "live"
        else:
            data_source = raw_data_source
    else:
        dataset = generate_synthetic_macro_dataset(seed=seed)
        data_source = "fixture"
        ingestion_origin = "fixture"

    # Align expectations against final realized CPIAUCSL with strict no-lookahead checks.
    aligned = align_expectations_with_realized(
        expectations=dataset.expectations,
        realized_observations=dataset.realized,
        realized_series_id="CPIAUCSL",
        target_vintage="final",
        strict_no_lookahead=True,
    )

    # Build causal regime series from the latest vintage per period of CPIAUCSL.
    cpi_obs = sorted(
        (obs for obs in dataset.realized if obs.series_id == "CPIAUCSL"),
        key=lambda o: (o.period, o.release_date, o.vintage_id),
    )
    cpi_by_period: Dict[str, float] = {}
    for obs in cpi_obs:
        cpi_by_period[obs.period] = obs.yoy_pct

    regime_series = classify_regime_series(
        realized_by_period=cpi_by_period,
        policy_rate_by_period=dataset.policy_rates or None,
    )
    labeled = label_records_with_regimes(
        aligned, regime_series, transition_window_months=transition_window_months
    )

    # Core evaluation across overall, source type, horizon, source, regime, and transitions.
    metrics = evaluate_records(labeled, n_bins=10)

    # Multi-threshold Murphy decomposition (>2.0%, >3.0%, >4.0%) and historical episodes.
    threshold_sensitivity = evaluate_threshold_cutoffs(
        labeled, thresholds=(2.0, 3.0, 4.0), n_bins=10
    )
    historical_episodes = evaluate_historical_episodes(labeled, n_bins=10)

    # Strictly causal regime-aware calibration baseline vs. unadjusted expectations.
    calibrated = apply_causal_regime_calibration(labeled, min_history=min_history)
    calibrated_metrics = evaluate_records(calibrated, n_bins=10)
    calibrated_consistency_gate = verify_consistency(
        calibrated, calibrated_metrics, n_bins=10, raise_on_error=True
    )
    calibration_comparison = compare_calibration_baselines(
        labeled, calibrated, n_bins=10
    )

    # Strictly out-of-sample 3-way baseline comparison (unadjusted, causal calibrated, causal historical).
    out_of_sample_comparison = evaluate_out_of_sample_baselines(
        labeled,
        min_history=min_history,
        rolling_window=rolling_window,
        n_bins=10,
    )

    # Economic decision loss on full sample and strictly common OOS subset
    oos_indices = [
        idx
        for idx, rec in enumerate(labeled)
        if sum(
            1
            for h in labeled
            if h.expectation.horizon_years == rec.expectation.horizon_years
            and h.target_end_release_date < rec.expectation.as_of_date
        )
        >= min_history
    ]
    historical_all = apply_causal_historical_baseline(
        labeled, min_history=min_history, rolling_window=rolling_window
    )
    economic_decision_loss: Dict[str, object] = {
        "overall": evaluate_asymmetric_decision_loss(labeled),
        "oos_unadjusted": evaluate_asymmetric_decision_loss([labeled[i] for i in oos_indices]),
        "oos_causal_regime_calibrated": evaluate_asymmetric_decision_loss(
            [calibrated[i] for i in oos_indices]
        ),
        "oos_causal_historical": evaluate_asymmetric_decision_loss(
            [historical_all[i] for i in oos_indices]
        ),
    }

    # Split diagnostics: stratified, purged walk-forward (1Y horizon), and LORO.
    strat_split = stratified_regime_split(labeled, train_frac=0.70, seed=seed)
    records_1y = [rec for rec in labeled if rec.expectation.horizon_years == 1]
    wf_splits = (
        rolling_origin_regime_splits(
            records_1y,
            min_train_periods=48,
            test_window_periods=12,
            step_periods=24,
            purge_horizon=True,
        )
        if records_1y
        else []
    )
    loro_splits = leave_one_regime_out_splits(labeled)

    wf_summaries: List[Dict[str, object]] = []
    for split in wf_splits:
        test_eval = evaluate_records(split.test, n_bins=5)["overall"]
        wf_summaries.append(
            {
                "name": split.name,
                "metadata": split.metadata,
                "test_metrics": test_eval,
            }
        )

    loro_summaries: List[Dict[str, object]] = []
    for split in loro_splits:
        test_eval = evaluate_records(split.test, n_bins=5)["overall"]
        loro_summaries.append(
            {
                "name": split.name,
                "metadata": split.metadata,
                "test_metrics": test_eval,
            }
        )

    regime_period_counts: Dict[str, int] = {}
    for reg in regime_series.values():
        regime_period_counts[reg.value] = regime_period_counts.get(reg.value, 0) + 1

    aligned_origins = sorted({rec.expectation.origin_period for rec in labeled})
    payload: Dict[str, object] = {
        "project": "Ledger",
        "seed": seed,
        "requested_source": source,
        "data_source": data_source,
        "calibrated_consistency_gate": calibrated_consistency_gate,
        "dataset": {
            **dataset.metadata,
            "data_source": data_source,
            "ingestion_origin": ingestion_origin,
            "aligned_record_count": len(labeled),
            "aligned_origin_start": aligned_origins[0],
            "aligned_origin_end": aligned_origins[-1],
            "regime_period_counts": dict(sorted(regime_period_counts.items())),
            "public_series_registered": sorted(PUBLIC_SERIES_SCHEMA.keys()),
        },
        "metrics": metrics,
        "threshold_sensitivity": threshold_sensitivity,
        "historical_episodes": historical_episodes,
        "economic_decision_loss": economic_decision_loss,
        "calibration_comparison": calibration_comparison,
        "out_of_sample_comparison": out_of_sample_comparison,
        "splits": {
            "stratified_regime_split": {
                "metadata": strat_split.metadata,
                "train_overall": evaluate_records(strat_split.train, n_bins=10)["overall"],
                "test_overall": evaluate_records(strat_split.test, n_bins=10)["overall"],
            },
            "purged_walk_forward_1y": wf_summaries,
            "leave_one_regime_out": loro_summaries,
        },
    }

    # Run full-payload consistency gate (including out_of_sample_consistency).
    payload["consistency_gate"] = verify_consistency(
        labeled, payload, n_bins=10, raise_on_error=True
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(render_empirical_summary(payload), encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project Ledger deterministic baseline.")
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--source",
        choices=("fixture", "live"),
        default="fixture",
        help="Data source mode: 'fixture' (deterministic synthetic) or 'live' (cached/FRED with fixture fallback).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for cached public FRED/survey CSVs.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable outbound network calls in --source live mode (cache or fallback only).",
    )
    parser.add_argument(
        "--transition-window",
        type=int,
        default=3,
        help="Trailing months after a regime shift tagged as is_regime_transition.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write serialized JSON metrics.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Path to write rendered markdown empirical summary.",
    )
    args = parser.parse_args()

    result = run_baseline(
        seed=args.seed,
        output_path=args.output,
        summary_path=args.summary,
        source=args.source,
        cache_dir=args.cache_dir,
        allow_network=not args.offline,
        transition_window_months=args.transition_window,
    )
    overall = result["metrics"]["overall"]
    oos = result["out_of_sample_comparison"]
    print(
        f"Project Ledger baseline complete (seed={args.seed}, "
        f"requested_source={result['requested_source']}, data_source={result['data_source']})"
    )
    print(
        f"Aligned records: {result['dataset']['aligned_record_count']} "
        f"(strict OOS: {oos['oos_record_count']})"
    )
    print(
        "Overall | "
        f"MAE={overall['mae']:.4f} | RMSE={overall['rmse']:.4f} | "
        f"Brier={overall['brier_score']:.4f} | LogLoss={overall['log_loss']:.4f} | "
        f"Cov={overall['empirical_coverage']:.3f} (nom {overall['nominal_level']:.2f}) | "
        f"ECE={overall['ece']:.4f}"
    )
    print(f"Wrote metrics to {args.output}")
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
