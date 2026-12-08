#!/usr/bin/env python3
"""Deterministic benchmark runner for Project Quark (seed = 20261127)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

QUARK_ROOT = Path(__file__).resolve().parents[1]
if str(QUARK_ROOT) not in sys.path:
    sys.path.insert(0, str(QUARK_ROOT))

from quark.calibration import (
    DEFAULT_SEED,
    conformal_jet_tagging_eval,
    evaluate_calorimetry_conformal,
    evaluate_mondrian_calorimetry_conformal,
    evaluate_multi_generator_pileup_stress,
    generate_jet_dataset,
)
from quark.data_loader import load_quark_benchmark_data
from quark.shift_monitor import monitor_generator_shift, monitor_multi_regime_shifts


def main() -> int:
    results_dir = QUARK_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cal_pythia, test_pythia, test_herwig, data_source = load_quark_benchmark_data(
        seed=DEFAULT_SEED,
        n_cal=800,
        n_eval=1000,
    )

    calorimetry_nominal = evaluate_calorimetry_conformal(cal_pythia, test_pythia, alpha=0.10, weighted=False)
    calorimetry_shifted = evaluate_calorimetry_conformal(cal_pythia, test_herwig, alpha=0.10, weighted=False)
    calorimetry_weighted = evaluate_calorimetry_conformal(cal_pythia, test_herwig, alpha=0.10, weighted=True)

    mondrian_nominal = evaluate_mondrian_calorimetry_conformal(cal_pythia, test_pythia, alpha=0.10, weighted=False)
    mondrian_herwig_unweighted = evaluate_mondrian_calorimetry_conformal(
        cal_pythia, test_herwig, alpha=0.10, weighted=False
    )
    mondrian_herwig_weighted = evaluate_mondrian_calorimetry_conformal(
        cal_pythia, test_herwig, alpha=0.10, weighted=True
    )

    tagging_nominal = conformal_jet_tagging_eval(cal_pythia, test_pythia, alpha=0.10)
    tagging_shifted = conformal_jet_tagging_eval(cal_pythia, test_herwig, alpha=0.10)

    shift_nominal = monitor_generator_shift(cal_pythia, test_pythia)
    shift_herwig = monitor_generator_shift(cal_pythia, test_herwig)

    stress_suite = evaluate_multi_generator_pileup_stress(
        cal_events=cal_pythia,
        seed=DEFAULT_SEED,
        n_cal=len(cal_pythia),
        n_eval=len(test_pythia),
        alpha=0.10,
    )

    test_sherpa = generate_jet_dataset(len(test_pythia), generator="sherpa_cluster_shifted", seed=DEFAULT_SEED + 3)
    test_pileup = generate_jet_dataset(len(test_pythia), generator="pythia_high_pileup", seed=DEFAULT_SEED + 4)
    multi_shift = monitor_multi_regime_shifts(
        cal_pythia,
        {
            "pythia_vs_pythia": test_pythia,
            "pythia_vs_herwig": test_herwig,
            "pythia_vs_sherpa": test_sherpa,
            "pythia_vs_high_pileup": test_pileup,
        },
    )

    payload = {
        "schema_version": "quark.metrics.v2",
        "seed": DEFAULT_SEED,
        "data_source": data_source,
        "alpha": 0.10,
        "n_calibration": len(cal_pythia),
        "n_eval_per_regime": len(test_pythia),
        "calorimetry": {
            "pythia_nominal": calorimetry_nominal,
            "herwig_shifted_unweighted": calorimetry_shifted,
            "herwig_shifted_weighted": calorimetry_weighted,
        },
        "mondrian_calorimetry": {
            "pythia_nominal": mondrian_nominal,
            "herwig_shifted_unweighted": mondrian_herwig_unweighted,
            "herwig_shifted_weighted": mondrian_herwig_weighted,
        },
        "multi_generator_pileup_stress": stress_suite,
        "jet_tagging": {
            "pythia_nominal": tagging_nominal,
            "herwig_shifted": tagging_shifted,
        },
        "shift_monitor": {
            "pythia_vs_pythia": shift_nominal.to_dict(),
            "pythia_vs_herwig": shift_herwig.to_dict(),
        },
        "multi_regime_shift_monitor": multi_shift,
    }

    metrics_path = results_dir / "quark_metrics.json"
    summary_path = results_dir / "quark_summary.md"

    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Project Quark — Jet Tagging & Calorimetry Conformal UQ Summary",
        "",
        f"- **Seed**: `{DEFAULT_SEED}` | **Target Coverage**: `90.00%` (`alpha = 0.10`)",
        f"- **Data Source**: `{data_source}`",
        f"- **Calibration / Eval Split**: `{len(cal_pythia)}` Pythia-like calibration jets / `{len(test_pythia)}` eval jets per regime",
        "",
        "## 1. Global Calorimetry Conformal Regression",
        "",
        "| Regime | Marginal Coverage | Worst pT-Bin Coverage | Interval Width (GeV) | Under-Coverage Gap |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Pythia-like (Nominal) | {calorimetry_nominal['marginal_coverage']*100:.2f}% | {calorimetry_nominal['worst_bin_coverage']*100:.2f}% | {calorimetry_nominal['interval_width_gev']:.2f} | {calorimetry_nominal['undercoverage_gap']*100:.2f}% |",
        f"| Herwig-like (Unweighted) | {calorimetry_shifted['marginal_coverage']*100:.2f}% | {calorimetry_shifted['worst_bin_coverage']*100:.2f}% | {calorimetry_shifted['interval_width_gev']:.2f} | {calorimetry_shifted['undercoverage_gap']*100:.2f}% |",
        f"| Herwig-like (Weighted Recal.) | {calorimetry_weighted['marginal_coverage']*100:.2f}% | {calorimetry_weighted['worst_bin_coverage']*100:.2f}% | {calorimetry_weighted['interval_width_gev']:.2f} | {calorimetry_weighted['undercoverage_gap']*100:.2f}% |",
        "",
        "## 2. (pT, |eta|)-Stratified Mondrian & Multi-Generator / Pileup Stress Suite",
        "",
        "| Regime | Global Unw. Cov. | Mondrian Unw. Cov. | Mondrian High-pT Cov. | Mondrian Weighted Cov. | Mondrian Weighted Worst-Bin | Mean Width (GeV, Mondrian Wgt.) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for regime_key, label in (
        ("pythia_nominal", "Pythia-like (Nominal, <mu>=25)"),
        ("herwig_shifted", "Herwig-like (Cluster Shift, <mu>=25)"),
        ("sherpa_cluster_shifted", "Sherpa-like (ME+PS Recoil, <mu>=25)"),
        ("pythia_high_pileup", "Pythia High-Pileup (HL-LHC, <mu>=60)"),
    ):
        rs = stress_suite[regime_key]
        gu = rs["global_unweighted"]
        mu = rs["mondrian_unweighted"]
        mw = rs["mondrian_weighted"]
        md_lines.append(
            f"| {label} | {gu['marginal_coverage']*100:.2f}% | {mu['marginal_coverage']*100:.2f}% | "
            f"{mu['conditional_coverage_by_pt']['pt_400_plus']*100:.2f}% | {mw['marginal_coverage']*100:.2f}% | "
            f"{mw['worst_bin_coverage']*100:.2f}% | {mw['mean_interval_width_gev']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Boosted Jet Tagging Conformal Sets",
            "",
            f"- **Pythia-like Nominal**: coverage `{tagging_nominal['empirical_coverage']*100:.2f}%`, avg set size `{tagging_nominal['avg_set_size']:.3f}`, singleton rate `{tagging_nominal['singleton_rate']*100:.2f}%`",
            f"- **Herwig-like Shifted**: coverage `{tagging_shifted['empirical_coverage']*100:.2f}%`, avg set size `{tagging_shifted['avg_set_size']:.3f}`, singleton rate `{tagging_shifted['singleton_rate']*100:.2f}%`",
            "",
            "## 4. Label-Free Multi-Regime Shift Monitor",
            "",
            "| Comparison | Max PSI | Max KS | |eta| KS | Pileup W1 | Alert Level |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for comp_key, comp_label in (
        ("pythia_vs_pythia", "Pythia vs. Pythia"),
        ("pythia_vs_herwig", "Pythia vs. Herwig"),
        ("pythia_vs_sherpa", "Pythia vs. Sherpa"),
        ("pythia_vs_high_pileup", "Pythia vs. High-Pileup (<mu>=60)"),
    ):
        ms = multi_shift[comp_key]
        md_lines.append(
            f"| {comp_label} | {ms['max_psi']:.4f} | {ms['max_ks']:.4f} | "
            f"{ms['abs_eta_diagnostics']['ks']:.4f} | {ms['pileup_mu_wasserstein_1d']:.2f} | `{ms['alert_level']}` |"
        )
    md_lines.append("")

    summary_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(
        f"[Quark] seed={DEFAULT_SEED} | nominal_cov={calorimetry_nominal['marginal_coverage']:.4f} "
        f"| mondrian_pt400={mondrian_nominal['conditional_coverage_by_pt']['pt_400_plus']:.4f} "
        f"| herwig_cov={calorimetry_shifted['marginal_coverage']:.4f} | alert={shift_herwig.alert_level}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
