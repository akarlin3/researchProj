#!/usr/bin/env python3
"""Deterministic figure generator for Project Quark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "navy": "#1D3557",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#595959",
}

STRESS_REGIMES = (
    ("pythia_nominal", "PYTHIA\n($\\langle\\mu\\rangle = 25$)"),
    ("herwig_shifted", "HERWIG\n($\\langle\\mu\\rangle = 25$)"),
    ("sherpa_cluster_shifted", "SHERPA\n($\\langle\\mu\\rangle = 25$)"),
    ("pythia_high_pileup", "High-Pileup\n($\\langle\\mu\\rangle = 60$)"),
)

SHIFT_COMPARISONS = (
    ("pythia_vs_pythia", "PYTHIA vs.\nPYTHIA"),
    ("pythia_vs_herwig", "PYTHIA vs.\nHERWIG"),
    ("pythia_vs_sherpa", "PYTHIA vs.\nSHERPA"),
    ("pythia_vs_high_pileup", "PYTHIA vs.\nHigh-Pileup"),
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.3,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.titlepad": 7.5,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_fig1_mondrian_calorimetry(payload: dict[str, Any], out_path: Path) -> None:
    """Plot (a) marginal vs. high-pT (pT >= 400 GeV) coverage and (b) mean interval width across regimes."""
    stress = payload["multi_generator_pileup_stress"]
    labels = [lbl for _, lbl in STRESS_REGIMES]
    x = np.arange(len(STRESS_REGIMES))

    gu_marg = [stress[k]["global_unweighted"]["marginal_coverage"] * 100.0 for k, _ in STRESS_REGIMES]
    gu_pt400 = [
        stress[k]["global_unweighted"]["conditional_coverage_by_pt"]["pt_400_plus"] * 100.0
        for k, _ in STRESS_REGIMES
    ]
    gw_marg = [stress[k]["global_weighted"]["marginal_coverage"] * 100.0 for k, _ in STRESS_REGIMES]
    gw_pt400 = [
        stress[k]["global_weighted"]["conditional_coverage_by_pt"]["pt_400_plus"] * 100.0
        for k, _ in STRESS_REGIMES
    ]
    mu_marg = [stress[k]["mondrian_unweighted"]["marginal_coverage"] * 100.0 for k, _ in STRESS_REGIMES]
    mu_pt400 = [
        stress[k]["mondrian_unweighted"]["conditional_coverage_by_pt"]["pt_400_plus"] * 100.0
        for k, _ in STRESS_REGIMES
    ]

    gu_w = [stress[k]["global_unweighted"]["interval_width_gev"] for k, _ in STRESS_REGIMES]
    gw_w = [stress[k]["global_weighted"]["interval_width_gev"] for k, _ in STRESS_REGIMES]
    mu_w = [stress[k]["mondrian_unweighted"]["mean_interval_width_gev"] for k, _ in STRESS_REGIMES]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.25))

    # Panel (a): 6-bar grouped comparison (solid = marginal, hatched = pT >= 400 GeV)
    w = 0.125
    ax1.axhline(90.0, color=PALETTE["gray"], linestyle="--", linewidth=1.4, label="Target 90% ($\\alpha = 0.10$)")
    ax1.bar(
        x - 2.5 * w,
        gu_marg,
        w,
        color=PALETTE["vermilion"],
        label="Unweighted global (marginal)",
    )
    ax1.bar(
        x - 1.5 * w,
        gu_pt400,
        w,
        color=PALETTE["vermilion"],
        alpha=0.52,
        hatch="///",
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label="Unweighted global ($p_T \\geq 400$ GeV)",
    )
    ax1.bar(
        x - 0.5 * w,
        gw_marg,
        w,
        color=PALETTE["blue"],
        label="Density-ratio weighted (marginal)",
    )
    ax1.bar(
        x + 0.5 * w,
        gw_pt400,
        w,
        color=PALETTE["blue"],
        alpha=0.52,
        hatch="///",
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label="Density-ratio weighted ($p_T \\geq 400$ GeV)",
    )
    ax1.bar(
        x + 1.5 * w,
        mu_marg,
        w,
        color=PALETTE["green"],
        label="$(p_T, |\\eta|)$-Mondrian (marginal)",
    )
    ax1.bar(
        x + 2.5 * w,
        mu_pt400,
        w,
        color=PALETTE["green"],
        alpha=0.55,
        hatch="///",
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label="$(p_T, |\\eta|)$-Mondrian ($p_T \\geq 400$ GeV)",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, ha="center")
    ax1.set_ylim(0.0, 142.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 90, 100])
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_title("(a) Marginal vs. High-$p_T$ ($p_T \\geq 400$ GeV) Coverage")
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.7,
        columnspacing=0.80,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel (b): Mean interval width (GeV)
    wb = 0.24
    ax2.bar(x - wb, gu_w, wb, color=PALETTE["vermilion"], label="Unweighted global")
    ax2.bar(x, gw_w, wb, color=PALETTE["blue"], label="Density-ratio weighted")
    ax2.bar(x + wb, mu_w, wb, color=PALETTE["green"], label="$(p_T, |\\eta|)$-Mondrian")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, ha="center")
    ax2.set_ylim(0.0, 108.0)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylabel("Mean Interval Width (GeV)")
    ax2.set_title("(b) Calorimetry Conformal Interval Width")
    ax2.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.3,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig2_shift_diagnostics(payload: dict[str, Any], out_path: Path) -> None:
    """Plot (a) label-free Max PSI and Max KS vs thresholds and (b) barrel vs forward energy W1 drift."""
    ms = payload["multi_regime_shift_monitor"]
    labels = [lbl for _, lbl in SHIFT_COMPARISONS]
    x = np.arange(len(SHIFT_COMPARISONS))

    max_psi = [ms[k]["max_psi"] for k, _ in SHIFT_COMPARISONS]
    max_ks = [ms[k]["max_ks"] for k, _ in SHIFT_COMPARISONS]
    w1_central = [
        ms[k]["eta_stratified_shift"]["central"]["pred_energy_w1_gev"] for k, _ in SHIFT_COMPARISONS
    ]
    w1_forward = [
        ms[k]["eta_stratified_shift"]["forward"]["pred_energy_w1_gev"] for k, _ in SHIFT_COMPARISONS
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.20))

    # Panel (a): Label-free Max PSI and Max KS on log scale with 0.15 and 0.12 thresholds
    w = 0.30
    ax1.bar(x - 0.5 * w, max_psi, w, color=PALETTE["navy"], label="Max PSI")
    ax1.bar(x + 0.5 * w, max_ks, w, color=PALETTE["orange"], label="Max KS")
    ax1.axhline(
        0.15,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.5,
        label="PSI alert threshold (0.15)",
    )
    ax1.axhline(
        0.12,
        color=PALETTE["purple"],
        linestyle=":",
        linewidth=1.6,
        label="KS alert threshold (0.12)",
    )
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, ha="center")
    ax1.set_ylim(0.015, 14.0)
    ax1.set_ylabel("Shift Statistic (Log Scale)")
    ax1.set_title("(a) Label-Free Shift Monitor (Max PSI & Max KS)")
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.9,
        columnspacing=0.85,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel (b): Central barrel (|eta| < 0.45) vs forward (|eta| >= 0.45) energy W1 drift
    ax2.bar(
        x - 0.5 * w,
        w1_central,
        w,
        color=PALETTE["sky"],
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label="Central barrel ($|\\eta| < 0.45$)",
    )
    ax2.bar(
        x + 0.5 * w,
        w1_forward,
        w,
        color=PALETTE["purple"],
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label="Forward region ($|\\eta| \\geq 0.45$)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, ha="center")
    ax2.set_ylim(0.0, 44.0)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_ylabel("Predicted Energy $W_1$ Drift (GeV)")
    ax2.set_title("(b) Barrel vs. Forward Calorimeter Energy Drift")
    ax2.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.3,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def generate_all_figures(metrics_path: Path, figures_dir: Path) -> list[Path]:
    _configure_style()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    figures_dir.mkdir(parents=True, exist_ok=True)

    f1 = figures_dir / "fig1_mondrian_calorimetry.pdf"
    f2 = figures_dir / "fig2_shift_diagnostics.pdf"

    plot_fig1_mondrian_calorimetry(payload, f1)
    plot_fig2_shift_diagnostics(payload, f2)
    return [f1, f2]


def main() -> int:
    quark_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate publication-grade vector PDF figures for Project Quark."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=quark_root / "results" / "quark_metrics.json",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=quark_root / "figures",
    )
    args = parser.parse_args()

    paths = generate_all_figures(args.metrics, args.figures_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
