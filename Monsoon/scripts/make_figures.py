#!/usr/bin/env python3
"""Deterministic figure generator for Project Monsoon."""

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

BASIN_ORDER = (
    "USGS-03460000",
    "USGS-06191500",
    "USGS-09498500",
    "USGS-11266500",
)

BASIN_SHORT = (
    "NC\nPluvial",
    "MT\nSnow",
    "AZ\nArid",
    "CA\nSierra",
)

BASIN_LABELS = (
    "NC Pluvial\n03460000",
    "MT Snow\n06191500",
    "AZ Arid\n09498500",
    "CA Sierra\n11266500",
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.2,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.titlepad": 7.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.1,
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


def plot_fig1_cross_scale_and_regimes(
    live: dict[str, Any],
    fix: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot (a) cross-scale e-folding memory, (b) causal regime shares, and (c) EWS vs self-healing."""
    cs_live = live["cross_scale_dynamics"]
    cs_fix = fix["cross_scale_dynamics"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.15))

    # Panel A: Cross-scale e-folding memory cascade across 4 basins + pooled + fixture
    groups = [*BASIN_SHORT, "Pooled\n4-Basin", "Synth.\nFixture"]
    x = np.arange(len(groups))
    w = 0.20

    precip_m = [
        cs_live["by_basin"][b]["fine_scale_forcing"]["precip_efolding_months"] for b in BASIN_ORDER
    ] + [
        cs_live["fine_scale_forcing"]["precip_efolding_months"],
        cs_fix["fine_scale_forcing"]["precip_efolding_months"],
    ]
    stor_m = [
        cs_live["by_basin"][b]["subsurface_storage_memory"]["storage_efolding_months"] for b in BASIN_ORDER
    ] + [
        cs_live["subsurface_storage_memory"]["storage_efolding_months"],
        cs_fix["subsurface_storage_memory"]["storage_efolding_months"],
    ]
    runoff_m = [
        cs_live["by_basin"][b]["basin_scale_summaries"]["runoff_efolding_months"] for b in BASIN_ORDER
    ] + [
        cs_live["basin_scale_summaries"]["runoff_efolding_months"],
        cs_fix["basin_scale_summaries"]["runoff_efolding_months"],
    ]
    drought_m = [
        cs_live["by_basin"][b]["basin_scale_summaries"]["drought_index_efolding_months"] for b in BASIN_ORDER
    ] + [
        cs_live["basin_scale_summaries"]["drought_index_efolding_months"],
        cs_fix["basin_scale_summaries"]["drought_index_efolding_months"],
    ]

    ax1.bar(x - 1.5 * w, precip_m, w, color=PALETTE["sky"], label="Precipitation ($P$)")
    ax1.bar(x - 0.5 * w, stor_m, w, color=PALETTE["green"], label="Soil storage ($S$)")
    ax1.bar(x + 0.5 * w, runoff_m, w, color=PALETTE["blue"], label="Runoff ($Q_z$)")
    ax1.bar(x + 1.5 * w, drought_m, w, color=PALETTE["orange"], label="Drought index (PHDI)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.6, ha="center")
    ax1.set_ylim(0.0, 34.5)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    ax1.set_ylabel("E-Folding Persistence (Months)")
    ax1.set_title("(a) Cross-Scale Memory Cascade")
    ax1.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        columnspacing=0.85,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel B: Causal regime composition & 3M transition window share
    reg_by_b = live["regime_dynamics"]["by_basin"]
    xb = np.arange(len(BASIN_ORDER))
    wb = 0.48
    drought_pct = np.array([reg_by_b[b]["regime_counts"]["drought_dry"] / 2.4 for b in BASIN_ORDER])
    normal_pct = np.array([reg_by_b[b]["regime_counts"]["normal_baseline"] / 2.4 for b in BASIN_ORDER])
    wet_pct = np.array([reg_by_b[b]["regime_counts"]["wet_surge"] / 2.4 for b in BASIN_ORDER])
    whip_pct = np.array([reg_by_b[b]["regime_counts"]["whiplash_transition"] / 2.4 for b in BASIN_ORDER])
    trans_pct = np.array([reg_by_b[b]["transition_window_fraction"] * 100.0 for b in BASIN_ORDER])

    ax2.bar(xb, drought_pct, wb, color=PALETTE["vermilion"], label="Drought dry")
    ax2.bar(xb, normal_pct, wb, bottom=drought_pct, color=PALETTE["sky"], label="Normal baseline")
    ax2.bar(xb, wet_pct, wb, bottom=drought_pct + normal_pct, color=PALETTE["blue"], label="Wet surge")
    ax2.bar(
        xb,
        whip_pct,
        wb,
        bottom=drought_pct + normal_pct + wet_pct,
        color=PALETTE["purple"],
        label="Whiplash transition",
    )
    ax2.plot(
        xb,
        trans_pct,
        marker="D",
        linewidth=1.9,
        color=PALETTE["navy"],
        label="3M transition share",
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(BASIN_SHORT, fontsize=7.6, ha="center")
    ax2.set_ylim(0.0, 162.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Share of Basin-Months (%)")
    ax2.set_title("(b) Causal Regimes & Transition Windows")
    ax2.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.9,
        columnspacing=0.80,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel C: EWS hit rate vs false-alarm rate & self-healing excursions
    pb = live["per_basin_summary"]
    ews_live = live["early_warning_signals"]["transient_vs_transition_audit"]
    ews_fix = fix["early_warning_signals"]["transient_vs_transition_audit"]

    c_labels = [*BASIN_SHORT, "Pooled\n4-Basin", "Synth.\nFixture"]
    xc = np.arange(len(c_labels))
    wc = 0.28
    hit_rates = [pb[b]["ews_hit_rate"] * 100.0 for b in BASIN_ORDER] + [
        ews_live["ews_transition_hit_rate"] * 100.0,
        ews_fix["ews_transition_hit_rate"] * 100.0,
    ]
    fa_rates = [pb[b]["ews_false_alarm_rate"] * 100.0 for b in BASIN_ORDER] + [
        ews_live["ews_false_alarm_rate"] * 100.0,
        ews_fix["ews_false_alarm_rate"] * 100.0,
    ]

    ax3.bar(xc - 0.5 * wc, hit_rates, wc, color=PALETTE["green"], label="EWS transition hit rate")
    ax3.bar(xc + 0.5 * wc, fa_rates, wc, color=PALETTE["orange"], label="EWS false-alarm rate")
    ax3.axhline(
        ews_live["self_healing_fraction"] * 100.0,
        color=PALETTE["purple"],
        linestyle="--",
        linewidth=1.5,
        label=f"Pooled self-healing blips ({ews_live['self_healing_fraction']*100:.1f}%)",
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(c_labels, fontsize=7.6, ha="center")
    ax3.set_ylim(0.0, 86.0)
    ax3.set_yticks([0, 15, 30, 45, 60])
    ax3.set_ylabel("Rate (%)")
    ax3.set_title("(c) Early-Warning Hit vs. False-Alarm Rate")
    ax3.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig2_identifiability_and_neff(
    live: dict[str, Any],
    fix: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot (a) regime aliasing & boundary railing, (b) per-basin conditioning & railing, and (c) n_eff collapse."""
    ident = live["identifiability"]
    rail = ident["boundary_railing"]
    pb = live["per_basin_summary"]
    m_live = live["metrics"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.25))

    # Panel A: Regime-conditioned storage-recession aliasing & boundary-railing rate
    reg_keys = ["drought_dry", "normal_baseline", "wet_surge", "whiplash_transition", "overall"]
    reg_labels = ["Drought\ndry", "Normal\nbaseline", "Wet\nsurge", "Whiplash\ntrans.", "Pooled\noverall"]
    xr = np.arange(len(reg_keys))
    wr = 0.34

    alias_vals = [
        ident["by_regime"][k]["storage_recession_aliasing_ratio"]
        if k != "overall"
        else ident["overall"]["storage_recession_aliasing_ratio"]
        for k in reg_keys
    ]
    rail_vals = [
        rail["railing_rate_by_regime"][k] * 100.0
        if k != "overall"
        else rail["overall_any_railing_rate"] * 100.0
        for k in reg_keys
    ]

    ax1.bar(xr - 0.5 * wr, alias_vals, wr, color=PALETTE["blue"], label="Storage-recession aliasing")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    ax1_r.bar(xr + 0.5 * wr, rail_vals, wr, color=PALETTE["vermilion"], alpha=0.88, label="Boundary-railing rate (%)")

    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels, fontsize=7.5, ha="center")
    ax1.set_ylim(0.0, 3.45)
    ax1.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax1.set_ylabel("Unit-Normalized Aliasing Ratio", color=PALETTE["blue"])
    ax1_r.set_ylim(0.0, 55.0)
    ax1_r.set_yticks([0, 10, 20, 30, 40])
    ax1_r.set_ylabel("18M Boundary-Railing Rate (%)", color=PALETTE["vermilion"], labelpad=6.0)
    ax1.set_title("(a) Drought Aliasing & KKT Railing")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel B: Per-basin Jacobian conditioning & boundary-railing rate
    xb = np.arange(len(BASIN_ORDER))
    wb = 0.26
    cond_b = [pb[b]["jacobian_condition_number"] for b in BASIN_ORDER]
    alias_b = [pb[b]["drought_aliasing_ratio"] for b in BASIN_ORDER]
    rail_b = [pb[b]["boundary_railing_rate"] * 100.0 for b in BASIN_ORDER]

    ax2.bar(xb - wb, cond_b, wb, color=PALETTE["navy"], label="Jacobian $\\kappa(J)$")
    ax2.bar(xb, alias_b, wb, color=PALETTE["sky"], label="Drought aliasing ($\\times$)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.bar(xb + wb, rail_b, wb, color=PALETTE["purple"], label="Bound-railing (%)")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(BASIN_LABELS, fontsize=7.4, ha="center")
    ax2.set_ylim(0.0, 16.2)
    ax2.set_yticks([0, 3, 6, 9, 12])
    ax2.set_ylabel("Condition Number / Aliasing", color=PALETTE["navy"])
    ax2_r.set_ylim(0.0, 108.0)
    ax2_r.set_yticks([0, 20, 40, 60, 80])
    ax2_r.set_ylabel("Boundary-Railing Rate (%)", color=PALETTE["purple"], labelpad=6.0)
    ax2.set_title("(b) Basin Conditioning vs. Railing")

    hb1, lb1 = ax2.get_legend_handles_labels()
    hb2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        hb1 + hb2,
        lb1 + lb2,
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel C: Ensemble independence n_eff (/20) and spread-skill ratio across slices
    slice_specs = [
        ("Pooled\n4-Basin", m_live["overall"]),
        ("Steady\nRegime", m_live["by_transition_status"]["steady_regime"]),
        ("3M Trans.\nWindow", m_live["by_transition_status"]["transition_window"]),
        ("Drought\nDry", m_live["by_regime"]["drought_dry"]),
        ("Whiplash\nTrans.", m_live["by_regime"]["whiplash_transition"]),
        ("Synth.\nFixture", fix["metrics"]["overall"]),
    ]
    xs = np.arange(len(slice_specs))
    ws = 0.34
    neff_vals = [s[1]["n_eff"] for s in slice_specs]
    ssr_vals = [s[1]["spread_skill_ratio"] for s in slice_specs]

    ax3.bar(xs - 0.5 * ws, neff_vals, ws, color=PALETTE["green"], label="$n_{\\mathrm{eff}}$ (nominal $M = 20$)")
    ax3.bar(xs + 0.5 * ws, ssr_vals, ws, color=PALETTE["orange"], label="Spread-skill ratio")
    ax3.axhline(1.0, color=PALETTE["gray"], linestyle=":", linewidth=1.4, label="Unit reference (1.0)")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([s[0] for s in slice_specs], fontsize=7.3, ha="center")
    ax3.set_ylim(0.0, 2.72)
    ax3.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax3.set_ylabel("Effective Size ($n_{\\mathrm{eff}}$) / Spread-Skill")
    ax3.set_title("(c) Correlated Ensemble Collapse ($n_{\\mathrm{eff}}$)", fontsize=9.3)
    ax3.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=3.2)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig3_interval_and_tail_calibration(
    live: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 4-way OOS (a) 80% coverage, (b) z>=1.35 log loss, and (c) z>=1.35 ECE across 1M-12M horizons."""
    arms = live["delayed_feedback_recalibration"]["strategies"]
    horizons = ["1M", "3M", "6M", "12M"]
    hx = np.array([1, 3, 6, 12], dtype=np.float64)

    specs = [
        ("unadjusted_ensemble", "Unadjusted ensemble", PALETTE["vermilion"], "o", "-"),
        ("causal_pooled_conformal", "Causal pooled conformal", PALETTE["orange"], "d", "-."),
        ("causal_regime_aware", "Causal regime-aware", PALETTE["blue"], "^", "--"),
        ("causal_tail_calibrated", "Dedicated tail-calibrated", PALETTE["green"], "s", "-"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.10))

    # Panel A: 80% Interval Coverage across Lead Horizons
    ax1.axhline(80.0, color=PALETTE["gray"], linestyle=":", linewidth=1.5, label="Nominal 80% target")
    for key, label, col, mk, ls in specs:
        vals = [arms[key]["by_horizon"][h]["empirical_coverage"] * 100.0 for h in horizons]
        ax1.plot(hx, vals, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=label)
    ax1.set_xticks(hx)
    ax1.set_xticklabels(horizons)
    ax1.set_ylim(35.0, 129.0)
    ax1.set_yticks([40, 55, 70, 80, 95])
    ax1.set_xlabel("Forecast Lead Horizon (Months)")
    ax1.set_ylabel("Empirical 80% Coverage (%)")
    ax1.set_title("(a) 80% Interval Coverage vs. Lag")
    ax1.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel B: Extreme-Tail (z >= 1.35) Log Loss across Lead Horizons
    for key, label, col, mk, ls in specs:
        vals = [arms[key]["by_horizon"][h]["log_loss"] for h in horizons]
        ax2.plot(hx, vals, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=label)
    ax2.set_xticks(hx)
    ax2.set_xticklabels(horizons)
    ax2.set_ylim(0.30, 0.96)
    ax2.set_yticks([0.35, 0.45, 0.55, 0.65, 0.75])
    ax2.set_xlabel("Forecast Lead Horizon (Months)")
    ax2.set_ylabel("Flood-Tail Log Loss ($z \\geq 1.35$)")
    ax2.set_title("(b) Flood-Tail Log Loss vs. Lag")
    ax2.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel C: Extreme-Tail (z >= 1.35) ECE across Lead Horizons
    for key, label, col, mk, ls in specs:
        vals = [arms[key]["by_horizon"][h]["ece"] for h in horizons]
        ax3.plot(hx, vals, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=label)
    ax3.set_xticks(hx)
    ax3.set_xticklabels(horizons)
    ax3.set_ylim(0.015, 0.255)
    ax3.set_yticks([0.02, 0.06, 0.10, 0.14, 0.18])
    ax3.set_xlabel("Forecast Lead Horizon (Months)")
    ax3.set_ylabel("Flood-Tail ECE ($z \\geq 1.35$)")
    ax3.set_title("(c) Flood-Tail Calibration Error (ECE)")
    ax3.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_fig4_basin_panel_synthesis(
    live: dict[str, Any],
    fix: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot per-basin + fixture (a) 80% coverage recovery, (b) tail log-loss reduction, and (c) signed bias."""
    pb = live["per_basin_summary"]
    f_raw = fix["delayed_feedback_recalibration"]["strategies"]["unadjusted_ensemble"]["overall"]
    f_tail = fix["delayed_feedback_recalibration"]["strategies"]["causal_tail_calibrated"]["overall"]

    labels = [*BASIN_LABELS, "Synth.\nFixture"]
    x = np.arange(len(labels))
    w = 0.32

    cov_raw = [pb[b]["unadjusted_cov_80"] * 100.0 for b in BASIN_ORDER] + [f_raw["empirical_coverage"] * 100.0]
    cov_cal = [pb[b]["tail_calibrated_cov_80"] * 100.0 for b in BASIN_ORDER] + [f_tail["empirical_coverage"] * 100.0]

    ll_raw = [pb[b]["unadjusted_log_loss"] for b in BASIN_ORDER] + [f_raw["log_loss"]]
    ll_cal = [pb[b]["tail_calibrated_log_loss"] for b in BASIN_ORDER] + [f_tail["log_loss"]]

    bias_raw = [pb[b]["unadjusted_signed_prob_bias"] for b in BASIN_ORDER] + [f_raw["signed_probability_bias"]]
    bias_cal = [pb[b]["tail_calibrated_signed_prob_bias"] for b in BASIN_ORDER] + [f_tail["signed_probability_bias"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.10))

    # Panel A: Per-Basin 80% Interval Coverage Recovery
    ax1.axhline(80.0, color=PALETTE["gray"], linestyle="--", linewidth=1.4, label="Nominal 80% target")
    ax1.bar(x - 0.5 * w, cov_raw, w, color=PALETTE["vermilion"], label="Unadjusted 80% cov.")
    ax1.bar(x + 0.5 * w, cov_cal, w, color=PALETTE["green"], label="Tail-calibrated 80% cov.")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3, ha="center")
    ax1.set_ylim(0.0, 130.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Empirical 80% Coverage (%)")
    ax1.set_title("(a) Per-Basin 80% Coverage Recovery")
    ax1.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=7.1,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel B: Per-Basin Tail Log Loss (z >= 1.35)
    ax2.bar(x - 0.5 * w, ll_raw, w, color=PALETTE["vermilion"], label="Unadjusted ensemble")
    ax2.bar(x + 0.5 * w, ll_cal, w, color=PALETTE["green"], label="Dedicated tail-calibrated")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.3, ha="center")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax2.set_ylabel("Flood-Tail Log Loss ($z \\geq 1.35$)")
    ax2.set_title("(b) Per-Basin Tail Log-Loss Reduction")
    ax2.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        fontsize=7.1,
        handletextpad=0.45,
        borderpad=0.40,
    )

    # Panel C: Per-Basin Signed Tail Probability Bias
    ax3.axhline(0.0, color=PALETTE["gray"], linestyle=":", linewidth=1.4, label="Unbiased (0.00)")
    ax3.bar(x - 0.5 * w, bias_raw, w, color=PALETTE["vermilion"], label="Unadjusted ensemble")
    ax3.bar(x + 0.5 * w, bias_cal, w, color=PALETTE["green"], label="Dedicated tail-calibrated")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.3, ha="center")
    ax3.set_ylim(-0.175, 0.135)
    ax3.set_yticks([-0.15, -0.10, -0.05, 0.00, 0.05])
    ax3.set_ylabel("Signed Tail Bias ($z \\geq 1.35$, $\\bar{p} - \\bar{y}$)")
    ax3.set_title("(c) Elimination of Flood-Tail Under-Bias")
    ax3.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        fontsize=7.0,
        handletextpad=0.45,
        borderpad=0.40,
    )

    fig.tight_layout(pad=1.1, w_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def generate_all_figures(
    live_metrics_path: Path,
    fixture_metrics_path: Path,
    figures_dir: Path,
) -> list[Path]:
    _configure_style()
    live = json.loads(live_metrics_path.read_text(encoding="utf-8"))
    fix = json.loads(fixture_metrics_path.read_text(encoding="utf-8"))
    figures_dir.mkdir(parents=True, exist_ok=True)

    f1 = figures_dir / "fig1_cross_scale_and_regimes.pdf"
    f2 = figures_dir / "fig2_identifiability_and_neff.pdf"
    f3 = figures_dir / "fig3_interval_and_tail_calibration.pdf"
    f4 = figures_dir / "fig4_basin_panel_synthesis.pdf"

    plot_fig1_cross_scale_and_regimes(live, fix, f1)
    plot_fig2_identifiability_and_neff(live, fix, f2)
    plot_fig3_interval_and_tail_calibration(live, f3)
    plot_fig4_basin_panel_synthesis(live, fix, f4)
    return [f1, f2, f3, f4]


def main() -> int:
    monsoon_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate publication-grade vector PDF figures for Project Monsoon."
    )
    parser.add_argument(
        "--live-metrics",
        type=Path,
        default=monsoon_root / "results" / "monsoon_live_metrics.json",
    )
    parser.add_argument(
        "--fixture-metrics",
        type=Path,
        default=monsoon_root / "results" / "monsoon_metrics.json",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=monsoon_root / "figures",
    )
    args = parser.parse_args()

    paths = generate_all_figures(args.live_metrics, args.fixture_metrics, args.figures_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
