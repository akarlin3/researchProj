#!/usr/bin/env python3
"""Generate publication vector PDF figures for Vector from results/cp1_summary.json, cp2_sweep.json & empirical_summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CP1_JSON = ROOT / "results" / "cp1_summary.json"
CP2_JSON = ROOT / "results" / "cp2_sweep.json"
EMP_JSON = ROOT / "results" / "empirical_summary.json"
FIGS_DIR = ROOT / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_fig1_reporting_lag_coverage(cp1: dict, cp2: dict) -> Path:
    delays = np.asarray(cp2["axes"]["mean_delay_days"], dtype=float)
    curves = cp2["delay_curves"]
    nominal = float(cp1["metrics"]["nominal_coverage"])

    vir = matplotlib.colormaps["viridis"]
    c_aci = vir(0.15)
    c_static = vir(0.52)
    c_naive = vir(0.84)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # Panel (a): Nominal vs. realized surge coverage
    ax1.axhline(
        nominal,
        color="#333333",
        linestyle=":",
        linewidth=1.6,
        label=f"Nominal Target ($1 - \\alpha = {nominal:.2f}$)",
    )
    ax1.plot(
        delays,
        curves["aci_surge_cov"],
        marker="o",
        linewidth=2.3,
        markersize=6.0,
        color=c_aci,
        label="Nowcast + Regime-Aware ACI",
    )
    ax1.plot(
        delays,
        curves["static_surge_cov"],
        marker="s",
        linestyle="--",
        linewidth=2.1,
        markersize=5.8,
        color=c_static,
        label="Nowcast + Static Conformal",
    )
    ax1.plot(
        delays,
        curves["naive_surge_cov"],
        marker="^",
        linestyle="-.",
        linewidth=2.1,
        markersize=6.2,
        color=c_naive,
        label="Lag-Naive Preliminary Bands",
    )
    ax1.scatter(
        [4.6],
        [cp1["metrics"]["regime_aci_surge_cov"]],
        marker="D",
        s=52,
        color=c_aci,
        edgecolors="#111111",
        zorder=5,
        label="CP1 Benchmark ($4.6\\,\\mathrm{d}$)",
    )
    ax1.set_xlabel("Mean Reporting-Delay Lag $\\mu_d$ (days)")
    ax1.set_ylabel("Realized Surge-Window Coverage")
    ax1.set_title("(a) Surge Coverage Across Reporting Lags")
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xticks(delays)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc=(0.24, 0.48), frameon=True, facecolor="#f8f8f8", framealpha=0.95)

    # Panel (b): Normalized surge interval width (log scale)
    ax2.plot(
        delays,
        curves["aci_rel_width"],
        marker="o",
        linewidth=2.3,
        markersize=6.0,
        color=c_aci,
        label="Nowcast + Regime-Aware ACI",
    )
    ax2.plot(
        delays,
        curves["static_rel_width"],
        marker="s",
        linestyle="--",
        linewidth=2.1,
        markersize=5.8,
        color=c_static,
        label="Nowcast + Static Conformal",
    )
    ax2.plot(
        delays,
        curves["naive_rel_width"],
        marker="^",
        linestyle="-.",
        linewidth=2.1,
        markersize=6.2,
        color=c_naive,
        label="Lag-Naive Preliminary Bands",
    )
    ax2.set_yscale("log")
    ax2.set_xlabel("Mean Reporting-Delay Lag $\\mu_d$ (days)")
    ax2.set_ylabel("Normalized Surge Width $\\bar{W}_{\\mathrm{surge}} / \\bar{I}_{\\mathrm{surge}}$")
    ax2.set_title("(b) Adaptive Width Inflation vs. Naive Shrinkage")
    ax2.set_xticks(delays)
    ax2.set_ylim(0.013, 6.8)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc=(0.24, 0.55), frameon=True, facecolor="#f8f8f8", framealpha=0.95)

    fig.tight_layout()
    out = FIGS_DIR / "fig1_reporting_lag_coverage.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig2_asymmetric_intervention_regret(cp1: dict, cp2: dict) -> Path:
    delays = np.asarray(cp2["axes"]["mean_delay_days"], dtype=float)
    ratios = cp2["axes"]["loss_ratio"]
    naive_mat = np.asarray(cp2["matrices"]["naive_regret"], dtype=float)
    aci_mat = np.asarray(cp2["matrices"]["aci_regret"], dtype=float)
    bayes_mat = np.asarray(cp2["matrices"]["bayes_aci_regret"], dtype=float)

    regret_ratio = naive_mat / np.maximum(bayes_mat, 1e-8)
    log_ratio = np.log10(np.maximum(regret_ratio, 0.25))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    im = ax1.imshow(
        log_ratio.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    vmin, vmax = float(np.min(log_ratio)), float(np.max(log_ratio))
    mid = 0.5 * (vmin + vmax)
    for i in range(len(delays)):
        for j in range(len(ratios)):
            val = regret_ratio[i, j]
            txt = f"{val:.1f}x" if val < 100.0 else f"{val:.0f}x"
            color = "#111111" if log_ratio[i, j] > mid else "#ffffff"
            ax1.text(i, j, txt, ha="center", va="center", fontsize=9.0, color=color)

    ax1.set_xticks(np.arange(len(delays)))
    ax1.set_xticklabels([f"{d:.1f}" for d in delays])
    ax1.set_yticks(np.arange(len(ratios)))
    ax1.set_yticklabels([f"{r:g}:1" for r in ratios])
    ax1.set_xlabel("Mean Reporting-Delay Lag $\\mu_d$ (days)")
    ax1.set_ylabel("Asymmetric Overflow Loss Ratio $L_{\\mathrm{late}} / L_{\\mathrm{early}}$")
    ax1.set_title("(a) Regret Amplification ($R_{\\mathrm{naive}} / R_{\\mathrm{Bayes\\text{-}ACI}}$)")
    cbar = fig.colorbar(im, ax=ax1, pad=0.025)
    cbar.set_label("$\\log_{10}(R_{\\mathrm{naive}} / R_{\\mathrm{Bayes\\text{-}ACI}})$", fontsize=9.5)

    civ = matplotlib.colormaps["cividis"]
    sel_indices = [(0, 0.12), (2, 0.50), (4, 0.86)]
    for j_idx, c_pos in sel_indices:
        r_val = ratios[j_idx]
        col = civ(c_pos)
        ax2.plot(
            delays,
            naive_mat[:, j_idx],
            marker="^",
            linestyle="-",
            linewidth=2.0,
            markersize=5.5,
            color=col,
            label=f"Lag-Naive ($L_{{\\mathrm{{late}}}}/L_{{\\mathrm{{early}}}}={r_val:g}$)",
        )
        ax2.plot(
            delays,
            aci_mat[:, j_idx],
            marker="o",
            linestyle="--",
            linewidth=2.0,
            markersize=5.2,
            color=col,
            label=f"Regime ACI ($L_{{\\mathrm{{late}}}}/L_{{\\mathrm{{early}}}}={r_val:g}$)",
        )

    ax2.scatter(
        [4.6],
        [cp1["metrics"]["naive_regret"]],
        marker="D",
        s=46,
        color="#222222",
        zorder=6,
    )
    ax2.set_yscale("log")
    ax2.set_xlabel("Mean Reporting-Delay Lag $\\mu_d$ (days)")
    ax2.set_ylabel("Expected Policy Regret (log scale)")
    ax2.set_title("(b) Policy Regret vs. Lag & Tail Asymmetry")
    ax2.set_xticks(delays)
    ax2.set_ylim(0.025, 1600.0)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        facecolor="#f8f8f8",
        framealpha=0.94,
        labelspacing=0.28,
        borderpad=0.35,
    )

    fig.tight_layout()
    out = FIGS_DIR / "fig2_asymmetric_intervention_regret.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig3_empirical_benchmark(emp: dict) -> Path:
    """CP2b: real CDC ILINet reporting-lag revisions, coverage, and regret decomposition with 95% MBB CIs."""
    hl = emp["headline"]
    rev = emp["revision_by_lag"]
    cmap = matplotlib.colormaps["viridis"]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))

    # Panel (a): Real ILINet revisions with 95% moving-block bootstrap CIs
    ax = axes[0]
    lags = np.array([0, 1, 2, 4, 8])
    med = np.array([rev[f"lag{k}"]["median_ratio"] for k in lags])
    med_lo = np.array([rev[f"lag{k}"]["median_ratio_ci95_lo"] for k in lags])
    med_hi = np.array([rev[f"lag{k}"]["median_ratio_ci95_hi"] for k in lags])
    p05 = np.array([rev[f"lag{k}"]["p05_ratio"] for k in lags])
    w5 = np.array([rev[f"lag{k}"]["frac_within_5pct"] for k in lags])
    w5_lo = np.array([rev[f"lag{k}"]["frac_within_5pct_ci95_lo"] for k in lags])
    w5_hi = np.array([rev[f"lag{k}"]["frac_within_5pct_ci95_hi"] for k in lags])

    ax.fill_between(lags, p05, np.ones_like(med), color=cmap(0.35), alpha=0.20, lw=0, label="5th pct. to final")
    ax.errorbar(
        lags,
        med,
        yerr=[np.maximum(med - med_lo, 0.0), np.maximum(med_hi - med, 0.0)],
        fmt="o-",
        color=cmap(0.10),
        lw=1.8,
        ms=5.2,
        capsize=3.0,
        label="Median ratio (95% MBB CI)",
    )
    ax.errorbar(
        lags,
        w5,
        yerr=[np.maximum(w5 - w5_lo, 0.0), np.maximum(w5_hi - w5, 0.0)],
        fmt="s--",
        color=cmap(0.68),
        lw=1.5,
        ms=4.8,
        capsize=3.0,
        label="Within 5% of final (95% CI)",
    )
    ax.axhline(hl["syn_prelim_underreport"], color="#222222", ls=":", lw=1.2, label="Synthetic CP1 lag-0 ratio")
    ax.set_xlabel("Reporting Lag (weeks)")
    ax.set_ylabel("ILINet Count Ratio / Share")
    ax.set_xticks(lags)
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(a) Real ILINet Backfill Revisions")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#f8f8f8", framealpha=0.95)

    # Panel (b): 2-week-ahead coverage with 95% moving-block bootstrap CIs
    cov_names = ("naive_lag", "static_conformal", "regime_aci")
    cov_labels = ("Lag-naive", "Static conf.", "Regime ACI*")
    x = np.arange(len(cov_names))
    ax = axes[1]
    all_cov = np.array([hl[f"cov_{n}"] for n in cov_names])
    all_lo = np.array([hl[f"cov_ci_lo_{n}"] for n in cov_names])
    all_hi = np.array([hl[f"cov_ci_hi_{n}"] for n in cov_names])
    srg_cov = np.array([hl[f"surgecov_{n}"] for n in cov_names])
    srg_lo = np.array([hl[f"surgecov_ci_lo_{n}"] for n in cov_names])
    srg_hi = np.array([hl[f"surgecov_ci_hi_{n}"] for n in cov_names])

    ax.bar(
        x - 0.19,
        all_cov,
        0.36,
        yerr=[np.maximum(all_cov - all_lo, 0.0), np.maximum(all_hi - all_cov, 0.0)],
        color=cmap(0.22),
        capsize=3.2,
        error_kw={"elinewidth": 1.2, "ecolor": "#111111"},
        label="All weeks",
    )
    ax.bar(
        x + 0.19,
        srg_cov,
        0.36,
        yerr=[np.maximum(srg_cov - srg_lo, 0.0), np.maximum(srg_hi - srg_cov, 0.0)],
        color=cmap(0.74),
        capsize=3.2,
        error_kw={"elinewidth": 1.2, "ecolor": "#111111"},
        label="Surge weeks",
    )
    ax.axhline(hl["nominal_coverage"], color="#111111", ls="--", lw=1.2, label="Nominal 0.90")
    ax.set_xticks(x, cov_labels)
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Empirical Coverage (95% MBB CI)")
    ax.set_title(f"(b) {_horizon_label(hl)}-Week-Ahead Interval Coverage")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", fontsize=8.0, frameon=True, facecolor="#f8f8f8", ncol=3, columnspacing=0.7, handlelength=1.2)

    # Panel (c): Asymmetric regret decomposition (false mob + overflow) with total 95% MBB CI
    reg_names = ("naive_lag", "static_conformal", "regime_aci", "abstention_gated_aci")
    reg_labels = ("Lag-\nnaive", "Static\nconf.", "Regime\nACI", "Abstain\nACI")
    xr = np.arange(len(reg_names))
    ax = axes[2]
    fm = np.array([hl[f"false_mob_regret_{n}"] for n in reg_names])
    ov = np.array([hl[f"overflow_regret_{n}"] for n in reg_names])
    tot = np.array([hl[f"regret_{n}"] for n in reg_names])
    tot_lo = np.array([hl[f"regret_ci_lo_{n}"] for n in reg_names])
    tot_hi = np.array([hl[f"regret_ci_hi_{n}"] for n in reg_names])

    ax.bar(xr, fm, 0.56, color=cmap(0.42), label="False mobilization")
    ax.bar(
        xr,
        ov,
        0.56,
        bottom=fm,
        color=cmap(0.88),
        edgecolor="#222222",
        linewidth=0.5,
        label="Unmitigated overflow",
    )
    ax.errorbar(
        xr,
        tot,
        yerr=[np.maximum(tot - tot_lo, 0.0), np.maximum(tot_hi - tot, 0.0)],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.3,
        capsize=3.5,
        zorder=5,
        label="Total 95% MBB CI",
    )
    ax.set_xticks(xr, reg_labels)
    ax.set_ylim(0.0, 0.54)
    ax.set_ylabel("Mean Asymmetric Regret")
    ax.set_title("(c) Regret Decomposition (8.5:1 Loss)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#f8f8f8", framealpha=0.95)

    fig.tight_layout()
    out = FIGS_DIR / "fig3_empirical_benchmark.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig4_empirical_seasons_lags(emp: dict) -> Path:
    """Season-by-season coverage/completeness and reporting-lag regret sensitivity with 95% MBB CIs."""
    seasons = emp["per_season"]
    by_lag = emp["by_input_lag"]
    cmap = matplotlib.colormaps["viridis"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel (a): Season-by-season coverage vs. lag-0 reporting completeness
    s_labels = [s["season_label"] for s in seasons]
    xs = np.arange(len(s_labels))
    cov_n = [s["cov_naive_lag"] for s in seasons]
    cov_s = [s["cov_static_conformal"] for s in seasons]
    cov_a = [s["cov_regime_aci"] for s in seasons]
    lag0_r = [s["lag0_median_ratio"] for s in seasons]

    ax1.axhline(0.90, color="#333333", ls=":", lw=1.3, label="Nominal 0.90")
    ax1.plot(xs, cov_a, "o-", color=cmap(0.14), lw=2.1, ms=5.5, label="Regime ACI coverage")
    ax1.plot(xs, cov_s, "s--", color=cmap(0.50), lw=1.6, ms=4.8, label="Static conf. coverage")
    ax1.plot(xs, cov_n, "^-.", color=cmap(0.84), lw=1.9, ms=5.5, label="Lag-naive coverage")
    ax1.plot(xs, lag0_r, "D:", color="#666666", lw=1.4, ms=4.5, label="Lag-0 median ratio")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(s_labels, rotation=32, ha="right")
    ax1.set_ylabel("Empirical Coverage / Lag-0 Ratio")
    ax1.set_ylim(0.50, 1.05)
    ax1.set_title("(a) Season-by-Season Calibration (2011/12–2019/20)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#f8f8f8", framealpha=0.95, ncol=2, columnspacing=0.8)

    # Panel (b): Asymmetric regret across input reporting lags L in {0, 1, 2, 4} weeks with 95% MBB CIs
    lags = [0, 1, 2, 4]
    x_pos = np.arange(len(lags))
    offsets = {"naive_lag": -0.12, "static_conformal": -0.04, "regime_aci": 0.04, "abstention_gated_aci": 0.12}
    styles = {
        "naive_lag": ("^-.", cmap(0.84), "Lag-naive"),
        "static_conformal": ("s--", cmap(0.54), "Static conf."),
        "regime_aci": ("o-", cmap(0.30), "Regime ACI"),
        "abstention_gated_aci": ("D-", cmap(0.06), "Abstention-gated ACI"),
    }
    for rule in ("naive_lag", "static_conformal", "regime_aci", "abstention_gated_aci"):
        fmt, col, lab = styles[rule]
        vals = np.array([by_lag[f"lag{k}"][rule]["mean_regret"] for k in lags])
        los = np.array([by_lag[f"lag{k}"][rule]["mean_regret_ci95"][0] for k in lags])
        his = np.array([by_lag[f"lag{k}"][rule]["mean_regret_ci95"][1] for k in lags])
        ax2.errorbar(
            x_pos + offsets[rule],
            vals,
            yerr=[np.maximum(vals - los, 0.0), np.maximum(his - vals, 0.0)],
            fmt=fmt,
            color=col,
            lw=1.9,
            ms=5.5,
            capsize=3.0,
            label=lab,
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Lag {k}w\n($h_{{\\mathrm{{eff}}}}={k+2}$w)" for k in lags])
    ax2.set_ylabel("Mean Asymmetric Regret (95% MBB CI)")
    ax2.set_ylim(0.10, 0.56)
    ax2.set_title("(b) Decision Regret Across Input Reporting Lags")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="#f8f8f8", framealpha=0.95, ncol=2, columnspacing=0.8)

    fig.tight_layout()
    out = FIGS_DIR / "fig4_empirical_seasons_lags.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def _horizon_label(hl: dict) -> str:
    return str(int(hl["horizon_weeks"]))


def main() -> int:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads(CP1_JSON.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_JSON.read_text(encoding="utf-8"))
    emp = json.loads(EMP_JSON.read_text(encoding="utf-8"))
    f1 = make_fig1_reporting_lag_coverage(cp1, cp2)
    f2 = make_fig2_asymmetric_intervention_regret(cp1, cp2)
    f3 = make_fig3_empirical_benchmark(emp)
    f4 = make_fig4_empirical_seasons_lags(emp)
    print(
        f"Generated {f1.relative_to(ROOT)}, {f2.relative_to(ROOT)}, "
        f"{f3.relative_to(ROOT)}, and {f4.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
