"""CP3 -- regenerate the benchmark figures (vector PDF, deterministic from seed).

Reuses the cached predictions and the arm constructors from benchmark.py /
conditional.py so every figure traces to the same numbers as the CP1/CP2
printouts. Writes into gauge/figures/.

Run:  python scripts/make_figures.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gauge.baselines import build_predictions, PARAM_NAMES
from gauge.benchmark import evaluate, DISPLAY_SCALE
from gauge.conformal import interval_width, empirical_coverage
from gauge.conditional import (_arms_for_param, continuous_dstar_diagnostics,
                               write_continuous_dstar_report,
                               make_continuous_dstar_figure)
from gauge.plot_style import apply_mrm_style, save_dual_pdf

FIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gauge", "figures")
REP_ALPHA = 0.10
PARAM_LABEL = ("D", "D*", "f")


def fig_coverage_vs_nominal(R, arms, M):
    apply_mrm_style(plt, base=10.5)
    alphas = sorted(R["meta"]["alphas"])
    nominal = [1 - a for a in alphas]
    show = [("raw:MDN-DeepEnsemble", "raw MDN", "o", "-"),
            ("raw:Bayesian-MCMC", "raw Bayesian", "^", "-"),
            ("conformal:CQR-HGB", "conformal (CQR)", "s", "--"),
            ("conformalized:MDN-DeepEnsemble", "conformalized MDN", "D", "-.")]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4))
    for j, ax in enumerate(axes):
        ax.plot([0.6, 1.0], [0.6, 1.0], color="k", lw=1.2, ls=":",
                label="ideal (y=x)")
        for arm, lab, mk, ls in show:
            cov = [M[(arm, j, a)]["coverage"] for a in alphas]
            ax.plot(nominal, cov, marker=mk, ms=5.0, lw=1.9, ls=ls, label=lab)
        ax.set_title(f"{PARAM_LABEL[j]}: realized vs. nominal", fontsize=11.5)
        ax.set_xlabel(r"Nominal coverage ($1 - \alpha$)", fontsize=10.5)
        ax.set_ylabel("Realized coverage", fontsize=10.5)
        ax.set_xlim(0.65, 0.97)
        ax.set_ylim(0.4, 1.0)
        ax.grid(alpha=0.28)
        if j == 0:
            ax.legend(fontsize=9.5, loc="lower right")
    fig.suptitle("Marginal vs. nominal coverage across parameters and UQ methods",
                 fontsize=12.0, y=1.02)
    fig.tight_layout()
    save_dual_pdf(fig, "coverage_vs_nominal.pdf", fig_dir=FIG_DIR)


def fig_sharpness_vs_snr(R, arms):
    apply_mrm_style(plt, base=10.5)
    a = REP_ALPHA
    snr_levels = sorted(set(int(s) for s in R["meta"]["snr_grid"]))
    test_snr = R["test_snr"]
    show = [("raw:MDN-DeepEnsemble", "raw MDN", "o"),
            ("conformal:CQR-HGB", "conformal (CQR)", "s"),
            ("conformalized:MDN-DeepEnsemble", "conformalized MDN", "D")]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4))
    for j, ax in enumerate(axes):
        for arm, lab, mk in show:
            lo, hi = arms[arm](j, a)
            w = interval_width(lo, hi) * DISPLAY_SCALE[j]
            med = [np.median(w[test_snr == s]) for s in snr_levels]
            ax.plot(snr_levels, med, marker=mk, ms=5.0, lw=1.9, label=lab)
        ax.set_title(f"{PARAM_LABEL[j]} interval width ($\\alpha={a}$)", fontsize=11.5)
        ax.set_xlabel(r"SNR ($b=0$)", fontsize=10.5)
        units = r"$10^{-3}\ \mathrm{mm}^2/\mathrm{s}$" if j < 2 else "fraction"
        ax.set_ylabel(f"Median width ({units})", fontsize=10.5)
        ax.set_xscale("log")
        ax.grid(alpha=0.28)
        if j == 0:
            ax.legend(fontsize=9.5, loc="upper right")
    fig.suptitle("Median interval width vs. SNR across parameters and UQ methods",
                 fontsize=12.0, y=1.02)
    fig.tight_layout()
    save_dual_pdf(fig, "sharpness_vs_snr.pdf", fig_dir=FIG_DIR)


def fig_conditional_heatmap(R):
    apply_mrm_style(plt, base=10.5)
    a = REP_ALPHA
    snr_levels = sorted(set(int(s) for s in R["meta"]["snr_grid"]))
    test_snr = R["test_snr"]
    arms = _arms_for_param(R, 1, a)            # D* parameter
    dstar = R["test_true"][:, 1]
    edges = np.quantile(dstar, [1 / 3, 2 / 3])
    regime = np.digitize(dstar, edges)
    reg_names = ["Low $D^*$", "Mid $D^*$", "High $D^*$"]
    panels = ["raw-MDN", "CQR (plain)", "CQR (Mondrian/SNR)", "conformalized-MDN"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    for ax, name in zip(axes.ravel(), panels):
        lo, hi = arms[name]
        grid = np.full((3, len(snr_levels)), np.nan)
        for rg in range(3):
            for ci, s in enumerate(snr_levels):
                m = (regime == rg) & (test_snr == s)
                if m.sum():
                    grid[rg, ci] = empirical_coverage(lo[m], hi[m], dstar[m])
        im = ax.imshow(grid, vmin=0.70, vmax=1.0, cmap="RdYlGn", aspect="auto")
        for rg in range(3):
            for ci in range(len(snr_levels)):
                val = grid[rg, ci]
                txt_col = "white" if val < 0.74 else "black"
                ax.text(ci, rg, f"{val:.2f}", ha="center", va="center",
                        fontsize=10.0, fontweight="semibold", color=txt_col)
        ax.set_xticks(range(len(snr_levels)))
        ax.set_xticklabels([f"{s}" for s in snr_levels], fontsize=9.8)
        ax.set_xlabel("Nominal SNR ($b=0$)", fontsize=10.0)
        ax.set_yticks(range(3))
        ax.set_yticklabels(reg_names, fontsize=10.0)
        ax.set_title(f"{name} ($D^*$, nominal {1-a:.2f})", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 0.91, 0.95])
    cax = fig.add_axes([0.925, 0.14, 0.02, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"Realized $D^*$ conditional coverage (nominal = 0.90)", fontsize=10.5)
    fig.suptitle(r"Stratified $D^*$ conditional coverage across SNR and true-$D^*$ terciles",
                 fontsize=12.0, y=0.985)
    save_dual_pdf(fig, "conditional_coverage_heatmap.pdf", fig_dir=FIG_DIR)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    apply_mrm_style(plt, base=10.5)
    R = build_predictions(force=os.environ.get("GAUGE_FORCE") == "1")
    arms, M = evaluate(R)
    fig_coverage_vs_nominal(R, arms, M)
    fig_sharpness_vs_snr(R, arms)
    fig_conditional_heatmap(R)
    diag = continuous_dstar_diagnostics(R, a=REP_ALPHA)
    write_continuous_dstar_report(diag)
    make_continuous_dstar_figure(diag, fig_dir=FIG_DIR)
    print("figures written to", FIG_DIR)
    for f in sorted(os.listdir(FIG_DIR)):
        print("  ", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
