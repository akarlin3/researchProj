#!/usr/bin/env python3
"""Render Compass v1.0.0 colorblind-safe vector PDF figures into results/figs/."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "compass_metrics.json"
FIG_DIR = ROOT / "results" / "figs"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _render_fig1_budget_pareto(data: dict) -> None:
    cmap = plt.get_cmap("viridis")
    colors = {
        "uniform_grid": cmap(0.10),
        "clinical_osipi": cmap(0.35),
        "static_crlb_optimal": cmap(0.58),
        "compass_gaussian_naive": cmap(0.76),
        "compass_rician": cmap(0.94),
    }
    labels = {
        "uniform_grid": "Uniform Grid",
        "clinical_osipi": "Clinical OSIPI",
        "static_crlb_optimal": "Static CRLB-Optimal",
        "compass_gaussian_naive": "Compass Gaussian-Naive",
        "compass_rician": "Compass Rician (v1.0)",
    }
    markers = {
        "uniform_grid": "s",
        "clinical_osipi": "^",
        "static_crlb_optimal": "d",
        "compass_gaussian_naive": "v",
        "compass_rician": "o",
    }
    linestyles = {
        "uniform_grid": "-",
        "clinical_osipi": "-",
        "static_crlb_optimal": "-",
        "compass_gaussian_naive": "--",
        "compass_rician": "-",
    }

    budgets = np.array(data["budget_grid"], dtype=np.float64)
    k_keys = [f"k_{int(k):02d}" for k in budgets]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), constrained_layout=True)
    order = (
        "uniform_grid",
        "clinical_osipi",
        "static_crlb_optimal",
        "compass_gaussian_naive",
        "compass_rician",
    )
    for m in order:
        rmse = np.array([data["budget_pareto"][k][m]["dstar_rmse"] * 1e3 for k in k_keys])
        r_lo = np.array([data["budget_pareto"][k][m]["dstar_rmse_ci_lo"] * 1e3 for k in k_keys])
        r_hi = np.array([data["budget_pareto"][k][m]["dstar_rmse_ci_hi"] * 1e3 for k in k_keys])

        rail = np.array([data["budget_pareto"][k][m]["railing_rate"] * 100.0 for k in k_keys])
        l_lo = np.array([data["budget_pareto"][k][m]["railing_rate_ci_lo"] * 100.0 for k in k_keys])
        l_hi = np.array([data["budget_pareto"][k][m]["railing_rate_ci_hi"] * 100.0 for k in k_keys])

        lw = 2.4 if m == "compass_rician" else 1.7
        ms = 6.0 if m == "compass_rician" else 5.0
        axes[0].plot(
            budgets,
            rmse,
            marker=markers[m],
            markersize=ms,
            linestyle=linestyles[m],
            linewidth=lw,
            color=colors[m],
            label=labels[m],
        )
        axes[0].fill_between(budgets, r_lo, r_hi, color=colors[m], alpha=0.12)

        axes[1].plot(
            budgets,
            rail,
            marker=markers[m],
            markersize=ms,
            linestyle=linestyles[m],
            linewidth=lw,
            color=colors[m],
            label=labels[m],
        )
        axes[1].fill_between(budgets, l_lo, l_hi, color=colors[m], alpha=0.12)

    axes[0].set_xticks(budgets)
    axes[0].set_xlabel(r"Measurement Budget $K$ ($b$-values)")
    axes[0].set_ylabel(r"$D^*$ RMSE ($\times 10^{-3}\;\mathrm{mm}^2/\mathrm{s}$)")
    axes[0].set_title(r"(a) $D^*$ Recovery Error vs. Budget (95% CI)")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_xticks(budgets)
    axes[1].set_xlabel(r"Measurement Budget $K$ ($b$-values)")
    axes[1].set_ylabel(r"$D^*$ Boundary-Railing Rate (%)")
    axes[1].set_title("(b) Boundary Railing vs. Budget (95% CI)")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.savefig(FIG_DIR / "fig1_budget_pareto.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _render_fig2_sampling_density(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.3), constrained_layout=True)
    tissues = data["tissues"]
    t_cmap = plt.get_cmap("cividis")
    bins = np.array([0, 15, 35, 70, 130, 230, 400, 650, 1001], dtype=np.float64)
    bin_labels = ["0–15", "15–35", "35–70", "70–130", "130–230", "230–400", "400–650", "650–1000"]
    x = np.arange(len(bin_labels))
    bar_w = 0.19

    for idx, tname in enumerate(tissues):
        vals = np.asarray(data["sampling_density_snr40_k8"][tname], dtype=np.float64)
        hist, _ = np.histogram(vals, bins=bins)
        pct = hist / max(vals.size, 1) * 100.0
        ax.bar(
            x + (idx - 1.5) * bar_w,
            pct,
            width=bar_w,
            color=t_cmap(0.12 + 0.26 * idx),
            edgecolor="black",
            linewidth=0.45,
            label=f"Compass — {tname.capitalize()}",
        )

    clin8 = np.asarray(data["clinical_8b_schedule"], dtype=np.float64)
    clin_hist, _ = np.histogram(clin8, bins=bins)
    clin_pct = clin_hist / max(clin8.size, 1) * 100.0
    ax.plot(
        x,
        clin_pct,
        color="black",
        linestyle="--",
        marker="x",
        markersize=6.5,
        linewidth=1.6,
        label="Fixed Clinical OSIPI (8-b)",
    )

    ax.set_xticks(x, bin_labels)
    ax.set_xlabel(r"Adaptive Stage-2 $b$-Value Bin ($\mathrm{s/mm}^2$)")
    ax.set_ylabel("Share of Chosen Measurements (%)")
    ax.set_title(r"Compass Tissue-Adaptive $b$-Value Sampling Density vs. Clinical OSIPI Grid (SNR = 40, $K = 8$)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(FIG_DIR / "fig2_adaptive_sampling_density.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _render_fig3_rician_ablation(data: dict) -> None:
    abl = data["rician_ablation"]
    snrs = np.array(data["snr_grid"], dtype=np.float64)
    s_keys = [f"snr_{int(s)}" for s in snrs]
    tissues = data["tissues"]

    cmap = plt.get_cmap("viridis")
    c_ric = cmap(0.18)
    c_gau = cmap(0.75)
    c_ric_alt = cmap(0.38)
    c_gau_alt = cmap(0.88)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), constrained_layout=True)

    # Panel (a): D* RMSE vs SNR with 95% CI bands
    ax = axes[0, 0]
    for key, col, lbl, mk, ls in (
        ("compass_rician", c_ric, "Compass Rician-Aware", "o", "-"),
        ("compass_gaussian_naive", c_gau, "Compass Gaussian-Naive", "s", "--"),
    ):
        y = np.array([abl["by_snr"][s][key]["dstar_rmse"] * 1e3 for s in s_keys])
        lo = np.array([abl["by_snr"][s][key]["dstar_rmse_ci_lo"] * 1e3 for s in s_keys])
        hi = np.array([abl["by_snr"][s][key]["dstar_rmse_ci_hi"] * 1e3 for s in s_keys])
        ax.plot(snrs, y, color=col, marker=mk, linestyle=ls, linewidth=2.1, label=lbl)
        ax.fill_between(snrs, lo, hi, color=col, alpha=0.16)
    ax.set_xticks(snrs)
    ax.set_xlabel("Nominal $b=0$ SNR")
    ax.set_ylabel(r"$D^*$ RMSE ($\times 10^{-3}\;\mathrm{mm}^2/\mathrm{s}$)")
    ax.set_title(r"(a) $D^*$ Recovery Error vs. SNR (Pooled $K$, 95% CI)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Boundary Railing Rate (%) vs SNR with 95% CI bands
    ax = axes[0, 1]
    for key, col, lbl, mk, ls in (
        ("compass_rician", c_ric, "Compass Rician-Aware", "o", "-"),
        ("compass_gaussian_naive", c_gau, "Compass Gaussian-Naive", "s", "--"),
    ):
        y = np.array([abl["by_snr"][s][key]["railing_rate"] * 100.0 for s in s_keys])
        lo = np.array([abl["by_snr"][s][key]["railing_rate_ci_lo"] * 100.0 for s in s_keys])
        hi = np.array([abl["by_snr"][s][key]["railing_rate_ci_hi"] * 100.0 for s in s_keys])
        ax.plot(snrs, y, color=col, marker=mk, linestyle=ls, linewidth=2.1, label=lbl)
        ax.fill_between(snrs, lo, hi, color=col, alpha=0.16)
    ax.set_xticks(snrs)
    ax.set_xlabel("Nominal $b=0$ SNR")
    ax.set_ylabel(r"$D^*$ Boundary-Railing Rate (%)")
    ax.set_title("(b) Boundary Railing Rate vs. SNR (95% CI)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (c): High-b Rician noise-floor waste (<2sigma and <2.5sigma) vs SNR with 95% CI bands
    ax = axes[1, 0]
    for metric_k, lbl_suf, c_r, c_g, mk in (
        ("rician_floor_waste", r"($S < 2\sigma$)", c_ric, c_gau, "o"),
        ("high_b_noise_waste", r"($S < 2.5\sigma$)", c_ric_alt, c_gau_alt, "^"),
    ):
        yr = np.array([abl["by_snr"][s]["compass_rician"][metric_k] * 100.0 for s in s_keys])
        yr_lo = np.array([abl["by_snr"][s]["compass_rician"][f"{metric_k}_ci_lo"] * 100.0 for s in s_keys])
        yr_hi = np.array([abl["by_snr"][s]["compass_rician"][f"{metric_k}_ci_hi"] * 100.0 for s in s_keys])
        yg = np.array([abl["by_snr"][s]["compass_gaussian_naive"][metric_k] * 100.0 for s in s_keys])
        yg_lo = np.array([abl["by_snr"][s]["compass_gaussian_naive"][f"{metric_k}_ci_lo"] * 100.0 for s in s_keys])
        yg_hi = np.array([abl["by_snr"][s]["compass_gaussian_naive"][f"{metric_k}_ci_hi"] * 100.0 for s in s_keys])

        ax.plot(snrs, yr, color=c_r, marker=mk, linestyle="-", linewidth=2.0, label=f"Rician {lbl_suf}")
        ax.fill_between(snrs, yr_lo, yr_hi, color=c_r, alpha=0.14)
        ax.plot(snrs, yg, color=c_g, marker=mk, linestyle="--", linewidth=2.0, label=f"Gaussian-Naive {lbl_suf}")
        ax.fill_between(snrs, yg_lo, yg_hi, color=c_g, alpha=0.14)

    ax.set_xticks(snrs)
    ax.set_xlabel("Nominal $b=0$ SNR")
    ax.set_ylabel("High-$b$ Noise-Floor Waste (%)")
    ax.set_title("(c) High-$b$ Noise-Floor Waste vs. SNR (95% CI)")
    ax.legend(frameon=False, loc="upper right", fontsize=9.0)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (d): Per-tissue low-SNR (SNR = 15) ablation with 95% CI error bars
    ax = axes[1, 1]
    t_data = abl["by_tissue_snr15"] if abl.get("by_tissue_snr15") else abl["by_tissue"]
    x = np.arange(len(tissues))
    w = 0.34
    r_vals = np.array([t_data[t]["compass_rician"]["dstar_rmse"] * 1e3 for t in tissues])
    r_err = np.vstack(
        [
            np.maximum(0.0, r_vals - np.array([t_data[t]["compass_rician"]["dstar_rmse_ci_lo"] * 1e3 for t in tissues])),
            np.maximum(0.0, np.array([t_data[t]["compass_rician"]["dstar_rmse_ci_hi"] * 1e3 for t in tissues]) - r_vals),
        ]
    )
    g_vals = np.array([t_data[t]["compass_gaussian_naive"]["dstar_rmse"] * 1e3 for t in tissues])
    g_err = np.vstack(
        [
            np.maximum(
                0.0, g_vals - np.array([t_data[t]["compass_gaussian_naive"]["dstar_rmse_ci_lo"] * 1e3 for t in tissues])
            ),
            np.maximum(
                0.0, np.array([t_data[t]["compass_gaussian_naive"]["dstar_rmse_ci_hi"] * 1e3 for t in tissues]) - g_vals
            ),
        ]
    )

    ax.bar(
        x - w / 2,
        r_vals,
        width=w,
        yerr=r_err,
        capsize=3.5,
        color=c_ric,
        edgecolor="black",
        linewidth=0.5,
        label="Compass Rician-Aware",
    )
    ax.bar(
        x + w / 2,
        g_vals,
        width=w,
        yerr=g_err,
        capsize=3.5,
        color=c_gau,
        edgecolor="black",
        linewidth=0.5,
        label="Compass Gaussian-Naive",
    )
    ax.set_xticks(x, [t.capitalize() for t in tissues])
    ax.set_xlabel("Anatomical Tissue Regime")
    ax.set_ylabel(r"$D^*$ RMSE at SNR = 15 ($\times 10^{-3}\;\mathrm{mm}^2/\mathrm{s}$)")
    ax.set_title("(d) Per-Tissue Low-SNR Ablation (SNR = 15, 95% CI)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(FIG_DIR / "fig3_rician_ablation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _render_fig4_submodularity_tightness(data: dict) -> None:
    sub = data["submodularity_tightness"]
    snrs = np.array(sub["snr_grid"], dtype=np.float64)
    s_keys = [f"snr_{int(s)}" for s in snrs]
    nw_floor = float(sub["nemhauser_wolsey_floor"])

    cmap = plt.get_cmap("viridis")
    c_k4 = cmap(0.14)
    c_k8 = cmap(0.84)
    c_cold = cmap(0.24)
    c_pilot = cmap(0.68)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), constrained_layout=True)

    # Panel (a): Empirical greedy/optimal ratio vs K across SNR regimes
    ax = axes[0]
    k_vals = np.array(sub["k_grid"], dtype=np.float64)
    k_keys = [f"k_{int(k):02d}" for k in k_vals]
    offsets = [-0.24, -0.08, 0.08, 0.24]
    snr_colors = [cmap(0.10 + 0.26 * i) for i in range(len(snrs))]

    for r_idx, (r_key, m_fill) in enumerate((("cold_start", False), ("pilot_anchored", True))):
        for s_idx, (snr, sk) in enumerate(zip(snrs, s_keys)):
            means = np.array([sub["regimes"][r_key][sk]["by_k"][kk]["mean"] for kk in k_keys])
            lo = np.array([sub["regimes"][r_key][sk]["by_k"][kk]["ci_lo"] for kk in k_keys])
            hi = np.array([sub["regimes"][r_key][sk]["by_k"][kk]["ci_hi"] for kk in k_keys])
            yerr = np.vstack([np.maximum(0.0, means - lo), np.maximum(0.0, hi - means)])
            x_pos = k_vals + offsets[s_idx] + (0.03 if r_idx == 1 else -0.03)
            mk = "o" if m_fill else "s"
            lbl = f"SNR = {int(snr)}" if m_fill else None
            ax.errorbar(
                x_pos,
                means,
                yerr=yerr,
                fmt=mk,
                color=snr_colors[s_idx],
                markerfacecolor=snr_colors[s_idx] if m_fill else "white",
                markeredgewidth=1.35,
                markersize=5.2,
                capsize=2.4,
                linewidth=1.1,
                label=lbl,
            )

    # Dummy entries to clearly indicate marker style (filled = Pilot-Anchored, open = Cold-Start)
    ax.plot([], [], marker="o", linestyle="none", color="black", markerfacecolor="black", markersize=5.2, label="Filled: Pilot-Anchored")
    ax.plot([], [], marker="s", linestyle="none", color="black", markerfacecolor="white", markeredgewidth=1.35, markersize=5.2, label="Open: Cold-Start")

    cold_mins = [min(sub["regimes"]["cold_start"][sk]["by_k"][kk]["min"] for sk in s_keys) for kk in k_keys]
    pilot_mins = [min(sub["regimes"]["pilot_anchored"][sk]["by_k"][kk]["min"] for sk in s_keys) for kk in k_keys]
    ax.plot(k_vals, cold_mins, color="black", linestyle=":", marker="v", markersize=4.5, linewidth=1.2, label="Worst-case min (Cold)")
    ax.plot(k_vals, pilot_mins, color="dimgray", linestyle="-.", marker="^", markersize=4.5, linewidth=1.2, label="Worst-case min (Pilot)")

    ax.set_xticks(k_vals, [f"K = {int(k)}" for k in k_vals])
    ax.set_ylim(0.972, 1.0025)
    ax.set_xlabel(r"Subset Budget $K$ (Exhaustive over $M = 16$ OSIPI Grid)")
    ax.set_ylabel(r"Empirical Ratio $f(S_{\mathrm{greedy}}) / f(S^\star)$")
    ax.set_title(r"(a) Greedy vs. Exhaustive $K$-Subset Ratio (95% CI)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6, ncol=2, columnspacing=1.0, handletextpad=0.45)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Curvature-tightened lower bounds vs. Nemhauser-Wolsey floor & empirical ratio
    ax = axes[1]
    cold_cc = np.array([sub["regimes"]["cold_start"][sk]["cc_bound"]["mean"] for sk in s_keys])
    cold_cc_lo = np.array([sub["regimes"]["cold_start"][sk]["cc_bound"]["ci_lo"] for sk in s_keys])
    cold_cc_hi = np.array([sub["regimes"]["cold_start"][sk]["cc_bound"]["ci_hi"] for sk in s_keys])

    pilot_cc = np.array([sub["regimes"]["pilot_anchored"][sk]["cc_bound"]["mean"] for sk in s_keys])
    pilot_cc_lo = np.array([sub["regimes"]["pilot_anchored"][sk]["cc_bound"]["ci_lo"] for sk in s_keys])
    pilot_cc_hi = np.array([sub["regimes"]["pilot_anchored"][sk]["cc_bound"]["ci_hi"] for sk in s_keys])

    pilot_k8 = np.array([sub["regimes"]["pilot_anchored"][sk]["by_k"]["k_08"]["mean"] for sk in s_keys])
    cold_k4 = np.array([sub["regimes"]["cold_start"][sk]["by_k"]["k_04"]["mean"] for sk in s_keys])

    ax.axhline(nw_floor, color="black", linestyle=":", linewidth=1.6, label=rf"Nemhauser–Wolsey $1 - 1/e = {nw_floor:.4f}$")
    ax.plot(snrs, cold_cc, color=c_cold, marker="s", linestyle="--", linewidth=2.0, label=r"Cold-Start $\frac{1}{c}(1 - e^{-c})$")
    ax.fill_between(snrs, cold_cc_lo, cold_cc_hi, color=c_cold, alpha=0.18)

    ax.plot(snrs, pilot_cc, color=c_pilot, marker="o", linestyle="-", linewidth=2.2, label=r"Pilot-Anchored $\frac{1}{c}(1 - e^{-c})$")
    ax.fill_between(snrs, pilot_cc_lo, pilot_cc_hi, color=c_pilot, alpha=0.18)

    ax.plot(snrs, cold_k4, color=c_k4, marker="d", linestyle="--", linewidth=1.7, label=r"Empirical Cold-Start ($K = 4$)")
    ax.plot(snrs, pilot_k8, color=c_k8, marker="^", linestyle="-", linewidth=2.0, label=r"Empirical Pilot-Anchored ($K = 8$)")

    ax.annotate(
        f"Pilot compresses\n$c: {sub['headline']['cold_curvature_mean_across_snr']:.3f} \\to {sub['headline']['pilot_curvature_mean_across_snr']:.3f}$",
        xy=(25.0, float(pilot_cc[1]) + 0.004),
        xytext=(15.5, 0.785),
        fontsize=8.1,
        arrowprops=dict(arrowstyle="->", color=c_pilot, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=c_pilot, alpha=0.95),
    )

    ax.set_xticks(snrs)
    ax.set_ylim(0.60, 1.03)
    ax.set_xlabel("Nominal $b=0$ SNR")
    ax.set_ylabel("Approximation Ratio / Provable Bound")
    ax.set_title("(b) Curvature-Tightened Bounds vs. Empirical Ratios")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.54), fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(FIG_DIR / "fig4_submodularity_tightness.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _render_fig1_budget_pareto(data)
    _render_fig2_sampling_density(data)
    _render_fig3_rician_ablation(data)
    _render_fig4_submodularity_tightness(data)
    print(f"[Compass v1.0.0] Rendered 4 vector PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
