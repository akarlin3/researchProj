#!/usr/bin/env python3
"""Generate publication-quality vector figures for Project Procrustes from procrustes_results.json."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "procrustes_results.json"
FIG_DIRS = [ROOT / "figures", ROOT / "paper" / "figures"]

# Colorblind-safe Okabe-Ito + Paul Tol accent palette
PALETTE = {
    "laplace": "#0072B2",      # deep blue
    "mdn": "#CC79A7",          # magenta/plum
    "syn_scp": "#E69F00",      # amber/orange
    "syn_cqr": "#D55E00",      # vermilion
    "or_scp": "#009E73",       # bluish green
    "or_cqr": "#56B4E9",       # sky blue
    "mondrian": "#882255",     # deep wine/burgundy
    "theory": "#222222",       # charcoal
    "dgp_a": "#0072B2",
    "dgp_b": "#D55E00",
    "dgp_c": "#009E73",
    "naive": "#999999",
}

FAMILY_LABELS = {
    "three_compartment": "(a) 3-Compartment / Continuous Spectrum",
    "power_law_tail": "(b) Anomalous Power-Law Tail",
    "correlated_noise": "(c) Correlated Non-Stationary Noise",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_both(fig: plt.Figure, filename: str) -> None:
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    primary = FIG_DIRS[0] / filename
    fig.savefig(primary, bbox_inches="tight")
    for extra_dir in FIG_DIRS[1:]:
        shutil.copy2(primary, extra_dir / filename)
    plt.close(fig)
    print(f"Generated {filename}")


def make_fig1_aliasing_mechanism(data: dict) -> None:
    """Figure 1: Tangent-residual stealth aliasing, bias-variance split, and Mondrian vs pooled conditional coverage."""
    mech = data["illustrative_mechanism"]
    t = np.array(mech["t"])
    sigma0 = mech["sigma0"]
    fam_a = mech["families"]["three_compartment"]

    fig = plt.figure(figsize=(13.4, 4.55))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.14, 1.01, 1.12], height_ratios=[1.0, 1.08], wspace=0.33, hspace=0.36)

    # Panel A top: Signal vs pseudo-true projection
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a1.plot(t, mech["f_assumed_at_theta0"], "--", color="#666666", lw=1.5, label=r"Reference $f_0(t;\theta_0)$")
    ax_a1.plot(t, fam_a["mu_true"], "-", color=PALETTE["dgp_a"], lw=2.1, label=r"True $\mu_{\mathrm{true}}(t)$")
    ax_a1.plot(t, fam_a["f_projected"], ":", color=PALETTE["syn_cqr"], lw=2.1, label=r"Projection $f_0(t;\theta^*)$")
    ax_a1.set_xscale("log")
    ax_a1.set_ylim(-0.04, 1.05)
    ax_a1.set_ylabel("Relaxation signal")
    ax_a1.set_title("A. Tangent-Space Stealth Projection", fontweight="bold", loc="left")
    ax_a1.legend(frameon=False, loc="upper right", handlelength=1.8, fontsize=7.9)
    r1_0 = mech["theta_0"][1]
    r1_s = fam_a["theta_star"][1]
    ax_a1.text(
        0.03,
        0.10,
        rf"$r_1: {r1_0:.3f}\to {r1_s:.3f}\;\mathrm{{s}}^{{-1}}$" + "\n" + rf"($\Delta r_1 = {r1_s - r1_0:+.3f}$)",
        transform=ax_a1.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F6F8FA", edgecolor="#CCCCCC"),
    )

    # Panel A bottom: Tangent vs orthogonal residual split
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    tan_part = np.array(fam_a["tangent_part"]) * 1e3
    res_part = np.array(fam_a["residual_part"]) * 1e3
    ax_a2.axhspan(-sigma0 * 1e3, sigma0 * 1e3, color="#E2E2E2", alpha=0.85, label=r"$\pm\sigma_0$ noise band")
    ax_a2.plot(
        t,
        tan_part,
        "-",
        color=PALETTE["syn_cqr"],
        lw=1.9,
        label=rf"Tangent $P_{{J_0}}\Delta\mu$ ({100*fam_a['tangent_energy_fraction']:.1f}%)",
    )
    ax_a2.plot(t, res_part, "-", color=PALETTE["dgp_a"], lw=1.9, label=r"Residual $(I-P_{J_0})\Delta\mu$")
    ax_a2.axhline(0.0, color="#444444", lw=0.7, ls=":")
    ax_a2.set_xscale("log")
    ax_a2.set_ylim(-168, 48)
    ax_a2.set_xlabel(r"Observation time $t$ (s)")
    ax_a2.set_ylabel(r"Discrepancy ($\times 10^{-3}$)")
    ax_a2.legend(frameon=False, loc="lower left", fontsize=7.3, ncol=1, labelspacing=0.22)

    # Panel B: Analytical vs Empirical MSE Decomposition (DGP a)
    ax_b = fig.add_subplot(gs[:, 1])
    eps_grid = np.array(data["metadata"]["epsilon_grid"], dtype=float)
    eps_keys = [f"{e:.2f}" for e in eps_grid]

    th_a = [data["theory"]["three_compartment"][k] for k in eps_keys]
    ex1_a = [data["experiment1_calibration_collapse"]["three_compartment"][k] for k in eps_keys]
    var_a = np.array([d["mean_sandwich_var"] for d in th_a]) * 1e4
    bias_a = np.array([d["mean_sq_bias"] for d in th_a]) * 1e4
    tot_a = var_a + bias_a
    emp_mse_a = np.array([d["empirical_mse"] for d in ex1_a]) * 1e4
    par_a = [d["par_total"] for d in th_a]

    ax_b.fill_between(eps_grid, 0, var_a, color="#9ECAE1", alpha=0.70, label=r"Aleatoric variance $\mathbb{E}[V_{*,11}]$")
    ax_b.fill_between(
        eps_grid,
        var_a,
        tot_a,
        color="#FCBBA1",
        alpha=0.72,
        label=r"Structural bias$^2$ $\mathbb{E}[(\theta_1^*-\theta_{0,1})^2]$",
    )
    ax_b.plot(eps_grid, tot_a, "-", color=PALETTE["theory"], lw=2.0, label="Analytical Var + Bias$^2$")
    ax_b.plot(eps_grid, emp_mse_a, "o", color=PALETTE["syn_cqr"], ms=5.5, label="Empirical NLLS MSE")
    ax_b.set_ylim(0, tot_a[-1] * 1.18)
    ax_b.set_xlabel(r"Structural perturbation $\varepsilon$")
    ax_b.set_ylabel(r"Mean squared error on $r_1$ ($\times 10^{-4}\;\mathrm{s}^{-2}$)")
    ax_b.set_title("B. Procrustes Bias–Variance Split", fontweight="bold", loc="left")
    ax_b.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax_b.annotate(
        rf"$\mathrm{{PAR}}(0.30) = {par_a[-1]:.0f}\times$",
        xy=(0.30, tot_a[-1]),
        xytext=(0.04, tot_a[-1] * 0.44),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=8.4,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8F6", edgecolor="#E0B0A0"),
    )

    # Panel C: Pooled vs Mondrian Q_LB-Stratified Oracle Conditional Coverage along z (epsilon = 0.20)
    ax_c = fig.add_subplot(gs[:, 2])
    for fam, col, marker, short_lbl in [
        ("three_compartment", PALETTE["dgp_a"], "o", "DGP (a)"),
        ("power_law_tail", PALETTE["dgp_b"], "s", "DGP (b)"),
        ("correlated_noise", PALETTE["dgp_c"], "^", "DGP (c)"),
    ]:
        cell2 = data["experiment2_oracle_aliasing"][fam]["0.20"]
        cell4 = data["experiment4_mondrian_conformal"][fam]["0.20"]
        z_centers = cell2["quintile_z_center"]
        q_cov_pool = cell2["quintile_coverage_scp"]
        q_cov_mond = cell4["quintile_coverage_mondrian"]
        wif_pool = cell2["oracle_split_conformal"]["width_inflation_factor"]
        wif_t1_m = cell4["mondrian_oracle_conformal"]["t1_width_inflation_factor"]
        ax_c.plot(
            z_centers,
            q_cov_pool,
            marker=marker,
            ls="-",
            color=col,
            lw=1.8,
            ms=5.0,
            label=f"{short_lbl} Pooled ({wif_pool:.1f}x)",
        )
        ax_c.plot(
            z_centers,
            q_cov_mond,
            marker=marker,
            ls="--",
            color=col,
            mfc="white",
            mew=1.4,
            lw=1.5,
            ms=4.8,
            label=f"{short_lbl} Mondrian ($T_1$: {wif_t1_m:.1f}x)",
        )

    ax_c.axhline(0.90, color="#333333", ls=":", lw=1.2)
    ax_c.fill_between([0.0, 1.0], 0.87, 0.93, color="#DDDDDD", alpha=0.35)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.32, 1.09)
    ax_c.set_xlabel(r"Latent physical heterogeneity coordinate $z$")
    ax_c.set_ylabel(r"Conditional coverage $\mathbb{P}(\theta_0 \in \hat{C}_{\mathrm{oracle}} \mid z)$")
    ax_c.set_title(r"C. Pooled vs. Mondrian ($\varepsilon = 0.20$)", fontweight="bold", loc="left")
    ax_c.legend(frameon=False, loc="lower left", fontsize=6.8, ncol=1, labelspacing=0.18, handlelength=2.1)
    ax_c.text(
        0.03,
        1.03,
        "Solid: Pooled  |  Dashed: $Q_{\\mathrm{LB}}$-Mondrian",
        fontsize=7.2,
        color="#333333",
    )

    _save_both(fig, "fig1_aliasing_mechanism.pdf")


def make_fig2_coverage_vs_epsilon(data: dict) -> None:
    """Figure 2: Synthetic coverage collapse vs Pooled & Mondrian Oracle width profiles across all 3 DGPs."""
    eps_grid = np.array(data["metadata"]["epsilon_grid"], dtype=float)
    eps_keys = [f"{e:.2f}" for e in eps_grid]
    fams = ["three_compartment", "power_law_tail", "correlated_noise"]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharex=True)
    plt.subplots_adjust(wspace=0.25, hspace=0.22)

    method_specs = [
        ("laplace_crlb", "Parametric Laplace / CRLB", PALETTE["laplace"], "o", "-"),
        ("amortized_mdn", "Amortized MDN Posterior", PALETTE["mdn"], "D", "-."),
        ("synthetic_split_conformal", "Synthetic Split Conformal", PALETTE["syn_scp"], "s", "-"),
        ("synthetic_cqr", "Synthetic CQR", PALETTE["syn_cqr"], "^", "-"),
    ]

    for col_idx, fam in enumerate(fams):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        # Top row: Empirical coverage vs epsilon
        ax_top.axhline(0.90, color="#444444", ls="--", lw=1.1, label="Nominal $1-\\alpha=0.90$" if col_idx == 0 else None)

        or_cov = [data["experiment2_oracle_aliasing"][fam][k]["oracle_split_conformal"]["coverage"] for k in eps_keys]
        or_lo = [data["experiment2_oracle_aliasing"][fam][k]["oracle_split_conformal"]["coverage_ci_lo"] for k in eps_keys]
        or_hi = [data["experiment2_oracle_aliasing"][fam][k]["oracle_split_conformal"]["coverage_ci_hi"] for k in eps_keys]
        ax_top.plot(
            eps_grid,
            or_cov,
            "P-",
            color=PALETTE["or_scp"],
            lw=2.0,
            ms=5.8,
            label="Pooled Oracle Split CP" if col_idx == 0 else None,
        )
        ax_top.fill_between(eps_grid, or_lo, or_hi, color=PALETTE["or_scp"], alpha=0.14)

        mond_cov = [data["experiment4_mondrian_conformal"][fam][k]["mondrian_oracle_conformal"]["coverage"] for k in eps_keys]
        ax_top.plot(
            eps_grid,
            mond_cov,
            "X--",
            color=PALETTE["mondrian"],
            lw=1.8,
            ms=5.4,
            label="Mondrian $Q_{\\mathrm{LB}}$ Oracle CP" if col_idx == 0 else None,
        )

        for m_key, m_lbl, m_col, m_mk, m_ls in method_specs:
            covs = [data["experiment1_calibration_collapse"][fam][k]["methods"][m_key]["coverage"] for k in eps_keys]
            los = [data["experiment1_calibration_collapse"][fam][k]["methods"][m_key]["coverage_ci_lo"] for k in eps_keys]
            his = [data["experiment1_calibration_collapse"][fam][k]["methods"][m_key]["coverage_ci_hi"] for k in eps_keys]
            ax_top.plot(
                eps_grid,
                covs,
                marker=m_mk,
                linestyle=m_ls,
                color=m_col,
                lw=1.7,
                ms=4.7,
                label=m_lbl if col_idx == 0 else None,
            )
            ax_top.fill_between(eps_grid, los, his, color=m_col, alpha=0.10)

        th_cov = [data["theory"][fam][k]["predicted_synthetic_coverage"] for k in eps_keys]
        ax_top.plot(
            eps_grid,
            th_cov,
            ":",
            color=PALETTE["theory"],
            lw=1.8,
            label="Analytical Folded-Normal Law" if col_idx == 0 else None,
        )

        ax_top.set_title(FAMILY_LABELS[fam], fontweight="bold")
        ax_top.set_ylim(0.05, 1.02)
        if col_idx == 0:
            ax_top.set_ylabel(r"Empirical marginal coverage ($1-\alpha=0.90$)")

        # Bottom row: Interval width inflation (Pooled vs Clean-T1 Mondrian)
        w_or_scp = [data["experiment2_oracle_aliasing"][fam][k]["oracle_split_conformal"]["median_width"] for k in eps_keys]
        w_or_cqr = [data["experiment2_oracle_aliasing"][fam][k]["oracle_cqr"]["median_width"] for k in eps_keys]
        w_mond_t1 = [
            data["experiment4_mondrian_conformal"][fam][k]["mondrian_oracle_conformal"]["tercile_median_width"][0]
            for k in eps_keys
        ]
        w_th_or = [2.0 * data["theory"][fam][k]["predicted_oracle_half_width"] for k in eps_keys]
        w_syn_cqr = [
            data["experiment1_calibration_collapse"][fam][k]["methods"]["synthetic_cqr"]["median_width"] for k in eps_keys
        ]
        w_lap = [
            data["experiment1_calibration_collapse"][fam][k]["methods"]["laplace_crlb"]["median_width"] for k in eps_keys
        ]

        ax_bot.plot(
            eps_grid,
            w_or_scp,
            "P-",
            color=PALETTE["or_scp"],
            lw=2.0,
            ms=5.8,
            label="Pooled Oracle Split CP" if col_idx == 0 else None,
        )
        ax_bot.plot(
            eps_grid,
            w_or_cqr,
            "v--",
            color=PALETTE["or_cqr"],
            lw=1.7,
            ms=4.8,
            label="Oracle CQR" if col_idx == 0 else None,
        )
        ax_bot.plot(
            eps_grid,
            w_mond_t1,
            "X-",
            color=PALETTE["mondrian"],
            lw=2.1,
            ms=5.5,
            label="Mondrian $Q_{\\mathrm{LB}}$ CP (Clean $T_1$)" if col_idx == 0 else None,
        )
        ax_bot.plot(
            eps_grid,
            w_th_or,
            ":",
            color=PALETTE["theory"],
            lw=1.8,
            label="Analytical Pooled Width Law" if col_idx == 0 else None,
        )
        ax_bot.plot(
            eps_grid,
            w_syn_cqr,
            "^-",
            color=PALETTE["syn_cqr"],
            lw=1.5,
            ms=4.5,
            label="Synthetic CQR" if col_idx == 0 else None,
        )
        ax_bot.plot(
            eps_grid,
            w_lap,
            "o-",
            color=PALETTE["laplace"],
            lw=1.4,
            ms=4.3,
            label="Parametric Laplace / CRLB" if col_idx == 0 else None,
        )

        wif_max = data["experiment2_oracle_aliasing"][fam]["0.30"]["oracle_split_conformal"]["width_inflation_factor"]
        wif_m_t1 = data["experiment4_mondrian_conformal"][fam]["0.30"]["mondrian_oracle_conformal"][
            "t1_width_inflation_factor"
        ]
        ax_bot.text(
            0.04,
            0.78,
            rf"Pooled WIF: ${wif_max:.1f}\times$" + "\n" + rf"Mondrian $T_1$: ${wif_m_t1:.1f}\times$",
            transform=ax_bot.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8F5FA", edgecolor="#C5B3D1"),
        )
        ax_bot.set_xlabel(r"Structural perturbation $\varepsilon$")
        if col_idx == 0:
            ax_bot.set_ylabel(r"Median interval width on $r_1$ ($\mathrm{s}^{-1}$)")

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=4, frameon=False, fontsize=8.2)
    handles_bot, labels_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles_bot, labels_bot, loc="lower center", bbox_to_anchor=(0.5, -0.055), ncol=3, frameon=False, fontsize=8.2)

    _save_both(fig, "fig2_coverage_vs_epsilon.pdf")


def make_fig3_residual_diagnostic(data: dict) -> None:
    """Figure 3: Residual-space Ljung-Box & Kernel MMD diagnostics and white-noise stress test."""
    exp3 = data["experiment3_residual_diagnostic"]
    eps_pos = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    eps_pos_keys = [f"{e:.2f}" for e in eps_pos]
    eps_all = np.array(data["metadata"]["epsilon_grid"], dtype=float)
    eps_all_keys = [f"{e:.2f}" for e in eps_all]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.15))
    plt.subplots_adjust(wspace=0.29)

    # Panel A: Single-specimen ROC-AUC vs epsilon
    ax_a = axes[0]
    for fam, col, mk, lbl in [
        ("three_compartment", PALETTE["dgp_a"], "o", "3-Comp. / Spectrum"),
        ("power_law_tail", PALETTE["dgp_b"], "s", "Power-Law Tail"),
        ("correlated_noise", PALETTE["dgp_c"], "^", "Correlated Noise"),
    ]:
        auc_all = [exp3["by_family"][fam][k]["single_curve_auc_ljung_box"] for k in eps_pos_keys]
        auc_hiz = [exp3["by_family"][fam][k]["single_curve_auc_ljung_box_high_z"] for k in eps_pos_keys]
        ax_a.plot(eps_pos, auc_all, marker=mk, ls="-", color=col, lw=1.9, ms=5.2, label=f"{lbl} (pooled)")
        ax_a.plot(eps_pos, auc_hiz, marker=mk, ls="--", color=col, lw=1.3, ms=4.0, alpha=0.75, label=f"{lbl} ($z\\geq 0.5$)")

    ax_a.axhline(0.50, color="#777777", ls=":", lw=1.0)
    ax_a.set_ylim(0.48, 1.03)
    ax_a.set_xlabel(r"Structural perturbation $\varepsilon$")
    ax_a.set_ylabel("Single-curve ROC-AUC (Ljung–Box $Q_{\\mathrm{LB}}$)")
    ax_a.set_title("A. Per-Specimen Residual Detection", fontweight="bold", loc="left")
    ax_a.legend(frameon=False, loc="lower right", fontsize=7.2, ncol=1, labelspacing=0.22)

    # Panel B: Cohort Kernel MMD Test Power (n_batch = 120) vs epsilon
    ax_b = axes[1]
    for fam, col, mk, lbl in [
        ("three_compartment", PALETTE["dgp_a"], "o", "3-Comp. / Spectrum"),
        ("power_law_tail", PALETTE["dgp_b"], "s", "Power-Law Tail"),
        ("correlated_noise", PALETTE["dgp_c"], "^", "Correlated Noise"),
    ]:
        pwr = [exp3["by_family"][fam][k]["cohort_mmd_power_n120"] for k in eps_all_keys]
        ax_b.plot(eps_all, pwr, marker=mk, ls="-", color=col, lw=2.0, ms=5.5, label=lbl)

    ax_b.axhline(0.05, color="#444444", ls="--", lw=1.1, label=r"Nominal $\alpha_{\mathrm{diag}} = 0.05$")
    ax_b.set_ylim(-0.02, 1.06)
    ax_b.set_xlabel(r"Structural perturbation $\varepsilon$")
    ax_b.set_ylabel(r"Rejection rate ($n_{\mathrm{batch}} = 120$, $\alpha_{\mathrm{diag}} = 0.05$)")
    ax_b.set_title("B. Cohort Kernel MMD Gate Power", fontweight="bold", loc="left")
    ax_b.legend(frameon=False, loc="center right", fontsize=7.9)

    # Panel C: White-Noise Inflation Invariance vs Structural Misfit Sensitivity
    ax_c = axes[2]
    wn = exp3["white_noise_stress_test"]
    categories = [
        "1x\nNoise",
        "2x\nNoise",
        "3x\nNoise",
        "DGP (a)\n$\\varepsilon=0.20$",
        "DGP (b)\n$\\varepsilon=0.20$",
        "DGP (c)\n$\\varepsilon=0.20$",
    ]
    naive_rates = [
        wn["1.0x"]["fpr_naive_rms_5pct"],
        wn["2.0x"]["fpr_naive_rms_5pct"],
        wn["3.0x"]["fpr_naive_rms_5pct"],
        exp3["by_family"]["three_compartment"]["0.20"]["tpr_at_5pct_naive_rms"],
        exp3["by_family"]["power_law_tail"]["0.20"]["tpr_at_5pct_naive_rms"],
        exp3["by_family"]["correlated_noise"]["0.20"]["tpr_at_5pct_naive_rms"],
    ]
    lb_rates = [
        wn["1.0x"]["fpr_ljung_box_5pct"],
        wn["2.0x"]["fpr_ljung_box_5pct"],
        wn["3.0x"]["fpr_ljung_box_5pct"],
        exp3["by_family"]["three_compartment"]["0.20"]["tpr_at_5pct_ljung_box"],
        exp3["by_family"]["power_law_tail"]["0.20"]["tpr_at_5pct_ljung_box"],
        exp3["by_family"]["correlated_noise"]["0.20"]["tpr_at_5pct_ljung_box"],
    ]
    mmd_rates = [
        wn["1.0x"]["cohort_mmd_fpr_n120"],
        wn["2.0x"]["cohort_mmd_fpr_n120"],
        wn["3.0x"]["cohort_mmd_fpr_n120"],
        exp3["by_family"]["three_compartment"]["0.20"]["cohort_mmd_power_n120"],
        exp3["by_family"]["power_law_tail"]["0.20"]["cohort_mmd_power_n120"],
        exp3["by_family"]["correlated_noise"]["0.20"]["cohort_mmd_power_n120"],
    ]

    x = np.arange(len(categories))
    width = 0.25
    ax_c.bar(x - width, naive_rates, width, color=PALETTE["naive"], label="Naive Residual RMSE")
    ax_c.bar(x, lb_rates, width, color=PALETTE["syn_scp"], label="Studentized Ljung–Box")
    ax_c.bar(x + width, mmd_rates, width, color=PALETTE["or_scp"], label="Studentized Kernel MMD")
    ax_c.axhline(0.05, color="#333333", ls="--", lw=1.0)
    ax_c.axvline(2.5, color="#888888", ls=":", lw=1.1)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(categories, fontsize=7.5)
    ax_c.set_ylim(0.0, 1.32)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Positive alarm rate ($\\alpha_{\\mathrm{diag}}=0.05$)")
    ax_c.set_title("C. Noise Variance vs. Misfit Separation", fontweight="bold", loc="left")
    ax_c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.3, labelspacing=0.18)
    ax_c.text(1.0, 1.05, "White noise ($\\varepsilon=0$)", fontsize=7.3, color="#555555", ha="center")
    ax_c.text(4.0, 1.05, "Misfit ($\\varepsilon=0.20$)", fontsize=7.3, color="#00695C", ha="center")

    _save_both(fig, "fig3_residual_diagnostic.pdf")


def make_fig4_physical_benchmark(data: dict) -> None:
    """Figure 4: Experimental 1H NMR CPMG T2 relaxometry audit (33 porous-rock/surface specimens)."""
    phys = data["experiment5_physical_benchmark"]
    il = phys["illustrative_specimen"]
    diag = phys["diagnostics"]
    arrs = phys["cohort_arrays"]
    meth = phys["methods"]

    fig = plt.figure(figsize=(13.5, 4.45))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.12, 1.04, 1.14], height_ratios=[1.0, 1.05], wspace=0.33, hspace=0.36)

    # Panel A top: Real Berea sandstone CPMG decay & 1-comp vs 2-comp fits
    ax_a1 = fig.add_subplot(gs[0, 0])
    t_ms = np.array(il["t_ms"])
    ax_a1.plot(t_ms, il["y"], "o", color="#333333", ms=3.1, alpha=0.82, label="CPMG echoes")
    ax_a1.plot(t_ms, il["fit_1c"], "--", color=PALETTE["syn_cqr"], lw=1.9, label="1-Comp. NLLS")
    ax_a1.plot(t_ms, il["fit_2c"], "-", color=PALETTE["or_scp"], lw=2.0, label="2-Comp. NLLS")
    ax_a1.set_xscale("log")
    ax_a1.set_ylim(-0.05, 1.15)
    ax_a1.set_ylabel("Normalized echo")
    ax_a1.set_title(r"A. Berea Sandstone $^1$H CPMG Decay", fontweight="bold", loc="left")
    ax_a1.legend(frameon=False, loc="upper right", fontsize=7.4, handlelength=1.6, labelspacing=0.18)
    ax_a1.text(
        0.03,
        0.10,
        rf"$r_{{1,\mathrm{{ora}}}} = {il['r1_ora']:.2f}$"
        + "\n"
        + rf"$\hat{{r}}_{{1,\mathrm{{1c}}}} = {il['r1_hat_1c']:.2f}$, $\hat{{r}}_{{1,\mathrm{{2c}}}} = {il['r1_hat_2c']:.2f}$",
        transform=ax_a1.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F6F8FA", edgecolor="#CCCCCC"),
    )

    # Panel A bottom: Rice-studentized residuals tilde{r}_i
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    ax_a2.axhspan(-2.0, 2.0, color="#E2E2E2", alpha=0.85, label=r"$\pm 2\hat{\sigma}_{\mathrm{Rice}}$ band")
    ax_a2.plot(
        t_ms,
        il["rice_stud_1c"],
        "-",
        color=PALETTE["syn_cqr"],
        lw=1.7,
        label=rf"1-Comp. $\tilde{{r}}$ ($Q_{{\mathrm{{LB}}}}={il['qlb_1c']:.0f}$)",
    )
    ax_a2.plot(
        t_ms,
        il["rice_stud_2c"],
        "-",
        color=PALETTE["or_scp"],
        lw=1.5,
        label=rf"2-Comp. $\tilde{{r}}$ ($Q_{{\mathrm{{LB}}}}={il['qlb_2c']:.1f}$)",
    )
    ax_a2.axhline(0.0, color="#444444", lw=0.7, ls=":")
    ax_a2.set_xscale("log")
    ax_a2.set_xlabel("Echo time $t$ (ms)")
    ax_a2.set_ylabel(r"Studentized $\tilde{r}_m$")
    ax_a2.legend(frameon=False, loc="lower left", fontsize=7.2, labelspacing=0.20)

    # Panel B: Cohort Q_LB vs active fast-water fraction w_fast + Hardware Quadrature MMD Audit
    ax_b = fig.add_subplot(gs[:, 1])
    wf = np.array(arrs["w_fast"])
    qlb1 = np.array(arrs["qlb_1c"])
    qlb2 = np.array(arrs["qlb_2c"])
    thr_null = float(np.quantile(arrs["qlb_null_1c"], 0.95))

    ax_b.scatter(wf, qlb1, s=16, alpha=0.62, color=PALETTE["syn_cqr"], edgecolors="none", label="1-Comp. reduction")
    ax_b.scatter(wf, qlb2, s=16, marker="^", alpha=0.62, color=PALETTE["or_scp"], edgecolors="none", label="2-Comp. expansion")
    ax_b.axhline(thr_null, color="#333333", ls="--", lw=1.1, label="Quadrature 95% null")
    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.02, 0.83)
    ax_b.set_ylim(0.8, 1200.0)
    ax_b.set_xlabel(r"Active fast bound-water fraction $w_{\mathrm{fast}}$")
    ax_b.set_ylabel(r"Per-curve Ljung–Box $Q_{\mathrm{LB}}(\tilde{r}_i)$")
    ax_b.set_title("B. Hardware Residual Orthogonality Audit", fontweight="bold", loc="left")
    ax_b.legend(frameon=False, loc="upper left", fontsize=7.6)

    d1 = diag["one_compartment"]
    d2 = diag["two_compartment"]
    ax_b.text(
        0.04,
        0.05,
        rf"$\hat{{\sigma}}_{{\mathrm{{Rice}}}}: {d1['mean_sigma_rice']:.3f}$ (1c) vs ${d2['mean_sigma_rice']:.3f}$ (2c)"
        + "\n"
        + rf"Cohort $\mathrm{{MMD}}_u^2: {d1['cohort_mmd2']:.4f} \to {d2['cohort_mmd2']:.4f}$ (${d2['mmd2_reduction_factor']:.1f}\times\downarrow$)",
        transform=ax_b.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF9F5", edgecolor="#E0C0B0"),
    )

    # Panel C: Disjoint-Specimen Conditional Coverage & Clean-Stratum WIF
    ax_c = fig.add_subplot(gs[:, 2])
    m_specs = [
        ("laplace_1c", "1c\nCRLB"),
        ("synthetic_scp_1c", "1c Syn.\nCP"),
        ("pooled_oracle_scp_1c", "1c Pool.\nOracle"),
        ("mondrian_oracle_scp_1c", "1c Mond.\n$Q_{\\mathrm{LB}}$ CP"),
        ("expanded_oracle_scp_2c", "2c Exp.\nOracle"),
    ]
    x = np.arange(len(m_specs))
    bw = 0.25
    cov_marg = [meth[k]["coverage"] for k, _ in m_specs]
    cov_t1 = [meth[k]["tercile_coverage"][0] for k, _ in m_specs]
    cov_t3 = [meth[k]["tercile_coverage"][2] for k, _ in m_specs]
    t1_wifs = [meth[k]["t1_width_inflation_factor"] for k, _ in m_specs]

    ax_c.bar(x - bw, cov_t1, bw, color=PALETTE["dgp_a"], label=r"Clean $T_1$ (low $w_{\mathrm{fast}}$)")
    ax_c.bar(x, cov_marg, bw, color=PALETTE["or_scp"], label="Marginal ($N_{\\mathrm{test}}=127$)")
    ax_c.bar(x + bw, cov_t3, bw, color=PALETTE["syn_cqr"], label=r"Bound-rich $T_3$ (high $w_{\mathrm{fast}}$)")
    ax_c.axhline(0.90, color="#333333", ls="--", lw=1.1)

    for idx_m, wif_v in enumerate(t1_wifs):
        top_y = max(cov_t1[idx_m], cov_marg[idx_m], cov_t3[idx_m])
        ax_c.text(
            idx_m,
            top_y + 0.025,
            f"${wif_v:.1f}\\times$",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["mondrian"] if idx_m >= 3 else "#333333",
        )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels([lbl for _, lbl in m_specs], fontsize=7.6)
    ax_c.set_ylim(0.0, 1.24)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel(r"Disjoint-specimen coverage ($1-\alpha=0.90$)")
    ax_c.set_title("C. Coverage & Clean-$T_1$ WIF (Top Labels)", fontweight="bold", loc="left")
    ax_c.legend(frameon=False, loc="upper left", fontsize=7.3, labelspacing=0.20)

    _save_both(fig, "fig4_physical_benchmark.pdf")


def main() -> int:
    if not RESULTS_PATH.exists():
        print(f"Missing {RESULTS_PATH}; run scripts/run_all.py first.", file=sys.stderr)
        return 1
    _configure_style()
    data = json.loads(RESULTS_PATH.read_text())
    make_fig1_aliasing_mechanism(data)
    make_fig2_coverage_vs_epsilon(data)
    make_fig3_residual_diagnostic(data)
    make_fig4_physical_benchmark(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
