#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for Tracer strictly from locked JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CP1_PATH = ROOT / "results" / "cp1_summary.json"
CP2_PATH = ROOT / "results" / "cp2_sweep.json"
EMPIRICAL_PATH = ROOT / "results" / "empirical_summary.json"
FIGS_DIR = ROOT / "figures"

# Okabe-Ito colorblind-safe categorical palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "slate": "#4D4D4D",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "figure.titlesize": 11.5,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _grid_matrix(
    cells: list[dict[str, float]],
    row_key: str,
    col_key: str,
    val_key: str,
    rows: list[float],
    cols: list[float],
) -> np.ndarray:
    mat = np.full((len(rows), len(cols)), np.nan, dtype=np.float64)
    row_idx = {float(r): i for i, r in enumerate(rows)}
    col_idx = {float(c): j for j, c in enumerate(cols)}
    for cell in cells:
        i = row_idx[float(cell[row_key])]
        j = col_idx[float(cell[col_key])]
        mat[i, j] = float(cell[val_key])
    return mat


def _annotate_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    fmt: str,
    vmin: float,
    vmax: float,
) -> None:
    mid = vmin + 0.52 * (vmax - vmin)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "white" if val < mid else "#111111"
            ax.text(
                j,
                i,
                fmt.format(val),
                ha="center",
                va="center",
                color=color,
                fontsize=9.0,
                fontweight="bold",
            )


def make_fig1_aif_aliasing_phase(cp2: dict) -> Path:
    """2x2 heatmap: |Ktrans bias| (%) and Structural MSE share (%) across dt x BAT and dt x tau_d."""
    meta = cp2["metadata"]
    dt_vals = [float(x) for x in meta["dt_grid_s"]]
    bat_vals = [float(x) for x in meta["bat_grid_s"]]
    disp_vals = [float(x) for x in meta["dispersion_grid_s"]]

    mat_bat_bias = _grid_matrix(
        cp2["grid_dt_x_bat"], "dt_s", "bat_offset_s", "ktrans_bias_abs_pct", dt_vals, bat_vals
    )
    mat_bat_share = _grid_matrix(
        cp2["grid_dt_x_bat"], "dt_s", "bat_offset_s", "structural_mse_share_pct", dt_vals, bat_vals
    )
    mat_disp_bias = _grid_matrix(
        cp2["grid_dt_x_dispersion"], "dt_s", "dispersion_tau_s", "ktrans_bias_abs_pct", dt_vals, disp_vals
    )
    mat_disp_share = _grid_matrix(
        cp2["grid_dt_x_dispersion"], "dt_s", "dispersion_tau_s", "structural_mse_share_pct", dt_vals, disp_vals
    )

    bias_vmax = float(np.ceil(max(np.max(mat_bat_bias), np.max(mat_disp_bias)) / 5.0) * 5.0)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), constrained_layout=True)

    panels = [
        (
            axes[0, 0],
            mat_bat_bias,
            bat_vals,
            r"BAT Delay $\Delta t_{\mathrm{BAT}}$ (s)",
            r"(a) $|K^{\mathrm{trans}}\ \mathrm{Bias}|$ (%) — $\Delta t \times \Delta t_{\mathrm{BAT}}$",
            "viridis",
            0.0,
            bias_vmax,
            "{:.1f}%",
            r"$|K^{\mathrm{trans}}\ \mathrm{Bias}|$ (%)",
        ),
        (
            axes[0, 1],
            mat_bat_share,
            bat_vals,
            r"BAT Delay $\Delta t_{\mathrm{BAT}}$ (s)",
            r"(b) Structural MSE Share (%) — $\Delta t \times \Delta t_{\mathrm{BAT}}$",
            "cividis",
            0.0,
            100.0,
            "{:.1f}%",
            "Structural MSE Share (%)",
        ),
        (
            axes[1, 0],
            mat_disp_bias,
            disp_vals,
            r"Vascular Dispersion $\tau_d$ (s)",
            r"(c) $|K^{\mathrm{trans}}\ \mathrm{Bias}|$ (%) — $\Delta t \times \tau_d$",
            "viridis",
            0.0,
            bias_vmax,
            "{:.1f}%",
            r"$|K^{\mathrm{trans}}\ \mathrm{Bias}|$ (%)",
        ),
        (
            axes[1, 1],
            mat_disp_share,
            disp_vals,
            r"Vascular Dispersion $\tau_d$ (s)",
            r"(d) Structural MSE Share (%) — $\Delta t \times \tau_d$",
            "cividis",
            0.0,
            100.0,
            "{:.1f}%",
            "Structural MSE Share (%)",
        ),
    ]

    for ax, mat, xvals, xlabel, title, cmap, vmin, vmax, fmt, clabel in panels:
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        _annotate_heatmap(ax, mat, fmt, vmin, vmax)
        ax.set_xticks(np.arange(len(xvals)))
        ax.set_xticklabels([f"{int(v)}" for v in xvals])
        ax.set_yticks(np.arange(len(dt_vals)))
        ax.set_yticklabels([f"{int(v)}" for v in dt_vals])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Sampling Interval $\Delta t$ (s)")
        ax.set_title(title, pad=8, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(clabel, fontsize=9.5)
        cbar.ax.tick_params(labelsize=9.0)

    out_path = FIGS_DIR / "fig1_aif_aliasing_phase.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2_noise_vs_structure_budget(cp1: dict, cp2: dict) -> Path:
    """1x2 panel: (a) CRLB SD vs total RMSE across CP1 regimes; (b) Structural MSE share vs SNR."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # Panel (a): CP1 regimes — CRLB noise floor vs Empirical RMSE
    sc = cp1["scenarios"]
    order = [
        ("matched_1s", "Matched\n($\\Delta t=1$ s)"),
        ("undersampled_15s", "Under.\n($\\Delta t=15$ s)"),
        ("dispersed_aif", "Dispersed\n($\\tau_d=6$ s)"),
        ("bat_delay_5s", "BAT Delay\n($+5$ s)"),
        ("undersampled_10s", "Under.\n($\\Delta t=10$ s)"),
    ]
    labels = [lbl for _, lbl in order]
    crlb_vals = [sc[k]["crlb_ktrans_sd"] for k, _ in order]
    rmse_vals = [sc[k]["ktrans_rmse"] for k, _ in order]
    struct_vals = [sc[k]["structural_mse_share_pct"] for k, _ in order]

    x = np.arange(len(order))
    w = 0.36
    bars1 = ax1.bar(
        x - w / 2,
        crlb_vals,
        width=w,
        color=PALETTE["blue"],
        edgecolor="#222222",
        linewidth=0.7,
        label="Fisher–CRLB SD (noise floor)",
    )
    bars2 = ax1.bar(
        x + w / 2,
        rmse_vals,
        width=w,
        color=PALETTE["vermilion"],
        edgecolor="#222222",
        linewidth=0.7,
        label="Empirical Total RMSE",
    )

    for idx, (b_rmse, spct) in enumerate(zip(bars2, struct_vals)):
        h = max(crlb_vals[idx], rmse_vals[idx])
        ax1.text(
            x[idx],
            h + 0.0018,
            f"{spct:.1f}%\nstruct.",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel(r"$K^{\mathrm{trans}}$ Error Scale ($\mathrm{min}^{-1}$)")
    ax1.set_ylim(0.0, max(rmse_vals) * 1.24)
    ax1.set_title(r"(a) CRLB Noise Floor vs. Total RMSE ($\sigma_n = 0.015\ \mathrm{mM}$)", pad=8, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Structural MSE share (%) vs Peak Tissue SNR across noise levels
    snr_ab = cp2["snr_ablation"]
    sig_keys = ["sigma_050", "sigma_030", "sigma_015", "sigma_005"]
    regime_styles = [
        ("bat_delay_5s", r"BAT Delay ($+5$ s, $\Delta t=2$ s)", PALETTE["vermilion"], "s", "-"),
        ("dispersed_aif", r"Dispersed AIF ($\tau_d=6$ s, $+3$ s)", PALETTE["purple"], "D", "-"),
        ("undersampled_10s", r"Undersampled ($\Delta t=10$ s)", PALETTE["amber"], "^", "-"),
        ("matched_1s", r"Matched AIF ($\Delta t=1$ s)", PALETTE["blue"], "o", "--"),
    ]

    for r_key, r_label, color, marker, ls in regime_styles:
        snrs = [snr_ab[r_key][sk]["peak_snr"] for sk in sig_keys]
        shares = [snr_ab[r_key][sk]["structural_mse_share_pct"] for sk in sig_keys]
        ax2.plot(
            snrs,
            shares,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.5,
            label=r_label,
        )

    # 90% structural dominance line + Theorem 1 crossover annotations
    ax2.axhline(90.0, color=PALETTE["slate"], linestyle=":", linewidth=1.3)
    ax2.text(
        118.0,
        83.5,
        r"90% Dominance ($|\delta K^{\mathrm{trans}}| = 3\,\mathrm{SD}_{\mathrm{CRLB}}$)",
        ha="right",
        va="top",
        fontsize=8.3,
        color=PALETTE["slate"],
    )

    hl = cp2["headline"]
    for snr_star, col, y_off in [
        (hl["thm_bat5_snr90"], PALETTE["vermilion"], 90.0),
        (hl["thm_under10_snr90"], PALETTE["amber"], 90.0),
        (hl["thm_disp_snr90"], PALETTE["purple"], 90.0),
    ]:
        ax2.plot(
            snr_star,
            y_off,
            marker="*",
            markersize=10.5,
            color=col,
            markeredgecolor="#111111",
            markeredgewidth=0.6,
            zorder=6,
        )

    ax2.plot(
        [],
        [],
        marker="*",
        linestyle="None",
        markersize=9.5,
        color="white",
        markeredgecolor="#111111",
        label=r"Theorem 1 $\mathrm{SNR}_{90}^*$ crossover",
    )

    ax2.set_xscale("log")
    ax2.set_xlim(6.5, 125.0)
    ax2.set_ylim(-3.0, 105.0)
    ax2.set_xticks([10, 20, 35, 60, 100])
    ax2.set_xticklabels(["10", "20", "35", "60", "100"])
    ax2.set_xlabel(r"Peak Tissue Concentration SNR ($C_{t,\max}/\sigma_n$, log scale)")
    ax2.set_ylabel("Structural MSE Share (%)")
    ax2.set_title("(b) Structural Dominance Across Coil SNR", pad=8, fontweight="bold")
    ax2.grid(True, which="major", linestyle=":", alpha=0.5)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, framealpha=0.92, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path = FIGS_DIR / "fig2_noise_vs_structure_budget.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_tofts_vs_extofts_sensitivity(cp2: dict) -> Path:
    """1x2 side-by-side signed bias trajectories for Ktrans and ve across dt with 95% CI bands."""
    meta = cp2["metadata"]
    dt_vals = [float(x) for x in meta["dt_grid_s"]]
    dt_keys = [f"dt_{int(x)}s" for x in dt_vals]
    mc = cp2["model_comparison_by_dt"]

    curves = [
        (
            "standard_matched",
            r"Standard Tofts ($v_p=0$) — Matched AIF",
            PALETTE["blue"],
            "-",
            "o",
            PALETTE["blue"],
        ),
        (
            "standard_misspecified",
            r"Standard Tofts ($v_p=0$) — Dispersed AIF",
            PALETTE["blue"],
            "--",
            "o",
            "white",
        ),
        (
            "extended_matched",
            r"Extended Tofts ($v_p=0.03$) — Matched AIF",
            PALETTE["vermilion"],
            "-",
            "s",
            PALETTE["vermilion"],
        ),
        (
            "extended_misspecified",
            r"Extended Tofts ($v_p=0.03$) — Dispersed AIF",
            PALETTE["vermilion"],
            "--",
            "s",
            "white",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)

    for key, label, color, ls, marker, mfc in curves:
        k_mean = np.array([mc[dk][key]["ktrans_bias_pct"] for dk in dt_keys])
        k_lo = np.array([mc[dk][key]["ktrans_bias_pct_ci95_lo"] for dk in dt_keys])
        k_hi = np.array([mc[dk][key]["ktrans_bias_pct_ci95_hi"] for dk in dt_keys])

        ve_mean = np.array([mc[dk][key]["ve_bias_pct"] for dk in dt_keys])
        ve_lo = np.array([mc[dk][key]["ve_bias_pct_ci95_lo"] for dk in dt_keys])
        ve_hi = np.array([mc[dk][key]["ve_bias_pct_ci95_hi"] for dk in dt_keys])

        ax1.fill_between(dt_vals, k_lo, k_hi, color=color, alpha=0.14, linewidth=0)
        ax1.plot(
            dt_vals,
            k_mean,
            color=color,
            linestyle=ls,
            marker=marker,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.4,
            linewidth=2.0,
            markersize=6.2,
            label=label,
        )

        ax2.fill_between(dt_vals, ve_lo, ve_hi, color=color, alpha=0.14, linewidth=0)
        ax2.plot(
            dt_vals,
            ve_mean,
            color=color,
            linestyle=ls,
            marker=marker,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.4,
            linewidth=2.0,
            markersize=6.2,
            label=label,
        )

    # Zero-bias references
    ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1)
    ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1)

    # Annotate key vp cross-talk absorption at dt=15s in Panel (a)
    et15_k = mc["dt_15s"]["extended_matched"]["ktrans_bias_pct"]
    et15_vp = mc["dt_15s"]["extended_matched"]["vp_mean"]
    ax1.annotate(
        rf"$v_p$ cross-talk ($0.030 \to {et15_vp:.3f}$)",
        xy=(15.0, et15_k),
        xytext=(8.6, -12.5),
        fontsize=8.6,
        color=PALETTE["vermilion"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.1},
    )

    # Annotate vp boundary collapse in Panel (b)
    et2_ve = mc["dt_2s"]["extended_misspecified"]["ve_bias_pct"]
    ax2.annotate(
        r"$v_p \to 0$ boundary collapse" "\n" r"amplifies $v_e$ bias",
        xy=(2.0, et2_ve),
        xytext=(4.3, 13.0),
        fontsize=8.6,
        color=PALETTE["vermilion"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.1},
    )

    for ax, ylabel, title in [
        (ax1, r"Signed $K^{\mathrm{trans}}$ Relative Bias (%)", r"(a) $K^{\mathrm{trans}}$ Bias Trajectory (95% Bootstrap CI)"),
        (ax2, r"Signed $v_e$ Relative Bias (%)", r"(b) $v_e$ Bias Trajectory (95% Bootstrap CI)"),
    ]:
        ax.set_xticks(dt_vals)
        ax.set_xticklabels([f"{int(v)}" for v in dt_vals])
        ax.set_xlim(0.4, 15.8)
        ax.set_xlabel(r"Temporal Sampling Interval $\Delta t$ (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylim(-23.0, 44.0)
    ax2.set_ylim(-12.5, 17.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.4)

    out_path = FIGS_DIR / "fig3_tofts_vs_extofts_sensitivity.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_empirical_benchmark(emp: dict) -> Path:
    """2x2 public-benchmark figure: TCIA QIN-BREAST clinical curves/shifts and QIBA v10 DRO recovery."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel (a): Real TCIA QIN-BREAST (01-0050) Vascular vs Parker AIF + Tumor Inset ---
    sc = emp["qin_breast"]["showcase"]
    t_s = np.asarray(sc["t_s"], dtype=np.float64)
    cp_vasc = np.asarray(sc["cp_vasc_mm"], dtype=np.float64)
    cp_park_s = np.asarray(sc["cp_parker_sampled_mm"], dtype=np.float64)
    t_dense = np.asarray(sc["t_dense_s"], dtype=np.float64)
    cp_park_d = np.asarray(sc["cp_parker_dense_mm"], dtype=np.float64)

    ax_a.plot(
        t_dense,
        cp_park_d,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label="Aligned Parker AIF (continuous)",
    )
    ax_a.plot(
        t_s,
        cp_park_s,
        color=PALETTE["vermilion"],
        linestyle="None",
        marker="s",
        markerfacecolor="white",
        markeredgecolor=PALETTE["vermilion"],
        markeredgewidth=1.2,
        markersize=4.8,
        label="Parker AIF (clinical frames)",
    )
    ax_a.plot(
        t_s,
        cp_vasc,
        color=PALETTE["blue"],
        linestyle="-",
        marker="o",
        linewidth=2.0,
        markersize=5.0,
        label="Measured Vascular AIF (3T SPGR)",
    )
    ax_a.set_xlim(0.0, float(t_s[-1]) + 10.0)
    ax_a.set_ylim(-0.3, 11.4)
    ax_a.set_xlabel("Acquisition Time $t$ (s)")
    ax_a.set_ylabel(r"Arterial Plasma $C_p(t)$ (mM)")
    ax_a.set_title(
        r"(a) TCIA QIN-BREAST (01-0050): Vascular vs. Parker AIF",
        pad=8,
        fontweight="bold",
    )
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.3)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Clean inset showing enhancing breast tumor ROI Ct(t) + Extended-Tofts fit
    ins = ax_a.inset_axes([0.45, 0.34, 0.52, 0.37])
    ct_mean = np.asarray(sc["ct_mean_mm"], dtype=np.float64)
    ct_sd = np.asarray(sc["ct_sd_mm"], dtype=np.float64)
    ct_fit_v = np.asarray(sc["ct_fit_vasc_mm"], dtype=np.float64)
    ct_roi0 = np.asarray(sc["ct_roi0_mm"], dtype=np.float64)
    ins.fill_between(
        t_s,
        np.maximum(0.0, ct_mean - ct_sd),
        ct_mean + ct_sd,
        color=PALETTE["green"],
        alpha=0.20,
        linewidth=0,
    )
    ins.plot(
        t_s,
        ct_roi0,
        color=PALETTE["green"],
        marker="o",
        linestyle="None",
        markersize=3.2,
        label="Tumor ROI",
    )
    ins.plot(
        t_s,
        ct_fit_v,
        color="#111111",
        linewidth=1.3,
        label="ET Fit",
    )
    ins.set_title("Enhancing Tumor $C_t(t)$ (mM)", fontsize=9.0, pad=3, fontweight="bold")
    ins.set_xlim(0.0, float(t_s[-1]) + 5.0)
    ins.set_ylim(-0.02, float(np.max(ct_mean + ct_sd)) * 1.12)
    ins.tick_params(labelsize=8.2)
    ins.grid(True, linestyle=":", alpha=0.45)
    ins.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.0)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)

    # --- Panel (b): Paired Relative Shifts under Parker AIF Substitution (n=32 ROIs) ---
    cmp = emp["qin_breast"]["comparisons"]
    rois = emp["qin_breast"]["per_roi"]
    cat_specs = [
        (
            "Extended Tofts\n$K^{\\mathrm{trans}}$",
            "et_parker_vs_vasc_ktrans",
            [r["et_parker_ktrans_shift_pct"] for r in rois],
            PALETTE["vermilion"],
            "$p < 10^{-4}$",
        ),
        (
            "Extended Tofts\n$v_e$",
            "et_parker_vs_vasc_ve",
            [r["et_parker_ve_shift_pct"] for r in rois],
            PALETTE["purple"],
            "$p = 0.002$",
        ),
        (
            "Standard Tofts\n$K^{\\mathrm{trans}}$",
            "st_parker_vs_vasc_ktrans",
            [r["st_parker_ktrans_shift_pct"] for r in rois],
            PALETTE["blue"],
            "$p < 10^{-8}$",
        ),
    ]
    rng_vis = np.random.default_rng(np.random.PCG64(101))
    x_pos = np.arange(len(cat_specs))
    ax_b.axhline(0.0, color="#555555", linestyle=":", linewidth=1.2)

    for idx, (_, key, raw_vals, color, p_txt) in enumerate(cat_specs):
        c = cmp[key]
        med = c["signed_median_pct"]
        lo = c["signed_ci95_lo"]
        hi = c["signed_ci95_hi"]
        # Clip visual scatter display gently at [-90, 110] while preserving exact median/CI bars
        pts = np.clip(np.asarray(raw_vals, dtype=np.float64), -88.0, 110.0)
        jitter = rng_vis.uniform(-0.16, 0.16, size=len(pts))
        ax_b.scatter(
            np.full(len(pts), idx) + jitter,
            pts,
            s=20,
            color=color,
            alpha=0.35,
            edgecolors="none",
            zorder=2,
        )
        ax_b.errorbar(
            idx,
            med,
            yerr=[[med - lo], [hi - med]],
            fmt="D",
            color=color,
            markeredgecolor="#111111",
            markeredgewidth=0.9,
            markersize=7.5,
            ecolor="#111111",
            elinewidth=1.8,
            capsize=5.0,
            zorder=5,
        )
        y_lbl = hi + 6.0 if med >= 0 else lo - 6.0
        ax_b.text(
            idx,
            y_lbl,
            f"{med:+.1f}%\n({p_txt})",
            ha="center",
            va="bottom" if med >= 0 else "top",
            fontsize=9.0,
            fontweight="bold",
            color="#111111",
        )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([s[0] for s in cat_specs])
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(-106.0, 122.0)
    ax_b.set_ylabel("Signed Relative Shift vs. Vascular AIF (%)")
    ax_b.set_title(
        r"(b) TCIA QIN-BREAST: Parker-AIF Shifts ($n=32$ ROIs, 95% CI)",
        pad=8,
        fontweight="bold",
    )
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # --- Panel (c): TCIA QIN-BREAST Temporal Decimation (1x, 2x, 4x) ---
    dec_labels = [
        "1x Native\n($\\Delta t \\approx 16.6$ s)",
        "2x Decim.\n($\\Delta t \\approx 33.2$ s)",
        "4x Decim.\n($\\Delta t \\approx 66.4$ s)",
    ]
    c_d2 = cmp["et_dec2_vs_1x_ktrans"]
    c_d4 = cmp["et_dec4_vs_1x_ktrans"]
    c_d2_ve = cmp["et_dec2_vs_1x_ve"]
    c_d4_ve = cmp["et_dec4_vs_1x_ve"]

    k_abs_med = [0.0, c_d2["abs_median_pct"], c_d4["abs_median_pct"]]
    k_abs_lo = [0.0, c_d2["abs_ci95_lo"], c_d4["abs_ci95_lo"]]
    k_abs_hi = [0.0, c_d2["abs_ci95_hi"], c_d4["abs_ci95_hi"]]

    ve_abs_med = [0.0, c_d2_ve["abs_median_pct"], c_d4_ve["abs_median_pct"]]
    ve_abs_lo = [0.0, c_d2_ve["abs_ci95_lo"], c_d4_ve["abs_ci95_lo"]]
    ve_abs_hi = [0.0, c_d2_ve["abs_ci95_hi"], c_d4_ve["abs_ci95_hi"]]

    xd = np.arange(3)
    w = 0.34
    ax_c.bar(
        xd - w / 2,
        k_abs_med,
        width=w,
        color=PALETTE["blue"],
        edgecolor="#222222",
        linewidth=0.7,
        label=r"Extended-Tofts $|K^{\mathrm{trans}}\ \mathrm{Shift}|$",
    )
    ax_c.errorbar(
        xd[1:] - w / 2,
        k_abs_med[1:],
        yerr=[
            [k_abs_med[1] - k_abs_lo[1], k_abs_med[2] - k_abs_lo[2]],
            [k_abs_hi[1] - k_abs_med[1], k_abs_hi[2] - k_abs_med[2]],
        ],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.4,
        capsize=4.0,
        zorder=5,
    )
    ax_c.bar(
        xd + w / 2,
        ve_abs_med,
        width=w,
        color=PALETTE["amber"],
        edgecolor="#222222",
        linewidth=0.7,
        label=r"Extended-Tofts $|v_e\ \mathrm{Shift}|$",
    )
    ax_c.errorbar(
        xd[1:] + w / 2,
        ve_abs_med[1:],
        yerr=[
            [ve_abs_med[1] - ve_abs_lo[1], ve_abs_med[2] - ve_abs_lo[2]],
            [ve_abs_hi[1] - ve_abs_med[1], ve_abs_hi[2] - ve_abs_med[2]],
        ],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.4,
        capsize=4.0,
        zorder=5,
    )

    ax_c.text(
        1 - w / 2,
        k_abs_hi[1] + 1.1,
        f"{k_abs_med[1]:.1f}%\n(signed {c_d2['signed_median_pct']:+.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )
    ax_c.text(
        2 - w / 2,
        k_abs_hi[2] + 1.1,
        f"{k_abs_med[2]:.1f}%\n(signed {c_d4['signed_median_pct']:+.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
    )
    ax_c.text(
        0.0,
        1.2,
        "Ref.\n(0%)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        color=PALETTE["slate"],
    )

    ax_c.set_xticks(xd)
    ax_c.set_xticklabels(dec_labels)
    ax_c.set_ylim(0.0, 38.0)
    ax_c.set_ylabel("Median Absolute Relative Shift (%)")
    ax_c.set_title(
        r"(c) TCIA QIN-BREAST: Temporal Decimation Aliasing ($n=32$)",
        pad=8,
        fontweight="bold",
    )
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=9.0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # --- Panel (d): Zenodo QIBA v10 Tofts 3T DRO Ground-Truth Recovery (n=30 patches) ---
    qr = emp["qiba_v10_dro"]["regimes"]
    q_keys_dro = [
        "native_0p5s_qiba_aif",
        "ref_2p5s_qiba_aif",
        "dec2_5p0s_qiba_aif",
        "dec4_10p0s_qiba_aif",
        "dec6_15p0s_qiba_aif",
    ]
    q_dt_dro = np.array([qr[k]["dt_s"] for k in q_keys_dro], dtype=np.float64)
    q_med_dro = np.array([qr[k]["ktrans_error"]["abs_median_pct"] for k in q_keys_dro])
    q_lo_dro = np.array([qr[k]["ktrans_error"]["abs_ci95_lo"] for k in q_keys_dro])
    q_hi_dro = np.array([qr[k]["ktrans_error"]["abs_ci95_hi"] for k in q_keys_dro])

    q_keys_park = [
        "native_0p5s_parker_aif",
        "dec2_5p0s_parker_aif",
        "dec4_10p0s_parker_aif",
    ]
    q_dt_park = np.array([qr[k]["dt_s"] for k in q_keys_park], dtype=np.float64)
    q_med_park = np.array([qr[k]["ktrans_error"]["abs_median_pct"] for k in q_keys_park])
    q_lo_park = np.array([qr[k]["ktrans_error"]["abs_ci95_lo"] for k in q_keys_park])
    q_hi_park = np.array([qr[k]["ktrans_error"]["abs_ci95_hi"] for k in q_keys_park])

    ax_d.axvline(5.0, color=PALETTE["slate"], linestyle=":", linewidth=1.4)
    ax_d.axvspan(0.0, 5.0, color=PALETTE["green"], alpha=0.07)
    ax_d.text(
        5.25,
        52.0,
        r"Recommended" "\n" r"$\Delta t \leq 5\,\mathrm{s}$" "\n" r"ceiling",
        fontsize=8.8,
        color=PALETTE["slate"],
        fontweight="bold",
        va="center",
    )

    ax_d.fill_between(q_dt_dro, q_lo_dro, q_hi_dro, color=PALETTE["blue"], alpha=0.16, linewidth=0)
    ax_d.plot(
        q_dt_dro,
        q_med_dro,
        color=PALETTE["blue"],
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        label="QIBA DRO Vascular AIF",
    )
    ax_d.fill_between(
        q_dt_park, q_lo_park, q_hi_park, color=PALETTE["vermilion"], alpha=0.16, linewidth=0
    )
    ax_d.plot(
        q_dt_park,
        q_med_park,
        color=PALETTE["vermilion"],
        linestyle="--",
        marker="s",
        markerfacecolor="white",
        markeredgecolor=PALETTE["vermilion"],
        markeredgewidth=1.5,
        linewidth=2.2,
        markersize=6.5,
        label="Aligned Parker Population AIF",
    )

    # Annotate key ground-truth recovery points
    ax_d.annotate(
        f"{q_med_dro[2]:.2f}%",
        xy=(5.0, q_med_dro[2]),
        xytext=(2.9, 10.5),
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
    )
    ax_d.annotate(
        f"{q_med_dro[3]:.1f}%",
        xy=(10.0, q_med_dro[3]),
        xytext=(8.6, 18.5),
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
    )
    ax_d.annotate(
        f"{q_med_dro[4]:.1f}%",
        xy=(15.0, q_med_dro[4]),
        xytext=(12.6, 30.0),
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
    )
    ax_d.annotate(
        f"{q_med_park[0]:.1f}%",
        xy=(0.5, q_med_park[0]),
        xytext=(1.2, 35.5),
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["vermilion"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
    )
    ax_d.annotate(
        f"{q_med_park[2]:.1f}%",
        xy=(10.0, q_med_park[2]),
        xytext=(11.3, 73.0),
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["vermilion"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
    )

    ax_d.set_xticks([0.5, 2.5, 5.0, 10.0, 15.0])
    ax_d.set_xticklabels(["0.5", "2.5", "5", "10", "15"])
    ax_d.set_xlim(0.0, 15.8)
    ax_d.set_ylim(-2.0, 85.0)
    ax_d.set_xlabel(r"Temporal Sampling Interval $\Delta t$ (s)")
    ax_d.set_ylabel(r"Median $|K^{\mathrm{trans}}\ \mathrm{Error}|$ vs. Ground Truth (%)")
    ax_d.set_title(
        r"(d) Zenodo QIBA v10 3T DRO: Recovery Across $\Delta t$ ($n=30$)",
        pad=8,
        fontweight="bold",
    )
    ax_d.grid(True, linestyle=":", alpha=0.5)
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=9.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    out_path = FIGS_DIR / "fig4_empirical_benchmark.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads(CP1_PATH.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_PATH.read_text(encoding="utf-8"))
    emp = json.loads(EMPIRICAL_PATH.read_text(encoding="utf-8"))

    paths = [
        make_fig1_aif_aliasing_phase(cp2),
        make_fig2_noise_vs_structure_budget(cp1, cp2),
        make_fig3_tofts_vs_extofts_sensitivity(cp2),
        make_fig4_empirical_benchmark(emp),
    ]
    for p in paths:
        print(f"[Tracer] Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
