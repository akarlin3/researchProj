#!/usr/bin/env python3
"""Generate publication-grade vector figures for Project Forge from `results/forge_benchmark.json`.

Outputs:
  * `Forge/figures/fig1_dro_dose_maps.pdf`
  * `Forge/figures/fig2_dvh_tcp_bands.pdf`
  * `Forge/figures/fig3_penumbra_phase_diagram.pdf`
  * `Forge/figures/fig4_anatomical_imrt_benchmark.pdf`
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dose_engine import (
    DoseEngineConfig,
    IMRTBeamConfig,
    IMRTFluenceOptimizer,
    _upsample_nearest,
    build_baseline_soc_field,
    build_imrt_dose_influence_matrix,
    compute_lkb_ntcp,
    compute_tcp,
)
from .phantom import (
    PhantomConfig,
    SplitConformalCalibrator,
    fit_ivim_parameters,
    generate_anatomical_concave_dro,
    generate_tumor_dro,
    simulate_ivim_acquisition,
)
from .prescriptions import (
    PrescriptionConfig,
    imrt_naive_point_estimate_dpbn,
    imrt_robust_minimax_cvar_dpbn,
    imrt_uniform_soc_boost,
    naive_point_estimate_dpbn,
    oracle_dpbn,
    robust_minimax_cvar_dpbn,
    uniform_soc_boost,
)

# Consistent publication palette (colorblind-safe Okabe-Ito inspired)
COL_NAIVE = "#c93b2b"
COL_ROBUST = "#1b6ca8"
COL_SOC = "#595959"
COL_ORACLE = "#1f8a5b"
COL_OAR = "#0099ab"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def _draw_anatomy_contours(ax, dro, extent_mm) -> None:
    ny, nx = dro.cfg.shape_dose
    xs = np.linspace(extent_mm[0], extent_mm[1], nx)
    ys = np.linspace(extent_mm[2], extent_mm[3], ny)
    ax.contour(xs, ys, dro.tumor_mask.astype(float), levels=[0.5], colors="black", linewidths=1.15)
    ax.contour(
        xs,
        ys,
        dro.hypoxic_core_mask.astype(float),
        levels=[0.5],
        colors="white",
        linewidths=1.05,
        linestyles="--",
    )
    ax.contour(xs, ys, dro.oar_mask.astype(float), levels=[0.5], colors="#00e5ff", linewidths=1.2)


def make_fig1_dro_dose_maps(out_dir: Path, seed: int = 20261111) -> Path:
    """Figure 1: Spatial DRO ground truth, SNR=15 noisy IVIM + conformal UQ, and DPBN dose maps."""
    dro = generate_tumor_dro(PhantomConfig(seed=seed))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5)
    pcfg = PrescriptionConfig()
    base = build_baseline_soc_field(dro, dcfg)

    cal = SplitConformalCalibrator.fit(dro, snr=15.0, alpha=0.10, n_cal_scans=150, cal_seed=990000)
    # Representative deterministic realization from the master SeedSequence
    rep_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[4].spawn(1)[0])
    sig = simulate_ivim_acquisition(dro, snr=15.0, rng=rep_rng)
    fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
    iv = cal.predict_intervals(fd)

    soc_dose = uniform_soc_boost(dro, dcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]
    ora_dose = oracle_dpbn(dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]
    naive_dose = naive_point_estimate_dpbn(fd, dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]
    robust_dose = robust_minimax_cvar_dpbn(fd, iv, dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]

    ny, nx = dro.cfg.shape_dose
    half_x = 0.5 * nx * dro.cfg.dx_dose_mm
    half_y = 0.5 * ny * dro.cfg.dx_dose_mm
    extent = [-half_x, half_x, -half_y, half_y]

    fhat_up = _upsample_nearest(fd["f_hat"], dro.cfg.upsample_factor)
    width_f_up = _upsample_nearest(iv["f_hi"] - iv["f_lo"], dro.cfg.upsample_factor)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.9), constrained_layout=True)

    # (a) Ground-truth pO2 & contours
    ax = axes[0, 0]
    po2_vis = np.where(dro.tumor_mask, dro.po2_mmhg_true, np.nan)
    ax.imshow(np.where(dro.oar_mask, 1.0, 0.0), cmap="Greys", vmin=0, vmax=3.0, origin="lower", extent=extent)
    im_a = ax.imshow(po2_vis, cmap="magma", vmin=1.5, vmax=34.0, origin="lower", extent=extent)
    _draw_anatomy_contours(ax, dro, extent)
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)
    cb_a.set_label("True $\\mathrm{pO}_2$ (mmHg)")
    ax.set_title("(a) Ground-truth tumor $\\mathrm{pO}_2$ & OAR")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.text(
        0.03,
        0.04,
        "Black: GTV   White --: Hypoxic core\nCyan: Serial OAR",
        transform=ax.transAxes,
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.86, edgecolor="none"),
    )

    # (b) Noisy SNR=15 point estimate f_hat
    ax = axes[0, 1]
    im_b = ax.imshow(fhat_up, cmap="viridis", vmin=0.0, vmax=0.32, origin="lower", extent=extent)
    _draw_anatomy_contours(ax, dro, extent)
    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03)
    cb_b.set_label("Estimated $\\hat{f}$")
    ax.set_title("(b) Noisy IVIM $\\hat{f}$ ($\\mathrm{SNR}=15$, $\\Delta x=3\\,\\mathrm{mm}$)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")

    # (c) Split-conformal 90% interval width
    ax = axes[0, 2]
    w_vis = np.where(dro.tumor_mask, width_f_up, np.nan)
    ax.imshow(np.zeros_like(width_f_up), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=extent)
    im_c = ax.imshow(w_vis, cmap="plasma", vmin=0.10, vmax=0.34, origin="lower", extent=extent)
    _draw_anatomy_contours(ax, dro, extent)
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03)
    cb_c.set_label("90% Interval Width $\\Delta f_{90}$")
    ax.set_title("(c) Split-conformal width $f_{\\mathrm{hi}} - f_{\\mathrm{lo}}$")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")

    # (d) Naive DPBN delivered dose
    ax = axes[1, 0]
    im_d = ax.imshow(naive_dose, cmap="inferno", vmin=32.0, vmax=84.0, origin="lower", extent=extent)
    _draw_anatomy_contours(ax, dro, extent)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03)
    cb_d.set_label("Delivered Dose (Gy)")
    tcp_n = compute_tcp(naive_dose, dro, dcfg)["tcp_total"]
    ntcp_n = 100.0 * compute_lkb_ntcp(naive_dose, dro.oar_mask, dcfg)["ntcp"]
    ax.set_title("(d) Naive Point-Estimate DPBN ($\\sigma_{\\mathrm{dose}}=1.5\\,\\mathrm{mm}$)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.axhline(0.0, color="white", ls=":", lw=0.8, alpha=0.75)
    ax.text(
        0.03,
        0.04,
        f"Sample TCP = {tcp_n:.3f}\nOAR NTCP = {ntcp_n:.1f}%",
        transform=ax.transAxes,
        fontsize=7.2,
        fontweight="bold",
        color="#7a1209",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"),
    )

    # (e) Robust Minimax / CVaR DPBN delivered dose
    ax = axes[1, 1]
    im_e = ax.imshow(robust_dose, cmap="inferno", vmin=32.0, vmax=84.0, origin="lower", extent=extent)
    _draw_anatomy_contours(ax, dro, extent)
    cb_e = fig.colorbar(im_e, ax=ax, fraction=0.046, pad=0.03)
    cb_e.set_label("Delivered Dose (Gy)")
    tcp_r = compute_tcp(robust_dose, dro, dcfg)["tcp_total"]
    ntcp_r = 100.0 * compute_lkb_ntcp(robust_dose, dro.oar_mask, dcfg)["ntcp"]
    ax.set_title("(e) Robust $\\mathrm{CVaR}_{0.90}$ DPBN ($\\sigma_{\\mathrm{dose}}=1.5\\,\\mathrm{mm}$)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.axhline(0.0, color="white", ls=":", lw=0.8, alpha=0.75)
    ax.text(
        0.03,
        0.04,
        f"Sample TCP = {tcp_r:.3f}\nOAR NTCP = {ntcp_r:.1f}% (<5%)",
        transform=ax.transAxes,
        fontsize=7.2,
        fontweight="bold",
        color="#0e4870",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"),
    )

    # (f) 1D midline profile across core -> rim -> abutting OAR
    ax = axes[1, 2]
    mid_y = ny // 2
    xs = np.linspace(extent[0], extent[1], nx)
    hyp_1d = dro.hypoxic_core_mask[mid_y]
    oar_1d = dro.oar_mask[mid_y]
    if np.any(hyp_1d):
        ax.axvspan(xs[hyp_1d].min(), xs[hyp_1d].max(), color="#ffd8b1", alpha=0.45, label="Hypoxic core")
    if np.any(oar_1d):
        ax.axvspan(xs[oar_1d].min(), xs[oar_1d].max(), color="#bdecf2", alpha=0.55, label="Serial OAR")

    ax.plot(xs, soc_dose[mid_y], color=COL_SOC, ls="--", lw=1.4, label="Uniform SOC")
    ax.plot(xs, ora_dose[mid_y], color=COL_ORACLE, ls="-.", lw=1.5, label="Oracle DPBN")
    ax.plot(xs, naive_dose[mid_y], color=COL_NAIVE, lw=1.5, alpha=0.9, label="Naive DPBN")
    ax.plot(xs, robust_dose[mid_y], color=COL_ROBUST, lw=1.85, label="Robust CVaR DPBN")
    ax.axhline(1.07 * dcfg.dose_ref_gy, color="#888888", ls=":", lw=0.9)
    ax.text(-29.2, 1.07 * dcfg.dose_ref_gy + 1.1, "$107\\%\\,D_{\\mathrm{ref}}$", fontsize=6.8, color="#555555")
    ax.set_xlim(-30.0, 32.0)
    ax.set_ylim(24.0, 86.0)
    ax.set_xlabel("Midline position $x$ at $y=0\\,\\mathrm{mm}$ (mm)")
    ax.set_ylabel("Delivered Dose (Gy)")
    ax.set_title("(f) Midline tumor-to-OAR dose profile")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower left", ncol=2, framealpha=0.92, fontsize=6.6)

    out_path = out_dir / "fig1_dro_dose_maps.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig2_dvh_tcp_bands(bench: dict, out_dir: Path) -> Path:
    """Figure 2: Ensemble N=1,000 DVH 90% bands (SNR=15) and SNR 50 -> 15 radiobiological curves."""
    bins = np.asarray(bench["experiment_2_robust_optimization"]["dvh_dose_bins_gy"], dtype=float)
    dvh_soc = bench["experiment_2_robust_optimization"]["dvh_uniform_soc"]
    dvh_ora = bench["experiment_2_robust_optimization"]["dvh_oracle_dpbn"]
    dvh_15 = bench["experiment_2_robust_optimization"]["dvh_mc_bands_by_snr"]["15"]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), constrained_layout=True)

    panel_specs = [
        ("hypoxic_core", "(a) Hypoxic Core DVH ($\\mathrm{SNR}=15$)", (52.0, 84.0)),
        ("normoxic_rim", "(b) Normoxic Rim DVH ($\\mathrm{SNR}=15$)", (48.0, 82.0)),
        ("oar", "(c) Abutting OAR DVH ($\\mathrm{SNR}=15$)", (36.0, 74.0)),
    ]
    for col_i, (reg_key, title_str, xlim) in enumerate(panel_specs):
        ax = axes[0, col_i]
        nb = dvh_15["naive"][reg_key]
        rb = dvh_15["robust"][reg_key]

        ax.fill_between(bins, nb["p05"], nb["p95"], color=COL_NAIVE, alpha=0.18, label="Naive 5–95% band")
        ax.fill_between(bins, rb["p05"], rb["p95"], color=COL_ROBUST, alpha=0.24, label="Robust 5–95% band")
        ax.plot(bins, dvh_soc[reg_key], color=COL_SOC, ls="--", lw=1.35, label="Uniform SOC")
        ax.plot(bins, dvh_ora[reg_key], color=COL_ORACLE, ls="-.", lw=1.45, label="Oracle DPBN")
        ax.plot(bins, nb["p50"], color=COL_NAIVE, lw=1.7, label="Naive median")
        ax.plot(bins, rb["p50"], color=COL_ROBUST, lw=1.85, label="Robust median")

        if reg_key == "normoxic_rim":
            hot_gy = 1.07 * bench["radiobiology_config"]["dose_ref_gy"]
            ax.axvline(hot_gy, color="#666666", ls=":", lw=1.0)
            ax.text(hot_gy + 0.6, 62.0, "$107\\%\\,D_{\\mathrm{ref}}$\n(spurious)", fontsize=6.9, color="#444444")

        ax.set_xlim(*xlim)
        ax.set_ylim(-2.0, 103.0)
        ax.set_xlabel("Dose $D$ (Gy)")
        ax.set_ylabel("Volume $V(D)$ (%)")
        ax.set_title(title_str)
        ax.grid(True, alpha=0.25, lw=0.5)
        if col_i == 0:
            ax.legend(loc="lower left", fontsize=6.6, framealpha=0.92)

    # Bottom row: SNR = 50 -> 15 curves
    snr_keys = ["50", "35", "25", "20", "15"]
    snrs = np.array([float(k) for k in snr_keys])
    by_snr = bench["experiment_1_hotspot_instability"]["by_snr"]

    soc_15 = bench["baselines_by_sigma_mm"]["uniform_soc"]["1.5"]
    ora_15 = bench["baselines_by_sigma_mm"]["oracle_dpbn"]["1.5"]

    # (d) Expected TCP vs SNR
    ax = axes[1, 0]
    n_tcp = [by_snr[k]["naive"]["tcp"]["mean"] for k in snr_keys]
    n_p25 = [by_snr[k]["naive"]["tcp"]["median"] - 0.5 * by_snr[k]["naive"]["tcp"]["iqr"] for k in snr_keys]
    n_p75 = [by_snr[k]["naive"]["tcp"]["median"] + 0.5 * by_snr[k]["naive"]["tcp"]["iqr"] for k in snr_keys]
    r_tcp = [by_snr[k]["robust"]["tcp"]["mean"] for k in snr_keys]
    r_p25 = [by_snr[k]["robust"]["tcp"]["median"] - 0.5 * by_snr[k]["robust"]["tcp"]["iqr"] for k in snr_keys]
    r_p75 = [by_snr[k]["robust"]["tcp"]["median"] + 0.5 * by_snr[k]["robust"]["tcp"]["iqr"] for k in snr_keys]

    ax.axhline(ora_15["tcp"], color=COL_ORACLE, ls="-.", lw=1.35, label="Oracle ceiling")
    ax.axhline(soc_15["tcp"], color=COL_SOC, ls="--", lw=1.35, label="Uniform SOC")
    ax.fill_between(snrs, n_p25, n_p75, color=COL_NAIVE, alpha=0.16)
    ax.fill_between(snrs, r_p25, r_p75, color=COL_ROBUST, alpha=0.20)
    ax.plot(snrs, n_tcp, "-o", color=COL_NAIVE, lw=1.8, ms=4.8, label="Naive DPBN (mean $\\pm$ IQR)")
    ax.plot(snrs, r_tcp, "-s", color=COL_ROBUST, lw=1.9, ms=4.8, label="Robust CVaR DPBN")
    ax.invert_xaxis()
    ax.set_xlabel("Imaging $\\mathrm{SNR}_{b=0}$ (high $\\rightarrow$ noisy)")
    ax.set_ylabel("Expected Tumor Control Prob. (TCP)")
    ax.set_title("(d) TCP degradation vs. imaging SNR")
    ax.set_ylim(0.36, 0.78)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower left", fontsize=6.7, framealpha=0.92)

    # (e) Spurious normoxic V107 vs SNR
    ax = axes[1, 1]
    n_sp = [by_snr[k]["naive"]["v107_spurious_normoxic_pct"]["mean"] for k in snr_keys]
    n_sp_hi = [by_snr[k]["naive"]["v107_spurious_normoxic_pct"]["p95"] for k in snr_keys]
    n_sp_lo = [by_snr[k]["naive"]["v107_spurious_normoxic_pct"]["p05"] for k in snr_keys]
    r_sp = [by_snr[k]["robust"]["v107_spurious_normoxic_pct"]["mean"] for k in snr_keys]
    r_sp_hi = [by_snr[k]["robust"]["v107_spurious_normoxic_pct"]["p95"] for k in snr_keys]
    r_sp_lo = [by_snr[k]["robust"]["v107_spurious_normoxic_pct"]["p05"] for k in snr_keys]

    ax.fill_between(snrs, n_sp_lo, n_sp_hi, color=COL_NAIVE, alpha=0.16)
    ax.fill_between(snrs, r_sp_lo, r_sp_hi, color=COL_ROBUST, alpha=0.20)
    ax.plot(snrs, n_sp, "-o", color=COL_NAIVE, lw=1.8, ms=4.8, label="Naive DPBN (mean, 5–95%)")
    ax.plot(snrs, r_sp, "-s", color=COL_ROBUST, lw=1.9, ms=4.8, label="Robust CVaR DPBN")
    ax.invert_xaxis()
    ax.set_xlabel("Imaging $\\mathrm{SNR}_{b=0}$ (high $\\rightarrow$ noisy)")
    ax.set_ylabel("Spurious Normoxic $V_{107}$ (%)")
    ax.set_title("(e) Spurious hot-spots in normoxic rim")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.92)

    # (f) OAR LKB NTCP vs SNR
    ax = axes[1, 2]
    n_nt_mean = [100.0 * by_snr[k]["naive"]["ntcp"]["mean"] for k in snr_keys]
    n_nt_p95 = [100.0 * by_snr[k]["naive"]["ntcp"]["p95"] for k in snr_keys]
    r_nt_mean = [100.0 * by_snr[k]["robust"]["ntcp"]["mean"] for k in snr_keys]
    r_nt_max = [100.0 * by_snr[k]["robust"]["ntcp"]["max"] for k in snr_keys]

    ax.axhline(5.0, color="#b30000", ls="--", lw=1.35, label="5.0% NTCP safety cap")
    ax.plot(snrs, n_nt_p95, ":^", color=COL_NAIVE, lw=1.45, ms=4.5, label="Naive 95th percentile")
    ax.plot(snrs, n_nt_mean, "-o", color=COL_NAIVE, lw=1.8, ms=4.8, label="Naive mean NTCP")
    ax.plot(snrs, r_nt_max, ":v", color=COL_ROBUST, lw=1.45, ms=4.5, label="Robust worst-case (max)")
    ax.plot(snrs, r_nt_mean, "-s", color=COL_ROBUST, lw=1.9, ms=4.8, label="Robust mean NTCP")
    ax.invert_xaxis()
    ax.set_xlabel("Imaging $\\mathrm{SNR}_{b=0}$ (high $\\rightarrow$ noisy)")
    ax.set_ylabel("Abutting OAR LKB NTCP (%)")
    ax.set_title("(f) Serial OAR complication risk ($N=1,000$)")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.92)

    out_path = out_dir / "fig2_dvh_tcp_bands.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_fig3_penumbra_phase_diagram(bench: dict, out_dir: Path) -> Path:
    """Figure 3: Penumbra sigma_dose vs imaging SNR phase diagram & resolution trade-off."""
    exp3 = bench["experiment_3_penumbra_phase_diagram"]
    snrs = np.asarray(exp3["snrs"], dtype=float)
    sigmas = np.asarray(exp3["sigmas_dose_mm"], dtype=float)
    dx_img = float(exp3["dx_img_mm"])

    # Order rows from low SNR (bottom) to high SNR (top) for intuitive Cartesian reading
    snrs_sorted = np.sort(snrs)
    n_r, n_c = snrs_sorted.size, sigmas.size
    dtcp_mat = np.zeros((n_r, n_c))
    spur_mat = np.zeros((n_r, n_c))
    lookup = {(round(c["snr"], 1), round(c["sigma_dose_mm"], 1)): c for c in exp3["grid"]}

    for i, s_val in enumerate(snrs_sorted):
        for j, sd_val in enumerate(sigmas):
            cell = lookup[(round(float(s_val), 1), round(float(sd_val), 1))]
            dtcp_mat[i, j] = 100.0 * cell["delta_tcp_robust_minus_naive"]["mean"]
            spur_mat[i, j] = cell["naive_spurious_v107_normoxic_pct"]

    fig, axes = plt.subplots(1, 3, figsize=(11.9, 4.55), constrained_layout=True)

    # Boundary between Pi_blur < 1 (col 2: 2.5 mm) and Pi_blur >= 1 (col 3: 3.0 mm)
    idx_div = 2.5

    # (a) Phase diagram: Delta TCP (percentage points)
    ax = axes[0]
    im_a = ax.imshow(dtcp_mat, cmap="RdYlBu_r", vmin=-1.5, vmax=13.0, aspect="auto", origin="lower")
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)
    cb_a.set_label("$\\Delta\\mathrm{TCP}$ (Robust $-$ Naive, % pts)")
    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels([f"{s:.1f}" for s in sigmas])
    ax.set_yticks(np.arange(n_r))
    ax.set_yticklabels([f"{int(s)}" for s in snrs_sorted])
    ax.set_xlabel("Dose penumbra $\\sigma_{\\mathrm{dose}}$ (mm)   [dashed: $\\Pi_{\\mathrm{blur}}=1$]")
    ax.set_ylabel("Imaging $\\mathrm{SNR}_{b=0}$")
    ax.set_title("(a) Value of explicit UQ ($\\Delta\\mathrm{TCP}$, % pts)", pad=10)
    ax.axvline(idx_div, color="white", ls="--", lw=1.6)
    for i in range(n_r):
        for j in range(n_c):
            val = dtcp_mat[i, j]
            txt_col = "white" if (val > 7.2 or val < 0.9) else "black"
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=6.5, fontweight="normal", color=txt_col)

    # (b) Phase map: Naive spurious normoxic V107 (%)
    ax = axes[1]
    im_b = ax.imshow(spur_mat, cmap="YlOrRd", vmin=0.0, vmax=17.0, aspect="auto", origin="lower")
    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03)
    cb_b.set_label("Naive Spurious Normoxic $V_{107}$ (%)")
    ax.set_xticks(np.arange(n_c))
    ax.set_xticklabels([f"{s:.1f}" for s in sigmas])
    ax.set_yticks(np.arange(n_r))
    ax.set_yticklabels([f"{int(s)}" for s in snrs_sorted])
    ax.axvline(idx_div, color="black", ls="--", lw=1.45)
    ax.set_xlabel("Dose penumbra $\\sigma_{\\mathrm{dose}}$ (mm)   [dashed: $\\Pi_{\\mathrm{blur}}=1$]")
    ax.set_ylabel("Imaging $\\mathrm{SNR}_{b=0}$")
    ax.set_title("(b) Physical blur damps Naive hot-spots", pad=10)
    for i in range(n_r):
        for j in range(n_c):
            val = spur_mat[i, j]
            txt_col = "white" if val > 9.5 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.5, color=txt_col)

    # (c) Achievable TCP vs penumbra at SNR = 15 (showing resolution ceiling vs blur regularization)
    ax = axes[2]
    ora_curve = [lookup[(15.0, round(float(sd), 1))]["oracle_tcp"] for sd in sigmas]
    rob_curve = [lookup[(15.0, round(float(sd), 1))]["robust_tcp_mean"] for sd in sigmas]
    nai_curve = [lookup[(15.0, round(float(sd), 1))]["naive_tcp_mean"] for sd in sigmas]
    soc_curve = [lookup[(15.0, round(float(sd), 1))]["soc_tcp"] for sd in sigmas]

    ax.axvline(dx_img, color="black", ls="--", lw=1.2)
    ax.axvspan(1.4, dx_img, color="#fde2dc", alpha=0.32, label="Mandatory UQ ($\\Pi_{\\mathrm{blur}}<1$)")
    ax.axvspan(dx_img, 6.1, color="#dceefb", alpha=0.32, label="Blur-regularized ($\\Pi_{\\mathrm{blur}}>1$)")
    ax.plot(sigmas, ora_curve, "-.^", color=COL_ORACLE, lw=1.6, ms=4.8, label="Oracle ceiling")
    ax.plot(sigmas, rob_curve, "-s", color=COL_ROBUST, lw=1.9, ms=4.8, label="Robust CVaR DPBN")
    ax.plot(sigmas, nai_curve, "-o", color=COL_NAIVE, lw=1.8, ms=4.8, label="Naive DPBN")
    ax.plot(sigmas, soc_curve, "--", color=COL_SOC, lw=1.4, label="Uniform SOC")

    ax.set_xlim(1.35, 6.15)
    ax.set_ylim(0.40, 0.78)
    ax.set_xlabel("Dose penumbra $\\sigma_{\\mathrm{dose}}$ (mm)")
    ax.set_ylabel("Expected TCP at $\\mathrm{SNR}=15$")
    ax.set_title("(c) Resolution–noise trade-off ($\\mathrm{SNR}=15$)", pad=32)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", fontsize=6.4, framealpha=0.92)

    sec_ax = ax.secondary_xaxis("top", functions=(lambda x: x / dx_img, lambda r: r * dx_img))
    sec_ax.set_xlabel("$\\Pi_{\\mathrm{blur}} = \\sigma_{\\mathrm{dose}} / \\Delta x_{\\mathrm{img}}$", fontsize=7.6, labelpad=4)

    out_path = out_dir / "fig3_penumbra_phase_diagram.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def _draw_concave_contours(ax, dro, extent_mm) -> None:
    ny, nx = dro.cfg.shape_dose
    xs = np.linspace(extent_mm[0], extent_mm[1], nx)
    ys = np.linspace(extent_mm[2], extent_mm[3], ny)
    ax.contour(xs, ys, dro.tumor_mask.astype(float), levels=[0.5], colors="black", linewidths=1.2)
    ax.contour(
        xs,
        ys,
        dro.hypoxic_core_mask.astype(float),
        levels=[0.5],
        colors="white",
        linewidths=1.05,
        linestyles="--",
    )
    ax.contour(xs, ys, dro.oar_mask.astype(float), levels=[0.5], colors="#00e5ff", linewidths=1.2)
    if dro.lumen_mask is not None and np.any(dro.lumen_mask):
        ax.contour(
            xs,
            ys,
            dro.lumen_mask.astype(float),
            levels=[0.5],
            colors="#ffe066",
            linewidths=1.0,
            linestyles=":",
        )


def make_fig4_anatomical_imrt_benchmark(bench: dict, out_dir: Path, seed: int = 20261111) -> Path:
    """Figure 4: Non-circular concave GTV-OAR 9-beam IMRT + 1.5 T luminal ERE benchmark."""
    dro = generate_anatomical_concave_dro(PhantomConfig(seed=seed))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5, b_field_tesla=1.5)
    pcfg = PrescriptionConfig(boost_gain=1.24)
    beam_cfg = IMRTBeamConfig()

    d_dep, _ = build_imrt_dose_influence_matrix(dro, sigma_dose_mm=1.5, b_field_tesla=1.5, beam_cfg=beam_cfg)
    imrt_opt = IMRTFluenceOptimizer(dro, d_dep, dose_ref_gy=dcfg.dose_ref_gy)
    soc_plan = imrt_uniform_soc_boost(dro, imrt_opt, dose_cfg=dcfg, presc_cfg=pcfg)

    cal = SplitConformalCalibrator.fit(dro, snr=15.0, alpha=0.10, n_cal_scans=150, cal_seed=995000)
    rep_rng = np.random.default_rng(np.random.SeedSequence(seed + 5000).spawn(1)[0])
    sig = simulate_ivim_acquisition(dro, snr=15.0, rng=rep_rng, family="biexp")
    fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
    iv = cal.predict_intervals(fd)

    naive_dose = imrt_naive_point_estimate_dpbn(
        fd,
        dro,
        imrt_opt,
        dose_cfg=dcfg,
        presc_cfg=pcfg,
        oar_hinge_gy=soc_plan["oar_hinge_gy"],
        oar_weight=soc_plan["oar_weight"],
    )["dose"]
    robust_dose = imrt_robust_minimax_cvar_dpbn(
        fd, iv, dro, imrt_opt, dose_cfg=dcfg, presc_cfg=pcfg, sigma_dose_mm=1.5
    )["dose"]

    ny, nx = dro.cfg.shape_dose
    half_x = 0.5 * nx * dro.cfg.dx_dose_mm
    half_y = 0.5 * ny * dro.cfg.dx_dose_mm
    extent = [-half_x, half_x, -half_y, half_y]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), constrained_layout=True)

    # (a) Concave anatomy + 9 coplanar IMRT beams + 1.5 T B0
    ax = axes[0, 0]
    bg = np.where(dro.lumen_mask, 2.3, np.where(dro.oar_mask, 0.9, 0.15))
    ax.imshow(bg, cmap="Greys", vmin=0.0, vmax=3.0, origin="lower", extent=extent)
    po2_vis = np.where(dro.tumor_mask, dro.po2_mmhg_true, np.nan)
    im_a = ax.imshow(po2_vis, cmap="magma", vmin=1.5, vmax=34.0, origin="lower", extent=extent)
    _draw_concave_contours(ax, dro, extent)
    for ang_deg in beam_cfg.gantry_angles_deg:
        th = np.deg2rad(ang_deg)
        r_outer, r_inner = 33.5, 26.5
        x0, y0 = r_outer * np.sin(th), r_outer * np.cos(th)
        x1, y1 = r_inner * np.sin(th), r_inner * np.cos(th)
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color="#2b2b2b", lw=0.95, mutation_scale=8),
        )
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)
    cb_a.set_label("True $\\mathrm{pO}_2$ (mmHg)")
    ax.set_title("(a) Concave GTV / luminal OAR & 9-beam IMRT ($1.5\\,\\mathrm{T}$)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.text(
        0.03,
        0.04,
        "Black: Concave GTV   White --: Hypoxic horns\nCyan: Rectal/luminal wall   Yellow ..: Gas lumen\nArrows: 9 coplanar IMRT beams ($\\mathbf{B}_0 = 1.5\\,\\mathrm{T}\\,\\odot$)",
        transform=ax.transAxes,
        fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.88, edgecolor="none"),
    )

    # (b) Naive Point-Estimate 9-beam IMRT + 1.5 T ERE dose map
    ax = axes[0, 1]
    im_b = ax.imshow(naive_dose, cmap="inferno", vmin=10.0, vmax=86.0, origin="lower", extent=extent)
    _draw_concave_contours(ax, dro, extent)
    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03)
    cb_b.set_label("Delivered IMRT Dose (Gy)")
    tcp_n = compute_tcp(naive_dose, dro, dcfg)["tcp_total"]
    ntcp_n = 100.0 * compute_lkb_ntcp(naive_dose, dro.oar_mask, dcfg)["ntcp"]
    ax.set_title("(b) Naive DPBN 9-beam IMRT ($\\mathrm{SNR}=15,\\;\\sigma_{\\mathrm{dose}}=1.5\\,\\mathrm{mm}$)")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.text(
        0.03,
        0.04,
        f"Sample TCP = {tcp_n:.3f}\nLuminal OAR NTCP = {ntcp_n:.1f}% (>5% ERE spill)",
        transform=ax.transAxes,
        fontsize=7.0,
        fontweight="bold",
        color="#7a1209",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"),
    )

    # (c) Split-Conformal Robust CVaR_0.90 9-beam IMRT + 1.5 T ERE dose map
    ax = axes[1, 0]
    im_c = ax.imshow(robust_dose, cmap="inferno", vmin=10.0, vmax=86.0, origin="lower", extent=extent)
    _draw_concave_contours(ax, dro, extent)
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03)
    cb_c.set_label("Delivered IMRT Dose (Gy)")
    tcp_r = compute_tcp(robust_dose, dro, dcfg)["tcp_total"]
    ntcp_r = 100.0 * compute_lkb_ntcp(robust_dose, dro.oar_mask, dcfg)["ntcp"]
    ax.set_title("(c) Split-Conformal Robust $\\mathrm{CVaR}_{0.90}$ 9-beam IMRT")
    ax.set_xlabel("$x$ (mm)")
    ax.set_ylabel("$y$ (mm)")
    ax.text(
        0.03,
        0.04,
        f"Sample TCP = {tcp_r:.3f}\nLuminal OAR NTCP = {ntcp_r:.1f}% (<5% gated)",
        transform=ax.transAxes,
        fontsize=7.0,
        fontweight="bold",
        color="#0e4870",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", alpha=0.90, edgecolor="none"),
    )

    # (d) N = 500 MC TCP & NTCP breach comparison across sigma_dose in {1.5, 3.0, 5.0} mm
    ax = axes[1, 1]
    exp4 = bench["experiment_4_anatomical_concave_imrt"]
    sig_list = np.asarray(exp4["sigmas_dose_mm"], dtype=float)
    dx_img = float(bench["dro_summary"]["dx_img_mm"])
    by_s = exp4["by_sigma_mm"]

    ora_vals = [by_s[f"{s:.1f}"]["oracle_dpbn"]["tcp"] for s in sig_list]
    soc_vals = [by_s[f"{s:.1f}"]["uniform_soc"]["tcp"] for s in sig_list]
    rob_vals = [by_s[f"{s:.1f}"]["robust"]["tcp"]["mean"] for s in sig_list]
    rob_lo = [by_s[f"{s:.1f}"]["robust"]["tcp"]["mean_ci95"][1] for s in sig_list]
    rob_hi = [by_s[f"{s:.1f}"]["robust"]["tcp"]["mean_ci95"][2] for s in sig_list]
    nai_vals = [by_s[f"{s:.1f}"]["naive"]["tcp"]["mean"] for s in sig_list]
    nai_lo = [by_s[f"{s:.1f}"]["naive"]["tcp"]["mean_ci95"][1] for s in sig_list]
    nai_hi = [by_s[f"{s:.1f}"]["naive"]["tcp"]["mean_ci95"][2] for s in sig_list]

    ax.axvline(dx_img, color="black", ls="--", lw=1.15)
    ax.axvspan(1.2, dx_img, color="#fde2dc", alpha=0.28, label="Sharp bixels ($\\Pi_{\\mathrm{blur}}<1$)")
    ax.axvspan(dx_img, 5.3, color="#dceefb", alpha=0.28, label="Blur-regularized ($\\Pi_{\\mathrm{blur}}>1$)")
    ax.plot(sig_list, ora_vals, "-.^", color=COL_ORACLE, lw=1.7, ms=5.2, label="IMRT Oracle ceiling")
    ax.errorbar(
        sig_list,
        rob_vals,
        yerr=[np.subtract(rob_vals, rob_lo), np.subtract(rob_hi, rob_vals)],
        fmt="-s",
        color=COL_ROBUST,
        lw=1.9,
        ms=5.2,
        capsize=3,
        label="Robust $\\mathrm{CVaR}_{0.90}$ (0% OAR breach)",
    )
    ax.errorbar(
        sig_list,
        nai_vals,
        yerr=[np.subtract(nai_vals, nai_lo), np.subtract(nai_hi, nai_vals)],
        fmt="-o",
        color=COL_NAIVE,
        lw=1.8,
        ms=5.0,
        capsize=3,
        label="Naive DPBN (mean, 95% CI)",
    )
    ax.plot(sig_list, soc_vals, "--d", color=COL_SOC, lw=1.45, ms=4.6, label="Uniform SOC IMRT")

    for s_val, y_n in zip(sig_list, nai_vals):
        br = 100.0 * by_s[f"{s_val:.1f}"]["naive"]["ntcp_exceed_5pct_rate"]
        ax.annotate(
            f"Naive NTCP>5%:\n{br:.0f}%",
            xy=(s_val, y_n),
            xytext=(0, -24 if s_val < 2.0 else -26),
            textcoords="offset points",
            ha="center",
            fontsize=6.4,
            color="#8a1c11",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", alpha=0.85, edgecolor="none"),
        )

    ax.set_xlim(1.2, 5.3)
    ax.set_ylim(0.22, 0.83)
    ax.set_xticks(sig_list)
    ax.set_xlabel("IMRT beamlet penumbra $\\sigma_{\\mathrm{dose}}$ (mm)")
    ax.set_ylabel(f"Expected TCP ($N={exp4['n_mc']}$ MC, $\\mathrm{{SNR}}=15$)")
    ax.set_title("(d) Concave 9-beam IMRT $\\Pi_{\\mathrm{blur}}$ transition", pad=32)
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", fontsize=6.2, framealpha=0.92)

    sec_d = ax.secondary_xaxis("top", functions=(lambda x: x / dx_img, lambda r: r * dx_img))
    sec_d.set_xticks(sig_list / dx_img)
    sec_d.set_xticklabels([f"{s / dx_img:.2f}" for s in sig_list])
    sec_d.set_xlabel("$\\Pi_{\\mathrm{blur}} = \\sigma_{\\mathrm{dose}} / \\Delta x_{\\mathrm{img}}$", fontsize=7.6, labelpad=4)

    out_path = out_dir / "fig4_anatomical_imrt_benchmark.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main() -> int:
    _configure_matplotlib()
    forge_root = Path(__file__).resolve().parent.parent
    bench_path = forge_root / "results" / "forge_benchmark.json"
    out_dir = forge_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads(bench_path.read_text())
    seed = int(bench["metadata"]["seed"])
    f1 = make_fig1_dro_dose_maps(out_dir, seed=seed)
    f2 = make_fig2_dvh_tcp_bands(bench, out_dir)
    f3 = make_fig3_penumbra_phase_diagram(bench, out_dir)
    f4 = make_fig4_anatomical_imrt_benchmark(bench, out_dir, seed=seed)
    for p in (f1, f2, f3, f4):
        print(f"  wrote {p.relative_to(forge_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
