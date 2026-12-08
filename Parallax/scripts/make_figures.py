#!/usr/bin/env python3
"""Generate publication-grade CP3 vector PDF figures for Parallax (`Agg`, `viridis`/`cividis`).

Reads strictly from `results/cp1_summary.json` and `results/cp2_sweep.json` and emits:
  1. `figures/fig1_crlb_aliasing_phase.pdf`
  2. `figures/fig2_distance_extinction_degeneracy.pdf`
  3. `figures/fig3_empirical_benchmark.pdf` (CP2b, from `results/empirical_summary.json`)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CP1_JSON = ROOT / "results" / "cp1_summary.json"
CP2_JSON = ROOT / "results" / "cp2_sweep.json"
FIGS_DIR = ROOT / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_fig1_phase(cp1: dict, cp2: dict) -> Path:
    snr_grid = np.array(cp2["axes"]["snr_scale"], dtype=float)
    eps_grid = np.array(cp2["axes"]["misspec_eps"], dtype=float)
    cov_mat = np.array(cp2["matrices"]["coverage_90_av"], dtype=float)
    b2c_mat = np.array(cp2["matrices"]["bias_to_crlb_ratio"], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))

    im1 = ax1.imshow(
        cov_mat,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    xg, yg = np.meshgrid(np.arange(eps_grid.size), np.arange(snr_grid.size))
    ax1.contour(
        xg,
        yg,
        b2c_mat,
        levels=[1.0, 3.0],
        colors=["#ffffff", "#fde725"],
        linestyles=["--", "-."],
        linewidths=1.8,
    )
    contour_handles = [
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=1.6, label="$|\\mathrm{Bias}|/\\sigma_{\\mathrm{CRLB}}=1$"),
        Line2D([0], [0], color="#8a7400", linestyle="-.", linewidth=1.6, label="$|\\mathrm{Bias}|/\\sigma_{\\mathrm{CRLB}}=3$"),
    ]
    ax1.legend(
        handles=contour_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=True,
        fontsize=9.0,
    )

    for i in range(snr_grid.size):
        for j in range(eps_grid.size):
            val = cov_mat[i, j]
            txt_color = "#111111" if val >= 0.58 else "#ffffff"
            ax1.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=txt_color,
                fontweight="bold" if (j == 0 or val < 0.10) else "normal",
            )

    ax1.set_xticks(np.arange(eps_grid.size))
    ax1.set_xticklabels([f"{e:.2f}" for e in eps_grid])
    ax1.set_yticks(np.arange(snr_grid.size))
    ax1.set_yticklabels([f"{s:.1f}" for s in snr_grid])
    ax1.set_xlabel("Dust + Companion Misspecification $\\varepsilon$")
    ax1.set_ylabel("Photometric / Astrometric SNR Scale $s_{\\mathrm{SNR}}$")
    ax1.set_title("(a) Realized $90\\%$ CRLB Coverage on $A_V$", pad=8)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Empirical $90\\%$ Coverage", fontsize=9.5)
    cbar1.ax.tick_params(labelsize=9.0)

    im2 = ax2.imshow(
        b2c_mat,
        origin="lower",
        aspect="auto",
        cmap="cividis",
        vmin=0.0,
        vmax=float(np.max(b2c_mat)) * 1.02,
    )
    thresh_mid = 0.52 * float(np.max(b2c_mat))
    for i in range(snr_grid.size):
        for j in range(eps_grid.size):
            val = b2c_mat[i, j]
            txt_color = "#111111" if val >= thresh_mid else "#ffffff"
            ax2.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=txt_color,
            )

    cp1_b2c = float(cp1["metrics"]["alias_to_crlb_ratio_high_snr"])
    ax2.set_xticks(np.arange(eps_grid.size))
    ax2.set_xticklabels([f"{e:.2f}" for e in eps_grid])
    ax2.set_yticks(np.arange(snr_grid.size))
    ax2.set_yticklabels([f"{s:.1f}" for s in snr_grid])
    ax2.set_xlabel("Dust + Companion Misspecification $\\varepsilon$")
    ax2.set_ylabel("Photometric / Astrometric SNR Scale $s_{\\mathrm{SNR}}$")
    ax2.set_title(f"(b) Aliasing-to-CRLB Ratio (Anchor: {cp1_b2c:.2f}$\\times$)", pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("$|\\overline{\\Delta \\hat{A}_V}| / \\sigma_{\\mathrm{CRLB}}(A_V)$", fontsize=9.5)
    cbar2.ax.tick_params(labelsize=9.0)

    fig.tight_layout()
    out = FIGS_DIR / "fig1_crlb_aliasing_phase.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig2_degeneracy(cp1: dict, cp2: dict) -> Path:
    snr_grid = np.array(cp2["axes"]["snr_scale"], dtype=float)
    eps_grid = np.array(cp2["axes"]["misspec_eps"], dtype=float)
    crlb_av = np.array(cp2["matrices"]["crlb_av_mag"], dtype=float)
    crlb_par = np.array(cp2["matrices"]["crlb_parallax_mas"], dtype=float)
    ana_bias = np.array(cp2["matrices"]["analytic_alias_av_bias"], dtype=float)
    emp_bias = np.array(cp2["matrices"]["empirical_av_bias"], dtype=float)
    cov_av = np.array(cp2["matrices"]["coverage_90_av"], dtype=float)
    cov_par = np.array(cp2["matrices"]["coverage_90_parallax"], dtype=float)

    vir = matplotlib.colormaps["viridis"]
    civ = matplotlib.colormaps["cividis"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5))
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # (a) CRLB scaling across SNR for extinction A_V and parallax
    ax1.plot(
        snr_grid,
        crlb_av[:, 0],
        marker="o",
        linewidth=2.0,
        color=vir(0.18),
        label="$\\sigma_{\\mathrm{CRLB}}(A_V)$ [mag], $\\varepsilon=0$",
    )
    ax1.plot(
        snr_grid,
        crlb_par[:, 0],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color=vir(0.68),
        label="$\\sigma_{\\mathrm{CRLB}}(\\varpi)$ [mas], $\\varepsilon=0$",
    )
    ax1.scatter(
        [0.6, 2.4],
        [cp1["metrics"]["clean_low_crlb_av"], cp1["metrics"]["clean_high_crlb_av"]],
        marker="D",
        s=48,
        color=civ(0.85),
        edgecolor="#111111",
        zorder=5,
        label="Anchor Clean $A_V$ Benchmarks",
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xticks(snr_grid)
    ax1.set_xticklabels([f"{s:.1f}" for s in snr_grid])
    ax1.set_xlabel("SNR Scale $s_{\\mathrm{SNR}}$")
    ax1.set_ylabel("CRLB Standard Error (log scale)")
    ax1.set_title(f"(a) Fisher\u2013CRLB Scaling ($\\rho_{{T,A_V}} = {cp1['metrics']['teff_av_degeneracy_corr']:.4f}$)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    # (b) Analytic tangent-space vs empirical WLS aliasing bias across misspec_eps
    idx_lo = 0  # snr=0.5
    idx_mid = 2  # snr=1.6
    idx_hi = 4  # snr=3.6
    ax2.plot(
        eps_grid,
        ana_bias[idx_hi, :],
        linestyle="--",
        linewidth=2.1,
        color="#222222",
        label="Analytic Tangent Projection",
    )
    ax2.plot(
        eps_grid,
        emp_bias[idx_lo, :],
        marker="^",
        linewidth=1.9,
        color=vir(0.82),
        label="Empirical WLS ($s_{\\mathrm{SNR}}=0.5$)",
    )
    ax2.plot(
        eps_grid,
        emp_bias[idx_mid, :],
        marker="s",
        linewidth=1.9,
        color=vir(0.48),
        label="Empirical WLS ($s_{\\mathrm{SNR}}=1.6$)",
    )
    ax2.plot(
        eps_grid,
        emp_bias[idx_hi, :],
        marker="o",
        linewidth=2.0,
        color=vir(0.15),
        label="Empirical WLS ($s_{\\mathrm{SNR}}=3.6$)",
    )
    ax2.scatter(
        [0.28],
        [cp1["metrics"]["misspec_empirical_bias_av"]],
        marker="D",
        s=52,
        color=civ(0.88),
        edgecolor="#111111",
        zorder=5,
        label="Anchor High-SNR ($s_{\\mathrm{SNR}}=2.4$)",
    )
    ax2.axhline(0.0, linestyle=":", linewidth=1.2, color="#666666")
    ax2.set_ylim(-1.42, 0.20)
    ax2.set_xlabel("Misspecification Strength $\\varepsilon$")
    ax2.set_ylabel("Extinction Estimation Bias $\\overline{\\hat{A}_V - A_V}$ [mag]")
    ax2.set_title("(b) First-Order Tangent Aliasing vs. WLS Bias")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", frameon=True)

    # (c) Coverage trajectories across SNR for selected misspecification levels
    sel_eps = [
        (0, "0.00", "o", vir(0.12)),
        (1, "0.07", "s", vir(0.36)),
        (2, "0.14", "^", vir(0.60)),
        (4, "0.28", "D", vir(0.80)),
        (5, "0.35", "v", civ(0.88)),
    ]
    for j_idx, lbl, mk, col in sel_eps:
        ax3.plot(
            snr_grid,
            cov_av[:, j_idx],
            marker=mk,
            linewidth=1.9,
            color=col,
            label=f"$\\varepsilon = {lbl}$",
        )
    ax3.axhline(0.90, linestyle=":", linewidth=1.5, color="#111111", label="Nominal $90\\%$")
    ax3.set_ylim(-0.05, 1.28)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_xlabel("SNR Scale $s_{\\mathrm{SNR}}$")
    ax3.set_ylabel("Realized $90\\%$ Coverage on $A_V$")
    ax3.set_title("(c) High-SNR Overconfidence & Coverage Collapse")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper center", ncol=3, frameon=True)

    # (d) Parallax immunity vs extinction collapse across misspec_eps at high SNR
    ax4.plot(
        eps_grid,
        cov_par[idx_hi, :],
        marker="o",
        linewidth=2.0,
        color=civ(0.22),
        label="Parallax $\\varpi$ Coverage ($s_{\\mathrm{SNR}}=3.6$)",
    )
    ax4.plot(
        eps_grid,
        cov_av[idx_hi, :],
        marker="s",
        linewidth=2.0,
        color=civ(0.84),
        label="Extinction $A_V$ Coverage ($s_{\\mathrm{SNR}}=3.6$)",
    )
    ax4.plot(
        eps_grid,
        cov_av[1, :],
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color=vir(0.50),
        label="Extinction $A_V$ Coverage ($s_{\\mathrm{SNR}}=1.0$)",
    )
    ax4.axhline(0.90, linestyle=":", linewidth=1.5, color="#111111", label="Nominal $90\\%$")
    ax4.set_ylim(-0.05, 1.06)
    ax4.set_xlabel("Misspecification Strength $\\varepsilon$")
    ax4.set_ylabel("Realized $90\\%$ Gaussian CI Coverage")
    ax4.set_title("(d) Astrometric Anchoring vs. SED Color Aliasing")
    ax4.grid(True, alpha=0.25)
    ax4.legend(loc="lower right", bbox_to_anchor=(0.98, 0.14), frameon=True)

    fig.tight_layout()
    out = FIGS_DIR / "fig2_distance_extinction_degeneracy.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig3_empirical_benchmark(emp: dict) -> Path:
    """CP2b: real Gaia DR3 parallax-SNR coverage, bootstrap 95% CIs, field collapse, and extinction aliasing."""
    hl, cv, sc = emp["headline"], emp["curves"], emp["scatter"]
    fbs = emp["fields_by_stratum"]
    vir = plt.get_cmap("viridis")
    civ = plt.get_cmap("cividis")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    strata = ("low", "medium", "high")
    labels = ("$f<5$", "$5\\leq f<20$", "$f\\geq 20$")
    x = np.arange(3)

    # (a) Inverse-parallax distance bias & >20% outlier share with B=2,000 bootstrap 95% CIs
    ax = axes[0, 0]
    bias_vals = np.array([hl[f"invbias_{s}"] for s in strata])
    bias_err = np.vstack([
        np.maximum(bias_vals - np.array([hl[f"invbias_{s}_lo"] for s in strata]), 0.0),
        np.maximum(np.array([hl[f"invbias_{s}_hi"] for s in strata]) - bias_vals, 0.0),
    ])
    off_vals = np.array([hl[f"off20_{s}"] for s in strata])
    off_err = np.vstack([
        np.maximum(off_vals - np.array([hl[f"off20_{s}_lo"] for s in strata]), 0.0),
        np.maximum(np.array([hl[f"off20_{s}_hi"] for s in strata]) - off_vals, 0.0),
    ])
    ax.bar(
        x - 0.19, bias_vals, 0.36, yerr=bias_err, capsize=3.5, error_kw={"lw": 1.1, "ecolor": "#111111"},
        color=vir(0.22), label="Median $(1/\\varpi)/r_{\\mathrm{geo}}-1$ (95% CI)",
    )
    ax.bar(
        x + 0.19, off_vals, 0.36, yerr=off_err, capsize=3.5, error_kw={"lw": 1.1, "ecolor": "#111111"},
        color=vir(0.70), label="Share $|(1/\\varpi)/r_{\\mathrm{geo}}-1|>0.2$ (95% CI)",
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 0.82)
    ax.set_xlabel("Gaia DR3 SNR Stratum ($f=\\varpi/\\sigma_\\varpi$)")
    ax.set_ylabel("Relative Bias / Outlier Share")
    ax.set_title("(a) Inverse-Parallax Distance Bias & Outliers ($B=2{,}000$ CI)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True)

    # (b) Binned 90% coverage vs parallax SNR with B=2,000 bootstrap 95% CI ribbons
    ax = axes[0, 1]
    fc = np.array(cv["f_centers"])
    bc = np.array(cv["boot_cov90"])
    bc_lo = np.array(cv["boot_cov90_ci_lo"])
    bc_hi = np.array(cv["boot_cov90_ci_hi"])
    ec = np.array(cv["extinction_ignoring_cov90"])
    ec_lo = np.array(cv["extinction_ignoring_cov90_ci_lo"])
    ec_hi = np.array(cv["extinction_ignoring_cov90_ci_hi"])

    ax.fill_between(fc, bc_lo, bc_hi, color=vir(0.18), alpha=0.22)
    ax.plot(fc, bc, "o-", color=vir(0.18), lw=1.8, markersize=4.5, label="Naive distance interval (95% CI)")
    ax.fill_between(fc, ec_lo, ec_hi, color=vir(0.68), alpha=0.22)
    ax.plot(fc, ec, "s--", color=vir(0.68), lw=1.7, markersize=4.5, label="Extinction-ignoring $\\mu$ (95% CI)")
    ax.axhline(0.90, color="#111111", ls=":", lw=1.2, label="Nominal 90%")
    ax.scatter(
        [fc[-1]], [hl["syn_misspec_high_cov"]], marker="D", s=46, color=civ(0.88), edgecolor="#111111",
        zorder=5, label="Synthetic misspec. (high SNR)",
    )
    ax.set_xscale("log")
    ax.set_ylim(-0.06, 1.12)
    ax.set_xlabel("Parallax SNR $f$ (Binned)")
    ax.set_ylabel("Realized 90% Coverage")
    ax.set_title("(b) Opposing SNR Trajectories of Interval Coverage")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True)

    # (c) Extinction-aliasing ratio A_G / sigma_mu vs parallax SNR
    ax = axes[1, 0]
    f = np.array(sc["f"])
    r = np.clip(np.array(sc["alias_ratio"]), 1e-3, None)
    col = {"low": vir(0.14), "medium": vir(0.50), "high": vir(0.84)}
    for s, lab in zip(strata, labels):
        m = np.array(sc["stratum"]) == s
        ax.scatter(f[m], r[m], s=7, alpha=0.55, color=col[s], lw=0, label=lab)
    ax.axhline(1.0, color="#111111", ls=":", lw=1.1, label="$A_G=\\sigma_\\mu$")
    ax.axhline(hl["syn_alias_ratio_high"], color="#444444", ls="--", lw=1.2, label="Synthetic alias/CRLB")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 500)
    ax.set_ylim(1e-3, 3e3)
    ax.set_xlabel("Parallax SNR $f$")
    ax.set_ylabel("Extinction Aliasing Ratio $A_G/\\sigma_\\mu$")
    ax.set_title("(c) Extinction Aliasing Ratio Scaling Across SNR")
    ax.grid(True, alpha=0.25, which="major")
    ax.legend(loc="upper left", fontsize=8.4, frameon=True, markerscale=2.2, ncol=2)

    # (d) Field x SNR-stratum extinction-ignoring 90% coverage collapse (NGP vs Taurus vs Bulge)
    ax = axes[1, 1]
    fld_specs = [
        ("ngp", "NGP ($A_G\\approx 0.001$)", -0.24, vir(0.86)),
        ("taurus", "Taurus ($A_G\\approx 0.45$)", 0.0, vir(0.48)),
        ("bulge", "Bulge ($A_G\\approx 1.45$)", 0.24, vir(0.14)),
    ]
    for fld, flab, dx, fcol in fld_specs:
        vals = np.array([fbs[fld][s]["extinction_ignoring_cov90"] for s in strata])
        lo_e = np.maximum(vals - np.array([fbs[fld][s]["extinction_ignoring_cov90_ci95"][0] for s in strata]), 0.0)
        hi_e = np.maximum(np.array([fbs[fld][s]["extinction_ignoring_cov90_ci95"][1] for s in strata]) - vals, 0.0)
        ax.bar(
            x + dx, vals, 0.22, yerr=np.vstack([lo_e, hi_e]), capsize=2.8,
            error_kw={"lw": 1.0, "ecolor": "#111111"}, color=fcol, label=flab,
        )
    ax.axhline(0.90, color="#111111", ls=":", lw=1.2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Gaia DR3 SNR Stratum ($f=\\varpi/\\sigma_\\varpi$)")
    ax.set_ylabel("Extinction-Ignoring 90% Coverage")
    ax.set_title("(d) Sightline Dust Decomposition Across Sky Fields")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, ncol=1)

    fig.tight_layout()
    out = FIGS_DIR / "fig3_empirical_benchmark.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def main() -> int:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads(CP1_JSON.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_JSON.read_text(encoding="utf-8"))
    f1 = make_fig1_phase(cp1, cp2)
    f2 = make_fig2_degeneracy(cp1, cp2)
    f3 = make_fig3_empirical_benchmark(json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8")))
    print(f"Generated {f1.relative_to(ROOT)}, {f2.relative_to(ROOT)} and {f3.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
