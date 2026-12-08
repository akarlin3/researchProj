#!/usr/bin/env python3
"""Render deterministic CP3 vector PDF figures for Quench from CP1/CP2 JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CP1_PATH = ROOT / "results" / "cp1_summary.json"
CP2_PATH = ROOT / "results" / "cp2_sweep.json"
EMP_PATH = ROOT / "results" / "empirical_summary.json"
FIGS_DIR = ROOT / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def render_fig1(cp1: dict, cp2: dict, out_path: Path) -> None:
    sizes = np.array(cp2["parameters"]["lattice_sizes"], dtype=float)
    regimes = cp2["parameters"]["regimes"]
    life_mat = np.array(cp2["matrices"]["median_passage_time"], dtype=float)
    surv_mat = np.array(cp2["matrices"]["survived_fraction"], dtype=float)
    weib_mat = np.array(cp2["matrices"]["weibull_shape_k"], dtype=float)
    horizon = float(cp2["headline"]["horizon_time"])

    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(len(regimes) - 1, 1)) for i in range(len(regimes))]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)

    for idx, reg in enumerate(regimes):
        lbl = f"r={reg['r']:.2f}, T={reg['T']:.3f}"
        ax1.plot(
            sizes,
            life_mat[idx, :],
            marker=markers[idx],
            color=colors[idx],
            linewidth=1.8,
            markersize=5.5,
            label=lbl,
        )

    ax1.axhline(
        horizon,
        color="#444444",
        linestyle="--",
        linewidth=1.1,
        label=f"Censoring horizon ({horizon:.1f})",
    )
    ax1.set_xlabel("Periodic Lattice Side Length $L$")
    ax1.set_ylabel("Median First-Passage Lifetime $\\tau_{\\mathrm{med}}$")
    ax1.set_title("(a) Finite-Size Metastable Passage Lifetimes")
    ax1.set_xticks(sizes)
    ax1.set_ylim(2.3, 9.0)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, ncol=2, fontsize=9.0)

    r_vals = np.array([float(reg["r"]) for reg in regimes], dtype=float)
    size_colors = [plt.get_cmap("cividis")(i / 3.0) for i in range(len(sizes))]
    for s_idx, side in enumerate(cp2["parameters"]["lattice_sizes"]):
        ax2.plot(
            r_vals,
            weib_mat[:, s_idx],
            marker=markers[s_idx],
            color=size_colors[s_idx],
            linewidth=1.8,
            markersize=5.5,
            label=f"$k$ ($L={side}$)",
        )

    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        r_vals,
        surv_mat[:, 1],
        color="#1f6f8b",
        linestyle="-.",
        marker="X",
        linewidth=1.6,
        markersize=5.5,
        label="Survived frac. ($L=24$)",
    )
    ax2_twin.set_ylabel("Survived Metastable Fraction $S(T_{\\max})$", fontsize=9.5)
    ax2_twin.tick_params(labelsize=9.0)
    ax2_twin.set_ylim(-0.05, 1.12)

    ax2.axhline(1.0, color="#555555", linestyle="--", linewidth=1.1, label="Poisson hazard ($k=1$)")
    ax2.annotate(
        f"Baseline $L=24$: $k={cp1['metrics']['l24_weibull_k']:.2f}$",
        xy=(0.65, cp1["metrics"]["l24_weibull_k"]),
        xytext=(0.79, 10.55),
        fontsize=8.8,
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#333333"},
    )
    ax2.set_xlabel("Quench Depth Parameter $r$ (Decreasing Noise $T$)")
    ax2.set_ylabel("Weibull Aging Shape Parameter $k$")
    ax2.set_title("(b) Non-Exponential Aging Hazard & Survival Crossover")
    ax2.set_ylim(0.4, 11.4)
    ax2.grid(True, linestyle=":", alpha=0.45)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, fontsize=8.8)

    fig.savefig(out_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def render_fig2(cp1: dict, cp2: dict, out_path: Path) -> None:
    sizes = cp2["parameters"]["lattice_sizes"]
    regimes = cp2["parameters"]["regimes"]
    clos_mat = np.array(cp2["matrices"]["closure_defect_b4"], dtype=float)
    rmse_mat = np.array(cp2["matrices"]["continuum_trajectory_rmse"], dtype=float)

    y_labels = [f"r={reg['r']:.2f}\n(T={reg['T']:.3f})" for reg in regimes]
    x_labels = [f"L={s}" for s in sizes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), constrained_layout=True)

    im1 = ax1.imshow(clos_mat, cmap="viridis", aspect="auto", origin="lower")
    ax1.set_xticks(range(len(sizes)), labels=x_labels)
    ax1.set_yticks(range(len(regimes)), labels=y_labels)
    ax1.set_xlabel("Lattice Side Length $L$")
    ax1.set_ylabel("Quench Depth $r$ & Thermal Noise $T$")
    ax1.set_title("(a) Block-Spin Cubic Closure Defect ($b=4$)")
    cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.92, pad=0.02)
    cbar1.set_label("$\\langle|\\overline{\\phi^3} - \\bar{\\phi}^3|\\rangle$", fontsize=9.5)
    cbar1.ax.tick_params(labelsize=9.0)

    mid1 = 0.5 * (float(np.min(clos_mat)) + float(np.max(clos_mat)))
    for i in range(clos_mat.shape[0]):
        for j in range(clos_mat.shape[1]):
            val = clos_mat[i, j]
            txt_color = "#111111" if val > mid1 else "#ffffff"
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9.0, color=txt_color)

    im2 = ax2.imshow(rmse_mat, cmap="cividis", aspect="auto", origin="lower")
    ax2.set_xticks(range(len(sizes)), labels=x_labels)
    ax2.set_yticks(range(len(regimes)), labels=y_labels)
    ax2.set_xlabel(
        f"Lattice Side Length $L$ (Baseline $L=24$ defect $b=2\\to8$: "
        f"{cp1['metrics']['closure_defect_b2']:.3f}$\\to${cp1['metrics']['closure_defect_b8']:.3f})"
    )
    ax2.set_ylabel("Quench Depth $r$ & Thermal Noise $T$")
    ax2.set_title("(b) Zero-Dimensional Continuum ODE RMSE")
    cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.92, pad=0.02)
    cbar2.set_label("Trajectory RMSE vs. Continuum ODE", fontsize=9.5)
    cbar2.ax.tick_params(labelsize=9.0)

    mid2 = 0.5 * (float(np.min(rmse_mat)) + float(np.max(rmse_mat)))
    for i in range(rmse_mat.shape[0]):
        for j in range(rmse_mat.shape[1]):
            val = rmse_mat[i, j]
            txt_color = "#111111" if val > mid2 else "#ffffff"
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9.0, color=txt_color)

    fig.savefig(out_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def render_fig3(emp: dict, out_path: Path) -> None:
    """CP2b: Quench Cahn-Hilliard vs NIST PFHub BM1 community curves, B=2000 bootstrap CIs, and scaling diagnostics."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    cmap = plt.get_cmap("viridis")

    # (a) Free-energy decay with community IQR and B=2000 bootstrap 95% CI on median
    ax = axes[0]
    for k, (variant, label) in enumerate((("1a", "BM1a periodic"), ("1b", "BM1b no-flux"))):
        v = emp["variants"][variant]
        rows = v["consensus"]["rows"]
        t = np.array([r["t"] for r in rows])
        col = cmap(0.15 + 0.55 * k)
        ax.fill_between(
            t, [r["q25"] for r in rows], [r["q75"] for r in rows],
            color=col, alpha=0.16, lw=0,
        )
        ax.fill_between(
            t, [r["median_ci95_lo"] for r in rows], [r["median_ci95_hi"] for r in rows],
            color=col, alpha=0.38, lw=0,
            label=f"PFHub {label} 95% CI ($n$={v['consensus']['n_unique_uploads']})",
        )
        ax.plot(t, [r["median"] for r in rows], "-", color=col, lw=1.2)
        ft = sorted((float(a), b) for a, b in v["fine_dx1"]["free_energy"].items() if float(a) > 0)
        ax.plot(
            [a for a, _ in ft], [b for _, b in ft], "o", color=col, ms=4.2, mfc="none", mew=1.1,
            label=f"Solver {variant}, $\\Delta x=1$",
        )
        if variant == "1a":
            ct = sorted((float(a), b) for a, b in v["coarse_dx2"]["free_energy"].items() if float(a) > 0)
            ax.plot(
                [a for a, _ in ct], [b for _, b in ct], "x", color="#222222", ms=4.2, mew=1.0,
                label="Solver 1a, $\\Delta x=2$",
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Simulated time $t$ [a.u.]")
    ax.set_ylabel("Free energy $\\mathcal{F}(t)$ [a.u.]")
    ax.set_title("(a) PFHub BM1 free-energy decay & 95% CI")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # (b) Kadanoff block-averaging relative free-energy bias & post-spinodal 95% bootstrap CI bands
    ax = axes[1]
    cg_a = emp["variants"]["1a"]["coarse_grain_rel_deficit"]
    cg_b = emp["variants"]["1b"]["coarse_grain_rel_deficit"]
    cg_tests_a = emp["variants"]["1a"]["hypothesis_tests"]["coarse_graining_tests"]
    civ = plt.get_cmap("cividis")
    cols_b = [civ(0.12), civ(0.48), "#c0392b"]
    for i, b in enumerate(("b2", "b4", "b8")):
        pts_a = sorted((float(a), 100.0 * v) for a, v in cg_a[b].items())
        ax.plot(
            [a for a, _ in pts_a], [v for _, v in pts_a], "o-", color=cols_b[i], ms=4.0, lw=1.4,
            label=f"1a block $b={b[1:]}$",
        )
        if b in ("b4", "b8"):
            pts_b = sorted((float(a), 100.0 * v) for a, v in cg_b[b].items())
            ax.plot(
                [a for a, _ in pts_b], [v for _, v in pts_b], "s--", color=cols_b[i], ms=3.5, mfc="none", lw=1.0,
                alpha=0.8, label=f"1b block $b={b[1:]}$",
            )
            ci_lo, ci_hi = [100.0 * x for x in cg_tests_a[b]["boot_ci95"]]
            ax.axhspan(ci_lo, ci_hi, xmin=0.42, xmax=0.98, color=cols_b[i], alpha=0.14, lw=0)
    ax.axhline(0.0, color="#222222", lw=0.9, linestyle=":")
    ax.set_xscale("log")
    ax.set_ylim(-4.2, 13.5)
    ax.set_xlabel("Simulated time $t$ [a.u.]")
    ax.set_ylabel("$(\\mathcal{F}_{\\mathrm{cg}} - \\mathcal{F})/\\mathcal{F}$ [%]")
    ax.set_title("(b) Kadanoff block-spin closure sign reversal")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=1)

    # (c) Domain coarsening L(t) with wild-bootstrap 95% CIs vs LSW t^(1/3) and Allen-Cahn t^(1/2)
    ax = axes[2]
    for k, variant in enumerate(("1a", "1b")):
        d = emp["variants"][variant]["domain_length"]
        gt = emp["variants"][variant]["hypothesis_tests"]["growth_exponent_test"]
        lo, hi = gt["wild_boot_ci95"]
        pts = sorted((float(a), v) for a, v in d.items())
        ax.loglog(
            [a for a, _ in pts], [v for _, v in pts], "o-", color=cmap(0.15 + 0.55 * k), ms=4.0, lw=1.5,
            label=f"{variant}: $\\alpha_L={gt['slope']:.3f}$ [{lo:.3f}, {hi:.3f}]",
        )
    tt = np.array([100.0, 10000.0])
    ax.loglog(tt, 26.8 * (tt / 100.0) ** (1.0 / 3.0), "--", color="#222222", lw=1.1, label="LSW $t^{1/3}$")
    ax.loglog(tt, 26.8 * (tt / 100.0) ** 0.5, ":", color="#7f2704", lw=1.2, label="Allen\u2013Cahn $t^{1/2}$")
    ax.set_ylim(14.0, 340.0)
    ax.set_xlabel("Simulated time $t$ [a.u.]")
    ax.set_ylabel("Domain length $L = 2\\pi/\\langle k \\rangle_S$")
    ax.set_title("(c) Pre-asymptotic coarsening vs. theory")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.savefig(out_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> int:
    _configure_style()
    cp1 = json.loads(CP1_PATH.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_PATH.read_text(encoding="utf-8"))
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    f1 = FIGS_DIR / "fig1_metastable_survival_scaling.pdf"
    f2 = FIGS_DIR / "fig2_coarse_grain_error_map.pdf"
    render_fig1(cp1, cp2, f1)
    render_fig2(cp1, cp2, f2)
    f3 = FIGS_DIR / "fig3_empirical_benchmark.pdf"
    render_fig3(json.loads(EMP_PATH.read_text(encoding="utf-8")), f3)
    print(f"Rendered {f1.relative_to(ROOT)}, {f2.relative_to(ROOT)} and {f3.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
