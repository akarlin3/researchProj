#!/usr/bin/env python3
"""Generate publication-grade CP3 vector PDF figures for Cadence (`Agg`, `viridis`/`cividis`)."""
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
FIGS_DIR = ROOT / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _annotate_heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    fmt: str,
    vmin: float,
    vmax: float,
) -> None:
    span = max(vmax - vmin, 1e-9)
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            val = float(data[r, c])
            norm_v = (val - vmin) / span
            txt_color = "#111111" if norm_v > 0.56 else "#ffffff"
            ax.text(
                c,
                r,
                fmt.format(val),
                ha="center",
                va="center",
                fontsize=9.0,
                color=txt_color,
            )


def make_fig1_rir_spectral_wall(cp1: dict, cp2: dict) -> Path:
    _ = cp1
    t60_grid = cp2["axes"]["true_t60_sec"]
    snr_grid = cp2["axes"]["snr_db"]
    tilt_mat = np.array(cp2["matrices"]["misspec_tilt_rmse_db_oct"], dtype=float)
    f2_mat = np.array(cp2["matrices"]["misspec_f2_rmse_khz"], dtype=float)
    cov_mat = np.array(cp2["matrices"]["misspec_cov90_tilt"], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    x_labels = [f"{int(s)}" for s in snr_grid]
    y_labels = [f"{t:.2f}" for t in t60_grid]

    # Panel (a): Spectral-tilt RMSE under room misspecification
    ax0 = axes[0]
    im0 = ax0.imshow(tilt_mat, origin="lower", aspect="auto", cmap="viridis")
    _annotate_heatmap(ax0, tilt_mat, "{:.2f}", float(np.min(tilt_mat)), float(np.max(tilt_mat)))
    ax0.set_xticks(range(len(snr_grid)), x_labels)
    ax0.set_yticks(range(len(t60_grid)), y_labels)
    ax0.set_xlabel("Acoustic SNR (dB)")
    ax0.set_ylabel("True Room $T_{60}$ (s)")
    ax0.set_title("(a) Misspecified Tilt RMSE (dB/oct)")
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    cb0.ax.tick_params(labelsize=9.0)

    # Panel (b): Upper-formant F2 RMSE under room misspecification
    ax1 = axes[1]
    im1 = ax1.imshow(f2_mat, origin="lower", aspect="auto", cmap="viridis")
    _annotate_heatmap(ax1, f2_mat, "{:.3f}", float(np.min(f2_mat)), float(np.max(f2_mat)))
    ax1.set_xticks(range(len(snr_grid)), x_labels)
    ax1.set_yticks(range(len(t60_grid)), y_labels)
    ax1.set_xlabel("Acoustic SNR (dB)")
    ax1.set_ylabel("True Room $T_{60}$ (s)")
    ax1.set_title("(b) Misspecified $F_2$ RMSE (kHz)")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(labelsize=9.0)

    # Panel (c): 90% CRLB tilt interval coverage collapse
    ax2 = axes[2]
    im2 = ax2.imshow(cov_mat, origin="lower", aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0)
    _annotate_heatmap(ax2, cov_mat, "{:.2f}", 0.0, 1.0)
    ax2.set_xticks(range(len(snr_grid)), x_labels)
    ax2.set_yticks(range(len(t60_grid)), y_labels)
    ax2.set_xlabel("Acoustic SNR (dB)")
    ax2.set_ylabel("True Room $T_{60}$ (s)")
    ax2.set_title("(c) 90% Tilt CRLB Coverage")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=9.0)

    fig.tight_layout()
    out = FIGS_DIR / "fig1_rir_spectral_wall.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig2_filterbank_coarse_graining(cp1: dict, cp2: dict) -> Path:
    t60_grid = np.array(cp2["axes"]["true_t60_sec"], dtype=float)
    erb_grid = np.array(cp2["axes"]["n_erb_bands"], dtype=int)
    prof = cp2["filterbank_profiles"]

    fb_match_crlb = np.array(prof["matched_crlb_f2_khz"], dtype=float)
    fb_match_rmse = np.array(prof["matched_f2_rmse_khz"], dtype=float)
    fb_miss_rmse = np.array(prof["misspec_f2_rmse_khz"], dtype=float)
    dir_match_rmse = np.array(prof["direct_harmonic_matched_f2_rmse_khz"], dtype=float)
    dir_miss_rmse = np.array(prof["direct_harmonic_misspec_f2_rmse_khz"], dtype=float)

    vir = matplotlib.colormaps["viridis"]
    civ = matplotlib.colormaps["cividis"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Matched room transfer at T60 = 1.00 s (idx 3) + CP1 T60 = 0.95 s reference
    idx_t100 = 3
    ax1.plot(
        erb_grid,
        fb_match_rmse[:, idx_t100],
        marker="o",
        linewidth=2.0,
        color=vir(0.18),
        label="Empirical ERB WLS $F_2$ RMSE ($T_{60}=1.00$ s)",
    )
    ax1.plot(
        erb_grid,
        fb_match_crlb[:, idx_t100],
        marker="s",
        linestyle="--",
        linewidth=1.9,
        color=vir(0.62),
        label="Projected $\\sigma_{\\mathrm{CRLB}}(F_2)$ ($T_{60}=1.00$ s)",
    )
    ax1.axhline(
        float(dir_match_rmse[idx_t100]),
        linestyle=":",
        linewidth=1.8,
        color=civ(0.15),
        label="Unbinned 44-Partial Harmonic WLS",
    )
    ax1.scatter(
        [6, 32],
        [
            float(cp1["metrics"]["matched_coarse_f2_rmse"]),
            float(cp1["metrics"]["matched_fine_f2_rmse"]),
        ],
        marker="^",
        s=52,
        color=civ(0.82),
        edgecolor="#222222",
        zorder=5,
        label="CP1 Anchor ($T_{60}=0.95$ s, 28 dB)",
    )
    ax1.set_xticks(erb_grid, [str(b) for b in erb_grid])
    ax1.set_xlabel("Psychoacoustic ERB Filterbank Channels $B$")
    ax1.set_ylabel("Upper-Formant $F_2$ Error / Bound (kHz)")
    ax1.set_title("(a) Matched-Room ERB Coarse-Graining Wall")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    # Panel (b): Compounded misspecified F2 RMSE across RT60 and ERB band counts
    colors = [vir(0.88), vir(0.62), vir(0.36), vir(0.12)]
    markers = ("o", "s", "^", "D")
    for k_b, (nb, col, mk) in enumerate(zip(erb_grid, colors, markers)):
        ax2.plot(
            t60_grid,
            fb_miss_rmse[k_b, :],
            marker=mk,
            linewidth=1.9,
            color=col,
            label=f"ERB Filterbank ($B = {nb}$)",
        )
    ax2.plot(
        t60_grid,
        dir_miss_rmse,
        marker="x",
        linestyle="--",
        linewidth=1.8,
        color=civ(0.10),
        label="Unbinned 44-Partial WLS",
    )
    ax2.set_xlabel("True Room Reverberation Time $T_{60}$ (s)")
    ax2.set_ylabel("Misspecified $F_2$ Recovery RMSE (kHz)")
    ax2.set_title("(b) Compounded Room + ERB Degradation")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out = FIGS_DIR / "fig2_filterbank_coarse_graining.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig3_empirical_benchmark(emp: dict, cp1: dict) -> Path:
    """CP2b: real OpenSLR SLR28 RIRs — Schroeder EDCs, ERB/Mel misfit, room-clustered bootstrap CIs, paired contrast."""
    rows = sorted(emp["per_rir"], key=lambda r: r["rt60_sec"])
    rt = np.array([r["rt60_sec"] for r in rows])
    norm = matplotlib.colors.LogNorm(vmin=max(rt.min(), 0.03), vmax=rt.max())
    cmap = plt.get_cmap("viridis")
    civ = plt.get_cmap("cividis")
    si = emp["statistical_inference"]
    boot_s = si["bootstrap_strata"]
    pt_f2 = si["paired_cluster_tests"]["f2_model_vs_flat_erb24"]
    sp_mis = si["cluster_spearman"]["rt60_vs_erb_misfit"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))

    # Panel (a): Schroeder EDCs
    ax = axes[0, 0]
    for r in rows:
        y = np.asarray(r["edc_db_20ms"], dtype=float)
        ax.plot(0.02 * np.arange(y.size), y, color=cmap(norm(max(r["rt60_sec"], 0.03))), lw=1.2)
    ax.set_ylim(-65, 2)
    ax.set_xlim(0, 2.0)
    ax.set_xlabel("Time after direct path (s)")
    ax.set_ylabel("Schroeder EDC (dB)")
    ax.set_title(
        f"(a) {len(rows)} Real RIRs ({si['n_room_clusters']} Rooms), "
        f"$T_{{60}} \\in [{rt.min():.2f}, {rt.max():.2f}]$ s"
    )
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Measured $T_{60}$ (s)")
    ax.grid(True, alpha=0.25)

    # Panel (b): Band-domain room-model misfit RMS (ERB vs Mel)
    ax = axes[0, 1]
    ax.loglog(rt, [r["erb_misfit_rms_db"] for r in rows], "o", color=cmap(0.18), ms=5.5, label="ERB ($B=24$)")
    ax.loglog(rt, [r["mel_misfit_rms_db"] for r in rows], "s", color=cmap(0.76), ms=4.8, mfc="none",
              mew=1.3, label="Mel ($B=24$)")
    ax.set_xlabel("Measured Schroeder $\\hat{T}_{60}$ (s)")
    ax.set_ylabel("Band-Domain Model Misfit RMS (dB)")
    ax.set_title(
        f"(b) Real vs. Synthetic Coloration ($\\rho_s^{{\\mathrm{{cl}}}}={sp_mis['rho_cluster']:.2f}$, "
        f"$p={sp_mis['perm_p']:.3f}$)"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # Panel (c): Stratum means with room-clustered bootstrap 95% CIs (B = 2,000)
    ax = axes[1, 0]
    strata_order = ("low", "medium", "high")
    x_pos = np.arange(len(strata_order), dtype=float)
    offsets = (-0.22, 0.0, 0.22)
    series = (
        ("f2_rmse_matched_khz", "Synthetic Model ($B=24$ ERB)", cmap(0.18), "o"),
        ("f2_rmse_ignored_khz", "Flat / No Room ($B=24$ ERB)", cmap(0.58), "s"),
        ("f2_rmse_ignored_erb6_khz", "Flat / No Room ($B=6$ ERB)", civ(0.82), "^"),
    )
    for (metric, label, col, mk), dx in zip(series, offsets):
        means = np.array([boot_s[s][metric]["mean"] for s in strata_order])
        lo_err = np.array([max(0.0, boot_s[s][metric]["mean"] - boot_s[s][metric]["ci_lo"]) for s in strata_order])
        hi_err = np.array([max(0.0, boot_s[s][metric]["ci_hi"] - boot_s[s][metric]["mean"]) for s in strata_order])
        ax.errorbar(
            x_pos + dx,
            means,
            yerr=[lo_err, hi_err],
            fmt=mk,
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=4.0,
            ms=6.0,
            markeredgecolor="#222222",
            markeredgewidth=0.6,
            label=label,
        )
    ax.axhline(
        float(cp1["metrics"]["matched_fine_f2_rmse"]),
        color="#222222",
        ls="--",
        lw=1.1,
        label="CP1 Synthetic Matched Wall",
    )
    x_tick_labels = [
        f"Low\n(<0.3 s, $C={emp['headline']['n_clusters_low']}$)",
        f"Medium\n(0.3\u20130.7 s, $C={emp['headline']['n_clusters_med']}$)",
        f"High\n($\\geq$0.7 s, $C={emp['headline']['n_clusters_high']}$)",
    ]
    ax.set_xticks(x_pos, x_tick_labels)
    ax.set_ylabel("$F_2$ Inversion RMSE (kHz)")
    ax.set_ylim(-0.02, 1.50)
    ax.set_title("(c) Room-Clustered Bootstrap 95% CIs ($B=2{,}000$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.3)

    # Panel (d): Paired room-cluster F2 RMSE contrast (C = 16 physical rooms)
    ax = axes[1, 1]
    clusters = sorted({r["room_cluster"] for r in rows})
    stratum_style = {
        "low": (cmap(0.85), "o", "Low $\\hat{T}_{60}$ (<0.3 s)"),
        "medium": (cmap(0.48), "s", "Medium $\\hat{T}_{60}$ (0.3\u20130.7 s)"),
        "high": (cmap(0.12), "D", "High $\\hat{T}_{60}$ ($\\geq$0.7 s)"),
    }
    by_stratum: dict[str, list[tuple[float, float]]] = {"low": [], "medium": [], "high": []}
    for cid in clusters:
        sub = [r for r in rows if r["room_cluster"] == cid]
        x_val = float(np.mean([r["f2_rmse_ignored_khz"] for r in sub]))
        y_val = float(np.mean([r["f2_rmse_matched_khz"] for r in sub]))
        t_mean = float(np.mean([r["rt60_sec"] for r in sub]))
        st = "low" if t_mean < 0.3 else ("medium" if t_mean < 0.7 else "high")
        by_stratum[st].append((x_val, y_val))
    for st in ("low", "medium", "high"):
        col, mk, lbl = stratum_style[st]
        pts = by_stratum[st]
        if pts:
            ax.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                s=52,
                color=col,
                marker=mk,
                edgecolor="#222222",
                linewidth=0.7,
                zorder=4,
                label=lbl,
            )
    ax.plot([0.0, 0.75], [0.0, 0.75], ls="--", lw=1.2, color="#555555", label="Identity ($y=x$)")
    ax.set_xlim(-0.02, 0.72)
    ax.set_ylim(-0.04, 1.72)
    ax.set_xlabel("Flat / No-Room $F_2$ RMSE, $B=24$ ERB (kHz)")
    ax.set_ylabel("Synthetic-Model $F_2$ RMSE, $B=24$ ERB (kHz)")
    ax.set_title(f"(d) Paired Room-Cluster Contrast ($C={pt_f2['n_clusters']}$ Rooms)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)
    callout = (
        f"Mean $\\Delta = +{pt_f2['mean_diff']:.3f}$ kHz\n"
        f"95% Boot CI: [{pt_f2['ci_lo']:.3f}, {pt_f2['ci_hi']:.3f}]\n"
        f"Wilcoxon $W={pt_f2['wilcoxon_w']:.0f}$, $p={pt_f2['wilcoxon_p']:.4f}$\n"
        f"Exact $2^{{16}}$ perm $p={pt_f2['perm_p']:.4f}$"
    )
    ax.text(
        0.03,
        0.97,
        callout,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#888888", "alpha": 0.96},
    )

    fig.tight_layout(h_pad=1.6, w_pad=1.5)
    out = FIGS_DIR / "fig3_empirical_benchmark.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def main() -> int:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads(CP1_JSON.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_JSON.read_text(encoding="utf-8"))
    f1 = make_fig1_rir_spectral_wall(cp1, cp2)
    f2 = make_fig2_filterbank_coarse_graining(cp1, cp2)
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    f3 = make_fig3_empirical_benchmark(emp, cp1)
    print(f"[Cadence CP3] Generated {f1.relative_to(ROOT)}, {f2.relative_to(ROOT)} and {f3.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
