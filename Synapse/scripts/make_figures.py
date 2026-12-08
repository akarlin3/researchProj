#!/usr/bin/env python3
"""Generate publication-grade CP3 vector PDF figures for Synapse (`Agg`, `viridis`/`cividis`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synapse.neural_sim import hemodynamic_hrf_kernel  # noqa: E402

CP1_JSON = ROOT / "results" / "cp1_summary.json"
CP2_JSON = ROOT / "results" / "cp2_sweep.json"
EMP_JSON = ROOT / "results" / "empirical_summary.json"
FIGS_DIR = ROOT / "figures"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_fig1_leadfield_crlb_wall(cp1: dict, cp2: dict) -> Path:
    decays = np.array(cp2["axes"]["spectral_decays"], dtype=float)
    snrs = np.array(cp2["axes"]["snrs_db"], dtype=float)
    eranks = np.array(cp2["matrices"]["effective_rank"], dtype=float)[:, -1]
    log10_crlb = np.array(cp2["matrices"]["log10_rel_crlb"], dtype=float)
    log10_cond = np.array(cp2["matrices"]["log10_fisher_cond"], dtype=float)[:, -1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.35, 1.0]})

    im = ax1.imshow(
        log10_crlb,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=-2.0,
        vmax=2.0,
    )
    for i in range(decays.size):
        for j in range(snrs.size):
            val = log10_crlb[i, j]
            txt_color = "#111111" if val > 0.15 else "#ffffff"
            # Slight vertical nudge on cell (3, 5) so dashed wall contour never crosses the digits.
            y_off = -0.18 if (i == 3 and j == 5) else 0.0
            ax1.text(
                j,
                i + y_off,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=8.8,
                color=txt_color,
            )

    x_grid, y_grid = np.meshgrid(np.arange(snrs.size), np.arange(decays.size))
    wall_level = float(np.log10(cp1["parameters"]["collapse_rel_crlb_threshold"]))
    ax1.contour(
        x_grid,
        y_grid,
        log10_crlb,
        levels=[wall_level],
        colors=["#ffffff"],
        linewidths=2.2,
        linestyles=["--"],
    )
    ax1.text(
        2.45,
        1.56,
        "Wall (rCRLB = 0.50)",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#ffffff",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#1a2332", "edgecolor": "#ffffff", "lw": 0.7, "alpha": 0.88},
    )

    ax1.set_xticks(np.arange(snrs.size))
    ax1.set_xticklabels([f"{s:.0f}" for s in snrs])
    ax1.set_yticks(np.arange(decays.size))
    ax1.set_yticklabels([f"$\\gamma={d:.2f}$\n(erank {er:.1f})" for d, er in zip(decays, eranks)])
    ax1.set_xlabel("Macroscopic Sensor SNR (dB)")
    ax1.set_ylabel("Lead-Field Decay $\\gamma$ & Effective Rank")
    ax1.set_title("(a) $\\log_{10}(\\mathrm{rCRLB})$ Phase Diagram ($M=24, P=12$)")

    cbar = fig.colorbar(im, ax=ax1, pad=0.025)
    cbar.set_label("$\\log_{10}$ Relative CRLB")

    civ = matplotlib.colormaps["cividis"]
    ax2.plot(
        eranks,
        log10_cond,
        marker="o",
        linewidth=2.2,
        color=civ(0.15),
        label="$\\log_{10} \\kappa(\\mathcal{I})$ (CP2 Grid)",
    )
    cp1_well_er = float(cp1["metrics"]["well_eff_rank"])
    cp1_wall_er = float(cp1["metrics"]["wall_eff_rank"])
    cp1_well_lc = float(np.log10(cp1["metrics"]["well_cond_number"]))
    cp1_wall_lc = float(np.log10(cp1["metrics"]["wall_cond_number"]))
    ax2.scatter(
        [cp1_well_er, cp1_wall_er],
        [cp1_well_lc, cp1_wall_lc],
        s=75,
        marker="D",
        color=civ(0.85),
        edgecolor="#111111",
        zorder=5,
        label="CP1 Anchor Regimes",
    )
    wall_mant = cp1["metrics"]["wall_cond_number"] / 1e6
    ax2.annotate(
        f"Collapsed Wall\n$\\kappa = {wall_mant:.2f} \\times 10^6$",
        xy=(cp1_wall_er, cp1_wall_lc),
        xytext=(cp1_wall_er + 1.5, cp1_wall_lc - 1.35),
        fontsize=8.8,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1},
    )
    ax2.annotate(
        f"Well-Cond.\n$\\kappa = {cp1['metrics']['well_cond_number']:.2f}$",
        xy=(cp1_well_er, cp1_well_lc),
        xytext=(cp1_well_er - 4.7, cp1_well_lc + 0.40),
        fontsize=8.8,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1},
    )
    ax2.set_xlabel("Spectral Effective Rank $\\mathrm{erank}(L)$")
    ax2.set_ylabel("$\\log_{10}$ Fisher Condition Number $\\kappa(\\mathcal{I})$")
    ax2.set_title("(b) Fisher Conditioning vs. Spatial Rank")
    ax2.set_ylim(0.2, 7.35)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = FIGS_DIR / "fig1_leadfield_crlb_wall.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig2_localization_collapse(cp1: dict, cp2: dict) -> Path:
    snrs = np.array(cp2["axes"]["snrs_db"], dtype=float)
    sensors = cp2["axes"]["sensor_counts"]
    rmse_mat = np.array(cp2["matrices"]["sensor_inverse_relative_rmse"], dtype=float)
    leak_mat = np.array(cp2["matrices"]["sensor_nullspace_leakage"], dtype=float)

    vir = matplotlib.colormaps["viridis"]
    colors = [vir(x) for x in np.linspace(0.08, 0.88, len(sensors))]
    markers = ["s", "^", "D", "o", "v"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.25))

    for idx, m_sens in enumerate(sensors):
        lbl = f"$M={m_sens}$ ({'underdet.' if m_sens < 12 else 'crit./overdet.'})"
        ax1.plot(
            snrs,
            rmse_mat[idx],
            marker=markers[idx],
            linewidth=2.0,
            color=colors[idx],
            label=lbl,
        )
        ax2.plot(
            snrs,
            leak_mat[idx],
            marker=markers[idx],
            linewidth=2.0,
            color=colors[idx],
            label=f"$M={m_sens}$",
        )

    ax1.axhline(0.45, linestyle="--", linewidth=1.5, color="#333333", label="RMSE Collapse (0.45)")
    ax1.set_xlabel("Macroscopic Sensor SNR (dB)")
    ax1.set_ylabel("Wiener\u2013Tikhonov Relative RMSE")
    ax1.set_title("(a) Cortical Source Recovery Error ($P=12, \\gamma=0.22$)")
    ax1.set_ylim(0.0, 0.98)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", frameon=True)

    null_floor = (12.0 - 8.0) / 12.0
    ax2.axhline(
        null_floor,
        linestyle=":",
        linewidth=1.7,
        color="#222222",
        label="Nullity Floor $(P-M)/P = 1/3$",
    )
    ax2.set_xlabel("Macroscopic Sensor SNR (dB)")
    ax2.set_ylabel("Resolution Leakage $\\|I_P - R\\|_F^2 / P$")
    ax2.set_title("(b) Resolution Cross-Talk & Structural Null-Space Floor")
    ax2.set_ylim(-0.02, 0.72)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", frameon=True, ncol=2)

    _ = float(cp1["metrics"]["bold_highfreq_atten_db"])

    fig.tight_layout()
    out = FIGS_DIR / "fig2_localization_collapse.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig3_empirical_benchmark(emp: dict, cp2: dict) -> Path:
    """CP2b: real PhysioNet EEGBCI spectra, bootstrap 95% CIs, and paired 64->32->16 degradation."""
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    cmap = plt.get_cmap("viridis")
    mkeys = ("m64", "m32", "m16")
    mcolors = {"m64": cmap(0.12), "m32": cmap(0.48), "m16": cmap(0.82)}
    labels = {"m64": "Real EEG, $M=64$", "m32": "Real EEG, $M=32$", "m16": "Real EEG, $M=16$"}

    # Panel (a): Normalized singular spectra with paired bootstrap 95% CI bands
    kk = np.arange(16, dtype=float)
    for key in mkeys:
        sc = emp["spectra_ci95"][key]
        y = np.asarray(emp["normalized_spectra"][key], dtype=float)
        lo = np.asarray(sc["ci95_lo"], dtype=float)
        hi = np.asarray(sc["ci95_hi"], dtype=float)
        ax1.semilogy(kk, y, "o-", color=mcolors[key], ms=3.8, lw=1.6, label=labels[key])
        ax1.fill_between(kk, np.maximum(lo, 1e-3), hi, color=mcolors[key], alpha=0.20, linewidth=0)
    for gamma, ls in ((0.06, ":"), (float(cp2["axes"]["fixed_sensor_decay"]), "--"), (0.72, "-.")):
        ax1.semilogy(kk, np.exp(-gamma * kk), ls, color="#444444", lw=1.15, label=f"Synth. $\\gamma={gamma:.2f}$")
    ax1.set_xlabel("Singular-mode index $k$")
    ax1.set_ylabel("Normalized singular value $s_k / s_1$")
    ax1.set_title(f"(a) Real EEG Spectra & 95% Bootstrap CIs ($\\hat\\gamma = {emp['headline']['gamma_mean']:.3f}$)")
    ax1.set_ylim(1.5e-2, 2.2)
    ax1.set_xlim(-0.3, 15.3)
    ax1.grid(True, which="both", alpha=0.24)
    ax1.legend(loc="upper right", frameon=True, ncol=2, fontsize=7.9, framealpha=0.92)

    # Panel (b): Empirical-spectrum surrogate resolution leakage with 95% bootstrap CIs
    snrs = np.array([10.0, 20.0, 35.0])
    b_sum = emp["bootstrap_summary"]
    for idx_m, key in enumerate(mkeys):
        ms = emp["montage_summary"][key]
        x_off = (idx_m - 1) * 0.35
        means = np.array([max(ms[f"leak_snr{int(v)}"], 1e-6) for v in snrs])
        yerr_lo = []
        yerr_hi = []
        for s_val, m_val in zip(snrs, means):
            s_tag = f"leak_snr{int(s_val)}"
            if s_tag in b_sum[key]:
                lo_v = max(b_sum[key][s_tag]["ci95_lo"], 1e-6)
                hi_v = max(b_sum[key][s_tag]["ci95_hi"], m_val)
                yerr_lo.append(max(m_val - lo_v, 0.0))
                yerr_hi.append(max(hi_v - m_val, 0.0))
            else:
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
        ax2.errorbar(
            snrs + x_off,
            means,
            yerr=[yerr_lo, yerr_hi],
            fmt="o-",
            color=mcolors[key],
            lw=1.6,
            ms=4.8,
            capsize=3.0,
            label=labels[key],
        )
    hl = cp2["headline"]
    syn = [hl["leak_m16_snr10"], hl["leak_m16_snr20"], hl["leak_m16_snr35"]]
    ax2.semilogy(
        snrs,
        np.maximum(syn, 1e-6),
        "s--",
        color="#111111",
        lw=1.4,
        ms=4.8,
        label="Synthetic CP2 ($M=16, \\gamma=0.22$)",
    )
    ax2.axhline(0.05, color="#333333", ls=":", lw=1.1, label="High-fidelity bound $0.05$")
    ax2.set_yscale("log")
    ax2.set_xlabel("Per-sensor SNR (dB)")
    ax2.set_ylabel("Resolution leakage $\\|I_P - R\\|_F^2 / P$")
    ax2.set_title("(b) Surrogate Leakage vs. SNR ($P=12$, 95% Boot. CI)")
    ax2.set_ylim(5e-7, 0.55)
    ax2.grid(True, which="both", alpha=0.24)
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0, framealpha=0.92)

    # Panel (c): Paired montage subsampling (64 -> 32 -> 16) Effective Rank + Condition Number
    x_pos = np.array([0, 1, 2], dtype=float)
    x_lbls = ["$M=64$", "$M=32$", "$M=16$"]
    per_ep = emp["per_epoch"]
    epoch_ids = sorted({row["epoch"] for row in per_ep})
    ep_lookup = {(row["epoch"], row["montage"]): row for row in per_ep}

    for eid in epoch_ids:
        ys = [ep_lookup[(eid, mk)]["effective_rank"] for mk in mkeys]
        ax3.plot(x_pos, ys, "-", color="#94a3b8", lw=0.9, alpha=0.65, zorder=1)

    er_means = [b_sum[mk]["effective_rank"]["mean"] for mk in mkeys]
    er_lo = [er_means[i] - b_sum[mk]["effective_rank"]["ci95_lo"] for i, mk in enumerate(mkeys)]
    er_hi = [b_sum[mk]["effective_rank"]["ci95_hi"] - er_means[i] for i, mk in enumerate(mkeys)]
    ax3.errorbar(
        x_pos,
        er_means,
        yerr=[er_lo, er_hi],
        fmt="o-",
        color=mcolors["m64"],
        lw=2.0,
        ms=6.0,
        capsize=4.0,
        zorder=3,
        label="$\\mathrm{erank}(C^{1/2})$ (left axis)",
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(x_lbls)
    ax3.set_ylabel("Effective Rank $\\mathrm{erank}(C^{1/2})$", color=mcolors["m64"])
    ax3.tick_params(axis="y", labelcolor=mcolors["m64"])
    ax3.set_ylim(7.0, 25.5)
    ax3.set_xlim(-0.35, 2.35)
    ax3.grid(True, alpha=0.24)

    ax3_r = ax3.twinx()
    lc_means = [b_sum[mk]["log10_cond"]["mean"] for mk in mkeys]
    lc_lo = [lc_means[i] - b_sum[mk]["log10_cond"]["ci95_lo"] for i, mk in enumerate(mkeys)]
    lc_hi = [b_sum[mk]["log10_cond"]["ci95_hi"] - lc_means[i] for i, mk in enumerate(mkeys)]
    ax3_r.errorbar(
        x_pos + 0.08,
        lc_means,
        yerr=[lc_lo, lc_hi],
        fmt="s--",
        color="#b45309",
        lw=1.8,
        ms=5.2,
        capsize=3.5,
        zorder=4,
        label="$\\log_{10}\\kappa(C)$ (right axis)",
    )
    ax3_r.set_ylabel("$\\log_{10}$ Sensor Condition Number $\\kappa(C)$", color="#b45309")
    ax3_r.tick_params(axis="y", labelcolor="#b45309")
    ax3_r.set_ylim(2.2, 5.5)

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.0, framealpha=0.92)
    ax3.text(
        0.04,
        0.08,
        "Paired Wilcoxon & perm.\nexact $p = 0.03125$ (all pairs)",
        transform=ax3.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )
    ax3.set_title("(c) Paired Subsampling: Rank & Conditioning ($n=6$ epochs)")

    # Panel (d): Paired montage subsampling Inverse Localization Error (wRMSE @ 10 dB) & rCRLB @ 20 dB
    for eid in epoch_ids:
        y_w = [ep_lookup[(eid, mk)]["wrmse_snr10"] for mk in mkeys]
        y_c = [ep_lookup[(eid, mk)]["rcrlb_snr20"] for mk in mkeys]
        ax4.plot(x_pos - 0.05, y_w, "-", color="#94a3b8", lw=0.85, alpha=0.55, zorder=1)
        ax4.plot(x_pos + 0.05, y_c, "-", color="#cbd5e1", lw=0.85, alpha=0.55, zorder=1)

    w_means = [b_sum[mk]["wrmse_snr10"]["mean"] for mk in mkeys]
    w_lo = [w_means[i] - b_sum[mk]["wrmse_snr10"]["ci95_lo"] for i, mk in enumerate(mkeys)]
    w_hi = [b_sum[mk]["wrmse_snr10"]["ci95_hi"] - w_means[i] for i, mk in enumerate(mkeys)]
    c_means = [b_sum[mk]["rcrlb_snr20"]["mean"] for mk in mkeys]
    c_lo = [c_means[i] - b_sum[mk]["rcrlb_snr20"]["ci95_lo"] for i, mk in enumerate(mkeys)]
    c_hi = [b_sum[mk]["rcrlb_snr20"]["ci95_hi"] - c_means[i] for i, mk in enumerate(mkeys)]

    ax4.errorbar(
        x_pos - 0.05,
        w_means,
        yerr=[w_lo, w_hi],
        fmt="o-",
        color=mcolors["m64"],
        lw=2.0,
        ms=6.0,
        capsize=4.0,
        zorder=3,
        label="Wiener rRMSE ($10\\,\\mathrm{dB}$)",
    )
    ax4.errorbar(
        x_pos + 0.05,
        c_means,
        yerr=[c_lo, c_hi],
        fmt="D--",
        color=mcolors["m32"],
        lw=1.9,
        ms=5.5,
        capsize=4.0,
        zorder=3,
        label="Relative CRLB ($20\\,\\mathrm{dB}$)",
    )
    ax4.axhline(0.45, color="#333333", ls=":", lw=1.3, label="RMSE Collapse Wall ($0.45$)")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(x_lbls)
    ax4.set_ylabel("Inverse Error / Relative CRLB")
    ax4.set_ylim(0.03, 0.68)
    ax4.set_xlim(-0.35, 2.35)
    ax4.grid(True, alpha=0.24)
    ax4.legend(loc="upper left", frameon=True, fontsize=8.0, framealpha=0.92)
    ax4.text(
        0.52,
        0.04,
        "Monotonic 6/6 epochs\nexact $p = 0.03125$ (all pairs)",
        transform=ax4.transAxes,
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
    )
    ax4.set_title("(d) Paired Subsampling: Inverse Degradation ($B=2{,}000$)")

    fig.tight_layout()
    out = FIGS_DIR / "fig3_empirical_benchmark.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def make_fig4_hemodynamic_wall(cp1: dict) -> Path:
    """Canonical double-gamma BOLD HRF impulse response and low-pass frequency-attenuation wall."""
    dt_sec = float(cp1["parameters"]["dt_sec"])
    hrf = hemodynamic_hrf_kernel(dt_sec=dt_sec, duration_sec=12.0)
    t_grid = np.arange(hrf.size, dtype=float) * dt_sec

    n_fft = 512
    freq_resp = np.abs(np.fft.rfft(hrf, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=dt_sec)
    dc_gain = max(float(freq_resp[0]), 1e-12)
    gain_db = 20.0 * np.log10(np.maximum(freq_resp, 1e-12) / dc_gain)

    idx_fast = int(np.argmin(np.abs(freqs - 1.5)))
    fast_freq = float(freqs[idx_fast])
    atten_db = float(cp1["metrics"]["bold_highfreq_atten_db"])

    civ = matplotlib.colormaps["cividis"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85))

    ax1.plot(t_grid, hrf, color=civ(0.15), lw=2.2, label="Double-gamma HRF $h(t)$")
    ax1.axhline(0.0, color="#666666", lw=0.9, ls="--")
    t_peak = float(t_grid[int(np.argmax(hrf))])
    h_peak = float(np.max(hrf))
    ax1.scatter([t_peak], [h_peak], color=civ(0.85), edgecolor="#111111", s=55, zorder=5)
    ax1.annotate(
        f"Peak ({t_peak:.1f} s)",
        xy=(t_peak, h_peak),
        xytext=(t_peak + 1.5, h_peak * 0.88),
        fontsize=8.6,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.0},
    )
    ax1.set_xlabel("Time lag $t$ (s)")
    ax1.set_ylabel("Normalized kernel $h(t)$ ($\\|h\\|_1 = 1$)")
    ax1.set_title("(a) Canonical Double-Gamma Hemodynamic Kernel")
    ax1.set_xlim(0.0, 12.0)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper right", frameon=True)

    mask = freqs <= 2.5
    ax2.plot(freqs[mask], gain_db[mask], color=civ(0.15), lw=2.2, label="$20\\log_{10}(|\\widehat{H}(f)| / |\\widehat{H}(0)|)$")
    ax2.axhline(-20.0, color="#b45309", ls="--", lw=1.3, label="R3 Refutation Gate ($-20\\,\\mathrm{dB}$)")
    ax2.axvline(fast_freq, color="#475569", ls=":", lw=1.2)
    ax2.scatter([fast_freq], [-atten_db], color=civ(0.85), edgecolor="#111111", s=65, zorder=5)
    ax2.annotate(
        f"1.5 Hz attenuation\n$-{atten_db:.2f}\\,\\mathrm{{dB}}$",
        xy=(fast_freq, -atten_db),
        xytext=(fast_freq + 0.25, -atten_db + 16.0),
        fontsize=8.6,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.0},
    )
    ax2.set_xlabel("Neural oscillation frequency $f$ (Hz)")
    ax2.set_ylabel("Relative BOLD gain (dB)")
    ax2.set_title("(b) Temporal Coarse-Graining Low-Pass Wall")
    ax2.set_xlim(0.0, 2.5)
    ax2.set_ylim(-92.0, 5.0)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = FIGS_DIR / "fig4_hemodynamic_wall.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def main() -> int:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cp1 = json.loads(CP1_JSON.read_text(encoding="utf-8"))
    cp2 = json.loads(CP2_JSON.read_text(encoding="utf-8"))
    emp = json.loads(EMP_JSON.read_text(encoding="utf-8"))
    f1 = make_fig1_leadfield_crlb_wall(cp1, cp2)
    f2 = make_fig2_localization_collapse(cp1, cp2)
    f3 = make_fig3_empirical_benchmark(emp, cp2)
    f4 = make_fig4_hemodynamic_wall(cp1)
    print(
        f"[Synapse CP3] Generated {f1.relative_to(ROOT)}, {f2.relative_to(ROOT)}, "
        f"{f3.relative_to(ROOT)} and {f4.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
