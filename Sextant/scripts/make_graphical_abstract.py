#!/usr/bin/env python3
"""
scripts/make_graphical_abstract.py

Generates paper/figures/graphical_abstract.{pdf,png} for NMR in Biomedicine
directly from results/railing_results.json (simultaneous and two-step segmented
NLLS D* boundary-railing rates with 95% bootstrap CIs across all four cohorts).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAIL_JSON = ROOT / "results" / "railing_results.json"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = [
    ("abdomen_homogeneous", "OSIPI Abdomen\n(Homog. ROI, n=1,618)"),
    ("abdomen_full", "OSIPI Abdomen\n(Full FOV, n=19,652)"),
    ("lihc_liver_4b_0_50_500_800", "TCGA-LIHC Liver\n(4-b protocol, n=648k)"),
    ("lihc_liver_3b_50_400_800", "TCGA-LIHC Liver\n(3-b protocol, n=1.54M)"),
]


def main() -> None:
    data = json.loads(RAIL_JSON.read_text())
    by_name = {c["name"]: c for c in data["cohorts"]}

    labels = []
    sim_pt, sim_lo, sim_hi = [], [], []
    seg_pt, seg_lo, seg_hi = [], [], []

    for key, label in COHORTS:
        c = by_name[key]
        labels.append(label)
        sim_pt.append(c["tight"]["frac_railed"] * 100.0)
        sim_lo.append(c["bootstrap_ci"]["lo"] * 100.0)
        sim_hi.append(c["bootstrap_ci"]["hi"] * 100.0)

        seg = c["segmented"]
        seg_pt.append(float(seg["railed_pct"]))
        seg_lo.append(float(seg["ci_95"][0]))
        seg_hi.append(float(seg["ci_95"][1]))

    plt.rcParams.update({
        "font.size": 8.0,
        "axes.linewidth": 0.7,
        "font.family": "sans-serif",
    })

    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")

    y = np.arange(len(labels))[::-1]
    bar_h = 0.34

    c_sim = "#1b4965"
    c_seg = "#5fa8d3"

    # Simultaneous NLLS bars (upper bar in each pair)
    ax.barh(y + bar_h / 2, sim_pt, height=bar_h, color=c_sim, label="Simultaneous NLLS")
    sim_err_lo = np.array(sim_pt) - np.array(sim_lo)
    sim_err_hi = np.array(sim_hi) - np.array(sim_pt)
    ax.errorbar(
        sim_pt, y + bar_h / 2,
        xerr=[sim_err_lo, sim_err_hi],
        fmt="none", ecolor="black", capsize=2.0, lw=0.9,
    )

    # Segmented NLLS bars (lower bar in each pair)
    ax.barh(y - bar_h / 2, seg_pt, height=bar_h, color=c_seg, label="Segmented (2-step) NLLS")
    seg_err_lo = np.array(seg_pt) - np.array(seg_lo)
    seg_err_hi = np.array(seg_hi) - np.array(seg_pt)
    ax.errorbar(
        seg_pt, y - bar_h / 2,
        xerr=[seg_err_lo, seg_err_hi],
        fmt="none", ecolor="black", capsize=2.0, lw=0.9,
    )

    for yi, s_p, s_h, g_p, g_h in zip(y, sim_pt, sim_hi, seg_pt, seg_hi):
        ax.text(s_h + 1.5, yi + bar_h / 2, f"{s_p:.1f}%", va="center", ha="left",
                fontsize=7.5, fontweight="bold", color=c_sim)
        ax.text(g_h + 1.5, yi - bar_h / 2, f"{g_p:.1f}%", va="center", ha="left",
                fontsize=7.5, color="#1d3557")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlim(0, 92)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel(r"$D^*$ Boundary-Railing Rate (% of High-SNR Voxels)", fontsize=8.0)
    ax.set_title(
        r"$D^*$ Boundary-Railing Across Open In Vivo IVIM Cohorts",
        fontsize=8.5, fontweight="bold", pad=22,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.5,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    pdf_path = OUT_DIR / "graphical_abstract.pdf"
    png_path = OUT_DIR / "graphical_abstract.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved graphical abstract to {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
