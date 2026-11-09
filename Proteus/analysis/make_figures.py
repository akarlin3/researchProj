#!/usr/bin/env python3
"""Generate publication-grade vector (.pdf, .svg) and 350-DPI raster (.png) figures.

Writes all main manuscript figures (figure1..figure5) and supplementary figures
(figS1_plddt_bands, plus legacy names fig3_enlarged, fig4_left_enlarged,
fig4_right_enlarged, figS_plddt_bands) to both `figs/` and `figures/`.
Uses a consistent Okabe-Ito colorblind-safe palette and clean vector typography.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROC = REPO / "data" / "processed"
SNAP = PROC / "inputs_snapshot"
FIGS_DIR = REPO / "figs"
FIGURES_DIR = REPO / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe publication palette
BLUE = "#0072B2"       # Positives / PETase branch
VERMILION = "#D55E00"  # Negatives / AChE / Depleted tail
AMBER = "#E69F00"      # Powered random floor (n=209)
BLUISH_GREEN = "#009E73"
SKY_BLUE = "#56B4E9"
PURPLE = "#CC79A7"
DARK_GREY = "#333333"
MID_GREY = "#6C757D"
LIGHT_GREY = "#E9ECEF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def _save_all(fig: plt.Figure, stem: str, extra_stems: list[str] | None = None, save_root_stems: list[str] | None = None) -> None:
    stems = [stem] + (extra_stems or [])
    for s in stems:
        for d in (FIGS_DIR, FIGURES_DIR):
            fig.savefig(d / f"{s}.pdf", bbox_inches="tight")
            fig.savefig(d / f"{s}.svg", bbox_inches="tight")
            fig.savefig(d / f"{s}.png", dpi=350, bbox_inches="tight")
    for rs in (save_root_stems or []):
        fig.savefig(REPO / f"{rs}.pdf", bbox_inches="tight")
        fig.savefig(REPO / f"{rs}.svg", bbox_inches="tight")
        fig.savefig(REPO / f"{rs}.png", dpi=350, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_figures] Saved {stem}.{{pdf,png,svg}} (350 DPI)")


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / denom
    h = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, c - h), min(1.0, c + h))


def make_figure1() -> None:
    """Figure 1: Pipeline schematic + Expanded 35-structure crystal benchmark + ROC/PR curves."""
    cb = json.loads((PROC / "crystal_benchmark.json").read_text())

    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.35], width_ratios=[1.35, 1.0],
                          hspace=0.42, wspace=0.28)

    # ---- Panel A: Vector Pipeline Schematic (top row spanning both columns) ----
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 24)
    axA.axis("off")
    axA.text(0.0, 22.5, "A   Calibrated Structure-First Mining & Multi-Descriptor Benchmark Pipeline",
             fontsize=11, fontweight="bold", color=DARK_GREY, va="top")

    boxes = [
        (1.5, 3.0, 17.5, 15.0, "#EBF4FA", BLUE,
         "S1–S2: Fold Search\n(Foldseek 3Di+AA)\n\n• 36,986,627 Atlas models\n  (pLDDT > 0.70)\n• Default: 217,833 hits\n• Max-sens (-s 9.5):\n  9,810,546 hits"),
        (21.5, 3.0, 17.5, 15.0, "#E8F8F5", BLUISH_GREEN,
         "S3: Structure Fetch &\nPowered Random Floor\n\n• Per-anchor top-300\n• Sub-25% dark tail\n  (n = 2,100 screened)\n• Random Atlas floor:\n  n = 11,498 (209 triads)"),
        (41.5, 3.0, 17.5, 15.0, "#FEF9E7", AMBER,
         "S4: Unsupervised\nCatalytic Triad Gate\n\n• Intra-chain Ser–His–\n  Asp/Glu H-bond gate\n• Hemisphere oxyanion\n  backbone NH hole\n• 53× hydrolase lift"),
        (61.5, 3.0, 17.5, 15.0, "#FDEDEC", VERMILION,
         "S5: Size-Invariant\nCleft Exposure Gate\n\n• Monomer CA centroid\n  peripherality percentile\n• fpocket cleft metrics\n• Pinned boundary:\n  score >= -1.1587"),
        (81.5, 3.0, 17.0, 15.0, "#F5EEF8", PURPLE,
         "P4: Multi-Descriptor &\nDocking Ablation\n\n• Subsite I/II aromatic\n  clamp (<= 6–8 Å)\n• Local pocket TM-score\n• AutoDock Vina BHET\n  docking vs. floor"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        axA.add_patch(patch)
        axA.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                 fontsize=7.7, color=DARK_GREY, linespacing=1.22)

    for x_arrow in (19.2, 39.2, 59.2, 79.2):
        axA.annotate(
            "", xy=(x_arrow + 2.1, 10.5), xytext=(x_arrow, 10.5),
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.6",
                            lw=1.8, color=DARK_GREY),
        )

    # ---- Panel B: Expanded Crystal Benchmark Separation (bottom-left) ----
    axB = fig.add_subplot(gs[1, 0])
    fam_order = [
        ("Positive (PETase/Cutinase)", "PET Hydrolases\n& Cutinases\n(n = 10)", BLUE),
        ("Negative: Serine Protease", "Serine\nProteases\n(n = 6)", VERMILION),
        ("Negative: Esterase", "Carboxyl-\nesterases\n(n = 6)", "#E07A5F"),
        ("Negative: Lipase", "Triacylglycerol\nLipases\n(n = 6)", AMBER),
        ("Negative: Cholinesterase", "Cholin-\nesterases\n(n = 6)", PURPLE),
    ]
    per_s = [r for r in cb["per_structure"] if r["pocket_ok"] and r["binary_label"] in (0, 1)]
    rng = np.random.default_rng(42)

    for idx, (fam_key, fam_label, col) in enumerate(fam_order):
        vals = [r["composite"] for r in per_s if r["family"] == fam_key]
        rrows = [r for r in per_s if r["family"] == fam_key]
        bp = axB.boxplot(
            [vals], positions=[idx], widths=0.42, patch_artist=True,
            showfliers=False, medianprops=dict(color="black", lw=1.6),
            boxprops=dict(facecolor=col, alpha=0.32, edgecolor=col, lw=1.3),
            whiskerprops=dict(color=col, lw=1.2),
            capprops=dict(color=col, lw=1.2),
        )
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        axB.scatter(
            np.full(len(vals), idx) + jitter, vals,
            color=col, edgecolor="white", linewidth=0.6, s=42, zorder=4,
        )
        # Annotate notable boundary structures
        for r, jx in zip(rrows, jitter):
            if r["id"] in ("Cut190", "IsPETase", "LCC_WT", "PET46", "HiC", "POP", "CalB", "AChE_Tc"):
                dx = 0.16 if jx >= 0 else -0.16
                ha = "left" if dx > 0 else "right"
                axB.text(idx + jx + dx * 0.4, r["composite"] + 0.08, r["id"],
                         fontsize=6.8, color=DARK_GREY, ha=ha, va="bottom")

    axB.axhline(-1.1587, ls="--", color=BLUE, lw=1.4, zorder=2,
                label="Pinned decision boundary (-1.1587)")
    axB.axhline(-0.2967, ls=":", color=BLUISH_GREEN, lw=1.2, zorder=2,
                label="Core production anchor (-0.2967)")
    axB.text(
        4.35, -1.08,
        "10/10 positives >= -1.1587 (Sens = 100%)\n24/24 negatives < -1.1587 (Spec = 100%)\n6THS (S165A trap): 0 triads at S4",
        fontsize=7.5, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axB.set_xticks(range(len(fam_order)))
    axB.set_xticklabels([f[1] for f in fam_order], fontsize=8.0)
    axB.set_ylabel("S5 Composite Cleft Score (z-units)")
    axB.set_ylim(-3.55, 1.35)
    axB.set_title("B   Expanded Crystal Benchmark (N = 35)",
                  loc="left", fontsize=9.8)
    axB.legend(loc="lower left", frameon=True, fontsize=7.4)
    axB.spines[["top", "right"]].set_visible(False)

    # ---- Panel C: ROC & PR Curves with Bootstrap CIs and LOO-CV (bottom-right) ----
    axC = fig.add_subplot(gs[1, 1])
    comp_auc = cb["auc_metrics"]["composite"]
    exp_auc = cb["auc_metrics"]["exposure_percentile"]
    loo_cv = cb["leave_one_out_cv"]

    rc_comp = comp_auc["roc_curve"]
    rc_exp = exp_auc["roc_curve"]
    axC.plot([p["fpr"] for p in rc_comp], [p["tpr"] for p in rc_comp],
             color=BLUE, lw=2.2,
             label=f"Composite Score ROC-AUC = {comp_auc['roc_auc']:.3f} "
                   f"(95% CI {comp_auc['roc_auc_ci95'][0]:.2f}–{comp_auc['roc_auc_ci95'][1]:.2f})")
    axC.plot([p["fpr"] for p in rc_exp], [p["tpr"] for p in rc_exp],
             color=BLUISH_GREEN, lw=2.0, ls="-.",
             label=f"Exposure Percentile ROC-AUC = {exp_auc['roc_auc']:.3f} "
                   f"(95% CI {exp_auc['roc_auc_ci95'][0]:.2f}–{exp_auc['roc_auc_ci95'][1]:.2f})")
    axC.plot([0, 1], [0, 1], ls="--", color=MID_GREY, lw=1.0, label="Random classifier (AUC = 0.500)")
    axC.scatter([0.0], [1.0], color=VERMILION, s=60, zorder=5,
                label="Pinned boundary (-1.1587): TPR=1.00, FPR=0.00")

    axC.text(
        0.97, 0.36,
        f"PR-AUC (Composite): {comp_auc['pr_auc']:.3f} "
        f"[{comp_auc['pr_auc_ci95'][0]:.2f}–{comp_auc['pr_auc_ci95'][1]:.2f}]\n"
        f"PR-AUC (Exposure): {exp_auc['pr_auc']:.3f} "
        f"[{exp_auc['pr_auc_ci95'][0]:.2f}–{exp_auc['pr_auc_ci95'][1]:.2f}]\n"
        f"34-fold LOO-CV OOF ROC-AUC: {loo_cv['oof_roc_auc']:.3f}\n"
        f"34-fold LOO-CV OOF PR-AUC: {loo_cv['oof_pr_auc']:.3f}\n"
        f"Mann–Whitney U p = {cb['separation']['mwu_composite_p']:.2e}",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axC.set_xlabel("False Positive Rate (1 - Specificity)")
    axC.set_ylabel("True Positive Rate (Sensitivity)")
    axC.set_xlim(-0.03, 1.03)
    axC.set_ylim(-0.03, 1.06)
    axC.set_title("C   Benchmark ROC Curves & LOO-CV",
                  loc="left", fontsize=9.8)
    axC.legend(loc="lower right", frameon=True, fontsize=7.0)
    axC.spines[["top", "right"]].set_visible(False)

    _save_all(
        fig,
        "figure1",
        extra_stems=["fig1_pipeline_and_benchmark", "graphical_abstract"],
        save_root_stems=["graphical_abstract"],
    )


def make_figure2() -> None:
    """Figure 2: Sequence-identity reach gradient vs 50.2% floor + 9.81M dark-tail depletion."""
    sens_json = json.loads((SNAP / "sensitivity.json").read_text())
    eq_json = json.loads((PROC / "equivalence.json").read_text())

    floor_rate = eq_json["baseline"]["rate"] * 100.0
    floor_ci = [w * 100.0 for w in eq_json["baseline"]["wilson95"]]
    floor_n = eq_json["baseline"]["n"]

    with open(SNAP / "seqid_per_hit.csv") as fh:
        seq_rows = [
            r for r in csv.DictReader(fh)
            if r["triad"] == "True" and r["low_coverage"] == "False"
        ]

    band_defs = [
        (">60%", 60.0001, 101.0),
        ("40–60%", 40.0, 60.0001),
        ("30–40%", 30.0, 40.0),
        ("25–30%", 25.0, 30.0),
    ]
    labels, rates, ci_lo, ci_hi, counts, bar_cols = [], [], [], [], [], []
    for disp, lo_v, hi_v in band_defs:
        sub = [r for r in seq_rows if lo_v <= float(r["seqid_nearest"]) < hi_v]
        k = sum(1 for r in sub if r["above_line"] == "True")
        n = len(sub)
        r = 100.0 * k / n if n else 0.0
        lo, hi = _wilson_ci(k, n)
        labels.append(f"{disp}\n(n={n})")
        rates.append(r)
        ci_lo.append(r - 100.0 * lo)
        ci_hi.append(100.0 * hi - r)
        counts.append(f"{k}/{n}")
        bar_cols.append(BLUE if r >= floor_rate else SKY_BLUE)

    # Add 20-25% and <20% credible-coverage bands from sensitivity.json
    by_sband = {b["bin"]: b for b in sens_json["band_rates_vs_floor"]}
    for key, disp, col in [
        ("20-25%", "20–25%\n(dark tail)", VERMILION),
        ("<20%", "<20%\n(9.05M dark)", "#9B2226"),
    ]:
        b = by_sband[key]
        k, n = int(b["k_above"]), int(b["n_triad"])
        r = 100.0 * k / n if n else 0.0
        lo, hi = _wilson_ci(k, n)
        labels.append(f"{disp}\n(n={n})")
        rates.append(r)
        ci_lo.append(r - 100.0 * lo)
        ci_hi.append(100.0 * hi - r)
        counts.append(f"{k}/{n}")
        bar_cols.append(col)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Sequence-identity gradient
    xs = np.arange(len(labels))
    axA.axhspan(floor_ci[0], floor_ci[1], color=AMBER, alpha=0.18, zorder=1,
                label=f"Random floor 95% CI ({floor_ci[0]:.1f}–{floor_ci[1]:.1f}%)")
    axA.axhline(floor_rate, ls="--", color=AMBER, lw=1.6, zorder=2,
                label=f"Powered random floor: {floor_rate:.1f}% (105/{floor_n})")
    axA.bar(xs, rates, width=0.58, color=bar_cols, edgecolor=DARK_GREY, lw=0.7, zorder=3)
    axA.errorbar(xs, rates, yerr=[ci_lo, ci_hi], fmt="none", ecolor=DARK_GREY,
                 capsize=3.5, lw=1.1, zorder=4)

    for x, r, cnt in zip(xs, rates, counts):
        y_txt = min(r + ci_hi[x] + 2.0, 97.5)
        axA.text(x, y_txt, f"{r:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold" if r == 0 else "normal")

    axA.annotate(
        "Crosses random floor\nnear ~45% sequence identity",
        xy=(1.55, floor_rate), xytext=(2.4, 78.0),
        arrowprops=dict(arrowstyle="->", color=DARK_GREY, lw=1.2),
        fontsize=8.0, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MID_GREY, lw=0.8),
    )
    axA.set_xticks(xs)
    axA.set_xticklabels(labels, fontsize=7.8)
    axA.set_ylabel("Exposed-Cleft Pass Rate | Triad (%)")
    axA.set_xlabel("Pairwise Sequence Identity to Nearest PET-Hydrolase Query (Smith–Waterman)")
    axA.set_ylim(0, 112)
    axA.set_title("A   PET-Branch Exposed-Cleft Signal Is Bounded by Sequence Homology",
                  loc="left", fontsize=9.8)
    axA.legend(loc="upper right", frameon=True, fontsize=7.5)
    axA.spines[["top", "right"]].set_visible(False)

    # Panel B: 9.81M Maximum-Sensitivity Dark-Tail Search & Depletion by Foldseek Stratum
    with open(SNAP / "sensitivity_per_hit.csv") as fh:
        s_rows = [
            r for r in csv.DictReader(fh)
            if r["triad_found"] == "True" and r["low_coverage"] == "False"
        ]
    s_defs = [
        ("<12% fident\n(deep dark)", 0.0, 12.0),
        ("12–18% fident\n(divergent)", 12.0, 18.0),
        ("18–25% fident\n(twilight)", 18.0, 25.001),
    ]
    s_labels, s_rates, s_lo, s_hi, s_tags = [], [], [], [], []
    for sdisp, flo, fhi in s_defs:
        sub = [r for r in s_rows if flo <= float(r["max_fident"]) < fhi]
        kk = sum(1 for r in sub if r["above_threshold"] == "True")
        nn = len(sub)
        rr = 100.0 * kk / nn if nn else 0.0
        lo, hi = _wilson_ci(kk, nn)
        s_labels.append(sdisp)
        s_rates.append(rr)
        s_lo.append(rr - 100.0 * lo)
        s_hi.append(100.0 * hi - rr)
        s_tags.append(f"{rr:.1f}%\n({kk}/{nn})")

    cred_sub25 = sens_json["divergent_tail_biotite"]["<25%"]
    kk, nn = int(cred_sub25["above"]), int(cred_sub25["triad"])
    rr = 100.0 * kk / nn
    lo, hi = _wilson_ci(kk, nn)
    s_labels.append("Pooled <25%\n(SW seqid)")
    s_rates.append(rr)
    s_lo.append(rr - 100.0 * lo)
    s_hi.append(100.0 * hi - rr)
    s_tags.append(f"{rr:.1f}%\n({kk}/{nn})")

    x_b = np.arange(len(s_labels))
    axB.axhspan(floor_ci[0], floor_ci[1], color=AMBER, alpha=0.18, zorder=1)
    axB.axhline(floor_rate, ls="--", color=AMBER, lw=1.6, zorder=2,
                label=f"Powered random floor ({floor_rate:.1f}%)")
    axB.bar(x_b, s_rates, width=0.55, color=[VERMILION, VERMILION, "#E07A5F", "#9B2226"],
            edgecolor=DARK_GREY, lw=0.7, zorder=3)
    axB.errorbar(x_b, s_rates, yerr=[s_lo, s_hi], fmt="none", ecolor=DARK_GREY,
                 capsize=3.5, lw=1.1, zorder=4)
    for x, r, tag in zip(x_b, s_rates, s_tags):
        axB.text(x, r + s_hi[x] + 1.8, tag, ha="center", va="bottom", fontsize=7.6)

    axB.text(
        0.04, 0.80,
        "Max-sensitivity search (-s 9.5):\n"
        "• 9,810,546 total targets retrieved\n"
        "• 9,050,775 targets at <20% identity\n"
        "• Credible sub-25% pass rate: 11.3% (70/619)\n"
        "  vs. 50.2% floor (RR = 0.23, p = 1.5e-6)\n"
        "• pLDDT-matched rate: 15.7% (depleted)",
        transform=axB.transAxes, fontsize=7.5, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axB.set_xticks(x_b)
    axB.set_xticklabels(s_labels, fontsize=7.8)
    axB.set_ylabel("Exposed-Cleft Pass Rate | Triad (%)")
    axB.set_ylim(0, 72)
    axB.set_title("B   9.81M Dark-Tail Neighbors Are Depleted Below Floor",
                  loc="left", fontsize=9.8)
    axB.legend(loc="upper right", frameon=True, fontsize=7.5)
    axB.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save_all(fig, "figure2", extra_stems=["fig2_seqid_and_dark_tail"])


def make_figure3() -> None:
    """Figure 3: Stage-wise lift decomposition (53x S4 triad enrichment vs non-selective S5 floor)."""
    eq = json.loads((PROC / "equivalence.json").read_text())
    base = eq["baseline"]["rate"] * 100.0
    bw = [w * 100.0 for w in eq["baseline"]["wilson95"]]
    n2 = eq["baseline"]["n"]

    with open(PROC / "floor_enlarged_pooled.csv") as fh:
        floor_comps = [
            float(r["composite"])
            for r in csv.DictReader(fh)
            if r["triad_found"] == "True" and r["composite"] != ""
        ]

    fig, (axL, axM, axR) = plt.subplots(
        1, 3, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.0, 0.95, 1.35]}
    )

    # Panel A: 53-fold triad enrichment at S4
    axL.bar([0, 1], [1.87, 99.3], width=0.55, color=[MID_GREY, BLUISH_GREEN],
            edgecolor=DARK_GREY, lw=0.8, zorder=3)
    axL.text(0, 1.87 + 2.5, "1.87%\n(209/11,498)", ha="center", va="bottom", fontsize=8.5)
    axL.text(1, 99.3 + 2.0, "99.3%\n(889/895)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axL.annotate(
        "53-fold enrichment\nof catalytic triads",
        xy=(0.72, 78), xytext=(-0.25, 58),
        arrowprops=dict(arrowstyle="->", color=DARK_GREY, lw=1.3),
        fontsize=8.0, fontweight="bold", color=BLUISH_GREEN,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=BLUISH_GREEN, lw=0.8),
    )
    axL.set_xticks([0, 1])
    axL.set_xticklabels(["Random Atlas\nProteins", "Fold-Class\nSearch Hits"])
    axL.set_ylabel("S4 Catalytic-Triad Rate (%)")
    axL.set_ylim(0, 114)
    axL.set_title("A   S4 Fold/Triad Gate (53× Lift)", loc="left", fontsize=9.8)
    axL.spines[["top", "right"]].set_visible(False)

    # Panel B: S5 non-selectivity on random triad-bearers (50.2%)
    axM.bar([0], [base], width=0.45, color=AMBER, edgecolor=DARK_GREY, lw=0.8, zorder=3)
    axM.errorbar(0, base, yerr=[[base - bw[0]], [bw[1] - base]], fmt="none",
                 ecolor="black", capsize=5, lw=1.4, zorder=4)
    axM.axhline(50.0, ls=":", color=MID_GREY, lw=1.0)
    axM.text(0, bw[1] + 2.5, f"{base:.1f}%\n(105/{n2})\n95% CI: {bw[0]:.1f}–{bw[1]:.1f}%",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axM.text(0, base / 2, "Half of unrelated\nserine hydrolases\npass exposure gate",
             ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    axM.set_xticks([0])
    axM.set_xticklabels([f"Random Triad-Bearing\nHydrolases (n = {n2})"])
    axM.set_ylabel("Clear S5 Exposed-Cleft Line (%)")
    axM.set_ylim(0, 100)
    axM.set_title("B   S5 Exposure Gate Is Non-Selective", loc="left", fontsize=9.8)
    axM.spines[["top", "right"]].set_visible(False)

    # Panel C: Composite score distribution of the n=209 random floor
    bins = np.linspace(-3.8, 6.2, 26)
    below = [v for v in floor_comps if v < -1.1587]
    above = [v for v in floor_comps if v >= -1.1587]
    axR.hist(below, bins=bins, color=MID_GREY, alpha=0.65, edgecolor="white",
             label=f"Below boundary: 104/{n2} (49.8%)")
    axR.hist(above, bins=bins, color=AMBER, alpha=0.85, edgecolor="white",
             label=f"Above boundary (>= -1.1587): 105/{n2} (50.2%)")
    axR.axvline(-1.1587, ls="--", color=VERMILION, lw=1.6,
                label="Pinned boundary (-1.1587)")
    axR.set_xlabel("S5 Composite Cleft Score (z-units)")
    axR.set_ylabel("Random Triad-Bearing Proteins")
    axR.set_title(f"C   Random Hydrolase Floor Distribution (n = {n2})", loc="left", fontsize=9.8)
    axR.legend(loc="upper right", frameon=True, fontsize=7.5)
    axR.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save_all(fig, "figure3", extra_stems=["fig3_enlarged"])


def make_figure4() -> None:
    """Figure 4: Per-anchor top-300 comparison vs 50.2% floor + bits-stratified gradient."""
    eq = json.loads((PROC / "equivalence.json").read_text())
    bg = json.loads((PROC / "bits_gradient_enlarged.json").read_text())

    pet = eq["pet_branch"]["rate"] * 100.0
    pet_ci = [w * 100.0 for w in _wilson_ci(eq["pet_branch"]["k"], eq["pet_branch"]["n"])]
    ache = eq["ache_branch"]["rate"] * 100.0
    ache_ci = [w * 100.0 for w in _wilson_ci(eq["ache_branch"]["k"], eq["ache_branch"]["n"])]
    base = eq["baseline"]["rate"] * 100.0
    bw = [w * 100.0 for w in eq["baseline"]["wilson95"]]
    n2 = eq["baseline"]["n"]
    ub = eq["one_sided_95_upper_bound_on_enrichment"] * 100.0
    p_nonsup = eq["tost"]["p_upper_not_enriched_above_delta"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: Per-anchor comparison against enlarged floor
    xs = [0, 1, 2]
    vals = [pet, ache, base]
    yerr_lo = [pet - pet_ci[0], ache - ache_ci[0], base - bw[0]]
    yerr_hi = [pet_ci[1] - pet, ache_ci[1] - ache, bw[1] - base]
    axL.axhspan(bw[0], bw[1], color=AMBER, alpha=0.16, zorder=1)
    axL.axhline(base, ls="--", color=AMBER, lw=1.5, zorder=2)
    axL.bar(xs, vals, width=0.56, color=[BLUE, VERMILION, AMBER],
            edgecolor=DARK_GREY, lw=0.8, zorder=3)
    axL.errorbar(xs, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
                 ecolor="black", capsize=4.5, lw=1.3, zorder=4)
    tags = [
        f"{pet:.1f}%\n(96/294)",
        f"{ache:.1f}%\n(26/297)",
        f"{base:.1f}%\n(105/{n2})",
    ]
    for x, v, yh, t in zip(xs, vals, yerr_hi, tags):
        axL.text(x, v + yh + 1.8, t, ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    axL.text(
        0.03, 0.95,
        f"TOST non-superiority vs. floor (margin +10 pp):\n"
        f"• Difference: {pet - base:+.1f} pp (rate ratio = 0.65)\n"
        f"• One-sided 95% upper bound: {ub:+.1f} pp\n"
        f"• Non-superiority p = {p_nonsup:.1e} (depleted)",
        transform=axL.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axL.set_xticks(xs)
    axL.set_xticklabels([
        "PET-Hydrolase\nBranch (Top 300)",
        "AChE Gorge\nBranch (Top 300)",
        f"Powered Random\nFloor (n = {n2})",
    ])
    axL.set_ylabel("Exposed-Cleft Pass Rate | Triad (%)")
    axL.set_ylim(0, 78)
    axL.set_title("A   PET-Hydrolase Branch Sits Below the Powered Floor", loc="left", fontsize=9.8)
    axL.spines[["top", "right"]].set_visible(False)

    # Right panel: Bits-stratified tail gradient
    tiers = bg["tiers"]
    t_labels = [
        t["label"].replace("top ", "Top ").replace("rank ", "Rank ")
        + f"\n(>= {int(t['min_bits'])} bits)"
        for t in tiers
    ]
    t_rates = [t["rate"] * 100.0 for t in tiers]
    t_lo, t_hi = [], []
    for t in tiers:
        lo, hi = _wilson_ci(int(t["k"]), int(t["n"]))
        r = t["rate"] * 100.0
        t_lo.append(r - 100.0 * lo)
        t_hi.append(100.0 * hi - r)

    xr = np.arange(len(tiers))
    axR.axhspan(bw[0], bw[1], color=AMBER, alpha=0.16, zorder=1)
    axR.axhline(base, ls="--", color=AMBER, lw=1.5, zorder=2,
                label=f"Powered random floor ({base:.1f}%)")
    axR.errorbar(xr, t_rates, yerr=[t_lo, t_hi], fmt="-o", color=BLUE,
                 ecolor=DARK_GREY, lw=2.2, ms=6.5, capsize=4, zorder=4,
                 label="PET-branch bit-score tier (95% CI)")
    for x, t, yh in zip(xr, tiers, t_hi):
        v = t["rate"] * 100.0
        star = " *" if t["above_floor"] and t["fisher_p_vs_enlarged_floor"] < 0.05 else ""
        axR.text(x, v + yh + 2.0, f"{v:.1f}%{star}\n({t['k']}/{t['n']})",
                 ha="center", va="bottom", fontsize=7.6)

    top = tiers[0]
    axR.text(
        0.97, 0.85,
        f"* Top 25 (>= {int(top['min_bits'])} bits):\n"
        f"  80.0% (20/25) vs. {base:.1f}% floor\n"
        f"  Rate ratio = {top['rr_vs_enlarged_floor']:.2f}×, Fisher p = {top['fisher_p_vs_enlarged_floor']:.4f}\n"
        f"• Crosses below floor by Top 100\n"
        f"  (~1090 bits ≈ 35% sequence identity)",
        transform=axR.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axR.set_xticks(xr)
    axR.set_xticklabels(t_labels, fontsize=7.5)
    axR.set_ylabel("Exposed-Cleft Pass Rate | Triad (%)")
    axR.set_ylim(0, 108)
    axR.set_title("B   Within-Branch Signal Decays Below Floor by Top 100", loc="left", fontsize=9.8)
    axR.legend(loc="lower left", frameon=True, fontsize=7.6)
    axR.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save_all(fig, "figure4", extra_stems=["fig4_left_enlarged", "fig4_right_enlarged"])


def make_figure5() -> None:
    """Figure 5: Multi-descriptor & BHET receptor-ligand docking ablation in the divergent tail."""
    abl = json.loads((PROC / "multi_descriptor_ablation.json").read_text())
    by_key = {r["descriptor_key"]: r for r in abl["ablation_summary"]}
    per_s = abl["per_structure"]

    fig = plt.figure(figsize=(11.6, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], width_ratios=[1.0, 1.0],
                          hspace=0.46, wspace=0.25)

    # ---- Panel A: Multi-Descriptor Selectivity Profile (top row spanning both cols) ----
    axA = fig.add_subplot(gs[0, :])
    spec_keys = [
        ("d1_composite", "D1: Exposure\nComposite\n(>= -1.16)"),
        ("d2_arom_6A", "D2a: Subsite\nAromatic\n(<= 6.0 Å)"),
        ("d2_arom_clamp", "D2b: Aromatic\nClamp\nGeometry"),
        ("d3_pocket_tm", "D3a: Pocket\nTM-Score\n(>= 0.66)"),
        ("d3_bhet_vina", "D3b: BHET\nVina Score\n(<= -4.76)"),
        ("joint_d1_d2", "Joint:\nD1 + D2b\nClamp"),
        ("joint_d1_d3_tm", "Joint:\nD1 + D3a\nPocket TM"),
        ("joint_d1_d2_d3_tm", "Joint 3-Way:\nD1 + D2b\n+ D3a"),
        ("joint_all_with_vina", "Joint 4-Way:\nD1 + D2b +\nD3a + Vina"),
    ]

    cohort_bars = [
        ("crystal_positive", "Crystal Positives (n = 10)", BLUE),
        ("pet_homolog_ge50", "Metagenomic Homologs >=50% id (n = 23)", SKY_BLUE),
        ("random_floor_n209", "Powered Random Floor (n = 209)", AMBER),
        ("divergent_lt25_vs_floor", "Divergent Tail <25% id (n = 173)", "#E07A5F"),
        ("divergent_lt20_vs_floor", "Divergent Tail <20% id (n = 22)", VERMILION),
    ]

    x_base = np.arange(len(spec_keys))
    width = 0.155
    offsets = [-2 * width, -width, 0.0, width, 2 * width]

    for off, (ckey, clabel, col) in zip(offsets, cohort_bars):
        rates = []
        for skey, _slabel in spec_keys:
            row = by_key[skey]
            if ckey in ("crystal_positive", "pet_homolog_ge50", "random_floor_n209"):
                r = 100.0 * (row[ckey]["rate"] or 0.0)
            else:
                r = 100.0 * (row[ckey]["rate_cand"] or 0.0)
            rates.append(r)
        axA.bar(x_base + off, rates, width=width, color=col,
                edgecolor=DARK_GREY, lw=0.5, label=clabel, zorder=3)
        if ckey == "divergent_lt20_vs_floor":
            for bx, r in zip(x_base + off, rates):
                axA.text(bx, r + 1.8, f"{r:.0f}%", ha="center", va="bottom",
                         fontsize=6.8, fontweight="bold", color=VERMILION)

    axA.axvline(4.5, ls="--", color=MID_GREY, lw=1.2)
    axA.text(2.0, 106, "Marginal Single-Feature Descriptors", ha="center", va="bottom",
             fontsize=8.4, fontweight="bold", color=DARK_GREY)
    axA.text(6.5, 106, "Joint Multi-Descriptor Conjunction Gates (0% in <20% Tail)",
             ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=VERMILION)
    axA.set_xticks(x_base)
    axA.set_xticklabels([s[1] for s in spec_keys], fontsize=7.4)
    axA.set_ylabel("Pass Rate | Catalytic Triad (%)")
    axA.set_ylim(0, 136)
    axA.set_title(
        "A   Orthogonal Structural & Docking Descriptors Do Not Rescue Discovery in the <20% Identity Tail",
        loc="left", fontsize=10.0,
    )
    axA.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.3)
    axA.spines[["top", "right"]].set_visible(False)

    # ---- Panel B: Local Pocket TM-Score vs Size-Invariant Exposure (bottom-left) ----
    axB = fig.add_subplot(gs[1, 0])
    scatter_groups = [
        ("random_floor_n209", "Random Floor (n=209)", AMBER, "o", 22, 0.45),
        ("divergent_20_25_fident_lt18", "Divergent 20–25% (n=151)", "#E07A5F", "^", 26, 0.65),
        ("divergent_lt20_seqid", "Divergent <20% (n=22)", VERMILION, "D", 38, 0.90),
        ("pet_homolog_ge50_seqid", "Homologs >=50% (n=23)", SKY_BLUE, "s", 36, 0.85),
        ("crystal_negative", "Crystal Negatives (n=24)", PURPLE, "v", 38, 0.80),
        ("crystal_positive", "Crystal Positives (n=10)", BLUE, "*", 95, 1.00),
    ]
    for ckey, clabel, col, marker, sz, alpha in scatter_groups:
        pts = [r for r in per_s if r["cohort"] == ckey]
        axB.scatter(
            [r["local_pocket_tm_score"] for r in pts],
            [r["exposure"] for r in pts],
            color=col, marker=marker, s=sz, alpha=alpha,
            edgecolor="white" if sz > 30 else "none", linewidth=0.5, label=clabel,
        )
    tm_thr = abl["thresholds"]["local_pocket_tm_min"]
    exp_thr = abl["thresholds"]["exposure_raw_min"]
    axB.axvline(tm_thr, ls="--", color=DARK_GREY, lw=1.1)
    axB.axhline(exp_thr, ls="--", color=BLUE, lw=1.1)
    axB.fill_between([tm_thr, 1.05], exp_thr, 0.30, color=BLUE, alpha=0.08)
    axB.text(
        0.99, 0.015,
        "Top-Right PET Quadrant:\n9/10 Crystal Positives\n20/23 Homologs (>=50%)\n0/22 Divergent (<20% tail)",
        transform=axB.transAxes, fontsize=7.2, ha="right", va="bottom",
        fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F9FD", edgecolor=BLUE, lw=0.8),
    )
    axB.set_xlim(0.08, 1.04)
    axB.set_ylim(-0.01, 0.29)
    axB.set_xlabel("Local Active-Site Pocket TM-Score (12 Å Sphere vs. 6EQE/4EB0)")
    axB.set_ylabel("Size-Invariant Cleft Exposure (Percentile)")
    axB.set_title("B   Joint Pocket TM-Score & Cleft Exposure Separation", loc="left", fontsize=9.8)
    axB.legend(loc="upper left", frameon=True, fontsize=6.9)
    axB.spines[["top", "right"]].set_visible(False)

    # ---- Panel C: Live AutoDock Vina BHET Binding Affinity Distributions (bottom-right) ----
    axC = fig.add_subplot(gs[1, 1])
    vina_groups = [
        ("crystal_positive", "Crystal\nPositives", BLUE),
        ("crystal_negative", "Crystal\nNegatives", PURPLE),
        ("pet_homolog_ge50_seqid", "Homologs\n>=50% id", SKY_BLUE),
        ("random_floor_n209", "Random\nFloor", AMBER),
        ("divergent_lt20_seqid", "Divergent\n<20% id", VERMILION),
    ]
    rng = np.random.default_rng(42)
    v_labels = []
    for idx, (ckey, clabel, col) in enumerate(vina_groups):
        vals = [r["bhet_vina_kcal_mol"] for r in per_s
                if r["cohort"] == ckey and r.get("bhet_vina_kcal_mol") is not None]
        v_labels.append(f"{clabel}\n(n={len(vals)})")
        clipped_vals = [min(v, -1.8) for v in vals]
        axC.boxplot(
            [clipped_vals], positions=[idx], widths=0.42, patch_artist=True,
            showfliers=False, medianprops=dict(color="black", lw=1.5),
            boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, lw=1.3),
            whiskerprops=dict(color=col, lw=1.2),
            capprops=dict(color=col, lw=1.2),
        )
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        axC.scatter(np.full(len(vals), idx) + jit, clipped_vals, color=col,
                    edgecolor="white", lw=0.4, s=28, zorder=4)

    vina_thr = abl["thresholds"]["bhet_vina_kcal_mol_max"]
    axC.axhline(vina_thr, ls="--", color=DARK_GREY, lw=1.1,
                label=f"80% positive sensitivity line ({vina_thr:.2f} kcal/mol)")
    axC.text(
        0.03, 0.95,
        "BHET docking affinities overlap across\npositives (med -5.33), negatives (med -4.95),\nrandom floor (med -5.25), and <20% tail (-5.88)\n(steric-clash outliers clipped at -1.8 kcal/mol)",
        transform=axC.transAxes, fontsize=7.1, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axC.set_xticks(range(len(v_labels)))
    axC.set_xticklabels(v_labels, fontsize=7.8)
    axC.set_ylim(-8.3, -1.2)
    axC.set_ylabel("AutoDock Vina BHET Affinity (kcal/mol)")
    axC.set_title("C   Active-Site BHET Docking Does Not Discriminate", loc="left", fontsize=9.8)
    axC.legend(loc="lower right", frameon=True, fontsize=7.1)
    axC.spines[["top", "right"]].set_visible(False)

    _save_all(fig, "figure5", extra_stems=["fig5_multidescriptor_ablation"])


def make_figureS1() -> None:
    """Supplementary Figure S1: Global pLDDT ECDF & violin distributions across cohorts."""
    pc = json.loads((PROC / "plddt_confound.json").read_text())
    a = pc["_arrays"]
    groups = [
        ("Divergent <25% (credible)", np.array(a["divergent_global"]) * 100.0, BLUISH_GREEN),
        ("Divergent <20% (credible)", np.array(a["divergent_sub20_global"]) * 100.0, BLUE),
        ("Powered Random Floor", np.array(a["baseline_global"]) * 100.0, AMBER),
        ("Near-Homologs (above line)", np.array(a["near_homolog_global"]) * 100.0, VERMILION),
    ]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    for name, v, col in groups:
        vs = np.sort(v)
        ys = np.arange(1, len(vs) + 1) / len(vs)
        axL.step(vs, ys, where="post", color=col, lw=2.0,
                 label=f"{name} (n={len(v)}, med={np.median(v):.1f}%)")
    axL.set_xlabel("Global ESMFold pLDDT (%)")
    axL.set_ylabel("Empirical Cumulative Distribution (ECDF)")
    axL.set_title("A   Global pLDDT Cumulative Distributions", loc="left", fontsize=10.0)
    axL.legend(loc="upper left", frameon=True, fontsize=7.5)
    axL.spines[["top", "right"]].set_visible(False)

    data = [v for _, v, _ in groups]
    cols = [c for _, _, c in groups]
    short_labels = [
        f"Divergent <25%\n(n={len(data[0])})",
        f"Divergent <20%\n(n={len(data[1])})",
        f"Random Floor\n(n={len(data[2])})",
        f"Near-Homologs\n(n={len(data[3])})",
    ]
    parts = axR.violinplot(data, positions=range(len(groups)), showmedians=True, showextrema=False)
    for body, col in zip(parts["bodies"], cols):
        body.set_facecolor(col)
        body.set_edgecolor(DARK_GREY)
        body.set_alpha(0.55)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(1.8)

    dvb = next(t for t in pc["tests_global"] if t["comparison"] == "divergent vs baseline")
    axR.text(
        0.03, 0.05,
        f"Divergent (<25%) vs. Random Floor:\n"
        f"• Median pLDDT: 92.9% vs. 90.1% (Mean: 91.5% vs. 88.9%)\n"
        f"• Mann–Whitney U p = {dvb['mannwhitney_p']:.2e}, Cliff's delta = {dvb['cliffs_delta_a_vs_b']:+.2f}\n"
        f"• pLDDT-matched exposed-cleft rate: 15.7% vs. 50.2% floor",
        transform=axR.transAxes, fontsize=7.5, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor=MID_GREY, lw=0.8),
    )
    axR.set_xticks(range(len(short_labels)))
    axR.set_xticklabels(short_labels, fontsize=8.0)
    axR.set_ylabel("Global ESMFold pLDDT (%)")
    axR.set_ylim(68, 101)
    axR.set_title("B   Divergent-Tail Models Are Higher-Confidence Than Floor", loc="left", fontsize=10.0)
    axR.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    _save_all(fig, "figS1_plddt_bands", extra_stems=["figS_plddt_bands"])


def main() -> int:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figureS1()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
