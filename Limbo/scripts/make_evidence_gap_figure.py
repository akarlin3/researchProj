#!/usr/bin/env python3
"""Generate publication-grade multi-panel vector PDF figure:
  (a) PRISMA-style literature screening flow (886 identified -> 113 included)
  (b) UQ Paradigm x Validation Tier evidence-gap heatmap
  (c) UQ Paradigm x Clinical Anatomy / Modality Domain evidence-gap heatmap

Reads all counts and test statistics strictly from ``results/prisma_evidence_gap.json``
(zero hardcoded metrics) and saves ``figures/fig4_prisma_evidence_gap.pdf``.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_JSON = ROOT / "results" / "prisma_evidence_gap.json"
OUT_PDF = ROOT / "figures" / "fig4_prisma_evidence_gap.pdf"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.10,
        }
    )


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.9,
    ls: str = "-",
    pad: float = 0.25,
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.9",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.2,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_prisma_panel(ax: plt.Axes, data: dict) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 106)
    ax.axis("off")

    flow = data["prisma_flow"]
    ident = flow["identification"]
    scr = flow["screening"]
    elig = flow["eligibility"]
    inc = flow["included"]
    reasons = elig["exclusion_reasons"]
    secs = inc["by_citations_section"]

    ax.text(
        0.5,
        105.2,
        "(a) PRISMA-Style Literature Screening Flow",
        ha="left",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        101.4,
        f"Curated corpus ({data['year_range'][0]}–{data['year_range'][1]}); 100% DOI/arXiv/URL verified",
        ha="left",
        va="top",
        fontsize=7.0,
        color="#475569",
    )

    # Vertical stage ribbons on the far left
    stages = [
        (0.5, 76.0, 5.2, 21.5, "#1E3A8A", "ID"),
        (0.5, 53.5, 5.2, 16.5, "#0F766E", "SCR"),
        (0.5, 24.5, 5.2, 23.0, "#B45309", "ELIG"),
        (0.5, 2.0, 5.2, 16.5, "#3730A3", "INC"),
    ]
    for sx, sy, sw, sh, sc, slbl in stages:
        _draw_box(ax, sx, sy, sw, sh, fc=sc, ec=sc, lw=0.6, pad=0.15, zorder=2)
        ax.text(
            sx + sw / 2,
            sy + sh / 2,
            slbl,
            ha="center",
            va="center",
            rotation=90,
            color="white",
            fontsize=6.6,
            fontweight="bold",
            zorder=4,
        )

    # Main spine boxes: x=[8.2, 54.0] (w=45.8, cx=31.1)
    # Right exclusion boxes: x=[60.8, 98.8] (w=38.0, cx=79.8)

    # 1. Identification
    _draw_box(ax, 8.2, 76.0, 45.8, 21.5, fc="#EFF6FF", ec="#1E3A8A", lw=1.0)
    ax.text(
        31.1,
        94.7,
        f"Records Identified (n = {ident['records_identified_total']})",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="#1E3A8A",
    )
    id_lines = (
        f"• PubMed / MEDLINE: {ident['pubmed_medline']}\n"
        f"• IOP / Wiley / IEEE Xplore: {ident['iop_wiley_ieee']}\n"
        f"• arXiv / PMLR / ML Conf.: {ident['arxiv_pmlr_ml_proceedings']}\n"
        f"• Chaining & QIBA/OSIPI/TCIA: {ident['citation_chaining_registries']}"
    )
    ax.text(
        10.2,
        84.1,
        id_lines,
        ha="left",
        va="center",
        fontsize=6.1,
        color="#1E293B",
        linespacing=1.35,
    )

    # Side 1: Duplicates removed
    _draw_box(ax, 60.8, 80.5, 38.0, 12.5, fc="#FEF2F2", ec="#DC2626", lw=0.85, ls="--")
    ax.text(
        79.8,
        89.3,
        f"Duplicates Removed\n(n = {ident['duplicates_removed']})",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#991B1B",
        linespacing=1.18,
    )
    ax.text(
        79.8,
        83.2,
        "Cross-database &\npreprint-to-journal",
        ha="center",
        va="center",
        fontsize=5.65,
        color="#7F1D1D",
        linespacing=1.18,
    )
    _draw_arrow(ax, (54.5, 86.75), (60.3, 86.75), color="#DC2626", lw=1.1)

    # Arrow 1 -> 2
    _draw_arrow(ax, (31.1, 75.5), (31.1, 70.6))

    # 2. Screening
    _draw_box(ax, 8.2, 53.5, 45.8, 16.5, fc="#F0FDFA", ec="#0F766E", lw=1.0)
    ax.text(
        31.1,
        66.0,
        f"Title & Abstract Screened\n(n = {scr['records_screened_title_abstract']})",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="#0F766E",
        linespacing=1.18,
    )
    ax.text(
        31.1,
        57.4,
        "Body qMRI UQ + MR-guided\nadaptive RT + stat/VoI anchors",
        ha="center",
        va="center",
        fontsize=5.95,
        color="#134E4A",
        linespacing=1.22,
    )

    # Side 2: Excluded at title/abstract
    _draw_box(ax, 60.8, 55.2, 38.0, 13.0, fc="#FEF2F2", ec="#DC2626", lw=0.85, ls="--")
    ax.text(
        79.8,
        64.6,
        f"Excluded at Screening\n(n = {scr['records_excluded_title_abstract']})",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#991B1B",
        linespacing=1.18,
    )
    ax.text(
        79.8,
        58.2,
        "Qualitative MRI, non-MR RT,\nor generic CV/NLP UQ",
        ha="center",
        va="center",
        fontsize=5.7,
        color="#7F1D1D",
        linespacing=1.2,
    )
    _draw_arrow(ax, (54.5, 61.7), (60.3, 61.7), color="#DC2626", lw=1.1)

    # Arrow 2 -> 3
    _draw_arrow(ax, (31.1, 53.0), (31.1, 48.1))

    # 3. Eligibility
    _draw_box(ax, 8.2, 24.5, 45.8, 23.0, fc="#FFFBEB", ec="#B45309", lw=1.0)
    ax.text(
        31.1,
        43.0,
        f"Full-Text Assessed\n(n = {elig['full_text_assessed']})",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="#92400E",
        linespacing=1.18,
    )
    ax.text(
        31.1,
        32.5,
        "Audited against scope rules\n(ASSUMPTIONS.md) + mechanical\nDOI/arXiv/URL claim gate",
        ha="center",
        va="center",
        fontsize=5.95,
        color="#78350F",
        linespacing=1.30,
    )

    # Side 3: Full-text exclusions (5 explicit reasons)
    _draw_box(ax, 60.8, 24.5, 38.0, 23.0, fc="#FEF2F2", ec="#DC2626", lw=0.85, ls="--")
    ax.text(
        79.8,
        44.7,
        f"Full-Text Excluded (n = {elig['full_text_excluded_total']})",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color="#991B1B",
    )
    ft_lines = (
        f"• Non-qMRI / recon-only: {reasons['non_quantitative_or_recon_only_uq']['count']}\n"
        f"• Generic ML/CV UQ: {reasons['generic_cv_ml_uq_no_qmri_tie']['count']}\n"
        f"• Non-MR / no-UQ RT: {reasons['non_mr_rt_or_no_uq']['count']}\n"
        f"• Neuro-only clinical: {reasons['neuro_only_non_transferable']['count']}\n"
        f"• Failed ID gate: {reasons['failed_identifier_gate']['count']}"
    )
    ax.text(
        62.8,
        33.7,
        ft_lines,
        ha="left",
        va="center",
        fontsize=5.8,
        color="#7F1D1D",
        linespacing=1.38,
    )
    _draw_arrow(ax, (54.5, 36.0), (60.3, 36.0), color="#DC2626", lw=1.1)

    # Arrow 3 -> 4
    _draw_arrow(ax, (31.1, 24.0), (31.1, 19.1))

    # 4. Included (strictly inside x=[8.2, 98.8], cx=53.5, generous internal margin)
    _draw_box(ax, 8.2, 2.0, 90.6, 16.5, fc="#EEF2FF", ec="#3730A3", lw=1.15)
    ax.text(
        53.5,
        14.8,
        f"Verified Corpus Included in Synthesis (n = {inc['studies_included_synthesis']})",
        ha="center",
        va="center",
        fontsize=7.25,
        fontweight="bold",
        color="#1E1B4B",
    )
    ax.text(
        53.5,
        9.4,
        (
            f"A: qMRI Est. & UQ ({secs['A_estimation_and_uq_qmri']})   •   "
            f"B: Calibration & Metrology ({secs['B_calibration_conformal_metrology']})"
        ),
        ha="center",
        va="center",
        fontsize=5.9,
        color="#312E81",
    )
    ax.text(
        53.5,
        5.0,
        (
            f"C: Benchmarks ({secs['C_biomarkers_repeatability_benchmarks']})   •   "
            f"D: VoI & Decision ({secs['D_value_of_information_decision']})   •   "
            f"E: MR-Linac RT ({secs['E_mr_linac_adaptive_rt']})"
        ),
        ha="center",
        va="center",
        fontsize=5.9,
        color="#312E81",
    )


def _draw_heatmap(
    ax: plt.Axes,
    counts: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    subtitle: str,
    highlight_zero_cols: set[int] | None = None,
    highlight_zero_rows: set[int] | None = None,
) -> None:
    n_rows, n_cols = counts.shape
    cmap = LinearSegmentedColormap.from_list(
        "limbo_teal_blue", ["#F8FAFC", "#CCFBF1", "#5EEAD4", "#0D9488", "#1E3A8A"]
    )
    vmax = max(int(counts.max()), 1)

    ax.imshow(counts, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", zorder=1)

    for i in range(n_rows):
        for j in range(n_cols):
            val = int(counts[i, j])
            is_gap_zero = (
                val == 0
                and (highlight_zero_cols is None or j in highlight_zero_cols)
                and (highlight_zero_rows is None or i in highlight_zero_rows)
            )
            if is_gap_zero:
                rect = Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    facecolor="#FEF2F2",
                    edgecolor="#DC2626",
                    linewidth=0.85,
                    linestyle="--",
                    zorder=2,
                )
                ax.add_patch(rect)
                ax.text(
                    j,
                    i,
                    "0",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#B91C1C",
                    zorder=3,
                )
            else:
                rect = Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    facecolor="none",
                    edgecolor="#CBD5E1",
                    linewidth=0.55,
                    zorder=2,
                )
                ax.add_patch(rect)
                txt_color = "white" if val >= 0.52 * vmax else ("#94A3B8" if val == 0 else "#0F172A")
                weight = "bold" if val > 0 else "normal"
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight=weight,
                    color=txt_color,
                    zorder=3,
                )

    row_totals = counts.sum(axis=1)
    for i, rt in enumerate(row_totals):
        ax.text(
            n_cols - 0.35,
            i,
            f"n={int(rt)}",
            ha="left",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#334155",
            clip_on=False,
        )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, rotation=18, ha="right", fontsize=6.7, color="#0F172A")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=6.8, color="#0F172A")
    ax.tick_params(length=2.2, width=0.6)

    for spine in ax.spines.values():
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(0.75)

    ax.set_title(
        f"{title}\n{subtitle}",
        loc="left",
        fontsize=7.5,
        fontweight="bold",
        color="#0F172A",
        pad=5.5,
    )


def make_figure() -> None:
    _configure_matplotlib()
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(12.2, 6.4))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.08], wspace=0.40)

    ax_prisma = fig.add_subplot(outer[0, 0])
    _draw_prisma_panel(ax_prisma, data)

    right = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.60)
    ax_pv = fig.add_subplot(right[0, 0])
    ax_pd = fig.add_subplot(right[1, 0])

    axes_meta = data["axes"]
    p_short = axes_meta["uq_paradigms_short"]
    v_short = axes_meta["validation_types_short"]
    d_short = axes_meta["clinical_domains_short"]

    pv = data["matrices"]["paradigm_x_validation"]
    pv_mat = np.array(pv["counts"], dtype=int)
    pv_st = pv["independence_test"]
    _draw_heatmap(
        ax_pv,
        pv_mat,
        row_labels=p_short,
        col_labels=v_short,
        title="(b) UQ Paradigm × Validation Tier (Evidence-Gap Matrix)",
        subtitle=(
            rf"$\chi^2({pv_st['df']})={pv_st['chi2']:.2f},\; "
            rf"p_{{\mathrm{{perm}}}}={pv_st['p_permutation_mc']:.4f},\; "
            rf"V={pv_st['cramers_v']:.3f}$"
            f"  |  {pv['zero_cells']}/30 ({pv['sparsity_pct']:.1f}%) zero cells"
        ),
        highlight_zero_cols={2, 3, 4},
        highlight_zero_rows={0, 1, 2, 3},
    )

    pd = data["matrices"]["paradigm_x_domain"]
    pd_mat = np.array(pd["counts"], dtype=int)
    pd_st = pd["independence_test"]
    _draw_heatmap(
        ax_pd,
        pd_mat,
        row_labels=p_short,
        col_labels=d_short,
        title="(c) UQ Paradigm × Clinical Anatomy / Modality Domain",
        subtitle=(
            rf"$\chi^2({pd_st['df']})={pd_st['chi2']:.2f},\; "
            rf"p_{{\mathrm{{perm}}}}={pd_st['p_permutation_mc']:.4f},\; "
            rf"V={pd_st['cramers_v']:.3f}$"
            f"  |  {pd['zero_cells']}/36 ({pd['sparsity_pct']:.1f}%) zero cells"
        ),
        highlight_zero_cols={0, 1, 2},
        highlight_zero_rows={0, 1, 2, 3},
    )

    fig.text(
        0.54,
        -0.015,
        (
            "Dashed red '0' cells mark clinical translation voids across core UQ paradigms (Frequentist, Bayesian,\n"
            "Amortized DL/SBI, Conformal) in body-qMRI/RT domains and clinical validation tiers."
        ),
        ha="left",
        va="top",
        fontsize=6.4,
        style="italic",
        color="#991B1B",
        linespacing=1.25,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    plt.close(fig)
    print(f"Wrote {OUT_PDF.relative_to(ROOT)} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    make_figure()
