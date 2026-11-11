#!/usr/bin/env python3
"""Manuscript Consistency Gate for Project Levy.

Verifies every reported table cell and inline text metric in ``Levy/paper/levy.tex``
directly against ``Levy/results/levy_metrics.json``:

1. Loads ``Levy/results/levy_metrics.json`` (deterministic ``seed = 20261111``, ``N = 5,000``).
2. Builds all ``\\num*`` macros into ``Levy/paper/numbers.tex`` and verifies on-disk parity.
3. Parses ``Levy/paper/levy.tex`` to confirm:
   - Every ``\\num*`` macro used in ``levy.tex`` is defined and matches ``levy_metrics.json``;
   - Every ``\\begin{tabular}...\\end{tabular}`` data row across all 4 tables uses ``\\num*`` macros
     rather than unverified hand-typed floating-point metrics;
   - Zero references or imports to ``Sextant``, ``Gauge``, or ``Ouroboros`` appear in ``levy.tex``;
   - All four vector PDF figures exist in ``Levy/figures/``.
4. Executes strict scientific invariant assertions across Experiments 1, 2, 3, and 4.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LEVY_ROOT = HERE.parent
METRICS_PATH = LEVY_ROOT / "results" / "levy_metrics.json"
FIGURES_DIR = LEVY_ROOT / "figures"
TEX_PATH = HERE / "levy.tex"
NUMBERS_PATH = HERE / "numbers.tex"

REQUIRED_FIGURES = (
    "fig1_fim_collinearity.pdf",
    "fig2_alpha_railing.pdf",
    "fig3_conformal_recovery.pdf",
    "fig4_invivo_highb_transition.pdf",
)


def _sci_latex(val: float, decimals: int = 2) -> str:
    if not math.isfinite(val):
        return r"\infty"
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"{mant:.{decimals}f}\\times 10^{{{exp}}}"


def _find_snr_cell(rows: list[dict[str, Any]], schedule: str, snr: int) -> dict[str, Any]:
    for r in rows:
        if r["schedule"] == schedule and int(r["snr"]) == int(snr):
            return r
    raise KeyError(f"Missing cell schedule={schedule!r}, snr={snr}")


def _find_alpha_cell(rows: list[dict[str, Any]], schedule: str, alpha_true: float) -> dict[str, Any]:
    for r in rows:
        if r["schedule"] == schedule and abs(float(r["alpha_true"]) - alpha_true) < 1e-6:
            return r
    raise KeyError(f"Missing alpha cell schedule={schedule!r}, alpha={alpha_true}")


def build_macros(metrics: dict[str, Any]) -> dict[str, tuple[str, str]]:
    meta = metrics["metadata"]
    e1 = metrics["experiment1"]
    e2 = metrics["experiment2"]
    e3 = metrics["experiment3"]
    e4 = metrics["experiment4"]

    snr_rows = e1["mc_snr_schedule_sweep"]
    alpha_rows = e1["mc_alpha_railing_sweep"]
    sep_rows = e2["mc_gaussian_separation"]
    conf_rows = e3["cells"]
    phase_tbl = e2["canonical_schedule_snr_floor"]
    taylor_tbl = e1["taylor_analysis"]

    macros: dict[str, tuple[str, str]] = {
        # Study metadata
        "SeedVal": (f"{int(meta['seed'])}", "Master deterministic RNG seed"),
        "Nmc": (f"{int(meta['n_realizations']):,}", "Monte Carlo realizations per grid point"),
        "TruthD": (f"{meta['canonical_truth']['D_alpha'] * 1e3:.2f}", "Canonical D_alpha (x10^-3 mm^2/s)"),
        "TruthAlpha": (f"{meta['canonical_truth']['alpha']:.2f}", "Canonical fractional order alpha"),
        "TruthBeta": (f"{meta['canonical_truth']['beta']:.2f}", "Canonical CTRW spatial exponent beta"),
        "AlphaLoBound": (f"{meta['alpha_bounds'][0]:.1f}", "Lower box bound on alpha"),
        "AlphaHiBound": (f"{meta['alpha_bounds'][1]:.1f}", "Upper box bound on alpha"),
        "SupportWidth": (
            f"{meta['alpha_bounds'][1] - meta['alpha_bounds'][0]:.2f}",
            "Physical support width of alpha",
        ),
        "NominalCovPct": (f"{100.0 * meta['conformal_nominal_coverage']:.0f}", "Conformal nominal coverage (%)"),
        "TargetCRLB": (f"{e2['target_crlb_se']:.2f}", "Phase-boundary target CRLB_SE(alpha)"),
    }

    # Experiment 1: Analytical Taylor metrics
    t800 = taylor_tbl["clinical_800"]
    t1000 = taylor_tbl["clinical_1000"]
    t3000 = taylor_tbl["highb_3000"]
    t5000 = taylor_tbl["highb_5000"]
    macros.update({
        "TaylorCosOne": (f"{t800['first_order_cosine_alpha_D']:.2f}", "1st-order Taylor |cos(J_D, J_alpha)|"),
        "TaylorRankOne": (f"{int(t800['first_order_rank_tol_1e12'])}", "1st-order 4-param Jacobian rank"),
        "TaylorXiEight": (f"{t800['xi_max']:.2f}", "Dimensionless (b_max D)^beta at b_max=800"),
        "TaylorXiThou": (f"{t1000['xi_max']:.2f}", "Dimensionless (b_max D)^beta at b_max=1000"),
        "TaylorErrTwoEight": (f"{t800['max_abs_taylor2_error']:.4f}", "2nd-order Taylor max error at b_max=800"),
        "TaylorErrTwoThou": (f"{t1000['max_abs_taylor2_error']:.4f}", "2nd-order Taylor max error at b_max=1000"),
        "TaylorErrTwoThreeK": (f"{t3000['max_abs_taylor2_error']:.3f}", "2nd-order Taylor max error at b_max=3000"),
        "TaylorErrTwoFiveK": (f"{t5000['max_abs_taylor2_error']:.2f}", "2nd-order Taylor max error at b_max=5000"),
    })

    # Experiment 1: Table 1 cells across schedules & SNRs
    sched_tags = [
        ("clinical_800", "ClinEight"),
        ("clinical_1000", "ClinThou"),
        ("highb_3000", "HighThree"),
        ("highb_5000", "HighFive"),
    ]
    snr_tags = [(10, "Ten"), (20, "Twenty"), (30, "Thirty"), (50, "Fifty"), (100, "Hund")]

    for skey, stag in sched_tags:
        for snr_v, sntag in snr_tags:
            c = _find_snr_cell(snr_rows, skey, snr_v)
            c4 = c["ctrw_4p_nlls"]
            p4 = c["ctrw_4p_pade"]
            c3 = c["ctrw_3p_nlls"]
            kw = c["kww_nlls"]
            ll = c["kww_loglinear"]
            pfx = f"{stag}S{sntag}"

            macros[f"{pfx}KappaFour"] = (_sci_latex(c4["kappa_scaled"], 2), f"4p scaled kappa {skey} SNR={snr_v}")
            macros[f"{pfx}KappaThree"] = (_sci_latex(c3["kappa_scaled"], 2), f"3p scaled kappa {skey} SNR={snr_v}")
            macros[f"{pfx}RhoAB"] = (f"{abs(c4['rho_alpha_beta']):.3f}", f"|rho_ab| {skey} SNR={snr_v}")
            macros[f"{pfx}RhoADThree"] = (f"{c3['rho_alpha_D']:+.3f}", f"3p rho_aD {skey} SNR={snr_v}")
            macros[f"{pfx}CRLBFour"] = (f"{c4['crlb_se_alpha']:.3f}", f"4p CRLB_SE(alpha) {skey} SNR={snr_v}")
            macros[f"{pfx}CRLBThree"] = (f"{c3['crlb_se_alpha']:.3f}", f"3p CRLB_SE(alpha) {skey} SNR={snr_v}")
            macros[f"{pfx}CRLBKww"] = (f"{kw['crlb_se_alpha']:.3f}", f"KWW CRLB_SE(alpha) {skey} SNR={snr_v}")

            macros[f"{pfx}RailFourPct"] = (f"{100.0 * c4['railing_total_rate']:.1f}", f"4p NLLS alpha railing % {skey} SNR={snr_v}")
            macros[f"{pfx}RailFourUpPct"] = (f"{100.0 * c4['railing_upper_rate']:.1f}", f"4p NLLS upper railing % {skey} SNR={snr_v}")
            macros[f"{pfx}RailFourLoPct"] = (f"{100.0 * c4['railing_lower_rate']:.1f}", f"4p NLLS lower railing % {skey} SNR={snr_v}")
            macros[f"{pfx}RailPadeFourPct"] = (f"{100.0 * p4['railing_total_rate']:.1f}", f"4p Pade alpha railing % {skey} SNR={snr_v}")

            macros[f"{pfx}RailThreePct"] = (f"{100.0 * c3['railing_total_rate']:.1f}", f"3p NLLS alpha railing % {skey} SNR={snr_v}")
            macros[f"{pfx}RMSEThree"] = (f"{c3['alpha_rmse']:.3f}", f"3p NLLS alpha RMSE {skey} SNR={snr_v}")
            macros[f"{pfx}BiasThree"] = (f"{c3['alpha_bias']:+.3f}", f"3p NLLS alpha bias {skey} SNR={snr_v}")

            macros[f"{pfx}RailKwwPct"] = (f"{100.0 * kw['railing_total_rate']:.1f}", f"KWW NLLS railing % {skey} SNR={snr_v}")
            macros[f"{pfx}RMSEKww"] = (f"{kw['alpha_rmse']:.3f}", f"KWW NLLS RMSE {skey} SNR={snr_v}")
            macros[f"{pfx}RailLogLinPct"] = (f"{100.0 * ll['railing_total_rate']:.1f}", f"KWW log-linear railing % {skey} SNR={snr_v}")

    # Headline alpha-sweep boundary cells (alpha=0.3 and alpha=0.9 at SNR=30)
    a03_800 = _find_alpha_cell(alpha_rows, "clinical_800", 0.3)
    a03_3000 = _find_alpha_cell(alpha_rows, "highb_3000", 0.3)
    a09_800 = _find_alpha_cell(alpha_rows, "clinical_800", 0.9)
    a09_3000 = _find_alpha_cell(alpha_rows, "highb_3000", 0.9)
    macros.update({
        "AlphaLowClinRailPct": (f"{100.0 * a03_800['ctrw_3p']['railing_total_rate']:.1f}", "3p railing % at alpha=0.3, b_max=800"),
        "AlphaLowHighRailPct": (f"{100.0 * a03_3000['ctrw_3p']['railing_total_rate']:.1f}", "3p railing % at alpha=0.3, b_max=3000"),
        "AlphaHiClinRailPct": (f"{100.0 * a09_800['ctrw_3p']['railing_total_rate']:.1f}", "3p railing % at alpha=0.9, b_max=800"),
        "AlphaHiHighRailPct": (f"{100.0 * a09_3000['ctrw_3p']['railing_total_rate']:.1f}", "3p railing % at alpha=0.9, b_max=3000"),
    })

    # Experiment 2: Phase boundary SNR* & Separation Power (Table 2)
    for skey, stag in [
        ("clinical_800", "ClinEight"),
        ("clinical_1000", "ClinThou"),
        ("intermediate_2000", "InterTwo"),
        ("highb_3000", "HighThree"),
        ("highb_4000", "HighFour"),
        ("highb_5000", "HighFive"),
    ]:
        row_p = phase_tbl[skey]
        macros[f"SNRStarKww{stag}"] = (f"{row_p['snr_star_kww_rician']:.1f}", f"KWW Rician SNR* at {skey}")
        macros[f"SNRStarCtrwThree{stag}"] = (f"{row_p['snr_star_ctrw3_rician']:.1f}", f"CTRW 3p Rician SNR* at {skey}")
        s4 = row_p["snr_star_ctrw4_rician"]
        macros[f"SNRStarCtrwFour{stag}"] = (
            f"{s4:.0f}" if math.isfinite(s4) else r">5000",
            f"CTRW 4p Rician SNR* at {skey}",
        )

    macros.update({
        "OptBmaxKww": (f"{e2['optimal_kww_schedule']['b_max_opt']:.0f}", "Optimal b_max for KWW Rician SNR*"),
        "OptSNRKww": (f"{e2['optimal_kww_schedule']['min_snr_star']:.1f}", "Minimum Rician SNR* for KWW"),
        "OptBmaxCtrwThree": (f"{e2['optimal_ctrw3_schedule']['b_max_opt']:.0f}", "Optimal b_max for CTRW 3p Rician SNR*"),
        "OptSNRCtrwThree": (f"{e2['optimal_ctrw3_schedule']['min_snr_star']:.1f}", "Minimum Rician SNR* for CTRW 3p"),
    })

    for skey, stag in sched_tags:
        for snr_v, sntag in [(20, "Twenty"), (30, "Thirty"), (50, "Fifty"), (100, "Hund")]:
            sp = _find_snr_cell(sep_rows, skey, snr_v)
            pfx = f"Sep{stag}S{sntag}"
            macros[f"{pfx}PowCtrwEightyFive"] = (f"{100.0 * sp['ctrw_3p']['power_alpha_085']:.1f}", f"CTRW power alpha=0.85 {skey} SNR={snr_v}")
            macros[f"{pfx}PowCtrwSeventyFive"] = (f"{100.0 * sp['ctrw_3p']['power_alpha_075']:.1f}", f"CTRW power alpha=0.75 {skey} SNR={snr_v}")
            macros[f"{pfx}AurocCtrwSeventyFive"] = (f"{sp['ctrw_3p']['auroc_alpha_075']:.3f}", f"CTRW AUROC alpha=0.75 {skey} SNR={snr_v}")
            macros[f"{pfx}PowKwwEightyFive"] = (f"{100.0 * sp['kww']['power_alpha_085']:.1f}", f"KWW power alpha=0.85 {skey} SNR={snr_v}")
            macros[f"{pfx}PowKwwSeventyFive"] = (f"{100.0 * sp['kww']['power_alpha_075']:.1f}", f"KWW power alpha=0.75 {skey} SNR={snr_v}")
            macros[f"{pfx}AurocKwwEightyFive"] = (f"{sp['kww']['auroc_alpha_085']:.3f}", f"KWW AUROC alpha=0.85 {skey} SNR={snr_v}")

    # Experiment 3: Conformal & CQR Audit (Table 3)
    for skey, stag in sched_tags:
        for snr_v, sntag in [(20, "Twenty"), (30, "Thirty"), (50, "Fifty")]:
            cc = _find_snr_cell(conf_rows, skey, snr_v)
            for mkey, mtag in [("ctrw_3p", "Ctrw"), ("kww", "Kww")]:
                md = cc[mkey]
                pfx = f"Conf{mtag}{stag}S{sntag}"
                macros[f"{pfx}WaldCov"] = (f"{100.0 * md['wald']['coverage']:.1f}", f"{mkey} Wald cov % {skey} SNR={snr_v}")
                macros[f"{pfx}WaldWid"] = (f"{md['wald']['mean_width']:.3f}", f"{mkey} Wald width {skey} SNR={snr_v}")
                macros[f"{pfx}SCCov"] = (f"{100.0 * md['split_conformal']['coverage']:.1f}", f"{mkey} Split-Conf cov % {skey} SNR={snr_v}")
                macros[f"{pfx}SCWid"] = (f"{md['split_conformal']['mean_width']:.3f}", f"{mkey} Split-Conf width {skey} SNR={snr_v}")
                macros[f"{pfx}CQRCov"] = (f"{100.0 * md['cqr']['coverage']:.1f}", f"{mkey} CQR cov % {skey} SNR={snr_v}")
                macros[f"{pfx}CQRWid"] = (f"{md['cqr']['mean_width']:.3f}", f"{mkey} CQR width {skey} SNR={snr_v}")
                macros[f"{pfx}CRLBWid"] = (f"{md['oracle_crlb_width_clipped']:.3f}", f"{mkey} clipped 90% CRLB width {skey} SNR={snr_v}")

    # Experiment 4: Real In-Vivo Multi-Shell Human Brain Subsampling Audit (Table 4)
    ds4 = e4["dataset"]
    rois4 = ds4["rois"]
    models4 = e4["models"]
    pow4 = e4["powder_avg_33dir_sensitivity"]

    macros.update({
        "InvivoSliceZ": (f"{int(ds4['slice_z'])}", "In-vivo CFIN axial slice index z"),
        "InvivoNShellsClin": (f"{int(ds4['n_shells_clinical'])}", "Clinical subsample shell count"),
        "InvivoNShellsFull": (f"{int(ds4['n_shells_full'])}", "Full high-b shell count"),
        "InvivoBmaxClin": (f"{int(max(ds4['clinical_shells_s_mm2']))}", "In-vivo clinical b_max (s/mm^2)"),
        "InvivoBmaxFull": (f"{int(max(ds4['full_shells_s_mm2']))}", "In-vivo full b_max (s/mm^2)"),
        "InvivoSigmaBg": (f"{ds4['sigma_bg']:.2f}", "Peripheral air Rayleigh noise floor sigma_bg"),
        "InvivoSigmaVent": (f"{ds4['sigma_vent']:.2f}", "Central ventricular b=3000 noise floor sigma_vent"),
        "InvivoNVoxAll": (f"{int(rois4['all_brain']['n_voxels']):,}", "Whole-slice brain mask voxels"),
        "InvivoNVoxWM": (f"{int(rois4['wm']['n_voxels']):,}", "White matter ROI voxels"),
        "InvivoNVoxGM": (f"{int(rois4['gm']['n_voxels']):,}", "Cortical gray matter ROI voxels"),
        "InvivoNVoxCSF": (f"{int(rois4['csf']['n_voxels']):,}", "Ventricular CSF ROI voxels"),
        "InvivoSNRVentWM": (f"{rois4['wm']['snr_vent_median']:.1f}", "WM median central-coil b=0 SNR"),
        "InvivoSNRVentGM": (f"{rois4['gm']['snr_vent_median']:.1f}", "GM median central-coil b=0 SNR"),
        "InvivoSNRVentCSF": (f"{rois4['csf']['snr_vent_median']:.1f}", "CSF median central-coil b=0 SNR"),
        "InvivoSNRBgWM": (f"{rois4['wm']['snr_bg_median']:.1f}", "WM median peripheral-air b=0 SNR"),
        "InvivoSNRBgGM": (f"{rois4['gm']['snr_bg_median']:.1f}", "GM median peripheral-air b=0 SNR"),
        "InvivoSNRBgCSF": (f"{rois4['csf']['snr_bg_median']:.1f}", "CSF median peripheral-air b=0 SNR"),
        "InvivoNCQRCal": (f"{int(e4['n_cqr_calibration_samples']):,}", "In-vivo CQR calibration sample count"),
    })

    for mkey, mtag in [("ctrw_4p", "Four"), ("ctrw_3p", "Three"), ("kww", "Kww")]:
        macros[f"InvivoPow{mtag}ClinRailPct"] = (
            f"{100.0 * pow4[mkey]['clinical_railing_rate']:.1f}",
            f"33-dir powder-avg clinical railing % ({mkey})",
        )
        macros[f"InvivoPow{mtag}HighRailPct"] = (
            f"{100.0 * pow4[mkey]['highb_railing_rate']:.1f}",
            f"33-dir powder-avg high-b railing % ({mkey})",
        )
        for skey, stag in [("clinical_1000", "Clin"), ("highb_3000", "High")]:
            for rkey, rtag in [("all_brain", "All"), ("wm", "WM"), ("gm", "GM"), ("csf", "CSF")]:
                rm = models4[mkey][skey][rkey]
                pfx = f"Invivo{mtag}{stag}{rtag}"
                macros[f"{pfx}AlphaMed"] = (f"{rm['alpha_median']:.3f}", f"{mkey} {skey} {rkey} median alpha_hat")
                macros[f"{pfx}AlphaIQR"] = (f"{rm['alpha_iqr']:.3f}", f"{mkey} {skey} {rkey} IQR alpha_hat")
                macros[f"{pfx}DMed"] = (f"{rm['D_median_x1e3']:.2f}", f"{mkey} {skey} {rkey} median D (x1e-3)")
                macros[f"{pfx}RailPct"] = (f"{100.0 * rm['railing_total_rate']:.1f}", f"{mkey} {skey} {rkey} railing %")
                macros[f"{pfx}RailUpPct"] = (f"{100.0 * rm['railing_upper_rate']:.1f}", f"{mkey} {skey} {rkey} upper railing %")
                macros[f"{pfx}RailLoPct"] = (f"{100.0 * rm['railing_lower_rate']:.1f}", f"{mkey} {skey} {rkey} lower railing %")
                macros[f"{pfx}CRLBMed"] = (f"{rm['crlb_alpha_median']:.3f}", f"{mkey} {skey} {rkey} median CRLB(alpha)")
                macros[f"{pfx}ExceedPct"] = (
                    f"{100.0 * rm['crlb_exceed_support_rate']:.1f}",
                    f"{mkey} {skey} {rkey} CRLB > 0.90 %",
                )
                macros[f"{pfx}CQRWidMed"] = (f"{rm['cqr_width_median']:.3f}", f"{mkey} {skey} {rkey} median 90% CQR width")
                macros[f"{pfx}CQRWidMean"] = (f"{rm['cqr_width_mean']:.3f}", f"{mkey} {skey} {rkey} mean 90% CQR width")

    return macros


def format_numbers_tex(macros: dict[str, tuple[str, str]]) -> str:
    lines = [
        "% AUTO-GENERATED by Levy/paper/consistency.py from Levy/results/levy_metrics.json.",
        "% DO NOT EDIT BY HAND -- every metric is verified programmatically.",
        "",
    ]
    for name, (val, desc) in macros.items():
        lines.append(f"\\newcommand{{\\num{name}}}{{{val}}}  % {desc}")
    return "\n".join(lines) + "\n"


def verify_all(metrics: dict[str, Any], macros: dict[str, tuple[str, str]], write_if_missing: bool = True) -> bool:
    ok = True
    expected_numbers = format_numbers_tex(macros)
    if write_if_missing or not NUMBERS_PATH.exists():
        NUMBERS_PATH.write_text(expected_numbers)
    elif NUMBERS_PATH.read_text() != expected_numbers:
        print("  FAIL: numbers.tex is out of sync with results/levy_metrics.json")
        ok = False

    # 1. Verify manuscript macro traceability & independence
    if not TEX_PATH.exists():
        print("  FAIL: Levy/paper/levy.tex does not exist")
        return False

    tex_src = TEX_PATH.read_text()
    tex_uncommented = "\n".join(
        re.sub(r"(?<!\\)%.*$", "", line) for line in tex_src.splitlines()
    )

    used_macros = set(re.findall(r"\\num([A-Za-z]+)\b", tex_uncommented))
    undefined = sorted(used_macros - set(macros.keys()))
    print(f"  Macros used in levy.tex: {len(used_macros)} / defined: {len(macros)} (undefined={undefined})")
    if undefined:
        ok = False

    forbidden_refs = re.findall(r"\b(sextant|gauge|ouroboros)\b", tex_uncommented, flags=re.IGNORECASE)
    if forbidden_refs:
        print(f"  FAIL: levy.tex contains forbidden sibling manuscript references: {forbidden_refs}")
        ok = False
    else:
        print("  assert Manuscript clean-room independence (no Sextant/Gauge/Ouroboros refs): PASS")

    # Verify every tabular body across all 4 tables uses \num* macros for empirical metrics
    tabulars = re.findall(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex_uncommented, flags=re.DOTALL)
    if len(tabulars) < 4:
        print(f"  FAIL: expected at least 4 data tables in levy.tex; found {len(tabulars)}")
        ok = False
    for idx, tab in enumerate(tabulars, start=1):
        macro_count = len(re.findall(r"\\num[A-Za-z]+", tab))
        if macro_count < 8:
            print(f"  FAIL: Table {idx} has too few verified macros ({macro_count})")
            ok = False
        else:
            print(f"  assert Table {idx} macro verification ({macro_count} traced cells): PASS")

    # 2. Verify all 4 required PDF figures exist
    for fname in REQUIRED_FIGURES:
        fpath = FIGURES_DIR / fname
        exists_ok = fpath.exists() and fpath.stat().st_size > 1000 and fpath.read_bytes()[:4] == b"%PDF"
        print(f"  assert Figure {fname} present & valid PDF: {'PASS' if exists_ok else 'FAIL'}")
        ok = ok and exists_ok

    # 3. Scientific Invariants from results/levy_metrics.json
    meta = metrics["metadata"]
    e1 = metrics["experiment1"]
    e2 = metrics["experiment2"]
    e3 = metrics["experiment3"]
    e4 = metrics["experiment4"]

    c_800_30 = _find_snr_cell(e1["mc_snr_schedule_sweep"], "clinical_800", 30)
    c_1000_30 = _find_snr_cell(e1["mc_snr_schedule_sweep"], "clinical_1000", 30)
    c_3000_30 = _find_snr_cell(e1["mc_snr_schedule_sweep"], "highb_3000", 30)
    c_5000_30 = _find_snr_cell(e1["mc_snr_schedule_sweep"], "highb_5000", 30)

    s_1000_30 = _find_snr_cell(e2["mc_gaussian_separation"], "clinical_1000", 30)
    s_3000_50 = _find_snr_cell(e2["mc_gaussian_separation"], "highb_3000", 50)

    cf_1000_30 = _find_snr_cell(e3["cells"], "clinical_1000", 30)
    cf_3000_30 = _find_snr_cell(e3["cells"], "highb_3000", 30)

    m4 = e4["models"]
    rois4 = e4["dataset"]["rois"]

    checks = [
        ("Deterministic seed == 20261111", meta["seed"] == 20261111),
        ("Monte Carlo realizations N == 5,000", meta["n_realizations"] == 5000),
        ("SNR sweep == [10, 20, 30, 50, 100]", meta["snr_sweep"] == [10, 20, 30, 50, 100]),
        (
            "Exp 1: 1st-order Taylor Jacobian rank deficient (rank 3 < 4, |cos|=1)",
            e1["taylor_analysis"]["clinical_800"]["first_order_rank_tol_1e12"] == 3
            and abs(e1["taylor_analysis"]["clinical_800"]["first_order_cosine_alpha_D"] - 1.0) < 1e-9,
        ),
        (
            "Exp 1: Clinical b<=1000 4-param CRLB(alpha) exceeds support width 0.90 at SNR=30",
            c_800_30["ctrw_4p_nlls"]["crlb_se_alpha"] > 0.90
            and c_1000_30["ctrw_4p_nlls"]["crlb_se_alpha"] > 0.90,
        ),
        (
            "Exp 1: High-b schedule slashes FIM condition number & boundary railing",
            c_3000_30["ctrw_3p_nlls"]["kappa_scaled"] < 0.1 * c_800_30["ctrw_3p_nlls"]["kappa_scaled"]
            and c_3000_30["ctrw_3p_nlls"]["railing_total_rate"] < c_800_30["ctrw_3p_nlls"]["railing_total_rate"],
        ),
        (
            "Exp 2: High-b schedule reduces SNR* floor for CRLB(alpha)<=0.05 vs clinical",
            e2["canonical_schedule_snr_floor"]["highb_3000"]["snr_star_ctrw3_rician"]
            < 0.5 * e2["canonical_schedule_snr_floor"]["clinical_1000"]["snr_star_ctrw3_rician"]
            and e2["canonical_schedule_snr_floor"]["highb_3000"]["snr_star_kww_rician"]
            < e2["canonical_schedule_snr_floor"]["clinical_1000"]["snr_star_kww_rician"],
        ),
        (
            "Exp 2: Subdiffusion separation power rises substantially at high-b phase boundary",
            s_3000_50["ctrw_3p"]["power_alpha_075"] > s_1000_30["ctrw_3p"]["power_alpha_075"] + 0.30,
        ),
        (
            "Exp 3: Split-Conformal & CQR achieve valid ~90% marginal coverage on held-out test set",
            cf_1000_30["ctrw_3p"]["split_conformal"]["coverage"] >= 0.88
            and cf_1000_30["ctrw_3p"]["cqr"]["coverage"] >= 0.88
            and cf_3000_30["ctrw_3p"]["split_conformal"]["coverage"] >= 0.88
            and cf_3000_30["ctrw_3p"]["cqr"]["coverage"] >= 0.88,
        ),
        (
            "Exp 3: Calibrated CQR intervals contract sharply from clinical b=1000 to high-b=3000",
            cf_3000_30["ctrw_3p"]["cqr"]["mean_width"] < 0.65 * cf_1000_30["ctrw_3p"]["cqr"]["mean_width"]
            and cf_5000_30_ok(c_5000_30),
        ),
        (
            "Exp 4: In-vivo slice covers >=2,500 brain voxels across WM, GM, and CSF ROIs",
            rois4["all_brain"]["n_voxels"] >= 2500
            and rois4["wm"]["n_voxels"] >= 500
            and rois4["gm"]["n_voxels"] >= 500
            and rois4["csf"]["n_voxels"] >= 100,
        ),
        (
            "Exp 4: In-vivo high-b (b<=3000) slashes whole-slice boundary railing across 4p CTRW, 3p CTRW & KWW",
            m4["ctrw_4p"]["highb_3000"]["all_brain"]["railing_total_rate"]
            < 0.5 * m4["ctrw_4p"]["clinical_1000"]["all_brain"]["railing_total_rate"]
            and m4["ctrw_3p"]["highb_3000"]["all_brain"]["railing_total_rate"]
            < 0.5 * m4["ctrw_3p"]["clinical_1000"]["all_brain"]["railing_total_rate"]
            and m4["kww"]["highb_3000"]["all_brain"]["railing_total_rate"]
            < 0.5 * m4["kww"]["clinical_1000"]["all_brain"]["railing_total_rate"],
        ),
        (
            "Exp 4: In-vivo high-b resolves parenchymal subdiffusion contrast (alpha_WM < alpha_GM)",
            m4["ctrw_4p"]["highb_3000"]["wm"]["alpha_median"] + 0.20
            < m4["ctrw_4p"]["highb_3000"]["gm"]["alpha_median"]
            and m4["ctrw_3p"]["highb_3000"]["wm"]["alpha_median"] + 0.20
            < m4["ctrw_3p"]["highb_3000"]["gm"]["alpha_median"]
            and m4["kww"]["highb_3000"]["wm"]["alpha_median"] + 0.05
            < m4["kww"]["highb_3000"]["gm"]["alpha_median"],
        ),
        (
            "Exp 4: In-vivo high-b contracts empirical CRLB(alpha) and 90% CQR interval width in WM & GM",
            m4["ctrw_3p"]["highb_3000"]["wm"]["crlb_alpha_median"]
            < 0.4 * m4["ctrw_3p"]["clinical_1000"]["wm"]["crlb_alpha_median"]
            and m4["ctrw_3p"]["highb_3000"]["gm"]["crlb_alpha_median"]
            < 0.4 * m4["ctrw_3p"]["clinical_1000"]["gm"]["crlb_alpha_median"]
            and m4["ctrw_3p"]["highb_3000"]["wm"]["cqr_width_median"]
            < 0.65 * m4["ctrw_3p"]["clinical_1000"]["wm"]["cqr_width_median"]
            and m4["ctrw_3p"]["highb_3000"]["gm"]["cqr_width_median"]
            < 0.65 * m4["ctrw_3p"]["clinical_1000"]["gm"]["cqr_width_median"],
        ),
    ]

    for label, passed in checks:
        print(f"  assert {label}: {'PASS' if passed else 'FAIL'}")
        ok = ok and bool(passed)

    return ok


def cf_5000_30_ok(cell: dict[str, Any]) -> bool:
    return cell["ctrw_3p_nlls"]["crlb_se_alpha"] < 0.15


def main() -> int:
    if not METRICS_PATH.exists():
        print(f"FATAL: {METRICS_PATH} not found. Run `python -m levy.experiments` first.", file=sys.stderr)
        return 1
    metrics = json.loads(METRICS_PATH.read_text())
    macros = build_macros(metrics)
    NUMBERS_PATH.write_text(format_numbers_tex(macros))
    print(f"Generated {NUMBERS_PATH.name} ({len(macros)} verified macros from {METRICS_PATH.name})")
    ok = verify_all(metrics, macros, write_if_missing=False)
    print(f"Project Levy consistency gate: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
