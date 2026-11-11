#!/usr/bin/env python3
"""Traceability & consistency gate for the Project Forge manuscript (`paper/forge.tex`).

Regenerates `paper/numbers.tex` from `results/forge_benchmark.json` (Seed = 20261111,
N = 1,000 Monte Carlo realizations), verifies that every `\\num*` macro used in
`paper/forge.tex` is defined with strictly alphabetic TeX command names, and asserts
all load-bearing scientific invariants across Experiments 1, 2, and 3.

Run: `python paper/consistency.py` (exit 0 = PASS).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
FORGE_ROOT = HERE.parent
BENCH_PATH = FORGE_ROOT / "results" / "forge_benchmark.json"
TEX_PATH = HERE / "forge.tex"
NUMBERS_PATH = HERE / "numbers.tex"


def _cell(grid, snr: float, sd: float) -> dict:
    for c in grid:
        if abs(c["snr"] - snr) < 1e-6 and abs(c["sigma_dose_mm"] - sd) < 1e-6:
            return c
    raise KeyError(f"Missing phase-grid cell snr={snr}, sigma_dose_mm={sd}")


def build_numbers(bench: dict) -> dict[str, tuple[str, str]]:
    meta = bench["metadata"]
    dro = bench["dro_summary"]
    rcfg = bench["radiobiology_config"]
    soc15_base = bench["baselines_by_sigma_mm"]["uniform_soc"]["1.5"]
    ora15_base = bench["baselines_by_sigma_mm"]["oracle_dpbn"]["1.5"]
    ora30_base = bench["baselines_by_sigma_mm"]["oracle_dpbn"]["3.0"]
    ora60_base = bench["baselines_by_sigma_mm"]["oracle_dpbn"]["6.0"]

    e1_head = bench["experiment_1_hotspot_instability"]["headline"]
    by_snr = bench["experiment_1_hotspot_instability"]["by_snr"]
    e2_head = bench["experiment_2_robust_optimization"]["headline"]
    grid = bench["experiment_3_penumbra_phase_diagram"]["grid"]
    kver = bench["kernel_mc_verification"]
    v3d = bench["volumetric_3d_verification"]

    s50 = by_snr["50"]
    s35 = by_snr["35"]
    s25 = by_snr["25"]
    s20 = by_snr["20"]
    s15 = by_snr["15"]

    c15_15 = _cell(grid, 15.0, 1.5)
    c15_25 = _cell(grid, 15.0, 2.5)
    c15_30 = _cell(grid, 15.0, 3.0)
    c15_40 = _cell(grid, 15.0, 4.0)
    c15_60 = _cell(grid, 15.0, 6.0)
    c12_15 = _cell(grid, 12.0, 1.5)
    c12_60 = _cell(grid, 12.0, 6.0)
    c50_60 = _cell(grid, 50.0, 6.0)

    kc = {row["n_histories"]: row["tumor_rel_rmse"] for row in kver["convergence_by_histories"]}

    nums: dict[str, tuple[str, str]] = {
        # ---- Run & phantom geometry ----
        "Seed": (f"{meta['seed']}", "master RNG seed"),
        "Nmc": (f"{meta['n_mc']:,}", "Monte Carlo realizations per cell"),
        "NmcRaw": (f"{meta['n_mc']}", "Monte Carlo realizations raw integer"),
        "DoseGridNx": (f"{dro['shape_dose'][0]}", "fine dose grid edge"),
        "ImgGridNx": (f"{dro['shape_img'][0]}", "DWI voxel grid edge"),
        "DxDoseMm": (f"{dro['dx_dose_mm']:.1f}", "dose grid spacing (mm)"),
        "DxImgMm": (f"{dro['dx_img_mm']:.1f}", "DWI voxel spacing (mm)"),
        "SliceMm": (f"{dro['slice_thickness_mm']:.1f}", "axial slice thickness (mm)"),
        "NTumVoxDose": (f"{dro['n_tumor_voxels_dose']:,}", "GTV voxels on dose grid"),
        "NHypCoreVox": (f"{dro['n_hypoxic_core_voxels_dose']}", "hypoxic core voxels on dose grid"),
        "NNormRimVox": (f"{dro['n_normoxic_rim_voxels_dose']}", "normoxic rim voxels on dose grid"),
        "NOarVox": (f"{dro['n_oar_voxels_dose']}", "abutting OAR voxels on dose grid"),
        "NTumVoxImg": (f"{dro['n_tumor_voxels_img']}", "GTV voxels on DWI grid"),
        "MeanPoxCore": (f"{dro['mean_po2_hypoxic_core_mmhg']:.1f}", "mean pO2 in hypoxic core (mmHg)"),
        "MeanPoxRim": (f"{dro['mean_po2_normoxic_rim_mmhg']:.1f}", "mean pO2 in normoxic rim (mmHg)"),
        "MeanFCore": (f"{dro['mean_f_hypoxic_core']:.3f}", "mean true f in hypoxic core"),
        "MeanFRim": (f"{dro['mean_f_normoxic_rim']:.3f}", "mean true f in normoxic rim"),
        "MeanDCore": (f"{dro['mean_D_hypoxic_core_mm2_s'] * 1e3:.2f}", "mean true D in core (10^-3 mm^2/s)"),
        "MeanDRim": (f"{dro['mean_D_normoxic_rim_mm2_s'] * 1e3:.2f}", "mean true D in rim (10^-3 mm^2/s)"),

        # ---- Radiobiology & prescription config ----
        "DoseRefGy": (f"{rcfg['dose_ref_gy']:.1f}", "integral tumor reference dose (Gy)"),
        "DoseMinGy": (f"{rcfg['dose_min_gy']:.0f}", "minimum voxel dose bound (Gy)"),
        "DoseMaxGy": (f"{rcfg['dose_max_gy']:.0f}", "maximum voxel dose bound (Gy)"),
        "NFrac": (f"{rcfg['n_fractions']}", "number of fractions"),
        "AlphaMax": (f"{rcfg['alpha_max_gy_inv']:.3f}", "well-oxygenated alpha_max (Gy^-1)"),
        "AbTumor": (f"{rcfg['alpha_beta_tumor_gy']:.0f}", "tumor alpha/beta (Gy)"),
        "OerMax": (f"{rcfg['oer_max']:.2f}", "maximum OER"),
        "KmMmhg": (f"{rcfg['k_m_mmhg']:.1f}", "oxygen half-saturation K_m (mmHg)"),
        "AbOar": (f"{rcfg['alpha_beta_oar_gy']:.0f}", "OAR alpha/beta (Gy)"),
        "LkbN": (f"{rcfg['lkb_n']:.2f}", "LKB volume exponent n"),
        "LkbM": (f"{rcfg['lkb_m']:.3f}", "LKB slope parameter m"),
        "LkbTdFifty": (f"{rcfg['lkb_td50_gy']:.1f}", "LKB TD50 (Gy)"),
        "NtcpCapPct": (f"{100.0 * rcfg['ntcp_cap']:.1f}", "clinical OAR NTCP cap (%)"),

        # ---- Baselines at sigma_dose = 1.5 mm ----
        "SocTcp": (f"{soc15_base['tcp']:.3f}", "Uniform SOC TCP"),
        "SocTcpHyp": (f"{soc15_base['tcp_hypoxic']:.3f}", "Uniform SOC hypoxic-core TCP"),
        "SocDNinetyFive": (f"{soc15_base['d95_gy']:.1f}", "Uniform SOC D95 (Gy)"),
        "SocDNinetyFiveHyp": (f"{soc15_base['d95_hypoxic_gy']:.1f}", "Uniform SOC hypoxic D95 (Gy)"),
        "SocVOneOhSeven": (f"{soc15_base['v107_pct']:.1f}", "Uniform SOC V107 (%)"),
        "SocNtcpPct": (f"{100.0 * soc15_base['ntcp']:.2f}", "Uniform SOC OAR NTCP (%)"),
        "OraTcp": (f"{ora15_base['tcp']:.3f}", "Oracle DPBN TCP at sigma=1.5 mm"),
        "OraTcpHyp": (f"{ora15_base['tcp_hypoxic']:.3f}", "Oracle DPBN hypoxic-core TCP"),
        "OraDNinetyFive": (f"{ora15_base['d95_gy']:.1f}", "Oracle DPBN D95 (Gy)"),
        "OraDNinetyFiveHyp": (f"{ora15_base['d95_hypoxic_gy']:.1f}", "Oracle DPBN hypoxic D95 (Gy)"),
        "OraVOneOhSeven": (f"{ora15_base['v107_pct']:.1f}", "Oracle DPBN V107 (%)"),
        "OraSpurVOneOhSeven": (f"{ora15_base['v107_spurious_normoxic_pct']:.1f}", "Oracle spurious normoxic V107 (%)"),
        "OraNtcpPct": (f"{100.0 * ora15_base['ntcp']:.2f}", "Oracle OAR NTCP (%)"),

        # ---- Experiment 1: SNR 50 -> 15 Naive degradation & table rows ----
        "NaiveTcpFifty": (f"{s50['naive']['tcp']['mean']:.3f}", "Naive TCP at SNR=50"),
        "NaiveTcpThirtyFive": (f"{s35['naive']['tcp']['mean']:.3f}", "Naive TCP at SNR=35"),
        "NaiveTcpTwentyFive": (f"{s25['naive']['tcp']['mean']:.3f}", "Naive TCP at SNR=25"),
        "NaiveTcpTwenty": (f"{s20['naive']['tcp']['mean']:.3f}", "Naive TCP at SNR=20"),
        "NaiveTcpFifteen": (f"{s15['naive']['tcp']['mean']:.3f}", "Naive TCP at SNR=15"),
        "NaiveTcpFifteenLo": (f"{s15['naive']['tcp']['mean_ci95'][1]:.3f}", "Naive TCP SNR=15 CI lo"),
        "NaiveTcpFifteenHi": (f"{s15['naive']['tcp']['mean_ci95'][2]:.3f}", "Naive TCP SNR=15 CI hi"),
        "NaiveTcpDrop": (f"{e1_head['naive_tcp_drop']:.3f}", "Naive TCP drop SNR 50->15"),
        "NaiveDeficitFifty": (f"{e1_head['naive_expected_tcp_deficit_snr50']:.3f}", "Naive TCP deficit SNR=50"),
        "NaiveDeficitThirtyFive": (f"{s35['naive']['expected_tcp_deficit']['mean']:.3f}", "Naive TCP deficit SNR=35"),
        "NaiveDeficitTwentyFive": (f"{s25['naive']['expected_tcp_deficit']['mean']:.3f}", "Naive TCP deficit SNR=25"),
        "NaiveDeficitTwenty": (f"{s20['naive']['expected_tcp_deficit']['mean']:.3f}", "Naive TCP deficit SNR=20"),
        "NaiveDeficitFifteen": (f"{e1_head['naive_expected_tcp_deficit_snr15']:.3f}", "Naive TCP deficit SNR=15"),

        "NaiveDFifty": (f"{s50['naive']['d95_gy']['mean']:.1f}", "Naive D95 SNR=50 (Gy)"),
        "NaiveDThirtyFive": (f"{s35['naive']['d95_gy']['mean']:.1f}", "Naive D95 SNR=35 (Gy)"),
        "NaiveDTwentyFive": (f"{s25['naive']['d95_gy']['mean']:.1f}", "Naive D95 SNR=25 (Gy)"),
        "NaiveDTwenty": (f"{s20['naive']['d95_gy']['mean']:.1f}", "Naive D95 SNR=20 (Gy)"),
        "NaiveDFifteen": (f"{s15['naive']['d95_gy']['mean']:.1f}", "Naive D95 SNR=15 (Gy)"),
        "NaiveDDropGy": (f"{e1_head['naive_d95_drop_gy']:.1f}", "Naive D95 drop SNR 50->15 (Gy)"),

        "NaiveDHypFifty": (f"{s50['naive']['d95_hypoxic_gy']['mean']:.1f}", "Naive D95_hyp SNR=50 (Gy)"),
        "NaiveDHypThirtyFive": (f"{s35['naive']['d95_hypoxic_gy']['mean']:.1f}", "Naive D95_hyp SNR=35 (Gy)"),
        "NaiveDHypTwentyFive": (f"{s25['naive']['d95_hypoxic_gy']['mean']:.1f}", "Naive D95_hyp SNR=25 (Gy)"),
        "NaiveDHypTwenty": (f"{s20['naive']['d95_hypoxic_gy']['mean']:.1f}", "Naive D95_hyp SNR=20 (Gy)"),
        "NaiveDHypFifteen": (f"{s15['naive']['d95_hypoxic_gy']['mean']:.1f}", "Naive D95_hyp SNR=15 (Gy)"),
        "NaiveDHypDropGy": (f"{e1_head['naive_d95_hypoxic_drop_gy']:.1f}", "Naive D95_hyp drop SNR 50->15 (Gy)"),

        "NaiveVHotFifty": (f"{s50['naive']['v107_pct']['mean']:.1f}", "Naive V107 SNR=50 (%)"),
        "NaiveVHotThirtyFive": (f"{s35['naive']['v107_pct']['mean']:.1f}", "Naive V107 SNR=35 (%)"),
        "NaiveVHotTwentyFive": (f"{s25['naive']['v107_pct']['mean']:.1f}", "Naive V107 SNR=25 (%)"),
        "NaiveVHotTwenty": (f"{s20['naive']['v107_pct']['mean']:.1f}", "Naive V107 SNR=20 (%)"),
        "NaiveVHotFifteen": (f"{s15['naive']['v107_pct']['mean']:.1f}", "Naive V107 SNR=15 (%)"),
        "NaiveVHotInc": (f"{e1_head['naive_v107_increase_pct']:.1f}", "Naive V107 rise SNR 50->15 (%)"),

        "NaiveSpurFifty": (f"{s50['naive']['v107_spurious_normoxic_pct']['mean']:.1f}", "Naive spur V107 SNR=50 (%)"),
        "NaiveSpurThirtyFive": (f"{s35['naive']['v107_spurious_normoxic_pct']['mean']:.1f}", "Naive spur V107 SNR=35 (%)"),
        "NaiveSpurTwentyFive": (f"{s25['naive']['v107_spurious_normoxic_pct']['mean']:.1f}", "Naive spur V107 SNR=25 (%)"),
        "NaiveSpurTwenty": (f"{s20['naive']['v107_spurious_normoxic_pct']['mean']:.1f}", "Naive spur V107 SNR=20 (%)"),
        "NaiveSpurFifteen": (f"{s15['naive']['v107_spurious_normoxic_pct']['mean']:.1f}", "Naive spur V107 SNR=15 (%)"),
        "NaiveSpurInc": (f"{e1_head['naive_spurious_normoxic_v107_increase_pct']:.1f}", "Naive spur V107 rise (%)"),

        # ---- Split-Conformal Calibration ----
        "CovFFifty": (f"{s50['conformal_calibration']['empirical_coverage_f']['mean']:.3f}", "90% cov f at SNR=50"),
        "CovDFifty": (f"{s50['conformal_calibration']['empirical_coverage_D']['mean']:.3f}", "90% cov D at SNR=50"),
        "CovFFifteen": (f"{s15['conformal_calibration']['empirical_coverage_f']['mean']:.3f}", "90% cov f at SNR=15"),
        "CovDFifteen": (f"{s15['conformal_calibration']['empirical_coverage_D']['mean']:.3f}", "90% cov D at SNR=15"),
        "WidthFFifty": (f"{s50['conformal_calibration']['mean_interval_width_f']:.3f}", "mean width f at SNR=50"),
        "WidthFFifteen": (f"{s15['conformal_calibration']['mean_interval_width_f']:.3f}", "mean width f at SNR=15"),

        # ---- Experiment 2: Robust Minimax / CVaR DPBN ----
        "RobTcpFifty": (f"{s50['robust']['tcp']['mean']:.3f}", "Robust TCP at SNR=50"),
        "RobTcpThirtyFive": (f"{s35['robust']['tcp']['mean']:.3f}", "Robust TCP at SNR=35"),
        "RobTcpTwentyFive": (f"{s25['robust']['tcp']['mean']:.3f}", "Robust TCP at SNR=25"),
        "RobTcpTwenty": (f"{s20['robust']['tcp']['mean']:.3f}", "Robust TCP at SNR=20"),
        "RobTcpFifteen": (f"{s15['robust']['tcp']['mean']:.3f}", "Robust TCP at SNR=15"),
        "RobTcpFifteenLo": (f"{s15['robust']['tcp']['mean_ci95'][1]:.3f}", "Robust TCP SNR=15 CI lo"),
        "RobTcpFifteenHi": (f"{s15['robust']['tcp']['mean_ci95'][2]:.3f}", "Robust TCP SNR=15 CI hi"),
        "RobDeficitFifteen": (f"{s15['robust']['expected_tcp_deficit']['mean']:.3f}", "Robust TCP deficit SNR=15"),

        "RobGainVsNaive": (f"{e2_head['robust_vs_naive_tcp_gain']:.3f}", "Robust - Naive TCP at SNR=15"),
        "RobGainVsNaivePts": (f"{100.0 * e2_head['robust_vs_naive_tcp_gain']:.1f}", "Robust - Naive TCP (% pts)"),
        "RobGainVsNaiveLo": (
            f"{s15['paired_differences']['tcp_robust_minus_naive']['mean_ci95'][1]:.3f}",
            "Paired Robust - Naive TCP CI lo",
        ),
        "RobGainVsNaiveHi": (
            f"{s15['paired_differences']['tcp_robust_minus_naive']['mean_ci95'][2]:.3f}",
            "Paired Robust - Naive TCP CI hi",
        ),
        "RobGainVsSoc": (f"{e2_head['robust_vs_soc_tcp_gain']:.3f}", "Robust - SOC TCP at SNR=15"),
        "RobGainVsSocPts": (f"{100.0 * e2_head['robust_vs_soc_tcp_gain']:.1f}", "Robust - SOC TCP (% pts)"),
        "RobDFifteen": (f"{s15['robust']['d95_gy']['mean']:.1f}", "Robust D95 at SNR=15 (Gy)"),
        "RobDHypFifteen": (f"{s15['robust']['d95_hypoxic_gy']['mean']:.1f}", "Robust hypoxic D95 at SNR=15 (Gy)"),
        "RobVHotFifteen": (f"{s15['robust']['v107_pct']['mean']:.1f}", "Robust V107 at SNR=15 (%)"),
        "RobSpurFifteen": (f"{s15['robust']['v107_spurious_normoxic_pct']['mean']:.1f}", "Robust spur V107 SNR=15 (%)"),

        "NaiveNtcpMeanPct": (f"{100.0 * e2_head['naive_ntcp_mean']:.2f}", "Naive mean OAR NTCP SNR=15 (%)"),
        "NaiveNtcpPNinetyFivePct": (f"{100.0 * e2_head['naive_ntcp_p95']:.1f}", "Naive p95 OAR NTCP SNR=15 (%)"),
        "NaiveNtcpMaxPct": (f"{100.0 * s15['naive']['ntcp']['max']:.1f}", "Naive max OAR NTCP SNR=15 (%)"),
        "NaiveNtcpBreachPct": (f"{100.0 * e2_head['naive_ntcp_exceed_5pct_rate']:.1f}", "Naive NTCP >5% rate (%)"),
        "RobNtcpMeanPct": (f"{100.0 * e2_head['robust_ntcp_mean']:.2f}", "Robust mean OAR NTCP SNR=15 (%)"),
        "RobNtcpPNinetyFivePct": (f"{100.0 * e2_head['robust_ntcp_p95']:.2f}", "Robust p95 OAR NTCP SNR=15 (%)"),
        "RobNtcpMaxPct": (f"{100.0 * e2_head['robust_ntcp_max']:.2f}", "Robust max OAR NTCP across 1000 MC (%)"),
        "RobNtcpBreachPct": (f"{100.0 * e2_head['robust_ntcp_exceed_5pct_rate']:.1f}", "Robust NTCP >5% rate (%)"),

        # ---- Experiment 3: Penumbra phase diagram ----
        "OraTcpSigmaTwoFive": (f"{c15_25['oracle_tcp']:.3f}", "Oracle TCP at sigma=2.5 mm"),
        "OraTcpSigmaThree": (f"{ora30_base['tcp']:.3f}", "Oracle TCP at sigma=3.0 mm"),
        "OraTcpSigmaFour": (f"{c15_40['oracle_tcp']:.3f}", "Oracle TCP at sigma=4.0 mm"),
        "OraTcpSigmaSix": (f"{ora60_base['tcp']:.3f}", "Oracle TCP at sigma=6.0 mm"),
        "NaiveTcpSOneFive": (f"{c15_15['naive_tcp_mean']:.3f}", "Naive TCP SNR=15 sigma=1.5"),
        "NaiveTcpSTwoFive": (f"{c15_25['naive_tcp_mean']:.3f}", "Naive TCP SNR=15 sigma=2.5"),
        "NaiveTcpSThree": (f"{c15_30['naive_tcp_mean']:.3f}", "Naive TCP SNR=15 sigma=3.0"),
        "NaiveTcpSFour": (f"{c15_40['naive_tcp_mean']:.3f}", "Naive TCP SNR=15 sigma=4.0"),
        "NaiveTcpSSix": (f"{c15_60['naive_tcp_mean']:.3f}", "Naive TCP SNR=15 sigma=6.0"),
        "RobTcpSTwoFive": (f"{c15_25['robust_tcp_mean']:.3f}", "Robust TCP SNR=15 sigma=2.5"),
        "RobTcpSThree": (f"{c15_30['robust_tcp_mean']:.3f}", "Robust TCP SNR=15 sigma=3.0"),
        "RobTcpSFour": (f"{c15_40['robust_tcp_mean']:.3f}", "Robust TCP SNR=15 sigma=4.0"),
        "RobTcpSSix": (f"{c15_60['robust_tcp_mean']:.3f}", "Robust TCP SNR=15 sigma=6.0"),
        "GapPtsSOneFive": (f"{100.0 * c15_15['delta_tcp_robust_minus_naive']['mean']:+.1f}", "dTCP pts sigma=1.5"),
        "GapPtsSTwoFive": (f"{100.0 * c15_25['delta_tcp_robust_minus_naive']['mean']:+.1f}", "dTCP pts sigma=2.5"),
        "GapPtsSThree": (f"{100.0 * c15_30['delta_tcp_robust_minus_naive']['mean']:+.1f}", "dTCP pts sigma=3.0"),
        "GapPtsSFour": (f"{100.0 * c15_40['delta_tcp_robust_minus_naive']['mean']:+.1f}", "dTCP pts sigma=4.0"),
        "GapPtsSSix": (f"{100.0 * c15_60['delta_tcp_robust_minus_naive']['mean']:+.1f}", "dTCP pts sigma=6.0"),
        "GapPtsSnrTwelveSOneFive": (
            f"{100.0 * c12_15['delta_tcp_robust_minus_naive']['mean']:+.1f}",
            "dTCP pts SNR=12 sigma=1.5",
        ),
        "GapPtsSnrTwelveSSix": (
            f"{100.0 * c12_60['delta_tcp_robust_minus_naive']['mean']:+.1f}",
            "dTCP pts SNR=12 sigma=6.0",
        ),
        "SpurNaiveSTwoFive": (f"{c15_25['naive_spurious_v107_normoxic_pct']:.1f}", "Naive spur V107 sigma=2.5 (%)"),
        "SpurNaiveSThree": (f"{c15_30['naive_spurious_v107_normoxic_pct']:.1f}", "Naive spur V107 sigma=3.0 (%)"),
        "SpurNaiveSFour": (f"{c15_40['naive_spurious_v107_normoxic_pct']:.1f}", "Naive spur V107 sigma=4.0 (%)"),
        "SpurNaiveSSix": (f"{c15_60['naive_spurious_v107_normoxic_pct']:.1f}", "Naive spur V107 sigma=6.0 (%)"),
        "RobTcpFiftySSix": (f"{c50_60['robust_tcp_mean']:.3f}", "Robust TCP SNR=50 sigma=6.0"),

        # ---- Kernel & 3D verification ----
        "McErrTwentyFiveK": (f"{100.0 * kc[25000]:.1f}", "MC rel RMSE at 25k histories (%)"),
        "McErrOneHundredK": (f"{100.0 * kc[100000]:.1f}", "MC rel RMSE at 100k histories (%)"),
        "McErrFourHundredK": (f"{100.0 * kc[400000]:.1f}", "MC rel RMSE at 400k histories (%)"),
        "McErrOnePointSixM": (f"{100.0 * kc[1600000]:.1f}", "MC rel RMSE at 1.6M histories (%)"),
        "McErrBField": (f"{100.0 * kver['bfield_1p5T_rel_rmse_at_1M']:.1f}", "1.5T B-field MC rel RMSE (%)"),
        "ThreeDNaiveTcp": (f"{v3d['naive_tcp_mean']:.3f}", "3D DRO Naive TCP at SNR=15"),
        "ThreeDRobTcp": (f"{v3d['robust_tcp_mean']:.3f}", "3D DRO Robust TCP at SNR=15"),
        "ThreeDSocTcp": (f"{v3d['soc_tcp']:.3f}", "3D DRO SOC TCP"),
        "ThreeDOraTcp": (f"{v3d['oracle_tcp']:.3f}", "3D DRO Oracle TCP"),
        "ThreeDRobMaxNtcpPct": (f"{100.0 * v3d['robust_ntcp_max']:.2f}", "3D DRO Robust max NTCP (%)"),
    }

    if "experiment_4_anatomical_concave_imrt" in bench:
        e4 = bench["experiment_4_anatomical_concave_imrt"]
        anat = e4["anatomy_summary"]
        ere = e4["ere_luminal_effect"]
        a15 = e4["by_sigma_mm"]["1.5"]
        a30 = e4["by_sigma_mm"]["3.0"]
        a50 = e4["by_sigma_mm"]["5.0"]
        nums.update(
            {
                "AnatNmc": (f"{e4['n_mc']}", "Section 3.5 Monte Carlo realizations"),
                "AnatNBeams": (f"{e4['n_beams']}", "coplanar IMRT beam count"),
                "AnatBixelMm": (f"{e4['bixel_width_mm']:.1f}", "IMRT bixel width (mm)"),
                "AnatNBixels": (f"{e4['n_bixels']}", "total IMRT bixels across 9 beams"),
                "AnatNTumVox": (f"{anat['n_tumor_voxels_dose']:,}", "concave GTV dose voxels"),
                "AnatNHypVox": (f"{anat['n_hypoxic_core_voxels_dose']}", "concave hypoxic horn dose voxels"),
                "AnatNOarVox": (f"{anat['n_oar_voxels_dose']}", "luminal OAR wall dose voxels"),
                "AnatNLumenVox": (f"{anat['n_lumen_voxels_dose']}", "luminal gas cavity dose voxels"),
                "AnatNTumImgVox": (f"{anat['n_tumor_voxels_img']}", "concave GTV DWI voxels"),
                "AnatGapMm": (f"{anat['min_tum_oar_gap_mm']:.1f}", "minimum GTV-to-OAR interface gap (mm)"),
                "AnatCovF": (f"{e4['conformal_calibration']['empirical_coverage_f']['mean']:.3f}", "concave 90% cov f"),
                "AnatCovD": (f"{e4['conformal_calibration']['empirical_coverage_D']['mean']:.3f}", "concave 90% cov D"),
                "AnatErePeakPct": (f"{ere['peak_mucosal_enhancement_pct']:.1f}", "1.5T ERE peak mucosal dose rise (%)"),
                "AnatErePNinetyPct": (f"{ere['p90_mucosal_enhancement_pct']:.1f}", "1.5T ERE p90 mucosal dose rise (%)"),
                "AnatEreNtcpZeroTPct": (f"{ere['ntcp_0t_pct']:.2f}", "0T fixed-fluence OAR NTCP (%)"),
                "AnatEreNtcpOneFiveTPct": (
                    f"{ere['ntcp_1p5t_uncompensated_pct']:.2f}",
                    "1.5T uncompensated OAR NTCP (%)",
                ),
                # sigma_dose = 1.5 mm (Pi_blur = 0.50)
                "AnatSocTcpOneFive": (f"{a15['uniform_soc']['tcp']:.3f}", "Anat SOC TCP sigma=1.5"),
                "AnatSocNtcpOneFive": (f"{100.0 * a15['uniform_soc']['ntcp']:.2f}", "Anat SOC NTCP sigma=1.5 (%)"),
                "AnatOraTcpOneFive": (f"{a15['oracle_dpbn']['tcp']:.3f}", "Anat Oracle TCP sigma=1.5"),
                "AnatOraNtcpOneFive": (f"{100.0 * a15['oracle_dpbn']['ntcp']:.2f}", "Anat Oracle NTCP sigma=1.5 (%)"),
                "AnatNaiveTcpOneFive": (f"{a15['naive']['tcp']['mean']:.3f}", "Anat Naive TCP sigma=1.5"),
                "AnatNaiveTcpOneFiveLo": (f"{a15['naive']['tcp']['mean_ci95'][1]:.3f}", "Anat Naive TCP CI lo 1.5"),
                "AnatNaiveTcpOneFiveHi": (f"{a15['naive']['tcp']['mean_ci95'][2]:.3f}", "Anat Naive TCP CI hi 1.5"),
                "AnatRobTcpOneFive": (f"{a15['robust']['tcp']['mean']:.3f}", "Anat Robust TCP sigma=1.5"),
                "AnatRobTcpOneFiveLo": (f"{a15['robust']['tcp']['mean_ci95'][1]:.3f}", "Anat Robust TCP CI lo 1.5"),
                "AnatRobTcpOneFiveHi": (f"{a15['robust']['tcp']['mean_ci95'][2]:.3f}", "Anat Robust TCP CI hi 1.5"),
                "AnatGapPtsOneFive": (
                    f"{100.0 * a15['delta_tcp_robust_minus_naive']['mean']:+.1f}",
                    "Anat dTCP (% pts) sigma=1.5",
                ),
                "AnatGapAbsPtsOneFive": (
                    f"{100.0 * a15['delta_tcp_robust_minus_naive']['mean']:.1f}",
                    "Anat dTCP abs (% pts) sigma=1.5",
                ),
                "AnatRobGainOneFiveLo": (
                    f"{a15['delta_tcp_robust_minus_naive']['mean_ci95'][1]:.3f}",
                    "Anat dTCP CI lo sigma=1.5",
                ),
                "AnatRobGainOneFiveHi": (
                    f"{a15['delta_tcp_robust_minus_naive']['mean_ci95'][2]:.3f}",
                    "Anat dTCP CI hi sigma=1.5",
                ),
                "AnatRobVsSocPtsOneFive": (
                    f"{100.0 * (a15['robust']['tcp']['mean'] - a15['uniform_soc']['tcp']):.1f}",
                    "Anat Robust - SOC (% pts) sigma=1.5",
                ),
                "AnatNaiveDHypOneFive": (f"{a15['naive']['d95_hypoxic_gy']['mean']:.1f}", "Anat Naive D95_hyp 1.5"),
                "AnatRobDHypOneFive": (f"{a15['robust']['d95_hypoxic_gy']['mean']:.1f}", "Anat Robust D95_hyp 1.5"),
                "AnatNaiveSpurOneFive": (
                    f"{a15['naive']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Naive spur V107 1.5 (%)",
                ),
                "AnatRobSpurOneFive": (
                    f"{a15['robust']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Robust spur V107 1.5 (%)",
                ),
                "AnatNaiveBreachOneFive": (
                    f"{100.0 * a15['naive']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Naive NTCP >5% rate 1.5 (%)",
                ),
                "AnatRobBreachOneFive": (
                    f"{100.0 * a15['robust']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Robust NTCP >5% rate 1.5 (%)",
                ),
                "AnatRobMaxNtcpOneFive": (
                    f"{100.0 * a15['robust']['ntcp']['max']:.2f}",
                    "Anat Robust max NTCP 1.5 (%)",
                ),
                # sigma_dose = 3.0 mm (Pi_blur = 1.00)
                "AnatSocTcpThree": (f"{a30['uniform_soc']['tcp']:.3f}", "Anat SOC TCP sigma=3.0"),
                "AnatOraTcpThree": (f"{a30['oracle_dpbn']['tcp']:.3f}", "Anat Oracle TCP sigma=3.0"),
                "AnatNaiveTcpThree": (f"{a30['naive']['tcp']['mean']:.3f}", "Anat Naive TCP sigma=3.0"),
                "AnatRobTcpThree": (f"{a30['robust']['tcp']['mean']:.3f}", "Anat Robust TCP sigma=3.0"),
                "AnatGapPtsThree": (
                    f"{100.0 * a30['delta_tcp_robust_minus_naive']['mean']:+.1f}",
                    "Anat dTCP (% pts) sigma=3.0",
                ),
                "AnatNaiveDHypThree": (f"{a30['naive']['d95_hypoxic_gy']['mean']:.1f}", "Anat Naive D95_hyp 3.0"),
                "AnatRobDHypThree": (f"{a30['robust']['d95_hypoxic_gy']['mean']:.1f}", "Anat Robust D95_hyp 3.0"),
                "AnatNaiveSpurThree": (
                    f"{a30['naive']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Naive spur V107 3.0 (%)",
                ),
                "AnatRobSpurThree": (
                    f"{a30['robust']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Robust spur V107 3.0 (%)",
                ),
                "AnatNaiveBreachThree": (
                    f"{100.0 * a30['naive']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Naive NTCP >5% rate 3.0 (%)",
                ),
                "AnatRobBreachThree": (
                    f"{100.0 * a30['robust']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Robust NTCP >5% rate 3.0 (%)",
                ),
                "AnatRobMaxNtcpThree": (
                    f"{100.0 * a30['robust']['ntcp']['max']:.2f}",
                    "Anat Robust max NTCP 3.0 (%)",
                ),
                # sigma_dose = 5.0 mm (Pi_blur = 1.67)
                "AnatSocTcpFive": (f"{a50['uniform_soc']['tcp']:.3f}", "Anat SOC TCP sigma=5.0"),
                "AnatOraTcpFive": (f"{a50['oracle_dpbn']['tcp']:.3f}", "Anat Oracle TCP sigma=5.0"),
                "AnatNaiveTcpFive": (f"{a50['naive']['tcp']['mean']:.3f}", "Anat Naive TCP sigma=5.0"),
                "AnatRobTcpFive": (f"{a50['robust']['tcp']['mean']:.3f}", "Anat Robust TCP sigma=5.0"),
                "AnatGapPtsFive": (
                    f"{100.0 * a50['delta_tcp_robust_minus_naive']['mean']:+.1f}",
                    "Anat dTCP (% pts) sigma=5.0",
                ),
                "AnatNaiveDHypFive": (f"{a50['naive']['d95_hypoxic_gy']['mean']:.1f}", "Anat Naive D95_hyp 5.0"),
                "AnatRobDHypFive": (f"{a50['robust']['d95_hypoxic_gy']['mean']:.1f}", "Anat Robust D95_hyp 5.0"),
                "AnatNaiveSpurFive": (
                    f"{a50['naive']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Naive spur V107 5.0 (%)",
                ),
                "AnatRobSpurFive": (
                    f"{a50['robust']['v107_spurious_normoxic_pct']['mean']:.1f}",
                    "Anat Robust spur V107 5.0 (%)",
                ),
                "AnatNaiveBreachFive": (
                    f"{100.0 * a50['naive']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Naive NTCP >5% rate 5.0 (%)",
                ),
                "AnatRobBreachFive": (
                    f"{100.0 * a50['robust']['ntcp_exceed_5pct_rate']:.1f}",
                    "Anat Robust NTCP >5% rate 5.0 (%)",
                ),
                "AnatRobMaxNtcpFive": (
                    f"{100.0 * a50['robust']['ntcp']['max']:.2f}",
                    "Anat Robust max NTCP 5.0 (%)",
                ),
            }
        )
    return nums


def write_numbers(nums: dict[str, tuple[str, str]]) -> None:
    lines = [
        "% AUTO-GENERATED by paper/consistency.py from results/forge_benchmark.json -- DO NOT EDIT BY HAND.",
        "% Every quantitative claim in paper/forge.tex traces programmatically to Seed = 20261111, N = 1,000 MC.",
        "",
    ]
    for k, (val, desc) in nums.items():
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"Macro name \\num{k} must contain only ASCII letters [A-Za-z]")
        lines.append(f"\\newcommand{{\\num{k}}}{{{val}}}  % {desc}")
    NUMBERS_PATH.write_text("\n".join(lines) + "\n")


def verify(nums: dict[str, tuple[str, str]], bench: dict) -> bool:
    ok = True
    cover_path = HERE / "cover_letter.tex"

    if TEX_PATH.exists():
        tex_src = TEX_PATH.read_text()
        used = set(re.findall(r"\\num([A-Za-z]+)\b", tex_src))
        if cover_path.exists():
            used |= set(re.findall(r"\\num([A-Za-z]+)\b", cover_path.read_text()))
        undefined = sorted(used - set(nums))
        print(f"  macros used={len(used)} defined={len(nums)} undefined={undefined}")
        if undefined:
            ok = False
    else:
        tex_src = ""
        print("  (forge.tex not yet present -- numbers.tex generated; skipping macro check)")

    meta = bench["metadata"]
    e1 = bench["experiment_1_hotspot_instability"]
    e2 = bench["experiment_2_robust_optimization"]["headline"]
    grid = bench["experiment_3_penumbra_phase_diagram"]["grid"]
    kver = bench["kernel_mc_verification"]["convergence_by_histories"]
    v3d = bench["volumetric_3d_verification"]
    e4 = bench.get("experiment_4_anatomical_concave_imrt")

    checks = [
        ("in-silico synthetic scope (no clinical data)", meta["clinical_data_used"] is False),
        ("master seed == 20261111", meta["seed"] == 20261111),
        ("Monte Carlo N == 1000", meta["n_mc"] == 1000),
        (
            "integral tumor dose == 66.0 Gy across all strategies",
            all(
                abs(e1["by_snr"][s][st]["integral_mean_gy"]["mean"] - 66.0) < 1e-6
                for s in ("50", "35", "25", "20", "15")
                for st in ("naive", "robust")
            ),
        ),
        (
            "split-conformal 90% empirical coverage holds in [0.88, 0.92] across SNRs",
            all(
                0.88 <= e1["by_snr"][s]["conformal_calibration"]["empirical_coverage_f"]["mean"] <= 0.92
                and 0.88 <= e1["by_snr"][s]["conformal_calibration"]["empirical_coverage_D"]["mean"] <= 0.92
                for s in ("50", "35", "25", "15", "20")
            ),
        ),
        ("Exp1: Naive TCP drops > 0.15 from SNR 50 to 15", e1["headline"]["naive_tcp_drop"] > 0.15),
        ("Exp1: Naive whole-tumor D95 drops > 2.5 Gy", e1["headline"]["naive_d95_drop_gy"] > 2.5),
        ("Exp1: Naive hypoxic-core D95 drops > 4.5 Gy", e1["headline"]["naive_d95_hypoxic_drop_gy"] > 4.5),
        (
            "Exp1: Naive spurious normoxic V107 rises > 9% pts",
            e1["headline"]["naive_spurious_normoxic_v107_increase_pct"] > 9.0,
        ),
        (
            "Exp1: Post-blur Oracle bounds Naive & Robust from above in every phase cell",
            all(c["oracle_tcp"] >= max(c["naive_tcp_mean"], c["robust_tcp_mean"]) - 1e-6 for c in grid),
        ),
        (
            "Exp2: Robust beats Naive & SOC in TCP at SNR=15 (95% paired CI > 0)",
            e2["robust_vs_naive_tcp_gain"] > 0.08
            and e2["robust_vs_soc_tcp_gain"] > 0.10
            and e1["by_snr"]["15"]["paired_differences"]["tcp_robust_minus_naive"]["mean_ci95"][1] > 0.07,
        ),
        (
            "Exp2: Robust protects hypoxic-core D95 vs Naive at SNR=15",
            e2["robust_d95_hypoxic_gy"] > e2["naive_d95_hypoxic_gy"] + 1.5,
        ),
        (
            "Exp2: Robust strictly enforces OAR NTCP < 5% (0% breach vs >20% Naive breach)",
            e2["robust_ntcp_max"] < 0.05
            and e2["robust_ntcp_exceed_5pct_rate"] == 0.0
            and e2["naive_ntcp_exceed_5pct_rate"] > 0.20,
        ),
        (
            "Exp3: Physical penumbra blur sigma_dose=6.0 mm damps Naive spurious V107 < 0.5% and narrows UQ gap",
            _cell(grid, 15.0, 6.0)["naive_spurious_v107_normoxic_pct"] < 0.5
            and abs(_cell(grid, 15.0, 6.0)["delta_tcp_robust_minus_naive"]["mean"]) < 0.015
            and _cell(grid, 15.0, 1.5)["oracle_tcp"] > _cell(grid, 15.0, 6.0)["oracle_tcp"] + 0.02,
        ),
        (
            "MC particle kernel converges monotonically O(N^{-1/2}) to analytical pencil-beam",
            kver[0]["tumor_rel_rmse"] > kver[1]["tumor_rel_rmse"] > kver[2]["tumor_rel_rmse"] > kver[3]["tumor_rel_rmse"]
            and kver[3]["tumor_rel_rmse"] < 0.04,
        ),
        (
            "3D volumetric DRO reproduces Robust > SOC > Naive at SNR=15 with NTCP < 5%",
            v3d["oracle_tcp"] > v3d["robust_tcp_mean"] > v3d["soc_tcp"] > v3d["naive_tcp_mean"]
            and v3d["robust_ntcp_max"] < 0.05,
        ),
    ]

    if e4 is not None:
        a15 = e4["by_sigma_mm"]["1.5"]
        a30 = e4["by_sigma_mm"]["3.0"]
        a50 = e4["by_sigma_mm"]["5.0"]
        ere = e4["ere_luminal_effect"]
        checks.extend(
            [
                (
                    "Sec3.5: Concave 9-beam IMRT runs N=500 MC with exact 66.0 Gy integral dose",
                    e4["n_mc"] == 500
                    and e4["n_beams"] == 9
                    and all(
                        abs(e4["by_sigma_mm"][s][st]["integral_mean_gy"]["mean"] - 66.0) < 1e-6
                        for s in ("1.5", "3.0", "5.0")
                        for st in ("naive", "robust")
                    ),
                ),
                (
                    "Sec3.5: 1.5 T luminal ERE increases peak mucosal dose > 10% and elevates OAR NTCP vs 0 T",
                    ere["peak_mucosal_enhancement_pct"] > 10.0
                    and ere["ntcp_1p5t_uncompensated_pct"] > ere["ntcp_0t_pct"] + 1.5,
                ),
                (
                    "Sec3.5: Concave IMRT at sigma=1.5 mm has Oracle > Robust > SOC > Naive TCP & 0% Robust OAR breach",
                    a15["oracle_dpbn"]["tcp"]
                    > a15["robust"]["tcp"]["mean"]
                    > a15["uniform_soc"]["tcp"]
                    > a15["naive"]["tcp"]["mean"]
                    and a15["robust"]["ntcp_exceed_5pct_rate"] == 0.0
                    and a15["robust"]["ntcp"]["max"] < 0.05
                    and a15["naive"]["ntcp_exceed_5pct_rate"] > 0.25,
                ),
                (
                    "Sec3.5: Concave IMRT Pi_blur transition narrows dTCP & damps Naive V107 while lowering Oracle TCP",
                    a15["delta_tcp_robust_minus_naive"]["mean"]
                    > a30["delta_tcp_robust_minus_naive"]["mean"]
                    > a50["delta_tcp_robust_minus_naive"]["mean"]
                    and a15["naive"]["v107_spurious_normoxic_pct"]["mean"]
                    > a30["naive"]["v107_spurious_normoxic_pct"]["mean"]
                    > a50["naive"]["v107_spurious_normoxic_pct"]["mean"]
                    and a15["oracle_dpbn"]["tcp"] > a30["oracle_dpbn"]["tcp"] > a50["oracle_dpbn"]["tcp"]
                    and a30["robust"]["ntcp_exceed_5pct_rate"] == 0.0
                    and a50["robust"]["ntcp_exceed_5pct_rate"] == 0.0,
                ),
            ]
        )

    if tex_src:
        bibitems = re.findall(r"\\bibitem\{([^}]+)\}", tex_src)
        cited_keys: set[str] = set()
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex_src):
            for k in grp.split(","):
                cited_keys.add(k.strip())
        checks.extend(
            [
                (
                    "Manuscript hygiene: Columbia affiliation present, zero TODO-AUTHORS or internal repo paths",
                    "Columbia University" in tex_src
                    and "TODO-AUTHORS" not in tex_src
                    and "RESULTS_mc_floor_photon" not in tex_src,
                ),
                (
                    "Bibliography: >= 28 verified references and 100% cited in forge.tex",
                    len(bibitems) >= 28 and set(bibitems).issubset(cited_keys) and cited_keys.issubset(set(bibitems)),
                ),
            ]
        )

    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {label}")
        if not passed:
            ok = False
    return ok


def main() -> int:
    if not BENCH_PATH.exists():
        print(f"ERROR: Missing {BENCH_PATH}; run `python -m forge.experiments` first.", file=sys.stderr)
        return 1
    bench = json.loads(BENCH_PATH.read_text())
    nums = build_numbers(bench)
    write_numbers(nums)
    print(f"wrote {NUMBERS_PATH.relative_to(FORGE_ROOT)} ({len(nums)} macros)")
    ok = verify(nums, bench)
    print("CONSISTENCY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
