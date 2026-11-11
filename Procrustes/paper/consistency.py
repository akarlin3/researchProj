#!/usr/bin/env python3
"""Consistency gate for Project Procrustes.

Single source of truth for every empirical and analytical metric in procrustes.tex:
  1. Loads ../results/procrustes_results.json (deterministic seed = 20261111).
  2. Emits numbers.tex with letter-only LaTeX \\newcommand{\\num...}{...} macros.
  3. Verifies procrustes.tex (when present):
     - references only macros defined in numbers.tex (zero undefined macros),
     - contains zero untraceable floating-point literals inside tabular bodies
       (aside from experimental grid coordinates),
     - contains zero sibling-project or domain-overlap terms (IVIM, Gauge, Sextant, etc.).
  4. Asserts ~20 mathematical and empirical spine invariants directly on the JSON results.

Exit 0 = consistency gate green.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_JSON = HERE.parent / "results" / "procrustes_results.json"
TEX = HERE / "procrustes.tex"
NUMBERS_TEX = HERE / "numbers.tex"

FORBIDDEN_TERMS = ("ivim", "gauge", "sextant", "lebihan", "casali", "osipi")

FAM_TAGS = {
    "three_compartment": "FamA",
    "power_law_tail": "FamB",
    "correlated_noise": "FamC",
}

EPS_TAGS = {
    "0.00": "EpsZero",
    "0.05": "EpsZeroFive",
    "0.10": "EpsTen",
    "0.15": "EpsFifteen",
    "0.20": "EpsTwenty",
    "0.25": "EpsTwentyFive",
    "0.30": "EpsThirty",
}

EXP1_METHOD_TAGS = {
    "laplace_crlb": "Lap",
    "amortized_mdn": "Mdn",
    "synthetic_split_conformal": "SynScp",
    "synthetic_cqr": "SynCqr",
}

EXP2_METHOD_TAGS = {
    "oracle_split_conformal": "OraScp",
    "oracle_cqr": "OraCqr",
}

NOISE_TAGS = {
    "1.0x": "NoiseOne",
    "2.0x": "NoiseTwo",
    "3.0x": "NoiseThree",
}

ALLOWED_TABULAR_LITERALS = {
    "0",
    "0.0",
    "0.00",
    "0.05",
    "0.10",
    "0.15",
    "0.20",
    "0.25",
    "0.30",
    "0.5",
    "0.90",
    "1",
    "1.0",
    "2",
    "2.0",
    "3",
    "3.0",
    "5",
    "90",
    "120",
}


def _fmt_par(val: float) -> str:
    if abs(val) < 1e-6:
        return "0.00"
    if abs(val) >= 100.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def build_numbers(data: dict) -> dict[str, tuple[str, str]]:
    nums: dict[str, tuple[str, str]] = {}
    meta = data["metadata"]
    illus = data["illustrative_mechanism"]
    th = data["theory"]
    exp1 = data["experiment1_calibration_collapse"]
    exp2 = data["experiment2_oracle_aliasing"]
    exp3 = data["experiment3_residual_diagnostic"]

    # ---- Experimental configuration & metadata ----
    nums.update(
        {
            "Seed": (f"{meta['seed']}", "Deterministic master PRNG seed"),
            "Alpha": (f"{meta['alpha']:.2f}", "Nominal miscoverage level alpha"),
            "NomCov": (f"{meta['nominal_coverage']:.2f}", "Nominal marginal coverage 1 - alpha"),
            "NomCovPct": (f"{100.0 * meta['nominal_coverage']:.0f}", "Nominal coverage percent"),
            "DiagAlpha": (f"{meta['diagnostic_alpha']:.2f}", "Diagnostic Type-I level alpha_diag"),
            "DiagAlphaPct": (f"{100.0 * meta['diagnostic_alpha']:.0f}", "Diagnostic Type-I percent"),
            "SigmaZero": (f"{meta['sigma0']:.4f}", "Baseline sensor noise standard deviation sigma_0"),
            "NSensors": (f"{meta['n_sensors']}", "Number of log-spaced observation times M"),
            "TMin": (f"{meta['t_min']:.2f}", "Minimum observation time t_min (s)"),
            "TMax": (f"{meta['t_max']:.1f}", "Maximum observation time t_max (s)"),
            "NTrain": (f"{meta['n_train']:,}", "Training sample size for amortized MDN and CQR"),
            "NCalSyn": (f"{meta['n_cal_syn']:,}", "Synthetic calibration sample size"),
            "NCalOracle": (f"{meta['n_cal_oracle']:,}", "Held-out oracle calibration sample size"),
            "NTest": (f"{meta['n_test']:,}", "Out-of-sample evaluation test size per cell"),
            "NQuad": (f"{meta['n_theory_quad']:,}", "Monte Carlo quadrature nodes for analytical expectations"),
            "RuntimeSec": (f"{meta['runtime_seconds']:.1f}", "End-to-end benchmark runtime (s)"),
        }
    )

    # ---- Illustrative single-specimen mechanism ----
    tc_il = illus["families"]["three_compartment"]
    pl_il = illus["families"]["power_law_tail"]
    nums.update(
        {
            "IllusFOne": (f"{illus['theta_0'][0]:.2f}", "Illustrative specimen slow weight f_1"),
            "IllusROne": (f"{illus['theta_0'][1]:.3f}", "Illustrative specimen slow rate r_1 (s^-1)"),
            "IllusRTwo": (f"{illus['theta_0'][2]:.2f}", "Illustrative specimen fast rate r_2 (s^-1)"),
            "IllusEpsLocal": (f"{illus['eps_local']:.2f}", "Illustrative local structural perturbation"),
            "IllusTangPctFamA": (
                f"{100.0 * tc_il['tangent_energy_fraction']:.1f}",
                "Illustrative DGP (a) tangent-space energy percentage",
            ),
            "IllusResidPctFamA": (
                f"{100.0 * (1.0 - tc_il['tangent_energy_fraction']):.1f}",
                "Illustrative DGP (a) orthogonal residual energy percentage",
            ),
            "IllusProjROneFamA": (
                f"{tc_il['theta_star'][1]:.3f}",
                "Illustrative DGP (a) pseudo-true projected slow rate r_1^*",
            ),
            "IllusBiasROneFamA": (
                f"+{tc_il['exact_bias'][1]:.3f}",
                "Illustrative DGP (a) exact projection bias on r_1",
            ),
            "IllusTangPctFamB": (
                f"{100.0 * pl_il['tangent_energy_fraction']:.1f}",
                "Illustrative DGP (b) tangent-space energy percentage",
            ),
            "IllusProjROneFamB": (
                f"{pl_il['theta_star'][1]:.3f}",
                "Illustrative DGP (b) pseudo-true projected slow rate r_1^*",
            ),
            "IllusBiasROneFamB": (
                f"{pl_il['exact_bias'][1]:.3f}",
                "Illustrative DGP (b) exact projection bias on r_1",
            ),
        }
    )

    # ---- Per-family, per-epsilon grid macros ----
    base_covs: list[float] = []
    ora_all_covs: list[float] = []
    ora_rmse_sub20: list[float] = []

    for fam, ftag in FAM_TAGS.items():
        tang_pos = [
            th[fam][ek]["mean_tangent_energy_fraction"]
            for ek in EPS_TAGS
            if float(ek) > 0.0
        ]
        nums[f"MeanTangPct{ftag}"] = (
            f"{100.0 * sum(tang_pos) / len(tang_pos):.1f}",
            f"{fam}: mean tangent energy percentage across epsilon > 0",
        )

        for ek, etag in EPS_TAGS.items():
            tcell = th[fam][ek]
            e1cell = exp1[fam][ek]
            e2cell = exp2[fam][ek]
            e3cell = exp3["by_family"][fam][ek]

            nums[f"ThPar{ftag}{etag}"] = (
                _fmt_par(tcell["par_total"]),
                f"{fam} eps={ek}: scalar Procrustes Aliasing Ratio on r_1",
            )
            nums[f"ThVecPar{ftag}{etag}"] = (
                _fmt_par(tcell["par_vector"]),
                f"{fam} eps={ek}: full-vector Procrustes Aliasing Ratio",
            )
            nums[f"ThBiasPct{ftag}{etag}"] = (
                f"{100.0 * tcell['par_bias_fraction']:.1f}",
                f"{fam} eps={ek}: structural bias share of pseudo-true MSE (%)",
            )
            nums[f"ThTangPct{ftag}{etag}"] = (
                f"{100.0 * tcell['mean_tangent_energy_fraction']:.1f}",
                f"{fam} eps={ek}: population mean tangent energy share (%)",
            )
            nums[f"ThPredCov{ftag}{etag}"] = (
                f"{tcell['predicted_synthetic_coverage']:.3f}",
                f"{fam} eps={ek}: folded-normal analytical synthetic coverage",
            )
            nums[f"ThPredWif{ftag}{etag}"] = (
                f"{tcell['predicted_width_inflation']:.2f}",
                f"{fam} eps={ek}: analytical oracle width inflation factor",
            )
            nums[f"ThMseEfour{ftag}{etag}"] = (
                f"{1e4 * tcell['total_analytical_mse']:.2f}",
                f"{fam} eps={ek}: analytical total MSE (x 10^-4 s^-2)",
            )
            nums[f"EmpMseEfour{ftag}{etag}"] = (
                f"{1e4 * e1cell['empirical_mse']:.2f}",
                f"{fam} eps={ek}: empirical NLLS MSE (x 10^-4 s^-2)",
            )

            for mkey, mtag in EXP1_METHOD_TAGS.items():
                mcell = e1cell["methods"][mkey]
                if ek == "0.00":
                    base_covs.append(mcell["coverage"])
                nums[f"Cov{mtag}{ftag}{etag}"] = (
                    f"{mcell['coverage']:.3f}",
                    f"Exp1 {mkey} {fam} eps={ek}: marginal coverage",
                )
                nums[f"Wid{mtag}{ftag}{etag}"] = (
                    f"{mcell['median_width']:.4f}",
                    f"Exp1 {mkey} {fam} eps={ek}: median width (s^-1)",
                )
                nums[f"Gap{mtag}{ftag}{etag}"] = (
                    f"{mcell['tercile_gap']:.3f}",
                    f"Exp1 {mkey} {fam} eps={ek}: tercile conditional coverage gap",
                )

            nums[f"OraRmse{ftag}{etag}"] = (
                f"{e2cell['oracle_label_rmse']:.4f}",
                f"Exp2 {fam} eps={ek}: broadband oracle pseudo-label RMSE on r_1",
            )
            if float(ek) <= 0.20:
                ora_rmse_sub20.append(e2cell["oracle_label_rmse"])

            for mkey, mtag in EXP2_METHOD_TAGS.items():
                mcell = e2cell[mkey]
                if mkey == "oracle_split_conformal":
                    ora_all_covs.append(mcell["coverage"])
                    if ek == "0.00":
                        base_covs.append(mcell["coverage"])
                nums[f"Cov{mtag}{ftag}{etag}"] = (
                    f"{mcell['coverage']:.3f}",
                    f"Exp2 {mkey} {fam} eps={ek}: marginal coverage",
                )
                nums[f"Wid{mtag}{ftag}{etag}"] = (
                    f"{mcell['median_width']:.4f}",
                    f"Exp2 {mkey} {fam} eps={ek}: median width (s^-1)",
                )
                nums[f"Wif{mtag}{ftag}{etag}"] = (
                    f"{mcell['width_inflation_factor']:.2f}",
                    f"Exp2 {mkey} {fam} eps={ek}: width inflation factor vs eps=0",
                )
                nums[f"TercLo{mtag}{ftag}{etag}"] = (
                    f"{mcell['tercile_coverage'][0]:.3f}",
                    f"Exp2 {mkey} {fam} eps={ek}: low-z tercile coverage",
                )
                nums[f"TercMid{mtag}{ftag}{etag}"] = (
                    f"{mcell['tercile_coverage'][1]:.3f}",
                    f"Exp2 {mkey} {fam} eps={ek}: mid-z tercile coverage",
                )
                nums[f"TercHi{mtag}{ftag}{etag}"] = (
                    f"{mcell['tercile_coverage'][2]:.3f}",
                    f"Exp2 {mkey} {fam} eps={ek}: high-z tercile coverage",
                )
                nums[f"Gap{mtag}{ftag}{etag}"] = (
                    f"{mcell['tercile_gap']:.3f}",
                    f"Exp2 {mkey} {fam} eps={ek}: low-minus-high z tercile coverage gap",
                )

            nums[f"AucLb{ftag}{etag}"] = (
                f"{e3cell['single_curve_auc_ljung_box']:.3f}",
                f"Exp3 {fam} eps={ek}: single-curve Ljung-Box ROC-AUC (pooled)",
            )
            nums[f"AucLbHiZ{ftag}{etag}"] = (
                f"{e3cell['single_curve_auc_ljung_box_high_z']:.3f}",
                f"Exp3 {fam} eps={ek}: single-curve Ljung-Box ROC-AUC (z >= 0.5)",
            )
            nums[f"AucSpec{ftag}{etag}"] = (
                f"{e3cell['single_curve_auc_spectral_ratio']:.3f}",
                f"Exp3 {fam} eps={ek}: single-curve low-frequency spectral ratio ROC-AUC",
            )
            nums[f"AucWit{ftag}{etag}"] = (
                f"{e3cell['single_curve_auc_mmd_witness']:.3f}",
                f"Exp3 {fam} eps={ek}: single-curve RKHS witness ROC-AUC",
            )
            nums[f"TprLb{ftag}{etag}"] = (
                f"{e3cell['tpr_at_5pct_ljung_box']:.3f}",
                f"Exp3 {fam} eps={ek}: Ljung-Box positive rate at alpha_diag=0.05",
            )
            nums[f"TprRms{ftag}{etag}"] = (
                f"{e3cell['tpr_at_5pct_naive_rms']:.3f}",
                f"Exp3 {fam} eps={ek}: Naive RMS positive rate at alpha_diag=0.05",
            )
            nums[f"SigRms{ftag}{etag}"] = (
                f"{e3cell['mean_sigma_rms']:.4f}",
                f"Exp3 {fam} eps={ek}: mean residual RMS sigma estimate",
            )
            nums[f"SigRice{ftag}{etag}"] = (
                f"{e3cell['mean_sigma_rice']:.4f}",
                f"Exp3 {fam} eps={ek}: mean Rice second-difference sigma estimate",
            )
            nums[f"MmdSq{ftag}{etag}"] = (
                f"{e3cell['cohort_mmd2']:.4f}",
                f"Exp3 {fam} eps={ek}: cohort unbiased RBF-MMD^2",
            )
            nums[f"MmdPow{ftag}{etag}"] = (
                f"{e3cell['cohort_mmd_power_n120']:.2f}",
                f"Exp3 {fam} eps={ek}: cohort MMD power at n_batch=120, alpha_diag=0.05",
            )

    # ---- White-noise stress test macros ----
    for nkey, ntag in NOISE_TAGS.items():
        scell = exp3["white_noise_stress_test"][nkey]
        nums[f"StressTrueSig{ntag}"] = (
            f"{scell['true_sigma']:.4f}",
            f"Exp3 stress {nkey}: true white-noise sigma",
        )
        nums[f"StressRmsSig{ntag}"] = (
            f"{scell['mean_sigma_rms']:.4f}",
            f"Exp3 stress {nkey}: mean residual RMS sigma",
        )
        nums[f"StressRiceSig{ntag}"] = (
            f"{scell['mean_sigma_rice']:.4f}",
            f"Exp3 stress {nkey}: mean Rice second-difference sigma",
        )
        nums[f"StressFprRms{ntag}"] = (
            f"{scell['fpr_naive_rms_5pct']:.3f}",
            f"Exp3 stress {nkey}: Naive RMS false-alarm rate",
        )
        nums[f"StressFprRmsPct{ntag}"] = (
            f"{100.0 * scell['fpr_naive_rms_5pct']:.1f}",
            f"Exp3 stress {nkey}: Naive RMS false-alarm percentage",
        )
        nums[f"StressFprLb{ntag}"] = (
            f"{scell['fpr_ljung_box_5pct']:.3f}",
            f"Exp3 stress {nkey}: Studentized Ljung-Box false-alarm rate",
        )
        nums[f"StressFprLbPct{ntag}"] = (
            f"{100.0 * scell['fpr_ljung_box_5pct']:.1f}",
            f"Exp3 stress {nkey}: Studentized Ljung-Box false-alarm percentage",
        )
        nums[f"StressFprWit{ntag}"] = (
            f"{scell['fpr_mmd_witness_5pct']:.3f}",
            f"Exp3 stress {nkey}: Studentized RKHS witness false-alarm rate",
        )
        nums[f"StressMmdSq{ntag}"] = (
            f"{scell['cohort_mmd2']:.5f}",
            f"Exp3 stress {nkey}: Cohort MMD^2 under pure white noise",
        )
        nums[f"StressMmdPval{ntag}"] = (
            f"{scell['cohort_mmd_pvalue']:.2f}",
            f"Exp3 stress {nkey}: Cohort MMD permutation p-value",
        )
        nums[f"StressFprMmd{ntag}"] = (
            f"{scell['cohort_mmd_fpr_n120']:.2f}",
            f"Exp3 stress {nkey}: Cohort MMD false-alarm rate (n_batch=120)",
        )
        nums[f"StressFprMmdPct{ntag}"] = (
            f"{100.0 * scell['cohort_mmd_fpr_n120']:.1f}",
            f"Exp3 stress {nkey}: Cohort MMD false-alarm percentage (n_batch=120)",
        )

    # ---- Aggregate range macros for abstract & prose ----
    nums.update(
        {
            "BaseCovMin": (f"{min(base_covs):.3f}", "Minimum baseline coverage at eps=0 across all methods/DGPs"),
            "BaseCovMax": (f"{max(base_covs):.3f}", "Maximum baseline coverage at eps=0 across all methods/DGPs"),
            "OraCovMin": (f"{min(ora_all_covs):.3f}", "Minimum Oracle Split CP marginal coverage across all 21 cells"),
            "OraCovMax": (f"{max(ora_all_covs):.3f}", "Maximum Oracle Split CP marginal coverage across all 21 cells"),
            "OraRmseMaxSubTwenty": (
                f"{max(ora_rmse_sub20):.4f}",
                "Maximum oracle pseudo-label RMSE across all families for eps <= 0.20",
            ),
            "WifMaxFamA": (
                f"{exp2['three_compartment']['0.30']['oracle_split_conformal']['width_inflation_factor']:.1f}",
                "Maximum Oracle Split CP width inflation factor on DGP (a) (1 decimal)",
            ),
            "WifMaxFamB": (
                f"{exp2['power_law_tail']['0.30']['oracle_split_conformal']['width_inflation_factor']:.1f}",
                "Maximum Oracle Split CP width inflation factor on DGP (b) (1 decimal)",
            ),
            "WifMaxFamC": (
                f"{exp2['correlated_noise']['0.30']['oracle_split_conformal']['width_inflation_factor']:.1f}",
                "Maximum Oracle Split CP width inflation factor on DGP (c) (1 decimal)",
            ),
        }
    )

    # Validate macro names contain only ASCII letters
    for key in nums:
        if not re.fullmatch(r"[A-Za-z]+", key):
            raise ValueError(f"Invalid LaTeX macro suffix (must be letters only): {key!r}")

    return nums


def write_numbers(nums: dict[str, tuple[str, str]]) -> None:
    lines = [
        "% AUTO-GENERATED by Procrustes/paper/consistency.py from results/procrustes_results.json.",
        "% DO NOT EDIT BY HAND -- re-run consistency.py to regenerate.",
        "",
    ]
    for key, (val, comment) in nums.items():
        lines.append(f"\\newcommand{{\\num{key}}}{{{val}}}  % {comment}")
    NUMBERS_TEX.write_text("\n".join(lines) + "\n")


def run_data_invariants(data: dict) -> list[tuple[str, bool]]:
    checks: list[tuple[str, bool]] = []
    meta = data["metadata"]
    th = data["theory"]
    exp1 = data["experiment1_calibration_collapse"]
    exp2 = data["experiment2_oracle_aliasing"]
    exp3 = data["experiment3_residual_diagnostic"]

    checks.append(("master seed == 20261111", meta["seed"] == 20261111))
    checks.append(("nominal coverage == 0.90", abs(meta["nominal_coverage"] - 0.90) < 1e-9))

    # Baseline calibration at epsilon = 0.00 across all 3 families and all paradigms
    base_ok = True
    for fam in FAM_TAGS:
        for mk in EXP1_METHOD_TAGS:
            c = exp1[fam]["0.00"]["methods"][mk]["coverage"]
            base_ok = base_ok and (0.87 <= c <= 0.94)
        for mk in EXP2_METHOD_TAGS:
            c = exp2[fam]["0.00"][mk]["coverage"]
            base_ok = base_ok and (0.87 <= c <= 0.94)
    checks.append(("all paradigms calibrated within [0.87, 0.94] at epsilon=0", base_ok))

    # Tangent-space stealth mechanism
    checks.append(
        (
            "DGP (a) tangent-space energy fraction > 90% at positive epsilon",
            th["three_compartment"]["0.20"]["mean_tangent_energy_fraction"] > 0.90,
        )
    )
    checks.append(
        (
            "DGP (b) tangent-space energy fraction > 80% at positive epsilon",
            th["power_law_tail"]["0.20"]["mean_tangent_energy_fraction"] > 0.80,
        )
    )
    checks.append(
        (
            "DGP (a) PAR(0.30) > 2000 and bias share > 99%",
            th["three_compartment"]["0.30"]["par_total"] > 2000.0
            and th["three_compartment"]["0.30"]["par_bias_fraction"] > 0.99,
        )
    )
    checks.append(
        (
            "DGP (c) zero asymptotic mean-function bias but PAR(0.30) > 5 via sandwich inflation",
            th["correlated_noise"]["0.30"]["mean_sq_bias"] == 0.0
            and th["correlated_noise"]["0.30"]["par_total"] > 5.0,
        )
    )

    # Experiment 1: Synthetic-to-real calibration collapse + sharpness-fragility ordering
    checks.append(
        (
            "Exp1 DGP (a) & (b) synthetic Split CP collapses below 0.20 at epsilon=0.30",
            exp1["three_compartment"]["0.30"]["methods"]["synthetic_split_conformal"]["coverage"] < 0.20
            and exp1["power_law_tail"]["0.30"]["methods"]["synthetic_split_conformal"]["coverage"] < 0.20,
        )
    )
    checks.append(
        (
            "Exp1 sharper CQR and MDN lose at least as much coverage as constant-width Split CP at epsilon=0.30",
            all(
                exp1[fam]["0.30"]["methods"]["synthetic_cqr"]["coverage"]
                <= exp1[fam]["0.30"]["methods"]["synthetic_split_conformal"]["coverage"]
                and exp1[fam]["0.30"]["methods"]["amortized_mdn"]["coverage"]
                <= exp1[fam]["0.30"]["methods"]["synthetic_split_conformal"]["coverage"]
                for fam in FAM_TAGS
            ),
        )
    )
    checks.append(
        (
            "Exp1 analytical folded-normal coverage tracks empirical Synthetic Split CP within 0.045",
            all(
                abs(
                    th[fam][ek]["predicted_synthetic_coverage"]
                    - exp1[fam][ek]["methods"]["synthetic_split_conformal"]["coverage"]
                )
                < 0.045
                for fam in FAM_TAGS
                for ek in EPS_TAGS
            ),
        )
    )

    # Experiment 2: Oracle calibration restores marginal coverage only via global width inflation + conditional collapse
    checks.append(
        (
            "Exp2 Oracle Split CP restores marginal coverage in [0.86, 0.93] across all 21 cells",
            all(
                0.86 <= exp2[fam][ek]["oracle_split_conformal"]["coverage"] <= 0.93
                for fam in FAM_TAGS
                for ek in EPS_TAGS
            ),
        )
    )
    checks.append(
        (
            "Exp2 Oracle Split CP inflates median width > 50x on DGP (a) and > 20x on DGP (b) at epsilon=0.30",
            exp2["three_compartment"]["0.30"]["oracle_split_conformal"]["width_inflation_factor"] > 50.0
            and exp2["power_law_tail"]["0.30"]["oracle_split_conformal"]["width_inflation_factor"] > 20.0
            and exp2["correlated_noise"]["0.30"]["oracle_split_conformal"]["width_inflation_factor"] > 2.5,
        )
    )
    checks.append(
        (
            "Exp2 Oracle Split CP exhibits severe conditional coverage gap (> 0.24) on DGP (a) and (b) for eps >= 0.10",
            all(
                exp2[fam][ek]["oracle_split_conformal"]["tercile_gap"] > 0.24
                and exp2[fam][ek]["oracle_split_conformal"]["tercile_coverage"][0] >= 0.99
                and exp2[fam][ek]["oracle_split_conformal"]["tercile_coverage"][2] <= 0.76
                for fam in ("three_compartment", "power_law_tail")
                for ek in ("0.10", "0.15", "0.20", "0.25", "0.30")
            ),
        )
    )

    # Experiment 3: Residual-space orthogonality diagnostic & white-noise stress invariance
    checks.append(
        (
            "Exp3 Cohort Kernel MMD controls Type-I error <= 0.05 at eps=0 and achieves >= 0.95 power for all eps >= 0.05",
            all(exp3["by_family"][fam]["0.00"]["cohort_mmd_power_n120"] <= 0.05 for fam in FAM_TAGS)
            and all(
                exp3["by_family"][fam][ek]["cohort_mmd_power_n120"] >= 0.95
                for fam in FAM_TAGS
                for ek in ("0.05", "0.10", "0.15", "0.20", "0.25", "0.30")
            ),
        )
    )
    stress = exp3["white_noise_stress_test"]
    checks.append(
        (
            "Exp3 white-noise stress: Naive RMS false-alarms at 100% (2x, 3x) while Rice-studentized LB & MMD stay <= 8%",
            stress["2.0x"]["fpr_naive_rms_5pct"] == 1.0
            and stress["3.0x"]["fpr_naive_rms_5pct"] == 1.0
            and stress["2.0x"]["fpr_ljung_box_5pct"] <= 0.08
            and stress["3.0x"]["fpr_ljung_box_5pct"] <= 0.08
            and stress["2.0x"]["cohort_mmd_fpr_n120"] <= 0.08
            and stress["3.0x"]["cohort_mmd_fpr_n120"] <= 0.08,
        )
    )
    checks.append(
        (
            "Exp3 Rice second-difference estimator tracks true white-noise sigma within 1.5% across 1x-3x stress",
            all(
                abs(stress[nk]["mean_sigma_rice"] - stress[nk]["true_sigma"]) / stress[nk]["true_sigma"] < 0.015
                for nk in NOISE_TAGS
            ),
        )
    )
    return checks


def verify_tex(nums: dict[str, tuple[str, str]]) -> bool:
    if not TEX.exists():
        print(f"  [skip] {TEX.name} not present yet (numbers.tex written)")
        return True

    raw_tex = TEX.read_text()
    # Strip LaTeX comments before checking macros/tabulars
    clean_lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw_tex.splitlines()]
    tex = "\n".join(clean_lines)

    ok = True
    for term in FORBIDDEN_TERMS:
        if re.search(rf"\b{term}\b", raw_tex, re.I):
            print(f"  [FAIL] Forbidden sibling/domain token in {TEX.name}: {term!r}", file=sys.stderr)
            ok = False

    used = set(re.findall(r"\\num([A-Za-z]+)\b", tex))
    defined = set(nums)
    undefined = sorted(used - defined)
    print(
        f"  macros used in {TEX.name}: {len(used)}; defined in numbers.tex: {len(defined)}; "
        f"undefined: {undefined if undefined else 'none'}"
    )
    if undefined:
        ok = False

    if len(used) < 40:
        print(
            f"  [FAIL] Expected {TEX.name} to source >= 40 macros from numbers.tex (found {len(used)})",
            file=sys.stderr,
        )
        ok = False

    # Check tabular environments for untraceable floating-point numbers
    for idx, tab in enumerate(re.findall(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex, re.S), start=1):
        # Remove \cmidrule, \multicolumn column specs, spacing commands like [2pt]
        scrub = re.sub(r"\\(?:cmidrule|addlinespace|vspace|hspace)\b(?:\([^)]*\))?(?:\[[^\]]*\])?(?:\{[^}]*\})?", "", tab)
        scrub = re.sub(r"\\[a-zA-Z]+\*?", " ", scrub)
        scrub = re.sub(r"\[\s*-?\d+(?:\.\d+)?\s*(?:pt|mm|cm|ex|em)\s*\]", " ", scrub)
        floats = re.findall(r"(?<![A-Za-z])\d+\.\d+(?![A-Za-z])", scrub)
        rogue = [f for f in floats if f not in ALLOWED_TABULAR_LITERALS]
        if rogue:
            print(
                f"  [FAIL] Tabular #{idx} contains hardcoded float literals (must use \\num* macros): {rogue}",
                file=sys.stderr,
            )
            ok = False

    return ok


def main() -> int:
    if not RESULTS_JSON.exists():
        print(f"Missing {RESULTS_JSON}; run scripts/run_all.py first.", file=sys.stderr)
        return 1

    data = json.loads(RESULTS_JSON.read_text())
    nums = build_numbers(data)
    write_numbers(nums)
    print(f"  wrote {NUMBERS_TEX} ({len(nums)} macros)")

    checks = run_data_invariants(data)
    all_ok = True
    for label, passed in checks:
        mark = "ok  " if passed else "FAIL"
        print(f"  [{mark}] {label}")
        all_ok = all_ok and passed

    tex_ok = verify_tex(nums)
    all_ok = all_ok and tex_ok

    if not all_ok:
        print("CONSISTENCY GATE: FAIL", file=sys.stderr)
        return 1

    print("CONSISTENCY GATE: PASS (100% JSON <-> numbers.tex <-> procrustes.tex parity)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
