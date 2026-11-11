"""Core experimental suite for Project Procrustes (Deterministic Seed = 20261111).

Executes and serializes:
  - Analytical Theory Sweep: Exact bias-variance decomposition, Procrustes Aliasing Ratio (PAR),
    tangent-residual projection split, and analytical coverage/width integral predictions.
  - Experiment 1 (Synthetic-to-Real Calibration Collapse): Evaluates Laplace/CRLB, Amortized MDN,
    Synthetic Split Conformal, and Synthetic CQR as structural perturbation epsilon sweeps 0 -> 0.30.
  - Experiment 2 (Bias-Into-Width Aliasing under Oracle Calibration): Evaluates Split Conformal
    and CQR calibrated on held-out observations from P_true(epsilon) with high-SNR oracle
    pseudo-labels, quantifying global width inflation and latent conditional coverage collapse.
  - Experiment 3 (Residual-Space Orthogonality Diagnostic): Evaluates studentized Ljung-Box and
    Kernel MMD pre-screening tests across all DGPs plus white-noise variance stress controls.
  - Experiment 4 (Residual-Stratified Mondrian Oracle Calibration): Stratifies held-out oracle
    conformal calibration across K = 3 terciles of single-curve Q_LB(tilde{r}_i), quantifying
    clean-stratum width recovery and conditional coverage gap reduction.
  - Experiment 5 (Laboratory 1H NMR CPMG T2 Physical Benchmark): Audits 1-compartment vs.
    2-compartment model reduction across 33 porous-rock and surface-scanner CPMG echo trains.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from procrustes.dgp import (
    DGPConfig,
    DGPFamily,
    PRIMARY_PARAM_INDEX,
    default_sensor_grid,
    forward_model,
    generate_dataset,
    generate_oracle_pseudo_labels,
    true_mean_signal,
)
from procrustes.diagnostics import (
    analyze_residuals,
    kernel_mmd_residual_test,
    residual_embedding,
)
from procrustes.methods import (
    AmortizedMDNMethod,
    CQRMethod,
    IntervalPrediction,
    LaplaceCRLBMethod,
    MondrianOracleConformal,
    SplitConformalMethod,
    fit_two_compartment_nlls,
)
from procrustes.physical import run_physical_cpmg_benchmark
from procrustes.theory import (
    analytical_error_decomposition,
    pseudo_true_projection,
    tangent_residual_decomposition,
)

MASTER_SEED: int = 20261111
FAMILIES: tuple[DGPFamily, ...] = ("three_compartment", "power_law_tail", "correlated_noise")
EPSILON_GRID: tuple[float, ...] = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _wilson_ci(k: int, n: int, z_crit: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial coverage."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z_crit ** 2) / n
    center = (p + (z_crit ** 2) / (2.0 * n)) / denom
    half = (z_crit * np.sqrt((p * (1.0 - p) + (z_crit ** 2) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def _bootstrap_gap_ci(
    cov_mask: np.ndarray,
    bins: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for conditional coverage gap Cov(bin==0) - Cov(bin==2)."""
    idx0 = np.flatnonzero(bins == 0)
    idx2 = np.flatnonzero(bins == 2)
    point = float(np.mean(cov_mask[idx0]) - np.mean(cov_mask[idx2]))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s0 = rng.choice(idx0, size=len(idx0), replace=True)
        s2 = rng.choice(idx2, size=len(idx2), replace=True)
        boots[b] = np.mean(cov_mask[s0]) - np.mean(cov_mask[s2])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def _summarize_interval(
    pred: IntervalPrediction,
    truth: np.ndarray,
    z: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute marginal, tercile, tail coverage, and width statistics for an IntervalPrediction."""
    mask = pred.covered_mask(truth)
    n_tot = len(truth)
    k_cov = int(np.sum(mask))
    ci_lo, ci_hi = _wilson_ci(k_cov, n_tot)

    cuts = np.quantile(z, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.digitize(z, cuts)
    t_cov = [float(np.mean(mask[bins == b])) for b in (0, 1, 2)]
    t_width = [float(np.median(pred.width[bins == b])) for b in (0, 1, 2)]
    gap_pt, gap_lo, gap_hi = _bootstrap_gap_ci(mask.astype(float), bins, rng, n_boot=800)

    tail_mask = z >= 0.85
    tail_cov = float(np.mean(mask[tail_mask])) if np.any(tail_mask) else float("nan")

    return {
        "coverage": float(k_cov / n_tot),
        "coverage_ci_lo": ci_lo,
        "coverage_ci_hi": ci_hi,
        "median_width": float(np.median(pred.width)),
        "mean_width": float(np.mean(pred.width)),
        "iqr_width": float(np.quantile(pred.width, 0.75) - np.quantile(pred.width, 0.25)),
        "rmse": float(np.sqrt(np.mean((pred.point - truth) ** 2))),
        "tercile_coverage": t_cov,
        "tercile_median_width": t_width,
        "tercile_gap": gap_pt,
        "tercile_gap_ci_lo": gap_lo,
        "tercile_gap_ci_hi": gap_hi,
        "high_z_tail_coverage": tail_cov,
    }


def _build_illustrative_mechanism(sigma0: float) -> dict[str, Any]:
    """Construct representative single-specimen waveforms for Figure 1 (mechanism anatomy)."""
    t = default_sensor_grid(64, 0.01, 12.0)
    theta_0 = np.array([0.58, 0.36, 4.80], dtype=float)
    eps_loc = 0.28  # illustrative contaminated specimen (e.g., epsilon=0.20, z=0.68)

    out: dict[str, Any] = {
        "t": t.tolist(),
        "theta_0": theta_0.tolist(),
        "sigma0": sigma0,
        "eps_local": eps_loc,
        "f_assumed_at_theta0": forward_model(theta_0, t).tolist(),
        "families": {},
    }
    for fam in ("three_compartment", "power_law_tail"):
        mu = true_mean_signal(theta_0, t, family=fam, eps_local=eps_loc)
        decomp = tangent_residual_decomposition(theta_0, mu, t)
        th_star = pseudo_true_projection(mu, t, theta_init=theta_0)
        f_proj = forward_model(th_star, t)
        out["families"][fam] = {
            "mu_true": mu.tolist(),
            "f_projected": f_proj.tolist(),
            "theta_star": th_star.tolist(),
            "exact_bias": decomp.exact_bias.tolist(),
            "linear_bias": decomp.linear_bias.tolist(),
            "delta_mu": decomp.delta_mu.tolist(),
            "tangent_part": decomp.tangent_part.tolist(),
            "residual_part": decomp.residual_part.tolist(),
            "tangent_energy_fraction": decomp.tangent_energy_fraction,
            "stealth_bias_bound": decomp.stealth_bias_bound,
        }
    return out


def run_procrustes_suite(
    seed: int = MASTER_SEED,
    alpha: float = 0.10,
    sigma0: float = 0.0045,
    n_train: int = 1600,
    n_cal_syn: int = 800,
    n_cal_oracle: int = 600,
    n_test: int = 1000,
    n_theory_quad: int = 500,
) -> dict[str, Any]:
    """Execute the complete Project Procrustes benchmark suite deterministically."""
    t_start = time.time()
    rng = np.random.default_rng(seed)

    # 1. Generate shared well-specified synthetic training & calibration cohorts (epsilon = 0)
    base_cfg = DGPConfig(family="three_compartment", epsilon=0.0, sigma0=sigma0)
    syn_train = generate_dataset(n_train, base_cfg, rng)
    syn_cal = generate_dataset(n_cal_syn, base_cfg, rng)
    syn_null_ref = generate_dataset(n_test, base_cfg, rng)

    fit_train = fit_two_compartment_nlls(syn_train.y, syn_train.t)
    fit_cal0 = fit_two_compartment_nlls(syn_cal.y, syn_cal.t)
    fit_null_ref = fit_two_compartment_nlls(syn_null_ref.y, syn_null_ref.t)

    # Fit / calibrate synthetic-regime UQ paradigms once on (epsilon = 0)
    laplace_method = LaplaceCRLBMethod(param_index=PRIMARY_PARAM_INDEX)
    mdn_method = AmortizedMDNMethod(param_index=PRIMARY_PARAM_INDEX, seed=seed).fit(
        syn_train, precomputed_fit=fit_train
    )
    syn_scp_method = SplitConformalMethod(
        name="synthetic_split_conformal", param_index=PRIMARY_PARAM_INDEX, studentized=False
    ).calibrate(syn_cal, precomputed_fit=fit_cal0)
    syn_cqr_method = (
        CQRMethod(name="synthetic_cqr", param_index=PRIMARY_PARAM_INDEX, alpha=alpha, seed=seed)
        .fit_base_quantiles(syn_train, train_fit=fit_train)
        .calibrate(syn_cal, precomputed_fit=fit_cal0)
    )

    # Precompute null residual distribution & thresholds for Experiment 3
    train_sub_fit = fit_two_compartment_nlls(syn_train.y[:600], syn_train.t)
    train_sub_res = analyze_residuals(syn_train.y[:600], syn_train.t, precomputed_fit=train_sub_fit)
    ref_embeddings = residual_embedding(train_sub_res.unit_studentized)

    null_cal_res = analyze_residuals(
        syn_cal.y,
        syn_cal.t,
        precomputed_fit=fit_cal0,
        reference_embeddings=ref_embeddings,
    )
    null_ref_res = analyze_residuals(
        syn_null_ref.y,
        syn_null_ref.t,
        precomputed_fit=fit_null_ref,
        reference_embeddings=ref_embeddings,
    )

    alpha_diag = 0.05
    thr_lb_95 = float(np.quantile(null_cal_res.ljung_box_q, 1.0 - alpha_diag))
    thr_wit_95 = float(np.quantile(null_cal_res.mmd_witness_score, 1.0 - alpha_diag))
    thr_rms_95 = float(np.quantile(null_cal_res.sigma_rms, 1.0 - alpha_diag))

    theory_results: dict[str, dict[str, Any]] = {}
    exp1_results: dict[str, dict[str, Any]] = {}
    exp2_results: dict[str, dict[str, Any]] = {}
    exp3_results: dict[str, dict[str, Any]] = {}
    exp4_results: dict[str, dict[str, Any]] = {}
    rng_exp4 = np.random.default_rng(seed + 40000)

    for fam in FAMILIES:
        theory_results[fam] = {}
        exp1_results[fam] = {}
        exp2_results[fam] = {}
        exp3_results[fam] = {}
        exp4_results[fam] = {}

        baseline_oracle_width_scp: float | None = None
        baseline_oracle_width_cqr: float | None = None

        for eps in EPSILON_GRID:
            eps_key = f"{eps:.2f}"
            cfg = DGPConfig(family=fam, epsilon=eps, sigma0=sigma0)

            # --- Analytical Theory ---
            th_summary = analytical_error_decomposition(
                cfg,
                alpha=alpha,
                param_index=PRIMARY_PARAM_INDEX,
                n_quad=n_theory_quad,
                seed=seed + int(round(eps * 1000)),
            )
            theory_results[fam][eps_key] = asdict(th_summary)

            # --- Generate Test Cohort from P_true(epsilon) ---
            test_ds = generate_dataset(n_test, cfg, rng)
            fit_test = fit_two_compartment_nlls(test_ds.y, test_ds.t)
            truth_r1 = test_ds.theta_true[:, PRIMARY_PARAM_INDEX]

            # Empirical bias-variance split on test cohort
            theta_star_test = pseudo_true_projection(test_ds.mu_true, test_ds.t, theta_init=test_ds.theta_true)
            r1_star = theta_star_test[:, PRIMARY_PARAM_INDEX]
            r1_hat = fit_test.theta_hat[:, PRIMARY_PARAM_INDEX]
            emp_mse = float(np.mean((r1_hat - truth_r1) ** 2))
            emp_sq_bias = float(np.mean((r1_star - truth_r1) ** 2))
            emp_var = float(np.mean((r1_hat - r1_star) ** 2))

            # --- Experiment 1: Synthetic-to-Real Calibration Collapse ---
            p_lap = laplace_method.predict(test_ds.y, test_ds.t, alpha=alpha, precomputed_fit=fit_test)
            p_mdn = mdn_method.predict(test_ds.y, test_ds.t, alpha=alpha, precomputed_fit=fit_test)
            p_scp = syn_scp_method.predict(test_ds.y, test_ds.t, alpha=alpha, precomputed_fit=fit_test)
            p_cqr = syn_cqr_method.predict(test_ds.y, test_ds.t, precomputed_fit=fit_test)

            exp1_results[fam][eps_key] = {
                "epsilon": eps,
                "empirical_mse": emp_mse,
                "empirical_sq_bias": emp_sq_bias,
                "empirical_var": emp_var,
                "methods": {
                    "laplace_crlb": _summarize_interval(p_lap, truth_r1, test_ds.z, rng),
                    "amortized_mdn": _summarize_interval(p_mdn, truth_r1, test_ds.z, rng),
                    "synthetic_split_conformal": _summarize_interval(p_scp, truth_r1, test_ds.z, rng),
                    "synthetic_cqr": _summarize_interval(p_cqr, truth_r1, test_ds.z, rng),
                },
            }

            # --- Experiment 2: Bias-Into-Width Aliasing under Oracle Calibration ---
            cal_oracle_ds = generate_dataset(n_cal_oracle, cfg, rng)
            fit_cal_or = fit_two_compartment_nlls(cal_oracle_ds.y, cal_oracle_ds.t)
            pseudo_labels = generate_oracle_pseudo_labels(cal_oracle_ds, rng)
            oracle_label_rmse = float(
                np.sqrt(np.mean((pseudo_labels[:, PRIMARY_PARAM_INDEX] - cal_oracle_ds.theta_true[:, PRIMARY_PARAM_INDEX]) ** 2))
            )

            or_scp = SplitConformalMethod(
                name="oracle_split_conformal", param_index=PRIMARY_PARAM_INDEX, studentized=False
            ).calibrate(cal_oracle_ds, labels=pseudo_labels, precomputed_fit=fit_cal_or)
            p_or_scp = or_scp.predict(test_ds.y, test_ds.t, alpha=alpha, precomputed_fit=fit_test)

            # Also evaluate Oracle-recalibrated CQR (base quantiles from synthetic model, conformalized on P_true)
            or_cqr = CQRMethod(name="oracle_cqr", param_index=PRIMARY_PARAM_INDEX, alpha=alpha, seed=seed)
            or_cqr._qr_lo = syn_cqr_method._qr_lo
            or_cqr._qr_hi = syn_cqr_method._qr_hi
            or_cqr.calibrate(cal_oracle_ds, labels=pseudo_labels, precomputed_fit=fit_cal_or)
            p_or_cqr = or_cqr.predict(test_ds.y, test_ds.t, precomputed_fit=fit_test)

            sum_or_scp = _summarize_interval(p_or_scp, truth_r1, test_ds.z, rng)
            sum_or_cqr = _summarize_interval(p_or_cqr, truth_r1, test_ds.z, rng)

            if baseline_oracle_width_scp is None:
                baseline_oracle_width_scp = sum_or_scp["median_width"]
                baseline_oracle_width_cqr = sum_or_cqr["median_width"]

            sum_or_scp["width_inflation_factor"] = sum_or_scp["median_width"] / max(baseline_oracle_width_scp, 1e-12)
            sum_or_scp["t1_width_inflation_factor"] = sum_or_scp["tercile_median_width"][0] / max(
                baseline_oracle_width_scp, 1e-12
            )
            sum_or_scp["abs_tercile_gap"] = abs(sum_or_scp["tercile_gap"])
            assert baseline_oracle_width_cqr is not None
            sum_or_cqr["width_inflation_factor"] = sum_or_cqr["median_width"] / max(baseline_oracle_width_cqr, 1e-12)
            sum_or_cqr["t1_width_inflation_factor"] = sum_or_cqr["tercile_median_width"][0] / max(
                baseline_oracle_width_cqr, 1e-12
            )
            sum_or_cqr["abs_tercile_gap"] = abs(sum_or_cqr["tercile_gap"])

            # Fine-grained conditional coverage profile across 5 quintiles of latent z
            q_cuts = np.quantile(test_ds.z, [0.2, 0.4, 0.6, 0.8])
            q_bins = np.digitize(test_ds.z, q_cuts)
            mask_scp = p_or_scp.covered_mask(truth_r1)
            quintile_z_means = [float(np.mean(test_ds.z[q_bins == b])) for b in range(5)]
            quintile_cov_scp = [float(np.mean(mask_scp[q_bins == b])) for b in range(5)]
            quintile_bias_abs = [float(np.mean(np.abs(r1_star[q_bins == b] - truth_r1[q_bins == b]))) for b in range(5)]

            exp2_results[fam][eps_key] = {
                "epsilon": eps,
                "oracle_label_rmse": oracle_label_rmse,
                "oracle_split_conformal": sum_or_scp,
                "oracle_cqr": sum_or_cqr,
                "quintile_z_center": quintile_z_means,
                "quintile_coverage_scp": quintile_cov_scp,
                "quintile_mean_abs_bias": quintile_bias_abs,
            }

            # --- Experiment 3: Residual-Space Orthogonality Diagnostic ---
            test_res = analyze_residuals(
                test_ds.y,
                test_ds.t,
                precomputed_fit=fit_test,
                reference_embeddings=ref_embeddings,
            )

            if eps == 0.0:
                auc_lb = 0.5
                auc_wit = 0.5
                auc_spec = 0.5
                auc_rms = 0.5
            else:
                y_bin = np.concatenate([np.zeros(n_test, dtype=int), np.ones(n_test, dtype=int)])
                auc_lb = float(roc_auc_score(y_bin, np.concatenate([null_ref_res.ljung_box_q, test_res.ljung_box_q])))
                auc_wit = float(
                    roc_auc_score(y_bin, np.concatenate([null_ref_res.mmd_witness_score, test_res.mmd_witness_score]))
                )
                auc_spec = float(
                    roc_auc_score(
                        y_bin, np.concatenate([null_ref_res.spectral_low_ratio, test_res.spectral_low_ratio])
                    )
                )
                auc_rms = float(roc_auc_score(y_bin, np.concatenate([null_ref_res.sigma_rms, test_res.sigma_rms])))

            # High-contamination stratum (z >= 0.50) single-curve detection AUC
            hi_z = test_ds.z >= 0.50
            if eps == 0.0:
                auc_lb_hiz = 0.5
            else:
                y_hiz = np.concatenate([np.zeros(n_test, dtype=int), np.ones(int(np.sum(hi_z)), dtype=int)])
                auc_lb_hiz = float(
                    roc_auc_score(y_hiz, np.concatenate([null_ref_res.ljung_box_q, test_res.ljung_box_q[hi_z]]))
                )

            # Cohort Kernel MMD test + empirical power across 25 deployment batches of size n_batch=120
            mmd_main = kernel_mmd_residual_test(
                test_res.unit_studentized[:200],
                null_cal_res.unit_studentized[:200],
                alpha=alpha_diag,
                n_permutations=250,
                seed=seed + 5000 + int(round(eps * 1000)),
            )
            n_batches = 25
            batch_size = 120
            mmd_rejects = 0
            for b_idx in range(n_batches):
                b_sel = rng.choice(n_test, size=batch_size, replace=False)
                r_sel = rng.choice(n_cal_syn, size=batch_size, replace=False)
                res_b = kernel_mmd_residual_test(
                    test_res.unit_studentized[b_sel],
                    null_cal_res.unit_studentized[r_sel],
                    alpha=alpha_diag,
                    n_permutations=150,
                    seed=seed + 9000 + b_idx,
                )
                if res_b.rejected:
                    mmd_rejects += 1

            exp3_results[fam][eps_key] = {
                "epsilon": eps,
                "single_curve_auc_ljung_box": auc_lb,
                "single_curve_auc_ljung_box_high_z": auc_lb_hiz,
                "single_curve_auc_mmd_witness": auc_wit,
                "single_curve_auc_spectral_ratio": auc_spec,
                "single_curve_auc_naive_rms": auc_rms,
                "tpr_at_5pct_ljung_box": float(np.mean(test_res.ljung_box_q > thr_lb_95)),
                "tpr_at_5pct_mmd_witness": float(np.mean(test_res.mmd_witness_score > thr_wit_95)),
                "tpr_at_5pct_naive_rms": float(np.mean(test_res.sigma_rms > thr_rms_95)),
                "mean_sigma_rms": float(np.mean(test_res.sigma_rms)),
                "mean_sigma_rice": float(np.mean(test_res.sigma_rice)),
                "mean_estimated_misfit_std": float(np.mean(np.sqrt(test_res.estimated_misfit_var))),
                "cohort_mmd2": mmd_main.mmd2,
                "cohort_mmd_pvalue": mmd_main.p_value,
                "cohort_mmd_power_n120": float(mmd_rejects / n_batches),
            }

            # --- Experiment 4: Residual-Stratified (Mondrian) Oracle Calibration ---
            cal_or_res = analyze_residuals(
                cal_oracle_ds.y,
                cal_oracle_ds.t,
                precomputed_fit=fit_cal_or,
            )
            mond_scp = MondrianOracleConformal(
                name="mondrian_oracle_conformal",
                param_index=PRIMARY_PARAM_INDEX,
                n_bins=3,
            ).calibrate(
                cal_oracle_ds,
                labels=pseudo_labels,
                precomputed_fit=fit_cal_or,
                diagnostic_stat=cal_or_res.ljung_box_q,
            )
            p_mond_scp = mond_scp.predict(
                test_ds.y,
                test_ds.t,
                alpha=alpha,
                precomputed_fit=fit_test,
                diagnostic_stat=test_res.ljung_box_q,
            )
            sum_mond_scp = _summarize_interval(p_mond_scp, truth_r1, test_ds.z, rng_exp4)
            z_cuts = np.quantile(test_ds.z, [1.0 / 3.0, 2.0 / 3.0])
            z_bins = np.digitize(test_ds.z, z_cuts)
            sum_mond_scp["tercile_mean_width"] = [float(np.mean(p_mond_scp.width[z_bins == b])) for b in (0, 1, 2)]
            sum_mond_scp["abs_tercile_gap"] = abs(sum_mond_scp["tercile_gap"])
            sum_mond_scp["width_inflation_factor"] = sum_mond_scp["median_width"] / max(baseline_oracle_width_scp, 1e-12)
            sum_mond_scp["t1_width_inflation_factor"] = sum_mond_scp["tercile_median_width"][0] / max(
                baseline_oracle_width_scp, 1e-12
            )
            sum_mond_scp["t1_mean_width_inflation_factor"] = sum_mond_scp["tercile_mean_width"][0] / max(
                baseline_oracle_width_scp, 1e-12
            )
            sum_mond_scp["t1_wif_reduction_factor"] = sum_or_scp["width_inflation_factor"] / max(
                sum_mond_scp["t1_width_inflation_factor"], 1e-12
            )
            sum_mond_scp["stratum_cutpoints"] = mond_scp.cutpoints.tolist()
            sum_mond_scp["stratum_widths"] = (2.0 * mond_scp.stratum_quantiles(alpha=alpha)).tolist()
            q_strata_test = mond_scp.assign_strata(test_res.ljung_box_q)
            mask_mond = p_mond_scp.covered_mask(truth_r1)
            sum_mond_scp["stratum_coverage"] = [float(np.mean(mask_mond[q_strata_test == b])) for b in range(3)]
            quintile_cov_mond = [float(np.mean(mask_mond[q_bins == b])) for b in range(5)]

            exp4_results[fam][eps_key] = {
                "epsilon": eps,
                "n_bins": 3,
                "mondrian_oracle_conformal": sum_mond_scp,
                "quintile_z_center": quintile_z_means,
                "quintile_coverage_mondrian": quintile_cov_mond,
            }

    # --- Experiment 3 Control: Aleatoric White-Noise Inflation Stress Test (epsilon = 0) ---
    white_noise_controls: dict[str, Any] = {}
    for mult in (1.0, 2.0, 3.0):
        wn_cfg = DGPConfig(family="three_compartment", epsilon=0.0, sigma0=mult * sigma0)
        wn_ds = generate_dataset(n_test, wn_cfg, rng)
        wn_fit = fit_two_compartment_nlls(wn_ds.y, wn_ds.t)
        wn_res = analyze_residuals(
            wn_ds.y,
            wn_ds.t,
            precomputed_fit=wn_fit,
            reference_embeddings=ref_embeddings,
        )

        # Batch MMD false-positive rate across 25 batches of size 120
        wn_mmd_rejects = 0
        for b_idx in range(25):
            b_sel = rng.choice(n_test, size=120, replace=False)
            r_sel = rng.choice(n_cal_syn, size=120, replace=False)
            res_b = kernel_mmd_residual_test(
                wn_res.unit_studentized[b_sel],
                null_cal_res.unit_studentized[r_sel],
                alpha=alpha_diag,
                n_permutations=150,
                seed=seed + 15000 + int(mult * 100) + b_idx,
            )
            if res_b.rejected:
                wn_mmd_rejects += 1

        wn_mmd_main = kernel_mmd_residual_test(
            wn_res.unit_studentized[:200],
            null_cal_res.unit_studentized[:200],
            alpha=alpha_diag,
            n_permutations=250,
            seed=seed + 16000 + int(mult * 100),
        )

        white_noise_controls[f"{mult:.1f}x"] = {
            "noise_multiplier": mult,
            "true_sigma": mult * sigma0,
            "mean_sigma_rms": float(np.mean(wn_res.sigma_rms)),
            "mean_sigma_rice": float(np.mean(wn_res.sigma_rice)),
            "fpr_ljung_box_5pct": float(np.mean(wn_res.ljung_box_q > thr_lb_95)),
            "fpr_mmd_witness_5pct": float(np.mean(wn_res.mmd_witness_score > thr_wit_95)),
            "fpr_naive_rms_5pct": float(np.mean(wn_res.sigma_rms > thr_rms_95)),
            "cohort_mmd2": wn_mmd_main.mmd2,
            "cohort_mmd_pvalue": wn_mmd_main.p_value,
            "cohort_mmd_fpr_n120": float(wn_mmd_rejects / 25.0),
        }

    # --- Experiment 5: Experimental Physical 1H NMR CPMG T2 Relaxometry Benchmark ---
    phys_results = run_physical_cpmg_benchmark(
        alpha=alpha,
        diagnostic_alpha=alpha_diag,
        seed=seed,
    )

    elapsed = time.time() - t_start

    return {
        "metadata": {
            "project": "Procrustes",
            "seed": seed,
            "alpha": alpha,
            "nominal_coverage": 1.0 - alpha,
            "diagnostic_alpha": alpha_diag,
            "sigma0": sigma0,
            "n_sensors": 64,
            "t_min": 0.01,
            "t_max": 12.0,
            "n_train": n_train,
            "n_cal_syn": n_cal_syn,
            "n_cal_oracle": n_cal_oracle,
            "n_test": n_test,
            "n_theory_quad": n_theory_quad,
            "families": list(FAMILIES),
            "epsilon_grid": list(EPSILON_GRID),
            "runtime_seconds": round(elapsed, 2),
        },
        "illustrative_mechanism": _build_illustrative_mechanism(sigma0=sigma0),
        "theory": theory_results,
        "experiment1_calibration_collapse": exp1_results,
        "experiment2_oracle_aliasing": exp2_results,
        "experiment3_residual_diagnostic": {
            "thresholds_95": {
                "ljung_box_q": thr_lb_95,
                "mmd_witness": thr_wit_95,
                "naive_sigma_rms": thr_rms_95,
            },
            "by_family": exp3_results,
            "white_noise_stress_test": white_noise_controls,
        },
        "experiment4_mondrian_conformal": exp4_results,
        "experiment5_physical_benchmark": phys_results,
    }
