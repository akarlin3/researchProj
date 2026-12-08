"""Experimental physical relaxometry benchmark on laboratory 1H NMR CPMG T2 echo trains.

Audits 1-compartment mono-exponential model reduction versus 2-compartment bi-exponential
expansion across 33 real porous-rock and surface-scanner 1H NMR CPMG echo trains (261
64-echo observation windows; Costabel et al., 2023, DOI 10.1088/1361-6501/ac9800; BGR/RWTH
laboratory relaxometry suite) using:
  1. Model-free Rice second-difference noise separation vs. simultaneous quadrature-coil
     thermal noise recordings.
  2. Per-curve studentized Ljung-Box Q_LB(tilde{r}_i) and cohort RBF-Kernel MMD against
     leverage-projected hardware quadrature noise.
  3. Disjoint-specimen 90% uncertainty intervals comparing Laplace/CRLB, Synthetic Split CP,
     Pooled Held-Out Oracle Split CP, Q_LB-Stratified Mondrian Oracle CP, and 2-Compartment
     Expanded Oracle CP.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from procrustes.diagnostics import kernel_mmd_residual_test, ljung_box_statistic
from procrustes.methods import IntervalPrediction, MondrianOracleConformal, conformal_quantile

DATA_ARCHIVE = Path(__file__).resolve().parent / "data" / "nmr_cpmg_benchmark.npz"


@dataclass
class PhysicalCPMGCohort:
    """Bundled laboratory 1H NMR CPMG T2 relaxometry benchmark cohort."""

    spec_names: np.ndarray            # (33,) specimen identifiers
    spec_raw_echo_counts: np.ndarray  # (33,) raw broadband echo counts
    u: np.ndarray                     # (N, 64) dimensionless window time in [0, 1]
    t_sec: np.ndarray                 # (N, 64) physical echo time in seconds
    y: np.ndarray                     # (N, 64) normalized real-channel CPMG decay
    mu_ref: np.ndarray                # (N, 64) broadband multi-exponential reference signal
    r1_ora: np.ndarray                # (N,) dimensionless slow reference relaxation rate
    w_fast: np.ndarray                # (N,) active fast micropore/bound-water fraction
    spec_idx: np.ndarray              # (N,) parent specimen index in [0, 32]
    start_frac: np.ndarray            # (N,) pre-delay gate fraction
    has_quad: np.ndarray              # (N,) whether hardware quadrature channel is present
    quad: np.ndarray                  # (N, 64) normalized imaginary quadrature coil noise


def load_physical_cpmg_cohort(archive_path: Path | None = None) -> PhysicalCPMGCohort:
    """Load the offline laboratory 1H NMR CPMG relaxometry archive."""
    p = DATA_ARCHIVE if archive_path is None else Path(archive_path)
    with np.load(p, allow_pickle=False) as d:
        return PhysicalCPMGCohort(
            spec_names=d["spec_names"],
            spec_raw_echo_counts=d["spec_raw_echo_counts"],
            u=d["u"].astype(float),
            t_sec=d["t_sec"].astype(float),
            y=d["y"].astype(float),
            mu_ref=d["mu_ref"].astype(float),
            r1_ora=d["r1_ora"].astype(float),
            w_fast=d["w_fast"].astype(float),
            spec_idx=d["spec_idx"].astype(int),
            start_frac=d["start_frac"].astype(float),
            has_quad=d["has_quad"].astype(bool),
            quad=d["quad"].astype(float),
        )


def _wilson_ci(k: int, n: int, z_crit: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z_crit ** 2) / n
    center = (p + (z_crit ** 2) / (2.0 * n)) / denom
    half = (z_crit * np.sqrt((p * (1.0 - p) + (z_crit ** 2) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def _summarize_physical_interval(
    pred: IntervalPrediction,
    truth: np.ndarray,
    w_fast_test: np.ndarray,
    baseline_width: float,
) -> dict[str, Any]:
    mask = pred.covered_mask(truth)
    n_tot = len(truth)
    k_cov = int(np.sum(mask))
    ci_lo, ci_hi = _wilson_ci(k_cov, n_tot)

    cuts = np.quantile(w_fast_test, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.digitize(w_fast_test, cuts)
    t_cov = [float(np.mean(mask[bins == b])) for b in (0, 1, 2)]
    t_med_w = [float(np.median(pred.width[bins == b])) for b in (0, 1, 2)]
    t_mean_w = [float(np.mean(pred.width[bins == b])) for b in (0, 1, 2)]
    gap = float(t_cov[0] - t_cov[2])

    med_w = float(np.median(pred.width))
    b_denom = max(baseline_width, 1e-12)
    return {
        "coverage": float(k_cov / n_tot),
        "coverage_ci_lo": ci_lo,
        "coverage_ci_hi": ci_hi,
        "median_width": med_w,
        "mean_width": float(np.mean(pred.width)),
        "width_inflation_factor": med_w / b_denom,
        "t1_median_width": t_med_w[0],
        "t1_width_inflation_factor": t_med_w[0] / b_denom,
        "t1_mean_width_inflation_factor": t_mean_w[0] / b_denom,
        "tercile_coverage": t_cov,
        "tercile_median_width": t_med_w,
        "tercile_gap": gap,
        "abs_tercile_gap": abs(gap),
        "rmse": float(np.sqrt(np.mean((pred.point - truth) ** 2))),
    }


def run_physical_cpmg_benchmark(
    alpha: float = 0.10,
    diagnostic_alpha: float = 0.05,
    seed: int = 20261111,
) -> dict[str, Any]:
    """Audit 1-compartment vs. 2-compartment reduction on real laboratory 1H NMR CPMG curves."""
    cohort = load_physical_cpmg_cohort()
    rng = np.random.default_rng(seed + 70000)

    n_win, m_cnt = cohort.y.shape
    dof_1c = max(m_cnt - 2, 1)
    dof_2c = max(m_cnt - 4, 1)

    c1_hat = np.empty(n_win, dtype=float)
    r1_hat_1c = np.empty(n_win, dtype=float)
    se_1c = np.empty(n_win, dtype=float)
    rms_1c = np.empty(n_win, dtype=float)
    rice_1c = np.empty(n_win, dtype=float)
    qlb_1c = np.empty(n_win, dtype=float)
    tan_frac_1c = np.empty(n_win, dtype=float)
    unit_res_1c = np.empty((n_win, m_cnt), dtype=float)
    rice_stud_1c = np.empty((n_win, m_cnt), dtype=float)

    a1_hat_2c = np.empty(n_win, dtype=float)
    r1_hat_2c = np.empty(n_win, dtype=float)
    a2_hat_2c = np.empty(n_win, dtype=float)
    r2_hat_2c = np.empty(n_win, dtype=float)
    se_2c = np.empty(n_win, dtype=float)
    rms_2c = np.empty(n_win, dtype=float)
    rice_2c = np.empty(n_win, dtype=float)
    qlb_2c = np.empty(n_win, dtype=float)
    unit_res_2c = np.empty((n_win, m_cnt), dtype=float)
    rice_stud_2c = np.empty((n_win, m_cnt), dtype=float)

    null_1c_list: list[np.ndarray] = []
    null_2c_list: list[np.ndarray] = []
    quad_sigma_list: list[float] = []
    rice_dual_list: list[float] = []

    starts_2c = [
        np.array([0.70, 1.50, 0.30, 12.0], dtype=float),
        np.array([0.95, 1.50, 0.05, 20.0], dtype=float),
        np.array([0.45, 1.50, 0.55, 8.0], dtype=float),
    ]

    for i in range(n_win):
        u = cohort.u[i]
        yw = cohort.y[i]
        muref = cohort.mu_ref[i]

        # 1. Reduced 1-compartment mono-exponential fit: f_1c(u; c1, r1) = c1 * exp(-r1 * u)
        res1 = least_squares(
            lambda p: p[0] * np.exp(-p[1] * u) - yw,
            np.array([1.0, 1.5], dtype=float),
            jac=lambda p: np.column_stack([np.exp(-p[1] * u), -p[0] * u * np.exp(-p[1] * u)]),
            bounds=([0.10, 0.05], [2.50, 30.0]),
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=200,
        )
        c1_i, r1_i = float(res1.x[0]), float(res1.x[1])
        e1 = yw - c1_i * np.exp(-r1_i * u)
        j1 = np.column_stack([np.exp(-r1_i * u), -c1_i * u * np.exp(-r1_i * u)])
        p1_inv = np.linalg.inv(j1.T @ j1 + 1e-10 * np.eye(2))
        h1 = np.sum(j1 * (j1 @ p1_inv), axis=1)
        lev1 = e1 / np.sqrt(np.maximum(1.0 - h1, 1e-4))
        u1 = lev1 / max(float(np.sqrt(np.mean(lev1 ** 2))), 1e-12)
        d2_1 = e1[2:] - 2.0 * e1[1:-1] + e1[:-2]
        sig_rice_1 = float(np.sqrt(max(np.mean(d2_1 ** 2) / 6.0, 1e-20)))
        s2_1 = float(np.dot(e1, e1)) / dof_1c

        c1_hat[i] = c1_i
        r1_hat_1c[i] = r1_i
        se_1c[i] = float(np.sqrt(max(s2_1 * p1_inv[1, 1], 1e-16)))
        rms_1c[i] = float(np.sqrt(s2_1))
        rice_1c[i] = sig_rice_1
        qlb_1c[i] = float(ljung_box_statistic(u1, max_lag=8))
        unit_res_1c[i] = u1
        rice_stud_1c[i] = e1 / max(sig_rice_1, 1e-8)

        # Tangent-space energy share of 1-compartment discrepancy around slow mode
        c0_slow = 1.0 - cohort.w_fast[i]
        dmu = muref - c0_slow * np.exp(-cohort.r1_ora[i] * u)
        dmu_energy = float(np.dot(dmu, dmu))
        if dmu_energy > 1e-8:
            j0 = np.column_stack([np.exp(-cohort.r1_ora[i] * u), -c0_slow * u * np.exp(-cohort.r1_ora[i] * u)])
            u_svd, _, _ = np.linalg.svd(j0, full_matrices=False)
            tan_part = u_svd @ (u_svd.T @ dmu)
            tan_frac_1c[i] = float(np.dot(tan_part, tan_part)) / dmu_energy
        else:
            tan_frac_1c[i] = 0.0

        # 2. Expanded 2-compartment bi-exponential fit: f_2c(u) = a1 exp(-r1 u) + a2 exp(-r2 u), r2 = 4*r1 + dr
        def _resid_2c(p: np.ndarray) -> np.ndarray:
            a1p, r1p, a2p, dr = p
            r2p = 4.0 * r1p + dr
            return a1p * np.exp(-r1p * u) + a2p * np.exp(-r2p * u) - yw

        best2 = None
        for x0 in starts_2c:
            rt = least_squares(
                _resid_2c,
                x0,
                bounds=([0.05, 0.05, 0.0, 2.0], [1.40, 12.0, 1.40, 200.0]),
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
                max_nfev=300,
            )
            if best2 is None or rt.cost < best2.cost:
                best2 = rt
        assert best2 is not None
        a1_i, r1_2i, a2_i, dr_i = (float(v) for v in best2.x)
        r2_2i = 4.0 * r1_2i + dr_i
        e2 = yw - (a1_i * np.exp(-r1_2i * u) + a2_i * np.exp(-r2_2i * u))
        j2 = np.column_stack(
            [
                np.exp(-r1_2i * u),
                -a1_i * u * np.exp(-r1_2i * u),
                np.exp(-r2_2i * u),
                -a2_i * u * np.exp(-r2_2i * u),
            ]
        )
        p2_inv = np.linalg.inv(j2.T @ j2 + 1e-6 * np.eye(4))
        h2 = np.sum(j2 * (j2 @ p2_inv), axis=1)
        lev2 = e2 / np.sqrt(np.maximum(1.0 - h2, 1e-4))
        u2 = lev2 / max(float(np.sqrt(np.mean(lev2 ** 2))), 1e-12)
        d2_2 = e2[2:] - 2.0 * e2[1:-1] + e2[:-2]
        sig_rice_2 = float(np.sqrt(max(np.mean(d2_2 ** 2) / 6.0, 1e-20)))
        s2_2 = float(np.dot(e2, e2)) / dof_2c

        a1_hat_2c[i] = a1_i
        r1_hat_2c[i] = r1_2i
        a2_hat_2c[i] = a2_i
        r2_hat_2c[i] = r2_2i
        se_2c[i] = float(np.sqrt(max(s2_2 * p2_inv[1, 1], 1e-16)))
        rms_2c[i] = float(np.sqrt(s2_2))
        rice_2c[i] = sig_rice_2
        qlb_2c[i] = float(ljung_box_statistic(u2, max_lag=8))
        unit_res_2c[i] = u2
        rice_stud_2c[i] = e2 / max(sig_rice_2, 1e-8)

        # 3. Leverage-projected hardware quadrature-channel thermal noise null
        if cohort.has_quad[i]:
            qw = cohort.quad[i]
            quad_sigma_list.append(float(np.std(qw)))
            rice_dual_list.append(sig_rice_1)

            qp1 = (qw - j1 @ (p1_inv @ (j1.T @ qw))) / np.sqrt(np.maximum(1.0 - h1, 1e-4))
            null_1c_list.append(qp1 / max(float(np.sqrt(np.mean(qp1 ** 2))), 1e-12))

            qp2 = (qw - j2 @ (p2_inv @ (j2.T @ qw))) / np.sqrt(np.maximum(1.0 - h2, 1e-4))
            null_2c_list.append(qp2 / max(float(np.sqrt(np.mean(qp2 ** 2))), 1e-12))

    null_1c = np.asarray(null_1c_list, dtype=float)
    null_2c = np.asarray(null_2c_list, dtype=float)
    qlb_null_1c = ljung_box_statistic(null_1c, max_lag=8)
    qlb_null_2c = ljung_box_statistic(null_2c, max_lag=8)
    thr_qlb_1c = float(np.quantile(qlb_null_1c, 1.0 - diagnostic_alpha))
    thr_qlb_2c = float(np.quantile(qlb_null_2c, 1.0 - diagnostic_alpha))

    mmd_1c = kernel_mmd_residual_test(
        unit_res_1c,
        null_1c,
        alpha=diagnostic_alpha,
        n_permutations=250,
        seed=seed + 71000,
    )
    mmd_2c = kernel_mmd_residual_test(
        unit_res_2c,
        null_2c,
        alpha=diagnostic_alpha,
        n_permutations=250,
        seed=seed + 72000,
    )

    n_batches = 25
    batch_size = 60
    rej_1c = 0
    rej_2c = 0
    for b_idx in range(n_batches):
        s_obs = rng.choice(n_win, size=batch_size, replace=False)
        s_nul = rng.choice(len(null_1c), size=batch_size, replace=False)
        if kernel_mmd_residual_test(
            unit_res_1c[s_obs],
            null_1c[s_nul],
            alpha=diagnostic_alpha,
            n_permutations=150,
            seed=seed + 73000 + b_idx,
        ).rejected:
            rej_1c += 1
        if kernel_mmd_residual_test(
            unit_res_2c[s_obs],
            null_2c[s_nul],
            alpha=diagnostic_alpha,
            n_permutations=150,
            seed=seed + 74000 + b_idx,
        ).rejected:
            rej_2c += 1

    # Strictly disjoint physical-specimen split (even specimens -> calibration, odd -> test)
    cal_mask = (cohort.spec_idx % 2) == 0
    test_mask = ~cal_mask
    truth_cal = cohort.r1_ora[cal_mask]
    truth_test = cohort.r1_ora[test_mask]
    wf_test = cohort.w_fast[test_mask]

    # Synthetic 1-compartment Split CP calibrated at matched Rice noise floor
    syn_scores = np.empty(int(np.sum(cal_mask)), dtype=float)
    for k_idx, i in enumerate(np.flatnonzero(cal_mask)):
        u = cohort.u[i]
        y_syn = np.exp(-cohort.r1_ora[i] * u) + rng.normal(0.0, rice_1c[i], size=m_cnt)
        rs = least_squares(
            lambda p: p[0] * np.exp(-p[1] * u) - y_syn,
            np.array([1.0, cohort.r1_ora[i]], dtype=float),
            bounds=([0.10, 0.05], [2.50, 30.0]),
            max_nfev=150,
        )
        syn_scores[k_idx] = abs(float(rs.x[1]) - cohort.r1_ora[i])
    q_syn_1c = conformal_quantile(syn_scores, alpha=alpha)
    base_width_1c = 2.0 * q_syn_1c

    # (1) 1-Comp Parametric Laplace / CRLB
    t_crit_1c = float(student_t.ppf(1.0 - 0.5 * alpha, df=dof_1c))
    pred_lap_1c = IntervalPrediction(
        method="laplace_1c",
        alpha=alpha,
        param_index=0,
        point=r1_hat_1c[test_mask],
        lower=r1_hat_1c[test_mask] - t_crit_1c * se_1c[test_mask],
        upper=r1_hat_1c[test_mask] + t_crit_1c * se_1c[test_mask],
    )

    # (2) 1-Comp Synthetic Split Conformal
    pred_syn_1c = IntervalPrediction(
        method="synthetic_scp_1c",
        alpha=alpha,
        param_index=0,
        point=r1_hat_1c[test_mask],
        lower=r1_hat_1c[test_mask] - q_syn_1c,
        upper=r1_hat_1c[test_mask] + q_syn_1c,
    )

    # (3) 1-Comp Pooled Held-Out Oracle Split Conformal
    q_pool_1c = conformal_quantile(np.abs(r1_hat_1c[cal_mask] - truth_cal), alpha=alpha)
    pred_pool_1c = IntervalPrediction(
        method="pooled_oracle_scp_1c",
        alpha=alpha,
        param_index=0,
        point=r1_hat_1c[test_mask],
        lower=r1_hat_1c[test_mask] - q_pool_1c,
        upper=r1_hat_1c[test_mask] + q_pool_1c,
    )

    # (4) 1-Comp Q_LB-Stratified Mondrian Oracle Conformal (K = 3 terciles)
    mond_1c = MondrianOracleConformal(name="mondrian_oracle_scp_1c", n_bins=3).calibrate_from_arrays(
        point_cal=r1_hat_1c[cal_mask],
        target_cal=truth_cal,
        diagnostic_stat=qlb_1c[cal_mask],
    )
    pred_mond_1c = mond_1c.predict_from_arrays(
        point_test=r1_hat_1c[test_mask],
        diagnostic_stat=qlb_1c[test_mask],
        alpha=alpha,
    )

    # (5) 2-Comp Expanded Oracle Split Conformal
    q_pool_2c = conformal_quantile(np.abs(r1_hat_2c[cal_mask] - truth_cal), alpha=alpha)
    pred_pool_2c = IntervalPrediction(
        method="expanded_oracle_scp_2c",
        alpha=alpha,
        param_index=0,
        point=r1_hat_2c[test_mask],
        lower=r1_hat_2c[test_mask] - q_pool_2c,
        upper=r1_hat_2c[test_mask] + q_pool_2c,
    )

    # (6) 2-Comp Expanded Mondrian Oracle Conformal
    mond_2c = MondrianOracleConformal(name="expanded_mondrian_scp_2c", n_bins=3).calibrate_from_arrays(
        point_cal=r1_hat_2c[cal_mask],
        target_cal=truth_cal,
        diagnostic_stat=qlb_2c[cal_mask],
    )
    pred_mond_2c = mond_2c.predict_from_arrays(
        point_test=r1_hat_2c[test_mask],
        diagnostic_stat=qlb_2c[test_mask],
        alpha=alpha,
    )

    sum_lap_1c = _summarize_physical_interval(pred_lap_1c, truth_test, wf_test, base_width_1c)
    sum_syn_1c = _summarize_physical_interval(pred_syn_1c, truth_test, wf_test, base_width_1c)
    sum_pool_1c = _summarize_physical_interval(pred_pool_1c, truth_test, wf_test, base_width_1c)
    sum_mond_1c = _summarize_physical_interval(pred_mond_1c, truth_test, wf_test, base_width_1c)
    sum_mond_1c["stratum_cutpoints"] = mond_1c.cutpoints.tolist()
    sum_mond_1c["stratum_widths"] = (2.0 * mond_1c.stratum_quantiles(alpha=alpha)).tolist()
    test_q_strata_1c = mond_1c.assign_strata(qlb_1c[test_mask])
    mask_m1 = pred_mond_1c.covered_mask(truth_test)
    sum_mond_1c["stratum_coverage"] = [float(np.mean(mask_m1[test_q_strata_1c == b])) for b in range(3)]
    sum_mond_1c["t1_wif_reduction_factor"] = sum_pool_1c["t1_width_inflation_factor"] / max(
        sum_mond_1c["t1_width_inflation_factor"], 1e-12
    )

    sum_pool_2c = _summarize_physical_interval(pred_pool_2c, truth_test, wf_test, base_width_1c)
    sum_mond_2c = _summarize_physical_interval(pred_mond_2c, truth_test, wf_test, base_width_1c)
    sum_mond_2c["stratum_widths"] = (2.0 * mond_2c.stratum_quantiles(alpha=alpha)).tolist()

    # Representative specimen for Figure 4A: Berea sandstone (Costabel2023_Ber1_CoS, full gate start_frac=0.0)
    rep_candidates = np.flatnonzero((cohort.spec_names[cohort.spec_idx] == "Costabel2023_Ber1_CoS") & (cohort.start_frac == 0.0))
    rep_i = int(rep_candidates[0]) if rep_candidates.size > 0 else 0
    u_rep = cohort.u[rep_i]
    fit_curve_1c = c1_hat[rep_i] * np.exp(-r1_hat_1c[rep_i] * u_rep)
    fit_curve_2c = a1_hat_2c[rep_i] * np.exp(-r1_hat_2c[rep_i] * u_rep) + a2_hat_2c[rep_i] * np.exp(
        -r2_hat_2c[rep_i] * u_rep
    )

    return {
        "dataset": {
            "n_specimens": int(len(cohort.spec_names)),
            "n_windows": int(n_win),
            "n_sensors": int(m_cnt),
            "n_cal": int(np.sum(cal_mask)),
            "n_test": int(np.sum(test_mask)),
            "n_quad_null": int(len(null_1c)),
            "raw_echo_min": int(np.min(cohort.spec_raw_echo_counts)),
            "raw_echo_max": int(np.max(cohort.spec_raw_echo_counts)),
            "w_fast_min": float(np.min(cohort.w_fast)),
            "w_fast_max": float(np.max(cohort.w_fast)),
        },
        "diagnostics": {
            "one_compartment": {
                "mean_sigma_rms": float(np.mean(rms_1c)),
                "mean_sigma_rice": float(np.mean(rice_1c)),
                "median_ljung_box_q": float(np.median(qlb_1c)),
                "mean_ljung_box_q": float(np.mean(qlb_1c)),
                "tpr_ljung_box_5pct": float(np.mean(qlb_1c > thr_qlb_1c)),
                "mean_tangent_energy_fraction": float(np.mean(tan_frac_1c[cohort.w_fast > 0.05])),
                "cohort_mmd2": mmd_1c.mmd2,
                "cohort_mmd_pvalue": mmd_1c.p_value,
                "cohort_mmd_power_n60": float(rej_1c / n_batches),
                "r1_rmse": float(np.sqrt(np.mean((r1_hat_1c - cohort.r1_ora) ** 2))),
            },
            "two_compartment": {
                "mean_sigma_rms": float(np.mean(rms_2c)),
                "mean_sigma_rice": float(np.mean(rice_2c)),
                "median_ljung_box_q": float(np.median(qlb_2c)),
                "mean_ljung_box_q": float(np.mean(qlb_2c)),
                "tpr_ljung_box_5pct": float(np.mean(qlb_2c > thr_qlb_2c)),
                "cohort_mmd2": mmd_2c.mmd2,
                "cohort_mmd_pvalue": mmd_2c.p_value,
                "cohort_mmd_power_n60": float(rej_2c / n_batches),
                "r1_rmse": float(np.sqrt(np.mean((r1_hat_2c - cohort.r1_ora) ** 2))),
                "mmd2_reduction_factor": mmd_1c.mmd2 / max(mmd_2c.mmd2, 1e-12),
            },
            "hardware_quadrature_null": {
                "mean_sigma_quad": float(np.mean(quad_sigma_list)),
                "mean_sigma_rice_dual": float(np.mean(rice_dual_list)),
                "median_ljung_box_q_1c": float(np.median(qlb_null_1c)),
                "median_ljung_box_q_2c": float(np.median(qlb_null_2c)),
            },
        },
        "methods": {
            "baseline_synthetic_width": base_width_1c,
            "laplace_1c": sum_lap_1c,
            "synthetic_scp_1c": sum_syn_1c,
            "pooled_oracle_scp_1c": sum_pool_1c,
            "mondrian_oracle_scp_1c": sum_mond_1c,
            "expanded_oracle_scp_2c": sum_pool_2c,
            "expanded_mondrian_scp_2c": sum_mond_2c,
        },
        "illustrative_specimen": {
            "specimen_name": str(cohort.spec_names[cohort.spec_idx[rep_i]]),
            "u": u_rep.tolist(),
            "t_ms": (1e3 * cohort.t_sec[rep_i]).tolist(),
            "y": cohort.y[rep_i].tolist(),
            "fit_1c": fit_curve_1c.tolist(),
            "fit_2c": fit_curve_2c.tolist(),
            "rice_stud_1c": rice_stud_1c[rep_i].tolist(),
            "rice_stud_2c": rice_stud_2c[rep_i].tolist(),
            "r1_ora": float(cohort.r1_ora[rep_i]),
            "r1_hat_1c": float(r1_hat_1c[rep_i]),
            "r1_hat_2c": float(r1_hat_2c[rep_i]),
            "w_fast": float(cohort.w_fast[rep_i]),
            "qlb_1c": float(qlb_1c[rep_i]),
            "qlb_2c": float(qlb_2c[rep_i]),
        },
        "cohort_arrays": {
            "w_fast": cohort.w_fast.tolist(),
            "qlb_1c": qlb_1c.tolist(),
            "qlb_2c": qlb_2c.tolist(),
            "qlb_null_1c": qlb_null_1c.tolist(),
            "sigma_rms_1c": rms_1c.tolist(),
            "sigma_rms_2c": rms_2c.tolist(),
            "sigma_rice_1c": rice_1c.tolist(),
        },
    }
