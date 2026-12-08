r"""Deterministic Monte Carlo Experiments and Automated Figure Generation for Project Levy.

Executes all three core scientific experiments with deterministic explicit seeding
(``SEED = 20261111``, ``N = 5,000`` realizations per grid point):

- **Experiment 1 (The ``b_max`` Identifiability Phase Transition)**:
  Analytical Taylor-expansion rank-deficiency / collinearity proof and numerical Rician
  Fisher Information + bounded NLLS / Padé / Log-Linear Monte Carlo sweep across
  ``SNR in {10, 20, 30, 50, 100}`` and ``b_max in {800, 1000, 3000, 5000} s/mm^2``,
  plus true ``alpha in [0.3, 1.0]`` boundary-railing and bias curves.

- **Experiment 2 (Optimal High-``b`` Schedule & SNR Floor)**:
  Exact ``(b_max, SNR)`` phase boundary ``SNR*(b_max)`` required to reduce
  ``CRLB(alpha) < 0.05`` under Rician vs. Gaussian Fisher information, paired with
  empirical hypothesis-testing power for separating subdiffusive tissue (``alpha < 1``)
  from Gaussian diffusion (``alpha = 1``) at controlled 5% Type-I error.

- **Experiment 3 (Conformal / Calibration Audit)**:
  Split-Conformal and Conformalized Quantile Regression (CQR) calibration wrappers
  around the bounded NLLS fractional-order estimator across ``alpha in [0.3, 1.0]``,
  benchmarking marginal and conditional coverage and interval sharpness against the
  theoretical Cramér-Rao lower bound across clinical and high-``b`` schedules.

- **Experiment 4 (Real In-Vivo Multi-Shell Human Brain Subsampling Audit)**:
  Empirical comparison of clinical low-``b`` subsampling (``b <= 1000 s/mm^2``) vs. full
  high-``b`` acquisition (``b <= 3000 s/mm^2``) on open human brain multi-shell DWI data
  (Hansen & Jespersen, *Sci. Data* 2016; ``dipy.data.cfin_multib``) across White Matter,
  Cortical Gray Matter, and Ventricular CSF ROIs for 4-parameter CTRW, 3-parameter CTRW
  (``beta = 1``), and KWW stretched-exponential models.

Also generates publication-quality vector PDFs in ``Levy/figures/``:
  - ``fig1_fim_collinearity.pdf``
  - ``fig2_alpha_railing.pdf``
  - ``fig3_conformal_recovery.pdf``
  - ``fig4_invivo_highb_transition.pdf``
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import estimators, fim, forward, invivo

SEED: int = 20261111
N_REALIZATIONS: int = 5000
SNR_SWEEP: tuple[int, ...] = (10, 20, 30, 50, 100)
SCHEDULE_KEYS: tuple[str, ...] = ("clinical_800", "clinical_1000", "highb_3000", "highb_5000")
ALPHA_GRID: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# Canonical parenchymal tissue ground-truth parameters
CANONICAL_D: float = 0.8e-3       # mm^2/s (parenchymal diffusivity)
CANONICAL_ALPHA: float = 0.75     # subdiffusive fractional order
CANONICAL_BETA: float = 0.85      # CTRW spatial exponent (beta=1.0 for pure time-fractional)
CANONICAL_S0: float = 1.0
CONFORMAL_DELTA: float = 0.10     # 90% nominal coverage (1 - delta = 0.90)


def _child_rngs(master_seed: int, count: int) -> list[np.random.Generator]:
    ss = np.random.SeedSequence(master_seed)
    return [np.random.Generator(np.random.PCG64(s)) for s in ss.spawn(count)]


def _auroc_rank(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC for ``P(score_pos > score_neg)``."""
    all_s = np.concatenate([scores_pos, scores_neg])
    ranks = stats.rankdata(all_s)
    n1 = scores_pos.size
    n0 = scores_neg.size
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - 0.5 * n1 * (n1 + 1.0)
    return float(u1 / (n1 * n0))


# --------------------------------------------------------------------------- #
# Worker Helpers for Parallel Deterministic Grid Execution                    #
# --------------------------------------------------------------------------- #
def _exp1_snr_cell_worker(task: dict[str, Any]) -> dict[str, Any]:
    sched_name = task["schedule"]
    b = forward.ALL_SCHEDULES[sched_name]
    snr = float(task["snr"])
    n_mc = int(task["n_mc"])
    rng = np.random.default_rng(task["seed_entropy"])

    D0 = CANONICAL_D
    a0 = CANONICAL_ALPHA
    b0 = CANONICAL_BETA
    S0 = CANONICAL_S0

    # 1. 4-parameter CTRW: S(b) = S0 * E_alpha(-(b D)^beta)
    S_ctrw4 = forward.ctrw_signal(b, D0, a0, b0, S0, method="exact")
    M_ctrw4 = forward.add_rician_noise(np.tile(S_ctrw4, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fit_ctrw4 = estimators.fit_nlls_batch(b, M_ctrw4, signal_model="ctrw", fixed_beta=None)
    fit_pade4 = estimators.fit_pade_batch(b, M_ctrw4, fixed_beta=None)
    fim_ctrw4 = fim.compute_crlb(b, [D0, a0, b0, S0], snr=snr, noise_model="rician", signal_model="ctrw")

    # 2. 3-parameter time-fractional CTRW (beta = 1.0): S(b) = S0 * E_alpha(-b D)
    S_ctrw3 = forward.ctrw_signal(b, D0, a0, 1.0, S0, method="exact")
    M_ctrw3 = forward.add_rician_noise(np.tile(S_ctrw3, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fit_ctrw3 = estimators.fit_nlls_batch(b, M_ctrw3, signal_model="ctrw", fixed_beta=1.0)
    fit_pade3 = estimators.fit_pade_batch(b, M_ctrw3, fixed_beta=1.0)
    fim_ctrw3 = fim.compute_crlb(
        b, [D0, a0, S0], snr=snr, noise_model="rician", signal_model="ctrw", fixed_beta=1.0
    )

    # 3. 3-parameter KWW stretched-exponential: S(b) = S0 * exp(-(b D)^alpha)
    S_kww = forward.stretched_exponential_signal(b, D0, a0, S0)
    M_kww = forward.add_rician_noise(np.tile(S_kww, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fit_kww = estimators.fit_nlls_batch(b, M_kww, signal_model="kww")
    fit_ll = estimators.fit_log_linear_batch(b, M_kww)
    fim_kww = fim.compute_crlb(b, [D0, a0, S0], snr=snr, noise_model="rician", signal_model="kww")

    def _summarize(fit_obj: estimators.BatchFitResult, diag: fim.FIMDiagnostics | None):
        err = fit_obj.alpha_hat - a0
        out = {
            "alpha_mean": float(np.mean(fit_obj.alpha_hat)),
            "alpha_bias": float(np.mean(err)),
            "alpha_sd": float(np.std(fit_obj.alpha_hat, ddof=1)),
            "alpha_rmse": float(np.sqrt(np.mean(err * err))),
            "railing_upper_rate": fit_obj.railing.alpha_upper_rate,
            "railing_lower_rate": fit_obj.railing.alpha_lower_rate,
            "railing_total_rate": fit_obj.railing.alpha_total_rate,
            "any_param_railed_rate": fit_obj.railing.any_railed_rate,
        }
        if fit_obj.beta_hat is not None:
            out["beta_railing_total_rate"] = fit_obj.railing.beta_total_rate
        if diag is not None:
            out["crlb_se_alpha"] = diag.crlb_alpha
            out["crlb_var_alpha"] = diag.crlb_alpha_var
            out["kappa_scaled"] = diag.kappa_scaled
            out["kappa_raw"] = diag.kappa_raw
            out["rho_alpha_D"] = diag.rho_alpha_D
            out["rho_alpha_beta"] = diag.rho_alpha_beta
            out["cosine_alpha_D"] = diag.cosine_alpha_D
            out["vif_alpha"] = diag.vif_alpha
            out["exceeds_support"] = diag.exceeds_alpha_support
        return out

    return {
        "schedule": sched_name,
        "b_max": float(np.max(b)),
        "snr": int(snr),
        "n_mc": n_mc,
        "ctrw_4p_nlls": _summarize(fit_ctrw4, fim_ctrw4),
        "ctrw_4p_pade": _summarize(fit_pade4, None),
        "ctrw_3p_nlls": _summarize(fit_ctrw3, fim_ctrw3),
        "ctrw_3p_pade": _summarize(fit_pade3, None),
        "kww_nlls": _summarize(fit_kww, fim_kww),
        "kww_loglinear": _summarize(fit_ll, None),
    }


def _exp1_alpha_cell_worker(task: dict[str, Any]) -> dict[str, Any]:
    sched_name = task["schedule"]
    b = forward.ALL_SCHEDULES[sched_name]
    alpha_true = float(task["alpha_true"])
    snr = float(task["snr"])
    n_mc = int(task["n_mc"])
    save_hist = bool(task.get("save_hist", False))
    rng = np.random.default_rng(task["seed_entropy"])

    D0 = CANONICAL_D
    b0 = CANONICAL_BETA
    S0 = CANONICAL_S0

    # 4-param CTRW
    S4 = forward.ctrw_signal(b, D0, alpha_true, b0, S0, method="exact")
    M4 = forward.add_rician_noise(np.tile(S4, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fit4 = estimators.fit_nlls_batch(b, M4, signal_model="ctrw", fixed_beta=None)
    diag4 = fim.compute_crlb(b, [D0, alpha_true, b0, S0], snr=snr, signal_model="ctrw")

    # 3-param CTRW (beta=1.0)
    S3 = forward.ctrw_signal(b, D0, alpha_true, 1.0, S0, method="exact")
    M3 = forward.add_rician_noise(np.tile(S3, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fit3 = estimators.fit_nlls_batch(b, M3, signal_model="ctrw", fixed_beta=1.0)
    diag3 = fim.compute_crlb(b, [D0, alpha_true, S0], snr=snr, signal_model="ctrw", fixed_beta=1.0)

    # 3-param KWW
    Sk = forward.stretched_exponential_signal(b, D0, alpha_true, S0)
    Mk = forward.add_rician_noise(np.tile(Sk, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
    fitk = estimators.fit_nlls_batch(b, Mk, signal_model="kww")
    diagk = fim.compute_crlb(b, [D0, alpha_true, S0], snr=snr, signal_model="kww")

    def _pack(f_obj: estimators.BatchFitResult, dg: fim.FIMDiagnostics):
        err = f_obj.alpha_hat - alpha_true
        d = {
            "alpha_mean": float(np.mean(f_obj.alpha_hat)),
            "alpha_bias": float(np.mean(err)),
            "alpha_sd": float(np.std(f_obj.alpha_hat, ddof=1)),
            "alpha_rmse": float(np.sqrt(np.mean(err * err))),
            "railing_upper_rate": f_obj.railing.alpha_upper_rate,
            "railing_lower_rate": f_obj.railing.alpha_lower_rate,
            "railing_total_rate": f_obj.railing.alpha_total_rate,
            "crlb_se_alpha": dg.crlb_alpha,
        }
        if save_hist:
            counts, edges = np.histogram(f_obj.alpha_hat, bins=36, range=(0.1, 1.0))
            d["hist_counts"] = counts.tolist()
            d["hist_edges"] = [round(float(x), 5) for x in edges]
        return d

    return {
        "schedule": sched_name,
        "b_max": float(np.max(b)),
        "alpha_true": alpha_true,
        "snr": int(snr),
        "ctrw_4p": _pack(fit4, diag4),
        "ctrw_3p": _pack(fit3, diag3),
        "kww": _pack(fitk, diagk),
    }


def _exp2_separation_worker(task: dict[str, Any]) -> dict[str, Any]:
    sched_name = task["schedule"]
    b = forward.ALL_SCHEDULES[sched_name]
    snr = float(task["snr"])
    n_mc = int(task["n_mc"])
    rng = np.random.default_rng(task["seed_entropy"])

    D0 = CANONICAL_D
    S0 = CANONICAL_S0

    results_by_model = {}
    for model_key, sig_model, f_beta in [
        ("ctrw_3p", "ctrw", 1.0),
        ("kww", "kww", None),
    ]:
        # Null H0: Gaussian diffusion (alpha = 1.0)
        if sig_model == "kww":
            S_null = forward.stretched_exponential_signal(b, D0, 1.0, S0)
            S_sub85 = forward.stretched_exponential_signal(b, D0, 0.85, S0)
            S_sub75 = forward.stretched_exponential_signal(b, D0, 0.75, S0)
        else:
            S_null = forward.ctrw_signal(b, D0, 1.0, 1.0, S0, method="exact")
            S_sub85 = forward.ctrw_signal(b, D0, 0.85, 1.0, S0, method="exact")
            S_sub75 = forward.ctrw_signal(b, D0, 0.75, 1.0, S0, method="exact")

        M_null = forward.add_rician_noise(np.tile(S_null, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
        M_85 = forward.add_rician_noise(np.tile(S_sub85, (n_mc, 1)), snr=snr, S0=S0, rng=rng)
        M_75 = forward.add_rician_noise(np.tile(S_sub75, (n_mc, 1)), snr=snr, S0=S0, rng=rng)

        fit_null = estimators.fit_nlls_batch(b, M_null, signal_model=sig_model, fixed_beta=f_beta)
        fit_85 = estimators.fit_nlls_batch(b, M_85, signal_model=sig_model, fixed_beta=f_beta)
        fit_75 = estimators.fit_nlls_batch(b, M_75, signal_model=sig_model, fixed_beta=f_beta)

        # Calibrate exact 5% left-tail critical value on alpha_hat under H0: alpha = 1.0
        # Use randomized tie-breaking only if >=95% of H0 estimates rail identically at 1.0:
        # strictly `< crit_5pct` guarantees empirical Type-I error <= 0.05!
        crit_5pct = float(np.quantile(fit_null.alpha_hat, 0.05))
        if crit_5pct >= 1.0 - 1e-6:
            # Ensure we never reject samples railed at 1.0
            type1 = float(np.mean(fit_null.alpha_hat < 1.0 - 1e-6))
            power_85 = float(np.mean(fit_85.alpha_hat < 1.0 - 1e-6))
            power_75 = float(np.mean(fit_75.alpha_hat < 1.0 - 1e-6))
        else:
            type1 = float(np.mean(fit_null.alpha_hat < crit_5pct))
            power_85 = float(np.mean(fit_85.alpha_hat < crit_5pct))
            power_75 = float(np.mean(fit_75.alpha_hat < crit_5pct))

        auroc_85 = _auroc_rank(-fit_85.alpha_hat, -fit_null.alpha_hat)
        auroc_75 = _auroc_rank(-fit_75.alpha_hat, -fit_null.alpha_hat)

        diag_85 = fim.compute_crlb(b, [D0, 0.85, S0], snr=snr, signal_model=sig_model, fixed_beta=f_beta)
        diag_75 = fim.compute_crlb(b, [D0, 0.75, S0], snr=snr, signal_model=sig_model, fixed_beta=f_beta)

        results_by_model[model_key] = {
            "crit_alpha_05": crit_5pct,
            "empirical_type1": type1,
            "power_alpha_085": power_85,
            "power_alpha_075": power_75,
            "auroc_alpha_085": auroc_85,
            "auroc_alpha_075": auroc_75,
            "crlb_se_alpha_085": diag_85.crlb_alpha,
            "crlb_se_alpha_075": diag_75.crlb_alpha,
        }

    return {
        "schedule": sched_name,
        "b_max": float(np.max(b)),
        "snr": int(snr),
        "n_mc": n_mc,
        **results_by_model,
    }


def _exp3_conformal_worker(task: dict[str, Any]) -> dict[str, Any]:
    sched_name = task["schedule"]
    b = forward.ALL_SCHEDULES[sched_name]
    snr = float(task["snr"])
    n_mc = int(task["n_mc"])
    delta = float(task["delta"])
    eval_alpha_grid = bool(task.get("eval_alpha_grid", False))
    rng = np.random.default_rng(task["seed_entropy"])

    D0 = CANONICAL_D
    S0 = CANONICAL_S0
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * delta))

    out_models = {}
    for model_key, sig_model, f_beta in [
        ("ctrw_3p", "ctrw", 1.0),
        ("kww", "kww", None),
    ]:
        def _sim_cohort(n_pts: int):
            a_true = rng.uniform(0.3, 1.0, size=n_pts)
            # Mild physiological diffusivity variation around D0 (0.65 to 0.95 x 10^-3 mm^2/s)
            D_true = rng.uniform(0.65e-3, 0.95e-3, size=n_pts)
            if sig_model == "kww":
                S_clean = forward.stretched_exponential_signal(
                    b[None, :], D_true[:, None], a_true[:, None], S0
                )
            else:
                z = (b[None, :] * D_true[:, None])
                S_clean, _, _ = forward.mittag_leffler_batch_exact(z, a_true)
                S_clean = S0 * S_clean
            M_noisy = forward.add_rician_noise(S_clean, snr=snr, S0=S0, rng=rng)
            fit = estimators.fit_nlls_batch(b, M_noisy, signal_model=sig_model, fixed_beta=f_beta)
            return a_true, D_true, M_noisy, fit

        a_tr, _, M_tr, fit_tr = _sim_cohort(n_mc)
        a_cal, _, M_cal, fit_cal = _sim_cohort(n_mc)
        a_te, D_te, M_te, fit_te = _sim_cohort(n_mc)

        # 1. Naive plug-in CRLB Wald interval
        w_lo, w_hi = estimators.wald_crlb_alpha_intervals(
            b, fit_te, snr=snr, delta=delta, signal_model=sig_model, fixed_beta=f_beta
        )
        # 2. Split-Conformal interval
        sc_lo, sc_hi, sc_q = estimators.split_conformal_alpha(
            fit_cal.alpha_hat, a_cal, fit_te.alpha_hat, delta=delta
        )
        # 3. CQR interval
        cqr_model = estimators.fit_cqr_alpha(
            b, M_tr, fit_tr, a_tr, M_cal, fit_cal, a_cal, delta=delta
        )
        cqr_lo, cqr_hi = cqr_model.predict_intervals(b, M_te, fit_te)

        # Ideal oracle CRLB width 2 * z_{1-delta/2} * CRLB_se(theta_true), capped at support 0.9
        crlb_widths = []
        # Evaluate on 250 representative draws for exact cohort mean CRLB width
        for j in range(min(400, n_mc)):
            dg = fim.compute_crlb(
                b, [float(D_te[j]), float(a_te[j]), S0], snr=snr, signal_model=sig_model, fixed_beta=f_beta
            )
            crlb_widths.append(min(2.0 * z_crit * dg.crlb_alpha, 0.9))
        mean_crlb_width_clipped = float(np.mean(crlb_widths))
        mean_crlb_width_unclipped = float(
            np.mean([
                2.0 * z_crit * fim.compute_crlb(
                    b, [float(D_te[j]), float(a_te[j]), S0], snr=snr, signal_model=sig_model, fixed_beta=f_beta
                ).crlb_alpha
                for j in range(min(400, n_mc))
            ])
        )

        model_summary: dict[str, Any] = {
            "nominal_coverage": 1.0 - delta,
            "split_conformal_q": sc_q,
            "cqr_q_offset": cqr_model.q_offset,
            "oracle_crlb_width_unclipped": mean_crlb_width_unclipped,
            "oracle_crlb_width_clipped": mean_crlb_width_clipped,
            "wald": estimators.evaluate_intervals(w_lo, w_hi, a_te, delta=delta),
            "split_conformal": estimators.evaluate_intervals(sc_lo, sc_hi, a_te, delta=delta),
            "cqr": estimators.evaluate_intervals(cqr_lo, cqr_hi, a_te, delta=delta),
        }

        if eval_alpha_grid:
            per_alpha = []
            for a_val in ALPHA_GRID:
                a_vec = np.full(n_mc, float(a_val))
                D_vec = rng.uniform(0.65e-3, 0.95e-3, size=n_mc)
                if sig_model == "kww":
                    S_g = forward.stretched_exponential_signal(b[None, :], D_vec[:, None], a_vec[:, None], S0)
                else:
                    S_g, _, _ = forward.mittag_leffler_batch_exact(b[None, :] * D_vec[:, None], a_vec)
                    S_g = S0 * S_g
                M_g = forward.add_rician_noise(S_g, snr=snr, S0=S0, rng=rng)
                fit_g = estimators.fit_nlls_batch(b, M_g, signal_model=sig_model, fixed_beta=f_beta)

                gw_lo, gw_hi = estimators.wald_crlb_alpha_intervals(
                    b, fit_g, snr=snr, delta=delta, signal_model=sig_model, fixed_beta=f_beta
                )
                gsc_lo = np.maximum(fit_g.alpha_hat - sc_q, 0.1)
                gsc_hi = np.minimum(fit_g.alpha_hat + sc_q, 1.0)
                gcqr_lo, gcqr_hi = cqr_model.predict_intervals(b, M_g, fit_g)

                dg_ref = fim.compute_crlb(
                    b, [D0, float(a_val), S0], snr=snr, signal_model=sig_model, fixed_beta=f_beta
                )
                per_alpha.append({
                    "alpha_true": float(a_val),
                    "crlb_se": dg_ref.crlb_alpha,
                    "crlb_width_90": float(2.0 * z_crit * dg_ref.crlb_alpha),
                    "crlb_width_90_clipped": float(min(2.0 * z_crit * dg_ref.crlb_alpha, 0.9)),
                    "wald": estimators.evaluate_intervals(gw_lo, gw_hi, a_vec, delta=delta),
                    "split_conformal": estimators.evaluate_intervals(gsc_lo, gsc_hi, a_vec, delta=delta),
                    "cqr": estimators.evaluate_intervals(gcqr_lo, gcqr_hi, a_vec, delta=delta),
                })
            model_summary["per_alpha_grid"] = per_alpha

        out_models[model_key] = model_summary

    return {
        "schedule": sched_name,
        "b_max": float(np.max(b)),
        "snr": int(snr),
        "n_mc": n_mc,
        **out_models,
    }


def _map_tasks(worker_fn, tasks: list[dict[str, Any]], max_workers: int) -> list[dict[str, Any]]:
    if max_workers <= 1 or len(tasks) <= 1:
        return [worker_fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(worker_fn, tasks))


# --------------------------------------------------------------------------- #
# Main Experiment Orchestrators                                               #
# --------------------------------------------------------------------------- #
def run_experiment1(
    master_ss: np.random.SeedSequence,
    n_mc: int = N_REALIZATIONS,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Run Experiment 1: Low-b Taylor structural collinearity, FIM surface, and boundary railing."""
    theta_4p = [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_BETA, CANONICAL_S0]
    theta_3p = [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0]

    # 1A. Analytical Taylor truncation & collinearity across canonical schedules
    taylor_table = {}
    for name, b in forward.ALL_SCHEDULES.items():
        taylor_table[name] = {
            "b_max": float(np.max(b)),
            **fim.taylor_collinearity_analysis(b, theta_4p),
        }

    # Continuous 1D b_max sweep for collinearity & condition number curves (at SNR = 30)
    bmax_curve_grid = np.linspace(400.0, 5000.0, 38)
    fim_vs_bmax = []
    for bm in bmax_curve_grid:
        b_sched = forward.make_b_schedule(float(bm), n_b=10)
        d4 = fim.compute_crlb(b_sched, theta_4p, snr=30.0, signal_model="ctrw")
        d3 = fim.compute_crlb(b_sched, theta_3p, snr=30.0, signal_model="ctrw", fixed_beta=1.0)
        dk = fim.compute_crlb(b_sched, theta_3p, snr=30.0, signal_model="kww")
        fim_vs_bmax.append({
            "b_max": float(bm),
            "ctrw_4p_kappa_scaled": d4.kappa_scaled,
            "ctrw_4p_kappa_raw": d4.kappa_raw,
            "ctrw_4p_crlb_alpha": d4.crlb_alpha,
            "ctrw_4p_rho_alpha_D": d4.rho_alpha_D,
            "ctrw_4p_rho_alpha_beta": d4.rho_alpha_beta,
            "ctrw_4p_vif_alpha": d4.vif_alpha,
            "ctrw_3p_kappa_scaled": d3.kappa_scaled,
            "ctrw_3p_crlb_alpha": d3.crlb_alpha,
            "ctrw_3p_rho_alpha_D": d3.rho_alpha_D,
            "ctrw_3p_cosine_alpha_D": d3.cosine_alpha_D,
            "kww_kappa_scaled": dk.kappa_scaled,
            "kww_crlb_alpha": dk.crlb_alpha,
            "kww_rho_alpha_D": dk.rho_alpha_D,
        })

    # 2D (b_max, SNR) surface for Figure 1B
    surf_bmax = np.linspace(500.0, 5000.0, 28)
    surf_snr = np.geomspace(8.0, 120.0, 26)
    crlb_surf_ctrw3 = np.empty((surf_snr.size, surf_bmax.size), dtype=float)
    crlb_surf_ctrw4 = np.empty_like(crlb_surf_ctrw3)
    crlb_surf_kww = np.empty_like(crlb_surf_ctrw3)
    for j, bm in enumerate(surf_bmax):
        bs = forward.make_b_schedule(float(bm), n_b=10)
        for i, s_val in enumerate(surf_snr):
            crlb_surf_ctrw3[i, j] = fim.compute_crlb(
                bs, theta_3p, snr=float(s_val), signal_model="ctrw", fixed_beta=1.0
            ).crlb_alpha
            crlb_surf_ctrw4[i, j] = fim.compute_crlb(
                bs, theta_4p, snr=float(s_val), signal_model="ctrw"
            ).crlb_alpha
            crlb_surf_kww[i, j] = fim.compute_crlb(
                bs, theta_3p, snr=float(s_val), signal_model="kww"
            ).crlb_alpha

    # 1B. Monte Carlo SNR x Schedule Sweep (20 grid cells, N = n_mc each)
    ss_1b, ss_1c = master_ss.spawn(2)
    snr_tasks = []
    child_1b = ss_1b.spawn(len(SCHEDULE_KEYS) * len(SNR_SWEEP))
    idx = 0
    for sched in SCHEDULE_KEYS:
        for snr in SNR_SWEEP:
            snr_tasks.append({
                "schedule": sched,
                "snr": snr,
                "n_mc": n_mc,
                "seed_entropy": child_1b[idx],
            })
            idx += 1
    snr_sweep_results = _map_tasks(_exp1_snr_cell_worker, snr_tasks, max_workers=max_workers)

    # 1C. Monte Carlo True-Alpha Railing Sweep across [0.3, 1.0] at SNR = 30 (32 grid cells)
    alpha_tasks = []
    child_1c = ss_1c.spawn(len(SCHEDULE_KEYS) * len(ALPHA_GRID))
    idx = 0
    for sched in SCHEDULE_KEYS:
        for a_val in ALPHA_GRID:
            alpha_tasks.append({
                "schedule": sched,
                "alpha_true": a_val,
                "snr": 30,
                "n_mc": n_mc,
                "save_hist": (abs(a_val - 0.7) < 1e-6),
                "seed_entropy": child_1c[idx],
            })
            idx += 1
    alpha_sweep_results = _map_tasks(_exp1_alpha_cell_worker, alpha_tasks, max_workers=max_workers)

    return {
        "taylor_analysis": taylor_table,
        "fim_vs_bmax_snr30": fim_vs_bmax,
        "surface_2d": {
            "b_max_grid": [round(float(x), 2) for x in surf_bmax],
            "snr_grid": [round(float(x), 3) for x in surf_snr],
            "crlb_alpha_ctrw_3p": crlb_surf_ctrw3.tolist(),
            "crlb_alpha_ctrw_4p": crlb_surf_ctrw4.tolist(),
            "crlb_alpha_kww": crlb_surf_kww.tolist(),
        },
        "mc_snr_schedule_sweep": snr_sweep_results,
        "mc_alpha_railing_sweep": alpha_sweep_results,
    }


def run_experiment2(
    master_ss: np.random.SeedSequence,
    n_mc: int = N_REALIZATIONS,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Run Experiment 2: Exact (b_max, SNR) CRLB < 0.05 phase boundary and subdiffusion power."""
    bmax_dense = np.linspace(500.0, 5000.0, 37)
    phase_curve = []
    for bm in bmax_dense:
        bs = forward.make_b_schedule(float(bm), n_b=10)
        snr_kww_ric = fim.solve_snr_for_target_crlb(
            bs, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
            target_se=0.05, noise_model="rician", signal_model="kww",
        )
        snr_kww_gau = fim.solve_snr_for_target_crlb(
            bs, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
            target_se=0.05, noise_model="gaussian", signal_model="kww",
        )
        snr_ctrw3_ric = fim.solve_snr_for_target_crlb(
            bs, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
            target_se=0.05, noise_model="rician", signal_model="ctrw", fixed_beta=1.0,
        )
        snr_ctrw3_gau = fim.solve_snr_for_target_crlb(
            bs, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
            target_se=0.05, noise_model="gaussian", signal_model="ctrw", fixed_beta=1.0,
        )
        snr_ctrw4_ric = fim.solve_snr_for_target_crlb(
            bs, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_BETA, CANONICAL_S0],
            target_se=0.05, noise_model="rician", signal_model="ctrw",
        )
        phase_curve.append({
            "b_max": float(bm),
            "snr_star_kww_rician": snr_kww_ric,
            "snr_star_kww_gaussian": snr_kww_gau,
            "snr_star_ctrw3_rician": snr_ctrw3_ric,
            "snr_star_ctrw3_gaussian": snr_ctrw3_gau,
            "snr_star_ctrw4_rician": snr_ctrw4_ric,
        })

    # Exact SNR* on canonical schedules
    canonical_phase_table = {}
    for name, b in forward.ALL_SCHEDULES.items():
        canonical_phase_table[name] = {
            "b_max": float(np.max(b)),
            "snr_star_kww_rician": fim.solve_snr_for_target_crlb(
                b, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
                target_se=0.05, noise_model="rician", signal_model="kww",
            ),
            "snr_star_ctrw3_rician": fim.solve_snr_for_target_crlb(
                b, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_S0],
                target_se=0.05, noise_model="rician", signal_model="ctrw", fixed_beta=1.0,
            ),
            "snr_star_ctrw4_rician": fim.solve_snr_for_target_crlb(
                b, [CANONICAL_D, CANONICAL_ALPHA, CANONICAL_BETA, CANONICAL_S0],
                target_se=0.05, noise_model="rician", signal_model="ctrw",
            ),
        }

    # Optimal b_max minimizing Rician SNR* for KWW and CTRW3
    kww_opt = min(phase_curve, key=lambda r: r["snr_star_kww_rician"])
    ctrw3_opt = min(phase_curve, key=lambda r: r["snr_star_ctrw3_rician"])

    # Monte Carlo hypothesis test: subdiffusive (alpha < 1) vs Gaussian (alpha = 1)
    sep_tasks = []
    children = master_ss.spawn(len(SCHEDULE_KEYS) * len(SNR_SWEEP))
    idx = 0
    for sched in SCHEDULE_KEYS:
        for snr in SNR_SWEEP:
            sep_tasks.append({
                "schedule": sched,
                "snr": snr,
                "n_mc": n_mc,
                "seed_entropy": children[idx],
            })
            idx += 1
    separation_sweep = _map_tasks(_exp2_separation_worker, sep_tasks, max_workers=max_workers)

    return {
        "target_crlb_se": 0.05,
        "phase_boundary_curve": phase_curve,
        "canonical_schedule_snr_floor": canonical_phase_table,
        "optimal_kww_schedule": {
            "b_max_opt": kww_opt["b_max"],
            "min_snr_star": kww_opt["snr_star_kww_rician"],
        },
        "optimal_ctrw3_schedule": {
            "b_max_opt": ctrw3_opt["b_max"],
            "min_snr_star": ctrw3_opt["snr_star_ctrw3_rician"],
        },
        "mc_gaussian_separation": separation_sweep,
    }


def run_experiment3(
    master_ss: np.random.SeedSequence,
    n_mc: int = N_REALIZATIONS,
    delta: float = CONFORMAL_DELTA,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Run Experiment 3: Split-Conformal & CQR calibration audit across alpha in [0.3, 1.0]."""
    conformal_snrs = (20, 30, 50)
    tasks = []
    children = master_ss.spawn(len(SCHEDULE_KEYS) * len(conformal_snrs))
    idx = 0
    for sched in SCHEDULE_KEYS:
        for snr in conformal_snrs:
            tasks.append({
                "schedule": sched,
                "snr": snr,
                "n_mc": n_mc,
                "delta": delta,
                "eval_alpha_grid": (snr == 30),
                "seed_entropy": children[idx],
            })
            idx += 1
    audit_cells = _map_tasks(_exp3_conformal_worker, tasks, max_workers=max_workers)
    return {
        "nominal_coverage": 1.0 - delta,
        "delta": delta,
        "alpha_range": [0.3, 1.0],
        "cells": audit_cells,
    }


# --------------------------------------------------------------------------- #
# Publication-Grade Vector PDF Figure Generation                              #
# --------------------------------------------------------------------------- #
def _apply_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def generate_all_figures(metrics: dict[str, Any], figures_dir: Path) -> list[str]:
    """Render ``fig1_fim_collinearity.pdf``, ``fig2_alpha_railing.pdf``, ``fig3_conformal_recovery.pdf``."""
    _apply_pub_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    exp1 = metrics["experiment1"]
    exp2 = metrics["experiment2"]
    exp3 = metrics["experiment3"]

    # ==================== FIGURE 1: FIM Collinearity & CRLB Surface ====================
    fig1, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)

    # Panel A: Dimensionless Condition Number & Collinearity vs b_max
    ax = axes[0]
    fb = exp1["fim_vs_bmax_snr30"]
    bms = np.array([r["b_max"] for r in fb])
    k4 = np.array([r["ctrw_4p_kappa_scaled"] for r in fb])
    k3 = np.array([r["ctrw_3p_kappa_scaled"] for r in fb])
    kk = np.array([r["kww_kappa_scaled"] for r in fb])

    ax.axvspan(400, 1000, color="#FDE8E8", alpha=0.85, label="Clinical $b_{\\max} \\leq 1000$")
    ax.semilogy(bms, k4, color="#B91C1C", lw=2.1, label="4-param CTRW $\\kappa(\\tilde{I})$")
    ax.semilogy(bms, k3, color="#1D4ED8", lw=2.0, ls="-", label="3-param CTRW ($\\beta=1$) $\\kappa(\\tilde{I})$")
    ax.semilogy(bms, kk, color="#047857", lw=1.9, ls="--", label="KWW Stretched-Exp $\\kappa(\\tilde{I})$")
    ax.axvline(1000, color="#991B1B", lw=1.0, ls=":")
    ax.set_xlabel("Maximum $b$-value $b_{\\max}$ (s/mm$^2$)")
    ax.set_ylabel("Scaled FIM Condition Number $\\kappa(\\tilde{I})$")
    ax.set_title("A. Structural Ill-Conditioning vs. $b_{\\max}$")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: 2D CRLB(alpha) Surface over (b_max, SNR) for CTRW Subdiffusion
    ax = axes[1]
    surf = exp1["surface_2d"]
    X_bm = np.array(surf["b_max_grid"])
    Y_snr = np.array(surf["snr_grid"])
    Z_se = np.clip(np.array(surf["crlb_alpha_ctrw_3p"]), 0.015, 1.5)

    pcm = ax.contourf(
        X_bm, Y_snr, np.log10(Z_se), levels=np.linspace(np.log10(0.02), np.log10(1.2), 18),
        cmap="viridis_r", extend="both"
    )
    cs_hi = ax.contour(X_bm, Y_snr, Z_se, levels=[0.05, 0.10, 0.25, 0.90], colors="white", linewidths=[2.2, 1.2, 1.1, 1.8], linestyles=["-", "--", "--", ":"])
    ax.clabel(cs_hi, fmt={0.05: "CRLB=0.05", 0.10: "0.10", 0.25: "0.25", 0.90: "Support=0.90"}, fontsize=7.5)
    ax.axvline(1000, color="#FCA5A5", lw=1.2, ls=":")
    cbar = fig1.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label("$\\log_{10}\\,\\mathrm{CRLB}_{\\mathrm{SE}}(\\alpha)$")
    ax.set_xlabel("Maximum $b$-value $b_{\\max}$ (s/mm$^2$)")
    ax.set_ylabel("Baseline $b=0$ SNR")
    ax.set_title("B. Rician $\\mathrm{CRLB}(\\alpha)$ Surface (CTRW)")

    # Panel C: Exact Phase Boundary SNR*(b_max) for CRLB(alpha) <= 0.05
    ax = axes[2]
    pc = exp2["phase_boundary_curve"]
    p_bm = np.array([r["b_max"] for r in pc])
    s_kww_r = np.array([r["snr_star_kww_rician"] for r in pc])
    s_kww_g = np.array([r["snr_star_kww_gaussian"] for r in pc])
    s_c3_r = np.array([r["snr_star_ctrw3_rician"] for r in pc])
    s_c3_g = np.array([r["snr_star_ctrw3_gaussian"] for r in pc])

    ax.axhspan(20, 50, color="#E0F2FE", alpha=0.65, label="Typical 3T Clinical SNR [20, 50]")
    ax.axvspan(500, 1000, color="#FDE8E8", alpha=0.65)
    ax.plot(p_bm, s_c3_r, color="#1D4ED8", lw=2.2, label="CTRW ($\\beta=1$) Rician FIM")
    ax.plot(p_bm, s_c3_g, color="#1D4ED8", lw=1.3, ls="--", alpha=0.75, label="CTRW ($\\beta=1$) Gaussian FIM")
    ax.plot(p_bm, s_kww_r, color="#047857", lw=2.2, label="KWW Rician FIM")
    ax.plot(p_bm, s_kww_g, color="#047857", lw=1.3, ls="--", alpha=0.75, label="KWW Gaussian FIM")
    ax.set_yscale("log")
    ax.set_ylim(20, 600)
    ax.set_xlabel("Maximum $b$-value $b_{\\max}$ (s/mm$^2$)")
    ax.set_ylabel("Required $\\mathrm{SNR}^\\ast$ for $\\mathrm{CRLB}(\\alpha) \\leq 0.05$")
    ax.set_title("C. $\\mathrm{CRLB}(\\alpha) = 0.05$ Phase Boundary")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    f1_path = figures_dir / "fig1_fim_collinearity.pdf"
    fig1.savefig(f1_path, format="pdf")
    plt.close(fig1)
    written.append(str(f1_path))

    # ==================== FIGURE 2: Boundary Railing & Estimator Bias ====================
    fig2, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    alpha_rows = exp1["mc_alpha_railing_sweep"]
    sched_palette = {
        "clinical_800": ("#DC2626", "o-", 800, "$b_{\\max}=800$ (Clinical)"),
        "clinical_1000": ("#EA580C", "s--", 1000, "$b_{\\max}=1000$ (Clinical)"),
        "highb_3000": ("#2563EB", "^-", 3000, "$b_{\\max}=3000$ (High-$b$)"),
        "highb_5000": ("#059669", "d-", 5000, "$b_{\\max}=5000$ (High-$b$)"),
    }

    # Panel A: Total Boundary-Railing Rate vs True alpha (explicit 4p & 3p legend labels)
    ax = axes[0]
    marker_map = {
        "clinical_800": "o",
        "clinical_1000": "s",
        "highb_3000": "^",
        "highb_5000": "d",
    }
    for skey, (col, _, bm_val, _) in sched_palette.items():
        mk = marker_map[skey]
        sub = sorted([r for r in alpha_rows if r["schedule"] == skey], key=lambda x: x["alpha_true"])
        xs = [r["alpha_true"] for r in sub]
        ys_4p = [100.0 * r["ctrw_4p"]["railing_total_rate"] for r in sub]
        ax.plot(
            xs,
            ys_4p,
            linestyle="-",
            marker=mk,
            color=col,
            lw=1.85,
            ms=4.6,
            label=f"$b_{{\\max}}={bm_val}$ (4p)",
        )
    for skey, (col, _, bm_val, _) in sched_palette.items():
        mk = marker_map[skey]
        sub = sorted([r for r in alpha_rows if r["schedule"] == skey], key=lambda x: x["alpha_true"])
        xs = [r["alpha_true"] for r in sub]
        ys_3p = [100.0 * r["ctrw_3p"]["railing_total_rate"] for r in sub]
        ax.plot(
            xs,
            ys_3p,
            linestyle=":",
            marker=mk,
            color=col,
            markerfacecolor="white",
            markeredgecolor=col,
            markeredgewidth=1.1,
            lw=1.6,
            ms=4.1,
            alpha=0.92,
            label=f"$b_{{\\max}}={bm_val}$ (3p)",
        )
    ax.set_xlabel("True Fractional Order $\\alpha$")
    ax.set_ylabel("Boundary-Railing Rate (%) on $[0.1, 1.0]$")
    ax.set_title("A. Boundary Railing vs. True $\\alpha$ (SNR=30)")
    ax.set_ylim(-2, 114)
    ax.grid(True, alpha=0.22)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.8,
        frameon=True,
        framealpha=0.94,
        columnspacing=1.15,
        handlelength=2.3,
        handletextpad=0.5,
        labelspacing=0.38,
        borderpad=0.45,
    )

    # Panel B: Bias E[alpha_hat - alpha] vs True alpha (CTRW 3p)
    ax = axes[1]
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    for skey, (col, fmt, _, lbl) in sched_palette.items():
        sub = sorted([r for r in alpha_rows if r["schedule"] == skey], key=lambda x: x["alpha_true"])
        xs = np.array([r["alpha_true"] for r in sub])
        bias_3p = np.array([r["ctrw_3p"]["alpha_bias"] for r in sub])
        sd_3p = np.array([r["ctrw_3p"]["alpha_sd"] for r in sub])
        ax.plot(xs, bias_3p, fmt, color=col, lw=1.9, ms=4.8, label=lbl)
        if skey in ("clinical_800", "highb_3000"):
            ax.fill_between(xs, bias_3p - 0.5 * sd_3p, bias_3p + 0.5 * sd_3p, color=col, alpha=0.12)
    ax.set_xlabel("True Fractional Order $\\alpha$")
    ax.set_ylabel("Estimation Bias $\\mathbb{E}[\\hat{\\alpha} - \\alpha]$")
    ax.set_title("B. Railing-Induced Bias ($\\pm 0.5\\,\\mathrm{SD}$ Shaded)")
    ax.set_ylim(-0.34, 0.22)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.93)

    # Panel C: Empirical Histogram at alpha = 0.70 (b_max = 800 vs b_max = 3000)
    ax = axes[2]
    row_800 = next(r for r in alpha_rows if r["schedule"] == "clinical_800" and abs(r["alpha_true"] - 0.7) < 1e-6)
    row_3000 = next(r for r in alpha_rows if r["schedule"] == "highb_3000" and abs(r["alpha_true"] - 0.7) < 1e-6)
    edges = np.array(row_800["ctrw_3p"]["hist_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width_b = float(edges[1] - edges[0])
    c800 = np.array(row_800["ctrw_3p"]["hist_counts"], dtype=float) / (n_sum := sum(row_800["ctrw_3p"]["hist_counts"]))
    c3000 = np.array(row_3000["ctrw_3p"]["hist_counts"], dtype=float) / n_sum

    ax.bar(centers, 100.0 * c800, width=width_b * 0.92, color="#DC2626", alpha=0.52, label="$b_{\\max}=800$ (Clinical)")
    ax.bar(centers, 100.0 * c3000, width=width_b * 0.68, color="#2563EB", alpha=0.68, label="$b_{\\max}=3000$ (High-$b$)")
    ax.axvline(0.70, color="black", lw=1.8, ls="--", label="True $\\alpha = 0.70$")
    ax.set_xlabel("Estimated Fractional Order $\\hat{\\alpha}$")
    ax.set_ylabel("Percentage of Realizations (%)")
    ax.set_title("C. Boundary Pile-Up at $\\alpha=0.70$ ($N = 5{,}000$)")
    ax.set_ylim(0, 40)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.93)

    f2_path = figures_dir / "fig2_alpha_railing.pdf"
    fig2.savefig(f2_path, format="pdf")
    plt.close(fig2)
    written.append(str(f2_path))

    # ==================== FIGURE 3: Conformal & CQR Recovery vs CRLB ====================
    fig3, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    c_cells = exp3["cells"]
    c_1000 = next(c for c in c_cells if c["schedule"] == "clinical_1000" and c["snr"] == 30)
    c_3000 = next(c for c in c_cells if c["schedule"] == "highb_3000" and c["snr"] == 30)

    # Panel A: Conditional Coverage across True alpha in [0.3, 1.0] (KWW at SNR=30)
    ax = axes[0]
    g1000 = c_1000["kww"]["per_alpha_grid"]
    g3000 = c_3000["kww"]["per_alpha_grid"]
    xa = [r["alpha_true"] for r in g1000]

    ax.axhline(0.90, color="black", lw=1.5, ls="--", label="Nominal $1-\\delta = 0.90$")
    ax.plot(xa, [r["wald"]["coverage"] for r in g1000], "o--", color="#DC2626", lw=1.6, ms=4.5, label="Naive CRLB-Wald ($b_{\\max}=1000$)")
    ax.plot(xa, [r["split_conformal"]["coverage"] for r in g1000], "s-", color="#D97706", lw=1.8, ms=4.5, label="Split-Conformal ($b_{\\max}=1000$)")
    ax.plot(xa, [r["cqr"]["coverage"] for r in g1000], "^-", color="#7C3AED", lw=1.9, ms=4.8, label="CQR ($b_{\\max}=1000$)")
    ax.plot(xa, [r["cqr"]["coverage"] for r in g3000], "d-", color="#059669", lw=2.0, ms=4.8, label="CQR ($b_{\\max}=3000$)")
    ax.set_ylim(0.15, 1.05)
    ax.set_xlabel("True Fractional Order $\\alpha$")
    ax.set_ylabel("Empirical Coverage Probability")
    ax.set_title("A. Conditional Coverage Across $\\alpha \\in [0.3, 1.0]$")
    ax.grid(True, alpha=0.22)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.015, 0.02),
        fontsize=6.9,
        frameon=True,
        framealpha=0.94,
        labelspacing=0.42,
        borderpad=0.50,
        handlelength=2.2,
        handletextpad=0.55,
    )

    # Panel B: Calibrated Interval Width vs Theoretical CRLB across True alpha
    ax = axes[1]
    ax.axhline(0.90, color="#6B7280", lw=1.2, ls=":")
    ax.text(
        0.305,
        0.922,
        "Physical support width (0.90)",
        fontsize=7.0,
        color="#4B5563",
        va="bottom",
        ha="left",
    )
    ax.plot(xa, [r["split_conformal"]["mean_width"] for r in g1000], "s--", color="#DC2626", lw=1.7, ms=4.3, label="Split-Conf ($b_{\\max}=1000$)")
    ax.plot(xa, [r["cqr"]["mean_width"] for r in g1000], "^-", color="#EA580C", lw=1.9, ms=4.5, label="CQR ($b_{\\max}=1000$)")
    ax.plot(xa, [r["crlb_width_90_clipped"] for r in g1000], ":", color="#991B1B", lw=1.6, label="90% CRLB ($b_{\\max}=1000$)")

    ax.plot(xa, [r["split_conformal"]["mean_width"] for r in g3000], "s--", color="#2563EB", lw=1.7, ms=4.3, label="Split-Conf ($b_{\\max}=3000$)")
    ax.plot(xa, [r["cqr"]["mean_width"] for r in g3000], "d-", color="#059669", lw=2.1, ms=4.8, label="CQR ($b_{\\max}=3000$)")
    ax.plot(xa, [r["crlb_width_90_clipped"] for r in g3000], ":", color="#065F46", lw=1.8, label="90% CRLB ($b_{\\max}=3000$)")
    ax.set_ylim(0.04, 1.00)
    ax.set_xlabel("True Fractional Order $\\alpha$")
    ax.set_ylabel("Mean 90% Interval Width")
    ax.set_title("B. Interval Sharpness vs. CRLB Across $\\alpha$")
    ax.grid(True, alpha=0.22)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 0.86),
        ncol=2,
        fontsize=6.6,
        frameon=True,
        framealpha=0.94,
        columnspacing=1.25,
        handlelength=2.1,
        handletextpad=0.50,
        labelspacing=0.45,
        borderpad=0.50,
    )

    # Panel C: Schedule Comparison (CTRW & KWW Calibrated Widths vs CRLB at SNR=30)
    ax = axes[2]
    snr30_cells = [next(c for c in c_cells if c["schedule"] == sk and c["snr"] == 30) for sk in SCHEDULE_KEYS]
    x_pos = np.arange(len(SCHEDULE_KEYS))
    bar_w = 0.19

    w_sc_ctrw = [c["ctrw_3p"]["split_conformal"]["mean_width"] for c in snr30_cells]
    w_cqr_ctrw = [c["ctrw_3p"]["cqr"]["mean_width"] for c in snr30_cells]
    w_crlb_ctrw = [c["ctrw_3p"]["oracle_crlb_width_clipped"] for c in snr30_cells]
    w_cqr_kww = [c["kww"]["cqr"]["mean_width"] for c in snr30_cells]

    ax.bar(x_pos - 1.5 * bar_w, w_sc_ctrw, width=bar_w, color="#93C5FD", edgecolor="#1E40AF", label="CTRW Split-Conformal")
    ax.bar(x_pos - 0.5 * bar_w, w_cqr_ctrw, width=bar_w, color="#2563EB", edgecolor="#1E3A8A", label="CTRW CQR")
    ax.bar(x_pos + 0.5 * bar_w, w_crlb_ctrw, width=bar_w, color="#DBEAFE", edgecolor="#1E3A8A", hatch="//", label="CTRW 90% CRLB Floor")
    ax.bar(x_pos + 1.5 * bar_w, w_cqr_kww, width=bar_w, color="#10B981", edgecolor="#065F46", label="KWW CQR")
    ax.axhline(0.90, color="#6B7280", lw=1.1, ls=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["$b_{\\max}=800$\n(Clin.)", "$b_{\\max}=1000$\n(Clin.)", "$b_{\\max}=3000$\n(High-$b$)", "$b_{\\max}=5000$\n(High-$b$)"])
    ax.set_ylabel("Marginal Mean 90% Width")
    ax.set_title("C. Width Contraction Across Schedules (SNR=30)")
    ax.set_ylim(0, 1.20)
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.8,
        frameon=True,
        framealpha=0.94,
        columnspacing=1.0,
        labelspacing=0.40,
        borderpad=0.45,
    )

    f3_path = figures_dir / "fig3_conformal_recovery.pdf"
    fig3.savefig(f3_path, format="pdf")
    plt.close(fig3)
    written.append(str(f3_path))

    # ==================== FIGURE 4: Real In-Vivo High-b vs Clinical-b Transition ====================
    if "experiment4" in metrics:
        f4_path = _plot_figure4_invivo(metrics["experiment4"], figures_dir)
        written.append(str(f4_path))

    return written


def _plot_figure4_invivo(exp4: dict[str, Any], figures_dir: Path) -> Path:
    """Render 4-panel spatial + distribution + uncertainty figure ``fig4_invivo_highb_transition.pdf``."""
    fig4, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), constrained_layout=True)
    smaps = exp4["spatial_maps"]
    models = exp4["models"]

    brain_mask = np.asarray(smaps["brain_mask"], dtype=bool)
    xs_nz, ys_nz = np.nonzero(brain_mask)
    pad = 3
    x0, x1 = max(int(xs_nz.min()) - pad, 0), min(int(xs_nz.max()) + pad + 1, brain_mask.shape[0])
    y0, y1 = max(int(ys_nz.min()) - pad, 0), min(int(ys_nz.max()) + pad + 1, brain_mask.shape[1])

    def _crop_masked(key: str) -> np.ma.MaskedArray:
        raw = np.asarray(smaps[key], dtype=float)[x0:x1, y0:y1].T
        m = ~brain_mask[x0:x1, y0:y1].T
        raw_pad = np.pad(raw, ((11, 2), (12, 12)), constant_values=-1.0)
        m_pad = np.pad(m, ((11, 2), (12, 12)), constant_values=True)
        return np.ma.masked_where(m_pad, raw_pad)

    cmap_alpha = plt.get_cmap("Spectral_r").copy()
    cmap_alpha.set_bad(color="#111827")

    map_clin = _crop_masked("ctrw_4p_alpha_clin")
    map_highb = _crop_masked("ctrw_4p_alpha_highb")
    rail_c4 = 100.0 * models["ctrw_4p"]["clinical_1000"]["all_brain"]["railing_total_rate"]
    rail_h4 = 100.0 * models["ctrw_4p"]["highb_3000"]["all_brain"]["railing_total_rate"]
    rail_c3 = 100.0 * models["ctrw_3p"]["clinical_1000"]["all_brain"]["railing_total_rate"]
    rail_h3 = 100.0 * models["ctrw_3p"]["highb_3000"]["all_brain"]["railing_total_rate"]

    # Panel A: Spatial alpha_hat on clinical b <= 1000 s/mm^2
    ax = axes[0, 0]
    im_a = ax.imshow(map_clin, origin="lower", cmap=cmap_alpha, vmin=0.1, vmax=1.0, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("A. In-Vivo Clinical Subsample ($b \\leq 1000\\,\\mathrm{s/mm^2}$): CTRW $\\hat{\\alpha}$")
    ax.text(
        0.50,
        0.025,
        f"Boundary-railed: 4p CTRW {rail_c4:.1f}%  |  3p CTRW {rail_c3:.1f}%",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="white",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#1F2937", "edgecolor": "#FCA5A5", "alpha": 0.94},
    )
    cbar_a = fig4.colorbar(im_a, ax=ax, fraction=0.046, pad=0.02)
    cbar_a.set_label("Estimated $\\hat{\\alpha} \\in [0.1, 1.0]$")

    # Panel B: Spatial alpha_hat on full high-b <= 3000 s/mm^2
    ax = axes[0, 1]
    im_b = ax.imshow(map_highb, origin="lower", cmap=cmap_alpha, vmin=0.1, vmax=1.0, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    wm_med = models["ctrw_4p"]["highb_3000"]["wm"]["alpha_median"]
    gm_med = models["ctrw_4p"]["highb_3000"]["gm"]["alpha_median"]
    ax.set_title("B. Full Multi-Shell Schedule ($b \\leq 3000\\,\\mathrm{s/mm^2}$): CTRW $\\hat{\\alpha}$")
    ax.text(
        0.50,
        0.025,
        f"Railed: 4p {rail_h4:.1f}% | 3p {rail_h3:.1f}%  (WM $\\hat{{\\alpha}}={wm_med:.2f}$, GM $\\hat{{\\alpha}}={gm_med:.2f}$)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="white",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#1F2937", "edgecolor": "#93C5FD", "alpha": 0.94},
    )
    cbar_b = fig4.colorbar(im_b, ax=ax, fraction=0.046, pad=0.02)
    cbar_b.set_label("Estimated $\\hat{\\alpha} \\in [0.1, 1.0]$")

    # Panel C: Voxel-wise Histogram on [0.1, 1.0] (Parenchymal WM & GM: b<=1000 vs b<=3000)
    ax = axes[1, 0]
    edges = np.asarray(exp4["hist_edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = float(edges[1] - edges[0])

    c4_clin_all = np.asarray(models["ctrw_4p"]["clinical_1000"]["all_brain"]["hist_counts"], dtype=float)
    c4_clin_pct = 100.0 * c4_clin_all / np.maximum(c4_clin_all.sum(), 1.0)
    c4_wm_hi = np.asarray(models["ctrw_4p"]["highb_3000"]["wm"]["hist_counts"], dtype=float)
    c4_wm_pct = 100.0 * c4_wm_hi / np.maximum(c4_wm_hi.sum(), 1.0)
    c4_gm_hi = np.asarray(models["ctrw_4p"]["highb_3000"]["gm"]["hist_counts"], dtype=float)
    c4_gm_pct = 100.0 * c4_gm_hi / np.maximum(c4_gm_hi.sum(), 1.0)

    ax.bar(
        centers,
        c4_clin_pct,
        width=bw * 0.90,
        color="#DC2626",
        alpha=0.38,
        edgecolor="#991B1B",
        lw=0.7,
        label="Clinical $b \\leq 1000$ (Whole Slice)",
    )
    ax.step(
        centers,
        c4_wm_pct,
        where="mid",
        color="#1D4ED8",
        lw=2.2,
        label="High-$b \\leq 3000$: White Matter ($N=810$)",
    )
    ax.fill_between(centers, 0, c4_wm_pct, step="mid", color="#2563EB", alpha=0.18)
    ax.step(
        centers,
        c4_gm_pct,
        where="mid",
        color="#059669",
        lw=2.2,
        ls="--",
        label="High-$b \\leq 3000$: Cortical GM ($N=806$)",
    )
    max_bar = float(max(c4_clin_pct.max(), c4_wm_pct.max(), c4_gm_pct.max()))
    ax.set_ylim(0, max_bar * 1.38)
    ax.set_xlim(0.08, 1.02)
    ax.set_xlabel("Voxel-Wise Estimated Fractional Order $\\hat{\\alpha}$")
    ax.set_ylabel("Percentage of ROI Voxels (%)")
    ax.set_title("C. Collapse of Boundary Pile-Up & WM/GM Separation")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.93)

    # Panel D: ROI-Stratified Empirical CRLB(alpha) & 90% CQR Widths (b<=1000 vs b<=3000)
    ax = axes[1, 1]
    roi_keys = ["wm", "gm", "csf"]
    roi_labels = ["White Matter\n($\\mathrm{SNR}_0=27.1$)", "Cortical GM\n($\\mathrm{SNR}_0=28.0$)", "Ventricular CSF\n($\\mathrm{SNR}_0=43.2$)"]
    xp = np.arange(len(roi_keys))
    w_bar = 0.135

    crlb3_clin = [min(models["ctrw_3p"]["clinical_1000"][rk]["crlb_alpha_median"], 0.95) for rk in roi_keys]
    crlb3_high = [min(models["ctrw_3p"]["highb_3000"][rk]["crlb_alpha_median"], 0.95) for rk in roi_keys]
    cqr3_clin = [models["ctrw_3p"]["clinical_1000"][rk]["cqr_width_median"] for rk in roi_keys]
    cqr3_high = [models["ctrw_3p"]["highb_3000"][rk]["cqr_width_median"] for rk in roi_keys]
    cqrk_clin = [models["kww"]["clinical_1000"][rk]["cqr_width_median"] for rk in roi_keys]
    cqrk_high = [models["kww"]["highb_3000"][rk]["cqr_width_median"] for rk in roi_keys]

    ax.bar(xp - 2.5 * w_bar, crlb3_clin, width=w_bar, color="#FCA5A5", edgecolor="#991B1B", hatch="//", label="3p CTRW $\\mathrm{CRLB}$ ($b\\leq 1000$)")
    ax.bar(xp - 1.5 * w_bar, crlb3_high, width=w_bar, color="#93C5FD", edgecolor="#1E3A8A", hatch="//", label="3p CTRW $\\mathrm{CRLB}$ ($b\\leq 3000$)")
    ax.bar(xp - 0.5 * w_bar, cqr3_clin, width=w_bar, color="#DC2626", edgecolor="#7F1D1D", label="3p CTRW 90% CQR ($b\\leq 1000$)")
    ax.bar(xp + 0.5 * w_bar, cqr3_high, width=w_bar, color="#2563EB", edgecolor="#1E3A8A", label="3p CTRW 90% CQR ($b\\leq 3000$)")
    ax.bar(xp + 1.5 * w_bar, cqrk_clin, width=w_bar, color="#F59E0B", edgecolor="#92400E", label="KWW 90% CQR ($b\\leq 1000$)")
    ax.bar(xp + 2.5 * w_bar, cqrk_high, width=w_bar, color="#10B981", edgecolor="#065F46", label="KWW 90% CQR ($b\\leq 3000$)")

    ax.axhline(0.90, color="#6B7280", lw=1.1, ls=":", label="Support Width (0.90)")
    ax.set_xticks(xp)
    ax.set_xticklabels(roi_labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Median $\\mathrm{CRLB}(\\alpha)$ or 90% CQR Width")
    ax.set_title("D. ROI Empirical $\\mathrm{CRLB}(\\alpha)$ & CQR Sharpness")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, framealpha=0.93, columnspacing=0.7)

    f4_path = figures_dir / "fig4_invivo_highb_transition.pdf"
    fig4.savefig(f4_path, format="pdf")
    plt.close(fig4)
    return f4_path


def run_all_experiments(
    seed: int = SEED,
    n_realizations: int = N_REALIZATIONS,
    output_json: Path | None = None,
    figures_dir: Path | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Execute the complete Project Levy study, write ``levy_metrics.json``, and plot figures."""
    t_start = time.perf_counter()
    if max_workers is None:
        max_workers = min(2, os.cpu_count() or 1)

    levy_root = Path(__file__).resolve().parents[1]
    if output_json is None:
        output_json = levy_root / "results" / "levy_metrics.json"
    if figures_dir is None:
        figures_dir = levy_root / "figures"

    master_ss = np.random.SeedSequence(seed)
    ss_e1, ss_e2, ss_e3 = master_ss.spawn(3)
    # Dedicated deterministic SeedSequence for Experiment 4 so Experiments 1-3 remain bit-identical
    ss_e4 = np.random.SeedSequence([int(seed), 4])
    n_cqr_e4 = 3000 if int(n_realizations) >= 1000 else max(200, int(n_realizations) * 4)

    exp1 = run_experiment1(ss_e1, n_mc=n_realizations, max_workers=max_workers)
    exp2 = run_experiment2(ss_e2, n_mc=n_realizations, max_workers=max_workers)
    exp3 = run_experiment3(ss_e3, n_mc=n_realizations, delta=CONFORMAL_DELTA, max_workers=max_workers)
    exp4 = invivo.run_experiment4(ss_e4, n_cqr_samples=n_cqr_e4, delta=CONFORMAL_DELTA)

    elapsed = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "metadata": {
            "project": "Levy",
            "seed": int(seed),
            "n_realizations": int(n_realizations),
            "snr_sweep": list(SNR_SWEEP),
            "schedules": {k: v.tolist() for k, v in forward.ALL_SCHEDULES.items()},
            "canonical_truth": {
                "D_alpha": CANONICAL_D,
                "alpha": CANONICAL_ALPHA,
                "beta": CANONICAL_BETA,
                "S0": CANONICAL_S0,
            },
            "alpha_bounds": list(estimators.ALPHA_BOUNDS),
            "beta_bounds": list(estimators.BETA_BOUNDS),
            "conformal_nominal_coverage": 1.0 - CONFORMAL_DELTA,
            "runtime_seconds": round(elapsed, 2),
        },
        "experiment1": exp1,
        "experiment2": exp2,
        "experiment3": exp3,
        "experiment4": exp4,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    figure_paths = generate_all_figures(payload, figures_dir)
    payload["metadata"]["generated_figures"] = [Path(p).name for p in figure_paths]
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def update_experiment4_and_figures(
    seed: int = SEED,
    output_json: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic Experiment 4, merge into existing ``levy_metrics.json``, and render all 4 PDFs."""
    levy_root = Path(__file__).resolve().parents[1]
    if output_json is None:
        output_json = levy_root / "results" / "levy_metrics.json"
    if figures_dir is None:
        figures_dir = levy_root / "figures"

    if not output_json.exists():
        return run_all_experiments(seed=seed, output_json=output_json, figures_dir=figures_dir)

    t0 = time.perf_counter()
    payload = json.loads(output_json.read_text())
    ss_e4 = np.random.SeedSequence([int(seed), 4])
    payload["experiment4"] = invivo.run_experiment4(ss_e4, n_cqr_samples=3000, delta=CONFORMAL_DELTA)
    figure_paths = generate_all_figures(payload, figures_dir)
    payload["metadata"]["generated_figures"] = [Path(p).name for p in figure_paths]
    payload["metadata"]["experiment4_runtime_seconds"] = round(time.perf_counter() - t0, 2)
    output_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute Project Levy experiments and figure generation.")
    parser.add_argument(
        "--update-exp4",
        action="store_true",
        help="Run Experiment 4 and regenerate all 4 figures using cached Experiments 1-3 if present.",
    )
    args = parser.parse_args()
    if args.update_exp4:
        res = update_experiment4_and_figures()
        print(
            f"Updated Experiment 4 & regenerated {len(res['metadata']['generated_figures'])} figures "
            f"in {res['metadata'].get('experiment4_runtime_seconds', 0.0):.1f}s"
        )
    else:
        res = run_all_experiments()
        print(
            f"Completed Project Levy (seed={res['metadata']['seed']}, "
            f"N={res['metadata']['n_realizations']}) in {res['metadata']['runtime_seconds']:.1f}s"
        )
