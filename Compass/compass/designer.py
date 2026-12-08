"""Compass v1.0 AdaptiveMeasurementDesigner with Rician noise-floor awareness and boundary-railing barrier."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from compass.forward import (
    PARAM_LOWER,
    PARAM_SCALE,
    PARAM_UPPER,
    crlb_covariance,
    fit_ivim_nlls,
    ivim_jacobian,
    ivim_signal,
    simulate_rician_signal,
)


def rician_expected_signal(clean_signal: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth Rician magnitude expectation E[Y] ~ sqrt(S^2 + (pi/2)*sigma^2) near the noise floor."""
    s = np.asarray(clean_signal, dtype=np.float64)
    return np.sqrt(s * s + (np.pi / 2.0) * sigma * sigma)


def rician_fisher_attenuation(clean_signal: np.ndarray, sigma: float) -> np.ndarray:
    """Rician-to-Gaussian Fisher information efficiency factor in (0, 1].

    Approaches 1 at high local SNR (S/sigma >> 1) and vanishes quadratically
    as signal drops into the Rician noise floor (S/sigma -> 0), preventing
    acquisition designers from wasting budget on noise-floor-buried high-b points.
    """
    eta = np.asarray(clean_signal, dtype=np.float64) / max(float(sigma), 1e-8)
    eta2 = eta * eta
    return eta2 / (eta2 + 1.75)


def rician_fisher_information(b_values: np.ndarray, theta: np.ndarray, sigma: float) -> np.ndarray:
    """Rician noise-floor-aware Fisher Information Matrix I_Ric(b; theta)."""
    clean = ivim_signal(b_values, theta)
    jac = ivim_jacobian(b_values, theta)
    eff = rician_fisher_attenuation(clean, sigma)
    weighted_jac = jac * np.sqrt(eff)[:, None]
    return (weighted_jac.T @ weighted_jac) / (sigma * sigma)


def pilot_schedule_for_budget(budget: int) -> np.ndarray:
    """Return a minimal multi-scale pilot b-value anchor scaled to total budget K."""
    if budget <= 4:
        return np.array([0.0, 40.0, 400.0], dtype=np.float64)
    if budget <= 6:
        return np.array([0.0, 30.0, 250.0], dtype=np.float64)
    if budget <= 8:
        return np.array([0.0, 25.0, 120.0, 600.0], dtype=np.float64)
    return np.array([0.0, 20.0, 70.0, 220.0, 800.0], dtype=np.float64)


def _extract_range(
    bounds_dict: dict[str, Any],
    keys: tuple[str, ...],
    default: tuple[float, float],
) -> tuple[float, float]:
    for key in keys:
        if key in bounds_dict:
            vals = bounds_dict[key]
            if not isinstance(vals, (list, tuple)) or len(vals) != 2:
                raise ValueError(f"Prior bound '{key}' must be a 2-element [lo, hi] range")
            lo, hi = float(vals[0]), float(vals[1])
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0.0 or hi <= lo:
                raise ValueError(f"Invalid prior bound '{key}': [{lo}, {hi}]")
            return lo, hi
    return default


@dataclass(frozen=True)
class DesignResult:
    """Output of a single voxel adaptive acquisition via AdaptiveMeasurementDesigner."""

    b_values: np.ndarray
    measurements: np.ndarray
    theta_hat: np.ndarray
    dstar_railed: bool
    final_rel_crlb_dstar: float
    rician_floor_fraction: float


@dataclass(frozen=True)
class NextBRecommendation:
    """Single-step adaptive b-value recommendation and posterior summary for online scanner control."""

    next_b: float
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    current_dstar_rel_crlb: float
    expected_dstar_rel_crlb: float
    next_b_rician_efficiency: float
    sigma_est: float


class AdaptiveMeasurementDesigner:
    """Rician-aware Bayesian Ds-optimal IVIM acquisition designer with boundary-railing barrier.

    Combines:
      1. Exact discrete Bayesian posterior filtering over (f, D*) using the Rician-debiased
         signal expectation E[Y(b)] ~ sqrt(S(b)^2 + (pi/2) sigma^2).
      2. Rician Fisher attenuation so low-SNR high-b measurements buried in the noise floor
         are automatically discounted.
      3. Tunable boundary-railing barrier term penalizing candidate designs whose local
         CRLB standard deviation sigma(D*) leaves < 2-sigma clearance to the parameter bounds
         [D*_min, D*_max].
    """

    def __init__(
        self,
        total_budget: int = 8,
        candidate_bvalues: np.ndarray | None = None,
        barrier_weight: float = 0.35,
        rician_aware: bool = True,
        prior_ridge: float = 1e-4,
        prior_bounds: dict[str, Any] | None = None,
    ) -> None:
        if total_budget < 4:
            raise ValueError("total_budget must be >= 4 for 4-parameter IVIM estimation")
        self.total_budget = int(total_budget)
        self.pilot_bvalues = pilot_schedule_for_budget(self.total_budget)
        self.candidate_bvalues = (
            np.asarray(candidate_bvalues, dtype=np.float64)
            if candidate_bvalues is not None
            else np.array(
                [
                    0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0,
                    75.0, 90.0, 110.0, 130.0, 160.0, 200.0, 250.0, 320.0, 420.0,
                    550.0, 700.0, 850.0, 1000.0,
                ],
                dtype=np.float64,
            )
        )
        if self.candidate_bvalues.ndim != 1 or self.candidate_bvalues.size == 0:
            raise ValueError("candidate_bvalues must be a non-empty 1D array")
        self.barrier_weight = float(barrier_weight)
        self.rician_aware = bool(rician_aware)
        self.prior_ridge = float(prior_ridge)

        if prior_bounds is not None:
            f_lo, f_hi = _extract_range(prior_bounds, ("f_range", "f"), (0.09, 0.28))
            d_lo, d_hi = _extract_range(prior_bounds, ("d_range", "d", "D"), (5.0e-4, 2.5e-3))
            ds_lo, ds_hi = _extract_range(
                prior_bounds, ("d_star_range", "d_star", "D_star", "D*"), (0.0065, 0.065)
            )
            self._f_grid = np.linspace(f_lo, f_hi, 4, dtype=np.float64)
            self._d_bounds = (d_lo, d_hi)
            self._ds_grid = np.geomspace(ds_lo, ds_hi, 10, dtype=np.float64)
            self._ds_bounds = (
                min(float(PARAM_LOWER[3]), ds_lo * 0.75),
                max(float(PARAM_UPPER[3]), ds_hi * 1.15),
            )
            # If user passed tighter custom D* range within global bounds, anchor barrier to it
            if any(k in prior_bounds for k in ("d_star_range", "d_star", "D_star", "D*")):
                self._ds_bounds = (ds_lo * 0.85, ds_hi * 1.15)
        else:
            self._f_grid = np.array([0.09, 0.15, 0.21, 0.28], dtype=np.float64)
            self._d_bounds = (5.0e-4, 2.5e-3)
            self._ds_grid = np.geomspace(0.0065, 0.065, 10, dtype=np.float64)
            self._ds_bounds = (float(PARAM_LOWER[3]), float(PARAM_UPPER[3]))

    def _estimate_s0_d(self, b_obs: np.ndarray, y_obs: np.ndarray, sigma: float) -> tuple[float, float]:
        # Rician-debiased signal magnitude for profile (S0, D) anchor
        if self.rician_aware:
            y_deb = np.sqrt(np.maximum(y_obs * y_obs - (np.pi / 2.0) * sigma * sigma, 1e-6))
        else:
            y_deb = np.maximum(y_obs, 1e-6)
        zero_mask = b_obs <= 1.0
        s0_est = float(np.mean(y_deb[zero_mask])) if np.any(zero_mask) else float(y_deb[np.argmin(b_obs)])
        s0_est = float(np.clip(s0_est, PARAM_LOWER[0], PARAM_UPPER[0]))

        hi_mask = b_obs >= 200.0
        if np.count_nonzero(hi_mask) >= 2 and np.ptp(b_obs[hi_mask]) > 40.0:
            x_hi = b_obs[hi_mask]
            ly_hi = np.log(y_deb[hi_mask] / s0_est)
            xm = x_hi - np.mean(x_hi)
            slope = float(np.dot(xm, ly_hi - np.mean(ly_hi)) / np.dot(xm, xm))
            d_est = float(np.clip(-slope, self._d_bounds[0], self._d_bounds[1]))
        else:
            d_est = float(np.clip(1.15e-3, self._d_bounds[0], self._d_bounds[1]))
        return s0_est, d_est

    def _posterior_particles(
        self,
        b_obs: np.ndarray,
        y_obs: np.ndarray,
        sigma: float,
        top_k: int | None = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        s0_est, d_est = self._estimate_s0_d(b_obs, y_obs, sigma)
        e_d = np.exp(-b_obs * d_est)
        e_ds = np.exp(-np.outer(self._ds_grid, b_obs))  # (n_ds, n_b)
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)

        f_col = self._f_grid[:, None, None]
        clean = s0_est * ((1.0 - f_col) * e_d[None, None, :] + f_col * e_ds[None, :, :])
        pred = rician_expected_signal(clean, sigma) if self.rician_aware else clean
        ll_arr = -np.sum((y_obs[None, None, :] - pred) ** 2, axis=2).ravel() * inv_2s2

        n_f = self._f_grid.size
        n_ds = self._ds_grid.size
        pts = np.empty((n_f * n_ds, 4), dtype=np.float64)
        pts[:, 0] = s0_est
        pts[:, 1] = np.repeat(self._f_grid, n_ds)
        pts[:, 2] = d_est
        pts[:, 3] = np.tile(self._ds_grid, n_f)

        ll_arr = ll_arr - np.max(ll_arr)
        probs = np.exp(ll_arr)
        probs /= np.sum(probs)

        if top_k is None or top_k >= pts.shape[0]:
            return pts, probs

        top_idx = np.argsort(probs)[::-1][:top_k]
        top_pts = pts[top_idx]
        top_probs = probs[top_idx]
        top_probs /= np.sum(top_probs)
        return top_pts, top_probs

    def _batched_score_candidates(
        self,
        b_obs: np.ndarray,
        pts: np.ndarray,
        probs: np.ndarray,
        sigma: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Vectorized rank-1 Sherman-Morrison Ds-loss + boundary-railing barrier across particles."""
        inv_sigma2 = 1.0 / (sigma * sigma)
        sqrt_inv_sigma2 = np.sqrt(inv_sigma2)
        inv_sigma = 1.0 / max(float(sigma), 1e-8)
        s = PARAM_SCALE
        eye4 = self.prior_ridge * np.eye(4, dtype=np.float64)
        ds_lo, ds_hi = self._ds_bounds

        s0 = pts[:, 0:1]
        f = pts[:, 1:2]
        d = pts[:, 2:3]
        ds = pts[:, 3:4]
        one_m_f = 1.0 - f

        # Observed Fisher matrices: shape (P, 4, 4)
        e_d_obs = np.exp(-d * b_obs[None, :])
        e_ds_obs = np.exp(-ds * b_obs[None, :])
        clean_obs = s0 * (one_m_f * e_d_obs + f * e_ds_obs)
        jac_obs = np.empty((pts.shape[0], b_obs.size, 4), dtype=np.float64)
        jac_obs[:, :, 0] = one_m_f * e_d_obs + f * e_ds_obs
        jac_obs[:, :, 1] = s0 * (e_ds_obs - e_d_obs)
        jac_obs[:, :, 2] = -s0 * one_m_f * b_obs[None, :] * e_d_obs
        jac_obs[:, :, 3] = -s0 * f * b_obs[None, :] * e_ds_obs
        jac_obs_s = jac_obs * s[None, None, :]
        if self.rician_aware:
            eta2_obs = (clean_obs * inv_sigma) ** 2
            eff_obs = eta2_obs / (eta2_obs + 1.75)
            jac_obs_s = jac_obs_s * np.sqrt(eff_obs)[:, :, None]

        fim_s = np.einsum("pni,pnj->pij", jac_obs_s, jac_obs_s) * inv_sigma2 + eye4[None, :, :]
        f_inv = np.linalg.inv(fim_s)

        # Candidate Jacobians: shape (P, M, 4)
        cand = self.candidate_bvalues
        e_d_cand = np.exp(-d * cand[None, :])
        e_ds_cand = np.exp(-ds * cand[None, :])
        clean_cand = s0 * (one_m_f * e_d_cand + f * e_ds_cand)
        eta2_cand = (clean_cand * inv_sigma) ** 2
        eff_cand = eta2_cand / (eta2_cand + 1.75)

        jac_cand = np.empty((pts.shape[0], cand.size, 4), dtype=np.float64)
        jac_cand[:, :, 0] = one_m_f * e_d_cand + f * e_ds_cand
        jac_cand[:, :, 1] = s0 * (e_ds_cand - e_d_cand)
        jac_cand[:, :, 2] = -s0 * one_m_f * cand[None, :] * e_d_cand
        jac_cand[:, :, 3] = -s0 * f * cand[None, :] * e_ds_cand
        jac_cand_s = jac_cand * s[None, None, :]
        if self.rician_aware:
            u = jac_cand_s * (np.sqrt(eff_cand) * sqrt_inv_sigma2)[:, :, None]
        else:
            u = jac_cand_s * sqrt_inv_sigma2

        fu = np.einsum("pmi,pij->pmj", u, f_inv)
        denom = 1.0 + np.sum(fu * u, axis=2)

        c11 = np.maximum(f_inv[:, 1:2, 1] - (fu[:, :, 1] ** 2) / denom, 1e-12)
        c33 = np.maximum(f_inv[:, 3:4, 3] - (fu[:, :, 3] ** 2) / denom, 1e-12)
        c13 = f_inv[:, 1:2, 3] - (fu[:, :, 1] * fu[:, :, 3]) / denom
        det2 = np.maximum(c11 * c33 - c13 * c13, 1e-20)

        std_ds = np.sqrt(c33) * s[3]
        margin_lo = np.maximum(ds - ds_lo, 1e-4)
        margin_hi = np.maximum(ds_hi - ds, 1e-4)
        barrier = np.exp(-margin_lo / (2.0 * std_ds + 1e-6)) + np.exp(-margin_hi / (2.0 * std_ds + 1e-6))

        scores = probs @ (0.5 * np.log(det2) + 0.5 * np.log(c33) + self.barrier_weight * barrier)
        exp_rel_crlb_cand = probs @ (std_ds / np.maximum(ds, 1e-8))
        eff_cand_weighted = probs @ eff_cand
        var_within = probs @ (np.maximum(np.diagonal(f_inv, axis1=1, axis2=2), 1e-12) * (s * s)[None, :])
        cur_std_ds = np.sqrt(np.maximum(f_inv[:, 3, 3], 1e-12)) * s[3]
        cur_rel_crlb = float(probs @ (cur_std_ds / np.maximum(pts[:, 3], 1e-8)))
        return scores, exp_rel_crlb_cand, eff_cand_weighted, var_within, cur_rel_crlb

    def select_next_bvalue(
        self,
        b_obs: np.ndarray,
        y_obs: np.ndarray,
        sigma: float,
    ) -> float:
        """Select next b-value minimizing Rician-aware Bayesian Ds-loss + boundary-railing barrier."""
        pts, probs = self._posterior_particles(b_obs, y_obs, sigma, top_k=8)
        scores, _, _, _, _ = self._batched_score_candidates(b_obs, pts, probs, sigma)
        return float(self.candidate_bvalues[int(np.argmin(scores))])

    def recommend_next_b(
        self,
        b_obs: np.ndarray,
        y_obs: np.ndarray,
        snr: float = 40.0,
        sigma: float | None = None,
    ) -> NextBRecommendation:
        """Compute next b-value, posterior (mean, std) of (S0, f, D, D*), and expected D* relative CRLB."""
        b_arr = np.asarray(b_obs, dtype=np.float64)
        y_arr = np.asarray(y_obs, dtype=np.float64)
        if b_arr.ndim != 1 or y_arr.ndim != 1 or b_arr.size != y_arr.size or b_arr.size == 0:
            raise ValueError("b_obs and y_obs must be non-empty 1D arrays of equal length")
        if snr <= 0.0:
            raise ValueError("snr must be positive")

        if sigma is None:
            y_pos = np.maximum(y_arr, 1e-6)
            zero_mask = b_arr <= 1.0
            s0_nom = float(np.mean(y_pos[zero_mask])) if np.any(zero_mask) else float(np.max(y_pos))
            s0_nom = float(np.clip(s0_nom, PARAM_LOWER[0], PARAM_UPPER[0]))
            sigma_val = s0_nom / float(snr)
        else:
            sigma_val = float(sigma)
        if sigma_val <= 0.0:
            raise ValueError("sigma must be positive")

        pts_all, probs_all = self._posterior_particles(b_arr, y_arr, sigma_val, top_k=None)
        post_mean = np.sum(pts_all * probs_all[:, None], axis=0)
        var_between = np.sum(probs_all[:, None] * (pts_all - post_mean[None, :]) ** 2, axis=0)

        pts, probs = self._posterior_particles(b_arr, y_arr, sigma_val, top_k=8)
        scores, exp_rel_crlb_cand, eff_cand_weighted, var_within, cur_rel_crlb = self._batched_score_candidates(
            b_arr, pts, probs, sigma_val
        )

        best_idx = int(np.argmin(scores))
        post_var = np.empty(4, dtype=np.float64)
        post_var[0] = var_within[0]
        post_var[2] = var_within[2]
        f_step = float(self._f_grid[1] - self._f_grid[0]) if self._f_grid.size > 1 else 0.02
        ds_log_step = float(np.log(self._ds_grid[1] / self._ds_grid[0])) if self._ds_grid.size > 1 else 0.15
        post_var[1] = max(float(var_between[1]), (f_step * f_step) / 12.0)
        post_var[3] = max(float(var_between[3]), ((post_mean[3] * ds_log_step) ** 2) / 12.0)

        return NextBRecommendation(
            next_b=float(self.candidate_bvalues[best_idx]),
            posterior_mean=post_mean,
            posterior_std=np.sqrt(post_var),
            current_dstar_rel_crlb=float(cur_rel_crlb),
            expected_dstar_rel_crlb=float(exp_rel_crlb_cand[best_idx]),
            next_b_rician_efficiency=float(eff_cand_weighted[best_idx]),
            sigma_est=float(sigma_val),
        )

    def run_adaptive_voxel(
        self,
        theta_true: np.ndarray,
        snr: float,
        rng: np.random.Generator,
    ) -> DesignResult:
        """Acquire total_budget measurements adaptively and return Rician-aware IVIM estimate."""
        sigma = float(theta_true[0]) / float(snr)
        b_list = list(self.pilot_bvalues.tolist())
        y_list = list(simulate_rician_signal(self.pilot_bvalues, theta_true, snr, rng).tolist())

        remaining = self.total_budget - len(b_list)
        for _ in range(remaining):
            b_next = self.select_next_bvalue(np.array(b_list), np.array(y_list), sigma)
            y_next = float(simulate_rician_signal(np.array([b_next]), theta_true, snr, rng)[0])
            b_list.append(b_next)
            y_list.append(y_next)

        b_final = np.array(b_list, dtype=np.float64)
        y_final = np.array(y_list, dtype=np.float64)

        # Rician-debiased magnitude for low-SNR fitting stability
        y_fit = np.sqrt(np.maximum(y_final * y_final - 0.5 * sigma * sigma, 1e-6)) if self.rician_aware else y_final
        pts_f, probs_f = self._posterior_particles(b_final, y_final, sigma)
        bayes_init = np.sum(pts_f * probs_f[:, None], axis=0)

        th_a, railed_a = fit_ivim_nlls(b_final, y_fit, x0=bayes_init, max_nfev=65)
        th_b, railed_b = fit_ivim_nlls(b_final, y_fit, x0=None, max_nfev=65)
        sse_a = float(np.sum((ivim_signal(b_final, th_a) - y_fit) ** 2))
        sse_b = float(np.sum((ivim_signal(b_final, th_b) - y_fit) ** 2))
        theta_hat, railed = (th_b, railed_b) if sse_b < sse_a else (th_a, railed_a)

        cov = crlb_covariance(b_final, theta_hat, sigma)
        rel_crlb = float(np.sqrt(max(cov[3, 3], 0.0)) / max(theta_hat[3], 1e-8))
        floor_frac = float(np.mean(ivim_signal(b_final, theta_true) < 2.0 * sigma))
        return DesignResult(
            b_values=b_final,
            measurements=y_final,
            theta_hat=theta_hat,
            dstar_railed=railed,
            final_rel_crlb_dstar=rel_crlb,
            rician_floor_fraction=floor_frac,
        )


def compute_static_crlb_optimal_schedule(
    budget: int,
    tissue_priors: dict[str, dict[str, object]],
    candidate_bvalues: np.ndarray,
    snr: float = 40.0,
) -> np.ndarray:
    """Compute a fixed population-optimal static CRLB b-value schedule averaged across all tissue priors."""
    rep_thetas = []
    for meta in tissue_priors.values():
        f_r = meta["f_range"]
        d_r = meta["d_range"]
        ds_r = meta["d_star_range"]
        rep_thetas.append(
            np.array(
                [1.0, 0.5 * (f_r[0] + f_r[1]), 0.5 * (d_r[0] + d_r[1]), 0.5 * (ds_r[0] + ds_r[1])],
                dtype=np.float64,
            )
        )
    sigma = 1.0 / float(snr)
    s = PARAM_SCALE
    eye4 = 1e-4 * np.eye(4, dtype=np.float64)
    cand = np.asarray(candidate_bvalues, dtype=np.float64)

    selected = [0.0, 200.0, 800.0] if budget >= 4 else [0.0, 200.0]
    while len(selected) < budget:
        b_cur = np.array(selected, dtype=np.float64)
        scores = np.zeros(cand.size, dtype=np.float64)
        for th in rep_thetas:
            fim_cur = rician_fisher_information(b_cur, th, sigma)
            fim_s = (s[:, None] * fim_cur) * s[None, :] + eye4
            f_inv = np.linalg.inv(fim_s)
            eff = rician_fisher_attenuation(ivim_signal(cand, th), sigma)
            u = (ivim_jacobian(cand, th) * s[None, :]) * np.sqrt(eff / (sigma * sigma))[:, None]
            fu = u @ f_inv
            denom = 1.0 + np.sum(fu * u, axis=1)
            c11 = np.maximum(f_inv[1, 1] - (fu[:, 1] ** 2) / denom, 1e-12)
            c33 = np.maximum(f_inv[3, 3] - (fu[:, 3] ** 2) / denom, 1e-12)
            c13 = f_inv[1, 3] - (fu[:, 1] * fu[:, 3]) / denom
            det2 = np.maximum(c11 * c33 - c13 * c13, 1e-20)
            scores += (0.5 * np.log(det2) + 0.5 * np.log(c33)) / len(rep_thetas)
        selected.append(float(cand[int(np.argmin(scores))]))
    return np.array(selected, dtype=np.float64)
