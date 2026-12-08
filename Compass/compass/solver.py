"""Compass constructive solver: Exact Bayesian-grid Fisher-OED adaptive b-value steering & Mondrian conformal wrapper."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from compass.forward import (
    PARAM_LOWER,
    PARAM_SCALE,
    PARAM_UPPER,
    crlb_covariance,
    fit_ivim_nlls,
    fisher_information,
    ivim_jacobian,
    ivim_signal,
    simulate_rician_signal,
)

# Fixed 10-point benchmark schedules (same total acquisition budget B = 10)
STATIC_CLINICAL_BVALUES = np.array(
    [0.0, 20.0, 50.0, 100.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0],
    dtype=np.float64,
)
STATIC_UNIFORM_BVALUES = np.linspace(0.0, 1000.0, 10, dtype=np.float64)

# Candidate discrete b-value pool available to the MRI pulse sequence controller
CANDIDATE_BVALUES = np.array(
    [
        0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 65.0,
        80.0, 100.0, 125.0, 150.0, 200.0, 260.0, 350.0, 500.0, 750.0, 1000.0,
    ],
    dtype=np.float64,
)

# Balanced 5-point pilot anchor (anchors S0 at b=0, D at b=220 & 850, and low-b decay at b=20 & 70)
PILOT_BVALUES = np.array([0.0, 20.0, 70.0, 220.0, 850.0], dtype=np.float64)


@dataclass(frozen=True)
class AdaptiveAcquisitionResult:
    """Output of a single voxel's adaptive acquisition and parameter estimation."""

    b_values: np.ndarray
    measurements: np.ndarray
    theta_hat: np.ndarray
    dstar_railed: bool
    pilot_theta: np.ndarray
    final_rel_crlb_dstar: float


class CompassOEDSolver:
    """Two-stage Bayesian Ds-optimal Fisher-OED adaptive b-value steerer.

    Stage 1 acquires a 5-point pilot anchor spanning b in {0, 20, 70, 220, 850}
    and constructs a discrete Bayesian posterior p(f, D* | y_pilot) conditioned
    on profile-estimated (S0, D) over a multi-scale grid covering slow, medium,
    and hypervascular regimes. This avoids fragile linearization around a noisy
    1-DOF pilot NLLS estimate.

    Stage 2 sequentially acquires the remaining B - 5 measurements, selecting at
    each step the candidate b_t minimizing the Bayesian posterior-expected
    Ds-optimal log-determinant of the (f, D*) covariance sub-block plus D*
    c-optimality, using exact Sherman-Morrison rank-1 Fisher updates and
    updating the Bayesian posterior weights after every measurement.
    """

    def __init__(
        self,
        total_budget: int = 10,
        pilot_bvalues: np.ndarray = PILOT_BVALUES,
        candidate_bvalues: np.ndarray = CANDIDATE_BVALUES,
        prior_ridge: float = 1e-4,
    ) -> None:
        if total_budget < len(pilot_bvalues):
            raise ValueError("total_budget must be at least len(pilot_bvalues)")
        self.total_budget = int(total_budget)
        self.pilot_bvalues = np.asarray(pilot_bvalues, dtype=np.float64)
        self.candidate_bvalues = np.asarray(candidate_bvalues, dtype=np.float64)
        self.prior_ridge = float(prior_ridge)
        # Fixed log-spaced D* x linear f prior grid for exact Bayesian filtering
        self._f_grid = np.array([0.10, 0.16, 0.22, 0.30], dtype=np.float64)
        self._ds_grid = np.geomspace(0.007, 0.065, 10, dtype=np.float64)

    def _estimate_s0_d(self, b_obs: np.ndarray, y_obs: np.ndarray) -> tuple[float, float]:
        """Profile estimate of (S0, D) from b=0 and high-b >= 200 points."""
        y_pos = np.maximum(y_obs, 1e-6)
        zero_mask = b_obs <= 1.0
        s0_est = float(np.mean(y_pos[zero_mask])) if np.any(zero_mask) else float(y_pos[np.argmin(b_obs)])
        s0_est = float(np.clip(s0_est, PARAM_LOWER[0], PARAM_UPPER[0]))

        hi_mask = b_obs >= 200.0
        if np.count_nonzero(hi_mask) >= 2 and np.ptp(b_obs[hi_mask]) > 50.0:
            slope, _ = np.polyfit(b_obs[hi_mask], np.log(y_pos[hi_mask] / s0_est), 1)
            d_est = float(np.clip(-slope, 5e-4, 2.5e-3))
        else:
            d_est = 1.1e-3
        return s0_est, d_est

    def _posterior_particles(
        self,
        b_obs: np.ndarray,
        y_obs: np.ndarray,
        sigma: float,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact discrete Bayesian posterior weights over (f, D*) grid."""
        s0_est, d_est = self._estimate_s0_d(b_obs, y_obs)
        e_d = np.exp(-b_obs * d_est)

        particles = []
        log_liks = []
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        for f_val in self._f_grid:
            base = (1.0 - f_val) * e_d
            for ds_val in self._ds_grid:
                pred = s0_est * (base + f_val * np.exp(-b_obs * ds_val))
                ll = -float(np.sum((y_obs - pred) ** 2)) * inv_2s2
                particles.append([s0_est, f_val, d_est, ds_val])
                log_liks.append(ll)

        pts = np.asarray(particles, dtype=np.float64)
        lls = np.asarray(log_liks, dtype=np.float64)
        lls = lls - np.max(lls)
        probs = np.exp(lls)
        probs /= np.sum(probs)

        top_idx = np.argsort(probs)[::-1][:top_k]
        top_pts = pts[top_idx]
        top_probs = probs[top_idx]
        top_probs /= np.sum(top_probs)
        return top_pts, top_probs

    def select_next_bvalue(
        self,
        b_obs: np.ndarray,
        y_obs: np.ndarray,
        sigma: float,
    ) -> float:
        """Select next b-value minimizing Bayesian Ds-optimal (f, D*) covariance."""
        pts, probs = self._posterior_particles(b_obs, y_obs, sigma, top_k=10)
        inv_sigma2 = 1.0 / (sigma * sigma)
        s = PARAM_SCALE
        eye4 = self.prior_ridge * np.eye(4, dtype=np.float64)

        scores = np.zeros(self.candidate_bvalues.size, dtype=np.float64)
        for p_idx in range(pts.shape[0]):
            th = pts[p_idx]
            w_p = probs[p_idx]
            fim_cur = fisher_information(b_obs, th, sigma)
            fim_cur_s = (s[:, None] * fim_cur) * s[None, :] + eye4
            f_inv = np.linalg.inv(fim_cur_s)

            j_cand_s = ivim_jacobian(self.candidate_bvalues, th) * s[None, :]
            u = j_cand_s * np.sqrt(inv_sigma2)
            fu = u @ f_inv
            denom = 1.0 + np.sum(fu * u, axis=1)

            # Exact rank-1 updated 2x2 covariance sub-block for perfusion parameters (f, D*)
            c11 = np.maximum(f_inv[1, 1] - (fu[:, 1] ** 2) / denom, 1e-12)
            c33 = np.maximum(f_inv[3, 3] - (fu[:, 3] ** 2) / denom, 1e-12)
            c13 = f_inv[1, 3] - (fu[:, 1] * fu[:, 3]) / denom
            det2 = np.maximum(c11 * c33 - c13 * c13, 1e-20)

            # Bayesian Ds-optimality on (f, D*) + marginal D* log-variance focus
            scores += w_p * (0.5 * np.log(det2) + 0.5 * np.log(c33))

        best_idx = int(np.argmin(scores))
        return float(self.candidate_bvalues[best_idx])

    def run_adaptive_voxel(
        self,
        theta_true: np.ndarray,
        snr: float,
        rng: np.random.Generator,
    ) -> AdaptiveAcquisitionResult:
        """Execute full sequential adaptive acquisition on a single simulated voxel."""
        sigma = float(theta_true[0]) / float(snr)
        b_list = list(self.pilot_bvalues.tolist())
        y_list = list(simulate_rician_signal(self.pilot_bvalues, theta_true, snr, rng).tolist())

        # Posterior-mean pilot estimate for diagnostic logging
        pts0, probs0 = self._posterior_particles(np.array(b_list), np.array(y_list), sigma)
        pilot_theta = np.sum(pts0 * probs0[:, None], axis=0)

        remaining = self.total_budget - len(b_list)
        for _ in range(remaining):
            b_arr = np.array(b_list, dtype=np.float64)
            y_arr = np.array(y_list, dtype=np.float64)
            b_next = self.select_next_bvalue(b_arr, y_arr, sigma)
            y_next = float(simulate_rician_signal(np.array([b_next]), theta_true, snr, rng)[0])
            b_list.append(b_next)
            y_list.append(y_next)

        b_final = np.array(b_list, dtype=np.float64)
        y_final = np.array(y_list, dtype=np.float64)
        # Warm-start from final Bayesian posterior mean + segmented warm start, pick lower SSE
        pts_f, probs_f = self._posterior_particles(b_final, y_final, sigma)
        bayes_init = np.sum(pts_f * probs_f[:, None], axis=0)

        th_a, railed_a = fit_ivim_nlls(b_final, y_final, x0=bayes_init, max_nfev=120)
        th_b, railed_b = fit_ivim_nlls(b_final, y_final, x0=None, max_nfev=120)
        sse_a = float(np.sum((ivim_signal(b_final, th_a) - y_final) ** 2))
        sse_b = float(np.sum((ivim_signal(b_final, th_b) - y_final) ** 2))
        if sse_b < sse_a:
            theta_final, railed_final = th_b, railed_b
        else:
            theta_final, railed_final = th_a, railed_a

        cov = crlb_covariance(b_final, theta_final, sigma)
        rel_crlb = float(np.sqrt(max(cov[3, 3], 0.0)) / max(theta_final[3], 1e-8))
        return AdaptiveAcquisitionResult(
            b_values=b_final,
            measurements=y_final,
            theta_hat=theta_final,
            dstar_railed=railed_final,
            pilot_theta=pilot_theta,
            final_rel_crlb_dstar=rel_crlb,
        )


class MondrianConformalCalibrator:
    """Group-stratified (Mondrian) split-conformal prediction intervals for D*."""

    def __init__(self, alpha: float = 0.10, n_groups: int = 3) -> None:
        self.alpha = float(alpha)
        self.n_groups = int(n_groups)
        self.edges_: np.ndarray | None = None
        self.quantiles_: np.ndarray | None = None

    def _assign_group(self, dstar_hat: np.ndarray) -> np.ndarray:
        assert self.edges_ is not None
        return np.digitize(dstar_hat, self.edges_, right=False)

    def fit(
        self,
        dstar_true: np.ndarray,
        dstar_hat: np.ndarray,
        scale: np.ndarray,
    ) -> "MondrianConformalCalibrator":
        d_true = np.asarray(dstar_true, dtype=np.float64)
        d_hat = np.asarray(dstar_hat, dtype=np.float64)
        sc = np.maximum(np.asarray(scale, dtype=np.float64), 1e-4)

        qs = np.linspace(0.0, 1.0, self.n_groups + 1)[1:-1]
        self.edges_ = np.quantile(d_hat, qs)
        groups = self._assign_group(d_hat)
        scores = np.abs(d_true - d_hat) / sc

        quantiles = np.empty(self.n_groups, dtype=np.float64)
        global_q = float(np.quantile(scores, min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / len(scores)))))
        for g in range(self.n_groups):
            g_scores = scores[groups == g]
            if g_scores.size < 5:
                quantiles[g] = global_q
            else:
                level = min(1.0, np.ceil((1.0 - self.alpha) * (g_scores.size + 1)) / g_scores.size)
                quantiles[g] = float(np.quantile(g_scores, level, method="higher"))
        self.quantiles_ = quantiles
        return self

    def predict_intervals(
        self,
        dstar_hat: np.ndarray,
        scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.quantiles_ is not None
        d_hat = np.asarray(dstar_hat, dtype=np.float64)
        sc = np.maximum(np.asarray(scale, dtype=np.float64), 1e-4)
        groups = self._assign_group(d_hat)
        half_width = self.quantiles_[groups] * sc
        lo = np.maximum(PARAM_LOWER[3], d_hat - half_width)
        hi = np.minimum(PARAM_UPPER[3], d_hat + half_width)
        return lo, hi
