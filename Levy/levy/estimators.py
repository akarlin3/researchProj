r"""Bounded NLLS, Log-Linear, Padé Estimators, Boundary-Railing & Conformal Calibration.

Implements:
1. Explicit box-constrained parameter bounds ``alpha in [0.1, 1.0]`` and
   ``beta in [0.1, 1.0]`` with boundary-railing detection (upper Gaussian integer
   ceiling ``alpha -> 1.0`` and lower floor ``alpha -> 0.1``).
2. Weighted double-logarithmic linear estimator (``fit_log_linear`` / ``fit_log_linear_batch``)
   for stretched-exponential decay and fast initialization.
3. Rational global ``[1/2]`` Padé estimator (``fit_pade`` / ``fit_pade_batch``) following
   Ingo et al. (2017) with analytical Padé Jacobians.
4. Bounded Trust-Region Reflective NLLS (``fit_nlls`` via ``scipy.optimize.least_squares``
   with ``method='trf'``, plus vectorized multi-start ``fit_nlls_batch`` for deterministic
   ``N = 5,000`` Monte Carlo sweeps).
5. Split-Conformal and Conformalized Quantile Regression (CQR; Romano et al., 2019)
   interval wrappers via exact HiGHS linear programming pinball-loss regression.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import optimize, sparse, stats

from . import fim, forward

ALPHA_BOUNDS: tuple[float, float] = (0.1, 1.0)
BETA_BOUNDS: tuple[float, float] = (0.1, 1.0)
D_BOUNDS: tuple[float, float] = (5e-5, 1e-2)
S0_BOUNDS: tuple[float, float] = (0.1, 5.0)
RAILING_TOL: float = 1e-3


# --------------------------------------------------------------------------- #
# Boundary-Railing Detection                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RailingSummary:
    """Explicit boundary-railing masks and empirical rates on ``alpha`` and ``beta``."""

    alpha_upper: np.ndarray
    alpha_lower: np.ndarray
    alpha_any: np.ndarray
    beta_upper: np.ndarray | None
    beta_lower: np.ndarray | None
    beta_any: np.ndarray | None
    any_railed: np.ndarray

    @property
    def alpha_upper_rate(self) -> float:
        return float(np.mean(self.alpha_upper))

    @property
    def alpha_lower_rate(self) -> float:
        return float(np.mean(self.alpha_lower))

    @property
    def alpha_total_rate(self) -> float:
        return float(np.mean(self.alpha_any))

    @property
    def beta_upper_rate(self) -> float | None:
        return None if self.beta_upper is None else float(np.mean(self.beta_upper))

    @property
    def beta_lower_rate(self) -> float | None:
        return None if self.beta_lower is None else float(np.mean(self.beta_lower))

    @property
    def beta_total_rate(self) -> float | None:
        return None if self.beta_any is None else float(np.mean(self.beta_any))

    @property
    def any_railed_rate(self) -> float:
        return float(np.mean(self.any_railed))

    def to_dict(self) -> dict[str, float | None]:
        return {
            "alpha_upper_rate": self.alpha_upper_rate,
            "alpha_lower_rate": self.alpha_lower_rate,
            "alpha_total_rate": self.alpha_total_rate,
            "beta_upper_rate": self.beta_upper_rate,
            "beta_lower_rate": self.beta_lower_rate,
            "beta_total_rate": self.beta_total_rate,
            "any_railed_rate": self.any_railed_rate,
        }


def detect_boundary_railing(
    alpha_hat,
    beta_hat=None,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    beta_bounds: tuple[float, float] = BETA_BOUNDS,
    tol: float = RAILING_TOL,
) -> RailingSummary:
    """Detect estimates railed against ``alpha in [0.1, 1.0]`` and ``beta in [0.1, 1.0]``."""
    a = np.atleast_1d(np.asarray(alpha_hat, dtype=float))
    a_lo = a <= (alpha_bounds[0] + tol)
    a_hi = a >= (alpha_bounds[1] - tol)
    a_any = a_lo | a_hi

    if beta_hat is None:
        return RailingSummary(
            alpha_upper=a_hi,
            alpha_lower=a_lo,
            alpha_any=a_any,
            beta_upper=None,
            beta_lower=None,
            beta_any=None,
            any_railed=a_any,
        )

    bt = np.atleast_1d(np.asarray(beta_hat, dtype=float))
    b_lo = bt <= (beta_bounds[0] + tol)
    b_hi = bt >= (beta_bounds[1] - tol)
    b_any = b_lo | b_hi
    return RailingSummary(
        alpha_upper=a_hi,
        alpha_lower=a_lo,
        alpha_any=a_any,
        beta_upper=b_hi,
        beta_lower=b_lo,
        beta_any=b_any,
        any_railed=a_any | b_any,
    )


@dataclass(frozen=True)
class FitResult:
    """Single-voxel estimation result with explicit boundary-railing flags."""

    theta_hat: np.ndarray
    D_hat: float
    alpha_hat: float
    beta_hat: float | None
    S0_hat: float
    rss: float
    railed_alpha_upper: bool
    railed_alpha_lower: bool
    railed_beta_upper: bool | None
    railed_beta_lower: bool | None
    converged: bool

    @property
    def railed_alpha(self) -> bool:
        return bool(self.railed_alpha_upper or self.railed_alpha_lower)


@dataclass(frozen=True)
class BatchFitResult:
    """Batched estimation output over ``N`` Monte Carlo realizations."""

    theta_hat: np.ndarray          # (N, P)
    D_hat: np.ndarray              # (N,)
    alpha_hat: np.ndarray          # (N,)
    beta_hat: np.ndarray | None    # (N,) or None
    S0_hat: np.ndarray             # (N,)
    rss: np.ndarray                # (N,)
    railing: RailingSummary


# --------------------------------------------------------------------------- #
# 1. Weighted Double-Logarithmic Linear Estimator                             #
# --------------------------------------------------------------------------- #
def fit_log_linear_batch(
    b,
    M_batch,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_BOUNDS,
) -> BatchFitResult:
    r"""Vectorized double-log linear estimator for ``S(b)/S0 = exp(-(b D)^alpha)``.

    Transforms ``y_i = ln(-ln(M(b_i) / S0_hat)) = alpha * ln(b_i) + alpha * ln(D)``
    with delta-method inverse-variance weights ``w_i = (M_i * ln(M_i / S0_hat))^2``.
    """
    b_arr = np.asarray(b, dtype=float)
    M = np.atleast_2d(np.asarray(M_batch, dtype=float))
    N = M.shape[0]

    b0_mask = b_arr == 0.0
    if np.any(b0_mask):
        S0_hat = np.clip(np.mean(M[:, b0_mask], axis=1), S0_bounds[0], S0_bounds[1])
    else:
        S0_hat = np.clip(np.max(M, axis=1), S0_bounds[0], S0_bounds[1])

    pos_b = b_arr > 0.0
    b_pos = b_arr[pos_b]
    x = np.log(b_pos)[None, :]                      # (1, m_pos)
    ratio = M[:, pos_b] / S0_hat[:, None]           # (N, m_pos)

    valid = (ratio > 0.03) & (ratio < 0.97)
    ratio_safe = np.clip(ratio, 0.03, 0.97)
    neg_ln = -np.log(ratio_safe)
    y = np.log(neg_ln)                              # (N, m_pos)

    # Delta-method weight: Var(ln(-ln(M/S0))) ~ sigma^2 / (M * ln(M/S0))^2
    w = np.where(valid, (M[:, pos_b] * neg_ln) ** 2, 0.0)
    valid_counts = np.sum(valid, axis=1)
    fallback = valid_counts < 2
    if np.any(fallback):
        w[fallback] = 1.0

    W_sum = np.maximum(np.sum(w, axis=1), 1e-18)
    x_bar = np.sum(w * x, axis=1) / W_sum
    y_bar = np.sum(w * y, axis=1) / W_sum
    dx = x - x_bar[:, None]
    dy = y - y_bar[:, None]
    Sxx = np.maximum(np.sum(w * dx * dx, axis=1), 1e-18)
    Sxy = np.sum(w * dx * dy, axis=1)

    alpha_raw = Sxy / Sxx
    intercept = y_bar - alpha_raw * x_bar
    alpha_hat = np.clip(alpha_raw, alpha_bounds[0], alpha_bounds[1])
    # Re-estimate intercept at clipped alpha_hat so D_hat remains consistent!
    intercept_clipped = y_bar - alpha_hat * x_bar
    D_hat = np.clip(np.exp(intercept_clipped / alpha_hat), D_bounds[0], D_bounds[1])

    pred = S0_hat[:, None] * np.exp(-((b_arr[None, :] * D_hat[:, None]) ** alpha_hat[:, None]))
    rss = np.sum((M - pred) ** 2, axis=1)
    theta_hat = np.column_stack([D_hat, alpha_hat, S0_hat])
    railing = detect_boundary_railing(alpha_hat, None, alpha_bounds=alpha_bounds)
    return BatchFitResult(
        theta_hat=theta_hat,
        D_hat=D_hat,
        alpha_hat=alpha_hat,
        beta_hat=None,
        S0_hat=S0_hat,
        rss=rss,
        railing=railing,
    )


def fit_log_linear(
    b,
    M,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_bounds if "S0_bounds" in globals() else S0_BOUNDS,
) -> FitResult:
    """Single-voxel double-logarithmic linear estimator."""
    batch = fit_log_linear_batch(
        b, np.asarray(M, dtype=float)[None, :], alpha_bounds=alpha_bounds, D_bounds=D_bounds, S0_bounds=S0_bounds
    )
    return FitResult(
        theta_hat=batch.theta_hat[0],
        D_hat=float(batch.D_hat[0]),
        alpha_hat=float(batch.alpha_hat[0]),
        beta_hat=None,
        S0_hat=float(batch.S0_hat[0]),
        rss=float(batch.rss[0]),
        railed_alpha_upper=bool(batch.railing.alpha_upper[0]),
        railed_alpha_lower=bool(batch.railing.alpha_lower[0]),
        railed_beta_upper=None,
        railed_beta_lower=None,
        converged=True,
    )


# --------------------------------------------------------------------------- #
# Batched Projected Trust-Region Levenberg-Marquardt Engine                   #
# --------------------------------------------------------------------------- #
def _eval_batch_model_and_jac(
    b_arr: np.ndarray,
    th_scaled: np.ndarray,
    scales: np.ndarray,
    signal_model: Literal["ctrw", "kww"],
    ctrw_eval: Literal["fast_lut", "exact", "pade"],
    fixed_beta: float | None,
):
    """Evaluate signal ``(B, M)`` and scaled Jacobian ``(B, M, P)`` in vectorized C/NumPy."""
    th = th_scaled * scales[None, :]
    B = th.shape[0]
    M = b_arr.size

    if signal_model == "kww":
        D = th[:, 0:1]
        a = th[:, 1:2]
        S0 = th[:, 2:3]
        bD = b_arr[None, :] * D
        pos = bD > 0.0
        bD_s = np.where(pos, bD, 1.0)
        u = np.where(pos, bD_s ** a, 0.0)
        eu = np.exp(-u)
        S = S0 * eu

        J = np.empty((B, M, 3), dtype=float)
        J[:, :, 0] = np.where(pos, -S * a * u / D, 0.0) * scales[0]
        J[:, :, 1] = np.where(pos, -S * u * np.log(bD_s), 0.0) * scales[1]
        J[:, :, 2] = eu * scales[2]
        return S, J

    # CTRW model
    if fixed_beta is None:
        D = th[:, 0:1]
        a = th[:, 1]
        bt = th[:, 2:3]
        S0 = th[:, 3:4]
    else:
        D = th[:, 0:1]
        a = th[:, 1]
        bt = np.full((B, 1), float(fixed_beta), dtype=float)
        S0 = th[:, 2:3]

    bD = b_arr[None, :] * D
    pos = bD > 0.0
    bD_s = np.where(pos, bD, 1.0)
    z = np.where(pos, bD_s ** bt, 0.0)

    if ctrw_eval == "pade":
        E, dEz, dEa = forward.mittag_leffler_pade_with_derivs(z, a[:, None])
    elif ctrw_eval == "fast_lut":
        E, dEz, dEa = forward.mittag_leffler_batch_fast(z, a)
    else:
        E, dEz, dEa = forward.mittag_leffler_batch_exact(z, a)

    S = S0 * E
    if fixed_beta is not None:
        J = np.empty((B, M, 3), dtype=float)
        J[:, :, 0] = np.where(pos, S0 * dEz * bt * z / D, 0.0) * scales[0]
        J[:, :, 1] = (S0 * dEa) * scales[1]
        J[:, :, 2] = E * scales[2]
        return S, J

    J = np.empty((B, M, 4), dtype=float)
    J[:, :, 0] = np.where(pos, S0 * dEz * bt * z / D, 0.0) * scales[0]
    J[:, :, 1] = (S0 * dEa) * scales[1]
    J[:, :, 2] = np.where(pos, S0 * dEz * z * np.log(bD_s), 0.0) * scales[2]
    J[:, :, 3] = E * scales[3]
    return S, J


def _multi_start_warm_init(
    b_arr: np.ndarray,
    M: np.ndarray,
    signal_model: Literal["ctrw", "kww"],
    ctrw_eval: Literal["fast_lut", "pade"],
    fixed_beta: float | None,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Select the lowest-RSS warm-start candidate across a deterministic multi-start grid."""
    N = M.shape[0]
    ll = fit_log_linear_batch(
        b_arr, M, alpha_bounds=(lo[1], hi[1]), D_bounds=(lo[0], hi[0]), S0_bounds=(lo[-1], hi[-1])
    )
    S0_0 = np.clip(ll.S0_hat, lo[-1], hi[-1])
    D_0 = np.clip(ll.D_hat, lo[0], hi[0])

    if signal_model == "kww":
        # Candidate 0: log-linear; Candidates 1..4: interior alpha anchors with matched D
        cands = [np.column_stack([D_0, np.clip(ll.alpha_hat, lo[1], hi[1]), S0_0])]
        b_mid = float(np.median(b_arr[b_arr > 0])) if np.any(b_arr > 0) else 500.0
        mid_idx = int(np.argmin(np.abs(b_arr - b_mid)))
        att_mid = np.clip(M[:, mid_idx] / S0_0, 0.05, 0.95)
        neg_ln_mid = -np.log(att_mid)
        for a_grid in (0.20, 0.50, 0.78, 0.96):
            a_c = float(np.clip(a_grid, lo[1], hi[1]))
            D_c = np.clip((neg_ln_mid ** (1.0 / a_c)) / b_mid, lo[0], hi[0])
            cands.append(np.column_stack([D_c, np.full(N, a_c), S0_0]))

        best_th = cands[0].copy()
        best_rss = np.full(N, np.inf)
        scales = np.ones(3)
        for cand in cands:
            S_c, _ = _eval_batch_model_and_jac(b_arr, cand, scales, "kww", ctrw_eval, None)
            rss_c = np.sum((M - S_c) ** 2, axis=1)
            improve = rss_c < best_rss
            best_th[improve] = cand[improve]
            best_rss[improve] = rss_c[improve]
        return best_th

    # CTRW candidates
    b_pos = b_arr[b_arr > 0]
    b_ref = float(np.percentile(b_pos, 60)) if b_pos.size else 500.0
    ref_idx = int(np.argmin(np.abs(b_arr - b_ref)))
    att_ref = np.clip(M[:, ref_idx] / S0_0, 0.08, 0.94)

    from scipy import special as _sp
    cands = []
    if fixed_beta is not None:
        bt_val = float(fixed_beta)
        cands.append(np.column_stack([D_0, np.clip(ll.alpha_hat, lo[1], hi[1]), S0_0]))
        for a_grid in (0.18, 0.45, 0.72, 0.95):
            a_c = float(np.clip(a_grid, lo[1], hi[1]))
            # Match 1st-order attenuation: 1 - att_ref ~ (b_ref D)^bt / Gamma(1 + a)
            z_est = np.maximum((1.0 - att_ref) * _sp.gamma(1.0 + a_c) / np.maximum(att_ref, 0.25), 1e-3)
            D_c = np.clip((z_est ** (1.0 / bt_val)) / b_ref, lo[0], hi[0])
            cands.append(np.column_stack([D_c, np.full(N, a_c), S0_0]))
        scales = np.ones(3)
    else:
        cands.append(
            np.column_stack([
                D_0,
                np.full(N, np.clip(0.80, lo[1], hi[1])),
                np.clip(ll.alpha_hat, lo[2], hi[2]),
                S0_0,
            ])
        )
        for a_grid in (0.20, 0.55, 0.85, 0.98):
            for b_grid in (0.30, 0.65, 0.92):
                a_c = float(np.clip(a_grid, lo[1], hi[1]))
                b_c = float(np.clip(b_grid, lo[2], hi[2]))
                z_est = np.maximum((1.0 - att_ref) * _sp.gamma(1.0 + a_c) / np.maximum(att_ref, 0.25), 1e-3)
                D_c = np.clip((z_est ** (1.0 / b_c)) / b_ref, lo[0], hi[0])
                cands.append(np.column_stack([D_c, np.full(N, a_c), np.full(N, b_c), S0_0]))
        scales = np.ones(4)

    best_th = cands[0].copy()
    best_rss = np.full(N, np.inf)
    for cand in cands:
        S_c, _ = _eval_batch_model_and_jac(b_arr, cand, scales, "ctrw", ctrw_eval, fixed_beta)
        rss_c = np.sum((M - S_c) ** 2, axis=1)
        improve = rss_c < best_rss
        best_th[improve] = cand[improve]
        best_rss[improve] = rss_c[improve]
    return best_th


def _run_projected_tr_lm(
    b_arr: np.ndarray,
    M: np.ndarray,
    th_init: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    scales: np.ndarray,
    signal_model: Literal["ctrw", "kww"],
    ctrw_eval: Literal["fast_lut", "exact", "pade"],
    fixed_beta: float | None,
    max_iter: int = 32,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Projected Levenberg-Marquardt solver with active-set masking."""
    N, P = th_init.shape
    lo_s = lo / scales
    hi_s = hi / scales
    x = np.clip(th_init / scales[None, :], lo_s[None, :], hi_s[None, :])

    S, J = _eval_batch_model_and_jac(b_arr, x, scales, signal_model, ctrw_eval, fixed_beta)
    res = S - M
    cost = 0.5 * np.sum(res * res, axis=1)
    lam = np.full(N, 1e-2, dtype=float)
    active = np.ones(N, dtype=bool)
    eye_P = np.eye(P, dtype=float)[None, :, :]

    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        xa = x[idx]
        Ja = J[idx]
        resa = res[idx]
        costa = cost[idx]
        lama = lam[idx]

        # Normal equations: H = J^T J, g = J^T r
        H = np.einsum("bmi,bmj->bij", Ja, Ja)
        g = np.einsum("bmi,bm->bi", Ja, resa)

        # Projected gradient norm check at box bounds
        x_pg = np.clip(xa - g, lo_s[None, :], hi_s[None, :]) - xa
        pg_norm = np.max(np.abs(x_pg), axis=1)
        done_local = pg_norm < tol
        if np.any(done_local):
            active[idx[done_local]] = False
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            xa = x[idx]
            Ja = J[idx]
            resa = res[idx]
            costa = cost[idx]
            lama = lam[idx]
            H = H[~done_local]
            g = g[~done_local]

        diag_H = np.maximum(np.diagonal(H, axis1=1, axis2=2), 1e-6)
        damp = lama[:, None, None] * (diag_H[:, :, None] * eye_P + 1e-6 * eye_P)
        try:
            step = np.linalg.solve(H + damp, -g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            step = -0.05 * g

        x_trial = np.clip(xa + step, lo_s[None, :], hi_s[None, :])
        actual_step = x_trial - xa

        # Also check projected Cauchy gradient step when LM step gets clipped tightly
        S_tr, J_tr = _eval_batch_model_and_jac(
            b_arr, x_trial, scales, signal_model, ctrw_eval, fixed_beta
        )
        res_tr = S_tr - M[idx]
        cost_tr = 0.5 * np.sum(res_tr * res_tr, axis=1)

        accepted = cost_tr < costa
        if np.any(accepted):
            acc_global = idx[accepted]
            x[acc_global] = x_trial[accepted]
            S[acc_global] = S_tr[accepted]
            J[acc_global] = J_tr[accepted]
            res[acc_global] = res_tr[accepted]
            cost[acc_global] = cost_tr[accepted]
            lam[acc_global] = np.maximum(lama[accepted] * 0.35, 1e-9)

            step_norm = np.max(np.abs(actual_step[accepted]), axis=1)
            rel_drop = (costa[accepted] - cost_tr[accepted]) / np.maximum(costa[accepted], 1e-12)
            conv = (step_norm < tol) | (rel_drop < 1e-10)
            active[acc_global[conv]] = False

        rejected = ~accepted
        if np.any(rejected):
            rej_global = idx[rejected]
            lam[rej_global] = np.minimum(lama[rejected] * 5.0, 1e8)
            active[rej_global[lam[rej_global] >= 1e8]] = False

    return x * scales[None, :], 2.0 * cost


# --------------------------------------------------------------------------- #
# 2. Rational Padé Estimator                                                  #
# --------------------------------------------------------------------------- #
def fit_pade_batch(
    b,
    M_batch,
    fixed_beta: float | None = None,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    beta_bounds: tuple[float, float] = BETA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_BOUNDS,
) -> BatchFitResult:
    """Bounded trust-region estimator using the global ``[1/2]`` Mittag-Leffler Padé model."""
    b_arr = np.asarray(b, dtype=float)
    M = np.atleast_2d(np.asarray(M_batch, dtype=float))

    if fixed_beta is None:
        lo = np.array([D_bounds[0], alpha_bounds[0], beta_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], beta_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0, 1.0], dtype=float)
    else:
        lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0], dtype=float)

    th0 = _multi_start_warm_init(b_arr, M, "ctrw", "pade", fixed_beta, lo, hi)
    th_hat, rss = _run_projected_tr_lm(
        b_arr, M, th0, lo, hi, scales, "ctrw", "pade", fixed_beta, max_iter=35, tol=1e-7
    )

    D_hat = th_hat[:, 0]
    alpha_hat = th_hat[:, 1]
    beta_hat = th_hat[:, 2] if fixed_beta is None else None
    S0_hat = th_hat[:, -1]
    railing = detect_boundary_railing(
        alpha_hat, beta_hat, alpha_bounds=alpha_bounds, beta_bounds=beta_bounds
    )
    return BatchFitResult(
        theta_hat=th_hat,
        D_hat=D_hat,
        alpha_hat=alpha_hat,
        beta_hat=beta_hat,
        S0_hat=S0_hat,
        rss=rss,
        railing=railing,
    )


def fit_pade(
    b,
    M,
    fixed_beta: float | None = None,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    beta_bounds: tuple[float, float] = BETA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_BOUNDS,
) -> FitResult:
    """Single-voxel bounded trust-region ``[1/2]`` Padé estimator via ``scipy.optimize.least_squares``."""
    b_arr = np.asarray(b, dtype=float)
    y = np.asarray(M, dtype=float)
    init_res = fit_pade_batch(
        b_arr, y[None, :], fixed_beta=fixed_beta,
        alpha_bounds=alpha_bounds, beta_bounds=beta_bounds, D_bounds=D_bounds, S0_bounds=S0_bounds
    )
    x0 = init_res.theta_hat[0]

    if fixed_beta is None:
        lo = np.array([D_bounds[0], alpha_bounds[0], beta_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], beta_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0, 1.0], dtype=float)
    else:
        lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0], dtype=float)

    def fun(th):
        if fixed_beta is None:
            return forward.ctrw_signal(b_arr, th[0], th[1], th[2], th[3], method="pade") - y
        return forward.ctrw_signal(b_arr, th[0], th[1], float(fixed_beta), th[2], method="pade") - y

    def jac(th):
        return fim.jacobian_analytical(
            b_arr, th, signal_model="ctrw", ctrw_method="pade", fixed_beta=fixed_beta
        )

    opt = optimize.least_squares(
        fun, np.clip(x0, lo + 1e-12, hi - 1e-12), jac=jac, bounds=(lo, hi), method="trf", x_scale=scales
    )
    th = opt.x if float(np.sum(opt.fun ** 2)) <= float(init_res.rss[0]) else x0
    rss = float(min(np.sum(opt.fun ** 2), init_res.rss[0]))
    bt = float(th[2]) if fixed_beta is None else None
    rail = detect_boundary_railing(th[1], bt, alpha_bounds=alpha_bounds, beta_bounds=beta_bounds)
    return FitResult(
        theta_hat=th,
        D_hat=float(th[0]),
        alpha_hat=float(th[1]),
        beta_hat=bt,
        S0_hat=float(th[-1]),
        rss=rss,
        railed_alpha_upper=bool(rail.alpha_upper[0]),
        railed_alpha_lower=bool(rail.alpha_lower[0]),
        railed_beta_upper=None if rail.beta_upper is None else bool(rail.beta_upper[0]),
        railed_beta_lower=None if rail.beta_lower is None else bool(rail.beta_lower[0]),
        converged=bool(opt.success),
    )


# --------------------------------------------------------------------------- #
# 3. Exact Bounded Trust-Region NLLS Estimator                                #
# --------------------------------------------------------------------------- #
def fit_nlls_batch(
    b,
    M_batch,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    fixed_beta: float | None = None,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    beta_bounds: tuple[float, float] = BETA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_BOUNDS,
    exact_polish_iters: int = 3,
    chunk_size: int = 1250,
) -> BatchFitResult:
    """Deterministic batched bounded Trust-Region NLLS over ``N`` realizations."""
    b_arr = np.asarray(b, dtype=float)
    M_all = np.atleast_2d(np.asarray(M_batch, dtype=float))
    N_total = M_all.shape[0]

    if signal_model == "kww":
        lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0], dtype=float)
    elif signal_model == "ctrw":
        if fixed_beta is None:
            lo = np.array([D_bounds[0], alpha_bounds[0], beta_bounds[0], S0_bounds[0]], dtype=float)
            hi = np.array([D_bounds[1], alpha_bounds[1], beta_bounds[1], S0_bounds[1]], dtype=float)
            scales = np.array([1e-3, 1.0, 1.0, 1.0], dtype=float)
        else:
            lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
            hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
            scales = np.array([1e-3, 1.0, 1.0], dtype=float)
    else:
        raise ValueError(f"Unknown signal_model {signal_model!r}")

    th_out = np.empty((N_total, lo.size), dtype=float)
    rss_out = np.empty(N_total, dtype=float)

    for start in range(0, N_total, chunk_size):
        end = min(start + chunk_size, N_total)
        Mc = M_all[start:end]
        th0 = _multi_start_warm_init(b_arr, Mc, signal_model, "fast_lut", fixed_beta, lo, hi)
        th_c, rss_c = _run_projected_tr_lm(
            b_arr, Mc, th0, lo, hi, scales, signal_model, "fast_lut", fixed_beta, max_iter=30, tol=1e-7
        )
        if signal_model == "ctrw" and exact_polish_iters > 0:
            th_c, rss_c = _run_projected_tr_lm(
                b_arr,
                Mc,
                th_c,
                lo,
                hi,
                scales,
                "ctrw",
                "exact",
                fixed_beta,
                max_iter=exact_polish_iters,
                tol=1e-8,
            )
        th_out[start:end] = th_c
        rss_out[start:end] = rss_c

    D_hat = th_out[:, 0]
    alpha_hat = th_out[:, 1]
    beta_hat = th_out[:, 2] if (signal_model == "ctrw" and fixed_beta is None) else None
    S0_hat = th_out[:, -1]
    railing = detect_boundary_railing(
        alpha_hat, beta_hat, alpha_bounds=alpha_bounds, beta_bounds=beta_bounds
    )
    return BatchFitResult(
        theta_hat=th_out,
        D_hat=D_hat,
        alpha_hat=alpha_hat,
        beta_hat=beta_hat,
        S0_hat=S0_hat,
        rss=rss_out,
        railing=railing,
    )


def fit_nlls(
    b,
    M,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    fixed_beta: float | None = None,
    alpha_bounds: tuple[float, float] = ALPHA_BOUNDS,
    beta_bounds: tuple[float, float] = BETA_BOUNDS,
    D_bounds: tuple[float, float] = D_BOUNDS,
    S0_bounds: tuple[float, float] = S0_BOUNDS,
) -> FitResult:
    """Single-voxel bounded Trust-Region Reflective NLLS via ``scipy.optimize.least_squares``."""
    b_arr = np.asarray(b, dtype=float)
    y = np.asarray(M, dtype=float)

    warm = fit_nlls_batch(
        b_arr,
        y[None, :],
        signal_model=signal_model,
        fixed_beta=fixed_beta,
        alpha_bounds=alpha_bounds,
        beta_bounds=beta_bounds,
        D_bounds=D_bounds,
        S0_bounds=S0_bounds,
        exact_polish_iters=1,
    )
    x0 = warm.theta_hat[0]

    if signal_model == "kww":
        lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
        hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
        scales = np.array([1e-3, 1.0, 1.0], dtype=float)

        def fun(th):
            return forward.stretched_exponential_signal(b_arr, th[0], th[1], th[2]) - y

        def jac(th):
            return fim.jacobian_analytical(b_arr, th, signal_model="kww")

    else:
        if fixed_beta is None:
            lo = np.array([D_bounds[0], alpha_bounds[0], beta_bounds[0], S0_bounds[0]], dtype=float)
            hi = np.array([D_bounds[1], alpha_bounds[1], beta_bounds[1], S0_bounds[1]], dtype=float)
            scales = np.array([1e-3, 1.0, 1.0, 1.0], dtype=float)

            def fun(th):
                return forward.ctrw_signal(b_arr, th[0], th[1], th[2], th[3], method="exact") - y

        else:
            lo = np.array([D_bounds[0], alpha_bounds[0], S0_bounds[0]], dtype=float)
            hi = np.array([D_bounds[1], alpha_bounds[1], S0_bounds[1]], dtype=float)
            scales = np.array([1e-3, 1.0, 1.0], dtype=float)

            def fun(th):
                return forward.ctrw_signal(b_arr, th[0], th[1], float(fixed_beta), th[2], method="exact") - y

        def jac(th):
            return fim.jacobian_analytical(
                b_arr, th, signal_model="ctrw", ctrw_method="exact", fixed_beta=fixed_beta
            )

    x_start = np.clip(x0, lo + 1e-11, hi - 1e-11)
    opt = optimize.least_squares(
        fun, x_start, jac=jac, bounds=(lo, hi), method="trf", x_scale=scales, ftol=1e-10, xtol=1e-10
    )
    rss_trf = float(np.sum(opt.fun ** 2))
    rss_warm = float(warm.rss[0])
    th = opt.x if rss_trf <= rss_warm + 1e-12 else x0
    rss = min(rss_trf, rss_warm)
    bt = float(th[2]) if (signal_model == "ctrw" and fixed_beta is None) else None
    rail = detect_boundary_railing(th[1], bt, alpha_bounds=alpha_bounds, beta_bounds=beta_bounds)

    return FitResult(
        theta_hat=th,
        D_hat=float(th[0]),
        alpha_hat=float(th[1]),
        beta_hat=bt,
        S0_hat=float(th[-1]),
        rss=rss,
        railed_alpha_upper=bool(rail.alpha_upper[0]),
        railed_alpha_lower=bool(rail.alpha_lower[0]),
        railed_beta_upper=None if rail.beta_upper is None else bool(rail.beta_upper[0]),
        railed_beta_lower=None if rail.beta_lower is None else bool(rail.beta_lower[0]),
        converged=bool(opt.success),
    )


# --------------------------------------------------------------------------- #
# 4. Split-Conformal & Conformalized Quantile Regression (CQR) Calibration    #
# --------------------------------------------------------------------------- #
def conformal_quantile(scores, delta: float = 0.10) -> float:
    r"""Finite-sample conformal quantile ``s_{(ceil((n + 1)(1 - delta)))}``."""
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0:
        raise ValueError("scores must be non-empty")
    k = int(np.ceil((n + 1) * (1.0 - float(delta))))
    if k > n:
        return float("inf")
    return float(np.sort(s)[max(k - 1, 0)])


def split_conformal_alpha(
    cal_alpha_hat,
    cal_alpha_true,
    test_alpha_hat,
    delta: float = 0.10,
    support_bounds: tuple[float, float] = ALPHA_BOUNDS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Symmetric residual split-conformal intervals intersected with physical support."""
    cal_pred = np.asarray(cal_alpha_hat, dtype=float)
    cal_true = np.asarray(cal_alpha_true, dtype=float)
    test_pred = np.asarray(test_alpha_hat, dtype=float)

    scores = np.abs(cal_true - cal_pred)
    q = conformal_quantile(scores, delta=delta)
    lo = np.maximum(test_pred - q, support_bounds[0])
    hi = np.minimum(test_pred + q, support_bounds[1])
    return lo, hi, q


def extract_cqr_features(b, M_batch, fit_batch: BatchFitResult) -> np.ndarray:
    """Construct standardized basis features from ``M(b)`` and bounded NLLS estimates for CQR."""
    b_arr = np.asarray(b, dtype=float)
    M = np.atleast_2d(np.asarray(M_batch, dtype=float))
    a_hat = fit_batch.alpha_hat
    log_D = np.log(np.maximum(fit_batch.D_hat, 1e-8))
    S0_hat = np.maximum(fit_batch.S0_hat, 1e-4)
    rmse = np.sqrt(np.maximum(fit_batch.rss, 0.0) / b_arr.size) / S0_hat

    # Normalized signal summary statistics (low-b, mid-b, high-b attenuation)
    norm_M = M / S0_hat[:, None]
    pos_idx = np.flatnonzero(b_arr > 0.0)
    low_m = norm_M[:, pos_idx[0]]
    mid_m = norm_M[:, pos_idx[len(pos_idx) // 2]]
    hi_m = norm_M[:, pos_idx[-1]]

    # Smooth basis capturing heteroscedasticity and boundary skew on alpha_hat in [0.1, 1.0]
    feats = [
        np.ones_like(a_hat),
        a_hat,
        a_hat ** 2,
        a_hat ** 3,
        np.maximum(a_hat - 0.55, 0.0) ** 2,
        np.maximum(0.85 - a_hat, 0.0) ** 2,
        (a_hat >= 1.0 - RAILING_TOL).astype(float),
        (a_hat <= 0.1 + RAILING_TOL).astype(float),
        log_D,
        a_hat * log_D,
        rmse,
        low_m,
        mid_m,
        hi_m,
    ]
    if fit_batch.beta_hat is not None:
        feats.append(fit_batch.beta_hat)
    return np.column_stack(feats)


def fit_linear_quantile_regression(
    X: np.ndarray,
    y: np.ndarray,
    quantile: float,
    l1_reg: float = 1e-4,
) -> np.ndarray:
    r"""Exact pinball-loss quantile regression solved via HiGHS Linear Programming.

    Minimizes :math:`\frac{1}{n} \sum_{i=1}^n \rho_\tau(y_i - x_i^\top w) + \lambda \|w_{1:}\|_1`
    by introducing slack variables :math:`u_i, v_i \ge 0` with :math:`x_i^\top w + u_i - v_i = y_i`.
    """
    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)
    n, p = X_mat.shape
    tau = float(quantile)

    # Variables: [w_pos (p), w_neg (p), u (n), v (n)], all >= 0, w = w_pos - w_neg
    reg_vec = np.full(p, float(l1_reg), dtype=float)
    reg_vec[0] = 0.0  # unpenalized intercept
    c = np.concatenate([
        reg_vec,
        reg_vec,
        np.full(n, tau / n, dtype=float),
        np.full(n, (1.0 - tau) / n, dtype=float),
    ])

    X_sp = sparse.csc_matrix(X_mat)
    eye_n = sparse.eye(n, format="csc")
    A_eq = sparse.hstack([X_sp, -X_sp, eye_n, -eye_n], format="csc")

    res = optimize.linprog(c, A_eq=A_eq, b_eq=y_vec, bounds=(0.0, None), method="highs")
    if not res.success:
        # Fallback to OLS + residual quantile if LP ever encounters degeneracy
        w_ols, *_ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        w_ols[0] += float(np.quantile(y_vec - X_mat @ w_ols, tau))
        return w_ols
    sol = res.x
    return sol[:p] - sol[p : 2 * p]


@dataclass(frozen=True)
class CQRAlphaModel:
    """Trained and conformalized Quantile Regression model for ``alpha``."""

    feat_mean: np.ndarray
    feat_std: np.ndarray
    w_lo: np.ndarray
    w_hi: np.ndarray
    q_offset: float
    delta: float
    support_bounds: tuple[float, float] = ALPHA_BOUNDS

    def _standardize(self, X_raw: np.ndarray) -> np.ndarray:
        X = X_raw.copy()
        X[:, 1:] = (X[:, 1:] - self.feat_mean) / self.feat_std
        return X

    def predict_intervals(self, b, M_test, fit_test: BatchFitResult) -> tuple[np.ndarray, np.ndarray]:
        X_raw = extract_cqr_features(b, M_test, fit_test)
        X = self._standardize(X_raw)
        q_lo = X @ self.w_lo
        q_hi = X @ self.w_hi
        q_lo_ord = np.minimum(q_lo, q_hi)
        q_hi_ord = np.maximum(q_lo, q_hi)
        lo = np.maximum(q_lo_ord - self.q_offset, self.support_bounds[0])
        hi = np.minimum(q_hi_ord + self.q_offset, self.support_bounds[1])
        return lo, hi


def fit_cqr_alpha(
    b,
    M_train,
    fit_train: BatchFitResult,
    alpha_train_true,
    M_cal,
    fit_cal: BatchFitResult,
    alpha_cal_true,
    delta: float = 0.10,
    support_bounds: tuple[float, float] = ALPHA_BOUNDS,
) -> CQRAlphaModel:
    """Fit conditional quantile regressions on ``train`` and conformalize on disjoint ``cal``."""
    X_tr_raw = extract_cqr_features(b, M_train, fit_train)
    feat_mean = np.mean(X_tr_raw[:, 1:], axis=0)
    feat_std = np.std(X_tr_raw[:, 1:], axis=0) + 1e-8

    X_tr = X_tr_raw.copy()
    X_tr[:, 1:] = (X_tr[:, 1:] - feat_mean) / feat_std
    y_tr = np.asarray(alpha_train_true, dtype=float)

    w_lo = fit_linear_quantile_regression(X_tr, y_tr, quantile=0.5 * delta, l1_reg=2e-4)
    w_hi = fit_linear_quantile_regression(X_tr, y_tr, quantile=1.0 - 0.5 * delta, l1_reg=2e-4)

    X_cal_raw = extract_cqr_features(b, M_cal, fit_cal)
    X_cal = X_cal_raw.copy()
    X_cal[:, 1:] = (X_cal[:, 1:] - feat_mean) / feat_std
    y_cal = np.asarray(alpha_cal_true, dtype=float)

    cal_q_lo_raw = X_cal @ w_lo
    cal_q_hi_raw = X_cal @ w_hi
    cal_q_lo = np.minimum(cal_q_lo_raw, cal_q_hi_raw)
    cal_q_hi = np.maximum(cal_q_lo_raw, cal_q_hi_raw)

    # Romano, Patterson & Candes (2019) CQR conformity score
    scores = np.maximum(cal_q_lo - y_cal, y_cal - cal_q_hi)
    q_offset = conformal_quantile(scores, delta=delta)

    return CQRAlphaModel(
        feat_mean=feat_mean,
        feat_std=feat_std,
        w_lo=w_lo,
        w_hi=w_hi,
        q_offset=q_offset,
        delta=float(delta),
        support_bounds=support_bounds,
    )


def wald_crlb_alpha_intervals(
    b,
    fit_batch: BatchFitResult,
    snr: float,
    delta: float = 0.10,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    fixed_beta: float | None = None,
    support_bounds: tuple[float, float] = ALPHA_BOUNDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized plug-in CRLB Wald intervals ``alpha_hat +- z_{1-delta/2} * CRLB_se(theta_hat)``."""
    b_arr = np.asarray(b, dtype=float)
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * float(delta)))
    th = fit_batch.theta_hat
    P = th.shape[1]
    scales = np.ones(P, dtype=float)
    scales[0] = 1e-3

    S, J_scaled = _eval_batch_model_and_jac(
        b_arr, th / scales[None, :], scales, signal_model, "exact", fixed_beta
    )
    sigma = np.maximum(fit_batch.S0_hat, 1e-4) / float(snr)  # (N,)
    w = fim.rician_info_factor(S / sigma[:, None]) / (sigma[:, None] ** 2)  # (N, M)
    fim_scaled = np.einsum("bm,bmi,bmj->bij", w, J_scaled, J_scaled)
    # Tiny ridge guard on boundary-singular points before inversion
    reg = 1e-12 * np.eye(P, dtype=float)[None, :, :]
    cov_scaled = np.linalg.inv(fim_scaled + reg)
    # Index 1 has scale 1.0 (alpha)
    se_hat = np.sqrt(np.maximum(cov_scaled[:, 1, 1], 0.0))

    lo = np.maximum(fit_batch.alpha_hat - z_crit * se_hat, support_bounds[0])
    hi = np.minimum(fit_batch.alpha_hat + z_crit * se_hat, support_bounds[1])
    return lo, hi


def evaluate_intervals(lower, upper, y_true, delta: float = 0.10) -> dict[str, float]:
    """Compute empirical coverage, mean/median interval width, and Winkler interval score."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    y = np.asarray(y_true, dtype=float)
    widths = hi - lo
    covered = (y >= lo) & (y <= hi)
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    winkler = widths + (2.0 / float(delta)) * (below + above)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "winkler_score": float(np.mean(winkler)),
    }
