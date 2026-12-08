r"""Fisher Information Matrix, Cramér-Rao Lower Bounds, and Collinearity Diagnostics.

Provides:
- Closed-form analytical Jacobians ``jacobian_analytical`` and exact forward-mode
  automatic-differentiation Jacobians ``jacobian_autodiff`` for both
  4-parameter CTRW :math:`\theta = (D_\alpha, \alpha, \beta, S_0)` (plus 3-parameter
  fixed-:math:`\beta` CTRW subdiffusion) and 3-parameter stretched-exponential KWW
  :math:`\theta = (D_{\mathrm{app}}, \alpha, S_0)`.
- Exact Rician and Gaussian Fisher Information Matrices :math:`I(\theta)`.
- Cramér-Rao Lower Bounds (CRLB), raw and dimensionless condition numbers
  :math:`\kappa(I)`, Jacobian cosine collinearity, inverse-FIM correlation
  :math:`\rho(\alpha, D_\alpha)` and :math:`\rho(\alpha, \beta)`, Variance Inflation
  Factor :math:`\mathrm{VIF}_\alpha`, Taylor-expansion structural rank-deficiency
  diagnostics, and exact :math:`(b_{\max}, \mathrm{SNR})` phase-boundary root finding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import integrate, optimize, special

from . import forward


# --------------------------------------------------------------------------- #
# Rician Fisher Information Factor f(a)                                       #
# --------------------------------------------------------------------------- #
def _rician_info_factor_scalar(a: float) -> float:
    r"""Dimensionless Rician score variance :math:`f(a) = \sigma^2 \mathbb{E}[(\partial_\nu \ln p)^2]`."""
    if a <= 1e-4:
        # Exact Rayleigh asymptotic expansion: f(a) = a^2 + O(a^4) as a -> 0+
        return float(a * a)

    def integrand(m: float) -> float:
        za = m * a
        ive0 = special.ive(0, za)
        ive1 = special.ive(1, za)
        ratio = ive1 / ive0
        weight = m * np.exp(-0.5 * (m - a) ** 2) * ive0
        return (m * ratio - a) ** 2 * weight

    lo = max(0.0, a - 14.0)
    hi = a + 16.0
    val, _ = integrate.quad(integrand, lo, hi, limit=200, epsabs=1e-11, epsrel=1e-11)
    return float(val)


_A_GRID = np.concatenate([[0.0], np.geomspace(1e-4, 250.0, 450)])
_F_GRID = np.array([_rician_info_factor_scalar(float(a)) for a in _A_GRID], dtype=float)


def rician_info_factor(a) -> np.ndarray:
    """Evaluate Rician Fisher information attenuation factor ``f(a)`` in ``[0, 1]``."""
    a_arr = np.asarray(a, dtype=float)
    a_pos = np.maximum(a_arr, 0.0)
    interp = np.interp(np.minimum(a_pos, _A_GRID[-1]), _A_GRID, _F_GRID)
    # Quadratic asymptotic near 0 and Gaussian unit limit for very high SNR
    out = np.where(a_pos <= 1e-4, a_pos * a_pos, interp)
    return np.where(a_pos >= _A_GRID[-1], 1.0, out)


# --------------------------------------------------------------------------- #
# Analytical and Automatic-Differentiation Jacobians                          #
# --------------------------------------------------------------------------- #
def jacobian_analytical(
    b,
    theta,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    ctrw_method: Literal["exact", "pade"] = "exact",
    fixed_beta: float | None = None,
) -> np.ndarray:
    r"""Closed-form analytical Jacobian :math:`J(b; \theta) = \partial S(b) / \partial \theta`.

    Parameter column order:
    - ``signal_model="ctrw"``, ``fixed_beta=None``: ``(D_alpha, alpha, beta, S0)`` -> ``(n_b, 4)``
    - ``signal_model="ctrw"``, ``fixed_beta=beta0``: ``(D_alpha, alpha, S0)`` -> ``(n_b, 3)``
    - ``signal_model="kww"``: ``(D_app, alpha, S0)`` -> ``(n_b, 3)``
    """
    b_arr = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)

    if signal_model == "kww":
        if th.size != 3:
            raise ValueError(f"kww requires theta = (D_app, alpha, S0) of length 3; got {th.size}")
        D_app, alpha, S0 = float(th[0]), float(th[1]), float(th[2])
        bD = b_arr * D_app
        pos = bD > 0.0
        bD_safe = np.where(pos, bD, 1.0)
        u = np.where(pos, bD_safe ** alpha, 0.0)
        exp_u = np.exp(-u)
        S = S0 * exp_u

        dS_dD = np.where(pos, -S * alpha * u / D_app, 0.0)
        dS_da = np.where(pos, -S * u * np.log(bD_safe), 0.0)
        dS_dS0 = exp_u
        return np.column_stack([dS_dD, dS_da, dS_dS0])

    if signal_model != "ctrw":
        raise ValueError(f"Unknown signal_model {signal_model!r}; expected 'ctrw' or 'kww'")

    if fixed_beta is None:
        if th.size != 4:
            raise ValueError(f"4-param ctrw requires theta = (D_alpha, alpha, beta, S0); got {th.size}")
        D_alpha, alpha, beta, S0 = float(th[0]), float(th[1]), float(th[2]), float(th[3])
    else:
        if th.size == 4:
            D_alpha, alpha, beta, S0 = float(th[0]), float(th[1]), float(fixed_beta), float(th[3])
        elif th.size == 3:
            D_alpha, alpha, S0 = float(th[0]), float(th[1]), float(th[2])
            beta = float(fixed_beta)
        else:
            raise ValueError(f"fixed_beta ctrw expects theta of length 3 or 4; got {th.size}")

    bD = b_arr * D_alpha
    pos = bD > 0.0
    bD_safe = np.where(pos, bD, 1.0)
    z = np.where(pos, bD_safe ** beta, 0.0)

    if ctrw_method == "exact":
        E, dE_dz, dE_da = forward.mittag_leffler_exact_with_derivs(z, alpha)
    elif ctrw_method == "pade":
        E, dE_dz, dE_da = forward.mittag_leffler_pade_with_derivs(z, alpha)
    else:
        raise ValueError(f"Analytical Jacobian supports ctrw_method 'exact' or 'pade'; got {ctrw_method!r}")

    dS_dD = np.where(pos, S0 * dE_dz * beta * z / D_alpha, 0.0)
    dS_da = S0 * dE_da
    dS_dS0 = E

    if fixed_beta is not None:
        return np.column_stack([dS_dD, dS_da, dS_dS0])

    dS_dbeta = np.where(pos, S0 * dE_dz * z * np.log(bD_safe), 0.0)
    return np.column_stack([dS_dD, dS_da, dS_dbeta, dS_dS0])


def jacobian_autodiff(
    b,
    theta,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    ctrw_method: Literal["exact", "pade", "series"] = "exact",
    fixed_beta: float | None = None,
) -> np.ndarray:
    """Exact forward-mode automatic-differentiation Jacobian via :class:`forward.DualNumber`."""
    b_arr = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)

    if signal_model == "kww":
        if th.size != 3:
            raise ValueError(f"kww requires theta of length 3; got {th.size}")
        cols = []
        for k in range(3):
            args = [
                forward.DualNumber(float(th[j]), 1.0 if j == k else 0.0)
                for j in range(3)
            ]
            out = forward.stretched_exponential_signal(b_arr, args[0], args[1], args[2])
            cols.append(np.asarray(out.der, dtype=float))
        return np.column_stack(cols)

    if signal_model != "ctrw":
        raise ValueError(f"Unknown signal_model {signal_model!r}")

    if fixed_beta is None:
        if th.size != 4:
            raise ValueError(f"4-param ctrw requires theta of length 4; got {th.size}")
        cols = []
        for k in range(4):
            args = [
                forward.DualNumber(float(th[j]), 1.0 if j == k else 0.0)
                for j in range(4)
            ]
            out = forward.ctrw_signal(
                b_arr, args[0], args[1], args[2], args[3], method=ctrw_method
            )
            cols.append(np.asarray(out.der, dtype=float))
        return np.column_stack(cols)

    # 3-parameter fixed-beta CTRW
    if th.size == 4:
        th3 = np.array([th[0], th[1], th[3]], dtype=float)
    elif th.size == 3:
        th3 = th.copy()
    else:
        raise ValueError(f"fixed_beta ctrw expects length 3 or 4; got {th.size}")

    cols = []
    for k in range(3):
        args = [
            forward.DualNumber(float(th3[j]), 1.0 if j == k else 0.0)
            for j in range(3)
        ]
        out = forward.ctrw_signal(
            b_arr, args[0], args[1], float(fixed_beta), args[2], method=ctrw_method
        )
        cols.append(np.asarray(out.der, dtype=float))
    return np.column_stack(cols)


def jacobian(
    b,
    theta,
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    backend: Literal["analytical", "autodiff"] = "analytical",
    ctrw_method: Literal["exact", "pade"] = "exact",
    fixed_beta: float | None = None,
) -> np.ndarray:
    """Unified Jacobian dispatcher supporting both ``'analytical'`` and ``'autodiff'`` backends."""
    if backend == "analytical":
        return jacobian_analytical(
            b, theta, signal_model=signal_model, ctrw_method=ctrw_method, fixed_beta=fixed_beta
        )
    if backend == "autodiff":
        return jacobian_autodiff(
            b, theta, signal_model=signal_model, ctrw_method=ctrw_method, fixed_beta=fixed_beta
        )
    raise ValueError(f"Unknown backend {backend!r}; expected 'analytical' or 'autodiff'")


# --------------------------------------------------------------------------- #
# Fisher Information Matrix, CRLB, Condition Number & Collinearity            #
# --------------------------------------------------------------------------- #
def _eval_signal_and_scales(
    b_arr: np.ndarray,
    th: np.ndarray,
    signal_model: Literal["ctrw", "kww"],
    ctrw_method: Literal["exact", "pade"],
    fixed_beta: float | None,
):
    if signal_model == "kww":
        D_val, _, S0 = float(th[0]), float(th[1]), float(th[2])
        nu = forward.stretched_exponential_signal(b_arr, th[0], th[1], th[2])
        scales = np.array([max(abs(D_val), 1e-6), 1.0, max(abs(S0), 1e-6)], dtype=float)
        names = ("D_app", "alpha", "S0")
        return nu, S0, scales, names

    if fixed_beta is None:
        D_val, _, _, S0 = float(th[0]), float(th[1]), float(th[2]), float(th[3])
        nu = forward.ctrw_signal(b_arr, th[0], th[1], th[2], th[3], method=ctrw_method)
        scales = np.array([max(abs(D_val), 1e-6), 1.0, 1.0, max(abs(S0), 1e-6)], dtype=float)
        names = ("D_alpha", "alpha", "beta", "S0")
        return nu, S0, scales, names

    if th.size == 4:
        th3 = np.array([th[0], th[1], th[3]], dtype=float)
    else:
        th3 = th
    D_val, _, S0 = float(th3[0]), float(th3[1]), float(th3[2])
    nu = forward.ctrw_signal(b_arr, th3[0], th3[1], float(fixed_beta), th3[2], method=ctrw_method)
    scales = np.array([max(abs(D_val), 1e-6), 1.0, max(abs(S0), 1e-6)], dtype=float)
    names = ("D_alpha", "alpha", "S0")
    return nu, S0, scales, names


def fisher_information_matrix(
    b,
    theta,
    snr: float,
    noise_model: Literal["rician", "gaussian"] = "rician",
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    backend: Literal["analytical", "autodiff"] = "analytical",
    ctrw_method: Literal["exact", "pade"] = "exact",
    fixed_beta: float | None = None,
) -> np.ndarray:
    """Compute the Rician or Gaussian Fisher Information Matrix ``I(theta)``."""
    b_arr = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)
    nu, S0, _, _ = _eval_signal_and_scales(b_arr, th, signal_model, ctrw_method, fixed_beta)
    sigma = forward.sigma_from_snr(S0, snr)

    J = jacobian(
        b_arr,
        th,
        signal_model=signal_model,
        backend=backend,
        ctrw_method=ctrw_method,
        fixed_beta=fixed_beta,
    )
    inv_s2 = 1.0 / (sigma * sigma)
    if noise_model == "gaussian":
        w = np.full(nu.shape, inv_s2, dtype=float)
    elif noise_model == "rician":
        w = rician_info_factor(nu / sigma) * inv_s2
    else:
        raise ValueError(f"Unknown noise_model {noise_model!r}; expected 'rician' or 'gaussian'")

    return J.T @ (w[:, None] * J)


@dataclass(frozen=True)
class FIMDiagnostics:
    """Complete Fisher Information, CRLB, conditioning, and collinearity diagnostics."""

    param_names: tuple[str, ...]
    theta: np.ndarray
    snr: float
    sigma: float
    noise_model: str
    signal_model: str
    fim: np.ndarray
    fim_scaled: np.ndarray
    cov: np.ndarray
    crlb_var: np.ndarray
    crlb_se: np.ndarray
    kappa_raw: float
    kappa_scaled: float
    cosine_alpha_D: float
    rho_alpha_D: float
    rho_alpha_beta: float | None
    vif_alpha: float
    alpha_support_width: float = 0.9

    def _idx(self, name: str) -> int:
        return self.param_names.index(name)

    @property
    def crlb_alpha(self) -> float:
        """Cramér-Rao standard-error lower bound ``sqrt([I(theta)^-1]_{alpha,alpha})``."""
        return float(self.crlb_se[self._idx("alpha")])

    @property
    def crlb_alpha_var(self) -> float:
        """Cramér-Rao variance lower bound ``[I(theta)^-1]_{alpha,alpha}``."""
        return float(self.crlb_var[self._idx("alpha")])

    @property
    def crlb_D(self) -> float:
        d_key = "D_alpha" if "D_alpha" in self.param_names else "D_app"
        return float(self.crlb_se[self._idx(d_key)])

    @property
    def crlb_beta(self) -> float | None:
        if "beta" not in self.param_names:
            return None
        return float(self.crlb_se[self._idx("beta")])

    @property
    def crlb_S0(self) -> float:
        return float(self.crlb_se[self._idx("S0")])

    @property
    def exceeds_alpha_support(self) -> bool:
        """True if ``CRLB(alpha)`` exceeds the physical parameter support width ``0.9``."""
        return bool(self.crlb_alpha > self.alpha_support_width)


def compute_crlb(
    b,
    theta,
    snr: float,
    noise_model: Literal["rician", "gaussian"] = "rician",
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    backend: Literal["analytical", "autodiff"] = "analytical",
    ctrw_method: Literal["exact", "pade"] = "exact",
    fixed_beta: float | None = None,
    alpha_support_width: float = 0.9,
) -> FIMDiagnostics:
    """Compute FIM, CRLB, condition number ``kappa(I)``, and collinearity diagnostics."""
    b_arr = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)
    nu, S0, scales, names = _eval_signal_and_scales(
        b_arr, th, signal_model, ctrw_method, fixed_beta
    )
    if fixed_beta is not None and th.size == 4:
        th_eff = np.array([th[0], th[1], th[3]], dtype=float)
    else:
        th_eff = th.copy()

    sigma = forward.sigma_from_snr(S0, snr)
    J = jacobian(
        b_arr,
        th_eff,
        signal_model=signal_model,
        backend=backend,
        ctrw_method=ctrw_method,
        fixed_beta=fixed_beta,
    )
    inv_s2 = 1.0 / (sigma * sigma)
    w = (
        np.full(nu.shape, inv_s2, dtype=float)
        if noise_model == "gaussian"
        else rician_info_factor(nu / sigma) * inv_s2
    )

    fim = J.T @ (w[:, None] * J)
    fim_scaled = (scales[:, None] * fim) * scales[None, :]

    # Invert via scaled FIM for numerical stability when D ~ 1e-3
    try:
        cov_scaled = np.linalg.inv(fim_scaled)
        kappa_scaled = float(np.linalg.cond(fim_scaled))
        kappa_raw = float(np.linalg.cond(fim))
    except np.linalg.LinAlgError:
        cov_scaled = np.linalg.pinv(fim_scaled, rcond=1e-15)
        kappa_scaled = float("inf")
        kappa_raw = float("inf")

    cov = (scales[:, None] * cov_scaled) * scales[None, :]
    diag_var = np.maximum(np.diag(cov), 0.0)
    crlb_se = np.sqrt(diag_var)

    # Weighted Jacobian cosine collinearity between D and alpha (indices 0 and 1)
    sqrt_w = np.sqrt(w)
    jD = sqrt_w * J[:, 0]
    ja = sqrt_w * J[:, 1]
    denom_cos = float(np.linalg.norm(jD) * np.linalg.norm(ja))
    cosine_alpha_D = float(np.dot(jD, ja) / denom_cos) if denom_cos > 0.0 else float("nan")

    # Inverse-FIM correlation rho(alpha, D)
    denom_aD = float(np.sqrt(diag_var[0] * diag_var[1]))
    rho_alpha_D = float(cov[0, 1] / denom_aD) if denom_aD > 0.0 else float("nan")

    rho_alpha_beta: float | None = None
    if "beta" in names:
        ib = names.index("beta")
        denom_ab = float(np.sqrt(diag_var[1] * diag_var[ib]))
        rho_alpha_beta = float(cov[1, ib] / denom_ab) if denom_ab > 0.0 else float("nan")

    # Variance Inflation Factor VIF_alpha = I_{alpha,alpha} * [I^{-1}]_{alpha,alpha}
    vif_alpha = float(fim[1, 1] * diag_var[1]) if fim[1, 1] > 0.0 else float("inf")

    return FIMDiagnostics(
        param_names=names,
        theta=th_eff,
        snr=float(snr),
        sigma=float(sigma),
        noise_model=noise_model,
        signal_model=signal_model,
        fim=fim,
        fim_scaled=fim_scaled,
        cov=cov,
        crlb_var=diag_var,
        crlb_se=crlb_se,
        kappa_raw=kappa_raw,
        kappa_scaled=kappa_scaled,
        cosine_alpha_D=cosine_alpha_D,
        rho_alpha_D=rho_alpha_D,
        rho_alpha_beta=rho_alpha_beta,
        vif_alpha=vif_alpha,
        alpha_support_width=float(alpha_support_width),
    )


# --------------------------------------------------------------------------- #
# Analytical Low-b Taylor Structural Collinearity Diagnostic                  #
# --------------------------------------------------------------------------- #
def taylor_collinearity_analysis(b, theta) -> dict[str, float]:
    r"""Quantify first- and second-order Taylor structural collinearity for CTRW decay.

    For :math:`S(b) = S_0 E_\alpha(-(b D_\alpha)^\beta)`:
    .. math::
        \frac{S(b)}{S_0} = 1 - \frac{D_\alpha^\beta}{\Gamma(1+\alpha)} b^\beta
                         + \frac{D_\alpha^{2\beta}}{\Gamma(1+2\alpha)} b^{2\beta}
                         - \mathcal{O}\bigl((b D_\alpha)^{3\beta}\bigr).

    At first order :math:`S^{(1)}(b)`, :math:`\partial_{D_\alpha} S^{(1)}` and
    :math:`\partial_\alpha S^{(1)}` are strictly proportional across *every* :math:`b`:
    .. math::
        \frac{\partial S^{(1)}}{\partial \alpha}
        = \frac{D_\alpha \psi(1+\alpha)}{\beta} \, \frac{\partial S^{(1)}}{\partial D_\alpha},

    reducing the 4-parameter Jacobian rank to at most 3 and yielding cosine collinearity
    :math:`|\cos\angle(J^{(1)}_{D_\alpha}, J^{(1)}_\alpha)| = 1` whenever :math:`\psi(1+\alpha) \neq 0`
    (and identically zero sensitivity at the digamma root :math:`\alpha^\ast \approx 0.4616`).
    """
    b_arr = np.asarray(b, dtype=float)
    D_alpha, alpha, beta, S0 = (
        float(theta[0]),
        float(theta[1]),
        float(theta[2]),
        float(theta[3]),
    )
    pos = b_arr * D_alpha > 0.0
    bD_safe = np.where(pos, b_arr * D_alpha, 1.0)
    z = np.where(pos, bD_safe ** beta, 0.0)

    c1 = float(special.rgamma(1.0 + alpha))
    psi1 = float(special.psi(1.0 + alpha))
    # First-order analytical Jacobian columns for theta = (D_alpha, alpha, beta, S0)
    j1_D = np.where(pos, -S0 * c1 * beta * z / D_alpha, 0.0)
    j1_a = np.where(pos, S0 * c1 * psi1 * z, 0.0)
    j1_b = np.where(pos, -S0 * c1 * z * np.log(bD_safe), 0.0)
    j1_S0 = 1.0 - c1 * z
    J1 = np.column_stack([j1_D, j1_a, j1_b, j1_S0])
    scales = np.array([D_alpha, 1.0, 1.0, S0], dtype=float)
    svals_1 = np.linalg.svd(J1 * scales[None, :], compute_uv=False)

    denom_1 = float(np.linalg.norm(j1_D) * np.linalg.norm(j1_a))
    cos_order1 = float(abs(np.dot(j1_D, j1_a)) / denom_1) if denom_1 > 0.0 else 1.0

    # Exact signal vs order-1 and order-2 Taylor approximations
    S_exact = forward.ctrw_signal(b_arr, D_alpha, alpha, beta, S0, method="exact")
    S_ord1 = forward.ctrw_taylor_signal(b_arr, D_alpha, alpha, beta, S0, order=1)
    S_ord2 = forward.ctrw_taylor_signal(b_arr, D_alpha, alpha, beta, S0, order=2)

    # Second-order excess curvature separating alpha from stretched exponential (alpha=1)
    excess_kurtosis_coeff = float(c1 * c1 / special.rgamma(1.0 + 2.0 * alpha) ** -1 if False else (special.rgamma(1.0 + 2.0 * alpha) / (c1 * c1) - 0.5))

    return {
        "xi_max": float((np.max(b_arr) * D_alpha) ** beta),
        "first_order_cosine_alpha_D": cos_order1,
        "first_order_min_singular_value": float(svals_1[-1]),
        "first_order_rank_tol_1e12": int(np.sum(svals_1 > 1e-12 * svals_1[0])),
        "max_abs_taylor1_error": float(np.max(np.abs(S_exact - S_ord1))),
        "max_abs_taylor2_error": float(np.max(np.abs(S_exact - S_ord2))),
        "second_order_cumulant_excess": excess_kurtosis_coeff,
    }


# --------------------------------------------------------------------------- #
# Phase-Boundary Solver: Exact SNR*(b_max) for CRLB(alpha) <= target_se       #
# --------------------------------------------------------------------------- #
def solve_snr_for_target_crlb(
    b,
    theta,
    target_se: float = 0.05,
    noise_model: Literal["rician", "gaussian"] = "rician",
    signal_model: Literal["ctrw", "kww"] = "ctrw",
    fixed_beta: float | None = None,
    snr_bounds: tuple[float, float] = (1.0, 5000.0),
) -> float:
    """Solve monotonically for the exact ``SNR*`` where ``CRLB_se(alpha) == target_se``."""
    b_arr = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)

    def obj(snr_val: float) -> float:
        diag = compute_crlb(
            b_arr,
            th,
            snr=snr_val,
            noise_model=noise_model,
            signal_model=signal_model,
            fixed_beta=fixed_beta,
        )
        return diag.crlb_alpha - float(target_se)

    f_lo = obj(snr_bounds[0])
    if f_lo <= 0.0:
        return float(snr_bounds[0])
    f_hi = obj(snr_bounds[1])
    if f_hi > 0.0:
        return float("inf")
    return float(optimize.brentq(obj, snr_bounds[0], snr_bounds[1], xtol=1e-4, rtol=1e-6))
