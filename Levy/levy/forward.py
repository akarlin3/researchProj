r"""Anomalous diffusion MRI forward signal models and Rician measurement noise.

Implements two canonical fractional-order diffusion-MRI forward models strictly
independent of bi-exponential IVIM formulations:

1. Stretched-exponential (Kohlrausch-Williams-Watts, KWW; Bennett et al., 2003):
   .. math::
       S(b) / S_0 = \exp\bigl(-(b \cdot D_{\mathrm{app}})^\alpha\bigr), \qquad \alpha \in (0, 1].

2. Fractional time-space Continuous-Time Random Walk (CTRW / Mittag-Leffler;
   Magin et al., 2013; Ingo et al., 2014, 2017):
   .. math::
       S(b) / S_0 = E_\alpha\bigl(-(b \cdot D_\alpha)^\beta\bigr),
       \qquad \alpha \in (0, 1], \; \beta \in (0, 1],

   where :math:`E_\alpha(-z) = \sum_{k=0}^\infty (-z)^k / \Gamma(\alpha k + 1)` is the
   one-parameter Mittag-Leffler function evaluated via:
   - ``method="exact"``: transformed Pollard-Mainardi completely-monotone integral using
     double-exponential (tanh-sinh) quadrature on :math:`\tau \in (0, 1)`, smooth up to
     the Gaussian limit :math:`\alpha = 1`;
   - ``method="series"``: direct Maclaurin power series (exact for small :math:`z`, and
     used analytically to expose low-:math:`b` Taylor structural collinearity);
   - ``method="pade"``: global two-point :math:`[1/2]` Padé rational approximation
     (Zeng & Chen, 2015; Ingo et al., 2017) matching both Maclaurin behavior at
     :math:`z \to 0^+` and algebraic power-law decay :math:`1 / [\Gamma(1-\alpha) z]`
     as :math:`z \to \infty`.

3. Magnitude Rician noise injection with :math:`\sigma = S_0 / \mathrm{SNR}`:
   .. math::
       M(b) = \sqrt{\bigl(S(b) + \varepsilon_1\bigr)^2 + \varepsilon_2^2},
       \qquad \varepsilon_1, \varepsilon_2 \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special

# Parameter ordering conventions:
#   4-parameter CTRW:  theta = (D_alpha, alpha, beta, S0)
#   3-parameter KWW:   theta = (D_app, alpha, S0)
CTRW_PARAM_NAMES = ("D_alpha", "alpha", "beta", "S0")
CTRW_IDX = {name: i for i, name in enumerate(CTRW_PARAM_NAMES)}

KWW_PARAM_NAMES = ("D_app", "alpha", "S0")
KWW_IDX = {name: i for i, name in enumerate(KWW_PARAM_NAMES)}

# Canonical acquisition schedules (all fixed at n_b = 10 to isolate b_max without n_b confounding)
CLINICAL_SCHEDULES: dict[str, np.ndarray] = {
    "clinical_800": np.array(
        [0.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
        dtype=float,
    ),
    "clinical_1000": np.array(
        [0.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 800.0, 1000.0],
        dtype=float,
    ),
}

HIGHB_SCHEDULES: dict[str, np.ndarray] = {
    "intermediate_2000": np.array(
        [0.0, 100.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1300.0, 1600.0, 2000.0],
        dtype=float,
    ),
    "highb_3000": np.array(
        [0.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0],
        dtype=float,
    ),
    "highb_4000": np.array(
        [0.0, 100.0, 250.0, 500.0, 800.0, 1200.0, 1800.0, 2500.0, 3200.0, 4000.0],
        dtype=float,
    ),
    "highb_5000": np.array(
        [0.0, 100.0, 300.0, 600.0, 1000.0, 1500.0, 2200.0, 3000.0, 4000.0, 5000.0],
        dtype=float,
    ),
}

ALL_SCHEDULES: dict[str, np.ndarray] = {**CLINICAL_SCHEDULES, **HIGHB_SCHEDULES}


def make_b_schedule(
    b_max: float,
    n_b: int = 10,
    power: float = 1.35,
) -> np.ndarray:
    """Construct a standardized ``n_b``-point diffusion schedule on ``[0, b_max]``.

    Uses mildly progressive spacing ``b_k = b_max * (k / (n_b - 1))^power`` matching
    clinical and kurtosis multi-shell DWI protocols where lower shells are sampled
    more densely than ultra-high shells.
    """
    if n_b < 2:
        raise ValueError(f"n_b must be >= 2; got {n_b}")
    if b_max <= 0.0:
        raise ValueError(f"b_max must be > 0; got {b_max}")
    grid = np.linspace(0.0, 1.0, n_b) ** float(power)
    b = float(b_max) * grid
    b[0] = 0.0
    b[-1] = float(b_max)
    return b


# --------------------------------------------------------------------------- #
# Double-exponential (tanh-sinh) quadrature grid for exact Mittag-Leffler     #
# --------------------------------------------------------------------------- #
def _build_tanh_sinh_grid(u_max: float = 3.2, n_nodes: int = 321):
    u = np.linspace(-u_max, u_max, n_nodes)
    du = float(u[1] - u[0])
    sh = np.sinh(u)
    ch = np.cosh(u)
    arg_th = 0.5 * np.pi * sh
    ch_th = np.cosh(arg_th)
    tau = 1.0 / (1.0 + np.exp(-2.0 * arg_th))
    one_minus_tau = 1.0 / (1.0 + np.exp(2.0 * arg_th))
    weights = du * (0.25 * np.pi * ch) / (ch_th * ch_th)
    return tau, one_minus_tau, weights


_TAU_EXACT, _OMTAU_EXACT, _W_EXACT = _build_tanh_sinh_grid(3.2, 321)
_K_SERIES_AT_ONE = np.arange(1, 80, dtype=float)
_FACT_KM1_AT_ONE = special.factorial(_K_SERIES_AT_ONE - 1.0)
_PSI_KP1_AT_ONE = special.psi(_K_SERIES_AT_ONE + 1.0)


@dataclass(frozen=True)
class DualNumber:
    """Lightweight forward-mode automatic differentiation number/array ``val + eps * der``."""

    val: np.ndarray | float
    der: np.ndarray | float

    __array_ufunc__ = None

    def _coerce_other(self, other):
        if isinstance(other, DualNumber):
            return other.val, other.der
        return other, 0.0

    def __add__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(self.val + ov, self.der + od)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(self.val - ov, self.der - od)

    def __rsub__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(ov - self.val, od - self.der)

    def __neg__(self):
        return DualNumber(-self.val, -self.der)

    def __mul__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(self.val * ov, self.der * ov + self.val * od)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(self.val / ov, (self.der * ov - self.val * od) / (ov * ov))

    def __rtruediv__(self, other):
        ov, od = self._coerce_other(other)
        return DualNumber(ov / self.val, (od * self.val - ov * self.der) / (self.val * self.val))

    def __pow__(self, power):
        pv, pd = self._coerce_other(power)
        v = np.asarray(self.val, dtype=float)
        pos = v > 0.0
        v_safe = np.where(pos, v, 1.0)
        out_val = np.where(pos, v_safe ** pv, 0.0)
        # d(v^p) = v^p * (p' ln v + p v'/v)
        term1 = np.where(pos, out_val * np.log(v_safe) * pd, 0.0)
        term2 = np.where(pos, pv * (v_safe ** (pv - 1.0)) * self.der, 0.0)
        return DualNumber(out_val, term1 + term2)


def _dual_exp(x):
    if isinstance(x, DualNumber):
        ev = np.exp(np.clip(x.val, -700.0, 700.0))
        ed = np.where((x.val > -700.0) & (x.val < 700.0), ev * x.der, 0.0)
        return DualNumber(ev, ed)
    return np.exp(np.clip(x, -700.0, 700.0))


def _dual_log(x):
    if isinstance(x, DualNumber):
        return DualNumber(np.log(x.val), x.der / x.val)
    return np.log(x)


def _dual_sin(x):
    if isinstance(x, DualNumber):
        return DualNumber(np.sin(x.val), np.cos(x.val) * x.der)
    return np.sin(x)


def _dual_where(cond, a, b):
    if isinstance(a, DualNumber) or isinstance(b, DualNumber):
        av, ad = (a.val, a.der) if isinstance(a, DualNumber) else (a, 0.0)
        bv, bd = (b.val, b.der) if isinstance(b, DualNumber) else (b, 0.0)
        return DualNumber(np.where(cond, av, bv), np.where(cond, ad, bd))
    return np.where(cond, a, b)


# --------------------------------------------------------------------------- #
# Mittag-Leffler evaluations: Series, Global Padé, and Exact Integral         #
# --------------------------------------------------------------------------- #
def mittag_leffler_series(z, alpha: float, n_terms: int = 100):
    r"""Truncated Maclaurin series :math:`\sum_{k=0}^{n\_terms-1} (-z)^k / \Gamma(\alpha k + 1)`.

    Exact to machine precision for small/moderate arguments (:math:`z \lesssim 1.2`
    for physiological :math:`\alpha`), and exposes low-:math:`b` polynomial behavior.
    """
    if isinstance(z, DualNumber) or isinstance(alpha, DualNumber):
        zv, zd = (z.val, z.der) if isinstance(z, DualNumber) else (np.asarray(z, dtype=float), 0.0)
        av, ad = (float(alpha.val), float(alpha.der)) if isinstance(alpha, DualNumber) else (float(alpha), 0.0)
        zv = np.asarray(zv, dtype=float)
        k = np.arange(n_terms, dtype=float)
        ak1 = av * k + 1.0
        inv_g = special.rgamma(ak1)
        pow_z = (-zv[..., None]) ** k
        val = np.sum(pow_z * inv_g, axis=-1)
        # d/dz term: k >= 1: -k * (-z)^{k-1} / Gamma(alpha*k + 1)
        k1 = k[1:]
        d_dz = np.sum(-k1 * ((-zv[..., None]) ** (k1 - 1.0)) * inv_g[1:], axis=-1)
        # d/dalpha term: -k * psi(alpha*k + 1) * (-z)^k / Gamma(alpha*k + 1)
        d_da = np.sum(-k1 * special.psi(ak1[1:]) * ((-zv[..., None]) ** k1) * inv_g[1:], axis=-1)
        return DualNumber(val, d_dz * zd + d_da * ad)

    scalar = np.isscalar(z)
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    a = float(alpha)
    if a <= 0.0 or a > 1.0:
        raise ValueError(f"alpha must lie in (0, 1]; got {a}")
    k = np.arange(n_terms, dtype=float)
    inv_gamma = special.rgamma(a * k + 1.0)
    terms = ((-z_arr[..., None]) ** k) * inv_gamma
    out = np.sum(terms, axis=-1)
    return float(out[0]) if scalar else out


def pade_coefficients(alpha):
    r"""Global :math:`[1/2]` two-point Padé coefficients :math:`(p_1, q_1, q_2)` for :math:`E_\alpha(-z)`.

    Follows Zeng & Chen (2015, Theorem 2.1) and Ingo et al. (2017):
    .. math::
        R_{1,2}(z; \alpha) = \frac{1 + p_1(\alpha) z}{1 + q_1(\alpha) z + q_2(\alpha) z^2},

    matching :math:`1 - z/\Gamma(1+\alpha) + z^2/\Gamma(1+2\alpha) + \mathcal{O}(z^3)` as
    :math:`z \to 0^+` and :math:`[\Gamma(1-\alpha) z]^{-1} + \mathcal{O}(z^{-2})` as
    :math:`z \to \infty`. Strictly positive and pole-free for all :math:`\alpha \in (0, 1]`
    and :math:`z \ge 0`, reducing smoothly at :math:`\alpha = 1` to :math:`(1 + z + z^2/2)^{-1}`.
    """
    if isinstance(alpha, DualNumber):
        av, ad = alpha.val, alpha.der
        c1_v = special.rgamma(1.0 + av)
        c1_d = -c1_v * special.psi(1.0 + av) * ad
        c1 = DualNumber(c1_v, c1_d)

        c2_v = special.rgamma(1.0 + 2.0 * av)
        c2_d = -2.0 * c2_v * special.psi(1.0 + 2.0 * av) * ad
        c2 = DualNumber(c2_v, c2_d)

        # For rgamma(1 - a): use reflection rgamma(1 - a) = sin(pi*a)/(pi*a) * Gamma(1 + a)
        # which is entire and avoids psi(0) singularity at a = 1!
        pi_a = DualNumber(np.pi * av, np.pi * ad)
        sinc_a = _dual_where(
            np.abs(av) < 1e-12,
            DualNumber(1.0, 0.0),
            _dual_sin(pi_a) / pi_a,
        )
        gamma_1pa = DualNumber(special.gamma(1.0 + av), special.gamma(1.0 + av) * special.psi(1.0 + av) * ad)
        a1 = sinc_a * gamma_1pa

        denom = 1.0 - a1 * c1  # = 1 - sin(pi*a)/(pi*a) > 0 for all a > 0
        q1 = (c1 - a1 * c2) / denom
        p1 = q1 - c1
        q2 = c1 * q1 - c2
        return p1, q1, q2

    a = np.asarray(alpha, dtype=float)
    c1 = special.rgamma(1.0 + a)
    c2 = special.rgamma(1.0 + 2.0 * a)
    a1 = special.rgamma(1.0 - a)
    denom = 1.0 - a1 * c1
    q1 = (c1 - a1 * c2) / denom
    p1 = q1 - c1
    q2 = c1 * q1 - c2
    return p1, q1, q2


def mittag_leffler_pade(z, alpha):
    """Evaluate :math:`E_\\alpha(-z)` via the global :math:`[1/2]` Padé approximant."""
    if isinstance(z, DualNumber) or isinstance(alpha, DualNumber):
        p1, q1, q2 = pade_coefficients(alpha)
        num = 1.0 + p1 * z
        den = 1.0 + q1 * z + q2 * (z * z)
        return num / den

    scalar = np.isscalar(z) and np.isscalar(alpha)
    z_arr = np.asarray(z, dtype=float)
    if np.any(z_arr < 0.0):
        raise ValueError("mittag_leffler_pade requires z >= 0")
    a_arr = np.asarray(alpha, dtype=float)
    if np.any((a_arr <= 0.0) | (a_arr > 1.0)):
        raise ValueError(f"alpha must lie in (0, 1]; got {alpha}")
    p1, q1, q2 = pade_coefficients(a_arr)
    out = (1.0 + p1 * z_arr) / (1.0 + q1 * z_arr + q2 * z_arr * z_arr)
    return float(out) if scalar else out


def mittag_leffler_pade_with_derivs(z: np.ndarray, alpha: np.ndarray | float):
    """Return ``(R, dR_dz, dR_dalpha)`` analytically for the global ``[1/2]`` Padé approximant."""
    z_arr = np.asarray(z, dtype=float)
    a_dual = DualNumber(np.asarray(alpha, dtype=float), np.ones_like(np.asarray(alpha, dtype=float)))
    p1_d, q1_d, q2_d = pade_coefficients(a_dual)
    p1, dp1 = p1_d.val, p1_d.der
    q1, dq1 = q1_d.val, q1_d.der
    q2, dq2 = q2_d.val, q2_d.der

    num = 1.0 + p1 * z_arr
    den = 1.0 + q1 * z_arr + q2 * z_arr * z_arr
    R = num / den
    dR_dz = (p1 * den - num * (q1 + 2.0 * q2 * z_arr)) / (den * den)
    dnum_da = dp1 * z_arr
    dden_da = dq1 * z_arr + dq2 * z_arr * z_arr
    dR_da = (dnum_da * den - num * dden_da) / (den * den)
    return R, dR_dz, dR_da


def _ml_exact_dual(z, alpha):
    """Forward-mode AD through the exact Pollard-Mainardi integral (and alpha=1 boundary)."""
    zv, zd = (z.val, z.der) if isinstance(z, DualNumber) else (z, 0.0)
    av, ad = (float(alpha.val), float(alpha.der)) if isinstance(alpha, DualNumber) else (float(alpha), 0.0)
    zv = np.asarray(zv, dtype=float)
    zd = np.broadcast_to(np.asarray(zd, dtype=float), zv.shape)

    if abs(av - 1.0) < 1e-9:
        zero = zv <= 0.0
        z_s = np.where(zero, 1.0, zv)
        E = np.exp(-zv)
        dE_dz = -E
        terms = ((-z_s[..., None]) ** _K_SERIES_AT_ONE) / _FACT_KM1_AT_ONE * _PSI_KP1_AT_ONE
        dE_da = np.where(zero, 0.0, -np.sum(terms, axis=-1))
        return DualNumber(E, dE_dz * zd + dE_da * ad)

    zero = zv <= 0.0
    z_safe = DualNumber(np.where(zero, 1.0, zv), np.where(zero, 0.0, zd))
    a_dual = DualNumber(av, ad)

    a_pi_t = a_dual * (np.pi * _TAU_EXACT)
    a_pi_1mt = a_dual * (np.pi * _OMTAU_EXACT)
    ratio = _dual_sin(a_pi_t) / _dual_sin(a_pi_1mt)

    ln_z = _dual_log(z_safe)
    # Broadcast (..., 1) with (Q,)
    ln_z_exp = DualNumber(ln_z.val[..., None], ln_z.der[..., None])
    ln_ratio = _dual_log(ratio)
    inv_a = 1.0 / a_dual
    ln_g = inv_a * (ln_z_exp + ln_ratio)
    g = _dual_exp(ln_g)
    eg = _dual_exp(-g)

    val = np.sum(eg.val * _W_EXACT, axis=-1)
    der = np.sum(eg.der * _W_EXACT, axis=-1)
    return DualNumber(np.where(zero, 1.0, val), np.where(zero, -zd * special.rgamma(1.0 + av), der))


def mittag_leffler_exact_with_derivs(z: np.ndarray, alpha: float):
    r"""Evaluate ``(E_alpha(-z), dE/dz, dE/dalpha)`` analytically via the spectral integral."""
    z_arr = np.asarray(z, dtype=float)
    a = float(alpha)
    if a <= 0.0 or a > 1.0 + 1e-12:
        raise ValueError(f"alpha must lie in (0, 1]; got {a}")
    zero = z_arr <= 0.0
    z_safe = np.where(zero, 1.0, z_arr)

    if a >= 1.0 - 1e-9:
        E = np.exp(-z_arr)
        dE_dz = -E
        # Digamma Maclaurin series for z <= 3.5; central spectral difference fallback for large z
        small = z_safe <= 3.5
        dE_da = np.empty_like(z_arr)
        if np.any(small):
            zs = z_safe[small]
            terms = ((-zs[..., None]) ** _K_SERIES_AT_ONE) / _FACT_KM1_AT_ONE * _PSI_KP1_AT_ONE
            dE_da[small] = -np.sum(terms, axis=-1)
        if np.any(~small):
            eps = 1e-6
            E_m, _, _ = mittag_leffler_exact_with_derivs(z_safe[~small], 1.0 - eps)
            dE_da[~small] = (np.exp(-z_safe[~small]) - E_m) / eps
        dE_da = np.where(zero, 0.0, dE_da)
        return E, dE_dz, dE_da

    a_pi_t = a * np.pi * _TAU_EXACT
    a_pi_1mt = a * np.pi * _OMTAU_EXACT
    ratio = np.sin(a_pi_t) / np.sin(a_pi_1mt)
    ln_g = (1.0 / a) * (np.log(z_safe)[..., None] + np.log(ratio))
    g = np.exp(np.clip(ln_g, -700.0, 700.0))
    eg = np.exp(-g)
    g_eg = np.where(ln_g > 36.0, 0.0, g * eg)

    E = np.where(zero, 1.0, np.sum(eg * _W_EXACT, axis=-1))
    dE_dz = np.where(
        zero,
        -special.rgamma(1.0 + a),
        -np.sum(g_eg * _W_EXACT, axis=-1) / (a * z_safe),
    )
    cot_diff = _TAU_EXACT / np.tan(a_pi_t) - _OMTAU_EXACT / np.tan(a_pi_1mt)
    dln_g_da = (-ln_g + np.pi * cot_diff) / a
    dE_da = np.where(zero, 0.0, -np.sum(g_eg * dln_g_da * _W_EXACT, axis=-1))
    return E, dE_dz, dE_da


_TAU_BATCH, _OMTAU_BATCH, _W_BATCH = _build_tanh_sinh_grid(3.0, 121)


def mittag_leffler_batch_exact(z: np.ndarray, alpha: np.ndarray):
    """Vectorized spectral-integral evaluation of ``(E, dE/dz, dE/dalpha)`` for ``z`` ``(B, M)`` and ``alpha`` ``(B,)``."""
    zero = z <= 0.0
    z_s = np.where(zero, 1.0, z)
    near1 = alpha >= 1.0 - 1e-7
    a_safe = np.where(near1, 0.999, alpha)[:, None, None]

    a_pi_t = a_safe * np.pi * _TAU_BATCH[None, None, :]
    a_pi_1mt = a_safe * np.pi * _OMTAU_BATCH[None, None, :]
    ratio = np.sin(a_pi_t) / np.sin(a_pi_1mt)
    ln_g = (1.0 / a_safe) * (np.log(z_s)[:, :, None] + np.log(ratio))
    g = np.exp(np.clip(ln_g, -700.0, 700.0))
    eg = np.exp(-g)
    g_eg = np.where(ln_g > 36.0, 0.0, g * eg)

    E = np.sum(eg * _W_BATCH[None, None, :], axis=-1)
    dE_dz = -np.sum(g_eg * _W_BATCH[None, None, :], axis=-1) / (a_safe[:, :, 0] * z_s)
    cot_diff = _TAU_BATCH[None, None, :] / np.tan(a_pi_t) - _OMTAU_BATCH[None, None, :] / np.tan(a_pi_1mt)
    dln_g_da = (-ln_g + np.pi * cot_diff) / a_safe
    dE_da = -np.sum(g_eg * dln_g_da * _W_BATCH[None, None, :], axis=-1)

    if np.any(near1):
        zn = z[near1]
        zns = z_s[near1]
        E[near1] = np.exp(-zn)
        dE_dz[near1] = -np.exp(-zn)
        small = zns <= 3.5
        dEa_n = np.empty_like(zn)
        if np.any(small):
            zs = zns[small]
            terms = ((-zs[:, None]) ** _K_SERIES_AT_ONE) / _FACT_KM1_AT_ONE * _PSI_KP1_AT_ONE
            dEa_n[small] = -np.sum(terms, axis=-1)
        if np.any(~small):
            eps = 1e-6
            E_m, _, _ = mittag_leffler_exact_with_derivs(zns[~small], 1.0 - eps)
            dEa_n[~small] = (np.exp(-zns[~small]) - E_m) / eps
        dE_da[near1] = dEa_n

    E = np.where(zero, 1.0, E)
    dE_dz = np.where(zero, -special.rgamma(1.0 + alpha[:, None]), dE_dz)
    dE_da = np.where(zero, 0.0, dE_da)
    return E, dE_dz, dE_da


def mittag_leffler_neg(
    z,
    alpha: float,
    method: Literal["exact", "pade", "series"] = "exact",
    series_terms: int = 100,
):
    """Evaluate :math:`E_\\alpha(-z)` for :math:`z \\ge 0` and :math:`\\alpha \\in (0, 1]`."""
    if method == "pade":
        return mittag_leffler_pade(z, alpha)
    if method == "series":
        return mittag_leffler_series(z, alpha, n_terms=series_terms)
    if method != "exact":
        raise ValueError(f"Unknown method {method!r}; expected 'exact', 'pade', or 'series'")

    if isinstance(z, DualNumber) or isinstance(alpha, DualNumber):
        return _ml_exact_dual(z, alpha)

    scalar = np.isscalar(z)
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    if np.any(z_arr < 0.0):
        raise ValueError("mittag_leffler_neg requires z >= 0")
    a = float(alpha)
    if not (0.0 < a <= 1.0 + 1e-12):
        raise ValueError(f"alpha must lie in (0, 1]; got {a}")
    if a >= 1.0 - 1e-9:
        out = np.exp(-z_arr)
    else:
        E, _, _ = mittag_leffler_exact_with_derivs(z_arr, a)
        out = E
    return float(out[0]) if scalar else out


# --------------------------------------------------------------------------- #
# Fast 2D Lookup Table for Batched CTRW Optimization (with exact polish)      #
# --------------------------------------------------------------------------- #
_LUT_CACHE: dict[str, np.ndarray] = {}


def _get_ml_lut():
    """Build a compact 2D lookup table on ``(u = ln(1+z), alpha)`` once on demand."""
    if _LUT_CACHE:
        return _LUT_CACHE
    u_grid = np.linspace(0.0, np.log1p(30.0), 241)  # z in [0, 30]
    z_grid = np.expm1(u_grid)
    a_grid = np.linspace(0.08, 1.0, 185)            # da = 0.005
    E_tab = np.empty((a_grid.size, u_grid.size), dtype=float)
    dEz_tab = np.empty_like(E_tab)
    dEa_tab = np.empty_like(E_tab)
    for i, a in enumerate(a_grid):
        E_i, dEz_i, dEa_i = mittag_leffler_exact_with_derivs(z_grid, float(a))
        E_tab[i] = E_i
        dEz_tab[i] = dEz_i
        dEa_tab[i] = dEa_i
    _LUT_CACHE["u_grid"] = u_grid
    _LUT_CACHE["du"] = np.array(float(u_grid[1] - u_grid[0]))
    _LUT_CACHE["a_grid"] = a_grid
    _LUT_CACHE["da"] = np.array(float(a_grid[1] - a_grid[0]))
    _LUT_CACHE["E"] = E_tab
    _LUT_CACHE["dEz"] = dEz_tab
    _LUT_CACHE["dEa"] = dEa_tab
    return _LUT_CACHE


def mittag_leffler_batch_fast(z: np.ndarray, alpha: np.ndarray):
    """Vectorized bilinear evaluation of ``(E, dE/dz, dE/dalpha)`` for ``z`` ``(B, M)`` and ``alpha`` ``(B,)``."""
    lut = _get_ml_lut()
    u_max = float(lut["u_grid"][-1])
    du = float(lut["du"])
    da = float(lut["da"])
    a0 = float(lut["a_grid"][0])
    na = lut["a_grid"].size
    nu = lut["u_grid"].size

    u = np.clip(np.log1p(np.maximum(z, 0.0)), 0.0, u_max - 1e-12)
    a = np.clip(alpha[:, None], a0, 1.0 - 1e-12)

    ia_f = (a - a0) / da
    iu_f = u / du
    ia = np.clip(ia_f.astype(int), 0, na - 2)
    iu = np.clip(iu_f.astype(int), 0, nu - 2)
    wa = ia_f - ia
    wu = iu_f - iu

    w00 = (1.0 - wa) * (1.0 - wu)
    w01 = (1.0 - wa) * wu
    w10 = wa * (1.0 - wu)
    w11 = wa * wu

    def _interp(tab):
        return (
            w00 * tab[ia, iu]
            + w01 * tab[ia, iu + 1]
            + w10 * tab[ia + 1, iu]
            + w11 * tab[ia + 1, iu + 1]
        )

    return _interp(lut["E"]), _interp(lut["dEz"]), _interp(lut["dEa"])


# --------------------------------------------------------------------------- #
# Anomalous Diffusion MRI Signal Models                                       #
# --------------------------------------------------------------------------- #
def stretched_exponential_signal(b, D_app, alpha, S0=1.0):
    r"""Kohlrausch-Williams-Watts (KWW) stretched-exponential diffusion decay.

    .. math::
        S(b) = S_0 \exp\bigl(-(b \cdot D_{\mathrm{app}})^\alpha\bigr), \qquad \alpha \in (0, 1].

    Supports scalar, 1D/2D NumPy arrays, and :class:`DualNumber` inputs.
    """
    b_arr = np.asarray(b, dtype=float)
    bD = b_arr * D_app
    if isinstance(bD, DualNumber) or isinstance(alpha, DualNumber) or isinstance(S0, DualNumber):
        u = bD ** alpha
        return S0 * _dual_exp(-u)
    pos = bD > 0.0
    bD_safe = np.where(pos, bD, 1.0)
    u = np.where(pos, bD_safe ** alpha, 0.0)
    return S0 * np.exp(-u)


def kww_signal_theta(b, theta):
    """Evaluate stretched-exponential signal for ``theta = (D_app, alpha, S0)``."""
    return stretched_exponential_signal(b, theta[0], theta[1], theta[2])


def ctrw_signal(
    b,
    D_alpha,
    alpha,
    beta=1.0,
    S0=1.0,
    method: Literal["exact", "pade", "series"] = "exact",
    series_terms: int = 100,
):
    r"""Fractional time-space CTRW / Mittag-Leffler diffusion signal decay.

    .. math::
        S(b) = S_0 \, E_\alpha\bigl(-(b \cdot D_\alpha)^\beta\bigr),
        \qquad \alpha \in (0, 1], \; \beta \in (0, 1].
    """
    b_arr = np.asarray(b, dtype=float)
    bD = b_arr * D_alpha
    if (
        isinstance(bD, DualNumber)
        or isinstance(alpha, DualNumber)
        or isinstance(beta, DualNumber)
        or isinstance(S0, DualNumber)
    ):
        z = bD ** beta
        return S0 * mittag_leffler_neg(z, alpha, method=method, series_terms=series_terms)

    pos = bD > 0.0
    bD_safe = np.where(pos, bD, 1.0)
    z = np.where(pos, bD_safe ** beta, 0.0)
    return S0 * mittag_leffler_neg(z, alpha, method=method, series_terms=series_terms)


def ctrw_signal_theta(
    b,
    theta,
    method: Literal["exact", "pade", "series"] = "exact",
):
    """Evaluate 4-parameter CTRW signal for ``theta = (D_alpha, alpha, beta, S0)``."""
    return ctrw_signal(b, theta[0], theta[1], theta[2], theta[3], method=method)


def ctrw_taylor_signal(
    b,
    D_alpha: float,
    alpha: float,
    beta: float = 1.0,
    S0: float = 1.0,
    order: int = 2,
) -> np.ndarray:
    r"""Low-:math:`b` Maclaurin polynomial truncation of :math:`S_0 E_\alpha(-(b D_\alpha)^\beta)`.

    .. math::
        S_{\mathrm{Taylor}}^{(M)}(b) = S_0 \sum_{k=0}^{M} \frac{(-1)^k (b D_\alpha)^{k \beta}}{\Gamma(\alpha k + 1)}.

    At ``order=1``, ``S(b)/S0 = 1 - [D_alpha^beta / Gamma(1 + alpha)] b^beta``,
    depending on ``(D_alpha, alpha)`` solely through the single scalar
    ``c_1 = D_alpha^beta / Gamma(1 + alpha)``.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1; got {order}")
    b_arr = np.asarray(b, dtype=float)
    pos = b_arr * D_alpha > 0.0
    bD_safe = np.where(pos, b_arr * D_alpha, 1.0)
    z = np.where(pos, bD_safe ** beta, 0.0)
    return float(S0) * np.asarray(mittag_leffler_series(z, alpha, n_terms=order + 1), dtype=float)


# --------------------------------------------------------------------------- #
# Rician Noise Injection & Magnitude Likelihood                               #
# --------------------------------------------------------------------------- #
def sigma_from_snr(S0: float, snr: float) -> float:
    """Standard ``b = 0`` magnitude-MRI noise standard deviation ``sigma = S0 / SNR``."""
    if snr <= 0.0:
        raise ValueError(f"snr must be > 0; got {snr}")
    return float(S0) / float(snr)


def add_rician_noise(
    signal,
    snr: float,
    S0: float = 1.0,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Inject Rician magnitude noise with ``sigma = S0 / snr``."""
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    nu = np.asarray(signal, dtype=float)
    sigma = sigma_from_snr(S0, snr)
    eps1 = rng.normal(0.0, sigma, size=nu.shape)
    eps2 = rng.normal(0.0, sigma, size=nu.shape)
    return np.hypot(nu + eps1, eps2)


def rician_logpdf(M, nu, sigma: float) -> np.ndarray:
    """Numerically stable Rician log-density via exponentially scaled Bessel ``ive(0, z)``."""
    M_arr = np.asarray(M, dtype=float)
    nu_arr = np.asarray(nu, dtype=float)
    s2 = float(sigma) * float(sigma)
    z = M_arr * nu_arr / s2
    return (
        np.log(np.maximum(M_arr, 1e-300))
        - np.log(s2)
        - (M_arr - nu_arr) ** 2 / (2.0 * s2)
        + np.log(special.ive(0, z))
    )


def rician_mean(nu, sigma: float) -> np.ndarray:
    r"""Exact expectation of Rician magnitude :math:`\mathbb{E}[M \mid \nu, \sigma]`.

    Uses :math:`\mathbb{E}[M] = \sigma \sqrt{\pi/2} \, L_{1/2}(-\nu^2 / (2\sigma^2))`,
    where :math:`L_{1/2}(-x) = e^{-x/2}[(1+x)I_0(x/2) + x I_1(x/2)] = (1+x)\mathrm{ive}_0(x/2) + x\,\mathrm{ive}_1(x/2)`.
    """
    nu_arr = np.asarray(nu, dtype=float)
    x = (nu_arr * nu_arr) / (2.0 * float(sigma) ** 2)
    half_x = 0.5 * x
    l_half = (1.0 + x) * special.ive(0, half_x) + x * special.ive(1, half_x)
    return float(sigma) * np.sqrt(0.5 * np.pi) * l_half
