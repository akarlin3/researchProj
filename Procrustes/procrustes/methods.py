"""Uncertainty quantification paradigms for nonlinear exponential inverse problems.

Implements the four uncertainty quantification paradigms compared in Project Procrustes:
  (1) Parametric Laplace / Fisher Information (CRLB) intervals around NLLS estimates.
  (2) Amortized Variational / Mixture Density Network (MDN) posteriors trained on synthetic data.
  (3) Synthetic-calibrated Split Conformal Prediction & Conformalized Quantile Regression (CQR).
  (4) Oracle-calibrated Split Conformal (and CQR) calibrated on held-out observations from the
      true generating process using pseudo-labels from high-SNR broadband oracle projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp
from scipy.stats import norm, t as student_t
from sklearn.ensemble import GradientBoostingRegressor

from procrustes.dgp import (
    FIT_BOUNDS_HIGH,
    FIT_BOUNDS_LOW,
    PRIMARY_PARAM_INDEX,
    DGPSample,
    forward_jacobian,
    forward_model,
    generate_oracle_pseudo_labels,
)


@dataclass
class IntervalPrediction:
    """Point estimates and (1 - alpha) uncertainty intervals for a parameter coordinate."""

    method: str
    alpha: float
    param_index: int
    point: np.ndarray   # (N,)
    lower: np.ndarray   # (N,)
    upper: np.ndarray   # (N,)

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower

    def coverage(self, truth: np.ndarray) -> float:
        y_true = np.asarray(truth, dtype=float)
        return float(np.mean((y_true >= self.lower) & (y_true <= self.upper)))

    def covered_mask(self, truth: np.ndarray) -> np.ndarray:
        y_true = np.asarray(truth, dtype=float)
        return (y_true >= self.lower) & (y_true <= self.upper)


@dataclass
class NLLSFitResult:
    """Batch two-compartment NLLS fit output."""

    theta_hat: np.ndarray       # (N, 3)
    laplace_std: np.ndarray     # (N, 3)
    sigma_rms: np.ndarray       # (N,)
    residuals: np.ndarray       # (N, M)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile at level ceil((n + 1)*(1 - alpha)) / n."""
    s = np.sort(np.asarray(scores, dtype=float).ravel())
    n = s.shape[0]
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(s[-1] * (1.0 + 1.0 / max(n, 1)))
    k = max(k, 1)
    return float(s[k - 1])


def _peel_initializer(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized two-segment log-linear peel initializer for f_0(t) = w1 e^{-r1 t} + (1-w1) e^{-r2 t}."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    n_samples = y_arr.shape[0]

    late_mask = (t_arr >= 2.2) & (t_arr <= 8.5)
    t_late = t_arr[late_mask]
    y_late = np.clip(y_arr[:, late_mask], 1e-4, 2.0)
    log_y_late = np.log(y_late)

    # Linear regression log_y = a - r1 * t
    t_mean = np.mean(t_late)
    t_centered = t_late - t_mean
    denom_late = float(np.dot(t_centered, t_centered))
    r1_init = -np.sum((log_y_late - np.mean(log_y_late, axis=1, keepdims=True)) * t_centered[None, :], axis=1) / denom_late
    r1_init = np.clip(r1_init, 0.08, 1.40)
    w1_init = np.exp(np.mean(log_y_late, axis=1) + r1_init * t_mean)
    w1_init = np.clip(w1_init, 0.15, 0.90)

    # Subtract slow component on early window to initialize r2
    early_mask = t_arr <= 0.65
    t_early = t_arr[early_mask]
    fast_rem = y_arr[:, early_mask] - w1_init[:, None] * np.exp(-r1_init[:, None] * t_early[None, :])
    fast_rem = np.clip(fast_rem / np.maximum(1.0 - w1_init[:, None], 0.05), 1e-3, 2.0)
    log_fast = np.log(fast_rem)
    te_mean = np.mean(t_early)
    te_cent = t_early - te_mean
    denom_early = float(np.dot(te_cent, te_cent))
    r2_init = -np.sum((log_fast - np.mean(log_fast, axis=1, keepdims=True)) * te_cent[None, :], axis=1) / denom_early
    r2_init = np.clip(np.maximum(r2_init, r1_init + 0.8), 1.20, 18.0)

    return np.column_stack([w1_init, r1_init, r2_init])


def fit_two_compartment_nlls(y: np.ndarray, t: np.ndarray) -> NLLSFitResult:
    """Fit the assumed 2-compartment model via warm-started Trust-Region Reflective NLLS."""
    y_arr = np.asarray(y, dtype=float)
    single = y_arr.ndim == 1
    if single:
        y_arr = y_arr[None, :]
    t_arr = np.asarray(t, dtype=float)
    n_samples, m_cnt = y_arr.shape
    dof = max(m_cnt - 3, 1)

    inits = _peel_initializer(y_arr, t_arr)
    fallback_init = np.array([0.56, 0.36, 4.8], dtype=float)

    theta_hat = np.empty((n_samples, 3), dtype=float)
    laplace_std = np.empty((n_samples, 3), dtype=float)
    sigma_rms = np.empty(n_samples, dtype=float)
    residuals = np.empty((n_samples, m_cnt), dtype=float)

    for i in range(n_samples):
        yi = y_arr[i]
        res = least_squares(
            lambda th: forward_model(th, t_arr) - yi,
            inits[i],
            jac=lambda th: forward_jacobian(th, t_arr),
            bounds=(FIT_BOUNDS_LOW, FIT_BOUNDS_HIGH),
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
            max_nfev=90,
        )
        # Guard against rare local minima via fallback start
        if not res.success or np.any(res.x <= FIT_BOUNDS_LOW + 1e-4) or np.any(res.x >= FIT_BOUNDS_HIGH - 1e-4):
            res_alt = least_squares(
                lambda th: forward_model(th, t_arr) - yi,
                fallback_init,
                jac=lambda th: forward_jacobian(th, t_arr),
                bounds=(FIT_BOUNDS_LOW, FIT_BOUNDS_HIGH),
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
                max_nfev=120,
            )
            if res_alt.cost < res.cost:
                res = res_alt

        th_i = res.x
        # Enforce label ordering r1 <= r2 if swapped
        if th_i[1] > th_i[2]:
            th_i = np.array([1.0 - th_i[0], th_i[2], th_i[1]], dtype=float)

        e_i = yi - forward_model(th_i, t_arr)
        s2 = float(np.dot(e_i, e_i)) / dof
        j_i = forward_jacobian(th_i, t_arr)
        cov_i = s2 * np.linalg.inv(j_i.T @ j_i + 1e-11 * np.eye(3))

        theta_hat[i] = th_i
        laplace_std[i] = np.sqrt(np.maximum(np.diag(cov_i), 1e-16))
        sigma_rms[i] = np.sqrt(s2)
        residuals[i] = e_i

    return NLLSFitResult(
        theta_hat=theta_hat,
        laplace_std=laplace_std,
        sigma_rms=sigma_rms,
        residuals=residuals,
    )


class LaplaceCRLBMethod:
    """Paradigm (1): Parametric Laplace / Observed Fisher Information (CRLB) intervals."""

    name: str = "laplace_crlb"

    def __init__(self, param_index: int = PRIMARY_PARAM_INDEX) -> None:
        self.param_index = param_index

    def predict(
        self,
        y: np.ndarray,
        t: np.ndarray,
        alpha: float = 0.10,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> IntervalPrediction:
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y, t)
        dof = max(len(t) - 3, 1)
        crit = float(student_t.ppf(1.0 - 0.5 * alpha, df=dof))
        pt = fit.theta_hat[:, self.param_index]
        se = fit.laplace_std[:, self.param_index]
        return IntervalPrediction(
            method=self.name,
            alpha=alpha,
            param_index=self.param_index,
            point=pt,
            lower=pt - crit * se,
            upper=pt + crit * se,
        )


class AmortizedMDNMethod:
    """Paradigm (2): Amortized Variational Mixture Density Network (MDN) posterior.

    Maps decay observations y in R^M to a K-component Gaussian mixture posterior
    q_phi(theta_j | y) = sum_{k=1}^K pi_k(y) N(theta_j; mu_k(y), sigma_k(y)^2),
    trained via exact analytical backpropagation and L-BFGS-B on synthetic data from f_0.
    """

    name: str = "amortized_mdn"

    def __init__(
        self,
        param_index: int = PRIMARY_PARAM_INDEX,
        n_components: int = 3,
        hidden_dim: int = 32,
        weight_decay: float = 2.5e-2,
        max_iter: int = 80,
        seed: int = 20261111,
    ) -> None:
        self.param_index = param_index
        self.n_components = n_components
        self.hidden_dim = hidden_dim
        self.weight_decay = weight_decay
        self.max_iter = max_iter
        self.seed = seed
        self._x_mean: np.ndarray | None = None
        self._x_std: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _unpack(self, flat: np.ndarray, in_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h = self.hidden_dim
        out_dim = 3 * self.n_components
        idx1 = in_dim * h
        w1 = flat[:idx1].reshape(in_dim, h)
        b1 = flat[idx1 : idx1 + h]
        idx2 = idx1 + h
        w2 = flat[idx2 : idx2 + h * out_dim].reshape(h, out_dim)
        b2 = flat[idx2 + h * out_dim :]
        return w1, b1, w2, b2

    def _extract_mdn_inputs(
        self,
        y: np.ndarray,
        t: np.ndarray,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> np.ndarray:
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y, t)
        sub_idx = np.linspace(0, y.shape[1] - 1, 16, dtype=int)
        return np.column_stack([fit.theta_hat, fit.laplace_std, fit.sigma_rms[:, None], y[:, sub_idx]])

    def fit(
        self,
        train_sample: DGPSample,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> AmortizedMDNMethod:
        rng = np.random.default_rng(self.seed)
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(train_sample.y, train_sample.t)
        x_all = self._extract_mdn_inputs(train_sample.y, train_sample.t, precomputed_fit=fit)
        target_all = train_sample.theta_true[:, self.param_index] - fit.theta_hat[:, self.param_index]

        n_tot = x_all.shape[0]
        perm = rng.permutation(n_tot)
        n_tr = max(int(0.8 * n_tot), 20)
        tr_idx, val_idx = perm[:n_tr], perm[n_tr:]

        x_raw, target_raw = x_all[tr_idx], target_all[tr_idx]
        x_val_raw, target_val_raw = x_all[val_idx], target_all[val_idx]

        self._x_mean = np.mean(x_raw, axis=0)
        self._x_std = np.maximum(np.std(x_raw, axis=0), 1e-6)
        self._y_mean = float(np.mean(target_raw))
        self._y_std = float(max(np.std(target_raw), 1e-6))

        x = (x_raw - self._x_mean[None, :]) / self._x_std[None, :]
        y_t = (target_raw - self._y_mean) / self._y_std
        x_val = (x_val_raw - self._x_mean[None, :]) / self._x_std[None, :]
        y_val = (target_val_raw - self._y_mean) / self._y_std

        n_obs, in_dim = x.shape
        h = self.hidden_dim
        k_comp = self.n_components
        out_dim = 3 * k_comp

        w1_0 = rng.normal(0.0, np.sqrt(1.0 / in_dim), size=(in_dim, h))
        b1_0 = np.zeros(h, dtype=float)
        w2_0 = rng.normal(0.0, 0.1 * np.sqrt(1.0 / h), size=(h, out_dim))
        b2_0 = np.zeros(out_dim, dtype=float)
        b2_0[k_comp : 2 * k_comp] = np.linspace(-0.25, 0.25, k_comp)
        b2_0[2 * k_comp :] = 0.0
        flat0 = np.concatenate([w1_0.ravel(), b1_0, w2_0.ravel(), b2_0])

        inv_sqrt_2pi = 0.5 * np.log(2.0 * np.pi)
        reg_w = self.weight_decay

        def eval_nll(flat: np.ndarray, x_in: np.ndarray, y_in: np.ndarray) -> float:
            w1, b1, w2, b2 = self._unpack(flat, in_dim)
            act1 = np.tanh(x_in @ w1 + b1[None, :])
            out = act1 @ w2 + b2[None, :]
            logits = out[:, :k_comp]
            means = out[:, k_comp : 2 * k_comp]
            sigs = np.exp(np.clip(out[:, 2 * k_comp :], -4.0, 3.0)) + 1e-3
            log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
            diff = (y_in[:, None] - means) / sigs
            log_comp = log_pi - np.log(sigs) - inv_sqrt_2pi - 0.5 * (diff ** 2)
            return -float(np.mean(logsumexp(log_comp, axis=1)))

        def loss_and_grad(flat: np.ndarray) -> tuple[float, np.ndarray]:
            w1, b1, w2, b2 = self._unpack(flat, in_dim)
            pre1 = x @ w1 + b1[None, :]
            act1 = np.tanh(pre1)
            out = act1 @ w2 + b2[None, :]

            logits = out[:, :k_comp]
            means = out[:, k_comp : 2 * k_comp]
            raw_sig = np.clip(out[:, 2 * k_comp :], -4.0, 3.0)
            sigs = np.exp(raw_sig) + 1e-3

            log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
            diff = (y_t[:, None] - means) / sigs
            log_norm = -np.log(sigs) - inv_sqrt_2pi - 0.5 * (diff ** 2)
            log_comp = log_pi + log_norm
            log_prob = logsumexp(log_comp, axis=1)

            nll = -float(np.mean(log_prob))
            reg = 0.5 * reg_w * float(np.sum(w1 ** 2) + np.sum(w2 ** 2))
            total_loss = nll + reg

            resp = np.exp(log_comp - log_prob[:, None])
            pi = np.exp(log_pi)

            d_logits = (pi - resp) / n_obs
            d_means = (-resp * diff / sigs) / n_obs
            scale_factor = np.exp(raw_sig) / sigs
            d_raw_sig = (resp * (1.0 - diff ** 2) * scale_factor) / n_obs

            d_out = np.hstack([d_logits, d_means, d_raw_sig])
            dw2 = act1.T @ d_out + reg_w * w2
            db2 = np.sum(d_out, axis=0)

            d_act1 = d_out @ w2.T
            d_pre1 = d_act1 * (1.0 - act1 ** 2)
            dw1 = x.T @ d_pre1 + reg_w * w1
            db1 = np.sum(d_pre1, axis=0)

            grad = np.concatenate([dw1.ravel(), db1, dw2.ravel(), db2])
            return total_loss, grad

        best_flat = flat0.copy()
        best_val = eval_nll(flat0, x_val, y_val) if len(val_idx) > 0 else np.inf

        def cb(xk: np.ndarray) -> None:
            nonlocal best_flat, best_val
            if len(val_idx) > 0:
                v_loss = eval_nll(xk, x_val, y_val)
                if v_loss < best_val:
                    best_val = v_loss
                    best_flat = xk.copy()

        opt = minimize(
            loss_and_grad,
            flat0,
            method="L-BFGS-B",
            jac=True,
            callback=cb,
            options={"maxiter": self.max_iter, "ftol": 1e-7, "gtol": 1e-5},
        )
        chosen = best_flat if len(val_idx) > 0 and best_val < eval_nll(opt.x, x_val, y_val) else opt.x
        self._weights = self._unpack(chosen, in_dim)
        return self

    def _mixture_params(
        self,
        y: np.ndarray,
        t: np.ndarray,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._weights is not None and self._x_mean is not None and self._x_std is not None
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y, t)
        x_raw = self._extract_mdn_inputs(y, t, precomputed_fit=fit)
        w1, b1, w2, b2 = self._weights
        k_comp = self.n_components
        x = (x_raw - self._x_mean[None, :]) / self._x_std[None, :]
        act1 = np.tanh(x @ w1 + b1[None, :])
        out = act1 @ w2 + b2[None, :]
        logits = out[:, :k_comp]
        log_pi = logits - logsumexp(logits, axis=1, keepdims=True)
        pi = np.exp(log_pi)
        base = fit.theta_hat[:, self.param_index : self.param_index + 1]
        means = base + self._y_mean + self._y_std * out[:, k_comp : 2 * k_comp]
        sigs = self._y_std * (np.exp(np.clip(out[:, 2 * k_comp :], -4.0, 3.0)) + 1e-3)
        return pi, means, sigs

    def predict(
        self,
        y: np.ndarray,
        t: np.ndarray,
        alpha: float = 0.10,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> IntervalPrediction:
        pi, means, sigs = self._mixture_params(y, t, precomputed_fit=precomputed_fit)
        post_mean = np.sum(pi * means, axis=1)

        def quantile_vec(target_q: float) -> np.ndarray:
            lo = np.min(means - 6.0 * sigs, axis=1)
            hi = np.max(means + 6.0 * sigs, axis=1)
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                cdf = np.sum(pi * norm.cdf((mid[:, None] - means) / sigs), axis=1)
                hi = np.where(cdf >= target_q, mid, hi)
                lo = np.where(cdf < target_q, mid, lo)
            return 0.5 * (lo + hi)

        lower = quantile_vec(0.5 * alpha)
        upper = quantile_vec(1.0 - 0.5 * alpha)
        return IntervalPrediction(
            method=self.name,
            alpha=alpha,
            param_index=self.param_index,
            point=post_mean,
            lower=lower,
            upper=upper,
        )


def _extract_cqr_features(y: np.ndarray, t: np.ndarray, fit: NLLSFitResult) -> np.ndarray:
    """Feature representation combining NLLS parameter geometry and summary decay statistics."""
    sub_idx = np.linspace(0, y.shape[1] - 1, 12, dtype=int)
    return np.column_stack([fit.theta_hat, fit.laplace_std, fit.sigma_rms[:, None], y[:, sub_idx]])


class SplitConformalMethod:
    """Paradigm (3a) & (4a): Split Conformal Prediction around 2-compartment NLLS.

    Supports both synthetic calibration on (Y_cal^{(0)}, theta_0) and oracle calibration
    on held-out observations from P_true(epsilon) using high-SNR oracle pseudo-labels.
    """

    def __init__(
        self,
        name: str = "synthetic_split_conformal",
        param_index: int = PRIMARY_PARAM_INDEX,
        studentized: bool = False,
    ) -> None:
        self.name = name
        self.param_index = param_index
        self.studentized = studentized
        self._cal_scores: np.ndarray | None = None

    def calibrate(
        self,
        cal_sample: DGPSample,
        labels: np.ndarray | None = None,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> SplitConformalMethod:
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(cal_sample.y, cal_sample.t)
        target = cal_sample.theta_true[:, self.param_index] if labels is None else labels[:, self.param_index]
        abs_err = np.abs(fit.theta_hat[:, self.param_index] - target)
        if self.studentized:
            scale = np.maximum(fit.laplace_std[:, self.param_index], 1e-8)
            self._cal_scores = abs_err / scale
        else:
            self._cal_scores = abs_err
        return self

    def calibrate_with_oracle(
        self,
        cal_sample: DGPSample,
        rng: np.random.Generator,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> np.ndarray:
        """Generate high-SNR oracle pseudo-labels and calibrate nonconformity scores."""
        pseudo_theta = generate_oracle_pseudo_labels(cal_sample, rng)
        self.calibrate(cal_sample, labels=pseudo_theta, precomputed_fit=precomputed_fit)
        return pseudo_theta

    def predict(
        self,
        y: np.ndarray,
        t: np.ndarray,
        alpha: float = 0.10,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> IntervalPrediction:
        assert self._cal_scores is not None, "Call calibrate() before predict()."
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y, t)
        q_hat = conformal_quantile(self._cal_scores, alpha=alpha)
        pt = fit.theta_hat[:, self.param_index]
        half_w = q_hat * fit.laplace_std[:, self.param_index] if self.studentized else np.full_like(pt, q_hat)
        return IntervalPrediction(
            method=self.name,
            alpha=alpha,
            param_index=self.param_index,
            point=pt,
            lower=pt - half_w,
            upper=pt + half_w,
        )


class CQRMethod:
    """Paradigm (3b) & (4b): Conformalized Quantile Regression (Romano, Patterson & Candes, 2019).

    Learns heteroscedastic conditional quantiles of the signed estimation residual
    theta_j - hat{theta}_{j,NLLS}(y) and applies exact finite-sample split-conformal calibration.
    """

    def __init__(
        self,
        name: str = "synthetic_cqr",
        param_index: int = PRIMARY_PARAM_INDEX,
        alpha: float = 0.10,
        seed: int = 20261111,
    ) -> None:
        self.name = name
        self.param_index = param_index
        self.alpha = alpha
        self.seed = seed
        self._qr_lo: GradientBoostingRegressor | None = None
        self._qr_hi: GradientBoostingRegressor | None = None
        self._q_corr: float = 0.0

    def fit_base_quantiles(
        self,
        train_sample: DGPSample,
        train_fit: NLLSFitResult | None = None,
        labels: np.ndarray | None = None,
    ) -> CQRMethod:
        fit = train_fit if train_fit is not None else fit_two_compartment_nlls(train_sample.y, train_sample.t)
        feats = _extract_cqr_features(train_sample.y, train_sample.t, fit)
        target_abs = train_sample.theta_true[:, self.param_index] if labels is None else labels[:, self.param_index]
        signed_err = target_abs - fit.theta_hat[:, self.param_index]

        common_kw = dict(
            loss="quantile",
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=self.seed,
        )
        self._qr_lo = GradientBoostingRegressor(alpha=0.5 * self.alpha, **common_kw).fit(feats, signed_err)
        self._qr_hi = GradientBoostingRegressor(alpha=1.0 - 0.5 * self.alpha, **common_kw).fit(feats, signed_err)
        return self

    def calibrate(
        self,
        cal_sample: DGPSample,
        labels: np.ndarray | None = None,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> CQRMethod:
        assert self._qr_lo is not None and self._qr_hi is not None, "Call fit_base_quantiles() first."
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(cal_sample.y, cal_sample.t)
        feats = _extract_cqr_features(cal_sample.y, cal_sample.t, fit)
        target = cal_sample.theta_true[:, self.param_index] if labels is None else labels[:, self.param_index]
        base = fit.theta_hat[:, self.param_index]

        q_lo = base + self._qr_lo.predict(feats)
        q_hi = np.maximum(base + self._qr_hi.predict(feats), q_lo)
        scores = np.maximum(q_lo - target, target - q_hi)
        self._q_corr = conformal_quantile(scores, alpha=self.alpha)
        return self

    def predict(
        self,
        y: np.ndarray,
        t: np.ndarray,
        precomputed_fit: NLLSFitResult | None = None,
    ) -> IntervalPrediction:
        assert self._qr_lo is not None and self._qr_hi is not None
        fit = precomputed_fit if precomputed_fit is not None else fit_two_compartment_nlls(y, t)
        feats = _extract_cqr_features(y, t, fit)
        base = fit.theta_hat[:, self.param_index]
        q_lo = base + self._qr_lo.predict(feats)
        q_hi = np.maximum(base + self._qr_hi.predict(feats), q_lo)
        lo = q_lo - self._q_corr
        hi = q_hi + self._q_corr
        return IntervalPrediction(
            method=self.name,
            alpha=self.alpha,
            param_index=self.param_index,
            point=0.5 * (lo + hi),
            lower=lo,
            upper=hi,
        )
