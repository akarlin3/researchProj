"""Base estimators for IVIM parameter recovery.

Two base predictors feed the conformal layer (gauge/conformal.py):

* ``fit_nlls`` / ``fit_nlls_batch`` -- a bounded non-linear least-squares fit of
  the bi-exponential model with a segmented initialisation. This is the point
  estimator wrapped by *split conformal*.
* ``IVIMQuantileRegressor`` -- gradient-boosted conditional quantile regression
  (signal -> per-parameter quantiles). This is the quantile estimator wrapped by
  *CQR*.

Conformal coverage does not depend on either base predictor being correct -- a
biased base predictor still yields valid marginal coverage. Base quality only
affects sharpness (interval width). That is the whole point of conformalisation.
"""
import numpy as np
from scipy.optimize import least_squares
from sklearn.ensemble import HistGradientBoostingRegressor

from gauge.forward import ivim_signal, DEFAULT_B_VALUES

PARAM_NAMES = ("D", "Dstar", "f")

# Fit bounds in scaled units [D_e3, Dstar_e3, f]; D_e3 = D / 1e-3.
_LB = np.array([0.1, 3.0, 0.0])
_UB = np.array([4.0, 300.0, 0.7])


def _gn_se(sol, n_obs, n_params):
    """Damped Gauss-Newton parameter standard errors from least_squares solution."""
    rss = float(np.sum(sol.fun ** 2))
    dof = max(int(n_obs) - int(n_params), 1)
    s2 = rss / dof
    jtj = sol.jac.T @ sol.jac + 1e-9 * np.eye(sol.jac.shape[1])
    try:
        cov = np.linalg.pinv(jtj) * s2
        var = np.diag(cov)
        return np.sqrt(np.clip(var, 0.0, None))
    except np.linalg.LinAlgError:
        return np.full(sol.jac.shape[1], np.nan)


def fit_nlls(signal, b=DEFAULT_B_VALUES, return_s0=False,
             dstar_bounds=None, return_se=False):
    """Fit (D, Dstar, f) [+ S0] to a single signal via simultaneous bounded NLLS.

    Uses a segmented init: a log-linear fit on the high-b tail seeds D and the
    perfusion fraction f, with a default pseudo-diffusion seed. Returns a dict
    with physical-unit parameters (and optional Gauss-Newton SEs).
    """
    signal = np.asarray(signal, dtype=float)
    b = np.asarray(b, dtype=float)
    s0_obs = float(signal[np.argmin(b)])
    s0_obs = s0_obs if s0_obs > 0 else float(np.max(signal))

    ds_lb, ds_ub = ((float(dstar_bounds[0]), float(dstar_bounds[1]))
                    if dstar_bounds is not None else (_LB[1], _UB[1]))

    # --- segmented initialisation -------------------------------------------
    tail = b >= 200.0
    if tail.sum() >= 2 and np.all(signal[tail] > 0):
        slope, intercept = np.polyfit(b[tail], np.log(signal[tail]), 1)
        D_init = float(np.clip(-slope, 0.2e-3, 3.5e-3))
        A = np.exp(intercept)              # ~ S0 * (1 - f)
        f_init = float(np.clip(1.0 - A / s0_obs, 0.02, 0.5))
    else:
        D_init, f_init = 1.2e-3, 0.15
    p0 = np.array([D_init * 1e3, np.clip(20.0, ds_lb + 0.5, ds_ub - 0.5), f_init])
    p0 = np.clip(p0, [_LB[0] + 1e-6, ds_lb + 1e-6, _LB[2] + 1e-6],
                 [_UB[0] - 1e-6, ds_ub - 1e-6, _UB[2] - 1e-6])

    s0_lb, s0_ub = 0.3 * s0_obs, 3.0 * s0_obs
    lb = np.array([_LB[0], ds_lb, _LB[2], s0_lb])
    ub = np.array([_UB[0], ds_ub, _UB[2], s0_ub])
    p0 = np.append(p0, np.clip(s0_obs, s0_lb + 1e-9, s0_ub - 1e-9))

    def residuals(p):
        D, Dstar, f, S0 = p[0] * 1e-3, p[1] * 1e-3, p[2], p[3]
        return ivim_signal(b, D, Dstar, f, S0=S0) - signal

    sol = least_squares(
        residuals, p0, bounds=(lb, ub), method="trf",
        x_scale=[1.0, 30.0, 0.2, 1.0], max_nfev=2000,
    )
    D, Dstar, f, S0 = sol.x[0] * 1e-3, sol.x[1] * 1e-3, sol.x[2], sol.x[3]
    out = {"D": D, "Dstar": Dstar, "f": f}
    if return_s0:
        out["S0"] = S0
    if return_se:
        se = _gn_se(sol, len(b), 4)
        out["se_D"] = float(se[0] * 1e-3)
        out["se_Dstar"] = float(se[1] * 1e-3)
        out["se_f"] = float(se[2])
    return out


def fit_nlls_batch(signals, b=DEFAULT_B_VALUES, dstar_bounds=None, return_se=False):
    """Fit a batch of signals. Returns (N, 3) array (or (theta, se) if return_se)."""
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    out = np.empty((signals.shape[0], 3), dtype=float)
    se = np.empty((signals.shape[0], 3), dtype=float) if return_se else None
    for i, s in enumerate(signals):
        est = fit_nlls(s, b, dstar_bounds=dstar_bounds, return_se=return_se)
        out[i] = (est["D"], est["Dstar"], est["f"])
        if return_se:
            se[i] = (est["se_D"], est["se_Dstar"], est["se_f"])
    return (out, se) if return_se else out


def fit_segmented_nlls(signal, b=DEFAULT_B_VALUES, return_s0=False,
                       dstar_bounds=None, return_se=False):
    """Two-step segmented IVIM NLLS (clinical standard).

    Step 1 estimates D and f from a log-linear fit to high-b signals (b >= 200),
    anchored at S0 = S(b_min). Step 2 fixes (D, f, S0) and fits D* over all b
    using coarse grid initialization followed by bounded 1D TRF least squares.
    """
    signal = np.asarray(signal, dtype=float)
    b = np.asarray(b, dtype=float)
    s0_obs = float(signal[np.argmin(b)])
    s0_obs = s0_obs if s0_obs > 0 else float(np.max(signal))

    ds_lb, ds_ub = ((float(dstar_bounds[0]), float(dstar_bounds[1]))
                    if dstar_bounds is not None else (_LB[1], _UB[1]))

    tail = b >= 200.0
    pos_tail = tail & (signal > 0)
    if pos_tail.sum() >= 2:
        slope, intercept = np.polyfit(b[pos_tail], np.log(signal[pos_tail]), 1)
        D_seg = float(np.clip(-slope, _LB[0] * 1e-3, _UB[0] * 1e-3))
        A = float(np.exp(intercept))
        f_seg = float(np.clip(1.0 - A / s0_obs, _LB[2], _UB[2]))
    else:
        D_seg, f_seg = 1.2e-3, 0.15

    grid = np.linspace(ds_lb, ds_ub, 25)
    ed = (1.0 - f_seg) * np.exp(-b[None, :] * D_seg)
    eds = f_seg * np.exp(-b[None, :] * (grid[:, None] * 1e-3))
    pred_grid = s0_obs * (ed + eds)
    rss_grid = np.sum((pred_grid - signal[None, :]) ** 2, axis=1)
    ds0 = float(np.clip(grid[int(np.argmin(rss_grid))], ds_lb + 1e-6, ds_ub - 1e-6))

    def res_1d(p):
        return ivim_signal(b, D_seg, p[0] * 1e-3, f_seg, S0=s0_obs) - signal

    sol = least_squares(
        res_1d, np.array([ds0]), bounds=(np.array([ds_lb]), np.array([ds_ub])),
        method="trf", x_scale=[30.0], max_nfev=500,
    )
    Dstar_seg = float(sol.x[0] * 1e-3)
    out = {"D": D_seg, "Dstar": Dstar_seg, "f": f_seg}
    if return_s0:
        out["S0"] = s0_obs
    if return_se:
        se = _gn_se(sol, len(b), 3)
        out["se_D"] = float(np.nan)
        out["se_Dstar"] = float(se[0] * 1e-3)
        out["se_f"] = float(np.nan)
    return out


def _segmented_stage1(signals, b):
    """Vectorized high-b (b >= 200) log-linear initialization for (D, f, S0)."""
    N = signals.shape[0]
    b = np.asarray(b, dtype=float)
    j0 = int(np.argmin(b))
    s0_obs = np.where(signals[:, j0] > 0, signals[:, j0], np.max(signals, axis=1))
    s0_obs = np.where(s0_obs > 0, s0_obs, 1.0)

    D_seg = np.full(N, 1.2e-3, dtype=float)
    f_seg = np.full(N, 0.15, dtype=float)
    tail = b >= 200.0
    if np.sum(tail) >= 2:
        all_pos = np.all(signals[:, tail] > 0, axis=1)
        if np.any(all_pos):
            b_hi = b[tail]
            bm = float(b_hi.mean())
            denom = float(np.sum((b_hi - bm) ** 2)) + 1e-12
            y_hi = np.log(signals[all_pos][:, tail])
            ym = y_hi.mean(axis=1)
            slope = np.sum((b_hi[None, :] - bm) * (y_hi - ym[:, None]), axis=1) / denom
            D_seg[all_pos] = np.clip(-slope, _LB[0] * 1e-3, _UB[0] * 1e-3)
            A = np.exp(ym - slope * bm)
            f_seg[all_pos] = np.clip(1.0 - A / s0_obs[all_pos], _LB[2], _UB[2])
        for i in np.flatnonzero(~all_pos):
            pos_t = tail & (signals[i] > 0)
            if pos_t.sum() >= 2:
                sl, ic = np.polyfit(b[pos_t], np.log(signals[i, pos_t]), 1)
                D_seg[i] = float(np.clip(-sl, _LB[0] * 1e-3, _UB[0] * 1e-3))
                f_seg[i] = float(np.clip(1.0 - np.exp(ic) / s0_obs[i], _LB[2], _UB[2]))
    return D_seg, f_seg, s0_obs


def fit_segmented_nlls_batch(signals, b=DEFAULT_B_VALUES,
                             dstar_bounds=None, return_se=False):
    """Vectorized fast batch solver for two-step segmented IVIM NLLS."""
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    b = np.asarray(b, dtype=float)
    N = signals.shape[0]
    ds_lb, ds_ub = ((float(dstar_bounds[0]), float(dstar_bounds[1]))
                    if dstar_bounds is not None else (_LB[1], _UB[1]))

    D_seg, f_seg, s0_obs = _segmented_stage1(signals, b)

    # Global coarse grid over D* (scaled 1e-3 units)
    grid = np.linspace(ds_lb, ds_ub, 60)
    ed = (1.0 - f_seg[:, None]) * np.exp(-b[None, :] * D_seg[:, None])  # (N, B)
    eds_g = np.exp(-b[None, :] * (grid[:, None] * 1e-3))               # (G, B)
    base_res = signals - s0_obs[:, None] * ed                          # (N, B)
    sf = s0_obs * f_seg                                                # (N,)
    # RSS(n, g) = ||base_res[n] - sf[n] * eds_g[g]||^2
    term2 = -2.0 * sf[:, None] * (base_res @ eds_g.T)
    term3 = (sf ** 2)[:, None] * np.sum(eds_g ** 2, axis=1)[None, :]
    best_idx = np.argmin(term2 + term3, axis=1)
    ds_e3 = grid[best_idx].copy()

    # Vectorized projected Gauss-Newton with per-voxel damping
    lam = np.full(N, 1e-4, dtype=float)
    cur_pred = s0_obs[:, None] * ed + sf[:, None] * np.exp(-b[None, :] * (ds_e3[:, None] * 1e-3))
    cur_rss = np.sum((cur_pred - signals) ** 2, axis=1)
    bb_e3 = b[None, :] * 1e-3
    for _ in range(25):
        eds = np.exp(-bb_e3 * ds_e3[:, None])
        pred = s0_obs[:, None] * ed + sf[:, None] * eds
        res = pred - signals
        jac = sf[:, None] * (-bb_e3) * eds
        jtj = np.sum(jac * jac, axis=1)
        jtr = np.sum(jac * res, axis=1)
        step = -jtr / np.maximum(jtj + lam * np.maximum(jtj, 1.0), 1e-12)
        cand = np.clip(ds_e3 + step, ds_lb, ds_ub)
        cand_pred = s0_obs[:, None] * ed + sf[:, None] * np.exp(-bb_e3 * cand[:, None])
        cand_rss = np.sum((cand_pred - signals) ** 2, axis=1)
        acc = cand_rss <= cur_rss
        ds_e3 = np.where(acc, cand, ds_e3)
        cur_rss = np.where(acc, cand_rss, cur_rss)
        lam = np.where(acc, np.maximum(lam * 0.3, 1e-9), np.minimum(lam * 5.0, 1e6))

    out = np.column_stack([D_seg, ds_e3 * 1e-3, f_seg])
    if not return_se:
        return out

    eds = np.exp(-bb_e3 * ds_e3[:, None])
    pred = s0_obs[:, None] * ed + sf[:, None] * eds
    rss = np.sum((pred - signals) ** 2, axis=1)
    jac = sf[:, None] * (-bb_e3) * eds
    jtj = np.sum(jac * jac, axis=1) + 1e-9
    dof = max(len(b) - 3, 1)
    se_ds = np.sqrt(np.clip((rss / dof) / jtj, 0.0, None)) * 1e-3
    se = np.column_stack([np.full(N, np.nan), se_ds, np.full(N, np.nan)])
    return out, se


def fit_simultaneous_nlls_fast(signals, b=DEFAULT_B_VALUES,
                               dstar_bounds=None, return_se=False):
    """Vectorized fast batch simultaneous 4-parameter IVIM NLLS solver (LM + GN SEs)."""
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    b = np.asarray(b, dtype=float)
    N, B = signals.shape
    ds_lb, ds_ub = ((float(dstar_bounds[0]), float(dstar_bounds[1]))
                    if dstar_bounds is not None else (_LB[1], _UB[1]))

    D_seg, f_seg, s0_obs = _segmented_stage1(signals, b)
    f0 = np.clip(f_seg, 0.02, 0.50)

    # Coarse 25-point D* initialization given (D_seg, f0, s0_obs)
    grid = np.linspace(ds_lb, ds_ub, 25)
    ed0 = (1.0 - f0[:, None]) * np.exp(-b[None, :] * D_seg[:, None])
    eds_g = np.exp(-b[None, :] * (grid[:, None] * 1e-3))
    base_res = signals - s0_obs[:, None] * ed0
    sf = s0_obs * f0
    best_idx = np.argmin(
        -2.0 * sf[:, None] * (base_res @ eds_g.T)
        + (sf ** 2)[:, None] * np.sum(eds_g ** 2, axis=1)[None, :],
        axis=1,
    )
    ds0_e3 = np.clip(grid[best_idx], ds_lb + 1e-6, ds_ub - 1e-6)

    lb = np.column_stack([
        np.full(N, _LB[0]),
        np.full(N, ds_lb),
        np.full(N, _LB[2]),
        0.3 * s0_obs,
    ])
    ub = np.column_stack([
        np.full(N, _UB[0]),
        np.full(N, ds_ub),
        np.full(N, _UB[2]),
        3.0 * s0_obs,
    ])
    theta = np.column_stack([D_seg * 1e3, ds0_e3, f0, s0_obs])
    theta = np.clip(theta, lb, ub)

    bb_e3 = b[None, :] * 1e-3
    lam = np.full(N, 1e-2, dtype=float)
    idx4 = np.arange(4)

    def _eval(th):
        D_e3, ds_e3, ff, ss0 = th[:, 0:1], th[:, 1:2], th[:, 2:3], th[:, 3:4]
        ed = np.exp(-bb_e3 * D_e3)
        eds = np.exp(-bb_e3 * ds_e3)
        pred = ss0 * (ff * eds + (1.0 - ff) * ed)
        res = pred - signals
        return res, np.sum(res * res, axis=1), ss0, ff, ed, eds

    res, cur_rss, ss0, ff, ed, eds = _eval(theta)
    eye4 = np.eye(4, dtype=float)[None, :, :]
    for _ in range(35):
        J = np.stack([
            ss0 * (1.0 - ff) * (-bb_e3) * ed,
            ss0 * ff * (-bb_e3) * eds,
            ss0 * (eds - ed),
            ff * eds + (1.0 - ff) * ed,
        ], axis=2)  # (N, B, 4)
        JTJ = np.einsum("nbi,nbj->nij", J, J)
        JTr = np.einsum("nbi,nb->ni", J, res)
        diag_sc = np.zeros_like(JTJ)
        diag_sc[:, idx4, idx4] = np.maximum(np.diagonal(JTJ, axis1=1, axis2=2), 1e-6)
        H = JTJ + lam[:, None, None] * diag_sc + 1e-9 * eye4
        try:
            step = np.linalg.solve(H, -JTr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        cand = np.clip(theta + step, lb, ub)
        c_res, c_rss, c_s0, c_f, c_ed, c_eds = _eval(cand)
        acc = c_rss <= cur_rss
        acc_col = acc[:, None]
        theta = np.where(acc_col, cand, theta)
        res = np.where(acc_col, c_res, res)
        cur_rss = np.where(acc, c_rss, cur_rss)
        ss0 = np.where(acc_col, c_s0, ss0)
        ff = np.where(acc_col, c_f, ff)
        ed = np.where(acc_col, c_ed, ed)
        eds = np.where(acc_col, c_eds, eds)
        lam = np.where(acc, np.maximum(lam * 0.3, 1e-9), np.minimum(lam * 4.0, 1e7))

    out = np.column_stack([theta[:, 0] * 1e-3, theta[:, 1] * 1e-3, theta[:, 2]])
    if not return_se:
        return out

    J = np.stack([
        ss0 * (1.0 - ff) * (-bb_e3) * ed,
        ss0 * ff * (-bb_e3) * eds,
        ss0 * (eds - ed),
        ff * eds + (1.0 - ff) * ed,
    ], axis=2)
    JTJ = np.einsum("nbi,nbj->nij", J, J) + 1e-9 * eye4
    dof = max(B - 4, 1)
    s2 = cur_rss / dof
    cov = np.linalg.pinv(JTJ) * s2[:, None, None]
    se_raw = np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.0, None))
    se = np.column_stack([se_raw[:, 0] * 1e-3, se_raw[:, 1] * 1e-3, se_raw[:, 2]])
    return out, se



class IVIMQuantileRegressor:
    """Gradient-boosted conditional quantile regression base estimator for CQR.

    Fits one HistGradientBoostingRegressor per (parameter, quantile level). The
    feature vector is the (noisy) signal across b-values; targets are the three
    IVIM parameters.
    """

    def __init__(self, quantile_levels, random_state=0, max_iter=200,
                 learning_rate=0.08, max_leaf_nodes=31):
        self.quantile_levels = sorted({round(float(q), 6) for q in quantile_levels})
        self.random_state = random_state
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.models_ = {}

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        for j in range(len(PARAM_NAMES)):
            for q in self.quantile_levels:
                model = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q,
                    learning_rate=self.learning_rate, max_iter=self.max_iter,
                    max_leaf_nodes=self.max_leaf_nodes,
                    random_state=self.random_state,
                )
                model.fit(X, Y[:, j])
                self.models_[(j, round(float(q), 6))] = model
        return self

    def predict_quantile(self, X, param_idx, q):
        return self.models_[(param_idx, round(float(q), 6))].predict(
            np.asarray(X, dtype=float)
        )
