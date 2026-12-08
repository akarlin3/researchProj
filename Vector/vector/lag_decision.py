"""Regime-aware conformal calibration and asymmetric tail-loss outbreak decision evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .outbreak_sim import DEFAULT_SEED, OutbreakEnsemble, simulate_seir_reporting_lag


@dataclass(frozen=True)
class LagDecisionMetrics:
    """Surge coverage, pinball/tail regret, and intervention trigger delay across forecasters."""

    naive_lag_surge_cov: float
    static_conformal_surge_cov: float
    regime_aci_surge_cov: float
    naive_asymmetric_regret: float
    static_asymmetric_regret: float
    regime_aci_asymmetric_regret: float
    mean_naive_trigger_delay_days: float
    mean_aci_trigger_delay_days: float
    preliminary_underreport_ratio: float


def _asymmetric_surge_regret(
    true_future: np.ndarray,
    upper_band: np.ndarray,
    capacity_threshold: float,
    cost_unmitigated_overflow: float = 8.5,
    cost_false_mobilization: float = 1.0,
) -> np.ndarray:
    """Decision loss when hospital surge mobilization triggers iff upper_band >= capacity_threshold."""
    trigger = upper_band >= capacity_threshold
    overflow = np.maximum(true_future - capacity_threshold, 0.0) / max(capacity_threshold, 1.0)
    # Oracle triggers iff cost_unmitigated_overflow * overflow >= cost_false_mobilization
    loss_act = np.full_like(true_future, cost_false_mobilization)
    loss_wait = cost_unmitigated_overflow * overflow
    oracle_loss = np.minimum(loss_act, loss_wait)
    realized_loss = np.where(trigger, loss_act, loss_wait)
    return realized_loss - oracle_loss


def evaluate_outbreak_decisions(
    ens: OutbreakEnsemble,
    *,
    horizon: int = 5,
    alpha: float = 0.10,
    aci_gamma: float = 0.045,
) -> LagDecisionMetrics:
    """Compare lag-naive, static split-conformal, and nowcast + regime-aware ACI prediction bands."""
    n_traj, n_days = ens.true_incidence.shape
    s0 = ens.surge_start_day
    cal_end = s0 - horizon - 2

    # 1. Lag-naive forecaster extrapolates unadjusted right-truncated preliminary counts
    naive_pred = np.zeros((n_traj, n_days - horizon), dtype=float)
    nowcast_pred = np.zeros((n_traj, n_days - horizon), dtype=float)
    y_target = ens.true_incidence[:, horizon:]

    for t in range(n_days - horizon):
        if t < 3:
            g_naive = np.ones(n_traj)
            g_now = np.ones(n_traj)
        else:
            g_naive = np.clip(
                (ens.preliminary_reported[:, t] + 5.0) / (ens.preliminary_reported[:, t - 3] + 5.0),
                0.70,
                1.80,
            ) ** (float(horizon) / 3.0)
            g_now = np.clip(
                (ens.nowcast_incidence[:, t] + 5.0) / (ens.nowcast_incidence[:, t - 3] + 5.0),
                0.70,
                2.10,
            ) ** (float(horizon) / 3.0)
        naive_pred[:, t] = ens.preliminary_reported[:, t] * g_naive
        nowcast_pred[:, t] = ens.nowcast_incidence[:, t] * g_now

    # Naive plug-in Poisson upper bound on unadjusted preliminary forecast
    z90 = 1.6448536
    naive_upper = naive_pred + z90 * np.sqrt(np.maximum(naive_pred, 1.0))

    # Static additive split-conformal calibrated on pre-surge endemic window (days 6 .. cal_end)
    abs_scores_pre = np.abs(y_target[:, 6:cal_end] - nowcast_pred[:, 6:cal_end])
    q_static_abs = float(np.quantile(abs_scores_pre.ravel(), 1.0 - alpha))
    static_upper = nowcast_pred + q_static_abs
    static_lower = np.maximum(nowcast_pred - q_static_abs, 0.0)

    # Regime-aware ACI uses scale-normalized scores + online alpha_t tracking
    rel_scores_pre = abs_scores_pre / np.maximum(nowcast_pred[:, 6:cal_end], 10.0)

    # Nowcast + Gibbs-Candès Adaptive Conformal Inference (ACI) updating alpha_t online + regime-growth score
    aci_upper = np.zeros_like(nowcast_pred)
    aci_lower = np.zeros_like(nowcast_pred)
    history_pool = np.sort(rel_scores_pre.ravel())

    for k in range(n_traj):
        alpha_t = alpha
        recent_scores = list(rel_scores_pre[k])
        for t in range(n_days - horizon):
            eff_level = float(np.clip(1.0 - alpha_t, 0.50, 0.995))
            # Combine baseline pool with recent trajectory residuals so surge jump adapts rapidly
            arr = np.asarray(recent_scores[-18:], dtype=float)
            q_t = max(
                float(np.quantile(arr, eff_level)),
                float(np.quantile(history_pool, min(eff_level, 0.99))),
            )
            # Regime acceleration inflation when 3-day nowcast growth signals R_t > 1
            if t >= 3:
                ratio_3d = (ens.nowcast_incidence[k, t] + 5.0) / (ens.nowcast_incidence[k, t - 3] + 5.0)
                surge_boost = max(ratio_3d - 1.0, 0.0) * 0.55
            else:
                surge_boost = 0.0
            half_w = nowcast_pred[k, t] * (q_t + surge_boost)
            aci_upper[k, t] = nowcast_pred[k, t] + half_w
            aci_lower[k, t] = max(nowcast_pred[k, t] - half_w, 0.0)

            # Delayed feedback arrives only for target day <= t (i.e. forecast made at t - horizon)
            if t >= horizon:
                past_idx = t - horizon
                obs_err = abs(y_target[k, past_idx] - nowcast_pred[k, past_idx]) / max(
                    nowcast_pred[k, past_idx], 10.0
                )
                recent_scores.append(obs_err)
                err_ind = 1.0 if not (aci_lower[k, past_idx] <= y_target[k, past_idx] <= aci_upper[k, past_idx]) else 0.0
                alpha_t = float(np.clip(alpha_t + aci_gamma * (alpha - err_ind), 0.005, 0.35))

    surge_slice = slice(s0 - horizon, n_days - horizon)
    y_surge = y_target[:, surge_slice]

    naive_cov = float(np.mean(y_surge <= naive_upper[:, surge_slice]))
    static_cov = float(
        np.mean((y_surge >= static_lower[:, surge_slice]) & (y_surge <= static_upper[:, surge_slice]))
    )
    aci_cov = float(
        np.mean((y_surge >= aci_lower[:, surge_slice]) & (y_surge <= aci_upper[:, surge_slice]))
    )

    cap_thresh = float(np.quantile(ens.true_incidence[:, :s0], 0.92)) * 1.45
    reg_naive = float(np.mean(_asymmetric_surge_regret(y_surge, naive_upper[:, surge_slice], cap_thresh)))
    reg_static = float(np.mean(_asymmetric_surge_regret(y_surge, static_upper[:, surge_slice], cap_thresh)))
    reg_aci = float(np.mean(_asymmetric_surge_regret(y_surge, aci_upper[:, surge_slice], cap_thresh)))

    # Measure mean trigger delay (days after true target first exceeds cap_thresh)
    naive_delays: list[float] = []
    aci_delays: list[float] = []
    for k in range(n_traj):
        true_cross = np.flatnonzero(y_target[k, s0 - horizon :] >= cap_thresh)
        if true_cross.size == 0:
            continue
        t_true = int(true_cross[0])
        n_cross = np.flatnonzero(naive_upper[k, s0 - horizon :] >= cap_thresh)
        a_cross = np.flatnonzero(aci_upper[k, s0 - horizon :] >= cap_thresh)
        t_n = int(n_cross[0]) if n_cross.size > 0 else (n_days - s0)
        t_a = int(a_cross[0]) if a_cross.size > 0 else (n_days - s0)
        naive_delays.append(float(max(t_n - t_true, 0)))
        aci_delays.append(float(max(t_a - t_true, 0)))

    underrep_ratio = float(
        np.mean(ens.preliminary_reported[:, s0 : s0 + 18])
        / max(float(np.mean(ens.true_incidence[:, s0 : s0 + 18])), 1e-8)
    )

    return LagDecisionMetrics(
        naive_lag_surge_cov=naive_cov,
        static_conformal_surge_cov=static_cov,
        regime_aci_surge_cov=aci_cov,
        naive_asymmetric_regret=reg_naive,
        static_asymmetric_regret=reg_static,
        regime_aci_asymmetric_regret=reg_aci,
        mean_naive_trigger_delay_days=float(np.mean(naive_delays)) if naive_delays else 0.0,
        mean_aci_trigger_delay_days=float(np.mean(aci_delays)) if aci_delays else 0.0,
        preliminary_underreport_ratio=underrep_ratio,
    )


def run_vector_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Execute deterministic SEIR reporting-lag forecasting & asymmetric decision benchmark."""
    ens = simulate_seir_reporting_lag(seed=seed, n_trajectories=64, n_days=96, surge_start_day=44)
    m = evaluate_outbreak_decisions(ens, horizon=5, alpha=0.10)

    regret_reduction_pct = round(
        100.0 * (m.naive_asymmetric_regret - m.regime_aci_asymmetric_regret) / max(m.naive_asymmetric_regret, 1e-8),
        4,
    )

    metrics = {
        "n_trajectories": 64,
        "n_days": 96,
        "forecast_horizon_days": 5,
        "nominal_coverage": 0.90,
        "prelim_underreport_ratio": round(m.preliminary_underreport_ratio, 5),
        "naive_surge_cov": round(m.naive_lag_surge_cov, 5),
        "static_conformal_surge_cov": round(m.static_conformal_surge_cov, 5),
        "regime_aci_surge_cov": round(m.regime_aci_surge_cov, 5),
        "naive_regret": round(m.naive_asymmetric_regret, 5),
        "static_regret": round(m.static_asymmetric_regret, 5),
        "regime_aci_regret": round(m.regime_aci_asymmetric_regret, 5),
        "regret_reduction_pct": regret_reduction_pct,
        "naive_trigger_delay_days": round(m.mean_naive_trigger_delay_days, 4),
        "aci_trigger_delay_days": round(m.mean_aci_trigger_delay_days, 4),
    }

    refutations = {
        "R1_reporting_lag_severely_undercovers_naive_surge_bands": bool(
            m.preliminary_underreport_ratio < 0.45 and m.naive_lag_surge_cov < 0.25
        ),
        "R2_regime_aware_aci_outperforms_static_conformal_coverage": bool(
            m.regime_aci_surge_cov >= 0.84
            and m.regime_aci_surge_cov > m.static_conformal_surge_cov + 0.08
        ),
        "R3_nowcast_aci_slashes_asymmetric_regret_and_trigger_delay": bool(
            m.regime_aci_asymmetric_regret < 0.50 * m.naive_asymmetric_regret
            and m.mean_aci_trigger_delay_days + 1.5 < m.mean_naive_trigger_delay_days
        ),
    }

    return {
        "project": "Vector",
        "division": "Division 18 — Epidemiology Research",
        "status": "In Drafting",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "parameters": {
            "n_trajectories": 64,
            "n_days": 96,
            "surge_start_day": 44,
            "forecast_horizon_days": 5,
            "alpha": 0.10,
            "cost_unmitigated_overflow": 8.5,
            "cost_false_mobilization": 1.0,
        },
        "metrics": metrics,
        "refutation_checks": refutations,
    }


def _sorted_linear_quantile(sorted_arr: list[float] | np.ndarray, q: float) -> float:
    """Exact linear-interpolated quantile on a pre-sorted 1D sequence."""
    n = len(sorted_arr)
    if n == 1:
        return float(sorted_arr[0])
    pos = float(np.clip(q, 0.0, 1.0)) * float(n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - float(lo)
    return float(sorted_arr[lo]) + frac * (float(sorted_arr[hi]) - float(sorted_arr[lo]))


def _run_aci_bands(
    nowcast_incidence: np.ndarray,
    nowcast_pred: np.ndarray,
    y_target: np.ndarray,
    rel_scores_pre: np.ndarray,
    *,
    horizon: int,
    target_alpha: float,
    aci_gamma: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Run online regime-aware ACI at target miscoverage target_alpha (vectorized over trajectories)."""
    n_traj, n_steps = nowcast_pred.shape
    aci_upper = np.zeros_like(nowcast_pred)
    aci_lower = np.zeros_like(nowcast_pred)
    history_pool = np.sort(rel_scores_pre.ravel())
    hp_max = history_pool.size - 1

    alpha_vec = np.full(n_traj, float(target_alpha), dtype=float)
    # Initial pre-surge calibration window has >= 18 scores; keep last 18 per trajectory
    rec_buf = np.array(rel_scores_pre[:, -18:], dtype=float, copy=True)
    w_len = rec_buf.shape[1]
    row_idx = np.arange(n_traj)

    for t in range(n_steps):
        eff_level = np.clip(1.0 - alpha_vec, 0.40, 0.995)
        rec_sorted = np.sort(rec_buf, axis=1)

        pos_r = eff_level * float(w_len - 1)
        lo_r = pos_r.astype(int)
        hi_r = np.minimum(lo_r + 1, w_len - 1)
        frac_r = pos_r - lo_r
        q_rec = rec_sorted[row_idx, lo_r] + frac_r * (rec_sorted[row_idx, hi_r] - rec_sorted[row_idx, lo_r])

        pos_h = np.minimum(eff_level, 0.99) * float(hp_max)
        lo_h = pos_h.astype(int)
        hi_h = np.minimum(lo_h + 1, hp_max)
        frac_h = pos_h - lo_h
        q_hp = history_pool[lo_h] + frac_h * (history_pool[hi_h] - history_pool[lo_h])

        q_t = np.maximum(q_rec, q_hp)
        if t >= 3:
            ratio_3d = (nowcast_incidence[:, t] + 5.0) / (nowcast_incidence[:, t - 3] + 5.0)
            surge_boost = np.maximum(ratio_3d - 1.0, 0.0) * 0.55 * np.minimum(eff_level / 0.90, 1.15)
        else:
            surge_boost = 0.0

        half_w = nowcast_pred[:, t] * (q_t + surge_boost)
        aci_upper[:, t] = nowcast_pred[:, t] + half_w
        aci_lower[:, t] = np.maximum(nowcast_pred[:, t] - half_w, 0.0)

        if t >= horizon:
            past_idx = t - horizon
            obs_err = np.abs(y_target[:, past_idx] - nowcast_pred[:, past_idx]) / np.maximum(
                nowcast_pred[:, past_idx], 10.0
            )
            rec_buf[:, :-1] = rec_buf[:, 1:]
            rec_buf[:, -1] = obs_err
            covered = (aci_lower[:, past_idx] <= y_target[:, past_idx]) & (
                y_target[:, past_idx] <= aci_upper[:, past_idx]
            )
            err_ind = np.where(covered, 0.0, 1.0)
            alpha_vec = np.clip(alpha_vec + aci_gamma * (target_alpha - err_ind), 0.005, 0.55)

    return aci_lower, aci_upper


def _mean_trigger_delay(
    y_target: np.ndarray,
    upper_band: np.ndarray,
    *,
    start_idx: int,
    fallback_delay: int,
    cap_thresh: float,
) -> float:
    delays: list[float] = []
    for k in range(y_target.shape[0]):
        true_cross = np.flatnonzero(y_target[k, start_idx:] >= cap_thresh)
        if true_cross.size == 0:
            continue
        t_true = int(true_cross[0])
        b_cross = np.flatnonzero(upper_band[k, start_idx:] >= cap_thresh)
        t_b = int(b_cross[0]) if b_cross.size > 0 else fallback_delay
        delays.append(float(max(t_b - t_true, 0)))
    return float(np.mean(delays)) if delays else 0.0


def run_vector_cp2_sweep(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Deterministic 5x5 sweep over mean reporting-delay lag x asymmetric intervention-loss ratio."""
    master_rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(master_rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    delay_seeds = [int(s) for s in master_rng.integers(10_000, 999_999, size=5)]

    mean_delays = [1.0, 2.5, 4.5, 7.0, 10.0]
    loss_ratios = [1.0, 2.5, 5.0, 8.5, 15.0]
    horizon = 5
    alpha = 0.10
    nominal_q = 1.0 - alpha
    z90 = 1.6448536

    bayes_quantiles = [round(r / (r + 1.0), 5) for r in loss_ratios]
    quantile_gaps = [round((r / (r + 1.0)) - nominal_q, 5) for r in loss_ratios]

    prelim_ratios: list[float] = []
    naive_cov_curve: list[float] = []
    static_cov_curve: list[float] = []
    aci_cov_curve: list[float] = []

    naive_rel_widths: list[float] = []
    static_rel_widths: list[float] = []
    aci_rel_widths: list[float] = []
    aci_over_static_widths: list[float] = []

    naive_delays_curve: list[float] = []
    static_delays_curve: list[float] = []
    aci_delays_curve: list[float] = []

    naive_regret_mat: list[list[float]] = []
    static_regret_mat: list[list[float]] = []
    aci_regret_mat: list[list[float]] = []
    bayes_aci_regret_mat: list[list[float]] = []
    bayes_aci_cov_mat: list[list[float]] = []
    regret_red_pct_mat: list[list[float]] = []
    gap_mat: list[list[float]] = []

    raw_aci_surge_widths: list[float] = []

    for i, md in enumerate(mean_delays):
        ens = simulate_seir_reporting_lag(
            seed=delay_seeds[i],
            n_trajectories=64,
            n_days=96,
            surge_start_day=44,
            mean_delay_days=md,
        )
        n_traj, n_days = ens.true_incidence.shape
        s0 = ens.surge_start_day
        cal_end = s0 - horizon - 2
        y_target = ens.true_incidence[:, horizon:]

        naive_pred = np.zeros((n_traj, n_days - horizon), dtype=float)
        nowcast_pred = np.zeros((n_traj, n_days - horizon), dtype=float)
        for t in range(n_days - horizon):
            if t < 3:
                g_naive = np.ones(n_traj)
                g_now = np.ones(n_traj)
            else:
                g_naive = np.clip(
                    (ens.preliminary_reported[:, t] + 5.0) / (ens.preliminary_reported[:, t - 3] + 5.0),
                    0.70,
                    1.80,
                ) ** (float(horizon) / 3.0)
                g_now = np.clip(
                    (ens.nowcast_incidence[:, t] + 5.0) / (ens.nowcast_incidence[:, t - 3] + 5.0),
                    0.70,
                    2.10,
                ) ** (float(horizon) / 3.0)
            naive_pred[:, t] = ens.preliminary_reported[:, t] * g_naive
            nowcast_pred[:, t] = ens.nowcast_incidence[:, t] * g_now

        naive_upper = naive_pred + z90 * np.sqrt(np.maximum(naive_pred, 1.0))
        naive_lower = np.maximum(naive_pred - z90 * np.sqrt(np.maximum(naive_pred, 1.0)), 0.0)

        abs_scores_pre = np.abs(y_target[:, 6:cal_end] - nowcast_pred[:, 6:cal_end])
        q_static_abs = float(np.quantile(abs_scores_pre.ravel(), nominal_q))
        static_upper = nowcast_pred + q_static_abs
        static_lower = np.maximum(nowcast_pred - q_static_abs, 0.0)

        rel_scores_pre = abs_scores_pre / np.maximum(nowcast_pred[:, 6:cal_end], 10.0)
        aci_lower, aci_upper = _run_aci_bands(
            ens.nowcast_incidence,
            nowcast_pred,
            y_target,
            rel_scores_pre,
            horizon=horizon,
            target_alpha=alpha,
        )

        surge_slice = slice(s0 - horizon, n_days - horizon)
        y_surge = y_target[:, surge_slice]
        mean_y_surge = max(float(np.mean(y_surge)), 1e-8)

        n_cov = round(float(np.mean(y_surge <= naive_upper[:, surge_slice])), 5)
        s_cov = round(
            float(np.mean((y_surge >= static_lower[:, surge_slice]) & (y_surge <= static_upper[:, surge_slice]))),
            5,
        )
        a_cov = round(
            float(np.mean((y_surge >= aci_lower[:, surge_slice]) & (y_surge <= aci_upper[:, surge_slice]))),
            5,
        )

        w_naive = float(np.mean(naive_upper[:, surge_slice] - naive_lower[:, surge_slice]))
        w_static = float(np.mean(static_upper[:, surge_slice] - static_lower[:, surge_slice]))
        w_aci = float(np.mean(aci_upper[:, surge_slice] - aci_lower[:, surge_slice]))
        raw_aci_surge_widths.append(w_aci)

        naive_rel_widths.append(round(w_naive / mean_y_surge, 5))
        static_rel_widths.append(round(w_static / mean_y_surge, 5))
        aci_rel_widths.append(round(w_aci / mean_y_surge, 5))
        aci_over_static_widths.append(round(w_aci / max(w_static, 1e-8), 4))

        cap_thresh = float(np.quantile(ens.true_incidence[:, :s0], 0.92)) * 1.45
        nd = round(
            _mean_trigger_delay(
                y_target, naive_upper, start_idx=s0 - horizon, fallback_delay=n_days - s0, cap_thresh=cap_thresh
            ),
            4,
        )
        sd = round(
            _mean_trigger_delay(
                y_target, static_upper, start_idx=s0 - horizon, fallback_delay=n_days - s0, cap_thresh=cap_thresh
            ),
            4,
        )
        ad = round(
            _mean_trigger_delay(
                y_target, aci_upper, start_idx=s0 - horizon, fallback_delay=n_days - s0, cap_thresh=cap_thresh
            ),
            4,
        )

        underrep = round(
            float(np.mean(ens.preliminary_reported[:, s0 : s0 + 18]))
            / max(float(np.mean(ens.true_incidence[:, s0 : s0 + 18])), 1e-8),
            5,
        )

        prelim_ratios.append(underrep)
        naive_cov_curve.append(n_cov)
        static_cov_curve.append(s_cov)
        aci_cov_curve.append(a_cov)
        naive_delays_curve.append(nd)
        static_delays_curve.append(sd)
        aci_delays_curve.append(ad)

        row_n: list[float] = []
        row_s: list[float] = []
        row_a: list[float] = []
        row_ba: list[float] = []
        row_bcov: list[float] = []
        row_red: list[float] = []
        row_gap: list[float] = []

        for j, r_loss in enumerate(loss_ratios):
            rn = round(
                float(np.mean(_asymmetric_surge_regret(y_surge, naive_upper[:, surge_slice], cap_thresh, r_loss, 1.0))),
                5,
            )
            rs = round(
                float(
                    np.mean(_asymmetric_surge_regret(y_surge, static_upper[:, surge_slice], cap_thresh, r_loss, 1.0))
                ),
                5,
            )
            ra = round(
                float(np.mean(_asymmetric_surge_regret(y_surge, aci_upper[:, surge_slice], cap_thresh, r_loss, 1.0))),
                5,
            )

            bayes_alpha = 1.0 / (1.0 + r_loss)
            b_lower, b_upper = _run_aci_bands(
                ens.nowcast_incidence,
                nowcast_pred,
                y_target,
                rel_scores_pre,
                horizon=horizon,
                target_alpha=bayes_alpha,
            )
            rba = round(
                float(np.mean(_asymmetric_surge_regret(y_surge, b_upper[:, surge_slice], cap_thresh, r_loss, 1.0))),
                5,
            )
            bcov = round(
                float(np.mean((y_surge >= b_lower[:, surge_slice]) & (y_surge <= b_upper[:, surge_slice]))),
                5,
            )
            red_pct = round(100.0 * (rn - ra) / max(rn, 1e-8), 4)

            row_n.append(rn)
            row_s.append(rs)
            row_a.append(ra)
            row_ba.append(rba)
            row_bcov.append(bcov)
            row_red.append(red_pct)
            row_gap.append(quantile_gaps[j])

        naive_regret_mat.append(row_n)
        static_regret_mat.append(row_s)
        aci_regret_mat.append(row_a)
        bayes_aci_regret_mat.append(row_ba)
        bayes_aci_cov_mat.append(row_bcov)
        regret_red_pct_mat.append(row_red)
        gap_mat.append(row_gap)

    aci_width_inflation_vs_1d = [
        round(w / max(raw_aci_surge_widths[0], 1e-8), 4) for w in raw_aci_surge_widths
    ]

    headline = {
        "n_grid_cells": len(mean_delays) * len(loss_ratios),
        "min_delay_days": mean_delays[0],
        "max_delay_days": mean_delays[-1],
        "min_loss_ratio": loss_ratios[0],
        "max_loss_ratio": loss_ratios[-1],
        "prelim_ratio_delay1": prelim_ratios[0],
        "prelim_ratio_delay10": prelim_ratios[-1],
        "naive_cov_delay1": naive_cov_curve[0],
        "naive_cov_delay10": naive_cov_curve[-1],
        "static_cov_min": round(min(static_cov_curve), 5),
        "static_cov_max": round(max(static_cov_curve), 5),
        "aci_cov_min": round(min(aci_cov_curve), 5),
        "aci_cov_max": round(max(aci_cov_curve), 5),
        "aci_rel_width_delay1": aci_rel_widths[0],
        "aci_rel_width_delay10": aci_rel_widths[-1],
        "aci_width_inflation_10d_vs_1d": aci_width_inflation_vs_1d[-1],
        "naive_delay_10d": naive_delays_curve[-1],
        "static_delay_10d": static_delays_curve[-1],
        "aci_delay_10d": aci_delays_curve[-1],
        "max_naive_regret": naive_regret_mat[-1][-1],
        "static_regret_at_max_cell": static_regret_mat[-1][-1],
        "aci_regret_at_max_cell": aci_regret_mat[-1][-1],
        "bayes_aci_regret_at_max_cell": bayes_aci_regret_mat[-1][-1],
        "aci_regret_d1_r1": aci_regret_mat[0][0],
        "bayes_aci_regret_d1_r1": bayes_aci_regret_mat[0][0],
        "quantile_gap_ratio1": quantile_gaps[0],
        "quantile_gap_ratio8_5": quantile_gaps[3],
        "quantile_gap_ratio15": quantile_gaps[4],
    }

    return {
        "project": "Vector",
        "checkpoint": "CP2",
        "seed": int(seed),
        "rng": "PCG64",
        "synthetic_only": True,
        "axes": {
            "mean_delay_days": mean_delays,
            "loss_ratio": loss_ratios,
            "bayes_optimal_quantile": bayes_quantiles,
            "nominal_statistical_quantile": nominal_q,
            "decision_calibration_quantile_gap": quantile_gaps,
        },
        "delay_curves": {
            "prelim_underreport_ratio": prelim_ratios,
            "naive_surge_cov": naive_cov_curve,
            "static_surge_cov": static_cov_curve,
            "aci_surge_cov": aci_cov_curve,
            "naive_rel_width": naive_rel_widths,
            "static_rel_width": static_rel_widths,
            "aci_rel_width": aci_rel_widths,
            "aci_width_inflation_vs_1d": aci_width_inflation_vs_1d,
            "aci_over_static_width_ratio": aci_over_static_widths,
            "naive_trigger_delay_days": naive_delays_curve,
            "static_trigger_delay_days": static_delays_curve,
            "aci_trigger_delay_days": aci_delays_curve,
        },
        "matrices": {
            "naive_regret": naive_regret_mat,
            "static_regret": static_regret_mat,
            "aci_regret": aci_regret_mat,
            "bayes_aci_regret": bayes_aci_regret_mat,
            "bayes_aci_surge_cov": bayes_aci_cov_mat,
            "regret_reduction_pct": regret_red_pct_mat,
            "decision_calibration_quantile_gap": gap_mat,
        },
        "headline": headline,
    }

