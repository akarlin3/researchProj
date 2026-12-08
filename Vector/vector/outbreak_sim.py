"""Deterministic stochastic SEIR incidence simulator with right-truncated reporting delays."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import gamma as gamma_dist

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class OutbreakEnsemble:
    """Simulated true daily incidence, right-truncated preliminary reports, and R_t schedule."""

    seed: int
    rng_name: str
    true_incidence: np.ndarray
    preliminary_reported: np.ndarray
    nowcast_incidence: np.ndarray
    rt_schedule: np.ndarray
    delay_cdf: np.ndarray
    surge_start_day: int


def _make_pcg64_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    return rng


def discrete_reporting_delay_pmf(max_delay: int = 14, mean_days: float = 4.6, shape: float = 3.2) -> np.ndarray:
    """Discretized Gamma reporting-delay PMF over d = 0, ..., max_delay days."""
    scale = float(mean_days) / float(shape)
    edges = np.arange(0, max_delay + 2, dtype=float)
    cdf_edges = gamma_dist.cdf(edges, a=shape, scale=scale)
    pmf = np.diff(cdf_edges)
    pmf[0] = max(pmf[0], 0.04)
    pmf /= np.sum(pmf)
    return pmf


def simulate_seir_reporting_lag(
    *,
    seed: int = DEFAULT_SEED,
    n_trajectories: int = 64,
    n_days: int = 96,
    surge_start_day: int = 44,
    population: int = 250000,
    mean_delay_days: float = 4.6,
) -> OutbreakEnsemble:
    """Simulate stochastic SEIR epidemics with R_t regime jump and real-time reporting truncation.

    At real-time evaluation day t, infections occurring on day s <= t have been reported only if
    their reporting delay d <= t - s, so preliminary count C_{t|t} systematically under-reports
    true incidence I_t by factor F_delay(0), with downward bias worst during exponential growth.
    """
    rng = _make_pcg64_rng(seed)
    pmf = discrete_reporting_delay_pmf(max_delay=14, mean_days=float(mean_delay_days))
    cdf = np.cumsum(pmf)
    max_d = pmf.size - 1

    sigma_inv_latent = 1.0 / 3.0
    gamma_inv_inf = 1.0 / 5.0

    # Endemic baseline R_t = 0.96 -> abrupt variant/seasonal surge R_t = 1.92 at surge_start_day
    days = np.arange(n_days)
    rt_sched = np.where(
        days < surge_start_day,
        0.96,
        1.92 - 0.35 * np.maximum(days - (surge_start_day + 28), 0) / 24.0,
    )

    true_inc = np.zeros((n_trajectories, n_days), dtype=float)
    # reporting_triangle[k, s, d] = cases from infection day s reported after delay d
    rep_tri = np.zeros((n_trajectories, n_days, max_d + 1), dtype=float)

    for k in range(n_trajectories):
        s_pop = float(population - 950)
        e_pop = 380.0
        i_pop = 570.0

        for t in range(n_days):
            beta_t = rt_sched[t] * gamma_inv_inf
            # Overdispersed negative-binomial / gamma-Poisson transmission noise
            env_shock = rng.gamma(shape=18.0, scale=1.0 / 18.0)
            lam_inf = max(beta_t * (s_pop / float(population)) * i_pop * env_shock + 8.0, 1.0)
            new_exposed = float(rng.poisson(lam_inf))
            new_infectious = float(rng.poisson(max(sigma_inv_latent * e_pop, 1.0)))
            new_recovered = float(rng.poisson(max(gamma_inv_inf * i_pop, 1.0)))

            s_pop = max(s_pop - new_exposed, 0.0)
            e_pop = max(e_pop + new_exposed - new_infectious, 1.0)
            i_pop = max(i_pop + new_infectious - new_recovered, 1.0)

            true_inc[k, t] = new_infectious
            rep_tri[k, t, :] = rng.multinomial(int(round(new_infectious)), pmf).astype(float)

    # Real-time preliminary counts observed AS OF day t: only today's same-day reports for day t,
    # and more generally a 3-day rolling real-time window suffers right-truncation across lags 0..2
    prelim = np.zeros_like(true_inc)
    nowcast = np.zeros_like(true_inc)
    for t in range(n_days):
        # Preliminary reported count for infection day t observed by end of day t + 1 (delay <= 1)
        obs_by_t1 = rep_tri[:, t, 0] + rep_tri[:, t, 1]
        prelim[:, t] = obs_by_t1
        # Regularized Horvitz-Thompson delay nowcast dividing by cumulative reporting fraction F(1)
        f1 = max(float(cdf[1]), 0.04)
        # Smooth with 2-day anchor to control variance amplification
        if t == 0:
            nowcast[:, t] = obs_by_t1 / f1
        else:
            obs_prev_t2 = rep_tri[:, t - 1, 0] + rep_tri[:, t - 1, 1] + rep_tri[:, t - 1, 2]
            est_prev = obs_prev_t2 / max(float(cdf[2]), 0.06)
            growth_hat = np.clip((obs_by_t1 / f1) / np.maximum(est_prev, 1.0), 0.65, 1.65)
            nowcast[:, t] = 0.72 * (obs_by_t1 / f1) + 0.28 * (est_prev * growth_hat)

    return OutbreakEnsemble(
        seed=int(seed),
        rng_name="PCG64",
        true_incidence=true_inc,
        preliminary_reported=prelim,
        nowcast_incidence=nowcast,
        rt_schedule=rt_sched,
        delay_cdf=cdf,
        surge_start_day=int(surge_start_day),
    )
