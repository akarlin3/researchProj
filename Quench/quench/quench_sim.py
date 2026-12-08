"""Deterministic 2D stochastic Landau-Ginzburg / Ising-like thermal quench simulator."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class QuenchEnsembleResult:
    """Microscopic 2D lattice quench snapshots, order-parameter traces, and survival lifetimes."""

    seed: int
    rng_name: str
    lattice_size: int
    quench_depth: float
    noise_temp: float
    dt: float
    final_fields: np.ndarray
    mid_fields: np.ndarray
    magnetization_traces: np.ndarray
    passage_times: np.ndarray
    survived_fraction: float
    median_passage_time: float
    weibull_shape_k: float


def _make_pcg64_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    return rng


def _laplacian_periodic_2d(field: np.ndarray) -> np.ndarray:
    """5-point periodic 2D discrete Laplacian across batch axis 0 (shape: [B, L, L])."""
    return (
        np.roll(field, 1, axis=1)
        + np.roll(field, -1, axis=1)
        + np.roll(field, 1, axis=2)
        + np.roll(field, -1, axis=2)
        - 4.0 * field
    )


def fit_weibull_shape(lifetimes: np.ndarray, censored: np.ndarray) -> float:
    """Log-Weibull regression estimate of hazard aging shape parameter k (>1 indicates aging)."""
    uncensored = lifetimes[~censored]
    if uncensored.size < 6:
        return 1.0
    t_sorted = np.sort(np.maximum(uncensored, 1e-4))
    n_total = float(lifetimes.size)
    ranks = np.arange(1, t_sorted.size + 1, dtype=float)
    # Kaplan-Meier / median-rank survival estimate S(t) = 1 - (rank - 0.3) / (n_total + 0.4)
    surv = np.clip(1.0 - (ranks - 0.3) / (n_total + 0.4), 1e-4, 0.999)
    x = np.log(t_sorted)
    y = np.log(-np.log(surv))
    x_mean = float(np.mean(x))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom < 1e-12:
        return 1.0
    slope = float(np.sum((x - x_mean) * (y - np.mean(y))) / denom)
    return float(np.clip(slope, 0.2, 10.0))


def simulate_quench_ensemble(
    *,
    seed: int = DEFAULT_SEED,
    lattice_size: int = 24,
    n_replicas: int = 48,
    n_steps: int = 160,
    dt: float = 0.06,
    quench_depth: float = 0.85,
    noise_temp: float = 0.28,
    bias_field: float = 0.08,
    coupling_kappa: float = 0.55,
) -> QuenchEnsembleResult:
    """Simulate a metastable thermal quench from phi ~ -0.75 under positive symmetry-breaking field h > 0.

    Measures metastable survival before thermally activated nucleation/coarsening flips mean order
    parameter across m = 0 toward the stable +1 minimum.
    """
    rng = _make_pcg64_rng(seed)
    shape = (n_replicas, lattice_size, lattice_size)
    # Initialize in metastable negative well with short-wavelength thermal disorder
    phi = -0.72 + 0.22 * rng.standard_normal(shape)

    mag_traces = np.zeros((n_replicas, n_steps), dtype=float)
    crossed = np.zeros(n_replicas, dtype=bool)
    passage_times = np.full(n_replicas, float(n_steps) * dt, dtype=float)
    mid_step = n_steps // 4
    mid_fields = np.zeros_like(phi)

    noise_amp = np.sqrt(2.0 * float(noise_temp) * float(dt))
    for step in range(n_steps):
        lap = _laplacian_periodic_2d(phi)
        drift = float(quench_depth) * phi - (phi**3) + float(coupling_kappa) * lap + float(bias_field)
        phi = phi + float(dt) * drift + noise_amp * rng.standard_normal(shape)
        phi = np.clip(phi, -2.5, 2.5)

        if step == mid_step:
            mid_fields = phi.copy()

        m_inst = np.mean(phi, axis=(1, 2))
        mag_traces[:, step] = m_inst
        newly_crossed = (~crossed) & (m_inst >= 0.0)
        if np.any(newly_crossed):
            passage_times[newly_crossed] = float(step + 1) * float(dt)
            crossed[newly_crossed] = True

    censored = ~crossed
    surv_frac = float(np.mean(censored))
    med_t = float(np.median(passage_times))
    shape_k = fit_weibull_shape(passage_times, censored)

    return QuenchEnsembleResult(
        seed=int(seed),
        rng_name="PCG64",
        lattice_size=int(lattice_size),
        quench_depth=float(quench_depth),
        noise_temp=float(noise_temp),
        dt=float(dt),
        final_fields=phi,
        mid_fields=mid_fields,
        magnetization_traces=mag_traces,
        passage_times=passage_times,
        survived_fraction=surv_frac,
        median_passage_time=med_t,
        weibull_shape_k=shape_k,
    )
