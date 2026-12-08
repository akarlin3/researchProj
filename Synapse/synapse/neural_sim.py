"""Deterministic coupled Wilson-Cowan / Poisson spiking and EEG/fMRI forward generator."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class NeuralForwardObservation:
    """Synthetic microscopic neural trajectories and macroscopic EEG/fMRI projections."""

    seed: int
    rng_name: str
    dt_sec: float
    excitatory_rates_hz: np.ndarray
    inhibitory_rates_hz: np.ndarray
    spike_counts: np.ndarray
    lead_field: np.ndarray
    eeg_clean: np.ndarray
    eeg_noisy: np.ndarray
    bold_clean: np.ndarray
    bold_noisy: np.ndarray
    noise_std_eeg: float
    noise_std_bold: float
    spectral_decay: float
    snr_db: float


def _make_pcg64_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator for deterministic simulation.")
    return rng


def _sigmoid(x: np.ndarray, gain: float = 1.35, threshold: float = 2.1) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-gain * (x - threshold)))


def build_lead_field(
    n_sensors: int,
    n_sources: int,
    spectral_decay: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct an M x P forward lead-field matrix with controlled singular-value decay."""
    u_raw = rng.standard_normal((n_sensors, n_sensors))
    v_raw = rng.standard_normal((n_sources, n_sources))
    u_mat, _ = np.linalg.qr(u_raw)
    v_mat, _ = np.linalg.qr(v_raw)
    k = min(n_sensors, n_sources)
    indices = np.arange(k, dtype=float)
    singular_vals = np.exp(-float(spectral_decay) * indices)
    singular_vals /= np.linalg.norm(singular_vals) / np.sqrt(float(k))
    s_mat = np.zeros((n_sensors, n_sources), dtype=float)
    for idx in range(k):
        s_mat[idx, idx] = singular_vals[idx]
    return u_mat @ s_mat @ v_mat.T


def hemodynamic_hrf_kernel(dt_sec: float, duration_sec: float = 16.0) -> np.ndarray:
    """Canonical double-gamma hemodynamic impulse response normalized to unit L1 gain."""
    t = np.arange(0.0, duration_sec, dt_sec, dtype=float)
    if t.size == 0:
        return np.array([1.0], dtype=float)

    def _gamma_pdf(grid: np.ndarray, shape: float, scale: float) -> np.ndarray:
        out = np.zeros_like(grid)
        pos = grid > 0.0
        g = grid[pos]
        log_p = (shape - 1.0) * np.log(g) - g / scale - shape * np.log(scale) - gammaln(shape)
        out[pos] = np.exp(log_p)
        return out

    peak = _gamma_pdf(t, shape=6.0, scale=1.0)
    undershoot = 0.20 * _gamma_pdf(t, shape=16.0, scale=1.0)
    kernel = peak - undershoot
    norm = float(np.sum(np.abs(kernel)))
    return kernel / (norm if norm > 0.0 else 1.0)


def generate_coupled_neural_observations(
    *,
    seed: int = DEFAULT_SEED,
    n_sources: int = 12,
    n_sensors: int = 24,
    n_steps: int = 320,
    dt_sec: float = 0.05,
    spectral_decay: float = 0.22,
    snr_db: float = 25.0,
    population_size: int = 80,
) -> NeuralForwardObservation:
    """Simulate coupled Wilson-Cowan populations, Poisson spikes, and noisy EEG/fMRI projections."""
    rng = _make_pcg64_rng(seed)

    # Ring-coupled excitatory-inhibitory cortical patch network
    idx = np.arange(n_sources)
    dist = np.minimum(np.abs(idx[:, None] - idx[None, :]), n_sources - np.abs(idx[:, None] - idx[None, :]))
    coupling = 0.42 * np.exp(-dist / 2.2)
    np.fill_diagonal(coupling, 0.0)

    e_state = 0.25 + 0.08 * rng.uniform(-1.0, 1.0, size=n_sources)
    i_state = 0.18 + 0.05 * rng.uniform(-1.0, 1.0, size=n_sources)

    tau_e = 0.12
    tau_i = 0.20
    w_ee, w_ei, w_ie, w_ii = 9.5, 8.0, 8.8, 3.2

    t_grid = np.arange(n_steps, dtype=float) * dt_sec
    freqs = 0.55 + 0.18 * np.arange(n_sources, dtype=float)
    phases = np.linspace(0.0, np.pi, n_sources, endpoint=False)
    ext_drive = 1.15 + 0.65 * np.sin(2.0 * np.pi * freqs[:, None] * t_grid[None, :] + phases[:, None])

    e_traj = np.zeros((n_sources, n_steps), dtype=float)
    i_traj = np.zeros((n_sources, n_steps), dtype=float)

    proc_sigma = 0.025 * np.sqrt(dt_sec)
    for t_idx in range(n_steps):
        net_e = w_ee * e_state - w_ei * i_state + coupling @ e_state + ext_drive[:, t_idx]
        net_i = w_ie * e_state - w_ii * i_state + 0.35 * (coupling @ e_state) + 0.45
        de = (-e_state + _sigmoid(net_e)) * (dt_sec / tau_e) + proc_sigma * rng.standard_normal(n_sources)
        di = (-i_state + _sigmoid(net_i)) * (dt_sec / tau_i) + proc_sigma * rng.standard_normal(n_sources)
        e_state = np.clip(e_state + de, 0.01, 0.99)
        i_state = np.clip(i_state + di, 0.01, 0.99)
        e_traj[:, t_idx] = e_state
        i_traj[:, t_idx] = i_state

    # Convert dimensionless activities to firing rates (Hz) and sample microscopic Poisson spikes
    e_rates_hz = 5.0 + 55.0 * e_traj
    i_rates_hz = 4.0 + 40.0 * i_traj
    lam = np.clip(e_rates_hz * dt_sec * float(population_size), 1e-6, None)
    spike_counts = rng.poisson(lam)
    coarse_source = spike_counts.astype(float) / (dt_sec * float(population_size))

    # Forward spatial lead-field projection into EEG sensor array
    lead_field = build_lead_field(n_sensors=n_sensors, n_sources=n_sources, spectral_decay=spectral_decay, rng=rng)
    eeg_clean = lead_field @ coarse_source
    rms_eeg = float(np.sqrt(np.mean(eeg_clean**2)))
    noise_std_eeg = rms_eeg * (10.0 ** (-float(snr_db) / 20.0))
    eeg_noisy = eeg_clean + noise_std_eeg * rng.standard_normal(eeg_clean.shape)

    # Hemodynamic low-pass convolution and temporal downsampling (4x) for fMRI BOLD
    hrf = hemodynamic_hrf_kernel(dt_sec=dt_sec, duration_sec=12.0)
    bold_full = np.zeros_like(coarse_source)
    for s_idx in range(n_sources):
        centered = coarse_source[s_idx] - np.mean(coarse_source[s_idx])
        conv = np.convolve(centered, hrf, mode="full")[:n_steps]
        bold_full[s_idx] = conv
    bold_clean = bold_full[:, ::4]
    rms_bold = float(np.sqrt(np.mean(bold_clean**2)))
    noise_std_bold = max(rms_bold * (10.0 ** (-float(snr_db) / 20.0)), 1e-8)
    bold_noisy = bold_clean + noise_std_bold * rng.standard_normal(bold_clean.shape)

    return NeuralForwardObservation(
        seed=int(seed),
        rng_name="PCG64",
        dt_sec=float(dt_sec),
        excitatory_rates_hz=coarse_source,
        inhibitory_rates_hz=i_rates_hz,
        spike_counts=spike_counts,
        lead_field=lead_field,
        eeg_clean=eeg_clean,
        eeg_noisy=eeg_noisy,
        bold_clean=bold_clean,
        bold_noisy=bold_noisy,
        noise_std_eeg=float(noise_std_eeg),
        noise_std_bold=float(noise_std_bold),
        spectral_decay=float(spectral_decay),
        snr_db=float(snr_db),
    )
