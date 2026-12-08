"""Deterministic harmonic-partial, RIR convolution, and ERB filterbank acoustic simulator."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class RoomTimbreBatch:
    """Synthetic reverberant harmonic partial spectra and psychoacoustic ERB projections."""

    seed: int
    rng_name: str
    freqs_hz: np.ndarray
    theta_true: np.ndarray
    rir_samples: np.ndarray
    rir_t60_measured_sec: float
    clean_partial_db: np.ndarray
    noisy_partial_db: np.ndarray
    erb_matrix: np.ndarray
    erb_obs_db: np.ndarray
    true_t60_sec: float
    snr_db: float
    n_erb_bands: int


def _make_pcg64_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    return rng


def synthesize_schroeder_rir(
    *,
    fs_hz: int = 16000,
    t60_sec: float = 0.75,
    drr_db: float = 2.0,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Generate deterministic direct + early image reflections + Schroeder exponential decay RIR."""
    n_len = max(int(round(1.25 * max(t60_sec, 0.12) * fs_hz)), 1024)
    t = np.arange(n_len, dtype=float) / float(fs_hz)

    rir = np.zeros(n_len, dtype=float)
    rir[0] = 1.0  # Direct arrival

    # Early wall image-source reflections introducing comb-filtering notches
    early_delays_ms = [6.5, 11.2, 17.8, 24.5]
    early_gains = [0.48, -0.34, 0.27, -0.21]
    reverb_scale = np.clip(float(t60_sec) / 0.80, 0.02, 1.5)
    for delay_ms, g in zip(early_delays_ms, early_gains):
        idx = int(round(delay_ms * 1e-3 * fs_hz))
        if idx < n_len:
            rir[idx] += reverb_scale * g

    # Diffuse reverberant tail decaying by 60 dB at t = t60_sec: exp(-3 ln(10) t / T60)
    decay_rate = 3.0 * np.log(10.0) / max(float(t60_sec), 0.02)
    tail = np.exp(-decay_rate * t) * rng.standard_normal(n_len)
    tail[0] = 0.0
    tail_energy = float(np.sum(tail**2)) + 1e-16
    target_tail_energy = (10.0 ** (-float(drr_db) / 10.0)) * max(reverb_scale, 0.05)
    rir = rir + np.sqrt(target_tail_energy / tail_energy) * tail

    # Schroeder backward integration energy decay curve to verify T60
    edc = np.cumsum(rir[::-1] ** 2)[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc / max(edc[0], 1e-16), 1e-12))
    mask = (edc_db <= -5.0) & (edc_db >= -25.0)
    if np.sum(mask) >= 10:
        slope, _ = np.polyfit(t[mask], edc_db[mask], 1)
        t60_est = float(-60.0 / min(slope, -1e-3))
    else:
        t60_est = float(t60_sec)
    return rir, t60_est


def harmonic_source_envelope_db(freqs_hz: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Map timbral parameters theta = [f1_khz, f2_khz, spectral_tilt_db_oct] -> source log-magnitude (dB)."""
    th = np.atleast_2d(np.asarray(theta, dtype=float))
    f_khz = freqs_hz[None, :] / 1000.0
    f1 = th[:, 0:1]
    f2 = th[:, 1:2]
    tilt = th[:, 2:3]

    bw1 = 0.16
    bw2 = 0.24
    res1 = -10.0 * np.log10((f_khz**2 - f1**2) ** 2 + (bw1 * f_khz) ** 2 + 1e-6)
    res2 = -10.0 * np.log10((f_khz**2 - f2**2) ** 2 + (bw2 * f_khz) ** 2 + 1e-6)
    octaves = np.log2(np.maximum(freqs_hz[None, :] / 220.0, 1e-3))
    env = 0.65 * res1 + 0.55 * res2 - tilt * octaves
    return env[0] if np.ndim(theta) == 1 else env


def room_transfer_gain_db(freqs_hz: np.ndarray, t60_sec: float) -> np.ndarray:
    """Analytic/RIR room-transfer coloration: air/wall high-frequency damping + early comb ripple."""
    f_khz = freqs_hz / 1000.0
    scale = max(float(t60_sec), 0.0)
    hf_absorption = -3.4 * scale * (f_khz**1.25)
    comb_ripple = 4.2 * np.tanh(1.6 * scale) * np.cos(2.0 * np.pi * freqs_hz * 0.0065) + 2.4 * np.tanh(
        1.6 * scale
    ) * np.sin(2.0 * np.pi * freqs_hz * 0.0112)
    return hf_absorption + comb_ripple


def erb_filterbank_matrix(freqs_hz: np.ndarray, n_bands: int = 24) -> np.ndarray:
    """Glasberg-Moore ERB-spaced auditory filterbank matrix [n_bands, n_partials] with row sum 1."""
    def _hz_to_erb(f: np.ndarray | float) -> np.ndarray | float:
        return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=float))

    freqs_erb = _hz_to_erb(freqs_hz)
    e_lo = float(np.min(freqs_erb))
    e_hi = float(np.max(freqs_erb))
    centers_erb = np.linspace(e_lo, e_hi, n_bands, dtype=float)
    spacing_erb = max((e_hi - e_lo) / float(max(n_bands - 1, 1)), 0.65)

    diff = (freqs_erb[None, :] - centers_erb[:, None]) / (0.85 * spacing_erb)
    weights = np.exp(-0.5 * (diff**2)) + 1e-6
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights


def generate_room_timbre_batch(
    *,
    seed: int = DEFAULT_SEED,
    n_notes: int = 96,
    f0_hz: float = 110.0,
    n_partials: int = 44,
    true_t60_sec: float = 0.85,
    snr_db: float = 28.0,
    n_erb_bands: int = 24,
) -> RoomTimbreBatch:
    """Generate reverberant harmonic spectra projected through a psychoacoustic ERB filterbank."""
    rng = _make_pcg64_rng(seed)
    freqs_hz = f0_hz * np.arange(1, n_partials + 1, dtype=float)

    # Time-domain Schroeder RIR verification alongside frequency-domain partial transfer
    rir, t60_meas = synthesize_schroeder_rir(t60_sec=max(true_t60_sec, 0.08), rng=rng)

    anchor = np.array([0.72, 1.95, 4.2], dtype=float)
    jitter = np.array([0.15, 0.28, 0.85], dtype=float)
    theta_true = anchor[None, :] + rng.uniform(-1.0, 1.0, size=(n_notes, 3)) * jitter[None, :]

    src_db = harmonic_source_envelope_db(freqs_hz, theta_true)
    room_db = room_transfer_gain_db(freqs_hz, t60_sec=true_t60_sec)
    clean_db = src_db + room_db[None, :]

    # Observation noise in dB inversely proportional to linear SNR
    noise_sigma_db = 8.686 * (10.0 ** (-float(snr_db) / 20.0)) + 0.18
    noisy_db = clean_db + noise_sigma_db * rng.standard_normal(clean_db.shape)

    erb_mat = erb_filterbank_matrix(freqs_hz, n_bands=n_erb_bands)
    erb_obs = noisy_db @ erb_mat.T

    return RoomTimbreBatch(
        seed=int(seed),
        rng_name="PCG64",
        freqs_hz=freqs_hz,
        theta_true=theta_true,
        rir_samples=rir,
        rir_t60_measured_sec=t60_meas,
        clean_partial_db=clean_db,
        noisy_partial_db=noisy_db,
        erb_matrix=erb_mat,
        erb_obs_db=erb_obs,
        true_t60_sec=float(true_t60_sec),
        snr_db=float(snr_db),
        n_erb_bands=int(n_erb_bands),
    )
