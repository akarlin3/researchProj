"""PFHub Benchmark 1 (spinodal decomposition) Cahn-Hilliard solver for the CP2b public-benchmark validation.

Semi-implicit, linearly stabilised (Eyre-type) scheme on a finite-difference 5-point Laplacian, diagonalised by
FFT (periodic, BM1a) or orthonormal DCT-II (no-flux, BM1b). Parameters follow the PFHub/Jokisaari et al. spec.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

C0, EPS, C_ALPHA, C_BETA, RHO, KAPPA, MOBILITY = 0.5, 0.01, 0.3, 0.7, 5.0, 2.0, 5.0
DOMAIN = 200.0
STABILISER = 1.0


@dataclass(frozen=True)
class CHRun:
    variant: str
    dx: float
    times: np.ndarray
    free_energy: np.ndarray
    fields: np.ndarray  # [n_times, n, n] snapshots at `times`


def initial_condition(n: int, dx: float, variant: str) -> np.ndarray:
    offset = 0.0 if variant == "1a" else 0.5
    x = (np.arange(n) + offset) * dx
    xx, yy = np.meshgrid(x, x, indexing="xy")
    return C0 + EPS * (
        np.cos(0.105 * xx) * np.cos(0.11 * yy)
        + (np.cos(0.13 * xx) * np.cos(0.087 * yy)) ** 2
        + np.cos(0.025 * xx - 0.15 * yy) * np.cos(0.07 * xx - 0.02 * yy)
    )


def f_chem(c: np.ndarray) -> np.ndarray:
    return RHO * (c - C_ALPHA) ** 2 * (C_BETA - c) ** 2


def df_chem(c: np.ndarray) -> np.ndarray:
    return 2.0 * RHO * (c - C_ALPHA) * (C_BETA - c) * (C_ALPHA + C_BETA - 2.0 * c)


def free_energy(c: np.ndarray, dx: float, variant: str) -> float:
    """F = sum[f_chem + kappa/2 |grad c|^2] dx^2 with forward differences (periodic or zero-flux)."""
    if variant == "1a":
        gx = (np.roll(c, -1, axis=1) - c) / dx
        gy = (np.roll(c, -1, axis=0) - c) / dx
        grad2 = gx**2 + gy**2
        return float(np.sum(f_chem(c) + 0.5 * KAPPA * grad2) * dx * dx)
    gx = np.diff(c, axis=1) / dx
    gy = np.diff(c, axis=0) / dx
    return float((np.sum(f_chem(c)) + 0.5 * KAPPA * (np.sum(gx**2) + np.sum(gy**2))) * dx * dx)


def _laplacian_symbol(n: int, dx: float, variant: str) -> np.ndarray:
    k = np.arange(n)
    if variant == "1a":
        lam1 = (2.0 * np.cos(2.0 * np.pi * k / n) - 2.0) / dx**2
    else:
        lam1 = (2.0 * np.cos(np.pi * k / n) - 2.0) / dx**2
    return lam1[:, None] + lam1[None, :]


def _fwd(c: np.ndarray, variant: str) -> np.ndarray:
    return sfft.fft2(c) if variant == "1a" else sfft.dctn(c, type=2, norm="ortho")


def _inv(ch: np.ndarray, variant: str) -> np.ndarray:
    return np.real(sfft.ifft2(ch)) if variant == "1a" else sfft.idctn(ch, type=2, norm="ortho")


def dt_schedule(t: float) -> float:
    if t < 20.0:
        return 0.05
    if t < 200.0:
        return 0.25
    if t < 2000.0:
        return 1.0
    return 2.0


def simulate(variant: str, dx: float, t_eval: np.ndarray, t_end: float | None = None) -> CHRun:
    """Integrate BM1a/BM1b on a (200/dx)^2 grid and record F at the requested output times."""
    n = int(round(DOMAIN / dx))
    c = initial_condition(n, dx, variant)
    lam = _laplacian_symbol(n, dx, variant)
    t_eval = np.sort(np.asarray(t_eval, dtype=float))
    t_end = float(t_eval[-1] if t_end is None else t_end)
    out_t, out_f, out_c = [0.0], [free_energy(c, dx, variant)], [c.copy()]
    t, idx = 0.0, int(np.searchsorted(t_eval, 0.0, side="right"))
    denom_cache: dict[float, np.ndarray] = {}
    while t < t_end - 1e-12:
        dt = dt_schedule(t)
        if idx < t_eval.size:
            dt = min(dt, t_eval[idx] - t)
        dt = min(dt, t_end - t)
        key = round(dt, 12)
        if key not in denom_cache:
            denom_cache[key] = 1.0 - dt * MOBILITY * lam * STABILISER + dt * MOBILITY * KAPPA * lam**2
        ch = _fwd(c, variant)
        rhs = ch + dt * MOBILITY * lam * (_fwd(df_chem(c), variant) - STABILISER * ch)
        c = _inv(rhs / denom_cache[key], variant)
        t += dt
        if idx < t_eval.size and abs(t - t_eval[idx]) < 1e-9:
            out_t.append(float(t_eval[idx]))
            out_f.append(free_energy(c, dx, variant))
            out_c.append(c.copy())
            idx += 1
    return CHRun(variant=variant, dx=dx, times=np.array(out_t), free_energy=np.array(out_f), fields=np.stack(out_c))


def block_average(c: np.ndarray, b: int) -> np.ndarray:
    n = c.shape[0] // b
    return c[: n * b, : n * b].reshape(n, b, n, b).mean(axis=(1, 3))


def characteristic_length(c: np.ndarray, dx: float) -> float:
    """Domain size L = 2*pi / <k>_S from the radially averaged structure factor S(k) of c - <c>."""
    n = c.shape[0]
    sk = np.abs(np.fft.fft2(c - c.mean())) ** 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kmag = np.sqrt(k1[:, None] ** 2 + k1[None, :] ** 2)
    mask = kmag > 0
    return float(2.0 * np.pi * np.sum(sk[mask]) / np.sum(kmag[mask] * sk[mask]))
