"""CP2b empirical validation on real OpenSLR SLR28 RIRs: Schroeder RT60, formant inversion error, ERB/Mel aliasing,
room-clustered bootstrap 95% CIs (B=2,000, PCG64(42)), and formal paired room-cluster hypothesis tests."""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

from .acoustic_sim import erb_filterbank_matrix, harmonic_source_envelope_db, room_transfer_gain_db

F0_HZ = 110.0
N_PARTIALS = 44
N_BANDS = 24
N_BANDS_COARSE = 6
N_NOTES = 16
SEED = 42
BOOTSTRAP_REPLICATES = 2000
PERM_MC_REPLICATES = 10000
STRATA = (("low", 0.0, 0.3), ("medium", 0.3, 0.7), ("high", 0.7, np.inf))
THETA_ANCHOR = np.array([0.72, 1.95, 4.2])
THETA_JITTER = np.array([0.15, 0.28, 0.85])
THETA_LO = np.array([0.25, 1.15, 0.5])
THETA_HI = np.array([1.25, 3.20, 9.5])
JND_DB = 0.30


def infer_room_cluster(name: str) -> str:
    """Map an SLR28 RIR filename to its physical acoustic enclosure cluster.

    Repeated microphone placements in the same unaltered physical room
    (AIR Aula Carolina positions 1/3/5 and REVERB-2014 Large Room 1 near/far)
    share a single cluster ID so cluster bootstrap and permutation tests do not
    inflate effective sample size across correlated room measurements.
    """
    if "aula_carolina" in name:
        return "air:aula_carolina"
    if "largeroom1" in name:
        return "RVB2014:largeroom1"
    if name.startswith("air_"):
        parts = name.split("_")
        return f"air:{parts[4]}" if len(parts) > 4 else name
    if name.startswith("RVB2014_"):
        parts = name.split("_")
        return f"RVB2014:{parts[3]}" if len(parts) > 3 else name
    if name.startswith("RWCP_"):
        parts = name.split("_")
        return f"RWCP:{parts[4]}" if len(parts) > 4 else name
    return name


def onset_aligned(rir: np.ndarray) -> np.ndarray:
    """Discard pre-delay: start 1 ms before the direct-path peak."""
    pk = int(np.argmax(np.abs(rir)))
    return rir[max(pk - 16, 0):]


def schroeder_rt60(rir: np.ndarray, fs: int) -> dict[str, float]:
    """Noise-compensated Schroeder backward integration; T20 (-5..-25 dB) or T10 fallback, scaled to 60 dB."""
    h = onset_aligned(rir.astype(float))
    e = h**2
    tail = e[int(0.9 * e.size):]
    noise = float(np.mean(tail)) if tail.size else 0.0
    # Truncate where the 10 ms-smoothed envelope meets the noise floor (Lundeby-style crossing)
    win = max(int(0.010 * fs), 1)
    env = np.convolve(e, np.ones(win) / win, mode="same")
    above = np.nonzero(env > 2.0 * noise)[0]
    cut = int(above[-1]) + 1 if above.size else e.size
    edc = np.cumsum((e[:cut] - noise)[::-1])[::-1]
    edc = np.maximum(edc, 1e-30)
    edc_db = 10.0 * np.log10(edc / edc[0])
    t = np.arange(cut) / fs
    for lo, hi, label in ((-5.0, -25.0, "T20"), (-5.0, -15.0, "T10")):
        m = (edc_db <= lo) & (edc_db >= hi)
        if m.sum() >= 20:
            slope = np.polyfit(t[m], edc_db[m], 1)[0]
            return {"rt60_sec": float(-60.0 / min(slope, -1e-6)), "method": label,
                    "dynamic_range_db": float(-edc_db[-1])}
    return {"rt60_sec": float("nan"), "method": "none", "dynamic_range_db": float(-edc_db[-1])}


def edc_curve_db(rir: np.ndarray, fs: int, step_s: float = 0.02, horizon_s: float = 2.0) -> list[float]:
    """Plain Schroeder EDC (dB) sampled every `step_s` up to `horizon_s` (for figures)."""
    e = onset_aligned(rir.astype(float)) ** 2
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc / edc[0], 1e-12))
    idx = np.arange(0, min(int(horizon_s * fs), edc_db.size), int(step_s * fs))
    return [round(float(v), 3) for v in edc_db[idx]]


def drr_db(rir: np.ndarray, fs: int) -> float:
    h = onset_aligned(rir.astype(float))
    n_direct = int(0.0025 * fs)
    return float(10.0 * np.log10(np.sum(h[:n_direct] ** 2) / max(np.sum(h[n_direct:] ** 2), 1e-30)))


def room_tf_db(rir: np.ndarray, fs: int, freqs_hz: np.ndarray) -> np.ndarray:
    """Real room transfer magnitude at harmonic partials (dB, zero-mean across partials)."""
    h = onset_aligned(rir.astype(float))
    n_fft = int(2 ** np.ceil(np.log2(max(h.size, fs))))
    spec = np.abs(np.fft.rfft(h, n=n_fft))
    grid = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.interp(freqs_hz, grid, spec)
    db = 20.0 * np.log10(np.maximum(mag, 1e-9))
    return db - db.mean()


def mel_filterbank_matrix(freqs_hz: np.ndarray, n_bands: int = N_BANDS) -> np.ndarray:
    """Triangular HTK-mel filterbank on the partial grid, rows normalised to sum 1 (ERB-matrix convention)."""
    mel = 2595.0 * np.log10(1.0 + freqs_hz / 700.0)
    edges = np.linspace(mel.min(), mel.max(), n_bands + 2)
    w = np.zeros((n_bands, freqs_hz.size))
    for b in range(n_bands):
        lo, c, hi = edges[b], edges[b + 1], edges[b + 2]
        w[b] = np.clip(np.minimum((mel - lo) / (c - lo), (hi - mel) / (hi - c)), 0.0, None)
    w += 1e-6
    return w / w.sum(axis=1, keepdims=True)


def retained_detail(fb: np.ndarray, x: np.ndarray) -> float:
    """Fraction of zero-mean partial-domain variance recovered after projecting through fb and back (pinv)."""
    back = np.linalg.pinv(fb) @ (fb @ x)
    return float(np.var(back) / max(np.var(x), 1e-12))


def invert_notes(room_true_db: np.ndarray, assumed_room_db: np.ndarray, fb: np.ndarray, freqs: np.ndarray,
                 theta_true: np.ndarray, jnd: np.ndarray) -> dict[str, float]:
    y = (harmonic_source_envelope_db(freqs, theta_true) + room_true_db[None, :]) @ fb.T + jnd
    hats = np.zeros_like(theta_true)
    for i in range(theta_true.shape[0]):
        def _res(th: np.ndarray, i: int = i) -> np.ndarray:
            return fb @ (harmonic_source_envelope_db(freqs, th) + assumed_room_db) - y[i]
        hats[i] = least_squares(_res, x0=THETA_ANCHOR, bounds=(THETA_LO, THETA_HI), method="trf").x
    err = hats - theta_true
    return {"f1_rmse_khz": float(np.sqrt(np.mean(err[:, 0] ** 2))),
            "f2_rmse_khz": float(np.sqrt(np.mean(err[:, 1] ** 2))),
            "tilt_rmse_db_oct": float(np.sqrt(np.mean(err[:, 2] ** 2)))}


def _group_by_cluster(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[dict[str, Any]]]]:
    cluster_ids = sorted({str(r["room_cluster"]) for r in rows})
    grouped = [[r for r in rows if r["room_cluster"] == cid] for cid in cluster_ids]
    return cluster_ids, grouped


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def room_clustered_bootstrap_mean(
    rows: list[dict[str, Any]],
    key: str,
    *,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_REPLICATES,
) -> dict[str, float]:
    """Room-clustered nonparametric bootstrap 95% CI (percentile) for an RIR-level mean."""
    _, grouped = _group_by_cluster(rows)
    n_clusters = len(grouped)
    cluster_sums = np.array([sum(float(r[key]) for r in g) for g in grouped], dtype=float)
    cluster_sizes = np.array([len(g) for g in grouped], dtype=float)
    point = float(np.sum(cluster_sums) / np.sum(cluster_sizes))

    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_vals = np.sum(cluster_sums[idx], axis=1) / np.sum(cluster_sizes[idx], axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "mean": round(point, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "se_boot": round(float(np.std(boot_vals, ddof=1)), 6),
        "n_clusters": int(n_clusters),
        "n_rirs": int(len(rows)),
    }


def room_clustered_contrast(
    rows_hi: list[dict[str, Any]],
    rows_lo: list[dict[str, Any]],
    key: str,
    *,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """High-vs-Low stratum room-clustered bootstrap 95% CI and exact cluster-label permutation test."""
    _, g_hi = _group_by_cluster(rows_hi)
    _, g_lo = _group_by_cluster(rows_lo)
    n_hi, n_lo = len(g_hi), len(g_lo)

    s_hi = np.array([sum(float(r[key]) for r in g) for g in g_hi], dtype=float)
    c_hi = np.array([len(g) for g in g_hi], dtype=float)
    s_lo = np.array([sum(float(r[key]) for r in g) for g in g_lo], dtype=float)
    c_lo = np.array([len(g) for g in g_lo], dtype=float)

    mean_hi = float(np.sum(s_hi) / np.sum(c_hi))
    mean_lo = float(np.sum(s_lo) / np.sum(c_lo))
    diff_rir = mean_hi - mean_lo

    idx_hi = rng.integers(0, n_hi, size=(n_boot, n_hi))
    idx_lo = rng.integers(0, n_lo, size=(n_boot, n_lo))
    boot_diff = (np.sum(s_hi[idx_hi], axis=1) / np.sum(c_hi[idx_hi], axis=1)) - (
        np.sum(s_lo[idx_lo], axis=1) / np.sum(c_lo[idx_lo], axis=1)
    )
    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])

    # Exact two-sided room-cluster permutation test on cluster means
    cm_hi = s_hi / c_hi
    cm_lo = s_lo / c_lo
    pooled = np.concatenate([cm_hi, cm_lo])
    obs_cluster_diff = float(np.mean(cm_hi) - np.mean(cm_lo))
    n_tot = pooled.size
    comb_indices = list(itertools.combinations(range(n_tot), n_hi))
    n_perms = len(comb_indices)
    ge_count = 0
    total_sum = float(np.sum(pooled))
    for comb in comb_indices:
        sum_a = float(np.sum(pooled[list(comb)]))
        sum_b = total_sum - sum_a
        stat = abs((sum_a / n_hi) - (sum_b / n_lo))
        if stat >= abs(obs_cluster_diff) - 1e-12:
            ge_count += 1
    p_perm = float(ge_count / n_perms)

    return {
        "diff_rir_weighted": round(diff_rir, 6),
        "diff_cluster_mean": round(obs_cluster_diff, 6),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
        "perm_p": round(p_perm, 6),
        "n_perms": int(n_perms),
        "perm_method": "exact_cluster_combinations",
        "n_clusters_high": int(n_hi),
        "n_clusters_low": int(n_lo),
    }


def paired_room_cluster_test(
    rows: list[dict[str, Any]],
    key_a: str,
    key_b: str,
    *,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Paired room-cluster comparison: cluster-bootstrap 95% CI, exact Wilcoxon signed-rank, and exact 2^C sign-flip permutation."""
    _, grouped = _group_by_cluster(rows)
    n_clusters = len(grouped)
    val_a = np.array([np.mean([float(r[key_a]) for r in g]) for g in grouped], dtype=float)
    val_b = np.array([np.mean([float(r[key_b]) for r in g]) for g in grouped], dtype=float)
    diff = val_a - val_b

    obs_mean = float(np.mean(diff))
    obs_median = float(np.median(diff))

    # Room-clustered bootstrap 95% CI (B = 2000) on cluster-level paired difference
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Exact two-sided Wilcoxon signed-rank test on the C room-cluster differences
    w_res = wilcoxon(diff, alternative="two-sided", method="exact")
    w_stat = float(w_res.statistic)
    w_p = float(w_res.pvalue)

    # Exact two-sided paired sign-flip permutation test over all 2^C sign vectors (C=16 -> 65,536)
    if n_clusters <= 18:
        n_perms = 1 << n_clusters
        ints = np.arange(n_perms, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_clusters, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_stats = np.abs(signs @ diff) / float(n_clusters)
        perm_p = float(np.mean(perm_stats >= abs(obs_mean) - 1e-12))
        perm_method = f"exact_2^{n_clusters}"
    else:
        n_perms = PERM_MC_REPLICATES
        signs = rng.choice([-1.0, 1.0], size=(n_perms, n_clusters))
        perm_stats = np.abs(signs @ diff) / float(n_clusters)
        perm_p = float((np.sum(perm_stats >= abs(obs_mean) - 1e-12) + 1) / (n_perms + 1))
        perm_method = f"monte_carlo_{n_perms}"

    return {
        "n_clusters": int(n_clusters),
        "mean_a": round(float(np.mean(val_a)), 6),
        "mean_b": round(float(np.mean(val_b)), 6),
        "mean_diff": round(obs_mean, 6),
        "median_diff": round(obs_median, 6),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
        "wilcoxon_w": round(w_stat, 4),
        "wilcoxon_p": round(w_p, 6),
        "perm_p": round(perm_p, 6),
        "perm_method": perm_method,
        "n_perms": int(n_perms),
    }


def cluster_spearman_inference(
    rows: list[dict[str, Any]],
    key_x: str,
    key_y: str,
    *,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_REPLICATES,
    n_perm: int = PERM_MC_REPLICATES,
) -> dict[str, Any]:
    """Cluster-level Spearman rank correlation with room-clustered bootstrap 95% CI and MC permutation p-value."""
    _, grouped = _group_by_cluster(rows)
    n_clusters = len(grouped)
    cx = np.array([np.mean([float(r[key_x]) for r in g]) for g in grouped], dtype=float)
    cy = np.array([np.mean([float(r[key_y]) for r in g]) for g in grouped], dtype=float)
    rho_cluster = _spearman_corr(cx, cy)

    boot_rhos = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        boot_rhos[b] = _spearman_corr(cx[draw], cy[draw])
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

    rx = np.argsort(np.argsort(cx)).astype(float)
    ry = np.argsort(np.argsort(cy)).astype(float)
    rx_z = (rx - np.mean(rx)) / max(float(np.std(rx)), 1e-12)
    ry_z = (ry - np.mean(ry)) / max(float(np.std(ry)), 1e-12)
    ge = 0
    for _ in range(n_perm):
        perm_ry = rng.permutation(ry_z)
        r_p = float(np.mean(rx_z * perm_ry))
        if abs(r_p) >= abs(rho_cluster) - 1e-12:
            ge += 1
    p_perm = float((ge + 1) / (n_perm + 1))

    return {
        "n_clusters": int(n_clusters),
        "rho_cluster": round(rho_cluster, 6),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
        "perm_p": round(p_perm, 6),
        "n_perms": int(n_perm),
    }


def run_empirical_validation(arrays: dict[str, np.ndarray], cp1: dict[str, Any]) -> dict[str, Any]:
    fs = int(arrays["fs_hz"])
    names = [str(n) for n in arrays["names"]]
    freqs = F0_HZ * np.arange(1, N_PARTIALS + 1, dtype=float)
    erb = erb_filterbank_matrix(freqs, n_bands=N_BANDS)
    erb6 = erb_filterbank_matrix(freqs, n_bands=N_BANDS_COARSE)
    mel = mel_filterbank_matrix(freqs, n_bands=N_BANDS)

    # Preserve exact PCG64(42) draw stream for the 24-band core notes & JND
    rng = np.random.default_rng(np.random.PCG64(SEED))
    theta_true = THETA_ANCHOR[None, :] + rng.uniform(-1.0, 1.0, size=(N_NOTES, 3)) * THETA_JITTER[None, :]
    jnd = JND_DB * rng.standard_normal((N_NOTES, N_BANDS))
    rng_erb6 = np.random.default_rng(np.random.PCG64(SEED + N_BANDS_COARSE))
    jnd6 = JND_DB * rng_erb6.standard_normal((N_NOTES, N_BANDS_COARSE))

    rows = []
    for i, name in enumerate(names):
        rir = arrays["rir_int16"][i, : int(arrays["lengths"][i])].astype(float)
        rt = schroeder_rt60(rir, fs)
        tf_real = room_tf_db(rir, fs, freqs)
        tf_syn = room_transfer_gain_db(freqs, rt["rt60_sec"])
        tf_syn = tf_syn - tf_syn.mean()
        resid = tf_real - tf_syn
        matched = invert_notes(tf_real, tf_syn, erb, freqs, theta_true, jnd)
        ignored = invert_notes(tf_real, np.zeros_like(freqs), erb, freqs, theta_true, jnd)
        matched6 = invert_notes(tf_real, tf_syn, erb6, freqs, theta_true, jnd6)
        ignored6 = invert_notes(tf_real, np.zeros_like(freqs), erb6, freqs, theta_true, jnd6)
        rows.append({
            "name": name,
            "corpus": name.split("_")[0],
            "room_cluster": infer_room_cluster(name),
            **rt,
            "drr_db": drr_db(rir, fs),
            "edc_db_20ms": edc_curve_db(rir, fs),
            "tf_std_db": float(np.std(tf_real)),
            "syn_tf_std_db": float(np.std(tf_syn)),
            "erb_misfit_rms_db": float(np.sqrt(np.mean((erb @ resid) ** 2))),
            "erb6_misfit_rms_db": float(np.sqrt(np.mean((erb6 @ resid) ** 2))),
            "mel_misfit_rms_db": float(np.sqrt(np.mean((mel @ resid) ** 2))),
            "erb_retained": retained_detail(erb, tf_real),
            "erb6_retained": retained_detail(erb6, tf_real),
            "mel_retained": retained_detail(mel, tf_real),
            "f2_rmse_matched_khz": matched["f2_rmse_khz"],
            "tilt_rmse_matched": matched["tilt_rmse_db_oct"],
            "f1_rmse_matched_khz": matched["f1_rmse_khz"],
            "f2_rmse_ignored_khz": ignored["f2_rmse_khz"],
            "tilt_rmse_ignored": ignored["tilt_rmse_db_oct"],
            "f2_rmse_matched_erb6_khz": matched6["f2_rmse_khz"],
            "tilt_rmse_matched_erb6": matched6["tilt_rmse_db_oct"],
            "f2_rmse_ignored_erb6_khz": ignored6["f2_rmse_khz"],
            "tilt_rmse_ignored_erb6": ignored6["tilt_rmse_db_oct"],
        })

    strata: dict[str, dict[str, float]] = {}
    strata_rows: dict[str, list[dict[str, Any]]] = {}
    stratum_keys = (
        "rt60_sec", "drr_db", "tf_std_db", "erb_misfit_rms_db", "erb6_misfit_rms_db", "mel_misfit_rms_db",
        "erb_retained", "erb6_retained", "mel_retained",
        "f2_rmse_matched_khz", "tilt_rmse_matched", "f2_rmse_ignored_khz", "tilt_rmse_ignored",
        "f2_rmse_matched_erb6_khz", "f2_rmse_ignored_erb6_khz",
    )
    for label, lo_t, hi_t in STRATA:
        sel = [r for r in rows if lo_t <= r["rt60_sec"] < hi_t]
        strata_rows[label] = sel
        n_cl = len({r["room_cluster"] for r in sel})
        strata[label] = {
            "n_rirs": len(sel),
            "n_clusters": n_cl,
            **{k: float(np.mean([r[k] for r in sel])) for k in stratum_keys},
        }

    # Room-clustered nonparametric bootstrap (B = 2,000, PCG64(42)) and formal paired tests
    rng_stat = np.random.default_rng(np.random.PCG64(SEED))
    boot_metrics = (
        "erb_misfit_rms_db",
        "f2_rmse_matched_khz",
        "f2_rmse_ignored_khz",
        "f2_rmse_ignored_erb6_khz",
        "tilt_rmse_matched",
        "tilt_rmse_ignored",
        "erb_retained",
        "erb6_retained",
    )
    bootstrap_strata: dict[str, dict[str, dict[str, float]]] = {}
    for label in ("low", "medium", "high"):
        bootstrap_strata[label] = {
            m: room_clustered_bootstrap_mean(strata_rows[label], m, rng=rng_stat)
            for m in boot_metrics
        }
    bootstrap_overall = {
        m: room_clustered_bootstrap_mean(rows, m, rng=rng_stat)
        for m in boot_metrics
    }

    high_vs_low = {
        "erb_misfit_rms_db": room_clustered_contrast(strata_rows["high"], strata_rows["low"], "erb_misfit_rms_db", rng=rng_stat),
        "f2_rmse_matched_khz": room_clustered_contrast(strata_rows["high"], strata_rows["low"], "f2_rmse_matched_khz", rng=rng_stat),
        "erb_retained": room_clustered_contrast(strata_rows["high"], strata_rows["low"], "erb_retained", rng=rng_stat),
    }

    paired_tests = {
        "f2_model_vs_flat_erb24": paired_room_cluster_test(rows, "f2_rmse_matched_khz", "f2_rmse_ignored_khz", rng=rng_stat),
        "tilt_model_vs_flat_erb24": paired_room_cluster_test(rows, "tilt_rmse_matched", "tilt_rmse_ignored", rng=rng_stat),
        "f2_erb6_vs_erb24_flat": paired_room_cluster_test(rows, "f2_rmse_ignored_erb6_khz", "f2_rmse_ignored_khz", rng=rng_stat),
        "f2_erb6_vs_erb24_model": paired_room_cluster_test(rows, "f2_rmse_matched_erb6_khz", "f2_rmse_matched_khz", rng=rng_stat),
        "retained_erb24_vs_erb6": paired_room_cluster_test(rows, "erb_retained", "erb6_retained", rng=rng_stat),
        "retained_erb24_vs_mel24": paired_room_cluster_test(rows, "erb_retained", "mel_retained", rng=rng_stat),
        "misfit_erb24_vs_mel24": paired_room_cluster_test(rows, "erb_misfit_rms_db", "mel_misfit_rms_db", rng=rng_stat),
    }

    spearman_cluster = {
        "rt60_vs_erb_misfit": cluster_spearman_inference(rows, "rt60_sec", "erb_misfit_rms_db", rng=rng_stat),
        "rt60_vs_f2_matched": cluster_spearman_inference(rows, "rt60_sec", "f2_rmse_matched_khz", rng=rng_stat),
    }

    rt = np.array([r["rt60_sec"] for r in rows])
    f2m = np.array([r["f2_rmse_matched_khz"] for r in rows])
    rho = _spearman_corr(rt, f2m)
    rho_mis = _spearman_corr(rt, np.array([x["erb_misfit_rms_db"] for x in rows]))
    r = lambda v, n: round(float(v), n)  # noqa: E731
    lo, md, hi = strata["low"], strata["medium"], strata["high"]
    n_clusters_total = len({row["room_cluster"] for row in rows})

    headline = {
        "n_rirs": len(rows),
        "n_room_clusters": n_clusters_total,
        "n_boot": BOOTSTRAP_REPLICATES,
        "n_low": int(lo["n_rirs"]),
        "n_med": int(md["n_rirs"]),
        "n_high": int(hi["n_rirs"]),
        "n_clusters_low": int(lo["n_clusters"]),
        "n_clusters_med": int(md["n_clusters"]),
        "n_clusters_high": int(hi["n_clusters"]),
        "rt60_min": r(rt.min(), 3),
        "rt60_max": r(rt.max(), 3),
        "rt60_low": r(lo["rt60_sec"], 3),
        "rt60_med": r(md["rt60_sec"], 3),
        "rt60_high": r(hi["rt60_sec"], 3),
        "tfstd_low": r(lo["tf_std_db"], 2),
        "tfstd_high": r(hi["tf_std_db"], 2),
        "erbmis_low": r(lo["erb_misfit_rms_db"], 2),
        "erbmis_med": r(md["erb_misfit_rms_db"], 2),
        "erbmis_high": r(hi["erb_misfit_rms_db"], 2),
        "melmis_low": r(lo["mel_misfit_rms_db"], 2),
        "melmis_high": r(hi["mel_misfit_rms_db"], 2),
        "erbret_mean": r(np.mean([x["erb_retained"] for x in rows]), 3),
        "erb6ret_mean": r(np.mean([x["erb6_retained"] for x in rows]), 3),
        "melret_mean": r(np.mean([x["mel_retained"] for x in rows]), 3),
        "f2m_low": r(lo["f2_rmse_matched_khz"], 3),
        "f2m_med": r(md["f2_rmse_matched_khz"], 3),
        "f2m_high": r(hi["f2_rmse_matched_khz"], 3),
        "tiltm_low": r(lo["tilt_rmse_matched"], 3),
        "tiltm_med": r(md["tilt_rmse_matched"], 3),
        "tiltm_high": r(hi["tilt_rmse_matched"], 3),
        "f2i_low": r(lo["f2_rmse_ignored_khz"], 3),
        "f2i_med": r(md["f2_rmse_ignored_khz"], 3),
        "f2i_high": r(hi["f2_rmse_ignored_khz"], 3),
        "tilti_low": r(lo["tilt_rmse_ignored"], 3),
        "tilti_med": r(md["tilt_rmse_ignored"], 3),
        "tilti_high": r(hi["tilt_rmse_ignored"], 3),
        "erbret_low": r(lo["erb_retained"], 3),
        "erbret_high": r(hi["erb_retained"], 3),
        "spearman_rt_f2": r(rho, 3),
        "spearman_rt_erbmis": r(rho_mis, 3),
        "syn_f2_matched": float(cp1["metrics"]["matched_fine_f2_rmse"]),
        "syn_tilt_matched": float(cp1["metrics"]["matched_fine_tilt_rmse"]),
        "syn_tilt_misspec": float(cp1["metrics"]["misspec_fine_tilt_rmse"]),
        # Room-clustered bootstrap & formal test headline scalars
        "boot_erbmis_low_lo": r(bootstrap_strata["low"]["erb_misfit_rms_db"]["ci_lo"], 2),
        "boot_erbmis_low_hi": r(bootstrap_strata["low"]["erb_misfit_rms_db"]["ci_hi"], 2),
        "boot_erbmis_med_lo": r(bootstrap_strata["medium"]["erb_misfit_rms_db"]["ci_lo"], 2),
        "boot_erbmis_med_hi": r(bootstrap_strata["medium"]["erb_misfit_rms_db"]["ci_hi"], 2),
        "boot_erbmis_high_lo": r(bootstrap_strata["high"]["erb_misfit_rms_db"]["ci_lo"], 2),
        "boot_erbmis_high_hi": r(bootstrap_strata["high"]["erb_misfit_rms_db"]["ci_hi"], 2),
        "boot_f2m_low_lo": r(bootstrap_strata["low"]["f2_rmse_matched_khz"]["ci_lo"], 3),
        "boot_f2m_low_hi": r(bootstrap_strata["low"]["f2_rmse_matched_khz"]["ci_hi"], 3),
        "boot_f2m_med_lo": r(bootstrap_strata["medium"]["f2_rmse_matched_khz"]["ci_lo"], 3),
        "boot_f2m_med_hi": r(bootstrap_strata["medium"]["f2_rmse_matched_khz"]["ci_hi"], 3),
        "boot_f2m_high_lo": r(bootstrap_strata["high"]["f2_rmse_matched_khz"]["ci_lo"], 3),
        "boot_f2m_high_hi": r(bootstrap_strata["high"]["f2_rmse_matched_khz"]["ci_hi"], 3),
        "boot_f2i_low_lo": r(bootstrap_strata["low"]["f2_rmse_ignored_khz"]["ci_lo"], 3),
        "boot_f2i_low_hi": r(bootstrap_strata["low"]["f2_rmse_ignored_khz"]["ci_hi"], 3),
        "boot_f2i_med_lo": r(bootstrap_strata["medium"]["f2_rmse_ignored_khz"]["ci_lo"], 3),
        "boot_f2i_med_hi": r(bootstrap_strata["medium"]["f2_rmse_ignored_khz"]["ci_hi"], 3),
        "boot_f2i_high_lo": r(bootstrap_strata["high"]["f2_rmse_ignored_khz"]["ci_lo"], 3),
        "boot_f2i_high_hi": r(bootstrap_strata["high"]["f2_rmse_ignored_khz"]["ci_hi"], 3),
    }

    return {
        "per_rir": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()} for row in rows],
        "strata": {k: {kk: (int(vv) if kk in ("n_rirs", "n_clusters") else round(vv, 6)) for kk, vv in v.items()} for k, v in strata.items()},
        "statistical_inference": {
            "method": "room_clustered_bootstrap_and_exact_paired_tests",
            "seed": SEED,
            "rng": "PCG64",
            "n_boot": BOOTSTRAP_REPLICATES,
            "n_room_clusters": n_clusters_total,
            "bootstrap_strata": bootstrap_strata,
            "bootstrap_overall": bootstrap_overall,
            "high_vs_low_contrasts": high_vs_low,
            "paired_cluster_tests": paired_tests,
            "cluster_spearman": spearman_cluster,
        },
        "headline": headline,
    }
