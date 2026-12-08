"""CP2b empirical public-benchmark validation: real 64/32/16-channel EEGBCI conditioning vs the synthetic wall."""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from .data_loader import MONTAGE_16, MONTAGE_32, RUN_LABELS
from .inverse_wall import compute_effective_rank

N_SOURCES_REF = 12  # matches CP2 source cardinality P
SNRS_DB: tuple[float, ...] = (10.0, 20.0, 35.0)
SUBSPACE_K = 8
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 2000


def _montage_indices(names: list[str], montage: tuple[str, ...] | None) -> list[int]:
    if montage is None:
        return list(range(len(names)))
    return [names.index(n) for n in montage]


def spectrum_metrics(cov: np.ndarray) -> dict[str, float]:
    """Sensor-space singular spectrum s_k = sqrt(eig(C)) -> erank, conditioning, fitted decay gamma."""
    lam = np.clip(np.linalg.eigvalsh(cov)[::-1], 1e-12, None)
    s = np.sqrt(lam)
    m = s.size
    k = min(N_SOURCES_REF, m)
    gamma = float(-np.polyfit(np.arange(k, dtype=float), np.log(s[:k]), 1)[0])
    erank = compute_effective_rank(np.diag(s))
    return {
        "n_channels": int(m),
        "effective_rank": erank,
        "normalized_erank": erank / m,
        "log10_cond": float(np.log10(lam[0] / lam[-1])),
        "log10_fisher_cond_p12": float(np.log10(lam[0] / lam[k - 1])),
        "fitted_gamma": gamma,
        "top12_variance_fraction": float(lam[:k].sum() / lam.sum()),
    }


def surrogate_inverse_metrics(cov: np.ndarray, snr_db: float, p: int = N_SOURCES_REF) -> dict[str, float]:
    """Empirical-spectrum lead-field surrogate L = U diag(s_1..s_P) V^T (CP2 normalisation, P = 12 sources).

    Leakage ||I - R||_F^2 / P, relative CRLB, and Bayes-optimal Wiener-Tikhonov expected relative RMSE
    depend only on the singular values (orthogonal invariance), so the surrogate is exact given the
    real sensor spectrum and the CP1/CP2 SNR convention.
    """
    lam = np.clip(np.linalg.eigvalsh(cov)[::-1], 1e-12, None)
    s = np.sqrt(lam[:p])
    s = s / (np.linalg.norm(s) / np.sqrt(float(p)))
    k = s.size
    signal_rms = float(np.sqrt(np.sum(s**2) / max(cov.shape[0], 1)))
    sigma = signal_rms * 10.0 ** (-snr_db / 20.0)
    reg = sigma**2  # unit source prior
    shrink = s**2 / (s**2 + reg)
    leak = float((np.sum((1.0 - shrink) ** 2) + (p - k)) / p)
    rel_crlb = float(np.sqrt(np.mean(sigma**2 / s**2)))
    wiener_rmse = float(np.sqrt((np.sum(reg / (s**2 + reg)) + (p - k)) / p))
    return {
        "snr_db": snr_db,
        "nullspace_leakage_fraction": leak,
        "relative_crlb_rms": rel_crlb,
        "wiener_rmse": wiener_rmse,
    }


def split_half_subspace_overlap(cov_a: np.ndarray, cov_b: np.ndarray, k: int = SUBSPACE_K) -> float:
    """Mean squared cosine of principal angles between the top-k eigenspaces of two half-run covariances."""
    _, va = np.linalg.eigh(cov_a)
    _, vb = np.linalg.eigh(cov_b)
    ua, ub = va[:, ::-1][:, :k], vb[:, ::-1][:, :k]
    return float(np.sum((ua.T @ ub) ** 2) / k)


def _interp_collapse(cp2: dict[str, Any], gamma: float, snr_db: float) -> float:
    decays = np.asarray(cp2["axes"]["spectral_decays"], dtype=float)
    snrs = list(cp2["axes"]["snrs_db"])
    col = np.asarray(cp2["matrices"]["collapse_fraction"], dtype=float)[:, snrs.index(snr_db)]
    return float(np.interp(gamma, decays, col))


def _exact_paired_permutation_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n sign assignments."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = diff.size
    obs = abs(float(np.mean(diff)))
    signs = np.asarray(list(product((-1.0, 1.0), repeat=n)), dtype=float)
    perm_stats = np.abs((signs * diff[None, :]).mean(axis=1))
    return float(np.mean(perm_stats >= obs - 1e-15))


def _paired_bootstrap_and_tests(
    epoch_rows: dict[str, list[dict[str, Any]]],
    epoch_spectra: dict[str, np.ndarray],
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute paired epoch bootstrap 95% CIs and exact Wilcoxon / permutation tests across montages."""
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator for paired bootstrap.")

    n_epochs = len(epoch_rows["m64"])
    boot_idx = rng.integers(0, n_epochs, size=(int(n_resamples), n_epochs))

    metrics = (
        "effective_rank",
        "normalized_erank",
        "log10_cond",
        "log10_fisher_cond_p12",
        "fitted_gamma",
        "leak_snr10",
        "leak_snr20",
        "rcrlb_snr10",
        "rcrlb_snr20",
        "wrmse_snr10",
        "wrmse_snr20",
    )

    montage_boot: dict[str, dict[str, dict[str, float]]] = {}
    for mkey in ("m64", "m32", "m16"):
        montage_boot[mkey] = {}
        for metric in metrics:
            vals = np.asarray([row[metric] for row in epoch_rows[mkey]], dtype=float)
            boot_means = vals[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boot_means, [2.5, 97.5])
            montage_boot[mkey][metric] = {
                "mean": round(float(np.mean(vals)), 6),
                "ci95_lo": round(float(lo), 6),
                "ci95_hi": round(float(hi), 6),
            }

    spectra_ci95: dict[str, dict[str, list[float]]] = {}
    for mkey in ("m64", "m32", "m16"):
        arr = epoch_spectra[mkey]  # shape (n_epochs, 16)
        boot_curves = arr[boot_idx].mean(axis=1)  # shape (B, 16)
        lo_c, hi_c = np.percentile(boot_curves, [2.5, 97.5], axis=0)
        spectra_ci95[mkey] = {
            "mean": [round(float(v), 6) for v in arr.mean(axis=0)],
            "ci95_lo": [round(float(v), 6) for v in lo_c],
            "ci95_hi": [round(float(v), 6) for v in hi_c],
        }

    contrasts = (("m64", "m32"), ("m32", "m16"), ("m64", "m16"))
    paired_tests: dict[str, Any] = {
        "n_epochs": n_epochs,
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "bootstrap_rng": "PCG64",
        "n_exact_permutations": int(2**n_epochs),
        "contrasts": {},
    }
    for m_a, m_b in contrasts:
        ckey = f"{m_a}_vs_{m_b}"
        paired_tests["contrasts"][ckey] = {}
        for metric in metrics:
            va = np.asarray([row[metric] for row in epoch_rows[m_a]], dtype=float)
            vb = np.asarray([row[metric] for row in epoch_rows[m_b]], dtype=float)
            diff = va - vb
            bdiff = diff[boot_idx].mean(axis=1)
            lo, hi = np.percentile(bdiff, [2.5, 97.5])
            wres = wilcoxon(va, vb, method="exact")
            perm_p = _exact_paired_permutation_p(va, vb)
            n_pos = int(np.sum(diff > 0.0))
            n_neg = int(np.sum(diff < 0.0))
            paired_tests["contrasts"][ckey][metric] = {
                "mean_diff": round(float(np.mean(diff)), 6),
                "ci95_lo": round(float(lo), 6),
                "ci95_hi": round(float(hi), 6),
                "wilcoxon_stat": round(float(wres.statistic), 6),
                "wilcoxon_p_exact": round(float(wres.pvalue), 6),
                "perm_p_exact": round(float(perm_p), 6),
                "n_monotonic": int(max(n_pos, n_neg)),
            }

    return montage_boot, spectra_ci95, paired_tests


def run_empirical_validation(arrays: dict[str, np.ndarray], cp2: dict[str, Any]) -> dict[str, Any]:
    names = [str(n) for n in arrays["channel_names"]]
    runs = [str(r) for r in arrays["runs"]]
    covs = np.asarray(arrays["cov_halves"], dtype=float)
    montages = {"m64": None, "m32": MONTAGE_32, "m16": MONTAGE_16}

    per_run: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {m: {} for m in montages}
    for r_idx, run in enumerate(runs):
        full = covs[r_idx].mean(axis=0)
        for mkey, mont in montages.items():
            idx = _montage_indices(names, mont)
            sub = np.ix_(idx, idx)
            spec = spectrum_metrics(full[sub])
            inv = [surrogate_inverse_metrics(full[sub], snr) for snr in SNRS_DB]
            overlap = split_half_subspace_overlap(covs[r_idx, 0][sub], covs[r_idx, 1][sub])
            row = {
                "run": run,
                "task": RUN_LABELS.get(run, run),
                "montage": mkey,
                **spec,
                "split_half_overlap": overlap,
                **{f"leak_snr{int(v['snr_db'])}": v["nullspace_leakage_fraction"] for v in inv},
                **{f"rcrlb_snr{int(v['snr_db'])}": v["relative_crlb_rms"] for v in inv},
                **{f"wrmse_snr{int(v['snr_db'])}": v["wiener_rmse"] for v in inv},
            }
            per_run.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
            for k, v in row.items():
                if isinstance(v, float):
                    agg[mkey].setdefault(k, []).append(v)

    # Half-run epoch metrics (6 non-overlapping epochs: 3 runs x 2 halves) for paired bootstrap & tests.
    per_epoch_list: list[dict[str, Any]] = []
    epoch_by_montage: dict[str, list[dict[str, Any]]] = {m: [] for m in montages}
    epoch_spectra_raw: dict[str, list[np.ndarray]] = {m: [] for m in montages}
    for r_idx, run in enumerate(runs):
        for h_idx in range(covs.shape[1]):
            cov_h = covs[r_idx, h_idx]
            epoch_id = f"{run}_H{h_idx + 1}"
            for mkey, mont in montages.items():
                idx = _montage_indices(names, mont)
                sub_cov = cov_h[np.ix_(idx, idx)]
                spec = spectrum_metrics(sub_cov)
                inv = [surrogate_inverse_metrics(sub_cov, snr) for snr in SNRS_DB]
                sv = np.sqrt(np.clip(np.linalg.eigvalsh(sub_cov)[::-1], 1e-12, None))
                epoch_spectra_raw[mkey].append(sv[:16] / sv[0])
                erow = {
                    "epoch": epoch_id,
                    "run": run,
                    "half": int(h_idx + 1),
                    "task": RUN_LABELS.get(run, run),
                    "montage": mkey,
                    **spec,
                    **{f"leak_snr{int(v['snr_db'])}": v["nullspace_leakage_fraction"] for v in inv},
                    **{f"rcrlb_snr{int(v['snr_db'])}": v["relative_crlb_rms"] for v in inv},
                    **{f"wrmse_snr{int(v['snr_db'])}": v["wiener_rmse"] for v in inv},
                }
                epoch_by_montage[mkey].append(erow)
                per_epoch_list.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in erow.items()})

    epoch_spectra = {m: np.vstack(v) for m, v in epoch_spectra_raw.items()}
    bootstrap_summary, spectra_ci95, paired_tests = _paired_bootstrap_and_tests(
        epoch_by_montage, epoch_spectra, seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES
    )

    spectra = {}
    for mkey, mont in montages.items():
        idx = _montage_indices(names, mont)
        curves = []
        for r_idx in range(len(runs)):
            full = covs[r_idx].mean(axis=0)[np.ix_(idx, idx)]
            sv = np.sqrt(np.clip(np.linalg.eigvalsh(full)[::-1], 1e-12, None))
            curves.append(sv[:16] / sv[0])
        spectra[mkey] = [round(float(v), 6) for v in np.mean(curves, axis=0)]

    montage_summary = {m: {k: round(float(np.mean(v)), 6) for k, v in d.items()} for m, d in agg.items()}
    for m in montage_summary:
        montage_summary[m]["synthetic_collapse_at_gamma_snr20"] = round(
            _interp_collapse(cp2, montage_summary[m]["fitted_gamma"], 20.0), 6
        )
        montage_summary[m]["synthetic_collapse_at_gamma_snr10"] = round(
            _interp_collapse(cp2, montage_summary[m]["fitted_gamma"], 10.0), 6
        )

    m64, m32, m16 = montage_summary["m64"], montage_summary["m32"], montage_summary["m16"]
    b64, b32, b16 = bootstrap_summary["m64"], bootstrap_summary["m32"], bootstrap_summary["m16"]
    c64_32 = paired_tests["contrasts"]["m64_vs_m32"]
    c32_16 = paired_tests["contrasts"]["m32_vs_m16"]
    c64_16 = paired_tests["contrasts"]["m64_vs_m16"]
    gammas = [row["fitted_gamma"] for row in per_run]
    headline = {
        "n_runs": len(runs),
        "n_epochs": int(paired_tests["n_epochs"]),
        "n_channels_full": len(names),
        "bootstrap_resamples": int(BOOTSTRAP_RESAMPLES),
        "n_exact_permutations": int(paired_tests["n_exact_permutations"]),
        "gamma_mean": round(float(np.mean(gammas)), 6),
        "gamma_min": round(float(np.min(gammas)), 6),
        "gamma_max": round(float(np.max(gammas)), 6),
        "synthetic_sensor_sweep_gamma": float(cp2["axes"]["fixed_sensor_decay"]),
        "erank_m64": m64["effective_rank"],
        "erank_m32": m32["effective_rank"],
        "erank_m16": m16["effective_rank"],
        "erank_m64_ci_lo": b64["effective_rank"]["ci95_lo"],
        "erank_m64_ci_hi": b64["effective_rank"]["ci95_hi"],
        "erank_m32_ci_lo": b32["effective_rank"]["ci95_lo"],
        "erank_m32_ci_hi": b32["effective_rank"]["ci95_hi"],
        "erank_m16_ci_lo": b16["effective_rank"]["ci95_lo"],
        "erank_m16_ci_hi": b16["effective_rank"]["ci95_hi"],
        "nerank_m64": m64["normalized_erank"],
        "nerank_m32": m32["normalized_erank"],
        "nerank_m16": m16["normalized_erank"],
        "log10cond_m64": m64["log10_cond"],
        "log10cond_m32": m32["log10_cond"],
        "log10cond_m16": m16["log10_cond"],
        "log10cond_m64_ci_lo": b64["log10_cond"]["ci95_lo"],
        "log10cond_m64_ci_hi": b64["log10_cond"]["ci95_hi"],
        "log10cond_m32_ci_lo": b32["log10_cond"]["ci95_lo"],
        "log10cond_m32_ci_hi": b32["log10_cond"]["ci95_hi"],
        "log10cond_m16_ci_lo": b16["log10_cond"]["ci95_lo"],
        "log10cond_m16_ci_hi": b16["log10_cond"]["ci95_hi"],
        "log10fcond12_m64": m64["log10_fisher_cond_p12"],
        "log10fcond12_m32": m32["log10_fisher_cond_p12"],
        "log10fcond12_m16": m16["log10_fisher_cond_p12"],
        "overlap_m64": m64["split_half_overlap"],
        "overlap_m32": m32["split_half_overlap"],
        "overlap_m16": m16["split_half_overlap"],
        "leak_snr10_m64": m64["leak_snr10"],
        "leak_snr10_m32": m32["leak_snr10"],
        "leak_snr10_m16": m16["leak_snr10"],
        "leak_snr10_m64_ci_lo": b64["leak_snr10"]["ci95_lo"],
        "leak_snr10_m64_ci_hi": b64["leak_snr10"]["ci95_hi"],
        "leak_snr10_m32_ci_lo": b32["leak_snr10"]["ci95_lo"],
        "leak_snr10_m32_ci_hi": b32["leak_snr10"]["ci95_hi"],
        "leak_snr10_m16_ci_lo": b16["leak_snr10"]["ci95_lo"],
        "leak_snr10_m16_ci_hi": b16["leak_snr10"]["ci95_hi"],
        "leak_snr20_m64": m64["leak_snr20"],
        "leak_snr20_m32": m32["leak_snr20"],
        "leak_snr20_m16": m16["leak_snr20"],
        "leak_snr20_m64_ci_lo": b64["leak_snr20"]["ci95_lo"],
        "leak_snr20_m64_ci_hi": b64["leak_snr20"]["ci95_hi"],
        "leak_snr20_m32_ci_lo": b32["leak_snr20"]["ci95_lo"],
        "leak_snr20_m32_ci_hi": b32["leak_snr20"]["ci95_hi"],
        "leak_snr20_m16_ci_lo": b16["leak_snr20"]["ci95_lo"],
        "leak_snr20_m16_ci_hi": b16["leak_snr20"]["ci95_hi"],
        "leak_snr35_m64": m64["leak_snr35"],
        "rcrlb_snr20_m64": m64["rcrlb_snr20"],
        "rcrlb_snr20_m32": m32["rcrlb_snr20"],
        "rcrlb_snr20_m16": m16["rcrlb_snr20"],
        "rcrlb_snr20_m64_ci_lo": b64["rcrlb_snr20"]["ci95_lo"],
        "rcrlb_snr20_m64_ci_hi": b64["rcrlb_snr20"]["ci95_hi"],
        "rcrlb_snr20_m32_ci_lo": b32["rcrlb_snr20"]["ci95_lo"],
        "rcrlb_snr20_m32_ci_hi": b32["rcrlb_snr20"]["ci95_hi"],
        "rcrlb_snr20_m16_ci_lo": b16["rcrlb_snr20"]["ci95_lo"],
        "rcrlb_snr20_m16_ci_hi": b16["rcrlb_snr20"]["ci95_hi"],
        "wrmse_snr10_m64": m64["wrmse_snr10"],
        "wrmse_snr10_m32": m32["wrmse_snr10"],
        "wrmse_snr10_m16": m16["wrmse_snr10"],
        "wrmse_snr10_m64_ci_lo": b64["wrmse_snr10"]["ci95_lo"],
        "wrmse_snr10_m64_ci_hi": b64["wrmse_snr10"]["ci95_hi"],
        "wrmse_snr10_m32_ci_lo": b32["wrmse_snr10"]["ci95_lo"],
        "wrmse_snr10_m32_ci_hi": b32["wrmse_snr10"]["ci95_hi"],
        "wrmse_snr10_m16_ci_lo": b16["wrmse_snr10"]["ci95_lo"],
        "wrmse_snr10_m16_ci_hi": b16["wrmse_snr10"]["ci95_hi"],
        "wrmse_snr20_m64": m64["wrmse_snr20"],
        "wrmse_snr20_m32": m32["wrmse_snr20"],
        "wrmse_snr20_m16": m16["wrmse_snr20"],
        "wrmse_snr20_m64_ci_lo": b64["wrmse_snr20"]["ci95_lo"],
        "wrmse_snr20_m64_ci_hi": b64["wrmse_snr20"]["ci95_hi"],
        "wrmse_snr20_m32_ci_lo": b32["wrmse_snr20"]["ci95_lo"],
        "wrmse_snr20_m32_ci_hi": b32["wrmse_snr20"]["ci95_hi"],
        "wrmse_snr20_m16_ci_lo": b16["wrmse_snr20"]["ci95_lo"],
        "wrmse_snr20_m16_ci_hi": b16["wrmse_snr20"]["ci95_hi"],
        # Paired montage contrast deltas and exact p-values (64 vs 32, 32 vs 16, 64 vs 16)
        "delta_erank_64_32": c64_32["effective_rank"]["mean_diff"],
        "delta_erank_32_16": c32_16["effective_rank"]["mean_diff"],
        "delta_erank_64_16": c64_16["effective_rank"]["mean_diff"],
        "delta_erank_64_16_ci_lo": c64_16["effective_rank"]["ci95_lo"],
        "delta_erank_64_16_ci_hi": c64_16["effective_rank"]["ci95_hi"],
        "delta_leak10_16_64": -c64_16["leak_snr10"]["mean_diff"],
        "delta_leak10_16_64_ci_lo": -c64_16["leak_snr10"]["ci95_hi"],
        "delta_leak10_16_64_ci_hi": -c64_16["leak_snr10"]["ci95_lo"],
        "delta_rcrlb20_16_64": -c64_16["rcrlb_snr20"]["mean_diff"],
        "delta_rcrlb20_16_64_ci_lo": -c64_16["rcrlb_snr20"]["ci95_hi"],
        "delta_rcrlb20_16_64_ci_hi": -c64_16["rcrlb_snr20"]["ci95_lo"],
        "delta_wrmse10_16_64": -c64_16["wrmse_snr10"]["mean_diff"],
        "delta_wrmse10_16_64_ci_lo": -c64_16["wrmse_snr10"]["ci95_hi"],
        "delta_wrmse10_16_64_ci_hi": -c64_16["wrmse_snr10"]["ci95_lo"],
        "exact_p_paired": c64_16["effective_rank"]["wilcoxon_p_exact"],
        "exact_p_perm": c64_16["effective_rank"]["perm_p_exact"],
        "exact_p_gamma_64_32": c64_32["fitted_gamma"]["wilcoxon_p_exact"],
        "synthetic_collapse_snr20": m64["synthetic_collapse_at_gamma_snr20"],
        "synthetic_collapse_snr10": m64["synthetic_collapse_at_gamma_snr10"],
        "synthetic_erank_gamma06": float(cp2["headline"]["erank_gamma06"]),
        "synthetic_erank_gamma72": float(cp2["headline"]["erank_gamma72"]),
    }
    # Headline values are rounded to their manuscript display precision so numbers.tex traces them exactly.
    digits = {
        "gamma_": 3,
        "erank_": 2,
        "nerank_": 3,
        "log10cond_": 2,
        "log10fcond12_": 2,
        "overlap_": 3,
        "leak_snr10": 4,
        "leak_snr20": 5,
        "leak_snr35": 6,
        "rcrlb_": 4,
        "wrmse_": 4,
        "delta_erank_": 2,
        "delta_leak10_": 4,
        "delta_rcrlb20_": 4,
        "delta_wrmse10_": 4,
        "exact_p_": 5,
        "synthetic_collapse": 3,
    }
    for key, val in list(headline.items()):
        for prefix, nd in digits.items():
            if key.startswith(prefix) and isinstance(val, float):
                headline[key] = round(val, nd)
                break
    return {
        "montage_summary": montage_summary,
        "bootstrap_summary": bootstrap_summary,
        "spectra_ci95": spectra_ci95,
        "paired_tests": paired_tests,
        "normalized_spectra": spectra,
        "per_run": per_run,
        "per_epoch": per_epoch_list,
        "headline": headline,
    }
