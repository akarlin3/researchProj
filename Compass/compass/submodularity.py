"""Formal submodularity, total curvature bounds, and exhaustive K-subset tightness benchmark for Rician D-optimal IVIM OED."""
from __future__ import annotations

import itertools
import math
from typing import Any
import numpy as np

from compass.designer import pilot_schedule_for_budget, rician_fisher_attenuation
from compass.forward import PARAM_SCALE, ivim_jacobian, ivim_signal

SUBMOD_SEED = 42
SUBMOD_N_BOOT = 2000
NEMHAUSER_WOLSEY_FLOOR = 1.0 - math.exp(-1.0)
TISSUE_ORDER: tuple[str, ...] = ("liver", "pancreas", "kidney", "tumor")


def rician_fisher_vectors(
    b_values: np.ndarray,
    theta: np.ndarray,
    sigma: float,
    rician_aware: bool = True,
) -> np.ndarray:
    """Return scaled Rician Fisher vectors u_i in R^4 so that F_R(b_i; theta) = u_i u_i^T."""
    b = np.asarray(b_values, dtype=np.float64)
    jac_s = ivim_jacobian(b, theta) * PARAM_SCALE[None, :]
    inv_sigma = 1.0 / max(float(sigma), 1e-8)
    if rician_aware:
        eff = rician_fisher_attenuation(ivim_signal(b, theta), sigma)
        return jac_s * (np.sqrt(eff) * inv_sigma)[:, None]
    return jac_s * inv_sigma


def _det4_batch(mats: np.ndarray) -> np.ndarray:
    """Exact vectorized 4x4 determinant for array of shape (N, 4, 4)."""
    a00, a01, a02, a03 = mats[:, 0, 0], mats[:, 0, 1], mats[:, 0, 2], mats[:, 0, 3]
    a10, a11, a12, a13 = mats[:, 1, 0], mats[:, 1, 1], mats[:, 1, 2], mats[:, 1, 3]
    a20, a21, a22, a23 = mats[:, 2, 0], mats[:, 2, 1], mats[:, 2, 2], mats[:, 2, 3]
    a30, a31, a32, a33 = mats[:, 3, 0], mats[:, 3, 1], mats[:, 3, 2], mats[:, 3, 3]

    m01 = a20 * a31 - a21 * a30
    m02 = a20 * a32 - a22 * a30
    m03 = a20 * a33 - a23 * a30
    m12 = a21 * a32 - a22 * a31
    m13 = a21 * a33 - a23 * a31
    m23 = a22 * a33 - a23 * a32

    return (
        a00 * (a11 * m23 - a12 * m13 + a13 * m12)
        - a01 * (a10 * m23 - a12 * m03 + a13 * m02)
        + a02 * (a10 * m13 - a11 * m03 + a13 * m01)
        - a03 * (a10 * m12 - a11 * m02 + a12 * m01)
    )


def d_optimality_objective(
    u_pool: np.ndarray,
    subset_indices: list[int] | tuple[int, ...] | np.ndarray,
    base_matrix: np.ndarray,
) -> float:
    """Evaluate normalized regularized log-det f(S) = log det(I_0 + sum_{i in S} u_i u_i^T) - log det(I_0)."""
    base = np.asarray(base_matrix, dtype=np.float64)
    _, ld0 = np.linalg.slogdet(base)
    idx = np.asarray(subset_indices, dtype=np.int64)
    if idx.size == 0:
        return 0.0
    u_sel = u_pool[idx]
    mat = base + u_sel.T @ u_sel
    _, ld = np.linalg.slogdet(mat)
    return float(ld - ld0)


def bayesian_d_optimality_objective(
    u_pools: np.ndarray,
    weights: np.ndarray,
    subset_indices: list[int] | tuple[int, ...] | np.ndarray,
    base_matrices: np.ndarray,
) -> float:
    """Evaluate prior-averaged Bayesian log-det f_pi(S) = sum_p pi_p f_{theta_p}(S)."""
    w = np.asarray(weights, dtype=np.float64)
    total = 0.0
    for p in range(w.size):
        total += float(w[p]) * d_optimality_objective(u_pools[p], subset_indices, base_matrices[p])
    return float(total)


def curvature_lower_bound(curvature: float, budget_k: int | None = None) -> float:
    """Return Conforti-Cornuejols curvature-tightened greedy approximation bound."""
    c = float(curvature)
    if c <= 1e-12:
        return 1.0
    if budget_k is None:
        return float((1.0 - math.exp(-c)) / c)
    k = int(budget_k)
    return float((1.0 - (1.0 - c / k) ** k) / c)


def compute_total_curvature(
    u_pool: np.ndarray,
    base_matrix: np.ndarray,
) -> dict[str, float]:
    """Compute exact total curvature c, Conforti-Cornuejols bound, and spectral curvature upper bound."""
    u = np.asarray(u_pool, dtype=np.float64)
    base = np.asarray(base_matrix, dtype=np.float64)
    f_mats = np.einsum("mi,mj->mij", u, u)
    m_all = base + np.sum(f_mats, axis=0)

    min_ratio = float("inf")
    for e in range(u.shape[0]):
        d_empty = float(np.log1p(float(u[e] @ np.linalg.solve(base, u[e]))))
        if d_empty <= 1e-15:
            continue
        m_wo = m_all - f_mats[e]
        d_full = float(np.log1p(float(u[e] @ np.linalg.solve(m_wo, u[e]))))
        min_ratio = min(min_ratio, d_full / d_empty)

    c_exact = 0.0 if not math.isfinite(min_ratio) else float(np.clip(1.0 - min_ratio, 0.0, 1.0))
    lam_min_base = float(np.linalg.eigvalsh(base)[0])
    lam_max_all = float(np.linalg.eigvalsh(m_all)[-1])
    c_spec = float(np.clip(1.0 - lam_min_base / max(lam_max_all, 1e-15), 0.0, 1.0))

    return {
        "total_curvature": c_exact,
        "cc_bound": curvature_lower_bound(c_exact),
        "spectral_curvature_bound": c_spec,
        "spectral_cc_bound": curvature_lower_bound(c_spec),
        "lambda_min_base": lam_min_base,
        "lambda_max_full": lam_max_all,
    }


def compute_bayesian_total_curvature(
    u_pools: np.ndarray,
    weights: np.ndarray,
    base_matrices: np.ndarray,
) -> dict[str, float]:
    """Compute exact total curvature c of Bayesian expected log-det f_pi(S) = sum_p pi_p f_p(S)."""
    w = np.asarray(weights, dtype=np.float64)
    p_count, m_count, _ = u_pools.shape
    f_all_list = []
    f_mats_list = []
    for p in range(p_count):
        fm = np.einsum("mi,mj->mij", u_pools[p], u_pools[p])
        f_mats_list.append(fm)
        f_all_list.append(base_matrices[p] + np.sum(fm, axis=0))

    min_ratio = float("inf")
    for e in range(m_count):
        d_empty = 0.0
        d_full = 0.0
        for p in range(p_count):
            ue = u_pools[p, e]
            d_empty += float(w[p]) * float(np.log1p(float(ue @ np.linalg.solve(base_matrices[p], ue))))
            m_wo = f_all_list[p] - f_mats_list[p][e]
            d_full += float(w[p]) * float(np.log1p(float(ue @ np.linalg.solve(m_wo, ue))))
        if d_empty <= 1e-15:
            continue
        min_ratio = min(min_ratio, d_full / d_empty)

    c_exact = 0.0 if not math.isfinite(min_ratio) else float(np.clip(1.0 - min_ratio, 0.0, 1.0))
    indiv_specs = [
        1.0 - float(np.linalg.eigvalsh(base_matrices[p])[0]) / max(float(np.linalg.eigvalsh(f_all_list[p])[-1]), 1e-15)
        for p in range(p_count)
    ]
    c_spec = float(np.clip(max(indiv_specs), 0.0, 1.0))
    return {
        "total_curvature": c_exact,
        "cc_bound": curvature_lower_bound(c_exact),
        "spectral_curvature_bound": c_spec,
        "spectral_cc_bound": curvature_lower_bound(c_spec),
    }


def greedy_d_optimal_subset(
    u_pool: np.ndarray,
    budget_k: int,
    base_matrix: np.ndarray,
    record_steps: tuple[int, ...] | None = None,
) -> tuple[list[int], float, dict[int, float]]:
    """Greedy subset maximization of f(S) using rank-1 Matrix Determinant Lemma & Sherman-Morrison updates."""
    u = np.asarray(u_pool, dtype=np.float64)
    m = u.shape[0]
    if budget_k < 1 or budget_k > m:
        raise ValueError(f"budget_k must be in [1, {m}], got {budget_k}")

    m_inv = np.linalg.inv(np.asarray(base_matrix, dtype=np.float64))
    avail = list(range(m))
    selected: list[int] = []
    val = 0.0
    rec_set = set(record_steps) if record_steps is not None else {budget_k}
    history: dict[int, float] = {}

    for step in range(1, budget_k + 1):
        u_av = u[avail]
        quad = np.einsum("mi,ij,mj->m", u_av, m_inv, u_av)
        best_local = int(np.argmax(quad))
        e = avail.pop(best_local)
        selected.append(e)
        val += float(np.log1p(max(float(quad[best_local]), 0.0)))
        v = m_inv @ u[e]
        m_inv = m_inv - np.outer(v, v) / (1.0 + float(u[e] @ v))
        if step in rec_set:
            history[step] = val

    return selected, val, history


def greedy_bayesian_d_optimal_subset(
    u_pools: np.ndarray,
    weights: np.ndarray,
    budget_k: int,
    base_matrices: np.ndarray,
    record_steps: tuple[int, ...] | None = None,
) -> tuple[list[int], float, dict[int, float]]:
    """Greedy subset maximization of Bayesian prior-averaged f_pi(S) = sum_p pi_p f_p(S)."""
    w = np.asarray(weights, dtype=np.float64)
    p_count, m, _ = u_pools.shape
    m_invs = np.linalg.inv(base_matrices)
    avail = list(range(m))
    selected: list[int] = []
    val = 0.0
    rec_set = set(record_steps) if record_steps is not None else {budget_k}
    history: dict[int, float] = {}

    for step in range(1, budget_k + 1):
        u_av = u_pools[:, avail, :]  # (P, |avail|, 4)
        quad = np.einsum("pmi,pij,pmj->pm", u_av, m_invs, u_av)
        gains = w @ np.log1p(np.maximum(quad, 0.0))
        best_local = int(np.argmax(gains))
        e = avail.pop(best_local)
        selected.append(e)
        val += float(gains[best_local])
        for p in range(p_count):
            ue = u_pools[p, e]
            v = m_invs[p] @ ue
            m_invs[p] = m_invs[p] - np.outer(v, v) / (1.0 + float(ue @ v))
        if step in rec_set:
            history[step] = val

    return selected, val, history


def exhaustive_d_optimal_subset(
    u_pool: np.ndarray,
    budget_k: int,
    base_matrix: np.ndarray,
    combos: np.ndarray | None = None,
) -> tuple[list[int], float]:
    """Exact brute-force optimal K-subset S* maximizing f(S) over all C(M, K) subsets."""
    u = np.asarray(u_pool, dtype=np.float64)
    base = np.asarray(base_matrix, dtype=np.float64)
    m, d = u.shape
    if combos is None:
        combos = np.array(list(itertools.combinations(range(m), budget_k)), dtype=np.int64)

    f_mats = np.einsum("mi,mj->mij", u, u)
    _, ld0 = np.linalg.slogdet(base)

    # Flatten 4x4 symmetric matrices to 10 unique entries or sum directly in vectorized chunks
    best_val = -float("inf")
    best_idx = 0
    chunk = 8192
    for start in range(0, combos.shape[0], chunk):
        c = combos[start : start + chunk]
        mats = np.sum(f_mats[c], axis=1) + base[None, :, :]
        if d == 4:
            dets = _det4_batch(mats)
            vals = np.log(np.maximum(dets, 1e-300)) - ld0
        else:
            _, lds = np.linalg.slogdet(mats)
            vals = lds - ld0
        local_idx = int(np.argmax(vals))
        if float(vals[local_idx]) > best_val:
            best_val = float(vals[local_idx])
            best_idx = start + local_idx

    return combos[best_idx].tolist(), best_val


def exhaustive_bayesian_d_optimal_subset(
    u_pools: np.ndarray,
    weights: np.ndarray,
    budget_k: int,
    base_matrices: np.ndarray,
    combos: np.ndarray | None = None,
) -> tuple[list[int], float]:
    """Exact brute-force optimal K-subset S* maximizing Bayesian prior-averaged f_pi(S)."""
    w = np.asarray(weights, dtype=np.float64)
    p_count, m, d = u_pools.shape
    if combos is None:
        combos = np.array(list(itertools.combinations(range(m), budget_k)), dtype=np.int64)

    f_mats_p = [np.einsum("mi,mj->mij", u_pools[p], u_pools[p]) for p in range(p_count)]
    ld0_p = [float(np.linalg.slogdet(base_matrices[p])[1]) for p in range(p_count)]

    best_val = -float("inf")
    best_idx = 0
    chunk = 4096
    for start in range(0, combos.shape[0], chunk):
        c = combos[start : start + chunk]
        vals = np.zeros(c.shape[0], dtype=np.float64)
        for p in range(p_count):
            mats = np.sum(f_mats_p[p][c], axis=1) + base_matrices[p][None, :, :]
            if d == 4:
                dets = _det4_batch(mats)
                vals += float(w[p]) * (np.log(np.maximum(dets, 1e-300)) - ld0_p[p])
            else:
                _, lds = np.linalg.slogdet(mats)
                vals += float(w[p]) * (lds - ld0_p[p])
        local_idx = int(np.argmax(vals))
        if float(vals[local_idx]) > best_val:
            best_val = float(vals[local_idx])
            best_idx = start + local_idx

    return combos[best_idx].tolist(), best_val


def verify_submodularity_inequality(
    u_pool: np.ndarray,
    base_matrix: np.ndarray,
    n_trials: int = 200,
    seed: int = SUBMOD_SEED,
) -> dict[str, float]:
    """Empirically verify Delta_f(e | A) >= Delta_f(e | B) for random A subset B and e not in B."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    m = u_pool.shape[0]
    max_violation = 0.0
    min_gap = float("inf")
    for _ in range(n_trials):
        perm = rng.permutation(m)
        e = int(perm[0])
        rest = perm[1:]
        size_a = int(rng.integers(0, m - 2))
        size_b = int(rng.integers(size_a, m - 1))
        a_set = rest[:size_a].tolist()
        b_set = rest[:size_b].tolist()

        gain_a = d_optimality_objective(u_pool, a_set + [e], base_matrix) - d_optimality_objective(
            u_pool, a_set, base_matrix
        )
        gain_b = d_optimality_objective(u_pool, b_set + [e], base_matrix) - d_optimality_objective(
            u_pool, b_set, base_matrix
        )
        gap = gain_a - gain_b
        min_gap = min(min_gap, gap)
        if gap < 0.0:
            max_violation = max(max_violation, -gap)

    return {
        "n_trials": float(n_trials),
        "min_diminishing_gap": float(min_gap),
        "max_violation": float(max_violation),
    }


def _bootstrap_mean_ci(
    vals: np.ndarray,
    n_boot: int = SUBMOD_N_BOOT,
    seed: int = SUBMOD_SEED,
) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    point = float(np.mean(arr))
    boot = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": round(point, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def run_submodularity_tightness_benchmark(
    protocols: dict[str, Any],
    seed: int = SUBMOD_SEED,
    n_per_tissue: int = 12,
    snr_grid: tuple[int, ...] = (15, 25, 40, 80),
    k_grid: tuple[int, ...] = (4, 6, 8),
    n_boot: int = SUBMOD_N_BOOT,
    prior_ridge: float = 1e-4,
) -> dict[str, Any]:
    """Compare greedy Rician D-optimal subset selection against exact brute-force optimal K-subsets.

    Evaluates:
      1. Cold-start regime (I_0 = prior_ridge * I_4) across K in {4, 6, 8} and SNR in {15, 25, 40, 80}.
      2. Pilot-anchored Stage-2 regime (I_0 = prior_ridge * I_4 + I_Ric(b_pilot; theta), with
         b_pilot = {0, 25, 120, 600} s/mm^2) across K in {4, 6, 8} and SNR in {15, 25, 40, 80}.
      3. Multi-tissue Bayesian prior-averaged objective f_pi(S) = (1/4) sum_t f_{theta_t}(S).
      4. Rician vs. Gaussian-naive spectral curvature comparison at SNR = 15.
    """
    cand_grid = np.asarray(protocols["schedules"]["osipi_clinical_16b"], dtype=np.float64)
    m_size = int(cand_grid.size)
    pilot_b = pilot_schedule_for_budget(8)
    max_k = max(k_grid)

    combos_by_k: dict[int, np.ndarray] = {
        int(k): np.array(list(itertools.combinations(range(m_size), int(k))), dtype=np.int64)
        for k in k_grid
    }
    subset_counts = {f"k_{int(k):02d}": int(combos_by_k[int(k)].shape[0]) for k in k_grid}

    # Deterministic balanced multi-tissue parameter cohort drawn with PCG64(seed)
    rng = np.random.default_rng(np.random.PCG64(seed))
    priors = protocols["tissue_priors"]
    thetas_list = []
    for tname in TISSUE_ORDER:
        p = priors[tname]
        for _ in range(n_per_tissue):
            thetas_list.append(
                [
                    1.0,
                    float(rng.uniform(p["f_range"][0], p["f_range"][1])),
                    float(rng.uniform(p["d_range"][0], p["d_range"][1])),
                    float(rng.uniform(p["d_star_range"][0], p["d_star_range"][1])),
                ]
            )
    thetas = np.asarray(thetas_list, dtype=np.float64)
    n_draws = int(thetas.shape[0])
    eye4 = float(prior_ridge) * np.eye(4, dtype=np.float64)

    regimes: dict[str, dict[str, Any]] = {"cold_start": {}, "pilot_anchored": {}}
    total_bound_violations = 0

    for regime_name in ("cold_start", "pilot_anchored"):
        for snr in snr_grid:
            s_key = f"snr_{int(snr)}"
            curvs = np.empty(n_draws, dtype=np.float64)
            cc_bounds = np.empty(n_draws, dtype=np.float64)
            spec_curvs = np.empty(n_draws, dtype=np.float64)
            ratios_by_k: dict[int, np.ndarray] = {int(k): np.empty(n_draws, dtype=np.float64) for k in k_grid}
            finite_k_bounds: dict[int, np.ndarray] = {int(k): np.empty(n_draws, dtype=np.float64) for k in k_grid}

            for i in range(n_draws):
                th = thetas[i]
                sigma = float(th[0]) / float(snr)
                u_c = rician_fisher_vectors(cand_grid, th, sigma, rician_aware=True)
                if regime_name == "pilot_anchored":
                    u_p = rician_fisher_vectors(pilot_b, th, sigma, rician_aware=True)
                    base_mat = eye4 + u_p.T @ u_p
                else:
                    base_mat = eye4

                c_info = compute_total_curvature(u_c, base_mat)
                curvs[i] = c_info["total_curvature"]
                cc_bounds[i] = c_info["cc_bound"]
                spec_curvs[i] = c_info["spectral_curvature_bound"]

                _, _, g_hist = greedy_d_optimal_subset(u_c, max_k, base_mat, record_steps=k_grid)
                for k in k_grid:
                    _, v_opt = exhaustive_d_optimal_subset(u_c, int(k), base_mat, combos=combos_by_k[int(k)])
                    ratio = g_hist[int(k)] / max(v_opt, 1e-15)
                    ratios_by_k[int(k)][i] = ratio
                    fk_b = curvature_lower_bound(curvs[i], budget_k=int(k))
                    finite_k_bounds[int(k)][i] = fk_b
                    if ratio + 1e-9 < cc_bounds[i] or cc_bounds[i] + 1e-9 < NEMHAUSER_WOLSEY_FLOOR:
                        total_bound_violations += 1

            r_off = 100 if regime_name == "cold_start" else 500
            entry: dict[str, Any] = {
                "curvature": _bootstrap_mean_ci(curvs, n_boot=n_boot, seed=seed + r_off + int(snr)),
                "cc_bound": _bootstrap_mean_ci(cc_bounds, n_boot=n_boot, seed=seed + r_off + int(snr) + 1),
                "spectral_curvature_bound": _bootstrap_mean_ci(
                    spec_curvs, n_boot=n_boot, seed=seed + r_off + int(snr) + 2
                ),
                "by_k": {},
            }
            for k in k_grid:
                k_key = f"k_{int(k):02d}"
                r_arr = ratios_by_k[int(k)]
                stat = _bootstrap_mean_ci(r_arr, n_boot=n_boot, seed=seed + r_off + int(snr) * 10 + int(k))
                stat["exact_match_rate"] = round(float(np.mean(r_arr >= 1.0 - 1e-6)), 6)
                stat["finite_k_cc_bound_mean"] = round(float(np.mean(finite_k_bounds[int(k)])), 6)
                entry["by_k"][k_key] = stat

            regimes[regime_name][s_key] = entry

    # Multi-tissue Bayesian prior-averaged expected log-det f_pi(S) across the 4 organ midpoints
    rep_thetas = np.array(
        [
            [
                1.0,
                0.5 * (priors[t]["f_range"][0] + priors[t]["f_range"][1]),
                0.5 * (priors[t]["d_range"][0] + priors[t]["d_range"][1]),
                0.5 * (priors[t]["d_star_range"][0] + priors[t]["d_star_range"][1]),
            ]
            for t in TISSUE_ORDER
        ],
        dtype=np.float64,
    )
    pi_weights = np.full(rep_thetas.shape[0], 1.0 / rep_thetas.shape[0], dtype=np.float64)
    bayesian_multitissue: dict[str, dict[str, Any]] = {}
    for regime_name in ("cold_start", "pilot_anchored"):
        bayesian_multitissue[regime_name] = {}
        for snr in (15, 40):
            if snr not in snr_grid:
                continue
            s_key = f"snr_{int(snr)}"
            sigma = 1.0 / float(snr)
            u_pools = np.stack(
                [rician_fisher_vectors(cand_grid, th, sigma, rician_aware=True) for th in rep_thetas], axis=0
            )
            if regime_name == "pilot_anchored":
                base_mats = np.stack(
                    [
                        eye4
                        + rician_fisher_vectors(pilot_b, th, sigma, rician_aware=True).T
                        @ rician_fisher_vectors(pilot_b, th, sigma, rician_aware=True)
                        for th in rep_thetas
                    ],
                    axis=0,
                )
            else:
                base_mats = np.broadcast_to(eye4[None, :, :], (rep_thetas.shape[0], 4, 4)).copy()

            c_b = compute_bayesian_total_curvature(u_pools, pi_weights, base_mats)
            _, _, g_hist = greedy_bayesian_d_optimal_subset(
                u_pools, pi_weights, max_k, base_mats, record_steps=k_grid
            )
            by_k_b: dict[str, dict[str, float]] = {}
            for k in k_grid:
                _, v_opt = exhaustive_bayesian_d_optimal_subset(
                    u_pools, pi_weights, int(k), base_mats, combos=combos_by_k[int(k)]
                )
                ratio = g_hist[int(k)] / max(v_opt, 1e-15)
                by_k_b[f"k_{int(k):02d}"] = {
                    "greedy_value": round(float(g_hist[int(k)]), 6),
                    "optimal_value": round(float(v_opt), 6),
                    "approx_ratio": round(float(ratio), 6),
                    "finite_k_cc_bound": round(curvature_lower_bound(c_b["total_curvature"], int(k)), 6),
                }
            bayesian_multitissue[regime_name][s_key] = {
                "total_curvature": round(c_b["total_curvature"], 6),
                "cc_bound": round(c_b["cc_bound"], 6),
                "spectral_curvature_bound": round(c_b["spectral_curvature_bound"], 6),
                "by_k": by_k_b,
            }

    # Rician vs Gaussian-naive spectral curvature check at lowest SNR
    low_snr = int(min(snr_grid))
    ric_lmax, gau_lmax = [], []
    for th in thetas:
        sigma = float(th[0]) / float(low_snr)
        u_r = rician_fisher_vectors(cand_grid, th, sigma, rician_aware=True)
        u_g = rician_fisher_vectors(cand_grid, th, sigma, rician_aware=False)
        ric_lmax.append(float(np.linalg.eigvalsh(eye4 + u_r.T @ u_r)[-1]))
        gau_lmax.append(float(np.linalg.eigvalsh(eye4 + u_g.T @ u_g)[-1]))
    ric_le_gau_all = bool(all(r <= g + 1e-9 for r, g in zip(ric_lmax, gau_lmax)))

    # Pooled summary across all SNRs & draws for headline reporting
    headline: dict[str, Any] = {
        "nemhauser_wolsey_floor": round(NEMHAUSER_WOLSEY_FLOOR, 6),
        "n_candidate_grid": m_size,
        "n_draws": n_draws,
        "total_bound_violations": int(total_bound_violations),
        "rician_lmax_le_gaussian_all": ric_le_gau_all,
    }
    for regime_name in ("cold_start", "pilot_anchored"):
        prefix = "cold" if regime_name == "cold_start" else "pilot"
        all_c = [regimes[regime_name][f"snr_{int(s)}"]["curvature"]["mean"] for s in snr_grid]
        all_cc = [regimes[regime_name][f"snr_{int(s)}"]["cc_bound"]["mean"] for s in snr_grid]
        headline[f"{prefix}_curvature_mean_across_snr"] = round(float(np.mean(all_c)), 6)
        headline[f"{prefix}_cc_bound_mean_across_snr"] = round(float(np.mean(all_cc)), 6)
        for k in k_grid:
            k_key = f"k_{int(k):02d}"
            means_k = [regimes[regime_name][f"snr_{int(s)}"]["by_k"][k_key]["mean"] for s in snr_grid]
            mins_k = [regimes[regime_name][f"snr_{int(s)}"]["by_k"][k_key]["min"] for s in snr_grid]
            headline[f"{prefix}_{k_key}_ratio_mean"] = round(float(np.mean(means_k)), 6)
            headline[f"{prefix}_{k_key}_ratio_min"] = round(float(np.min(mins_k)), 6)

    return {
        "seed": int(seed),
        "rng": "PCG64",
        "bootstrap_resamples": int(n_boot),
        "prior_ridge": float(prior_ridge),
        "candidate_grid_name": "osipi_clinical_16b",
        "candidate_grid_size": m_size,
        "candidate_bvalues": [round(float(x), 1) for x in cand_grid],
        "pilot_bvalues": [round(float(x), 1) for x in pilot_b],
        "n_per_tissue": int(n_per_tissue),
        "n_draws": n_draws,
        "snr_grid": [int(s) for s in snr_grid],
        "k_grid": [int(k) for k in k_grid],
        "exhaustive_subset_counts": subset_counts,
        "nemhauser_wolsey_floor": round(NEMHAUSER_WOLSEY_FLOOR, 6),
        "regimes": regimes,
        "bayesian_multitissue": bayesian_multitissue,
        "headline": headline,
    }
