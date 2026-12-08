"""CP2b empirical validation: Quench Cahn-Hilliard + Kadanoff coarse-graining vs NIST PFHub BM1 community curves."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from .cahn_hilliard import block_average, characteristic_length, free_energy, simulate

T_EVAL = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0])
BLOCKS = (2, 4, 8)
MIN_CODES = 5
SCORE_WINDOW = (10.0, 10000.0)
COARSENING_WINDOW = (50.0, 10000.0)
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42
LSW_EXPONENT = 1.0 / 3.0
ALLEN_CAHN_EXPONENT = 0.5


def _make_pcg64_rng(seed: int = BOOTSTRAP_SEED) -> np.random.Generator:
    rng = np.random.default_rng(np.random.PCG64(int(seed)))
    if not isinstance(rng.bit_generator, np.random.PCG64):
        raise RuntimeError("Expected PCG64 bit generator.")
    return rng


def _interp_loglog_time(times: list[float], values: list[float], t: float) -> float | None:
    tt, vv = np.asarray(times, float), np.asarray(values, float)
    ok = tt > 0
    tt, vv = tt[ok], vv[ok]
    if tt.size < 2 or t < tt[0] or t > tt[-1]:
        return None
    return float(np.interp(np.log(t), np.log(tt), vv))


def _deduplicate_uploads(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, uniq = set(), []
    for tr in traces:
        key = (tuple(np.round(tr["time"], 9)), tuple(np.round(tr["free_energy"], 9)))
        if key not in seen:
            seen.add(key)
            uniq.append(tr)
    return uniq


def community_consensus(traces: list[dict[str, Any]], t_eval: np.ndarray = T_EVAL) -> dict[str, Any]:
    """Median / IQR / envelope of the distinct community uploads that cover each output time."""
    uniq = _deduplicate_uploads(traces)
    rows = []
    for t in t_eval:
        vals = [v for tr in uniq if (v := _interp_loglog_time(tr["time"], tr["free_energy"], float(t))) is not None]
        if len(vals) >= MIN_CODES:
            q = np.percentile(vals, [0, 25, 50, 75, 100])
            rows.append({"t": float(t), "n_codes": len(vals), "min": float(q[0]), "q25": float(q[1]),
                         "median": float(q[2]), "q75": float(q[3]), "max": float(q[4])})
    return {"n_unique_uploads": len(uniq), "rows": rows}


def _score(run_f: dict[float, float], cons: dict[str, Any]) -> dict[str, float]:
    rel, in_iqr, in_env = [], [], []
    for row in cons["rows"]:
        t = row["t"]
        if not (SCORE_WINDOW[0] <= t <= SCORE_WINDOW[1]) or t not in run_f:
            continue
        f = run_f[t]
        rel.append(abs(f - row["median"]) / row["median"])
        in_iqr.append(row["q25"] <= f <= row["q75"])
        in_env.append(row["min"] <= f <= row["max"])
    return {"mean_abs_rel_err": float(np.mean(rel)), "max_abs_rel_err": float(np.max(rel)),
            "frac_in_iqr": float(np.mean(in_iqr)), "frac_in_envelope": float(np.mean(in_env)),
            "n_scored_times": len(rel)}


def _growth_exponent(times: np.ndarray, lengths: np.ndarray, lo: float = 100.0, hi: float = 10000.0) -> float:
    m = (times >= lo) & (times <= hi)
    return float(np.polyfit(np.log(times[m]), np.log(lengths[m]), 1)[0])


def _ols_slope_matrix(x: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
    """Vectorized OLS slope across rows of y_mat against 1D covariate x."""
    xc = x - np.mean(x)
    denom = float(np.sum(xc**2))
    yc = y_mat - np.mean(y_mat, axis=1, keepdims=True)
    return np.sum(yc * xc[None, :], axis=1) / denom


def _bootstrap_community_inference(
    uniq_traces: list[dict[str, Any]],
    cons: dict[str, Any],
    f_fine: dict[float, float],
    f_coarse: dict[float, float],
    our_late_slope: float,
    our_late_se: float,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_B,
) -> dict[str, Any]:
    """Cluster bootstrap (B=2000, PCG64) across distinct community uploads for medians, MARE, and slopes."""
    rows = cons["rows"]
    t_rows = np.array([r["t"] for r in rows], dtype=float)
    n_uniq = len(uniq_traces)
    n_times = len(rows)

    upload_mat = np.full((n_uniq, n_times), np.nan, dtype=float)
    for i, tr in enumerate(uniq_traces):
        for j, t in enumerate(t_rows):
            val = _interp_loglog_time(tr["time"], tr["free_energy"], float(t))
            if val is not None:
                upload_mat[i, j] = val

    # Cluster-resample community uploads with replacement so cross-time structure per code is preserved
    draw_idx = rng.integers(0, n_uniq, size=(n_boot, n_uniq))
    boot_medians = np.empty((n_boot, n_times), dtype=float)
    for j in range(n_times):
        col = upload_mat[:, j]
        sampled = col[draw_idx]
        valid_counts = np.sum(np.isfinite(sampled), axis=1)
        meds = np.full(n_boot, rows[j]["median"], dtype=float)
        ok = valid_counts > 0
        if np.any(ok):
            meds[ok] = np.nanmedian(sampled[ok], axis=1)
        boot_medians[:, j] = meds
        lo, hi = np.percentile(meds, [2.5, 97.5])
        rows[j]["median_ci95_lo"] = float(lo)
        rows[j]["median_ci95_hi"] = float(hi)

    score_mask = (t_rows >= SCORE_WINDOW[0]) & (t_rows <= SCORE_WINDOW[1])
    fine_vec = np.array([f_fine[float(t)] for t in t_rows[score_mask]], dtype=float)
    coarse_vec = np.array([f_coarse[float(t)] for t in t_rows[score_mask]], dtype=float)
    med_boot_score = boot_medians[:, score_mask]

    boot_fine_signed = np.mean((fine_vec[None, :] - med_boot_score) / med_boot_score, axis=1)
    boot_fine_mare = np.mean(np.abs(fine_vec[None, :] - med_boot_score) / med_boot_score, axis=1)
    boot_coarse_mare = np.mean(np.abs(coarse_vec[None, :] - med_boot_score) / med_boot_score, axis=1)
    boot_mare_diff = boot_coarse_mare - boot_fine_mare

    late_mask = t_rows >= 1000.0
    log_t_late = np.log(t_rows[late_mask])
    boot_ref_slopes = _ols_slope_matrix(log_t_late, np.log(boot_medians[:, late_mask]))
    ref_slope_pt = float(np.polyfit(log_t_late, np.log([r["median"] for r in rows if r["t"] >= 1000.0]), 1)[0])
    ref_slope_se = float(np.std(boot_ref_slopes, ddof=1))

    # Wald tests on community late-time free-energy slope against -1/3 (LSW) and -1/2 (Allen-Cahn)
    z_ref_lsw = (ref_slope_pt - (-LSW_EXPONENT)) / max(ref_slope_se, 1e-12)
    p_ref_lsw = float(2.0 * stats.norm.sf(abs(z_ref_lsw)))
    z_ref_ac = (ref_slope_pt - (-ALLEN_CAHN_EXPONENT)) / max(ref_slope_se, 1e-12)
    p_ref_ac = float(2.0 * stats.norm.sf(abs(z_ref_ac)))

    # Wald & bootstrap test comparing our solver late-time decay slope against community consensus
    slope_diff = our_late_slope - ref_slope_pt
    slope_diff_se = float(np.sqrt(our_late_se**2 + ref_slope_se**2))
    z_slope_diff = slope_diff / max(slope_diff_se, 1e-12)
    p_slope_diff = float(2.0 * stats.norm.sf(abs(z_slope_diff)))
    boot_slope_diff = our_late_slope - boot_ref_slopes

    return {
        "n_bootstrap": int(n_boot),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
        "rng": "PCG64",
        "fine_mare_ci95": [float(v) for v in np.percentile(boot_fine_mare, [2.5, 97.5])],
        "coarse_mare_ci95": [float(v) for v in np.percentile(boot_coarse_mare, [2.5, 97.5])],
        "mare_diff_coarse_minus_fine": float(np.mean(np.abs(coarse_vec - np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]])) / np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]]))
                                             - np.mean(np.abs(fine_vec - np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]])) / np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]]))),
        "mare_diff_ci95": [float(v) for v in np.percentile(boot_mare_diff, [2.5, 97.5])],
        "fine_mean_signed_rel_err": float(np.mean((fine_vec - np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]])) / np.array([r["median"] for r in rows if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1]]))),
        "fine_mean_signed_rel_err_ci95": [float(v) for v in np.percentile(boot_fine_signed, [2.5, 97.5])],
        "late_logF_slope_consensus_se": ref_slope_se,
        "late_logF_slope_consensus_ci95": [float(v) for v in np.percentile(boot_ref_slopes, [2.5, 97.5])],
        "late_logF_consensus_vs_lsw_wald": {"target": -LSW_EXPONENT, "z_stat": float(z_ref_lsw), "p_value": p_ref_lsw},
        "late_logF_consensus_vs_ac_wald": {"target": -ALLEN_CAHN_EXPONENT, "z_stat": float(z_ref_ac), "p_value": p_ref_ac},
        "late_logF_ours_vs_consensus_wald": {
            "diff": float(slope_diff),
            "se": slope_diff_se,
            "z_stat": float(z_slope_diff),
            "p_value": p_slope_diff,
            "boot_diff_ci95": [float(v) for v in np.percentile(boot_slope_diff, [2.5, 97.5])],
        },
    }


def _scaling_and_residual_tests(
    times: np.ndarray,
    lengths: np.ndarray,
    f_fine: dict[float, float],
    f_coarse: dict[float, float],
    cons: dict[str, Any],
    cg: dict[str, dict[str, float]],
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_B,
) -> dict[str, Any]:
    """Formal scaling-exponent, residual-drift, and paired Wilcoxon closure tests."""
    # 1. Domain coarsening exponent alpha_L on [100, 10000] + wild bootstrap CI + tests vs LSW (1/3) & AC (1/2)
    m_l = (times >= 100.0) & (times <= 10000.0)
    log_t_l = np.log(times[m_l])
    log_len = np.log(lengths[m_l])
    reg_l = stats.linregress(log_t_l, log_len)
    y_hat_l = reg_l.intercept + reg_l.slope * log_t_l
    resid_l = log_len - y_hat_l
    rad_l = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, log_t_l.size))
    boot_alpha_l = _ols_slope_matrix(log_t_l, y_hat_l[None, :] + rad_l * resid_l[None, :])

    df_l = int(log_t_l.size - 2)
    t_lsw = float((reg_l.slope - LSW_EXPONENT) / reg_l.stderr)
    p_lsw = float(2.0 * stats.t.sf(abs(t_lsw), df=df_l))
    t_ac = float((reg_l.slope - ALLEN_CAHN_EXPONENT) / reg_l.stderr)
    p_ac = float(2.0 * stats.t.sf(abs(t_ac), df=df_l))

    # 2. Late-time free-energy decay exponent on [1000, 10000]
    m_f = (times >= 1000.0) & (times <= 10000.0)
    log_t_f = np.log(times[m_f])
    log_f = np.log(np.array([f_fine[float(t)] for t in times[m_f]], dtype=float))
    reg_f = stats.linregress(log_t_f, log_f)
    y_hat_f = reg_f.intercept + reg_f.slope * log_t_f
    resid_f = log_f - y_hat_f
    rad_f = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, log_t_f.size))
    boot_gamma_f = _ols_slope_matrix(log_t_f, y_hat_f[None, :] + rad_f * resid_f[None, :])
    df_f = int(log_t_f.size - 2)
    t_f_lsw = float((reg_f.slope - (-LSW_EXPONENT)) / reg_f.stderr)
    p_f_lsw = float(2.0 * stats.t.sf(abs(t_f_lsw), df=df_f))
    t_f_ac = float((reg_f.slope - (-ALLEN_CAHN_EXPONENT)) / reg_f.stderr)
    p_f_ac = float(2.0 * stats.t.sf(abs(t_f_ac), df=df_f))

    # 3. Solver vs community consensus signed residuals and log-time drift on SCORE_WINDOW
    scored_rows = [r for r in cons["rows"] if SCORE_WINDOW[0] <= r["t"] <= SCORE_WINDOW[1] and r["t"] in f_fine]
    t_sc = np.array([r["t"] for r in scored_rows], dtype=float)
    med_sc = np.array([r["median"] for r in scored_rows], dtype=float)
    fine_sc = np.array([f_fine[float(t)] for t in t_sc], dtype=float)
    coarse_sc = np.array([f_coarse[float(t)] for t in t_sc], dtype=float)

    signed_fine = (fine_sc - med_sc) / med_sc
    abs_fine = np.abs(signed_fine)
    abs_coarse = np.abs((coarse_sc - med_sc) / med_sc)

    w_signed = stats.wilcoxon(signed_fine, method="exact")
    w_fc = stats.wilcoxon(abs_coarse, abs_fine, method="exact")
    drift_reg = stats.linregress(np.log(t_sc), signed_fine)
    drift_df = int(t_sc.size - 2)
    drift_t = float(drift_reg.slope / drift_reg.stderr)
    drift_p = float(2.0 * stats.t.sf(abs(drift_t), df=drift_df))
    spear = stats.spearmanr(t_sc, signed_fine)

    # 4. Coarse-graining relative free-energy bias across post-spinodal coarsening window t in [50, 10000]
    cg_tests: dict[str, Any] = {}
    cg_vecs: dict[str, np.ndarray] = {}
    for b in BLOCKS:
        key = f"b{b}"
        vals = np.array(
            [v for t_str, v in sorted(cg[key].items(), key=lambda kv: float(kv[0]))
             if COARSENING_WINDOW[0] <= float(t_str) <= COARSENING_WINDOW[1]],
            dtype=float,
        )
        cg_vecs[key] = vals
        b_idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
        boot_means = np.mean(vals[b_idx], axis=1)
        w_res = stats.wilcoxon(vals, method="exact")
        cg_tests[key] = {
            "n_times": int(vals.size),
            "mean_rel_deficit": float(np.mean(vals)),
            "boot_ci95": [float(v) for v in np.percentile(boot_means, [2.5, 97.5])],
            "wilcoxon_stat": float(w_res.statistic),
            "wilcoxon_p": float(w_res.pvalue),
        }

    # Sign-reversal test: b=8 vs b=4 paired Wilcoxon + bootstrap CI on mean shift
    diff_b8_b4 = cg_vecs["b8"] - cg_vecs["b4"]
    b_idx_diff = rng.integers(0, diff_b8_b4.size, size=(n_boot, diff_b8_b4.size))
    boot_diff_b8_b4 = np.mean(diff_b8_b4[b_idx_diff], axis=1)
    w_b8_b4 = stats.wilcoxon(cg_vecs["b8"], cg_vecs["b4"], method="exact")
    cg_tests["b8_minus_b4_sign_reversal"] = {
        "n_times": int(diff_b8_b4.size),
        "mean_shift": float(np.mean(diff_b8_b4)),
        "boot_ci95": [float(v) for v in np.percentile(boot_diff_b8_b4, [2.5, 97.5])],
        "wilcoxon_stat": float(w_b8_b4.statistic),
        "wilcoxon_p": float(w_b8_b4.pvalue),
    }

    return {
        "growth_exponent_test": {
            "n_points": int(log_t_l.size),
            "df": df_l,
            "slope": float(reg_l.slope),
            "stderr": float(reg_l.stderr),
            "r_squared": float(reg_l.rvalue**2),
            "wild_boot_ci95": [float(v) for v in np.percentile(boot_alpha_l, [2.5, 97.5])],
            "vs_lsw_one_third": {"target": LSW_EXPONENT, "t_stat": t_lsw, "p_value": p_lsw},
            "vs_allen_cahn_half": {"target": ALLEN_CAHN_EXPONENT, "t_stat": t_ac, "p_value": p_ac},
        },
        "late_logF_slope_ours_test": {
            "n_points": int(log_t_f.size),
            "df": df_f,
            "slope": float(reg_f.slope),
            "stderr": float(reg_f.stderr),
            "r_squared": float(reg_f.rvalue**2),
            "wild_boot_ci95": [float(v) for v in np.percentile(boot_gamma_f, [2.5, 97.5])],
            "vs_lsw_neg_third": {"target": -LSW_EXPONENT, "t_stat": t_f_lsw, "p_value": p_f_lsw},
            "vs_allen_cahn_neg_half": {"target": -ALLEN_CAHN_EXPONENT, "t_stat": t_f_ac, "p_value": p_f_ac},
        },
        "residual_tests": {
            "n_scored_times": int(t_sc.size),
            "fine_vs_median_wilcoxon_stat": float(w_signed.statistic),
            "fine_vs_median_wilcoxon_p": float(w_signed.pvalue),
            "coarse_vs_fine_abs_err_wilcoxon_stat": float(w_fc.statistic),
            "coarse_vs_fine_abs_err_wilcoxon_p": float(w_fc.pvalue),
            "residual_drift_slope_per_lnt": float(drift_reg.slope),
            "residual_drift_se": float(drift_reg.stderr),
            "residual_drift_t_stat": drift_t,
            "residual_drift_df": drift_df,
            "residual_drift_p": drift_p,
            "residual_spearman_rho": float(spear.statistic),
            "residual_spearman_p": float(spear.pvalue),
        },
        "coarse_graining_tests": cg_tests,
    }


def run_empirical_validation(snapshot: dict[str, Any]) -> dict[str, Any]:
    rng = _make_pcg64_rng(BOOTSTRAP_SEED)
    out: dict[str, Any] = {
        "t_eval": [float(t) for t in T_EVAL],
        "bootstrap_config": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "rng": "PCG64"},
        "variants": {},
    }
    for variant in ("1a", "1b"):
        uniq = _deduplicate_uploads(snapshot["variants"][variant])
        cons = community_consensus(snapshot["variants"][variant])
        fine = simulate(variant, 1.0, T_EVAL)
        coarse = simulate(variant, 2.0, T_EVAL)
        f_fine = {float(t): float(f) for t, f in zip(fine.times, fine.free_energy)}
        f_coarse = {float(t): float(f) for t, f in zip(coarse.times, coarse.free_energy)}
        cg: dict[str, dict[str, float]] = {}
        for b in BLOCKS:
            cg[f"b{b}"] = {}
            for t, field in zip(fine.times, fine.fields):
                if t <= 0:
                    continue
                f_cg = free_energy(block_average(field, b), float(b), variant)
                cg[f"b{b}"][f"{t:g}"] = (f_cg - f_fine[float(t)]) / f_fine[float(t)]
        lengths = np.array([characteristic_length(fl, 1.0) for fl in fine.fields[1:]])
        times = fine.times[1:]
        ref_rows = [r for r in cons["rows"] if r["t"] >= 1000.0]
        ref_slope = float(np.polyfit(np.log([r["t"] for r in ref_rows]), np.log([r["median"] for r in ref_rows]), 1)[0])
        our_slope = float(np.polyfit(np.log(times[times >= 1000.0]),
                                     np.log([f_fine[float(t)] for t in times[times >= 1000.0]]), 1)[0])

        stat_tests = _scaling_and_residual_tests(times, lengths, f_fine, f_coarse, cons, cg, rng)
        boot_comm = _bootstrap_community_inference(
            uniq,
            cons,
            f_fine,
            f_coarse,
            our_late_slope=stat_tests["late_logF_slope_ours_test"]["slope"],
            our_late_se=stat_tests["late_logF_slope_ours_test"]["stderr"],
            rng=rng,
        )

        out["variants"][variant] = {
            "consensus": cons,
            "fine_dx1": {"free_energy": {f"{k:g}": v for k, v in f_fine.items()}, **_score(f_fine, cons)},
            "coarse_dx2": {"free_energy": {f"{k:g}": v for k, v in f_coarse.items()}, **_score(f_coarse, cons)},
            "coarse_grain_rel_deficit": cg,
            "domain_length": {f"{t:g}": float(v) for t, v in zip(times, lengths)},
            "growth_exponent_100_1e4": _growth_exponent(times, lengths),
            "late_logF_slope_ours": our_slope,
            "late_logF_slope_consensus": ref_slope,
            "bootstrap": boot_comm,
            "hypothesis_tests": stat_tests,
        }
    a, b = out["variants"]["1a"], out["variants"]["1b"]
    r = lambda v, n: round(float(v), n)  # noqa: E731
    out["headline"] = {
        "n_uploads_1a": a["consensus"]["n_unique_uploads"],
        "n_uploads_1b": b["consensus"]["n_unique_uploads"],
        "f0_1a": r(a["fine_dx1"]["free_energy"]["0"], 2),
        "ref_f100_1a": r([x for x in a["consensus"]["rows"] if x["t"] == 100.0][0]["median"], 2),
        "our_f100_1a": r(a["fine_dx1"]["free_energy"]["100"], 2),
        "ref_f1e4_1a": r([x for x in a["consensus"]["rows"] if x["t"] == 10000.0][0]["median"], 2),
        "our_f1e4_1a": r(a["fine_dx1"]["free_energy"]["10000"], 2),
        "ref_f1e4_1b": r([x for x in b["consensus"]["rows"] if x["t"] == 10000.0][0]["median"], 2),
        "our_f1e4_1b": r(b["fine_dx1"]["free_energy"]["10000"], 2),
        "fine_mare_1a": r(a["fine_dx1"]["mean_abs_rel_err"], 4),
        "fine_mare_1b": r(b["fine_dx1"]["mean_abs_rel_err"], 4),
        "fine_mare_ci_lo_1a": r(a["bootstrap"]["fine_mare_ci95"][0], 4),
        "fine_mare_ci_hi_1a": r(a["bootstrap"]["fine_mare_ci95"][1], 4),
        "fine_mare_ci_lo_1b": r(b["bootstrap"]["fine_mare_ci95"][0], 4),
        "fine_mare_ci_hi_1b": r(b["bootstrap"]["fine_mare_ci95"][1], 4),
        "coarse_mare_1a": r(a["coarse_dx2"]["mean_abs_rel_err"], 4),
        "coarse_mare_1b": r(b["coarse_dx2"]["mean_abs_rel_err"], 4),
        "coarse_mare_ci_lo_1a": r(a["bootstrap"]["coarse_mare_ci95"][0], 4),
        "coarse_mare_ci_hi_1a": r(a["bootstrap"]["coarse_mare_ci95"][1], 4),
        "coarse_mare_ci_lo_1b": r(b["bootstrap"]["coarse_mare_ci95"][0], 4),
        "coarse_mare_ci_hi_1b": r(b["bootstrap"]["coarse_mare_ci95"][1], 4),
        "fine_env_1a": r(a["fine_dx1"]["frac_in_envelope"], 3),
        "fine_env_1b": r(b["fine_dx1"]["frac_in_envelope"], 3),
        "fine_iqr_1a": r(a["fine_dx1"]["frac_in_iqr"], 3),
        "fine_iqr_1b": r(b["fine_dx1"]["frac_in_iqr"], 3),
        "coarse_env_1a": r(a["coarse_dx2"]["frac_in_envelope"], 3),
        "cg_b2_t1e3_1a": r(a["coarse_grain_rel_deficit"]["b2"]["1000"], 4),
        "cg_b4_t1e3_1a": r(a["coarse_grain_rel_deficit"]["b4"]["1000"], 4),
        "cg_b8_t1e3_1a": r(a["coarse_grain_rel_deficit"]["b8"]["1000"], 4),
        "cg_b4_t100_1a": r(a["coarse_grain_rel_deficit"]["b4"]["100"], 4),
        "cg_b4_t1e4_1a": r(a["coarse_grain_rel_deficit"]["b4"]["10000"], 4),
        "cg_b4_mean_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b4"]["mean_rel_deficit"], 4),
        "cg_b4_ci_lo_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b4"]["boot_ci95"][0], 4),
        "cg_b4_ci_hi_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b4"]["boot_ci95"][1], 4),
        "cg_b8_mean_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b8"]["mean_rel_deficit"], 4),
        "cg_b8_ci_lo_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b8"]["boot_ci95"][0], 4),
        "cg_b8_ci_hi_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b8"]["boot_ci95"][1], 4),
        "cg_b8_b4_wilcoxon_p_1a": r(a["hypothesis_tests"]["coarse_graining_tests"]["b8_minus_b4_sign_reversal"]["wilcoxon_p"], 4),
        "cg_b4_mean_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b4"]["mean_rel_deficit"], 4),
        "cg_b4_ci_lo_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b4"]["boot_ci95"][0], 4),
        "cg_b4_ci_hi_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b4"]["boot_ci95"][1], 4),
        "cg_b8_mean_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b8"]["mean_rel_deficit"], 4),
        "cg_b8_ci_lo_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b8"]["boot_ci95"][0], 4),
        "cg_b8_ci_hi_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b8"]["boot_ci95"][1], 4),
        "cg_b8_b4_wilcoxon_p_1b": r(b["hypothesis_tests"]["coarse_graining_tests"]["b8_minus_b4_sign_reversal"]["wilcoxon_p"], 4),
        "growth_exp_1a": r(a["growth_exponent_100_1e4"], 3),
        "growth_exp_ci_lo_1a": r(a["hypothesis_tests"]["growth_exponent_test"]["wild_boot_ci95"][0], 3),
        "growth_exp_ci_hi_1a": r(a["hypothesis_tests"]["growth_exponent_test"]["wild_boot_ci95"][1], 3),
        "growth_vs_lsw_stat_1a": r(a["hypothesis_tests"]["growth_exponent_test"]["vs_lsw_one_third"]["t_stat"], 2),
        "growth_vs_lsw_p_1a": r(a["hypothesis_tests"]["growth_exponent_test"]["vs_lsw_one_third"]["p_value"], 4),
        "growth_vs_ac_stat_1a": r(a["hypothesis_tests"]["growth_exponent_test"]["vs_allen_cahn_half"]["t_stat"], 2),
        "growth_vs_ac_p_1a": float(f"{a['hypothesis_tests']['growth_exponent_test']['vs_allen_cahn_half']['p_value']:.2e}"),
        "growth_exp_1b": r(b["growth_exponent_100_1e4"], 3),
        "growth_exp_ci_lo_1b": r(b["hypothesis_tests"]["growth_exponent_test"]["wild_boot_ci95"][0], 3),
        "growth_exp_ci_hi_1b": r(b["hypothesis_tests"]["growth_exponent_test"]["wild_boot_ci95"][1], 3),
        "growth_vs_lsw_stat_1b": r(b["hypothesis_tests"]["growth_exponent_test"]["vs_lsw_one_third"]["t_stat"], 2),
        "growth_vs_lsw_p_1b": float(f"{b['hypothesis_tests']['growth_exponent_test']['vs_lsw_one_third']['p_value']:.2e}"),
        "growth_vs_ac_stat_1b": r(b["hypothesis_tests"]["growth_exponent_test"]["vs_allen_cahn_half"]["t_stat"], 2),
        "growth_vs_ac_p_1b": float(f"{b['hypothesis_tests']['growth_exponent_test']['vs_allen_cahn_half']['p_value']:.2e}"),
        "slope_ours_1a": r(a["late_logF_slope_ours"], 3),
        "slope_ref_1a": r(a["late_logF_slope_consensus"], 3),
        "slope_ref_ci_lo_1a": r(a["bootstrap"]["late_logF_slope_consensus_ci95"][0], 3),
        "slope_ref_ci_hi_1a": r(a["bootstrap"]["late_logF_slope_consensus_ci95"][1], 3),
        "slope_diff_wald_p_1a": r(a["bootstrap"]["late_logF_ours_vs_consensus_wald"]["p_value"], 4),
        "slope_ref_lsw_p_1a": r(a["bootstrap"]["late_logF_consensus_vs_lsw_wald"]["p_value"], 4),
        "slope_ref_ac_p_1a": float(f"{a['bootstrap']['late_logF_consensus_vs_ac_wald']['p_value']:.2e}"),
        "slope_ours_1b": r(b["late_logF_slope_ours"], 3),
        "slope_ref_1b": r(b["late_logF_slope_consensus"], 3),
        "slope_ref_ci_lo_1b": r(b["bootstrap"]["late_logF_slope_consensus_ci95"][0], 3),
        "slope_ref_ci_hi_1b": r(b["bootstrap"]["late_logF_slope_consensus_ci95"][1], 3),
        "slope_diff_wald_p_1b": r(b["bootstrap"]["late_logF_ours_vs_consensus_wald"]["p_value"], 4),
        "slope_ref_lsw_p_1b": r(b["bootstrap"]["late_logF_consensus_vs_lsw_wald"]["p_value"], 4),
        "slope_ref_ac_p_1b": float(f"{b['bootstrap']['late_logF_consensus_vs_ac_wald']['p_value']:.2e}"),
        "resid_drift_slope_1a": r(a["hypothesis_tests"]["residual_tests"]["residual_drift_slope_per_lnt"], 4),
        "resid_drift_p_1a": r(a["hypothesis_tests"]["residual_tests"]["residual_drift_p"], 4),
        "resid_wilcoxon_p_1a": r(a["hypothesis_tests"]["residual_tests"]["fine_vs_median_wilcoxon_p"], 4),
        "resid_drift_slope_1b": r(b["hypothesis_tests"]["residual_tests"]["residual_drift_slope_per_lnt"], 4),
        "resid_drift_p_1b": r(b["hypothesis_tests"]["residual_tests"]["residual_drift_p"], 4),
        "resid_wilcoxon_p_1b": r(b["hypothesis_tests"]["residual_tests"]["fine_vs_median_wilcoxon_p"], 4),
        "bootstrap_b": BOOTSTRAP_B,
    }
    return out
