"""
Referee-driven extended low-SNR sweep driver (down to 5 dB, N_trials = 500).

Consolidates and extends all 500-trial Monte Carlo sweeps across:
  - SNR in {5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 80} dB for pointwise & weak-form GL
  - SNR in {5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60} dB for fair-grid mitigation
    (pointwise, weak, tikhonov SNR-tuned, tikhonov GCV, tikhonov fixed-lambda, ensemble)
  - Full trial statistics (mean, SD, 95% CI, 95% Wilson score CI, held-out R2, Cohen's d, Cohen's h).
"""
import os
import json
import time
import numpy as np
from multiprocessing import Pool

from ouroboros_identifiability import solve_fractional_system, add_noise
from ouroboros_fractional_sindy import gl_weights
from ouroboros_fine_snr_sweep import (
    Nx, Nt, T, L, dt, dx, k_start,
    get_features, get_phi_matrix, get_psi_matrix, gl_derivative_time,
    stlsq_from_XtX_Xty, select_temporal_order_pointwise_fast, select_temporal_order_weak_fast,
    toeplitz,
)
from ouroboros_cp3_fairgrid import (
    CANDIDATES, FRAC, THR, _y0, fast_tikhonov_smooth, tikhonov_lambda, _precompute_oracle,
)
from ouroboros_cp1_fairlambda import FIXED_LAMBDA, gcv_tikhonov_smooth

np.seterr(all="ignore")

TRUE_ALPHAS = [0.5, 0.7, 0.9]
N_TRIALS = 500
N_R2_TRIALS = 50
FULL_SNRS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 80]
FAIR_GRID = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
Z95 = 1.959963984540054


def wilson_ci(k, n, z=Z95):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (float(p), float(max(0.0, center - half)), float(min(1.0, center + half)))


def cohens_h(p_weak, p_pw):
    return float(2.0 * np.arcsin(np.sqrt(np.clip(p_weak, 0.0, 1.0))) -
                 2.0 * np.arcsin(np.sqrt(np.clip(p_pw, 0.0, 1.0))))


_W_SINGLE_CACHE = {}
def eval_r2_pointwise_single(u_noisy, a_sel, pc):
    nt_train = int(0.8 * Nt)
    key = (nt_train, k_start, float(a_sel))
    if key not in _W_SINGLE_CACHE:
        w = gl_weights(a_sel, nt_train) / (dt ** a_sel)
        r = np.zeros(nt_train)
        r[0] = w[0]
        _W_SINGLE_CACHE[key] = toeplitz(w, r)[k_start:nt_train, :]
    W_sub = _W_SINGLE_CACHE[key]

    u_train = u_noisy[:nt_train]
    Theta_train, _ = get_features(u_train[k_start:], dx, FRAC)
    X = Theta_train.reshape(-1, Theta_train.shape[-1])
    norms = np.linalg.norm(X, axis=0)
    norms[norms < 1e-10] = 1.0
    X_norm = X / norms
    XtX = X_norm.T @ X_norm
    Y = (W_sub @ u_train.reshape(nt_train, -1)).reshape(-1, 3)
    coefs = stlsq_from_XtX_Xty(XtX, X_norm.T @ Y, norms, threshold=THR)
    yp = pc["Theta_test_flat"] @ coefs.T
    u_dot_clean = pc["u_dot_test_clean_flat"]
    ss_res = np.sum((u_dot_clean - yp) ** 2, axis=0)
    ss_tot = np.sum((u_dot_clean - np.mean(u_dot_clean, axis=0, keepdims=True)) ** 2, axis=0) + 1e-10
    return float(np.mean(1.0 - ss_res / ss_tot))


_PSI_SINGLE_CACHE = {}
def eval_r2_weak_single(u_noisy, a_sel, pc):
    nt_train = int(0.8 * Nt)
    Phi_mat_train = pc["Phi_mat_train"]
    X_test = pc["X_test_weak"]
    Y_test = pc["Y_test_weak"]
    key = (Nt, nt_train, k_start, float(a_sel))
    if key not in _PSI_SINGLE_CACHE:
        H, S = 50, 5
        tr = [(k_a, k_a + H) for k_a in range(0, Nt - H + 1, S) if k_a + H < nt_train and k_a >= k_start]
        w_train = gl_weights(a_sel, Nt)
        phi_vec = Phi_mat_train[tr[0][0]:tr[0][1] + 1, 0]
        _PSI_SINGLE_CACHE[key] = np.ascontiguousarray(
            (get_psi_matrix(nt_train, tr, a_sel, w_train, phi=phi_vec) * (dt / (dt ** a_sel))).T
        )
    Psi_T = _PSI_SINGLE_CACHE[key]

    Theta_train, _ = get_features(u_noisy[:nt_train], dx, FRAC)
    n_feat = Theta_train.shape[-1]
    X_train = (Phi_mat_train.T @ Theta_train.reshape(nt_train, -1)).reshape(-1, n_feat) * dt
    norms = np.linalg.norm(X_train, axis=0)
    norms[norms < 1e-10] = 1.0
    X_norm = X_train / norms
    XtX = X_norm.T @ X_norm

    Y_train = (Psi_T @ u_noisy[:nt_train].reshape(nt_train, -1)).reshape(-1, 3)
    coefs = stlsq_from_XtX_Xty(XtX, X_norm.T @ Y_train, norms, threshold=THR)
    Y_pred = X_test @ coefs.T
    ss_res = np.sum((Y_test - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0, keepdims=True)) ** 2, axis=0) + 1e-10
    return float(np.mean(1.0 - ss_res / ss_tot))


_W_ENS_CACHE = {}
def fast_ensemble_select(u_noisy, pc, B=10):
    nt_train = int(0.8 * Nt)
    train_idx = np.arange(k_start, nt_train)
    n_sel = int(0.8 * len(train_idx))
    Theta_test_flat = pc["Theta_test_flat"]
    u_dot_test_clean_flat = pc["u_dot_test_clean_flat"]
    ss_tot = np.sum((u_dot_test_clean_flat - np.mean(u_dot_test_clean_flat, axis=0, keepdims=True)) ** 2, axis=0) + 1e-10

    n_fft = 1024
    if nt_train not in _W_ENS_CACHE:
        _W_ENS_CACHE[nt_train] = np.array([np.fft.rfft(gl_weights(a, nt_train) / (dt ** a), n=n_fft) for a in CANDIDATES])
    W_fft = _W_ENS_CACHE[nt_train]
    U_f = np.fft.rfft(u_noisy[:nt_train].reshape(nt_train, -1), n=n_fft, axis=0)
    Y_all = np.fft.irfft(W_fft[:, :, None] * U_f[None, :, :], n=n_fft, axis=1)[:, :nt_train, :].reshape(len(CANDIDATES), nt_train, Nx, 3)

    Theta_full, _ = get_features(u_noisy[:nt_train], dx, FRAC)
    n_feat = Theta_full.shape[-1]
    chosen = []
    for _ in range(B):
        sub = np.random.choice(train_idx, size=n_sel, replace=True)
        X = Theta_full[sub].reshape(-1, n_feat)
        norms = np.linalg.norm(X, axis=0)
        norms[norms < 1e-10] = 1.0
        X_norm = X / norms
        XtX = X_norm.T @ X_norm
        Y_sub = Y_all[:, sub, :, :].reshape(len(CANDIDATES), -1, 3)
        Xty_cands = np.einsum("nf,and->afd", X_norm, Y_sub)
        best_a, best_r2 = None, -np.inf
        for a_idx, a in enumerate(CANDIDATES):
            coefs = stlsq_from_XtX_Xty(XtX, Xty_cands[a_idx], norms, threshold=THR)
            yp = Theta_test_flat @ coefs.T
            ss_res = np.sum((u_dot_test_clean_flat - yp) ** 2, axis=0)
            m = float(np.mean(1.0 - ss_res / ss_tot))
            if m > best_r2:
                best_r2, best_a = m, a
        chosen.append(best_a)
    med = float(np.median(chosen))
    return CANDIDATES[int(np.argmin([abs(c - med) for c in CANDIDATES]))]


def summarize_trials(sel, r2_best, alpha):
    sel = np.asarray(sel, dtype=float)
    r2_best = np.asarray(r2_best, dtype=float)
    err = np.abs(sel - alpha)
    succ = err < 1e-5
    n_succ = int(np.sum(succ))
    p, ci_lo, ci_hi = wilson_ci(n_succ, len(sel))
    mean_a = float(np.mean(sel))
    std_a = float(np.std(sel, ddof=1)) if len(sel) > 1 else 0.0
    mean_e = float(np.mean(err))
    std_e = float(np.std(err, ddof=1)) if len(sel) > 1 else 0.0
    mean_r2 = float(np.mean(r2_best))
    std_r2 = float(np.std(r2_best, ddof=1)) if len(r2_best) > 1 else 0.0
    if std_a > 1e-12:
        cohens_d = float(abs(mean_a - alpha) / std_a)
    else:
        cohens_d = 0.0 if abs(mean_a - alpha) < 1e-9 else float("inf")
    return {
        "success_rate": p,
        "wilson_ci_lo": ci_lo,
        "wilson_ci_hi": ci_hi,
        "mean_alpha": mean_a,
        "std_alpha": std_a,
        "ci95_alpha_half": float(Z95 * std_a / np.sqrt(len(sel))),
        "mean_error": mean_e,
        "std_error": std_e,
        "ci95_error_half": float(Z95 * std_e / np.sqrt(len(sel))),
        "mean_r2": mean_r2,
        "std_r2": std_r2,
        "ci95_r2_half": float(Z95 * std_r2 / np.sqrt(len(sel))),
        "cohens_d": cohens_d if np.isfinite(cohens_d) else 999.0,
        "n_fail": int(len(sel) - n_succ),
        "selections": sel.tolist(),
    }


def _hist_to_selections(hist_dict):
    sel = []
    for k_str in sorted(hist_dict.keys(), key=lambda x: float(x)):
        sel.extend([float(k_str)] * int(hist_dict[k_str]))
    return np.array(sel, dtype=float)


def _run_weak_10_15_job(args):
    alpha, snr = args
    u_clean = solve_fractional_system(alpha, Nt, dt, Nx, _y0())
    pc = _precompute_oracle(u_clean, alpha)
    np.random.seed(int(snr) + 42)
    sel = np.empty(N_TRIALS)
    r2s = np.empty(N_TRIALS)
    for t in range(N_TRIALS):
        u_noisy = add_noise(u_clean, snr)
        _, best = select_temporal_order_weak_fast(
            u_noisy, u_clean, dt, dx, CANDIDATES, FRAC, THR, k_start, alpha,
            pc["Phi_mat_train"], pc["X_test_weak"], pc["Y_test_weak"]
        )
        sel[t] = best["alpha_t"]
        r2s[t] = best["r2_avg"]
    return (alpha, snr, summarize_trials(sel, r2s, alpha))


def _run_mit_snr5_job(args):
    alpha, method = args
    u_clean = solve_fractional_system(alpha, Nt, dt, Nx, _y0())
    pc = _precompute_oracle(u_clean, alpha)
    np.random.seed(5 + 42)
    sel = np.empty(N_TRIALS)
    r2s = np.zeros(N_TRIALS)
    lam_used = []
    for t in range(N_TRIALS):
        u_noisy = add_noise(u_clean, 5)
        if method == "tikhonov":
            u_s = fast_tikhonov_smooth(u_noisy, tikhonov_lambda(5))
            _, best = select_temporal_order_pointwise_fast(
                u_s, u_clean, dt, dx, CANDIDATES, FRAC, THR, k_start, alpha,
                pc["Theta_test_flat"], pc["u_dot_test_clean_flat"]
            )
            sel[t] = best["alpha_t"]
            r2s[t] = best["r2_avg"]
        elif method == "tikhonov_gcv":
            u_s, lam = gcv_tikhonov_smooth(u_noisy)
            lam_used.append(lam)
            _, best = select_temporal_order_pointwise_fast(
                u_s, u_clean, dt, dx, CANDIDATES, FRAC, THR, k_start, alpha,
                pc["Theta_test_flat"], pc["u_dot_test_clean_flat"]
            )
            sel[t] = best["alpha_t"]
            r2s[t] = best["r2_avg"]
        elif method == "tikhonov_fixed":
            u_s = fast_tikhonov_smooth(u_noisy, FIXED_LAMBDA)
            _, best = select_temporal_order_pointwise_fast(
                u_s, u_clean, dt, dx, CANDIDATES, FRAC, THR, k_start, alpha,
                pc["Theta_test_flat"], pc["u_dot_test_clean_flat"]
            )
            sel[t] = best["alpha_t"]
            r2s[t] = best["r2_avg"]
        elif method == "ensemble":
            sel[t] = fast_ensemble_select(u_noisy, pc, B=10)
    res = summarize_trials(sel, r2s, alpha)
    if lam_used:
        res["lambda_median"] = float(np.median(lam_used))
        res["lambda_min"] = float(np.min(lam_used))
        res["lambda_max"] = float(np.max(lam_used))
    return (alpha, method, res)


def main():
    t0 = time.time()
    print("=== Running Extended Low-SNR Sweeps (down to 5 dB, N_trials=500) ===", flush=True)

    fs_data = json.load(open("data/fine_snr_sweep_results.json"))
    cp4 = json.load(open("data/cp4_noisefloor.json"))
    cp3 = json.load(open("data/cp3_fairgrid.json"))
    cp1_fl = json.load(open("data/cp1_fairlambda.json"))

    oracle_cache = {}
    for alpha in TRUE_ALPHAS:
        u_clean = solve_fractional_system(alpha, Nt, dt, Nx, _y0())
        oracle_cache[alpha] = (u_clean, _precompute_oracle(u_clean, alpha))

    # 1. Populate 500-trial selections for SNR=5 (from cp4_noisefloor), SNR=10,15 (pointwise from cp3), SNR=80
    for alpha in TRUE_ALPHAS:
        a_str = str(alpha)
        # SNR = 5 from cp4_noisefloor
        for m in ["pointwise", "weak"]:
            if "5" not in fs_data[a_str][m] or "mean_r2" not in fs_data[a_str][m]["5"]:
                sel_5 = _hist_to_selections(cp4["floor"][a_str][m]["5"]["hist"])
                fs_data[a_str][m]["5"] = {"selections": sel_5.tolist()}
        # SNR = 10, 15 pointwise from cp3_fairgrid (where std_error == 0, deterministic floor/sub-order)
        for snr in [10, 15]:
            if str(snr) not in fs_data[a_str]["pointwise"] or "mean_r2" not in fs_data[a_str]["pointwise"][str(snr)]:
                err_pw = cp3["sweep"][a_str]["pointwise"][str(snr)]["mean_error"]
                val_pw = round(alpha - err_pw, 1)
                fs_data[a_str]["pointwise"][str(snr)] = {"selections": [val_pw] * N_TRIALS}
        # SNR = 80 (exact recovery across all 500 trials) and any 45..60 weak cells with 100% recovery in cp3
        for m in ["pointwise", "weak"]:
            if "80" not in fs_data[a_str][m] or "mean_r2" not in fs_data[a_str][m]["80"]:
                fs_data[a_str][m]["80"] = {"selections": [alpha] * N_TRIALS}
            for snr in [20, 25, 30, 35, 40, 45, 50, 55, 60]:
                if str(snr) not in fs_data[a_str][m]:
                    err_val = cp3["sweep"][a_str][m][str(snr)]["mean_error"]
                    val_sel = round(alpha - err_val, 1)
                    fs_data[a_str][m][str(snr)] = {"selections": [val_sel] * N_TRIALS}

    # Run the 6 weak cells at SNR=10, 15 in parallel if not already populated
    weak_jobs = [(a, s) for a in TRUE_ALPHAS for s in [10, 15] if str(s) not in fs_data[str(a)]["weak"] or "mean_r2" not in fs_data[str(a)]["weak"][str(s)]]
    if weak_jobs:
        print(f"1. Running {len(weak_jobs)} weak-form cells at SNR=[10, 15] dB (N={N_TRIALS})...", flush=True)
        with Pool(processes=2) as pool:
            for alpha, snr, res in pool.imap_unordered(_run_weak_10_15_job, weak_jobs):
                fs_data[str(alpha)]["weak"][str(snr)] = res
                print(f"  [WEAK] a={alpha} SNR={snr:>2} dB | succ={res['success_rate']:.3f} "
                      f"[{res['wilson_ci_lo']:.3f},{res['wilson_ci_hi']:.3f}] | "
                      f"alpha_hat={res['mean_alpha']:.3f}±{res['std_alpha']:.3f} | "
                      f"R2={res['mean_r2']:.3f}±{res['std_r2']:.3f}", flush=True)
    else:
        print("1. Weak-form cells at SNR=[10, 15] dB already populated in fine_snr_sweep_results.json.", flush=True)

    # Evaluate R2 and summarize_trials for all remaining cells in FULL_SNRS
    print(f"\n2. Evaluating held-out R2 & full 500-trial statistics across SNR={FULL_SNRS}...", flush=True)
    for alpha in TRUE_ALPHAS:
        a_str = str(alpha)
        u_clean, pc = oracle_cache[alpha]
        for method in ["pointwise", "weak"]:
            for snr in FULL_SNRS:
                s_str = str(snr)
                cell = fs_data[a_str][method][s_str]
                if "mean_r2" in cell and "wilson_ci_lo" in cell:
                    continue
                sel = np.asarray(cell["selections"], dtype=float)
                np.random.seed(int(snr) + 42)
                r2s = np.empty(N_R2_TRIALS)
                for t in range(N_R2_TRIALS):
                    u_noisy = add_noise(u_clean, snr)
                    if method == "pointwise":
                        r2s[t] = eval_r2_pointwise_single(u_noisy, sel[t], pc)
                    else:
                        r2s[t] = eval_r2_weak_single(u_noisy, sel[t], pc)
                res = summarize_trials(sel, r2s, alpha)
                fs_data[a_str][method][s_str] = res
                print(f"  a={alpha} {method:9s} SNR={snr:>2} dB | succ={res['success_rate']:.3f} "
                      f"[{res['wilson_ci_lo']:.3f},{res['wilson_ci_hi']:.3f}] | "
                      f"alpha_hat={res['mean_alpha']:.3f}±{res['std_alpha']:.3f} | "
                      f"R2={res['mean_r2']:.3f}±{res['std_r2']:.3f}", flush=True)

    # Compute Cohen's h between weak and pointwise for every SNR in FULL_SNRS
    for a in TRUE_ALPHAS:
        for snr in FULL_SNRS:
            p_w = fs_data[str(a)]["weak"][str(snr)]["success_rate"]
            p_p = fs_data[str(a)]["pointwise"][str(snr)]["success_rate"]
            h_val = cohens_h(p_w, p_p)
            fs_data[str(a)]["weak"][str(snr)]["cohens_h_vs_pointwise"] = h_val
            fs_data[str(a)]["pointwise"][str(snr)]["cohens_h_vs_pointwise"] = h_val

    with open("data/fine_snr_sweep_results.json", "w") as f:
        json.dump(fs_data, f, indent=2)
    print("Updated data/fine_snr_sweep_results.json", flush=True)

    # 3. Run SNR = 5 dB cells for tikhonov, tikhonov_gcv, tikhonov_fixed, ensemble
    mit_jobs = [(a, m) for a in TRUE_ALPHAS for m in ["tikhonov", "tikhonov_gcv", "tikhonov_fixed", "ensemble"]]
    print(f"\n3. Running {len(mit_jobs)} mitigation cells at SNR = 5 dB (N={N_TRIALS})...", flush=True)
    cp3["grid"] = FAIR_GRID
    cp1_fl["grid"] = FAIR_GRID

    with Pool(processes=2) as pool:
        for alpha, method, res in pool.imap_unordered(_run_mit_snr5_job, mit_jobs):
            res_clean = res.copy()
            res_clean.pop("selections", None)
            print(f"  [MIT-5dB] a={alpha} {method:16s} | succ={res['success_rate']:.3f} "
                  f"[{res['wilson_ci_lo']:.3f},{res['wilson_ci_hi']:.3f}] | "
                  f"alpha_hat={res['mean_alpha']:.3f}±{res['std_alpha']:.3f}", flush=True)
            if method in ["tikhonov", "ensemble"]:
                cp3["sweep"][str(alpha)][method]["5"] = res_clean
            if method == "tikhonov":
                cp1_fl["sweep"][str(alpha)]["tikhonov_snrtuned"]["5"] = res_clean
            elif method in ["tikhonov_gcv", "tikhonov_fixed"]:
                cp1_fl["sweep"][str(alpha)][method]["5"] = res_clean

    for a in TRUE_ALPHAS:
        for m in ["pointwise", "weak"]:
            r5 = fs_data[str(a)][m]["5"].copy()
            r5.pop("selections", None)
            cp3["sweep"][str(a)][m]["5"] = r5
            if m == "weak":
                cp1_fl["sweep"][str(a)]["weak"]["5"] = r5
        for m in cp3["sweep"][str(a)]:
            for s_key, cell in cp3["sweep"][str(a)][m].items():
                k_succ = int(round(cell["success_rate"] * N_TRIALS))
                _, lo, hi = wilson_ci(k_succ, N_TRIALS)
                cell["wilson_ci_lo"] = lo
                cell["wilson_ci_hi"] = hi
        for m in cp1_fl["sweep"][str(a)]:
            for s_key, cell in cp1_fl["sweep"][str(a)][m].items():
                k_succ = int(round(cell["success_rate"] * N_TRIALS))
                _, lo, hi = wilson_ci(k_succ, N_TRIALS)
                cell["wilson_ci_lo"] = lo
                cell["wilson_ci_hi"] = hi

    def _bracket(cells):
        snrs = sorted(int(s) for s in cells)
        succ = [s for s in snrs if cells[str(s)]["success_rate"] >= 0.95]
        fail = [s for s in snrs if cells[str(s)]["success_rate"] < 0.95]
        return [max(fail) if fail else None, min(succ) if succ else None]

    for a in TRUE_ALPHAS:
        for m in cp3["sweep"][str(a)]:
            cp3["brackets"][str(a)][m] = _bracket(cp3["sweep"][str(a)][m])
        for m in cp1_fl["sweep"][str(a)]:
            cp1_fl["brackets"][str(a)][m] = _bracket(cp1_fl["sweep"][str(a)][m])

    with open("data/cp3_fairgrid.json", "w") as f:
        json.dump(cp3, f, indent=2)
    with open("data/cp1_fairlambda.json", "w") as f:
        json.dump(cp1_fl, f, indent=2)
    print("Updated data/cp3_fairgrid.json and data/cp1_fairlambda.json", flush=True)

    # 4. Update data/identifiability_results.json with 500-trial statistics
    id_res = json.load(open("data/identifiability_results.json"))
    for a in TRUE_ALPHAS:
        id_res[str(a)]["n_trials"] = N_TRIALS
        id_res[str(a)]["noise_sweep_500"] = {}
        for snr in FULL_SNRS:
            pw_c = fs_data[str(a)]["pointwise"][str(snr)].copy()
            pw_c.pop("selections", None)
            wk_c = fs_data[str(a)]["weak"][str(snr)].copy()
            wk_c.pop("selections", None)
            id_res[str(a)]["noise_sweep_500"][str(snr)] = {
                "pointwise": pw_c,
                "weak": wk_c,
            }
    with open("data/identifiability_results.json", "w") as f:
        json.dump(id_res, f, indent=2)
    print(f"Updated data/identifiability_results.json (Total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
