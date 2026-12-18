"""Gauge-CI -- multi-seed confidence bands for the conditional / finite-sample
quantities (Checkpoints C-E).

Re-runs the deterministic pipeline under multiple RNG seeds and aggregates the
*empirical* (E) quantities into mean + SD + empirical [5, 95] percentile bands.
Seed ``20260613`` is **seed index 0** and its point estimates are preserved for
the data-resampling-only (non-NN) quantities; for the torch-NN-derived quantities
the point estimate is the **across-seed mean** (the B.0-probe decision: the legacy
seed-0 init is a favourable outlier, so the init epistemic spread must be sampled,
not pinned).

Design
------
* ``collect_seed(seed)`` runs the stages for one seed (cohort + NLLS/HGB/MCMC +
  per-seed-init NN bases via ``build_predictions``; the conditional-attack method
  bank; robustness CP0/CP1; the marginal Table-1 sweep) and returns a flat dict of
  scalar (E)/(G) values (+ grids + per-seed cell counts).
* Each seed's raw quantities persist to ``results/seeds/<seed>.json`` and are
  skipped if already present -- the resumable / parallel-burst hook.
* ``aggregate(...)`` reads every seed json and writes ``results/multiseed.json``
  (tidy) + ``results/multiseed_report.txt`` (human). The marginal (G) items live
  in a clearly separated MC-precision block. ``r`` is aggregated in Fisher-z.

Run:  python -m gauge.multiseed                 # 16 seeds, resume-aware
      python -m gauge.multiseed --n 8 --force
      python -m gauge.multiseed --aggregate-only
"""
import argparse
import json
import os
import time

import numpy as np

from gauge.cohort import DEFAULT_SEED, DSTAR_RANGE
from gauge import conditional_attack as ca
from gauge.conditional import mondrian_split
from gauge.conformal import interval_width, empirical_coverage
from gauge import robustness as rob
from gauge import benchmark as bench
from gauge import dissociation as dis
from gauge.baselines import PARAM_NAMES

_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
_SEED_DIR = os.path.join(_RESULTS_DIR, "seeds")
A = ca.REP_ALPHA                     # 0.10 -- the level all (E) numbers use
DSTAR = ca.DSTAR

# Distinct seeds appended after seed-0. Fixed list (no Date/random in scripts).
# Distinct, unrelated integers (avoid aliasing the internal +7/+11/+321 offsets).
EXTRA_SEEDS = [20260614, 20270101, 19990412, 20260720, 271828, 314159,
               40520000, 42424242, 13371337, 90210, 20261612,
               77777, 20240229, 20251231, 555555, 60221408,
               888, 19720101, 11235813, 31415926]


# --------------------------------------------------------------------------- #
# Which leaf quantities are torch-NN-derived (point estimate = across-seed mean).
# Everything else is data-resampling-only (point estimate = seed-0, byte-identical
# to the committed reports). A leaf is NN-derived iff its method/arm uses the MDN /
# PNN / DeepEnsemble base.
# --------------------------------------------------------------------------- #
_NN_METHODS = {"conformalized-MDN", "MDN+LCP/features", "MDN+CondConf/Gibbs",
               "raw-MDN"}
_NN_MARG_ARMS = {"raw:PNN-Gaussian", "raw:MDN-DeepEnsemble",
                 "raw:DeepEnsemble-Point", "conformalized:PNN-Gaussian",
                 "conformalized:MDN-DeepEnsemble",
                 "conformalized:DeepEnsemble-Point"}


def _is_nn(key):
    if key == "attack/width_crlb_r":
        return True                                  # computed on MDN+LCP widths
    if key.startswith("dissoc/"):
        # the conformalized-MDN dissociation row is torch-NN-derived; the two
        # Bayesian (MCMC / shrinkage) rows are pure-numpy and data-resampling-only.
        return "/conformalized-MDN/" in key
    if key.startswith("attack/method/"):
        # method names themselves contain '/', so match the full method path prefix
        # rather than positional splitting.
        return any(f"attack/method/{nm}/" in key for nm in _NN_METHODS)
    if key.startswith("marginalG/"):
        return key.split("/")[1] in _NN_MARG_ARMS
    return False


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# --------------------------------------------------------------------------- #
# One seed -> flat dict of (E)/(G) scalars (+ grids, counts).
# --------------------------------------------------------------------------- #
def collect_seed(seed, verbose=True):
    t0 = time.time()
    R, b, a, feat_cal, feat_train, feat_test, train_extra, names = \
        ca._load_inputs(seed=seed)
    assert abs(a - A) < 1e-12
    dtrue = R["test_true"][:, DSTAR]
    regime, reg_edges = ca._regime_from_true(dtrue)
    test_snr = R["test_snr"]
    snr_levels = sorted(set(int(s) for s in R["meta"]["snr_grid"]))

    methods = ca.build_methods(R, feat_cal, feat_train, feat_test, train_extra, a)
    methods.pop("_lcp_bandwidth", None)
    cal_true_d = R["cal_true"][:, DSTAR]
    methods["split (Mondrian/SNR)"] = mondrian_split(
        R["nlls_cal"][:, DSTAR], cal_true_d, R["cal_snr"],
        R["nlls_test"][:, DSTAR], R["test_snr"], a)
    methods["raw-MDN"] = (R[f"MDN-DeepEnsemble_test_lo_{a}"][:, DSTAR],
                          R[f"MDN-DeepEnsemble_test_hi_{a}"][:, DSTAR])

    cc = {name: ca.conditional_coverage(lo, hi, dtrue, regime, test_snr, snr_levels)
          for name, (lo, hi) in methods.items()}

    flat = {}
    grids = {}
    for name, c in cc.items():
        flat[f"attack/method/{name}/hi_marg"] = float(c["hi_marg"])
        flat[f"attack/method/{name}/hi_worst"] = float(c["hi_worst"])
        hi_row = np.asarray(c["grid"])[ca.N_REGIME - 1]          # hi-D* tercile row
        for k, s in enumerate(snr_levels):
            flat[f"attack/method/{name}/hi_cell/SNR{s}"] = float(hi_row[k])
        grids[name] = np.asarray(c["grid"]).tolist()

    # routing error (non-NN) + direct observable high-D* classifier (Comment 3)
    rt = ca.routing_analysis(R)
    flat["attack/routing/misroute_pct"] = float(100.0 * (1 - rt["hi_sensitivity"]))
    flat["attack/routing/hi_sensitivity"] = float(rt["hi_sensitivity"])
    clf_res = train_extra.get("_clf_results")
    if clf_res is None:
        clf_res = ca.observable_regime_classifier(R, train_extra, b, a=a)
    for tag, rname in (("clf_hgb", "HGB-Classifier"),
                       ("clf_mlp", "MLP-Classifier"),
                       ("plugin_dhat", "plug-in D*-hat")):
        cm = clf_res["metrics"][rname]
        flat[f"attack/{tag}/roc_auc"] = float(cm["roc_auc"])
        flat[f"attack/{tag}/brier"] = float(cm["brier"])
        flat[f"attack/{tag}/acc_tercile"] = float(cm["acc_tercile"])
        flat[f"attack/{tag}/sens_tercile"] = float(cm["sens_tercile"])
        flat[f"attack/{tag}/misroute_pct"] = float(100.0 * cm["misroute_tercile"])
        flat[f"attack/{tag}/acc_05"] = float(cm["acc_05"])
        flat[f"attack/{tag}/misroute_05_pct"] = float(100.0 * cm["misroute_05"])

    # CRLB(D*)/tercile-width per tercile -- terciles recomputed from THIS seed
    crlb_vox = ca.crlb_per_voxel(R, b)
    finite = np.isfinite(crlb_vox)
    bin_w = np.diff(np.concatenate([[DSTAR_RANGE[0]], reg_edges, [DSTAR_RANGE[1]]]))
    tnames = ["lo", "mid", "hi"]
    for r in range(ca.N_REGIME):
        m = (regime == r) & finite
        med = float(np.median(crlb_vox[m]))
        flat[f"attack/crlb_over_width/{tnames[r]}"] = float(med / bin_w[r])
        flat[f"attack/crlb_median/{tnames[r]}"] = med
    dstars, crlb_abs, _ = ca.crlb_sweep(b, snr_levels)
    lo_abs = float(np.mean([crlb_abs[s][0] for s in snr_levels]))
    hi_abs = float(np.mean([crlb_abs[s][-1] for s in snr_levels]))
    flat["attack/crlb_abs_growth"] = hi_abs / lo_abs

    # width-CRLB log-log r on the MDN+LCP widths (NN-derived)
    lo_b, hi_b = methods["MDN+LCP/features"]
    w = interval_width(lo_b, hi_b)
    mfit = finite & np.isfinite(w)
    flat["attack/width_crlb_r"] = float(np.corrcoef(
        np.log(crlb_vox[mfit] + 1e-12), np.log(w[mfit] + 1e-12))[0, 1])

    # smoking gun: split(Mondrian/D-hat*) by OBSERVED stratum vs by TRUE tercile
    e_hat = rt["edges_hat"]
    obs_str = np.digitize(R["nlls_test"][:, DSTAR], e_hat)
    lo_md, hi_md = methods["split (Mondrian/D-hat*)"]
    for r in range(ca.N_REGIME):
        flat[f"attack/smoking_by_observed/{tnames[r]}"] = float(empirical_coverage(
            lo_md[obs_str == r], hi_md[obs_str == r], dtrue[obs_str == r]))
        flat[f"attack/smoking_by_true/{tnames[r]}"] = float(empirical_coverage(
            lo_md[regime == r], hi_md[regime == r], dtrue[regime == r]))

    # ---- robustness CP0 (per-break) + CP1 (acquisition) + latent (all non-NN) --
    P = rob.compute_all(seed=seed, verbose=False)
    for name, r in P["cp1"].items():
        flat[f"robustness/acq/{name}/hi_marg"] = float(r["hi_marg"])
        flat[f"robustness/acq/{name}/hi_worst"] = float(r["hi_worst"])
        flat[f"robustness/acq/{name}/crlb_over_width"] = float(r["crlb_over_width"])
        flat[f"robustness/acq/{name}/marg_dstar"] = float(r["marg_dstar"])
    for name, r in P["cp0"].items():
        for j, p in enumerate(("D", "Dstar", "f")):
            flat[f"robustness/break/{name}/naive/{p}"] = float(r["cov_naive"][j])
            flat[f"robustness/break/{name}/weighted/{p}"] = float(r["cov_weighted"][j])
    flat["robustness/latent/marginal"] = float(P["latent"]["marginal"])
    flat["robustness/latent/hi_marg"] = float(P["latent"]["hi_marg"])
    flat["robustness/latent/hi_worst"] = float(P["latent"]["hi_worst"])

    # ---- marginal Table-1 coverage @a=0.10 (G items, MC precision) -------------
    arms, M = bench.evaluate(R)
    for (arm, j, aa), met in M.items():
        if abs(aa - A) < 1e-12:
            flat[f"marginalG/{arm}/{PARAM_NAMES[j]}"] = float(met["coverage"])

    # ---- Bayesian-shrinkage DISSOCIATION (point accuracy vs conditional cov) ----
    dev = dis.evaluate(R)
    for arm in ("Bayesian-shrinkage", "Bayesian-MCMC", "conformalized-MDN"):
        r = dev["rows"][arm]
        flat[f"dissoc/{arm}/hi_rmse"] = float(r["hi_rmse"])
        flat[f"dissoc/{arm}/hi_mae"] = float(r["hi_mae"])
        flat[f"dissoc/{arm}/hi_bias"] = float(r["hi_bias"])
        flat[f"dissoc/{arm}/rmse_lo"] = float(r["rmse_lo"])
        flat[f"dissoc/{arm}/rmse_hi"] = float(r["rmse_hi"])
        flat[f"dissoc/{arm}/all_rmse"] = float(r["all_rmse"])
        flat[f"dissoc/{arm}/conf_hi_marg"] = float(r["conf_hi_marg"])
        flat[f"dissoc/{arm}/conf_hi_worst"] = float(r["conf_hi_worst"])
        flat[f"dissoc/{arm}/conf_hi_width"] = float(r["conf_hi_width"])
        if "misroute_pct" in r:
            flat[f"dissoc/{arm}/misroute_pct"] = float(r["misroute_pct"])

    counts = np.asarray(cc["conformalized-MDN"]["hi_counts"])
    meta = {
        "seed": int(seed), "alpha": A,
        "reg_edges": [float(x) for x in reg_edges],
        "snr_levels": snr_levels,
        "n": {"test": int(R["meta"]["sizes"]["test"]),
              "hi_tercile": int(counts.sum()),
              "hi_worst_cell": int(counts.min()),
              "hi_cells": [int(x) for x in counts],
              "robustness_test": int(rob.N_TEST)},
        "wall_s": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"[multiseed] seed {seed} collected ({meta['wall_s']:.0f}s)")
    return {"meta": meta, "flat": flat, "grids": grids}


def collect_classifier_seed(seed):
    """Fast, bit-exact evaluation of the direct observable high-D* regime
    classifier and Mondrian-by-classifier-prob coverage for a single seed.
    Reuses ``results/predictions_seed<seed>.pkl`` if cached; otherwise computes
    the exact cohort + NLLS + HGB D* quantiles (identical to build_predictions).
    """
    import pickle
    from sklearn.ensemble import HistGradientBoostingRegressor
    from gauge.cohort import generate_cohort
    from gauge.baselines import _nlls_init_and_noise

    seed = int(seed)
    pred_path = os.path.join(_RESULTS_DIR, f"predictions_seed{seed}.pkl")
    cohort = generate_cohort(4000, 2000, 3000, seed=seed)
    b = np.asarray(cohort.b, float)
    ql, qh = A / 2, 1 - A / 2
    if os.path.exists(pred_path):
        with open(pred_path, "rb") as fh:
            R = pickle.load(fh)
        R["_cal_signals"] = cohort.signals["cal"]
        R["_test_signals"] = cohort.signals["test"]
    else:
        nlls_cal, _, _ = _nlls_init_and_noise(cohort.signals["cal"], b)
        nlls_test, _, _ = _nlls_init_and_noise(cohort.signals["test"], b)
        R = {
            "meta": {"seed": seed, "b": b, "snr_grid": sorted(set(int(s) for s in cohort.snr["test"])),
                     "sizes": {"train": 4000, "cal": 2000, "test": 3000}},
            "cal_true": cohort.params["cal"],
            "test_true": cohort.params["test"],
            "cal_snr": cohort.snr["cal"],
            "test_snr": cohort.snr["test"],
            "nlls_cal": nlls_cal,
            "nlls_test": nlls_test,
            "_cal_signals": cohort.signals["cal"],
            "_test_signals": cohort.signals["test"],
        }
        for q in (ql, qh):
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=200,
                learning_rate=0.08, max_leaf_nodes=31, random_state=0
            ).fit(cohort.signals["train"], cohort.params["train"][:, DSTAR])
            R[f"hgb_cal_{DSTAR}_{q:.4f}"] = m.predict(cohort.signals["cal"])
            R[f"hgb_test_{DSTAR}_{q:.4f}"] = m.predict(cohort.signals["test"])

    train_extra = {
        "signals": cohort.signals["train"],
        "params": cohort.params["train"],
        "snr": cohort.snr["train"],
    }
    clf_res = ca.observable_regime_classifier(R, train_extra, b, a=A)
    flat = {}
    for tag, rname in (("clf_hgb", "HGB-Classifier"),
                       ("clf_mlp", "MLP-Classifier"),
                       ("plugin_dhat", "plug-in D*-hat")):
        cm = clf_res["metrics"][rname]
        flat[f"attack/{tag}/roc_auc"] = float(cm["roc_auc"])
        flat[f"attack/{tag}/brier"] = float(cm["brier"])
        flat[f"attack/{tag}/acc_tercile"] = float(cm["acc_tercile"])
        flat[f"attack/{tag}/sens_tercile"] = float(cm["sens_tercile"])
        flat[f"attack/{tag}/misroute_pct"] = float(100.0 * cm["misroute_tercile"])
        flat[f"attack/{tag}/acc_05"] = float(cm["acc_05"])
        flat[f"attack/{tag}/misroute_05_pct"] = float(100.0 * cm["misroute_05"])

    snr_levels = sorted(set(int(s) for s in R["meta"]["snr_grid"]))
    for mname, c in clf_res["coverage"].items():
        flat[f"attack/method/{mname}/hi_marg"] = float(c["hi_marg"])
        flat[f"attack/method/{mname}/hi_worst"] = float(c["hi_worst"])
        hi_row = np.asarray(c["grid"])[ca.N_REGIME - 1]
        for k, s in enumerate(snr_levels):
            flat[f"attack/method/{mname}/hi_cell/SNR{s}"] = float(hi_row[k])
    return flat


def collect_acq2d_seed(seed):
    """Evaluate the 2D multi-echo (b, TE) acquisition schemes for a single seed."""
    seed = int(seed)
    j22 = rob._eval_2d_scheme(
        rob.CLINICAL_B, rob.DEFAULT_TE_GRID_2,
        rob.DEFAULT_T2_TISSUE, rob.DEFAULT_T2_BLOOD, seed)
    j33 = rob._eval_2d_scheme(
        rob.CLINICAL_B, rob.DEFAULT_TE_GRID_3,
        rob.DEFAULT_T2_TISSUE, rob.DEFAULT_T2_BLOOD, seed)
    s22 = rob._eval_2d_scheme(
        rob.CLINICAL_B, rob.DEFAULT_TE_GRID_2,
        rob.DEFAULT_T2_TISSUE, rob.CLOSER_T2_BLOOD, seed)
    s33 = rob._eval_2d_scheme(
        rob.CLINICAL_B, rob.DEFAULT_TE_GRID_3,
        rob.DEFAULT_T2_TISSUE, rob.CLOSER_T2_BLOOD, seed)
    flat = {}
    for name, r in (
        ("joint-(b,TE) (22: 11bx2TE)", j22),
        ("joint-(b,TE) (33: 11bx3TE)", j33),
        ("joint-(b,TE) closer-T2 (22)", s22),
        ("joint-(b,TE) closer-T2 (33)", s33),
    ):
        flat[f"robustness/acq/{name}/hi_marg"] = float(r["hi_marg"])
        flat[f"robustness/acq/{name}/hi_worst"] = float(r["hi_worst"])
        flat[f"robustness/acq/{name}/crlb_over_width"] = float(r["crlb_over_width"])
        flat[f"robustness/acq/{name}/marg_dstar"] = float(r["marg_dstar"])
        flat[f"robustness/acq/{name}/nlls_hi_marg"] = float(r["nlls_hi_marg"])
        flat[f"robustness/acq/{name}/nlls_hi_worst"] = float(r["nlls_hi_worst"])
    return flat


def collect_acq_full_seed(seed):
    """Collect 16-seed full metrics (coverage, widths, errors, sub-regimes) for Table 4."""
    seed = int(seed)
    res = rob.eval_acq_full_seed(seed)
    flat = {}
    for sname, sdict in res.items():
        for fam in ("cqr", "nlls"):
            fd = sdict[fam]
            for mk, val in fd.items():
                if mk == "sub":
                    for sub_k, sub_v in val.items():
                        for sk, sv in sub_v.items():
                            flat[f"acq_full/{sname}/{fam}/sub/{sub_k}/{sk}"] = float(sv)
                else:
                    flat[f"acq_full/{sname}/{fam}/{mk}"] = float(val)
    return flat


# --------------------------------------------------------------------------- #
# Run / resume
# --------------------------------------------------------------------------- #
def seed_list(n):
    return [DEFAULT_SEED] + EXTRA_SEEDS[:max(0, n - 1)]


def _seed_path(seed):
    return os.path.join(_SEED_DIR, f"{int(seed)}.json")


def run(n=16, force=False, verbose=True):
    os.makedirs(_SEED_DIR, exist_ok=True)
    seeds = seed_list(n)
    for s in seeds:
        path = _seed_path(s)
        if (not force) and os.path.exists(path):
            if verbose:
                print(f"[multiseed] seed {s} present -- skip")
            continue
        rec = collect_seed(s, verbose=verbose)
        with open(path, "w") as fh:
            json.dump(_jsonable(rec), fh)
    return seeds


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _load_records(seeds):
    recs = []
    for s in seeds:
        p = _seed_path(s)
        if os.path.exists(p):
            with open(p) as fh:
                recs.append(json.load(fh))
    return recs


def _agg_scalar(vals, key, seed0_val):
    vals = np.asarray(vals, float)
    nn = _is_nn(key)
    if key == "attack/width_crlb_r":                 # Fisher-z aggregation
        z = np.arctanh(np.clip(vals, -0.999999, 0.999999))
        mean = float(np.tanh(z.mean()))
        lo, hi = (float(np.tanh(q)) for q in np.percentile(z, [5, 95]))
        sd = float(np.tanh(z.std(ddof=1) + z.mean()) - mean)  # indicative
    else:
        mean = float(vals.mean())
        lo, hi = (float(q) for q in np.percentile(vals, [5, 95]))
        sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    # Checkpoint-D rule change: the SHIP point for EVERY banded (E) item is the
    # across-seed mean (a frozen seed-0 point can land outside its own [5,95] band
    # and so cannot ship). seed-0 is retained as the point ONLY for the (G)
    # marginal block (marginalG/*); the determinism gate checks seed-0 separately.
    is_g = key.startswith("marginalG/")
    point = float(seed0_val) if is_g else mean
    return {"point": point,
            "point_kind": "seed-0 (G)" if is_g else "across-seed mean (E)",
            "mean": mean, "sd": sd, "lo5": lo, "hi95": hi,
            "vmin": float(vals.min()), "vmax": float(vals.max()),
            "n_seeds": int(vals.size), "nn_derived": bool(nn),
            "seed0": float(seed0_val)}


def aggregate(seeds, verbose=True, refresh_acq_full=False):
    recs = _load_records(seeds)
    ms_path = os.path.join(_RESULTS_DIR, "multiseed.json")
    if len(recs) == len(seeds):
        # Ensure all seed records include the classifier & 2D acquisition keys
        for r in recs:
            if "attack/clf_hgb/roc_auc" not in r["flat"]:
                r["flat"].update(collect_classifier_seed(r["meta"]["seed"]))
            if "robustness/acq/joint-(b,TE) (22: 11bx2TE)/hi_marg" not in r["flat"]:
                r["flat"].update(collect_acq2d_seed(r["meta"]["seed"]))
        seed0 = next((r for r in recs if r["meta"]["seed"] == DEFAULT_SEED), recs[0])
        keys = sorted(seed0["flat"].keys())
        agg = {}
        for k in keys:
            vals = [r["flat"][k] for r in recs if k in r["flat"]]
            agg[k] = _agg_scalar(vals, k, seed0["flat"][k])
        out = {
            "n_seeds": len(recs),
            "seeds": [r["meta"]["seed"] for r in recs],
            "alpha": A,
            "n_per_seed": seed0["meta"]["n"],
            "items": agg,
        }
    elif os.path.exists(ms_path):
        # Update existing committed multiseed.json with 16-seed classifier & 2D acq metrics
        with open(ms_path) as fh:
            out = json.load(fh)
        if "attack/clf_hgb/roc_auc" not in out["items"]:
            clf_recs = {}
            for s in seeds:
                if verbose:
                    print(f"[multiseed] evaluating observable high-D* classifier for seed {s}...")
                clf_recs[int(s)] = collect_classifier_seed(s)
            seed0_flat = clf_recs[int(DEFAULT_SEED)]
            for k in sorted(seed0_flat.keys()):
                vals = [clf_recs[int(s)][k] for s in seeds]
                out["items"][k] = _agg_scalar(vals, k, seed0_flat[k])
        if "robustness/acq/joint-(b,TE) (22: 11bx2TE)/hi_marg" not in out["items"]:
            acq_recs = {}
            for s in seeds:
                if verbose:
                    print(f"[multiseed] evaluating 2D (b, TE) acquisition schemes for seed {s}...")
                acq_recs[int(s)] = collect_acq2d_seed(s)
            seed0_acq = acq_recs[int(DEFAULT_SEED)]
            for k in sorted(seed0_acq.keys()):
                vals = [acq_recs[int(s)][k] for s in seeds]
                out["items"][k] = _agg_scalar(vals, k, seed0_acq[k])
    else:
        raise RuntimeError("no seed records found in results/seeds/")

    if refresh_acq_full or "acq_full/clinical (11 b)/cqr/hi_marg" not in out["items"]:
        from concurrent.futures import ProcessPoolExecutor
        if verbose:
            print("[multiseed] evaluating 16-seed full acquisition widths, errors & sub-regimes...")
        with ProcessPoolExecutor(max_workers=4) as ex:
            full_list = list(ex.map(collect_acq_full_seed, seeds))
        full_recs = {int(s): rec for s, rec in zip(seeds, full_list)}
        seed0_full = full_recs[int(DEFAULT_SEED)]
        for k in sorted(seed0_full.keys()):
            vals = [full_recs[int(s)][k] for s in seeds]
            out["items"][k] = _agg_scalar(vals, k, seed0_full[k])

    os.makedirs(_RESULTS_DIR, exist_ok=True)
    with open(ms_path, "w") as fh:
        json.dump(_jsonable(out), fh, indent=2)
    _write_report(out, recs)
    if verbose:
        print(f"[multiseed] aggregated {out['n_seeds']} seeds -> results/multiseed.json"
              f" + results/multiseed_report.txt")
    return out


def _fmt(it):
    star = "*" if it["nn_derived"] else " "
    return (f"{it['point']:.3f} [{it['lo5']:.3f}, {it['hi95']:.3f}] "
            f"(mean {it['mean']:.3f} sd {it['sd']:.3f}){star}")


def _write_report(out, recs):
    L = []
    def w(*a):
        L.append(" ".join(str(x) for x in a))
    A_ = out["alpha"]
    w("=" * 100)
    w("GAUGE-CI -- MULTI-SEED CONFIDENCE BANDS (Checkpoints C-E)")
    w("=" * 100)
    w(f"n_seeds = {out['n_seeds']}   seeds[0]={DEFAULT_SEED} (index 0)   alpha={A_}")
    w(f"per-seed n: test={out['n_per_seed']['test']}, hi-D* tercile="
      f"{out['n_per_seed']['hi_tercile']}, hi-D* worst-cell="
      f"{out['n_per_seed']['hi_worst_cell']}, robustness test="
      f"{out['n_per_seed']['robustness_test']}")
    w("point = seed-0 for data-resampling (non-NN) items; across-seed MEAN for "
      "torch-NN-derived items (marked *).")
    w("bands = empirical [5, 95] percentile across seeds; r aggregated in Fisher-z.")
    it = out["items"]

    def block(title, keys):
        w(""); w("-" * 100); w(title); w("-" * 100)
        for label, key in keys:
            if key in it:
                w(f"  {label:<46} {_fmt(it[key])}")

    # ---- (E) Table 2: hi-D* per method --------------------------------------
    t2 = []
    for m in ["raw-MDN", "CQR (plain)", "split (Mondrian/SNR)",
              "CQR (Mondrian/SNR)", "conformalized-MDN"]:
        t2.append((f"{m} hi-D* marg", f"attack/method/{m}/hi_marg"))
        t2.append((f"{m} hi-D* worst-SNR", f"attack/method/{m}/hi_worst"))
    block("(E) TABLE 2 -- high-D* tercile coverage per method", t2)

    # ---- (E) DISSOCIATION: point accuracy vs conditional coverage ------------
    ds = []
    for m in ["Bayesian-shrinkage", "Bayesian-MCMC", "conformalized-MDN"]:
        ds.append((f"{m} hi-D* RMSE (1e-3 x1e3)", f"dissoc/{m}/hi_rmse"))
        ds.append((f"{m} hi-D* conf marg", f"dissoc/{m}/conf_hi_marg"))
        ds.append((f"{m} hi-D* conf worst-SNR", f"dissoc/{m}/conf_hi_worst"))
    ds.append(("shrinkage hi-D* bias", "dissoc/Bayesian-shrinkage/hi_bias"))
    ds.append(("shrinkage misroute %", "dissoc/Bayesian-shrinkage/misroute_pct"))
    block("(E) DISSOCIATION -- Bayesian-shrinkage point RMSE vs hi-D* coverage", ds)

    # ---- (E) Fig 4: label-free methods (including classifier-routed Mondrian)
    f4 = []
    for m in ["CQR (plain)", "conformalized-MDN", "split (Mondrian/D-hat*)",
              "CQR (Mondrian/D-hat*)", "split (Mondrian/clf-prob)",
              "CQR (Mondrian/clf-prob)", "split (LCP/features)", "CQR (LCP/features)",
              "split (CondConf/Gibbs)", "CQR (CondConf/Gibbs)",
              "richer-CQR (signal+proxies)", "MDN+LCP/features",
              "MDN+CondConf/Gibbs"]:
        f4.append((f"{m} hi-D* marg", f"attack/method/{m}/hi_marg"))
        f4.append((f"{m} hi-D* worst", f"attack/method/{m}/hi_worst"))
    block("(E) FIG 4 -- label-free hi-D* methods (marg + worst-SNR)", f4)

    # ---- (E) Direct observable high-D* regime classifier (Referee 1, Comment 3)
    block("(E) DIRECT OBSERVABLE HIGH-D* REGIME CLASSIFIER (Referee 1, Comment 3)", [
        ("HGB-Classifier ROC-AUC", "attack/clf_hgb/roc_auc"),
        ("HGB-Classifier Brier score", "attack/clf_hgb/brier"),
        ("HGB-Classifier acc (top-tercile)", "attack/clf_hgb/acc_tercile"),
        ("HGB-Classifier hi-D* sensitivity", "attack/clf_hgb/sens_tercile"),
        ("HGB-Classifier misrouting rate (%)", "attack/clf_hgb/misroute_pct"),
        ("HGB-Classifier acc (p>=0.50)", "attack/clf_hgb/acc_05"),
        ("HGB-Classifier misrouting p>=0.50 (%)", "attack/clf_hgb/misroute_05_pct"),
        ("MLP-Classifier ROC-AUC", "attack/clf_mlp/roc_auc"),
        ("MLP-Classifier Brier score", "attack/clf_mlp/brier"),
        ("MLP-Classifier acc (top-tercile)", "attack/clf_mlp/acc_tercile"),
        ("MLP-Classifier hi-D* sensitivity", "attack/clf_mlp/sens_tercile"),
        ("MLP-Classifier misrouting rate (%)", "attack/clf_mlp/misroute_pct"),
        ("MLP-Classifier acc (p>=0.50)", "attack/clf_mlp/acc_05"),
        ("MLP-Classifier misrouting p>=0.50 (%)", "attack/clf_mlp/misroute_05_pct"),
        ("plug-in D*-hat ROC-AUC", "attack/plugin_dhat/roc_auc"),
        ("plug-in D*-hat Brier (scaled)", "attack/plugin_dhat/brier"),
        ("plug-in D*-hat acc (top-tercile)", "attack/plugin_dhat/acc_tercile"),
        ("plug-in D*-hat misrouting rate (%)", "attack/plugin_dhat/misroute_pct"),
        ("split (Mondrian/clf-prob) hi-D* marg", "attack/method/split (Mondrian/clf-prob)/hi_marg"),
        ("split (Mondrian/clf-prob) hi-D* worst", "attack/method/split (Mondrian/clf-prob)/hi_worst"),
        ("CQR (Mondrian/clf-prob) hi-D* marg", "attack/method/CQR (Mondrian/clf-prob)/hi_marg"),
        ("CQR (Mondrian/clf-prob) hi-D* worst", "attack/method/CQR (Mondrian/clf-prob)/hi_worst"),
        ("split (Mondrian/clf-MLP) hi-D* marg", "attack/method/split (Mondrian/clf-MLP)/hi_marg"),
        ("split (Mondrian/clf-MLP) hi-D* worst", "attack/method/split (Mondrian/clf-MLP)/hi_worst"),
        ("CQR (Mondrian/clf-MLP) hi-D* marg", "attack/method/CQR (Mondrian/clf-MLP)/hi_marg"),
        ("CQR (Mondrian/clf-MLP) hi-D* worst", "attack/method/CQR (Mondrian/clf-MLP)/hi_worst"),
    ])

    # ---- (E) identifiability -------------------------------------------------
    block("(E) IDENTIFIABILITY -- routing, CRLB ratios, width-CRLB r", [
        ("routing misroute %", "attack/routing/misroute_pct"),
        ("CRLB/tercile-width  lo", "attack/crlb_over_width/lo"),
        ("CRLB/tercile-width  mid", "attack/crlb_over_width/mid"),
        ("CRLB/tercile-width  hi  (>1 = wall)", "attack/crlb_over_width/hi"),
        ("abs CRLB growth (x)", "attack/crlb_abs_growth"),
        ("width-CRLB log-log r", "attack/width_crlb_r"),
        ("smoking gun: hi by OBSERVED stratum", "attack/smoking_by_observed/hi"),
        ("smoking gun: hi by TRUE tercile", "attack/smoking_by_true/hi"),
    ])

    # ---- (E) Table 4: acquisition -------------------------------------------
    t4 = []
    for s in ["clinical (11 b)", "CRLB-optimal (11 b)", "dense (22 b)",
              "joint-(b,TE) (22: 11bx2TE)", "joint-(b,TE) (33: 11bx3TE)",
              "joint-(b,TE) closer-T2 (22)", "joint-(b,TE) closer-T2 (33)"]:
        t4.append((f"{s} hi-D* marg", f"robustness/acq/{s}/hi_marg"))
        t4.append((f"{s} hi-D* worst", f"robustness/acq/{s}/hi_worst"))
        t4.append((f"{s} CRLB/width (>1=wall)", f"robustness/acq/{s}/crlb_over_width"))
    block("(E) TABLE 4 -- acquisition: hi-D* coverage + resolution ratio by scheme", t4)

    # ---- (E) Table 3: robustness breaks -------------------------------------
    t3 = []
    for sc in ["SNR shift (low)", "prior shift (harder tissue)", "tri-exp misspec"]:
        for p in ("D", "Dstar", "f"):
            t3.append((f"{sc} naive {p}", f"robustness/break/{sc}/naive/{p}"))
            t3.append((f"{sc} weighted {p}", f"robustness/break/{sc}/weighted/{p}"))
    t3 += [("latent hi-D* marg", "robustness/latent/hi_marg"),
           ("latent hi-D* worst", "robustness/latent/hi_worst")]
    block("(E) TABLE 3 -- exchangeability breaks (naive vs weighted) + latent", t3)

    # ---- (G) MC-precision block ---------------------------------------------
    w(""); w("=" * 100)
    w("(G) MARGINAL COVERAGE -- finite-sample GUARANTEED; band = MC precision, "
      "NOT uncertainty about the guarantee")
    w("=" * 100)
    g = sorted(k for k in it if k.startswith("marginalG/"))
    for k in g:
        w(f"  {k.split('/',1)[1]:<46} {_fmt(it[k])}")
    w("=" * 100)

    if "acq_full/clinical (11 b)/cqr/hi_marg" in it:
        schemes = [
            "clinical (11 b)", "CRLB-optimal (11 b)", "dense (22 b)",
            "joint-(b,TE) (22: 11bx2TE)", "joint-(b,TE) (33: 11bx3TE)",
            "joint-(b,TE) closer-T2 (22)", "joint-(b,TE) closer-T2 (33)",
        ]
        w(""); w("=" * 124)
        w("(E) FULL 16-SEED ACQUISITION COMPARISON -- Coverage, D* Widths (1e-3 mm^2/s) & Point Errors (D/D* in 1e-3, f dimless)")
        w("=" * 124)
        for fam, flabel in (("cqr", "CQR (HGB median + CQR interval)"),
                            ("nlls", "NLLS/VarPro (point + split-conformal)")):
            w(""); w(f"--- {flabel} ---")
            w(f"{'Scheme':<28} | {'MargD*':>10} | {'HiD*Cov':>10} | {'MeanW(D*)':>10} | "
              f"{'MedW(D*)':>10} | {'HiMeanW':>10} | {'HiMedW':>10} | {'MAE(D*)':>9} | {'RMSE(D*)':>9} | {'Bias(D*)':>9}")
            w("-" * 124)
            for s in schemes:
                def gf(k, dp=3):
                    d = it[f"acq_full/{s}/{fam}/{k}"]
                    return f"{d['mean']:.{dp}f}+/-{d['sd']:.{dp}f}"
                def gfs(k, dp=1):
                    d = it[f"acq_full/{s}/{fam}/{k}"]
                    return f"{d['mean']:+.{dp}f}"
                w(f"{s:<28} | {gf('marg_Dstar',3):>10} | {gf('hi_marg',3):>10} | "
                  f"{gf('mean_w_Dstar',1):>10} | {gf('med_w_Dstar',1):>10} | "
                  f"{gf('hi_mean_w_Dstar',1):>10} | {gf('hi_med_w_Dstar',1):>10} | "
                  f"{gf('mae_Dstar',1):>9} | {gf('rmse_Dstar',1):>9} | {gfs('bias_Dstar',1):>9}")
            w("")
            w(f"{'Scheme (D, f & HiD* errs)':<28} | {'MargD':>10} | {'MeanW(D)':>10} | "
              f"{'MAE(D)':>9} | {'RMSE(D)':>9} | {'Margf':>10} | {'MeanW(f)':>10} | {'MAE(f)':>9} | {'HiMAE(D*)':>9} | {'HiRMSE':>9}")
            w("-" * 124)
            for s in schemes:
                def gf(k, dp=3):
                    d = it[f"acq_full/{s}/{fam}/{k}"]
                    return f"{d['mean']:.{dp}f}+/-{d['sd']:.{dp}f}"
                w(f"{s:<28} | {gf('marg_D',3):>10} | {gf('mean_w_D',2):>10} | "
                  f"{gf('mae_D',2):>9} | {gf('rmse_D',2):>9} | {gf('marg_f',3):>10} | "
                  f"{gf('mean_w_f',3):>10} | {gf('mae_f',3):>9} | {gf('hi_mae_Dstar',1):>9} | {gf('hi_rmse_Dstar',1):>9}")

        w(""); w("=" * 124)
        w("(E) FULL 16-SEED SNR & PERFUSION-STRATIFIED HIGH-D* SUB-REGIMES (CQR mean +/- SD [lo5, hi95])")
        w("=" * 124)
        subs = [
            ("hi_all", "All hi-D*"),
            ("hi_snr_ge20", "hi-D* & SNR>=20"),
            ("hi_snr_10", "hi-D* & SNR=10"),
            ("hi_f_lt_015", "hi-D* & f<0.15"),
            ("hi_f_ge_015", "hi-D* & f>=0.15"),
            ("hi_snr10_f_lt_015", "hi-D* & SNR=10 & f<0.15"),
        ]
        for s in schemes:
            w(f"--- {s} ---")
            w(f"  {'Sub-regime':<24} | {'CQR Cov [5,95]':>24} | {'MeanW(D*)':>12} | {'MedW(D*)':>12} | {'CRLB/w':>10} | {'NLLS Cov':>12}")
            for sk, slbl in subs:
                cc = it[f"acq_full/{s}/cqr/sub/{sk}/cov"]
                mw = it[f"acq_full/{s}/cqr/sub/{sk}/mean_w"]
                mdw = it[f"acq_full/{s}/cqr/sub/{sk}/med_w"]
                cr = it[f"acq_full/{s}/cqr/sub/{sk}/crlb_over_width"]
                nc = it[f"acq_full/{s}/nlls/sub/{sk}/cov"]
                w(f"  {slbl:<24} | {cc['mean']:.3f}+/-{cc['sd']:.3f} [{cc['lo5']:.3f},{cc['hi95']:.3f}] | "
                  f"{mw['mean']:5.1f}+/-{mw['sd']:4.1f} | {mdw['mean']:5.1f}+/-{mdw['sd']:4.1f} | "
                  f"{cr['mean']:4.2f}+/-{cr['sd']:4.2f} | {nc['mean']:.3f}+/-{nc['sd']:.3f}")

    with open(os.path.join(_RESULTS_DIR, "multiseed_report.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--refresh-acq-full", action="store_true")
    args = ap.parse_args()
    if args.aggregate_only:
        aggregate(seed_list(args.n), refresh_acq_full=args.refresh_acq_full)
        return 0
    seeds = run(n=args.n, force=args.force)
    aggregate(seeds, refresh_acq_full=args.refresh_acq_full)
    return 0


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
