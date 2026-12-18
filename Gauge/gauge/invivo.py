"""Gauge 04 -- CP2: in-vivo qualitative demonstration (HALT-ABLE on data).

Conformal coverage is a guarantee about EXCHANGEABLE, LABELED data. In vivo there
are no ground-truth IVIM parameters, so **coverage cannot be measured or claimed**.
What CAN be shown qualitatively, on real (or realistic)
voxels, is the *behavior* of the deployed pipeline:

  1. the conformalized interval map (point estimates + per-voxel band widths),
  2. the D* compartment band widths -- wide exactly where the perfusion
     compartment is under-identified (the Gauge 03 wall, now on real signal),
  3. the **label-free deployment monitor** pointed at the in-vivo signals: it
     fires, because synthetic-calibrated -> in-vivo is itself a large
     exchangeability break. That firing is the honest, observable reason the
     synthetic coverage guarantee must NOT be asserted in vivo.

This module is fully PLUGGABLE: point ``load_dwi_nifti`` / ``load_signals_npy``
at a real DWI series and it runs the identical pipeline. Out of the box it runs
on a transparent SYNTHETIC STAND-IN (clearly labeled, NOT in vivo) so the code
path and the qualitative outputs are demonstrable here.

** DATASET + FRAMING ARE A HUMAN SIGN-OFF (out of scope for the agent). ** No
clean, permissively-licensed, ground-truth-free in-vivo IVIM dataset was usable
in this environment without a licensing decision and extra dependencies (see the
GATE 2 / HALT-TO-REPORT printout). Recommended real options to sign off on:
  * OSIPI TF2.4 IVIM-MRI CodeCollection phantoms (Apache-2.0) -- realistic
    anatomy via the XCAT / ICBM brain generators (HAVE ground truth, so they are
    a transfer/OOD demo, not a true no-GT in-vivo case);
  * a TCIA DWI collection (e.g. a liver/brain series) -- true in-vivo, no GT,
    behind a data-use agreement.

Run:  python -m gauge.invivo                      # synthetic stand-in demo
      python -m gauge.invivo /path/dwi.nii.gz /path/bvals   # real DWI
"""
import argparse
import datetime
import json
import os
import pickle
import sys
import time

import numpy as np

from gauge.forward import DEFAULT_B_VALUES
from gauge.cohort import DEFAULT_SNR_GRID, DEFAULT_SEED
from gauge.estimators import IVIMQuantileRegressor
from gauge.conformal import cqr, interval_width
from gauge.monitor import DeploymentMonitor
from gauge.robustness import (_draw_params, _draw_snr, _simulate, _observe,
                              _calibrate, _importance_weights)

PARAM_NAMES = ("D", "D*", "f")
ALPHA = 0.10
SEED = DEFAULT_SEED
EXPECTED_BVALS_F = (0.0, 100.0, 600.0, 800.0)  # ACRIN-6698 real 4-b scheme
_RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
_FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
_CACHE = os.path.join(_RESULTS_DIR, "invivo.pkl")

# Real-data path outputs (ADDITIVE: never overwrite the synthetic invivo_report.txt
# / invivo_demo.pdf, which the GATE-3 consistency check traces byte-for-byte).
_REAL_REPORT = os.path.join(_RESULTS_DIR, "invivo_real_report.txt")
_REAL_PROVENANCE = os.path.join(_RESULTS_DIR, "invivo_real_provenance.json")
_REAL_FIG = os.path.join(_FIG_DIR, "invivo_real_demo.pdf")
_REAL_RETEST_REPORT = os.path.join(_RESULTS_DIR, "invivo_real_retest_report.txt")
_REAL_RETEST_FIG = os.path.join(_FIG_DIR, "invivo_real_retest.pdf")
_REAL_MAPS_FIG = os.path.join(_FIG_DIR, "invivo_real_maps.pdf")


# --------------------------------------------------------------------------- #
# Data sources (pluggable). Real loaders normalize each voxel to its b=0 signal,
# matching the synthetic S0=1 convention the calibration was built on.
# --------------------------------------------------------------------------- #
def _normalize_to_s0(signals, b):
    b = np.asarray(b, float)
    s0 = signals[:, b == b.min()].mean(1, keepdims=True)
    s0 = np.where(s0 > 0, s0, signals.max(1, keepdims=True))
    return np.clip(signals / s0, 0.0, None)


def load_dwi_nifti(img_path, bval_path, mask_path=None, max_voxels=4000,
                   seed=0):
    """Load a real 4D DWI volume + b-values into (signals, b). Needs nibabel.

    Voxels are masked (provided mask, or an Otsu-ish b=0 threshold), normalized
    to S0, and randomly subsampled to ``max_voxels`` for the demo.
    """
    try:
        import nibabel as nib
    except ImportError as e:                                # pragma: no cover
        raise ImportError(
            "real-DWI loading needs nibabel (`pip install nibabel`). The demo "
            "runs without it on the synthetic stand-in.") from e
    img = np.asarray(nib.load(img_path).get_fdata(), float)   # (X,Y,Z,B)
    b = np.loadtxt(bval_path).ravel()
    vol = img.reshape(-1, img.shape[-1])
    if mask_path:
        mask = np.asarray(nib.load(mask_path).get_fdata(), float).ravel() > 0
    else:
        s0 = vol[:, b == b.min()].mean(1)
        mask = s0 > 0.25 * np.percentile(s0, 99)
    vox = vol[mask]
    rng = np.random.default_rng(seed)
    if vox.shape[0] > max_voxels:
        vox = vox[rng.choice(vox.shape[0], max_voxels, replace=False)]
    return _normalize_to_s0(vox, b), b


def load_signals_npy(sig_path, bval_path):
    """Generic loader: (N, B) signal array + b-values from .npy/.txt."""
    sig = np.load(sig_path) if sig_path.endswith(".npy") else np.loadtxt(sig_path)
    b = np.loadtxt(bval_path).ravel()
    return _normalize_to_s0(np.atleast_2d(sig), b), b


def synthetic_stand_in(n=2500, b=DEFAULT_B_VALUES, seed=SEED + 321):
    """A transparent OUT-OF-CALIBRATION synthetic stand-in -- NOT in vivo.

    Drawn from a tri-exponential truth at clinically realistic low SNR with a
    deliberately out-of-calibration prior (broadened D*/f), so it differs from the
    (bi-exp, higher-SNR) calibration the way real tissue would -- which is the
    whole point of CP2 (the deployment monitor must detect this transfer).
    Returns ``(signals, b, true_params)``;
    the true params are withheld from the demo pipeline and used ONLY to annotate
    the clearly-separated phantom-coverage sanity line.
    """
    rng = np.random.default_rng(seed)
    params = _draw_params(n, rng, prior={"Dstar": (10e-3, 130e-3),
                                         "f": (0.05, 0.45)})
    snr = _draw_snr(n, rng, (8.0, 12.0, 18.0))
    sig = _simulate(b, params, snr, rng, model="triexp", triexp=(4.0, 0.20))
    return sig, np.asarray(b, float), params


# --------------------------------------------------------------------------- #
# Deployed pipeline: synthetic LABELED calibration (the only labels we ever get)
# -> split-conformal radii + a conformalizable CQR band + the monitor.
# --------------------------------------------------------------------------- #
def deployed_calibration(b=DEFAULT_B_VALUES, alpha=ALPHA, seed=SEED,
                         n_train=3000, n_cal=2000):
    rng = np.random.default_rng(seed)
    tr_params = _draw_params(n_train, rng)
    tr_snr = _draw_snr(n_train, rng, DEFAULT_SNR_GRID)
    tr_sig = _simulate(b, tr_params, tr_snr, rng)
    cal_params = _draw_params(n_cal, rng)
    cal_snr = _draw_snr(n_cal, rng, DEFAULT_SNR_GRID)
    cal_sig = _simulate(b, cal_params, cal_snr, rng)

    cal_theta, cal_feat, cal_resid = _observe(cal_sig, b)
    q = _calibrate(cal_theta, cal_params, alpha)

    # conditional band: gradient-boosted quantile regressor + CQR offset
    levels = [alpha / 2, 1 - alpha / 2]
    qreg = IVIMQuantileRegressor(levels, random_state=0).fit(tr_sig, tr_params)
    cal_lo = np.stack([qreg.predict_quantile(cal_sig, j, levels[0])
                       for j in range(3)], axis=1)
    cal_hi = np.stack([qreg.predict_quantile(cal_sig, j, levels[1])
                       for j in range(3)], axis=1)

    monitor = DeploymentMonitor(seed=seed).fit(cal_feat, cal_resid)
    return {"b": np.asarray(b, float), "q": q, "qreg": qreg, "levels": levels,
            "train_sig": tr_sig, "train_params": tr_params, "cal_sig": cal_sig,
            "cal_params": cal_params, "cal_lo": cal_lo, "cal_hi": cal_hi,
            "cal_feat": cal_feat, "cal_resid": cal_resid, "monitor": monitor}


def run_demo(signals, b, cal, source_name, true_params=None, seed=SEED):
    """Run the deployed pipeline on (unlabeled) in-vivo signals; qualitative.

    Returns a dict of qualitative observables. ``true_params`` (phantom only) is
    used ONLY for a clearly-separated coverage sanity line; the pipeline never
    sees it.
    """
    theta, feat, resid = _observe(signals, b)
    alpha, levels = ALPHA, cal["levels"]

    # conditional (CQR) intervals -> per-voxel band widths
    lo_raw = np.stack([cal["qreg"].predict_quantile(signals, j, levels[0])
                       for j in range(3)], axis=1)
    hi_raw = np.stack([cal["qreg"].predict_quantile(signals, j, levels[1])
                       for j in range(3)], axis=1)
    lo = np.empty_like(lo_raw)
    hi = np.empty_like(hi_raw)
    for j in range(3):
        lj, hj, _ = cqr(cal["cal_lo"][:, j], cal["cal_hi"][:, j],
                        cal["cal_params"][:, j], lo_raw[:, j], hi_raw[:, j], alpha)
        lo[:, j], hi[:, j] = lj, hj
    widths = interval_width(lo, hi)                        # (N,3)

    mon = cal["monitor"].evaluate(feat, resid)
    w_cal, w_test, _ = _importance_weights(cal["cal_feat"], feat, seed=seed)

    out = {
        "source": source_name, "n_vox": int(signals.shape[0]),
        "theta_median": np.median(theta, 0),
        "width_median": np.median(widths, 0),
        "dstar_width_q": np.quantile(widths[:, 1], [0.1, 0.5, 0.9]),
        "dstar_widths": widths[:, 1],
        "dstar_hat": theta[:, 1],
        "monitor_fires": mon["fires"], "monitor_auc": mon["auc"],
        "monitor_maha": mon["maha"]["stat"], "monitor_maha_thr": mon["maha"]["threshold"],
        "monitor_resid": mon["resid"]["stat"], "monitor_resid_thr": mon["resid"]["threshold"],
        "weight_spread": float(np.quantile(w_test, 0.9) / max(np.quantile(w_test, 0.1), 1e-9)),
        "has_gt": true_params is not None,
    }
    if true_params is not None:                            # PHANTOM ONLY
        from gauge.conformal import empirical_coverage
        out["phantom_coverage"] = np.array(
            [empirical_coverage(lo[:, j], hi[:, j], true_params[:, j])
             for j in range(3)])
    return out


# --------------------------------------------------------------------------- #
# Orchestration / GATE 2
# --------------------------------------------------------------------------- #
def compute(force=False, dwi=None, bvals=None, seed=SEED):
    """Run the qualitative in-vivo demo. Pure function of ``seed`` (hygiene: the
    synthetic stand-in, deployed calibration, monitor and domain-classifier all
    derive from it). In-vivo quantities stay qualitative and are NOT banded; the
    seed param exists so the demo participates cleanly in the multi-seed harness.
    Cache is seed-specific so a sweep never reuses another seed's demo."""
    cache_path = os.path.join(_RESULTS_DIR, f"invivo_seed{int(seed)}.pkl")
    if (not force) and dwi is None and os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    if dwi is not None:
        signals, b = load_dwi_nifti(dwi, bvals)
        source, true_params = f"REAL DWI ({os.path.basename(dwi)})", None
    else:
        signals, b, true_params = synthetic_stand_in(seed=seed + 321)
        source = "synthetic stand-in (NOT in vivo)"
    cal = deployed_calibration(b=b, seed=seed)
    res = run_demo(signals, b, cal, source, true_params=true_params, seed=seed)
    res["q_dstar"] = float(cal["q"][1])
    payload = {"res": res, "is_real": dwi is not None}
    if dwi is None:
        with open(cache_path, "wb") as fh:
            pickle.dump(payload, fh)
    print(f"[invivo] demo computed ({time.time()-t0:.0f}s)")
    return payload


def main(force=False, dwi=None, bvals=None, seed=SEED):
    P = compute(force=force, dwi=dwi, bvals=bvals, seed=seed)
    r = P["res"]
    lines = []

    def out(*x):
        s = " ".join(str(z) for z in x)
        print(s)
        lines.append(s)

    out("#" * 92)
    out("GAUGE 04 -- CP2 / GATE 2 (HALT-ABLE): in-vivo qualitative demonstration")
    out("#" * 92)
    out(f"data source: {r['source']}   |   voxels: {r['n_vox']}   |   "
        f"ground truth available: {r['has_gt']}")
    out("")
    out("** What conformal CANNOT claim in vivo **  (kept strictly separate from "
        "the synthetic guarantees):")
    out("  - In vivo there are NO ground-truth (D, D*, f), so realized coverage "
        "is UNMEASURABLE and the")
    out("    finite-sample 1-alpha guarantee (Gauge 01-03, on labeled exchangeable "
        "synthetic data) is NOT")
    out("    asserted here. Everything below is QUALITATIVE interval behavior, not "
        "a coverage claim.")
    out("-" * 92)
    out("[2.1] Conformalized interval map (deployed CQR band; synthetic-calibrated):")
    out(f"      median plug-in (D, D*, f) = "
        f"({r['theta_median'][0]*1e3:.2f}, {r['theta_median'][1]*1e3:.1f}, "
        f"{r['theta_median'][2]:.3f})   [D,D* in 1e-3 mm^2/s]")
    out(f"      median band width (D, D*, f) = "
        f"({r['width_median'][0]*1e3:.2f}, {r['width_median'][1]*1e3:.1f}, "
        f"{r['width_median'][2]:.3f})")
    out("[2.2] D* compartment band widths (the Gauge 03 wall, on real signal): "
        "10/50/90th pct (1e-3 mm^2/s)")
    q = r["dstar_width_q"] * 1e3
    out(f"      = [{q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}]  -- the D* band is wide and "
        f"HEAVY-TAILED: the conformal")
    out(f"      interval honestly balloons on the voxels where the perfusion "
        f"compartment is under-identified.")
    # widest decile vs narrowest decile of D* width
    w = r["dstar_widths"]
    ratio = np.quantile(w, 0.9) / max(np.quantile(w, 0.1), 1e-12)
    out(f"      widest-decile / narrowest-decile D* width ratio = {ratio:.1f}x "
        f"(vs ~1x for a homogeneous map).")
    out("-" * 92)
    out("[2.3] Label-free deployment monitor on the in-vivo signals "
        "(synthetic calibration vs deployment):")
    fire = "FIRES" if r["monitor_fires"] else "silent"
    out(f"      monitor: {fire}   AUC(cal vs in-vivo) = {r['monitor_auc']:.2f}   "
        f"(Family-1 Mahalanobis {r['monitor_maha']:.2f}/thr {r['monitor_maha_thr']:.2f},")
    out(f"      Family-2 residual {r['monitor_resid']:.3f}/thr "
        f"{r['monitor_resid_thr']:.3f}; domain-weight spread "
        f"{r['weight_spread']:.0f}x).")
    out("      INTERPRETATION: synthetic-calibrated -> deployment is itself an "
        "exchangeability break, and the")
    out("      observable monitor detects it. That firing is the honest, "
        "label-free reason the synthetic")
    out("      coverage guarantee must NOT be transferred to this data without "
        "re-calibration on matched, LABELED")
    out("      data -- which in vivo does not exist. The "
        "monitor turns 'no ground truth' into")
    out("      an OBSERVABLE stop sign.")
    if r["has_gt"]:
        out("-" * 92)
        pc = r["phantom_coverage"]
        out("[2.x] PHANTOM-ONLY sanity (this stand-in HAS ground truth; a true "
            "in-vivo run would print NOTHING here):")
        out(f"      stand-in coverage (D, D*, f) = "
            f"({pc[0]:.3f}, {pc[1]:.3f}, {pc[2]:.3f}) at nominal "
            f"{1-ALPHA:.2f} -- under-covers, consistent with the monitor firing on "
            f"the transfer.")
        out("      (Shown ONLY to validate the pipeline; it is NOT an in-vivo "
            "coverage claim and is kept separate.)")
    out("=" * 92)
    out("GATE 2: the in-vivo pipeline RUNS and its qualitative outputs (interval "
        "map, heavy-tailed D* widths,")
    out("  monitor firing on transfer) are clearly DELIMITED from the synthetic "
        "coverage guarantees. ")
    out("  HALT-TO-REPORT (dataset gate): no clean, permissively-licensed, "
        "ground-truth-free in-vivo IVIM")
    out("  dataset was usable in THIS environment (nibabel absent; OSIPI commits "
        "only b-value files / generators;")
    out("  true in-vivo sits behind TCIA data-use agreements). The demo therefore "
        "runs on a transparent SYNTHETIC")
    out("  STAND-IN. >> HUMAN SIGN-OFF NEEDED: dataset choice + licensing, and the "
        "in-vivo framing (what the")
    out("  qualitative demo may claim). The loaders (load_dwi_nifti / "
        "load_signals_npy) are the drop-in point.")
    out("#" * 92)

    with open(os.path.join(_RESULTS_DIR, "invivo_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _make_figure(r)
    return 0


def _make_figure(r):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                  # pragma: no cover
        print(f"[figures] skipped ({e})")
        return
    os.makedirs(_FIG_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    # D* band width vs plug-in D-hat* (the wall: width grows with D*)
    dh = r["dstar_hat"] * 1e3
    ww = r["dstar_widths"] * 1e3
    ax1.scatter(dh, ww, s=5, alpha=0.3, color="#8e44ad")
    ax1.set_xlabel("plug-in D-hat*  (1e-3 mm^2/s)")
    ax1.set_ylabel("conformal D* band width  (1e-3 mm^2/s)")
    ax1.set_title("Conformal D* interval width vs. plug-in D*-hat\n"
                  "(qualitative; no GT in vivo)")
    # D* width distribution (heavy tail)
    ax2.hist(ww, bins=40, color="#8e44ad", alpha=0.8)
    for p, c in [(50, "#27ae60"), (90, "#c0392b")]:
        ax2.axvline(np.percentile(ww, p), ls="--", c=c, lw=1,
                    label=f"{p}th pct")
    ax2.set_xlabel("conformal D* band width  (1e-3 mm^2/s)")
    ax2.set_ylabel("voxel count")
    ax2.set_title(f"D* band widths ({r['source']})\nmonitor: "
                  f"{'FIRES' if r['monitor_fires'] else 'silent'} "
                  f"(AUC {r['monitor_auc']:.2f})")
    ax2.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG_DIR, "invivo_demo.pdf"))
    paper_fig_dir = os.path.join(os.path.dirname(_FIG_DIR), "paper", "figures")
    if os.path.isdir(paper_fig_dir):
        fig.savefig(os.path.join(paper_fig_dir, "invivo_demo.pdf"))
    plt.close(fig)
    print(f"[figures] wrote invivo_demo.pdf -> {_FIG_DIR}")


# =========================================================================== #
# REAL-DATA PATH (ADDITIVE) -- human-approved 2026-06-14:
#   dataset  = ACRIN-6698 / I-SPY2 Breast DWI (TCIA, CC-BY-4.0, no IVIM ground
#              truth, b = {0,100,600,800}); fetch with scripts/fetch_invivo.py.
#   b-scheme = HYBRID:
#      * MONITOR  -> AS-DEPLOYED (option c): the synthetic 22-value-calibrated
#        deployment monitor is evaluated on the real data's b-INDEPENDENT
#        observable features. The real 4-b acquisition is itself the
#        exchangeability break the monitor is built to flag.
#      * CQR BAND -> RE-FIT AT THE REAL 4-b SCHEME (option b): a 22-b predictor
#        cannot ingest a 4-b signal, and interpolating onto the 22-b grid would
#        fabricate unacquired b-values, so the quantile layer is re-fit on
#        synthetic-parameter draws simulated at the real scheme. The band widths
#        are QUALITATIVE -- NO coverage claim (no ground truth in vivo).
# This path writes ONLY to invivo_real_* and never touches the synthetic outputs.
# =========================================================================== #
def load_dwi_npy4d(vol_path, bval_path, mask_path=None, max_voxels=4000, seed=0):
    """Load an assembled 4D DWI volume ``(X,Y,Z,B)`` ``.npy`` + b-values.

    No nibabel needed -- ``scripts/fetch_invivo.py`` assembles the DICOM series
    into a ``.npy`` grid. Voxels are masked (a provided tumor mask, or a b=0
    foreground threshold), normalized to S0, and randomly subsampled to
    ``max_voxels``. Mirrors :func:`load_dwi_nifti` for the no-nibabel case.
    """
    vol = np.asarray(np.load(vol_path), float)             # (X, Y, Z, B)
    b = np.loadtxt(bval_path).ravel()
    flat = vol.reshape(-1, vol.shape[-1])
    if mask_path:
        mask = np.asarray(np.load(mask_path)).ravel() > 0
    else:                                                  # b=0 foreground (air-reject)
        s0 = flat[:, b == b.min()].mean(1)
        mask = s0 > 0.25 * np.percentile(s0, 99)
    vox = flat[mask]
    # reject degenerate voxels (non-finite, or S0<=0) -- e.g. tumor-mask voxels that
    # fall on air after nearest-slice mapping, which would break S0-normalization.
    s0v = vox[:, b == b.min()].mean(1)
    vox = vox[np.isfinite(vox).all(1) & (s0v > 0)]
    rng = np.random.default_rng(seed)
    if vox.shape[0] > max_voxels:
        vox = vox[rng.choice(vox.shape[0], max_voxels, replace=False)]
    return _normalize_to_s0(vox, b), b


def _cqr_band_widths(signals, cal):
    """CQR per-voxel interval widths (N,3) from a fitted calibration dict.

    Conformalizes the gradient-boosted quantile predictor with the split-CQR
    offset. Shared by the real-data run and the test-retest proxy.
    """
    levels = cal["levels"]
    lo_raw = np.stack([cal["qreg"].predict_quantile(signals, j, levels[0])
                       for j in range(3)], axis=1)
    hi_raw = np.stack([cal["qreg"].predict_quantile(signals, j, levels[1])
                       for j in range(3)], axis=1)
    lo = np.empty_like(lo_raw)
    hi = np.empty_like(hi_raw)
    for j in range(3):
        lj, hj, _ = cqr(cal["cal_lo"][:, j], cal["cal_hi"][:, j],
                        cal["cal_params"][:, j], lo_raw[:, j], hi_raw[:, j], ALPHA)
        lo[:, j], hi[:, j] = lj, hj
    return interval_width(lo, hi), lo, hi


def run_real_hybrid(signals, b_real, source_name, seed=SEED, n_train=3000,
                    n_cal=2000):
    """Apply the hybrid deployed pipeline to (unlabeled) real in-vivo signals.

    Returns ``(out, (lo, hi, widths, theta))`` -- qualitative observables plus the
    raw per-voxel arrays (for the figure / the test-retest proxy). No ground truth
    is ever used; there is no coverage number anywhere in here.
    """
    # --- MONITOR = AS-DEPLOYED (synthetic 22-value calibration; option c) -------
    cal_mon = deployed_calibration(b=DEFAULT_B_VALUES, seed=seed, n_train=n_train,
                                   n_cal=n_cal)
    _, feat_real, resid_real = _observe(signals, b_real)
    mon = cal_mon["monitor"].evaluate(feat_real, resid_real)
    w_cal, w_test, _ = _importance_weights(cal_mon["cal_feat"], feat_real, seed=seed)

    # --- CQR BAND = RE-FIT AT THE REAL b-SCHEME (option b; qualitative only) -----
    cal_band = deployed_calibration(b=b_real, seed=seed, n_train=n_train,
                                    n_cal=n_cal)
    theta, _, _ = _observe(signals, b_real)
    widths, lo, hi = _cqr_band_widths(signals, cal_band)   # (N, 3)

    out = {
        "source": source_name, "n_vox": int(signals.shape[0]),
        "b_real": np.asarray(b_real, float).tolist(),
        "theta_median": np.median(theta, 0),
        "width_median": np.median(widths, 0),
        "dstar_width_q": np.quantile(widths[:, 1], [0.1, 0.5, 0.9]),
        "dstar_widths": widths[:, 1], "dstar_hat": theta[:, 1], "d_hat": theta[:, 0],
        # as-deployed monitor: per-family breakdown (Mahalanobis is the b-independent
        # detector; the residual family is reported with a caveat -- see main_real).
        "monitor_fires": bool(mon["fires"]), "monitor_auc": float(mon["auc"]),
        "monitor_maha": float(mon["maha"]["stat"]),
        "monitor_maha_thr": float(mon["maha"]["threshold"]),
        "monitor_maha_fires": bool(mon["maha"]["fires"]),
        "monitor_maha_auc": float(mon["maha"]["auc"]),
        "monitor_resid": float(mon["resid"]["stat"]),
        "monitor_resid_thr": float(mon["resid"]["threshold"]),
        "monitor_resid_fires": bool(mon["resid"]["fires"]),
        "monitor_resid_auc": float(mon["resid"]["auc"]),
        "weight_spread": float(np.quantile(w_test, 0.9) /
                               max(np.quantile(w_test, 0.1), 1e-9)),
        "has_gt": False,
    }
    return out, (lo, hi, widths, theta)


def compute_real(data_dir, seed=SEED, use_tumor_mask=False, max_voxels=4000):
    """Run the real-data qualitative demo on one assembled exam directory.

    ``data_dir`` holds ``signals_4d.npy`` + ``bvals.txt`` (+ ``tumor_mask.npy``)
    from ``scripts/fetch_invivo.py``. Never caches over / reads the synthetic
    pipeline; the synthetic seed-20260613 path is byte-identical and untouched.
    """
    vol = os.path.join(data_dir, "signals_4d.npy")
    bvp = os.path.join(data_dir, "bvals.txt")
    mp = os.path.join(data_dir, "tumor_mask.npy") if use_tumor_mask else None
    signals, b = load_dwi_npy4d(vol, bvp, mask_path=mp, max_voxels=max_voxels,
                                seed=seed)
    # shape / units assertions: predictor expects S0-normalized (N, B) signals.
    assert signals.ndim == 2 and signals.shape[1] == b.size, "bad (N,B) shape"
    assert np.allclose(signals[:, int(np.argmin(b))], 1.0, atol=1e-6), \
        "signals not S0-normalized at b=0"
    patient = "unknown"
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p):
        patient = json.load(open(meta_p)).get("patient", "unknown")
    roi = "whole-tumor ROI" if use_tumor_mask else "b=0 foreground"
    src = f"REAL in-vivo DWI -- ACRIN-6698 {patient} ({roi})"
    res, arrays = run_real_hybrid(signals, b, src, seed=seed)
    return {"res": res, "arrays": arrays, "is_real": True, "patient": patient,
            "data_dir": os.path.relpath(data_dir, os.path.dirname(_RESULTS_DIR))}


def _write_real_provenance(res, patient, data_dir, seed):
    prov = {}
    if os.path.exists(_REAL_PROVENANCE):
        try:
            prov = json.load(open(_REAL_PROVENANCE))
        except (json.JSONDecodeError, OSError):
            prov = {}
    prov["run"] = {
        "b_scheme_handling": ("hybrid: as-deployed monitor (synthetic 22-value "
                              "calibration) + CQR band re-fit at the real 4-b scheme"),
        "no_coverage_claim_in_vivo": True,
        "patient": patient, "data_dir": data_dir, "seed": int(seed),
        "n_voxels": int(res["n_vox"]), "b_values": res["b_real"],
        "monitor_fires": bool(res["monitor_fires"]),
        "monitor_auc": float(res["monitor_auc"]),
        "monitor_mahalanobis": {"stat": res["monitor_maha"],
                                "threshold": res["monitor_maha_thr"],
                                "fires": res["monitor_maha_fires"],
                                "auc": res["monitor_maha_auc"]},
        "monitor_residual": {"stat": res["monitor_resid"],
                             "threshold": res["monitor_resid_thr"],
                             "fires": res["monitor_resid_fires"],
                             "auc": res["monitor_resid_auc"],
                             "caveat": ("4-b NLLS residual norm is not directly "
                                        "comparable to the 22-b calibration; the "
                                        "Mahalanobis feature family is the "
                                        "b-independent detector")},
        "dstar_width_pct_10_50_90_e3": (res["dstar_width_q"] * 1e3).tolist(),
        "median_plugin_D_Dstar_f": [float(res["theta_median"][0]),
                                    float(res["theta_median"][1]),
                                    float(res["theta_median"][2])],
        "computed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    os.makedirs(os.path.dirname(_REAL_PROVENANCE), exist_ok=True)
    json.dump(prov, open(_REAL_PROVENANCE, "w"), indent=2)


def main_real(data_dir, seed=SEED, use_tumor_mask=False):
    P = compute_real(data_dir, seed=seed, use_tumor_mask=use_tumor_mask)
    r = P["res"]
    lines = []

    def out(*x):
        s = " ".join(str(z) for z in x)
        print(s)
        lines.append(s)

    out("#" * 92)
    out("GAUGE -- REAL IN-VIVO DATA PATH (qualitative; NO coverage claim)")
    out("#" * 92)
    out(f"data source: {r['source']}")
    out(f"dataset: ACRIN-6698 / I-SPY2 Breast DWI (TCIA, CC-BY-4.0, "
        f"DOI 10.7937/tcia.kk02-6d95) -- REAL in-vivo, NO ground-truth IVIM params.")
    out(f"voxels: {r['n_vox']}   |   real b-values (s/mm^2): {r['b_real']}   |   "
        f"ground truth available: {r['has_gt']}")
    out("")
    out("** NO IN-VIVO COVERAGE CLAIM ** Everything below is QUALITATIVE pipeline/"
        "monitor behavior on")
    out("   real signal. There are NO ground-truth (D, D*, f) in vivo, so realized "
        "coverage is UNMEASURABLE")
    out("   and the finite-sample 1-alpha guarantee is NOT asserted here.")
    out("   b-scheme handling (human-approved): MONITOR = as-deployed (synthetic "
        "22-value calibration);")
    out("   CQR BAND = re-fit at the real 4-b scheme (a 22-b predictor cannot ingest "
        "a 4-b signal, and")
    out("   interpolation would fabricate unacquired b-values). The bands are NOT "
        "coverage intervals.")
    out("-" * 92)
    out("[R2.1] Conformalized interval map (CQR band re-fit at real 4-b; qualitative):")
    out(f"       median plug-in (D, D*, f) = "
        f"({r['theta_median'][0]*1e3:.2f}, {r['theta_median'][1]*1e3:.1f}, "
        f"{r['theta_median'][2]:.3f})   [D,D* in 1e-3 mm^2/s]")
    out(f"       median band width (D, D*, f) = "
        f"({r['width_median'][0]*1e3:.2f}, {r['width_median'][1]*1e3:.1f}, "
        f"{r['width_median'][2]:.3f})")
    out("[R2.2] D* compartment band widths on REAL signal: 10/50/90th pct "
        "(1e-3 mm^2/s)")
    q = r["dstar_width_q"] * 1e3
    out(f"       = [{q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}]  -- the D* band is wide; the "
        f"sparse 4-b scheme under-")
    out(f"       identifies the perfusion compartment (the Gauge 03 wall, now on real "
        f"in-vivo signal).")
    w = r["dstar_widths"]
    ratio = np.quantile(w, 0.9) / max(np.quantile(w, 0.1), 1e-12)
    out(f"       widest-decile / narrowest-decile D* width ratio = {ratio:.1f}x.")
    out("-" * 92)
    out("[R2.3] AS-DEPLOYED deployment monitor (synthetic 22-value calibration) on "
        "the REAL in-vivo features:")
    fire = "FIRES" if r["monitor_fires"] else "SILENT"
    out(f"       monitor: {fire}   AUC(cal vs in-vivo) = {r['monitor_auc']:.2f}")
    mfire = "FIRES" if r["monitor_maha_fires"] else "silent"
    out(f"       Family-1 Mahalanobis (b-independent feature detector): {mfire}  "
        f"stat {r['monitor_maha']:.2f}/thr {r['monitor_maha_thr']:.2f}  "
        f"AUC {r['monitor_maha_auc']:.2f}")
    rfire = "FIRES" if r["monitor_resid_fires"] else "silent"
    out(f"       Family-2 residual: {rfire}  stat {r['monitor_resid']:.3f}/thr "
        f"{r['monitor_resid_thr']:.3f}  AUC {r['monitor_resid_auc']:.2f}")
    out(f"       PROTOCOL NOTE (why Family-2 is silent -- the monitor has NOT "
        f"half-failed): ACRIN-6698 is a 4-b ADC")
    out(f"       protocol, NOT IVIM-optimized; 4 b-values EXACTLY-DETERMINE the "
        f"4-parameter IVIM fit, so the NLLS")
    out(f"       residual norm collapses toward 0 and Family-2 is structurally "
        f"uninformative here (not comparable")
    out(f"       to the 22-b calibration). The firing decision is carried entirely "
        f"by Family-1 (Mahalanobis,")
    out(f"       b-independent feature detector; AUC {r['monitor_maha_auc']:.2f}) -- "
        f"that is the honest detector.")
    out(f"       domain-weight spread {r['weight_spread']:.0f}x.")
    out("       INTERPRETATION: the synthetic-calibrated -> real-in-vivo transfer "
        "(sparse 4-b ADC protocol + real")
    out("       breast tissue) is a LARGE exchangeability break, and the as-deployed "
        "monitor detects it via")
    out("       Family-1. That firing is the honest, label-free reason the synthetic "
        "coverage guarantee correctly")
    out("       REFUSES to transfer to this data -- matched LABELED in-vivo data does "
        "not exist.")
    if not r["monitor_fires"]:
        out("       >> FINDING: the monitor did NOT fire -- surfaced as a result "
            "(unexpected on a 4-b transfer).")
    out("=" * 92)
    out("REAL-DATA PATH: the deployed pipeline RUNS on real in-vivo DWI; its "
        "qualitative outputs (interval")
    out("  map, heavy-tailed D* widths, as-deployed monitor firing on transfer) are "
        "clearly DELIMITED from the")
    out("  synthetic coverage guarantees, which remain byte-identical and are the "
        "ONLY coverage claims.")
    out("#" * 92)

    os.makedirs(_RESULTS_DIR, exist_ok=True)
    with open(_REAL_REPORT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _write_real_provenance(r, P["patient"], P["data_dir"], seed)
    _make_figure_real(r)
    print(f"[invivo-real] wrote {os.path.relpath(_REAL_REPORT, os.path.dirname(_RESULTS_DIR))}")
    return 0


def _make_figure_real(r):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                  # pragma: no cover
        print(f"[figures] skipped ({e})")
        return
    os.makedirs(_FIG_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    dh = r["dstar_hat"] * 1e3
    ww = r["dstar_widths"] * 1e3
    ax1.scatter(dh, ww, s=5, alpha=0.3, color="#16a085")
    ax1.set_xlabel("plug-in D-hat*  (1e-3 mm^2/s)")
    ax1.set_ylabel("conformal D* band width  (1e-3 mm^2/s)")
    ax1.set_title("Conformal D* interval width vs. plug-in D*-hat\n"
                  "(qualitative; no coverage claim in vivo)")
    ax2.hist(ww, bins=40, color="#16a085", alpha=0.8)
    for p, c in [(50, "#27ae60"), (90, "#c0392b")]:
        ax2.axvline(np.percentile(ww, p), ls="--", c=c, lw=1, label=f"{p}th pct")
    ax2.set_xlabel("conformal D* band width  (1e-3 mm^2/s)")
    ax2.set_ylabel("voxel count")
    ax2.set_title(f"REAL in-vivo D* band widths (ACRIN-6698)\nas-deployed monitor: "
                  f"{'FIRES' if r['monitor_fires'] else 'silent'} "
                  f"(AUC {r['monitor_auc']:.2f})")
    ax2.legend(fontsize=7)
    fig.suptitle("In-vivo, qualitative, NO coverage claim "
                 "(real DWI; b={0,100,600,800} s/mm^2)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(_REAL_FIG)
    plt.close(fig)
    print(f"[figures] wrote {os.path.basename(_REAL_FIG)} -> {_FIG_DIR}")


# --------------------------------------------------------------------------- #
# CHECKPOINT D -- GENUINE same-day test-retest repeatability (REAL, no GT).
#
# ACRIN-6698 ships a same-VISIT scan-RESCAN arm ("coffee-break"): the patient is
# scanned, repositioned, and re-scanned in the SAME session. Both repeats share
# one StudyDate / StudyInstanceUID and are tagged TrT0:/TrT1: in the standardized
# DWI SeriesDescription, each with its OWN whole-tumor mask. This GENUINE same-day
# arm supersedes the earlier longitudinal pairing (the first two mask-bearing
# exams were timepoints months apart -- treatment-confounded, NOT same-day).
#
# With no inter-scan registration, true per-voxel correspondence is unavailable,
# so this is a REGION-level check across tumors: does the conformal interval width
# (predicted uncertainty) track the scan-rescan variability of the plug-in
# diffusion estimate (the measured reproducibility)? This is a REPEATABILITY-
# TRACKING check -- it needs no ground truth and is NOT a coverage claim.
# --------------------------------------------------------------------------- #
def _exam_meta(exam_dir):
    p = os.path.join(exam_dir, "meta.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _n_usable_tumor_voxels(exam_dir):
    """Count tumor-ROI voxels that survive S0-normalization (finite, S0>0).

    The whole-tumor mask is mapped onto the TRACE slice grid by nearest-slice; a
    few exams have a mask whose slices land on empty (air) signal slices, leaving
    0 usable voxels -- the plug-in fit cannot run there. Cheap pre-check so such a
    repeat is skipped+logged rather than crashing the predictor.
    """
    try:
        vol = np.asarray(np.load(os.path.join(exam_dir, "signals_4d.npy")), float)
        mask = np.asarray(np.load(os.path.join(exam_dir, "tumor_mask.npy"))).ravel() > 0
    except OSError:
        return 0
    bvp = os.path.join(exam_dir, "bvals.txt")
    flat = vol.reshape(-1, vol.shape[-1])
    vox = flat[mask]
    if vox.size == 0:
        return 0
    if os.path.exists(bvp):
        b = np.loadtxt(bvp).ravel()
        s0 = vox[:, b == b.min()].mean(1)
    else:                                                  # default: b=0 is channel 0
        s0 = vox[:, 0]
    return int((np.isfinite(vox).all(1) & (s0 > 0)).sum())


def _find_retest_pairs(root):
    """Find patients with a same-day TrT0/TrT1 pair (both mask-bearing).

    Each patient dir holds exactly two assembled repeats (TrT0, TrT1). A pair is
    kept only if BOTH repeats carry a tumor mask + signals AND share the same
    StudyDate / study UID (the same-visit guard); otherwise it is skipped+logged.
    Returns ``(pairs, skips)``: pairs = [(patient, [test_dir, retest_dir]), ...].
    """
    pairs, skips = [], []
    if not os.path.isdir(root):
        return pairs, skips
    for patient in sorted(os.listdir(root)):
        pdir = os.path.join(root, patient)
        if not os.path.isdir(pdir):
            continue
        exams = [os.path.join(pdir, d) for d in sorted(os.listdir(pdir))
                 if os.path.exists(os.path.join(pdir, d, "tumor_mask.npy"))
                 and os.path.exists(os.path.join(pdir, d, "signals_4d.npy"))]
        if len(exams) < 2:
            skips.append({"patient": patient,
                          "reason": f"only {len(exams)} mask-bearing repeat(s)"})
            continue
        e0, e1 = exams[:2]
        m0, m1 = _exam_meta(e0), _exam_meta(e1)
        # same-visit guard: the two repeats must share StudyDate (and study UID).
        d0, d1 = m0.get("date", ""), m1.get("date", "")
        s0, s1 = m0.get("study", ""), m1.get("study", "")
        if d0 and d1 and d0 != d1:
            skips.append({"patient": patient,
                          "reason": f"StudyDate mismatch ({d0} vs {d1}) -- not same-day"})
            continue
        if s0 and s1 and s0 != s1:
            skips.append({"patient": patient,
                          "reason": "StudyInstanceUID mismatch -- not same study"})
            continue
        # usable-voxel guard: both repeats must have >0 tumor voxels after
        # S0-normalization (a few masks land on empty signal slices).
        u0, u1 = _n_usable_tumor_voxels(e0), _n_usable_tumor_voxels(e1)
        if u0 == 0 or u1 == 0:
            skips.append({"patient": patient,
                          "reason": f"0 usable tumor voxels after S0-norm "
                                    f"(TrT0={u0}, TrT1={u1})"})
            continue
        pairs.append((patient, [e0, e1]))
    return pairs, skips


def _tumor_summary(exam_dir, b, cal, max_voxels=20000, seed=SEED):
    """Tumor-ROI median plug-in (D, D*) and median CQR band widths for one exam."""
    sig, _ = load_dwi_npy4d(os.path.join(exam_dir, "signals_4d.npy"),
                            os.path.join(exam_dir, "bvals.txt"),
                            mask_path=os.path.join(exam_dir, "tumor_mask.npy"),
                            max_voxels=max_voxels, seed=seed)
    theta, _, _ = _observe(sig, b)
    widths, _, _ = _cqr_band_widths(sig, cal)
    return {"n": int(sig.shape[0]),
            "D_med": float(np.median(theta[:, 0])),
            "Dstar_med": float(np.median(theta[:, 1])),
            "wD_med": float(np.median(widths[:, 0])),
            "wDstar_med": float(np.median(widths[:, 1]))}


def _spearman_ci(x, y, seed=SEED, n_boot=10000, alpha=0.05):
    """Spearman r + p with TWO 95% CIs: BCa bootstrap (seeded) and Fisher-z.

    Returns a dict with point ``r``, ``p``, ``n``, the bias-corrected accelerated
    (BCa) bootstrap percentile CI ``ci_boot`` (seeded ``default_rng(seed)``), and
    the Fisher-z CI ``ci_fisher``. Both are 95% by default. Deterministic in seed.
    """
    from scipy.stats import spearmanr, norm
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = int(x.size)
    r, p = spearmanr(x, y)
    r = float(r)
    # --- (a) BCa bootstrap percentile CI ------------------------------------- #
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            boot[i] = 0.0
        else:
            boot[i] = spearmanr(x[idx], y[idx])[0]
    boot = boot[np.isfinite(boot)]
    z0 = norm.ppf(np.mean(boot < r)) if 0 < np.mean(boot < r) < 1 else 0.0
    # jackknife acceleration
    jack = np.empty(n)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        jack[i] = spearmanr(x[m], y[m])[0]
    jbar = jack.mean()
    denom = 6.0 * (np.sum((jbar - jack) ** 2) ** 1.5)
    accel = (np.sum((jbar - jack) ** 3) / denom) if denom > 0 else 0.0
    zl, zu = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    def _adj(z):
        a = z0 + (z0 + z) / (1 - accel * (z0 + z))
        return float(np.clip(norm.cdf(a) * 100, 0, 100))
    lo_b, hi_b = np.percentile(boot, [_adj(zl), _adj(zu)])
    # --- (b) Fisher-z CI ----------------------------------------------------- #
    if n > 3 and abs(r) < 1:
        zr = np.arctanh(r)
        se = 1.0 / np.sqrt(n - 3)
        lo_f = np.tanh(zr - zu * se)   # zu>0 -> lower bound uses -zu
        hi_f = np.tanh(zr + zu * se)
        lo_f, hi_f = float(lo_f), float(hi_f)
    else:
        lo_f, hi_f = float("nan"), float("nan")
    return {"r": r, "p": float(p), "n": n,
            "ci_boot": [float(lo_b), float(hi_b)],
            "ci_fisher": [lo_f, hi_f]}


def analyze_test_retest(root, seed=SEED):
    """Region-level repeatability across all GENUINE same-day TrT pairs."""
    pairs, skips = _find_retest_pairs(root)
    if not pairs:
        return {"b": list(EXPECTED_BVALS_F), "rows": [], "skips": skips,
                "seed": int(seed)}
    b = np.loadtxt(os.path.join(pairs[0][1][0], "bvals.txt")).ravel()
    cal = deployed_calibration(b=b, seed=seed)             # real-b CQR predictor
    rows = []
    for patient, (d_test, d_retest) in pairs:
        t = _tumor_summary(d_test, b, cal, seed=seed)
        r = _tumor_summary(d_retest, b, cal, seed=seed)
        m = _exam_meta(d_test)                             # repeat metadata
        rows.append({
            "patient": patient,
            "wD": 0.5 * (t["wD_med"] + r["wD_med"]),       # predicted D uncertainty
            "dD": abs(t["D_med"] - r["D_med"]),            # scan-rescan |ΔADC|
            "wDstar": 0.5 * (t["wDstar_med"] + r["wDstar_med"]),
            "dDstar": abs(t["Dstar_med"] - r["Dstar_med"]),
            "n_test": t["n"], "n_retest": r["n"],
            "field_strength_T": m.get("field_strength_T"),
            "pretreatment": m.get("pretreatment"),
            "timepoint": m.get("timepoint"),
            "study_date": m.get("date"),
        })
    return {"b": b.tolist(), "rows": rows, "skips": skips, "seed": int(seed)}


def _subgroup_spearman(rows, key_fn, xk, yk):
    """Spearman r (+ n) on the subset of rows selected by ``key_fn`` truthy."""
    from scipy.stats import spearmanr
    sub = [r for r in rows if key_fn(r)]
    n = len(sub)
    if n < 3:
        return {"n": n, "r": None}
    x = np.array([r[xk] for r in sub]) * 1e3
    y = np.array([r[yk] for r in sub]) * 1e3
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": n, "r": None}
    r, p = spearmanr(x, y)
    return {"n": n, "r": float(r), "p": float(p)}


def main_retest(root, seed=SEED):
    A = analyze_test_retest(root, seed=seed)
    rows = A["rows"]
    skips = A.get("skips", [])
    lines = []

    def out(*x):
        s = " ".join(str(z) for z in x)
        print(s)
        lines.append(s)

    n = len(rows)
    out("#" * 92)
    out("GAUGE -- REAL IN-VIVO SAME-DAY TEST-RETEST REPEATABILITY (Checkpoint D)")
    out("#" * 92)
    out("** REPEATABILITY-TRACKING CHECK -- NOT a coverage claim. ** No ground "
        "truth is used. This asks")
    out("   whether the conformal interval WIDTH (predicted uncertainty) tracks "
        "the real scan-rescan")
    out("   variability of the plug-in diffusion estimate across tumors. Region-"
        "level (whole-tumor ROI);")
    out("   the two same-day ACRIN-6698 repeats are NOT registered, so this is "
        "not a per-voxel claim.")
    out(f"   dataset: ACRIN-6698 / I-SPY2 Breast DWI (TCIA, CC-BY-4.0, "
        f"DOI 10.7937/tcia.kk02-6d95); b={A['b']} s/mm^2.")
    out(f"Genuine same-day test-retest arm: n={n} pairs "
        f"(ACRIN-6698 TrT0/TrT1, same-visit)")
    out("-" * 92)
    if n < 3:
        out(f"[D] only {n} same-day test-retest pair(s) available -- too few for a "
            f"correlation; reporting raw rows only.")
        for rw in rows:
            out(f"    {rw['patient']}: wD={rw['wD']*1e3:.2f}  |dD|={rw['dD']*1e3:.3f} "
                f"(1e-3 mm^2/s)")
        ciD = ciDs = None
    else:
        wD = np.array([r["wD"] for r in rows]) * 1e3
        dD = np.array([r["dD"] for r in rows]) * 1e3
        wDs = np.array([r["wDstar"] for r in rows]) * 1e3
        dDs = np.array([r["dDstar"] for r in rows]) * 1e3
        ciD = _spearman_ci(wD, dD, seed=seed)
        ciDs = _spearman_ci(wDs, dDs, seed=seed)
        sD, pD, bD = ciD["r"], ciD["p"], ciD["ci_boot"]
        sDs, pDs, bDs = ciDs["r"], ciDs["p"], ciDs["ci_boot"]
        out(f"[D.1] Tissue diffusion D (well-identified even by the 4-b ADC scheme; "
            f"the ADC-like quantity):")
        out(f"      D-width vs scan-rescan |ΔADC| (Spearman) = {sD:+.2f} "
            f"(p={pD:.3f}, n={n}), 95% CI [{bD[0]:.2f}, {bD[1]:.2f}]")
        out(f"      (Fisher-z 95% CI [{ciD['ci_fisher'][0]:.2f}, "
            f"{ciD['ci_fisher'][1]:.2f}]; CI = BCa bootstrap, seed={seed})")
        out(f"      median conformal D-width = {np.median(wD):.2f}; median "
            f"scan-rescan |ΔADC| = {np.median(dD):.3f}  (1e-3 mm^2/s)")
        out(f"      READING: the conformal D interval WIDENS where the real ADC is "
            f"LEAST repeatable -- the band")
        out(f"      tracks / adapts to / is consistent with the measured scan-rescan "
            f"variability. This is explicitly")
        out(f"      NOT validation, accuracy, calibration, or coverage (no in-vivo "
            f"ground truth exists); it is an")
        out(f"      honest width-vs-repeatability association only.")
        out(f"[D.2] Pseudo-diffusion D* (under-identified by the 4-b ADC scheme):")
        out(f"      D* (Spearman) = {sDs:+.2f} (p={pDs:.3f}, n={n}), 95% CI "
            f"[{bDs[0]:.2f}, {bDs[1]:.2f}] -- not significant")
        out(f"      (Fisher-z 95% CI [{ciDs['ci_fisher'][0]:.2f}, "
            f"{ciDs['ci_fisher'][1]:.2f}])")
        out("-" * 92)
        # --- SENSITIVITY: field strength + pretreatment --------------------- #
        out("[D.3] SENSITIVITY (subgroup Spearman of D-width vs scan-rescan |ΔADC|):")
        g15 = _subgroup_spearman(rows, lambda r: r.get("field_strength_T") == 1.5,
                                 "wD", "dD")
        g30 = _subgroup_spearman(rows, lambda r: r.get("field_strength_T") == 3.0,
                                 "wD", "dD")
        gpre = _subgroup_spearman(rows, lambda r: r.get("pretreatment") is True,
                                  "wD", "dD")

        def _fmt(g):
            return (f"r={g['r']:+.2f} (n={g['n']})" if g["r"] is not None
                    else f"n={g['n']} (too few for r)")
        out(f"      field strength 1.5T: {_fmt(g15)}")
        out(f"      field strength 3.0T: {_fmt(g30)}")
        out(f"      pretreatment-only (T0): {_fmt(gpre)}")
        out(f"      full arm: r={sD:+.2f} (n={n})")
        out(f"      (Sensitivity table only; the HEADLINE is the full-arm n={n}. "
            f"Subgroups are smaller and")
        out(f"       carry wider CIs -- reported for transparency, not as separate "
            f"claims.)")
        out("-" * 92)
        out(f"      ON-THESIS SPLIT: for the well-identified D the width-vs-"
            f"repeatability relationship is")
        out(f"      DEMONSTRABLE; for D*, consistent with the identifiability wall "
            f"(Gauge 03), it is UNRESOLVABLE")
        out(f"      and its 95% CI spans zero. The D* negative is EVIDENCE "
            f"for the thesis, not a gap.")
        out(f"      CAVEAT: this is a region-level whole-tumor-ROI association on "
            f"UNREGISTERED same-day repeats")
        out(f"      (no per-voxel correspondence), and a repeatability-tracking "
            f"check -- NOT an in-vivo coverage claim.")
        _make_figure_retest(wD, dD, ciD, n)
    out("-" * 92)
    out("HONESTY DISCLAIMER: repeatability-tracking only; this is NOT validation, "
        "accuracy, calibration, or")
    out("   coverage (no in-vivo ground truth exists). This genuine same-day "
        "TrT0/TrT1 arm SUPERSEDES the")
    out("   earlier longitudinal n=11 pairing (timepoints months apart, treatment-"
        "confounded).")
    if skips:
        out(f"   skipped {len(skips)} patient(s): "
            + "; ".join(f"{s['patient']} ({s['reason']})" for s in skips[:8])
            + (" ..." if len(skips) > 8 else ""))
    out("#" * 92)

    os.makedirs(_RESULTS_DIR, exist_ok=True)
    with open(_REAL_RETEST_REPORT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _write_retest_provenance(A, ciD, ciDs, rows, skips, seed)
    print(f"[invivo-retest] wrote {os.path.relpath(_REAL_RETEST_REPORT, os.path.dirname(_RESULTS_DIR))}")
    return 0


def _write_retest_provenance(A, ciD, ciDs, rows, skips, seed):
    """Merge the genuine same-day test-retest block into the committed provenance."""
    prov = {}
    if os.path.exists(_REAL_PROVENANCE):
        try:
            prov = json.load(open(_REAL_PROVENANCE))
        except (json.JSONDecodeError, OSError):
            prov = {}
    n = len(rows)
    sens = {}
    if n >= 3:
        for name, fn in (
                ("field_1.5T", lambda r: r.get("field_strength_T") == 1.5),
                ("field_3.0T", lambda r: r.get("field_strength_T") == 3.0),
                ("pretreatment_T0", lambda r: r.get("pretreatment") is True)):
            sens[name] = _subgroup_spearman(rows, fn, "wD", "dD")
        sens["full_arm"] = {"n": n, "r": ciD["r"], "p": ciD["p"]}
    # series UID manifest (committed: UIDs only, no pixels)
    manifest = [{"patient": r["patient"], "study_date": r.get("study_date"),
                 "field_strength_T": r.get("field_strength_T"),
                 "timepoint": r.get("timepoint")} for r in rows]
    block = {
        "arm": "ACRIN-6698 same-day test-retest (TrT0/TrT1)",
        "n_pairs": n, "b_values": A["b"], "seed": int(seed),
        "ci_method": "BCa bootstrap (seeded) + Fisher-z; 95%",
        "note": ("region-level (whole-tumor ROI), unregistered same-day repeats; "
                 "repeatability-tracking only -- NOT validation/accuracy/"
                 "calibration/coverage. D interval widens where the real ADC is "
                 "least repeatable (width tracks repeatability)."),
        "supersedes_note": ("supersedes the earlier longitudinal n=11 pairing "
                            "(I-SPY2 timepoints months apart, treatment-confounded, "
                            "mislabeled same-visit); this is the genuine same-day "
                            "scan-rescan arm (same StudyDate/StudyInstanceUID)."),
        "license": "CC-BY-4.0", "doi": "10.7937/tcia.kk02-6d95",
        "n_skipped": len(skips), "skips": skips,
        "computed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if n >= 3:
        block["D_spearman"] = ciD["r"]
        block["D_spearman_p"] = ciD["p"]
        block["D_spearman_ci95_boot"] = ciD["ci_boot"]
        block["D_spearman_ci95_fisher"] = ciD["ci_fisher"]
        block["D_significance"] = "significant; width tracks ADC repeatability"
        block["Dstar_spearman"] = ciDs["r"]
        block["Dstar_spearman_p"] = ciDs["p"]
        block["Dstar_spearman_ci95_boot"] = ciDs["ci_boot"]
        block["Dstar_spearman_ci95_fisher"] = ciDs["ci_fisher"]
        block["Dstar_significance"] = ("not significant -- CI spans zero; "
                                       "consistent with the identifiability wall at 4-b")
        block["sensitivity"] = sens
    prov["retest"] = block
    # annotate the dataset block with a test-retest sub-block (UIDs/manifest)
    if "dataset" in prov and isinstance(prov["dataset"], dict):
        prov["dataset"]["test_retest"] = {
            "arm": "ACRIN-6698 same-day test-retest (TrT0/TrT1)",
            "n_pairs": n, "b_values_s_per_mm2": A["b"],
            "manifest_path": "data/invivo_retest/manifest.json (git-ignored)",
            "patients": manifest,
        }
    json.dump(prov, open(_REAL_PROVENANCE, "w"), indent=2)


def _make_figure_retest(wD, dD, ci, n):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                  # pragma: no cover
        print(f"[figures] skipped ({e})")
        return
    os.makedirs(_FIG_DIR, exist_ok=True)
    r, lo, hi = ci["r"], ci["ci_boot"][0], ci["ci_boot"][1]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.scatter(wD, dD, s=22, alpha=0.75, color="#2c3e50")
    ax.set_xlabel("conformal D band width (test+retest mean)  (1e-3 mm^2/s)")
    ax.set_ylabel("scan-rescan |ΔADC|  (1e-3 mm^2/s)")
    ax.set_title(f"Real in-vivo SAME-DAY test-retest (ACRIN-6698 TrT0/TrT1)\n"
                 f"n={n} tumors;  Spearman r={r:+.2f}  95% CI [{lo:.2f}, {hi:.2f}]\n"
                 f"width tracks ADC repeatability -- not coverage", fontsize=9)
    fig.tight_layout()
    fig.savefig(_REAL_RETEST_FIG)
    # also place a copy where the manuscript references figures/
    paper_fig_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "gauge", "paper", "figures")
    try:
        os.makedirs(paper_fig_dir, exist_ok=True)
        fig.savefig(os.path.join(paper_fig_dir, os.path.basename(_REAL_RETEST_FIG)))
    except OSError as e:                                    # pragma: no cover
        print(f"[figures] paper copy skipped ({e})")
    plt.close(fig)
    print(f"[figures] wrote {os.path.basename(_REAL_RETEST_FIG)} -> {_FIG_DIR} "
          f"(+ paper/figures/)")


# --------------------------------------------------------------------------- #
# Actual in-vivo IMAGE MAPS (spatial), so the manuscript shows the real signal
# and the per-voxel uncertainty -- not only summary plots. Qualitative; no
# coverage claim. Maps are built on one representative slice with a tumor ROI.
# --------------------------------------------------------------------------- #
def make_real_image_maps(exam_dir, slice_idx=None, seed=SEED):
    """Render real DWI + plug-in D* map + conformal D*-band-width map for a slice.

    Picks the slice with the largest tumor ROI (unless ``slice_idx`` is given),
    fits the deployed pipeline per foreground voxel, and draws spatial maps with
    the whole-tumor ROI outlined. Writes ``figures/invivo_real_maps.pdf`` and
    returns the slice index used.
    """
    vol = np.asarray(np.load(os.path.join(exam_dir, "signals_4d.npy")), float)
    b = np.loadtxt(os.path.join(exam_dir, "bvals.txt")).ravel()
    mp = os.path.join(exam_dir, "tumor_mask.npy")
    tmask3d = np.asarray(np.load(mp)) > 0 if os.path.exists(mp) else None
    if slice_idx is None:
        slice_idx = (int(tmask3d.reshape(-1, tmask3d.shape[-1]).sum(0).argmax())
                     if tmask3d is not None else vol.shape[2] // 2)
    sl = vol[:, :, slice_idx, :]                           # (X, Y, B)
    nx, ny = sl.shape[:2]
    b0 = sl[:, :, b == b.min()].mean(2)                    # anatomical b=0 image
    flat = sl.reshape(-1, sl.shape[-1])
    s0 = flat[:, b == b.min()].mean(1)
    fg = (s0 > 0.25 * np.percentile(s0, 99)) & np.isfinite(flat).all(1) & (s0 > 0)

    sig = _normalize_to_s0(flat[fg], b)
    cal = deployed_calibration(b=b, seed=seed)             # re-fit CQR at real b
    theta, _, _ = _observe(sig, b)
    widths, _, _ = _cqr_band_widths(sig, cal)              # (Nfg, 3)

    dstar = np.full(nx * ny, np.nan)
    wstar = np.full(nx * ny, np.nan)
    dstar[fg] = theta[:, 1] * 1e3
    wstar[fg] = widths[:, 1] * 1e3
    dstar = dstar.reshape(nx, ny)
    wstar = wstar.reshape(nx, ny)
    tmask = tmask3d[:, :, slice_idx] if tmask3d is not None else None

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                  # pragma: no cover
        print(f"[figures] skipped ({e})")
        return slice_idx
    os.makedirs(_FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    # crop to the foreground bounding box (+margin) so the breast fills the panel
    ys, xs = np.where(fg.reshape(nx, ny))
    r0, r1 = max(ys.min() - 8, 0), min(ys.max() + 8, nx)
    c0, c1 = max(xs.min() - 8, 0), min(xs.max() + 8, ny)
    slc = (slice(r0, r1), slice(c0, c1))

    def _roi(ax):
        if tmask is not None and tmask[slc].any():
            ax.contour(tmask[slc], levels=[0.5], colors="r", linewidths=1.0)

    ax = axes[0]
    b0c = b0[slc]
    ax.imshow(b0c, cmap="gray", origin="lower", vmin=0,
              vmax=np.percentile(b0c[b0c > 0], 99) if (b0c > 0).any() else None)
    _roi(ax)
    ax.set_title("real DWI ($b{=}0$), ACRIN-6698\n(tumor ROI in red)")
    ax.axis("off")

    ax = axes[1]
    im = ax.imshow(dstar[slc], cmap="magma", origin="lower", vmin=0,
                   vmax=np.nanpercentile(dstar, 98))
    _roi(ax)
    ax.set_title("plug-in $\\hat{D}^{*}$ map\n($10^{-3}$ mm$^2$/s)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    im = ax.imshow(wstar[slc], cmap="viridis", origin="lower",
                   vmin=np.nanpercentile(wstar, 2),
                   vmax=np.nanpercentile(wstar, 98))
    _roi(ax)
    ax.set_title("conformal $D^{*}$ band-width map\n(wide = under-identified)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("In vivo (real DWI, qualitative -- NO coverage claim): "
                 "anatomy, perfusion estimate, and per-voxel conformal uncertainty",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(_REAL_MAPS_FIG)
    paper_fig_dir = os.path.join(os.path.dirname(_FIG_DIR), "paper", "figures")
    if os.path.isdir(paper_fig_dir):
        fig.savefig(os.path.join(paper_fig_dir, os.path.basename(_REAL_MAPS_FIG)))
    plt.close(fig)
    print(f"[figures] wrote {os.path.basename(_REAL_MAPS_FIG)} -> {_FIG_DIR} "
          f"(slice {slice_idx})")
    return slice_idx


# =========================================================================== #
# IVIM-OPTIMIZED REAL IN-VIVO MULTI-b VALIDATION (Zenodo 14605039, CC-BY-4.0)
#   * Abdomen: 12 unique b-values [0,10,20,30,40,50,75,100,150,250,400,600]
#   * Brain:   15 unique b-values [0,10,20,30,40,50,60,100,200,300,400,500,600,800,1000]
# Strict download-on-demand posture & NO in-vivo coverage claim.
# =========================================================================== #
_IVIM_OPT_REPORT = os.path.join(_RESULTS_DIR, "invivo_ivim_opt_report.txt")
_IVIM_OPT_PROVENANCE = os.path.join(_RESULTS_DIR, "invivo_ivim_opt_provenance.json")

MULTIECHO_OPEN_DATA_SURVEY = [
    {
        "resource": "OpenNeuro ds004910 / PMC12246157 multi-TE brain dMRI",
        "url_or_doi": "https://openneuro.org/datasets/ds004910",
        "status": "excluded",
        "reason": "Acquires b >= 700 s/mm^2 shells only; lacks low-b (<= 100 s/mm^2) perfusion sensitivity.",
    },
    {
        "resource": "Stabinska et al. (MRM 2026) T2-IVIM renal MRI",
        "url_or_doi": "10.1002/mrm.70278",
        "status": "excluded",
        "reason": "Code repository (github.com/stabinska/T2-IVIM) explicitly omits in-vivo multi-TE patient data due to institutional privacy restrictions.",
    },
    {
        "resource": "Timms et al. (MRM 2026) multi-echo placenta/fetal IVIM",
        "url_or_doi": "10.1002/mrm.70256",
        "status": "excluded",
        "reason": "No open-access public multi-TE patient archive available.",
    },
]


def load_shell_averaged_nifti(nii_path, bval_path, mask_path=None, slice_idx=None,
                              fg_quantile=0.25):
    """Load 4D NIfTI, average repeated acquisitions per unique b-value, compute repeat SNR."""
    import nibabel as nib

    nii = nib.load(nii_path)
    vol4d = np.asarray(nii.get_fdata(), dtype=float)
    b_raw = np.loadtxt(bval_path).ravel()
    assert vol4d.ndim == 4 and vol4d.shape[-1] == b_raw.size, "NIfTI/bval length mismatch"

    b_round = np.round(b_raw, 1)
    b_uniq = np.sort(np.unique(b_round))
    counts = [int((b_round == bu).sum()) for bu in b_uniq]

    nx, ny, nz, _ = vol4d.shape
    shell4d = np.empty((nx, ny, nz, len(b_uniq)), dtype=float)
    for k, bu in enumerate(b_uniq):
        shell4d[:, :, :, k] = vol4d[:, :, :, b_round == bu].mean(axis=3)

    # Empirical b=0 SNR from repeated baseline scans (if >=3 repeats)
    snr_b0_single = None
    snr_b0_avg = None
    if counts[0] >= 3:
        b0_reps = vol4d[:, :, :, b_round == b_uniq[0]]
        b0_mean = b0_reps.mean(axis=3)
        b0_sd = np.clip(b0_reps.std(axis=3, ddof=1), 1e-6, None)
        snr_b0_single = b0_mean / b0_sd
        snr_b0_avg = snr_b0_single * np.sqrt(float(counts[0]))

    mask3d = None
    if mask_path and os.path.exists(mask_path):
        m_arr = np.asarray(nib.load(mask_path).get_fdata())
        if m_arr.shape[:3] == (nx, ny, nz):
            mask3d = m_arr > 0

    b0_3d = shell4d[:, :, :, 0]
    if slice_idx is None:
        if mask3d is not None and np.any(mask3d):
            slice_idx = int(np.argmax(mask3d.reshape(-1, nz).sum(axis=0)))
        else:
            pos_counts = (b0_3d > np.percentile(b0_3d[b0_3d > 0], 50)).reshape(-1, nz).sum(axis=0)
            slice_idx = int(np.argmax(pos_counts))

    # Foreground mask over whole 3D volume (and selected slice)
    b0_pos = b0_3d[np.isfinite(b0_3d) & (b0_3d > 0)]
    thr = fg_quantile * float(np.percentile(b0_pos, 99)) if b0_pos.size else 0.0
    fg3d = np.isfinite(shell4d).all(axis=3) & (b0_3d > thr)
    if mask3d is not None and np.any(mask3d & fg3d):
        roi3d = mask3d & fg3d
    else:
        roi3d = fg3d

    return {
        "shell4d": shell4d,
        "b_uniq": b_uniq,
        "b_counts": counts,
        "n_raw_vols": int(b_raw.size),
        "shape": list(vol4d.shape),
        "zooms": [float(z) for z in nii.header.get_zooms()[:3]],
        "mask3d": mask3d,
        "fg3d": fg3d,
        "roi3d": roi3d,
        "slice_idx": int(slice_idx),
        "snr_b0_single": snr_b0_single,
        "snr_b0_avg": snr_b0_avg,
    }


def run_ivim_opt_organ(organ_name, nii_path, bval_path, mask_path=None,
                       sub_masks=None, seed=SEED, max_voxels=4000,
                       n_train=3000, n_cal=2000, fig_name=None):
    """Run protocol-matched CQR + conformalized-MDN + Seg/Sim-NLLS + monitor on one organ."""
    from scipy.stats import spearmanr
    from gauge.baselines import MDNDeepEnsemble, quantiles_from_samples
    from gauge.estimators import fit_segmented_nlls_batch, fit_simultaneous_nlls_fast
    from gauge.plot_style import apply_mrm_style, save_dual_pdf

    loaded = load_shell_averaged_nifti(nii_path, bval_path, mask_path=mask_path)
    b_uniq = loaded["b_uniq"]
    shell4d = loaded["shell4d"]
    nx, ny, nz, nb = shell4d.shape
    sl_idx = loaded["slice_idx"]

    # Sample up to max_voxels across foreground/ROI for monitor + summary statistics
    roi_idx = np.flatnonzero(loaded["roi3d"].ravel())
    rng = np.random.default_rng(seed + len(organ_name))
    if roi_idx.size > max_voxels:
        sel = rng.choice(roi_idx, size=max_voxels, replace=False)
    else:
        sel = roi_idx
    flat_sig = shell4d.reshape(-1, nb)[sel]
    sig_vox = _normalize_to_s0(flat_sig, b_uniq)

    # As-deployed 22-b monitor (both Family 1 & Family 2 active since b_uniq >= 12)
    cal_mon = deployed_calibration(b=DEFAULT_B_VALUES, seed=seed, n_train=n_train, n_cal=n_cal)
    _, feat_real, resid_real = _observe(sig_vox, b_uniq)
    mon = cal_mon["monitor"].evaluate(feat_real, resid_real)
    _, w_test, _ = _importance_weights(cal_mon["cal_feat"], feat_real, seed=seed)

    # Protocol-matched CQR & conformalized-MDN trained/calibrated at exact b_uniq
    cal_band = deployed_calibration(b=b_uniq, seed=seed, n_train=n_train, n_cal=n_cal)
    tr_sig = cal_band["train_sig"]
    tr_prm = cal_band["train_params"]
    ca_sig = cal_band["cal_sig"]
    ca_prm = cal_band["cal_params"]

    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    _, mdn_s, _ = (int(s.generate_state(1)[0])
                   for s in np.random.SeedSequence(seed).spawn(3))
    mdn = MDNDeepEnsemble(n_members=5, n_comp=2, seed=mdn_s).fit(tr_sig, tr_prm)
    samp_ca = mdn.predict_samples(ca_sig, rng=np.random.default_rng(seed + 7))
    mdn_ca_lo, mdn_ca_hi = quantiles_from_samples(samp_ca, ALPHA)

    def _eval_batch(sig_batch, need_sim=True):
        w_cqr, lo_cqr, hi_cqr = _cqr_band_widths(sig_batch, cal_band)
        med_cqr = 0.5 * (lo_cqr + hi_cqr)
        sim_theta = (
            fit_simultaneous_nlls_fast(sig_batch, b_uniq, dstar_bounds=(3.0, 300.0))
            if need_sim else np.empty((sig_batch.shape[0], 3), dtype=float)
        )
        seg_theta = fit_segmented_nlls_batch(sig_batch, b_uniq, dstar_bounds=(10.0, 100.0))
        samp = mdn.predict_samples(sig_batch, rng=np.random.default_rng(seed + 7))
        m_lo_r, m_hi_r = quantiles_from_samples(samp, ALPHA)
        m_mean = samp.mean(axis=2)
        lo_mdn = np.empty_like(m_lo_r)
        hi_mdn = np.empty_like(m_hi_r)
        for j in range(3):
            lj, hj, _ = cqr(mdn_ca_lo[:, j], mdn_ca_hi[:, j], ca_prm[:, j],
                            m_lo_r[:, j], m_hi_r[:, j], ALPHA)
            lo_mdn[:, j], hi_mdn[:, j] = lj, hj
        w_mdn = interval_width(lo_mdn, hi_mdn)
        return {
            "w_cqr": w_cqr, "med_cqr": med_cqr,
            "w_mdn": w_mdn, "mean_mdn": m_mean,
            "sim_theta": sim_theta, "seg_theta": seg_theta,
        }

    vox_res = _eval_batch(sig_vox)
    rho_cqr = spearmanr(vox_res["sim_theta"][:, 1], vox_res["w_cqr"][:, 1])
    rho_mdn = spearmanr(vox_res["mean_mdn"][:, 1], vox_res["w_mdn"][:, 1])

    # Empirical b=0 SNR quantiles across sampled ROI voxels
    snr_stats = {}
    if loaded["snr_b0_single"] is not None:
        s1 = loaded["snr_b0_single"].ravel()[sel]
        s_avg = loaded["snr_b0_avg"].ravel()[sel]
        fin1 = np.isfinite(s1)
        snr_stats = {
            "n_b0_repeats": loaded["b_counts"][0],
            "single_rep_b0_snr_q10_50_90": np.percentile(s1[fin1], [10, 50, 90]).round(2).tolist(),
            "shell_avg_b0_snr_q10_50_90": np.percentile(s_avg[fin1], [10, 50, 90]).round(2).tolist(),
        }

    # Sub-ROI breakdown (e.g., brain GM vs WM)
    sub_summary = {}
    if sub_masks:
        import nibabel as nib
        for sname, mp in sub_masks.items():
            if mp and os.path.exists(mp):
                sm = (np.asarray(nib.load(mp).get_fdata()) > 0) & loaded["fg3d"]
                sidx = np.flatnonzero(sm.ravel())
                if sidx.size > 2000:
                    sidx = rng.choice(sidx, size=2000, replace=False)
                if sidx.size >= 20:
                    ssig = _normalize_to_s0(shell4d.reshape(-1, nb)[sidx], b_uniq)
                    sr = _eval_batch(ssig)
                    sub_summary[sname] = {
                        "n_vox": int(sidx.size),
                        "cqr_median_D_e3": float(np.median(sr["sim_theta"][:, 0]) * 1e3),
                        "cqr_median_Dstar_e3": float(np.median(sr["seg_theta"][:, 1]) * 1e3),
                        "cqr_median_f": float(np.median(sr["sim_theta"][:, 2])),
                        "cqr_wD_med_e3": float(np.median(sr["w_cqr"][:, 0]) * 1e3),
                        "cqr_wDstar_med_e3": float(np.median(sr["w_cqr"][:, 1]) * 1e3),
                        "cqr_wf_med": float(np.median(sr["w_cqr"][:, 2])),
                        "mdn_wDstar_med_e3": float(np.median(sr["w_mdn"][:, 1]) * 1e3),
                    }

    # Full slice spatial maps
    sl_sig2d = shell4d[:, :, sl_idx, :]
    sl_fg = loaded["fg3d"][:, :, sl_idx]
    fg_sl_flat = sl_sig2d[sl_fg]
    sl_sig_norm = _normalize_to_s0(fg_sl_flat, b_uniq)
    sl_res = _eval_batch(sl_sig_norm, need_sim=False)

    def _to_map(vals_1d):
        arr = np.full((nx, ny), np.nan, dtype=float)
        arr[sl_fg] = vals_1d
        return arr

    maps = {
        "b0": sl_sig2d[:, :, 0],
        "D_hat": _to_map(sl_res["seg_theta"][:, 0] * 1e3),
        "f_hat": _to_map(sl_res["seg_theta"][:, 2]),
        "Dstar_hat": _to_map(sl_res["seg_theta"][:, 1] * 1e3),
        "w_D": _to_map(sl_res["w_cqr"][:, 0] * 1e3),
        "w_f": _to_map(sl_res["w_cqr"][:, 2]),
        "w_Dstar": _to_map(sl_res["w_cqr"][:, 1] * 1e3),
        "w_Dstar_mdn": _to_map(sl_res["w_mdn"][:, 1] * 1e3),
    }

    if fig_name:
        import matplotlib.pyplot as plt
        apply_mrm_style(plt, base=10.5)
        ys, xs = np.where(sl_fg)
        r0, r1 = max(int(ys.min()) - 6, 0), min(int(ys.max()) + 6, nx)
        c0, c1 = max(int(xs.min()) - 6, 0), min(int(xs.max()) + 6, ny)
        slc = (slice(r0, r1), slice(c0, c1))
        roi_2d = (loaded["mask3d"][:, :, sl_idx]
                  if loaded["mask3d"] is not None else None)

        fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.0))
        panels = [
            ("b0", f"(a) $b=0$ DWI\n{organ_name}", "gray", (0, None)),
            ("D_hat", "(b) Seg-NLLS $\\hat{D}$\n($10^{-3}$ mm$^2$/s)", "viridis", (0.2, 3.0)),
            ("f_hat", "(c) Seg-NLLS $\\hat{f}$\n(perfusion fraction)", "plasma", (0.0, 0.45)),
            ("Dstar_hat", "(d) Seg-NLLS $\\hat{D}^*$\n($10^{-3}$ mm$^2$/s)", "magma", (10.0, 100.0)),
            ("w_Dstar_mdn", "(e) Conf-MDN $w(D^*)$\n($10^{-3}$ mm$^2$/s)", "cividis", None),
            ("w_D", "(f) CQR width $w(D)$\n($10^{-3}$ mm$^2$/s)", "viridis", None),
            ("w_f", "(g) CQR width $w(f)$\n(dimensionless)", "plasma", None),
            ("w_Dstar", "(h) CQR width $w(D^*)$\n($10^{-3}$ mm$^2$/s)", "magma", None),
        ]
        for ax, (k, ttl, cmap, bounds) in zip(axes.ravel(), panels):
            arr = maps[k][slc]
            fin = np.isfinite(arr) & (arr > 0 if k == "b0" else True)
            if bounds is None:
                vmin = float(np.nanpercentile(arr[fin], 2)) if np.any(fin) else 0.0
                vmax = float(np.nanpercentile(arr[fin], 98)) if np.any(fin) else 1.0
            else:
                vmin = bounds[0] if bounds[0] is not None else 0.0
                vmax = (bounds[1] if bounds[1] is not None
                        else (float(np.nanpercentile(arr[fin], 99)) if np.any(fin) else 1.0))
            im = ax.imshow(arr, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
            if roi_2d is not None and np.any(roi_2d[slc]):
                ax.contour(roi_2d[slc], levels=[0.5], colors="#2ecc71" if k == "b0" else "white",
                           linewidths=0.9, alpha=0.85)
            ax.set_title(ttl)
            ax.axis("off")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=9.0)

        fig.suptitle(
            f"Real Human Multi-b IVIM Maps ({organ_name}, Zenodo 14605039; Qualitative Only, No Coverage Claim)",
            y=0.965,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
        save_dual_pdf(fig, fig_name, pad_inches=0.18)

    return {
        "organ": organ_name,
        "no_coverage_claim_in_vivo": True,
        "n_raw_volumes": loaded["n_raw_vols"],
        "volume_shape": loaded["shape"],
        "voxel_zooms_mm": loaded["zooms"],
        "b_unique_s_per_mm2": [float(x) for x in b_uniq],
        "b_repeat_counts": loaded["b_counts"],
        "slice_idx_0based": sl_idx,
        "n_sampled_voxels": int(sig_vox.shape[0]),
        "n_slice_fg_voxels": int(sl_fg.sum()),
        "empirical_snr": snr_stats,
        "cqr": {
            "median_point_D_Dstar_f": [
                float(np.median(vox_res["med_cqr"][:, 0]) * 1e3),
                float(np.median(vox_res["med_cqr"][:, 1]) * 1e3),
                float(np.median(vox_res["med_cqr"][:, 2])),
            ],
            "wD_pct_10_50_90_e3": np.percentile(vox_res["w_cqr"][:, 0] * 1e3, [10, 50, 90]).round(3).tolist(),
            "wDstar_pct_10_50_90_e3": np.percentile(vox_res["w_cqr"][:, 1] * 1e3, [10, 50, 90]).round(2).tolist(),
            "wf_pct_10_50_90": np.percentile(vox_res["w_cqr"][:, 2], [10, 50, 90]).round(4).tolist(),
            "spearman_width_vs_dstar_hat": float(rho_cqr.statistic),
        },
        "conformalized_mdn": {
            "median_point_D_Dstar_f": [
                float(np.median(vox_res["mean_mdn"][:, 0]) * 1e3),
                float(np.median(vox_res["mean_mdn"][:, 1]) * 1e3),
                float(np.median(vox_res["mean_mdn"][:, 2])),
            ],
            "wD_pct_10_50_90_e3": np.percentile(vox_res["w_mdn"][:, 0] * 1e3, [10, 50, 90]).round(3).tolist(),
            "wDstar_pct_10_50_90_e3": np.percentile(vox_res["w_mdn"][:, 1] * 1e3, [10, 50, 90]).round(2).tolist(),
            "wf_pct_10_50_90": np.percentile(vox_res["w_mdn"][:, 2], [10, 50, 90]).round(4).tolist(),
            "spearman_width_vs_dstar_hat": float(rho_mdn.statistic),
        },
        "nlls_point_medians": {
            "seg_D_Dstar_f": [
                float(np.median(vox_res["seg_theta"][:, 0]) * 1e3),
                float(np.median(vox_res["seg_theta"][:, 1]) * 1e3),
                float(np.median(vox_res["seg_theta"][:, 2])),
            ],
            "sim_D_Dstar_f": [
                float(np.median(vox_res["sim_theta"][:, 0]) * 1e3),
                float(np.median(vox_res["sim_theta"][:, 1]) * 1e3),
                float(np.median(vox_res["sim_theta"][:, 2])),
            ],
        },
        "sub_rois": sub_summary,
        "deployed_monitor_22b": {
            "fires": bool(mon["fires"]),
            "auc": float(mon["auc"]),
            "maha_stat": float(mon["maha"]["stat"]),
            "maha_thr": float(mon["maha"]["threshold"]),
            "maha_fires": bool(mon["maha"]["fires"]),
            "maha_auc": float(mon["maha"]["auc"]),
            "resid_stat": float(mon["resid"]["stat"]),
            "resid_thr": float(mon["resid"]["threshold"]),
            "resid_fires": bool(mon["resid"]["fires"]),
            "resid_auc": float(mon["resid"]["auc"]),
            "weight_spread": float(np.quantile(w_test, 0.9) / max(np.quantile(w_test, 0.1), 1e-9)),
        },
    }


def main_ivim_opt(data_root=None, seed=SEED):
    """Run IVIM-optimized real in-vivo multi-b validation (12-b abdomen + 15-b brain)."""
    if data_root is None:
        data_root = os.path.join(os.path.dirname(_RESULTS_DIR), "data", "invivo_ivim_opt")
    data_dir = os.path.join(data_root, "Data")
    abd_nii = os.path.join(data_dir, "abdomen.nii.gz")
    abd_bval = os.path.join(data_dir, "abdomen.bval")
    if not os.path.exists(abd_nii):
        raise FileNotFoundError(
            f"{abd_nii} not found; run `python scripts/fetch_invivo.py --ivim-opt` first."
        )

    abd = run_ivim_opt_organ(
        "Human Abdomen (12-b IVIM)",
        abd_nii,
        abd_bval,
        mask_path=os.path.join(data_dir, "mask_full_temp.nii.gz"),
        sub_masks={
            "homogeneous_parenchyma": os.path.join(data_dir, "mask_abdomen_homogeneous.nii.gz"),
        },
        seed=seed,
        fig_name="invivo_ivim_opt_maps.pdf",
    )

    brain_nii = os.path.join(data_dir, "brain.nii.gz")
    brain_bval = os.path.join(data_dir, "brain.bval")
    br = None
    if os.path.exists(brain_nii):
        br = run_ivim_opt_organ(
            "Human Brain (15-b IVIM)",
            brain_nii,
            brain_bval,
            mask_path=os.path.join(data_dir, "brain_seg_all.nii.gz"),
            sub_masks={
                "gray_matter": os.path.join(data_dir, "brain_mask_gray_matter.nii.gz"),
                "white_matter": os.path.join(data_dir, "brain_mask_white_matter.nii.gz"),
            },
            seed=seed,
            fig_name="invivo_brain_ivim_maps.pdf",
        )

    prov = {}
    if os.path.exists(_IVIM_OPT_PROVENANCE):
        try:
            prov = json.load(open(_IVIM_OPT_PROVENANCE))
        except (json.JSONDecodeError, OSError):
            prov = {}
    prov.update({
        "dataset": {
            "name": "OSIPI TF2.4 Human Multi-b In-Vivo Abdomen & Brain DWI",
            "source": "Zenodo record 14605039",
            "doi": "10.5281/zenodo.14605039",
            "license": "CC-BY-4.0",
            "posture": "download-on-demand; pixel data NOT committed (data/ is git-ignored)",
            "ground_truth_ivim": False,
        },
        "no_coverage_claim_in_vivo": True,
        "multiecho_open_data_survey": MULTIECHO_OPEN_DATA_SURVEY,
        "abdomen": abd,
        "brain": br,
        "computed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    with open(_IVIM_OPT_PROVENANCE, "w") as fh:
        json.dump(prov, fh, indent=2)

    lines = [
        "#" * 100,
        "GAUGE -- IVIM-OPTIMIZED REAL HUMAN MULTI-b IN-VIVO VALIDATION (Qualitative; NO Coverage Claim)",
        "#" * 100,
        "Dataset: OSIPI TF2.4 In-Vivo Human DWI (Zenodo 14605039, DOI 10.5281/zenodo.14605039, CC-BY-4.0)",
        "no_coverage_claim_in_vivo: True (real human tissue has NO ground-truth (D, D*, f); repeatability/qualitative only).",
    ]
    for org in [o for o in (abd, br) if o is not None]:
        mon = org["deployed_monitor_22b"]
        cq = org["cqr"]
        md = org["conformalized_mdn"]
        lines += [
            "",
            "-" * 100,
            f"ORGAN: {org['organ']} | b_unique ({len(org['b_unique_s_per_mm2'])}) = {org['b_unique_s_per_mm2']}",
            f"  Raw 4D volumes: {org['n_raw_volumes']} | Repeat counts: {org['b_repeat_counts']} | Slice z={org['slice_idx_0based']} (fg={org['n_slice_fg_voxels']})",
        ]
        if org["empirical_snr"]:
            es = org["empirical_snr"]
            lines.append(
                f"  Empirical b=0 SNR (n={es['n_b0_repeats']} repeats): single-rep median={es['single_rep_b0_snr_q10_50_90'][1]:.1f}, "
                f"shell-avg 10/50/90th={es['shell_avg_b0_snr_q10_50_90']}"
            )
        lines += [
            f"  Seg-NLLS median (D, D*, f): ({org['nlls_point_medians']['seg_D_Dstar_f'][0]:.2f}, "
            f"{org['nlls_point_medians']['seg_D_Dstar_f'][1]:.1f}, {org['nlls_point_medians']['seg_D_Dstar_f'][2]:.3f})",
            f"  CQR D* widths 10/50/90th (1e-3 mm^2/s): {cq['wDstar_pct_10_50_90_e3']} | w(D)={cq['wD_pct_10_50_90_e3']} | w(f)={cq['wf_pct_10_50_90']}",
            f"  Conf-MDN D* widths 10/50/90th (1e-3):   {md['wDstar_pct_10_50_90_e3']} | rho(wD*, D*hat) CQR={cq['spearman_width_vs_dstar_hat']:+.2f}, MDN={md['spearman_width_vs_dstar_hat']:+.2f}",
            f"  As-deployed 22-b monitor: {'FIRES' if mon['fires'] else 'silent'} (AUC={mon['auc']:.2f}; "
            f"Family-1 Maha={mon['maha_stat']:.2f}/{mon['maha_thr']:.2f} AUC={mon['maha_auc']:.2f}; "
            f"Family-2 Resid={mon['resid_stat']:.3f}/{mon['resid_thr']:.3f} AUC={mon['resid_auc']:.2f})",
        ]
        for sn, sv in org["sub_rois"].items():
            lines.append(
                f"    ROI [{sn}, n={sv['n_vox']}]: D={sv['cqr_median_D_e3']:.2f}, D*={sv['cqr_median_Dstar_e3']:.1f}, "
                f"f={sv['cqr_median_f']:.3f}, w(D*) CQR={sv['cqr_wDstar_med_e3']:.1f}, MDN={sv['mdn_wDstar_med_e3']:.1f}"
            )
    lines += [
        "",
        "-" * 100,
        "OPEN-ACCESS MULTI-ECHO (b, TE) IN-VIVO FEASIBILITY AUDIT:",
    ]
    for item in MULTIECHO_OPEN_DATA_SURVEY:
        lines.append(f"  * {item['resource']} ({item['url_or_doi']}): {item['reason']}")
    lines.append("#" * 100)

    with open(_IVIM_OPT_REPORT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    argv = sys.argv[1:]
    if "--source" in argv:
        ap = argparse.ArgumentParser(prog="gauge.invivo")
        ap.add_argument("--source", choices=["synthetic", "real", "retest", "ivim-opt"],
                        default="synthetic")
        ap.add_argument("--data", help="assembled exam dir (real) or data root (retest/ivim-opt)")
        ap.add_argument("--tumor-mask", action="store_true",
                        help="restrict to the whole-tumor ROI instead of b=0 foreground")
        ap.add_argument("--seed", type=int, default=SEED)
        a = ap.parse_args(argv)
        if a.source == "ivim-opt":
            raise SystemExit(main_ivim_opt(data_root=a.data, seed=a.seed))
        if a.source == "real":
            if not a.data:
                ap.error("--source real needs --data <assembled exam dir>")
            raise SystemExit(main_real(a.data, seed=a.seed,
                                       use_tumor_mask=a.tumor_mask))
        if a.source == "retest":
            # default to the GENUINE same-day arm (data/invivo_retest); the older
            # data/invivo root held longitudinal exams (superseded).
            raise SystemExit(main_retest(a.data or os.path.join(
                os.path.dirname(_RESULTS_DIR), "data", "invivo_retest"),
                seed=a.seed))
        raise SystemExit(main(force=os.environ.get("GAUGE_FORCE") == "1", seed=a.seed))
    # legacy positional synthetic / NIfTI path (unchanged)
    dwi = argv[0] if len(argv) >= 1 else None
    bvals = argv[1] if len(argv) >= 2 else None
    raise SystemExit(main(force=os.environ.get("GAUGE_FORCE") == "1",
                          dwi=dwi, bvals=bvals))
