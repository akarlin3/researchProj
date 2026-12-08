"""Offline deterministic CP2b public-benchmark empirical validation for Tracer.

Evaluates AIF substitution (patient-specific vascular AIF vs. aligned Parker population AIF)
and temporal decimation (1x / 2x / 4x / 6x) on:
  1. TCIA QIN-BREAST real human 3T breast DCE-MRI (4 patients, 32 enhancing tumor ROIs)
  2. Zenodo QIBA v10 Tofts 3T SPGR DCE-MRI Digital Reference Object (30 ground-truth patches)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import wilcoxon

from .aif_aliasing import compute_payload_sha256
from .data_loader import DEFAULT_CACHE_DIR, load_benchmark_snapshot
from .pk_forward import PKParams, extended_tofts_concentration, parker_population_aif


def _fit_pk_general(
    t_s: np.ndarray,
    ct_mm: np.ndarray,
    cp_mm: np.ndarray,
    fit_vp: bool = True,
    ve_lower: float = 0.02,
) -> tuple[float, float, float, float]:
    """Bounded trust-region NLS fit on arbitrary (possibly non-uniform) temporal grid t_s."""
    if fit_vp:
        def resid(theta: np.ndarray) -> np.ndarray:
            return (
                extended_tofts_concentration(
                    t_s, cp_mm, PKParams(float(theta[0]), float(theta[1]), float(theta[2]))
                )
                - ct_mm
            )

        res = least_squares(
            resid,
            x0=np.array([0.20, 0.30, 0.03], dtype=np.float64),
            bounds=([1e-4, ve_lower, 0.0], [2.5, 0.95, 0.35]),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=300,
        )
        ktrans, ve, vp = float(res.x[0]), float(res.x[1]), float(res.x[2])
    else:
        def resid(theta: np.ndarray) -> np.ndarray:
            return (
                extended_tofts_concentration(
                    t_s, cp_mm, PKParams(float(theta[0]), float(theta[1]), 0.0)
                )
                - ct_mm
            )

        res = least_squares(
            resid,
            x0=np.array([0.15, 0.25], dtype=np.float64),
            bounds=([1e-4, ve_lower], [2.5, 0.95]),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=300,
        )
        ktrans, ve, vp = float(res.x[0]), float(res.x[1]), 0.0

    pred = extended_tofts_concentration(t_s, cp_mm, PKParams(ktrans, ve, vp))
    ss_res = float(np.sum((ct_mm - pred) ** 2))
    ss_tot = float(np.sum((ct_mm - float(np.mean(ct_mm))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return ktrans, ve, vp, r2


def _bootstrap_median_ci(
    vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> tuple[float, float, float]:
    """Deterministic paired bootstrap percentile 95% CI for the sample median."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(np.median(arr)), float(lo), float(hi)


def _paired_shift_summary(
    ref_vals: np.ndarray,
    test_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Summarize paired relative shifts (%), bootstrap 95% CIs, and Wilcoxon signed-rank test."""
    ref = np.asarray(ref_vals, dtype=np.float64)
    test = np.asarray(test_vals, dtype=np.float64)
    signed_pct = 100.0 * (test - ref) / ref
    abs_pct = np.abs(signed_pct)

    s_med, s_lo, s_hi = _bootstrap_median_ci(signed_pct, rng, n_boot=n_boot)
    a_med, a_lo, a_hi = _bootstrap_median_ci(abs_pct, rng, n_boot=n_boot)
    diff = test - ref
    if np.allclose(diff, 0.0):
        w_stat, p_val = 0.0, 1.0
    else:
        w_res = wilcoxon(diff, alternative="two-sided", method="auto")
        w_stat = float(w_res.statistic)
        p_val = float(w_res.pvalue)

    return {
        "signed_median_pct": round(s_med, 2),
        "signed_ci95_lo": round(s_lo, 2),
        "signed_ci95_hi": round(s_hi, 2),
        "signed_mean_pct": round(float(np.mean(signed_pct)), 2),
        "abs_median_pct": round(a_med, 2),
        "abs_ci95_lo": round(a_lo, 2),
        "abs_ci95_hi": round(a_hi, 2),
        "abs_mean_pct": round(float(np.mean(abs_pct)), 2),
        "wilcoxon_W": round(w_stat, 1),
        "wilcoxon_p": float(f"{p_val:.4e}"),
    }


def _qiba_error_summary(
    true_vals: np.ndarray,
    est_vals: np.ndarray,
    baseline_abs_err_pct: np.ndarray | None,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Summarize ground-truth recovery errors (%) on QIBA v10 DRO patches."""
    true_arr = np.asarray(true_vals, dtype=np.float64)
    est_arr = np.asarray(est_vals, dtype=np.float64)
    signed_pct = 100.0 * (est_arr - true_arr) / true_arr
    abs_pct = np.abs(signed_pct)

    s_med, s_lo, s_hi = _bootstrap_median_ci(signed_pct, rng, n_boot=n_boot)
    a_med, a_lo, a_hi = _bootstrap_median_ci(abs_pct, rng, n_boot=n_boot)

    out: dict[str, float] = {
        "signed_median_pct": round(s_med, 2),
        "signed_ci95_lo": round(s_lo, 2),
        "signed_ci95_hi": round(s_hi, 2),
        "signed_mean_pct": round(float(np.mean(signed_pct)), 2),
        "abs_median_pct": round(a_med, 2),
        "abs_ci95_lo": round(a_lo, 2),
        "abs_ci95_hi": round(a_hi, 2),
        "abs_mean_pct": round(float(np.mean(abs_pct)), 2),
    }
    if baseline_abs_err_pct is not None:
        diff = abs_pct - baseline_abs_err_pct
        if np.allclose(diff, 0.0):
            w_stat, p_val = 0.0, 1.0
        else:
            w_res = wilcoxon(diff, alternative="two-sided", method="auto")
            w_stat = float(w_res.statistic)
            p_val = float(w_res.pvalue)
        out["wilcoxon_vs_native_W"] = round(w_stat, 1)
        out["wilcoxon_vs_native_p"] = float(f"{p_val:.4e}")
    return out


def run_empirical_study(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run deterministic offline CP2b empirical validation on cached TCIA + QIBA benchmarks."""
    snapshot = load_benchmark_snapshot(cache_dir)
    rng = np.random.default_rng(np.random.PCG64(seed))

    # ------------------------------------------------------------------
    # Part 1: Real Human Clinical TCIA QIN-BREAST (4 patients, 32 ROIs)
    # ------------------------------------------------------------------
    et_vasc_list: list[tuple[float, float, float, float]] = []
    et_park_list: list[tuple[float, float, float, float]] = []
    st_vasc_list: list[tuple[float, float, float]] = []
    st_park_list: list[tuple[float, float, float]] = []
    et_dec2_list: list[tuple[float, float, float]] = []
    et_dec4_list: list[tuple[float, float, float]] = []
    st_dec2_list: list[tuple[float, float]] = []
    st_dec4_list: list[tuple[float, float]] = []

    per_roi_records: list[dict[str, Any]] = []
    patient_summaries: list[dict[str, Any]] = []
    showcase_patient: dict[str, Any] | None = None

    for pat in snapshot.clinical_patients:
        t_s = pat.t_s
        cp_vasc = pat.cp_vasc_mm
        pk_idx = int(np.argmax(cp_vasc))
        # Align Parker first-pass peak (bat + 10.23s) to detected clinical bolus peak
        bat_aligned_s = float(t_s[pk_idx] - 10.23)
        cp_parker = parker_population_aif(t_s, bat_s=bat_aligned_s)

        # Temporal decimation preserving 3 pre-contrast baseline frames (0, 1, 2)
        idx2 = np.concatenate([np.array([0, 1, 2]), np.arange(3, len(t_s), 2)])
        idx4 = np.concatenate([np.array([0, 1, 2]), np.arange(3, len(t_s), 4)])

        pat_et_k_v, pat_et_k_p, pat_st_k_v, pat_st_k_p = [], [], [], []
        for r_idx in range(pat.ct_rois_mm.shape[0]):
            ct = pat.ct_rois_mm[r_idx]
            kv, vev, vpv, r2v = _fit_pk_general(t_s, ct, cp_vasc, fit_vp=True, ve_lower=0.02)
            kp, vep, vpp, r2p = _fit_pk_general(t_s, ct, cp_parker, fit_vp=True, ve_lower=0.02)
            ksv, vesv, _, r2sv = _fit_pk_general(t_s, ct, cp_vasc, fit_vp=False, ve_lower=0.02)
            ksp, vesp, _, r2sp = _fit_pk_general(t_s, ct, cp_parker, fit_vp=False, ve_lower=0.02)

            k2, ve2, vp2, _ = _fit_pk_general(
                t_s[idx2], ct[idx2], cp_vasc[idx2], fit_vp=True, ve_lower=0.02
            )
            k4, ve4, vp4, _ = _fit_pk_general(
                t_s[idx4], ct[idx4], cp_vasc[idx4], fit_vp=True, ve_lower=0.02
            )
            ks2, ves2, _, _ = _fit_pk_general(
                t_s[idx2], ct[idx2], cp_vasc[idx2], fit_vp=False, ve_lower=0.02
            )
            ks4, ves4, _, _ = _fit_pk_general(
                t_s[idx4], ct[idx4], cp_vasc[idx4], fit_vp=False, ve_lower=0.02
            )

            et_vasc_list.append((kv, vev, vpv, r2v))
            et_park_list.append((kp, vep, vpp, r2p))
            st_vasc_list.append((ksv, vesv, r2sv))
            st_park_list.append((ksp, vesp, r2sp))
            et_dec2_list.append((k2, ve2, vp2))
            et_dec4_list.append((k4, ve4, vp4))
            st_dec2_list.append((ks2, ves2))
            st_dec4_list.append((ks4, ves4))

            pat_et_k_v.append(kv)
            pat_et_k_p.append(kp)
            pat_st_k_v.append(ksv)
            pat_st_k_p.append(ksp)

            per_roi_records.append(
                {
                    "patient_id": pat.patient_id,
                    "roi_index": int(r_idx),
                    "et_vasc_ktrans": round(kv, 4),
                    "et_vasc_ve": round(vev, 4),
                    "et_vasc_vp": round(vpv, 4),
                    "et_vasc_r2": round(r2v, 4),
                    "et_parker_ktrans": round(kp, 4),
                    "et_parker_ve": round(vep, 4),
                    "et_parker_vp": round(vpp, 4),
                    "st_vasc_ktrans": round(ksv, 4),
                    "st_parker_ktrans": round(ksp, 4),
                    "et_dec2_ktrans": round(k2, 4),
                    "et_dec4_ktrans": round(k4, 4),
                    "et_parker_ktrans_shift_pct": round(100.0 * (kp - kv) / kv, 2),
                    "et_parker_ve_shift_pct": round(100.0 * (vep - vev) / vev, 2),
                    "st_parker_ktrans_shift_pct": round(100.0 * (ksp - ksv) / ksv, 2),
                    "et_dec2_ktrans_shift_pct": round(100.0 * (k2 - kv) / kv, 2),
                    "et_dec4_ktrans_shift_pct": round(100.0 * (k4 - kv) / kv, 2),
                }
            )

        patient_summaries.append(
            {
                "patient_id": pat.patient_id,
                "series_instance_uid": pat.series_uid,
                "n_rois": int(pat.ct_rois_mm.shape[0]),
                "median_dt_s": round(float(np.median(np.diff(t_s))), 2),
                "cp_vasc_peak_mm": round(float(cp_vasc.max()), 3),
                "bat_aligned_s": round(bat_aligned_s, 2),
                "et_median_ktrans_vasc": round(float(np.median(pat_et_k_v)), 4),
                "et_median_ktrans_parker": round(float(np.median(pat_et_k_p)), 4),
                "st_median_ktrans_vasc": round(float(np.median(pat_st_k_v)), 4),
                "st_median_ktrans_parker": round(float(np.median(pat_st_k_p)), 4),
            }
        )

        # Store representative patient QIN-BREAST-01-0050 for Figure 4a
        if pat.patient_id == "QIN-BREAST-01-0050":
            ct_rep = pat.ct_rois_mm[0]
            kv0, vev0, vpv0, _ = _fit_pk_general(t_s, ct_rep, cp_vasc, fit_vp=True)
            kp0, vep0, vpp0, _ = _fit_pk_general(t_s, ct_rep, cp_parker, fit_vp=True)
            fit_vasc = extended_tofts_concentration(t_s, cp_vasc, PKParams(kv0, vev0, vpv0))
            fit_park = extended_tofts_concentration(t_s, cp_parker, PKParams(kp0, vep0, vpp0))
            t_dense = np.linspace(0.0, float(t_s[-1]), 300)
            cp_park_dense = parker_population_aif(t_dense, bat_s=bat_aligned_s)
            showcase_patient = {
                "patient_id": pat.patient_id,
                "t_s": [round(float(x), 2) for x in t_s],
                "cp_vasc_mm": [round(float(x), 4) for x in cp_vasc],
                "cp_parker_sampled_mm": [round(float(x), 4) for x in cp_parker],
                "t_dense_s": [round(float(x), 2) for x in t_dense],
                "cp_parker_dense_mm": [round(float(x), 4) for x in cp_park_dense],
                "ct_roi0_mm": [round(float(x), 4) for x in ct_rep],
                "ct_fit_vasc_mm": [round(float(x), 4) for x in fit_vasc],
                "ct_fit_parker_mm": [round(float(x), 4) for x in fit_park],
                "ct_mean_mm": [round(float(x), 4) for x in pat.ct_rois_mm.mean(axis=0)],
                "ct_sd_mm": [round(float(x), 4) for x in pat.ct_rois_mm.std(axis=0)],
            }

    et_v = np.asarray(et_vasc_list, dtype=np.float64)
    et_p = np.asarray(et_park_list, dtype=np.float64)
    st_v = np.asarray(st_vasc_list, dtype=np.float64)
    st_p = np.asarray(st_park_list, dtype=np.float64)
    et_2 = np.asarray(et_dec2_list, dtype=np.float64)
    et_4 = np.asarray(et_dec4_list, dtype=np.float64)
    st_2 = np.asarray(st_dec2_list, dtype=np.float64)
    st_4 = np.asarray(st_dec4_list, dtype=np.float64)

    qin_comparisons = {
        "et_parker_vs_vasc_ktrans": _paired_shift_summary(et_v[:, 0], et_p[:, 0], rng, n_boot),
        "et_parker_vs_vasc_ve": _paired_shift_summary(et_v[:, 1], et_p[:, 1], rng, n_boot),
        "st_parker_vs_vasc_ktrans": _paired_shift_summary(st_v[:, 0], st_p[:, 0], rng, n_boot),
        "st_parker_vs_vasc_ve": _paired_shift_summary(st_v[:, 1], st_p[:, 1], rng, n_boot),
        "et_dec2_vs_1x_ktrans": _paired_shift_summary(et_v[:, 0], et_2[:, 0], rng, n_boot),
        "et_dec2_vs_1x_ve": _paired_shift_summary(et_v[:, 1], et_2[:, 1], rng, n_boot),
        "et_dec4_vs_1x_ktrans": _paired_shift_summary(et_v[:, 0], et_4[:, 0], rng, n_boot),
        "et_dec4_vs_1x_ve": _paired_shift_summary(et_v[:, 1], et_4[:, 1], rng, n_boot),
        "st_dec2_vs_1x_ktrans": _paired_shift_summary(st_v[:, 0], st_2[:, 0], rng, n_boot),
        "st_dec4_vs_1x_ktrans": _paired_shift_summary(st_v[:, 0], st_4[:, 0], rng, n_boot),
    }

    # ------------------------------------------------------------------
    # Part 2: Zenodo QIBA v10 Tofts 3T SPGR DRO (30 ground-truth patches)
    # ------------------------------------------------------------------
    qiba = snapshot.qiba_dro
    t_q = qiba.t_s
    cp_q = qiba.cp_mm
    pk_q_s = float(t_q[int(np.argmax(cp_q))])
    bat_q_s = pk_q_s - 10.23
    cp_q_parker = parker_population_aif(t_q, bat_s=bat_q_s)

    qiba_regimes_spec = (
        ("native_0p5s_qiba_aif", 1, 0.5, False, "Native (0.5 s, QIBA AIF)"),
        ("ref_2p5s_qiba_aif", 5, 2.5, False, "1x Clinical (2.5 s, QIBA AIF)"),
        ("dec2_5p0s_qiba_aif", 10, 5.0, False, "2x Decim. (5.0 s, QIBA AIF)"),
        ("dec4_10p0s_qiba_aif", 20, 10.0, False, "4x Decim. (10.0 s, QIBA AIF)"),
        ("dec6_15p0s_qiba_aif", 30, 15.0, False, "6x Decim. (15.0 s, QIBA AIF)"),
        ("native_0p5s_parker_aif", 1, 0.5, True, "Native (0.5 s, Parker AIF)"),
        ("dec2_5p0s_parker_aif", 10, 5.0, True, "2x Decim. (5.0 s, Parker AIF)"),
        ("dec4_10p0s_parker_aif", 20, 10.0, True, "4x Decim. (10.0 s, Parker AIF)"),
    )

    qiba_results: dict[str, dict[str, Any]] = {}
    native_abs_k_err: np.ndarray | None = None
    native_abs_ve_err: np.ndarray | None = None

    for key_name, stride, dt_val, use_parker, label in qiba_regimes_spec:
        idx = np.arange(0, len(t_q), stride)
        cp_sub = cp_q_parker[idx] if use_parker else cp_q[idx]
        t_sub = t_q[idx]

        k_est = np.empty(len(qiba.ktrans_true_per_min), dtype=np.float64)
        ve_est = np.empty(len(qiba.ve_true), dtype=np.float64)
        for p_idx in range(len(qiba.ktrans_true_per_min)):
            ct_sub = qiba.ct_patches_mm[p_idx, idx]
            kh, veh, _, _ = _fit_pk_general(t_sub, ct_sub, cp_sub, fit_vp=False, ve_lower=0.002)
            k_est[p_idx] = kh
            ve_est[p_idx] = veh

        abs_k_err = np.abs(100.0 * (k_est - qiba.ktrans_true_per_min) / qiba.ktrans_true_per_min)
        abs_ve_err = np.abs(100.0 * (ve_est - qiba.ve_true) / qiba.ve_true)
        if key_name == "native_0p5s_qiba_aif":
            native_abs_k_err = abs_k_err.copy()
            native_abs_ve_err = abs_ve_err.copy()
            k_sum = _qiba_error_summary(qiba.ktrans_true_per_min, k_est, None, rng, n_boot)
            ve_sum = _qiba_error_summary(qiba.ve_true, ve_est, None, rng, n_boot)
        else:
            k_sum = _qiba_error_summary(
                qiba.ktrans_true_per_min, k_est, native_abs_k_err, rng, n_boot
            )
            ve_sum = _qiba_error_summary(
                qiba.ve_true, ve_est, native_abs_ve_err, rng, n_boot
            )

        qiba_results[key_name] = {
            "label": label,
            "dt_s": dt_val,
            "stride": int(stride),
            "aif": "parker_aligned" if use_parker else "qiba_dro_vascular",
            "n_patches": int(len(qiba.ktrans_true_per_min)),
            "ktrans_error": k_sum,
            "ve_error": ve_sum,
        }

    # Canonical QIBA patch (Ktrans=0.20, ve=0.20) for direct Theorem 1 reference
    canon_idx = int(
        np.where(
            np.isclose(qiba.ktrans_true_per_min, 0.20) & np.isclose(qiba.ve_true, 0.20)
        )[0][0]
    )
    qiba_showcase = {
        "canonical_patch_ktrans": 0.20,
        "canonical_patch_ve": 0.20,
        "bat_aligned_s": round(bat_q_s, 2),
        "t_s_stride5": [round(float(x), 2) for x in t_q[::5]],
        "cp_qiba_stride5": [round(float(x), 4) for x in cp_q[::5]],
        "cp_parker_stride5": [round(float(x), 4) for x in cp_q_parker[::5]],
        "ct_canon_stride5": [round(float(x), 4) for x in qiba.ct_patches_mm[canon_idx, ::5]],
    }

    # Headline scalar dictionary for clean 1-to-1 LaTeX macro traceability
    qc = qin_comparisons
    qr = qiba_results
    headline: dict[str, Any] = {
        "qin_n_patients": len(snapshot.clinical_patients),
        "qin_n_rois": int(len(et_v)),
        "qin_median_dt_s": round(
            float(np.median([p["median_dt_s"] for p in patient_summaries])), 2
        ),
        "qin_median_r2_vasc": round(float(np.median(et_v[:, 3])), 3),
        "qin_et_parker_k_signed_med": qc["et_parker_vs_vasc_ktrans"]["signed_median_pct"],
        "qin_et_parker_k_ci_lo": qc["et_parker_vs_vasc_ktrans"]["signed_ci95_lo"],
        "qin_et_parker_k_ci_hi": qc["et_parker_vs_vasc_ktrans"]["signed_ci95_hi"],
        "qin_et_parker_k_abs_med": qc["et_parker_vs_vasc_ktrans"]["abs_median_pct"],
        "qin_et_parker_k_W": qc["et_parker_vs_vasc_ktrans"]["wilcoxon_W"],
        "qin_et_parker_ve_signed_med": qc["et_parker_vs_vasc_ve"]["signed_median_pct"],
        "qin_et_parker_ve_ci_lo": qc["et_parker_vs_vasc_ve"]["signed_ci95_lo"],
        "qin_et_parker_ve_ci_hi": qc["et_parker_vs_vasc_ve"]["signed_ci95_hi"],
        "qin_et_parker_ve_abs_med": qc["et_parker_vs_vasc_ve"]["abs_median_pct"],
        "qin_et_parker_ve_W": qc["et_parker_vs_vasc_ve"]["wilcoxon_W"],
        "qin_st_parker_k_signed_med": qc["st_parker_vs_vasc_ktrans"]["signed_median_pct"],
        "qin_st_parker_k_ci_lo": qc["st_parker_vs_vasc_ktrans"]["signed_ci95_lo"],
        "qin_st_parker_k_ci_hi": qc["st_parker_vs_vasc_ktrans"]["signed_ci95_hi"],
        "qin_st_parker_k_abs_med": qc["st_parker_vs_vasc_ktrans"]["abs_median_pct"],
        "qin_st_parker_k_W": qc["st_parker_vs_vasc_ktrans"]["wilcoxon_W"],
        "qin_et_dec2_k_signed_med": qc["et_dec2_vs_1x_ktrans"]["signed_median_pct"],
        "qin_et_dec2_k_ci_lo": qc["et_dec2_vs_1x_ktrans"]["signed_ci95_lo"],
        "qin_et_dec2_k_ci_hi": qc["et_dec2_vs_1x_ktrans"]["signed_ci95_hi"],
        "qin_et_dec2_k_abs_med": qc["et_dec2_vs_1x_ktrans"]["abs_median_pct"],
        "qin_et_dec2_k_W": qc["et_dec2_vs_1x_ktrans"]["wilcoxon_W"],
        "qin_et_dec4_k_signed_med": qc["et_dec4_vs_1x_ktrans"]["signed_median_pct"],
        "qin_et_dec4_k_ci_lo": qc["et_dec4_vs_1x_ktrans"]["signed_ci95_lo"],
        "qin_et_dec4_k_ci_hi": qc["et_dec4_vs_1x_ktrans"]["signed_ci95_hi"],
        "qin_et_dec4_k_abs_med": qc["et_dec4_vs_1x_ktrans"]["abs_median_pct"],
        "qin_et_dec4_k_W": qc["et_dec4_vs_1x_ktrans"]["wilcoxon_W"],
        "qiba_n_patches": int(len(qiba.ktrans_true_per_min)),
        "qiba_native_k_abs_med": qr["native_0p5s_qiba_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_native_ve_abs_med": qr["native_0p5s_qiba_aif"]["ve_error"]["abs_median_pct"],
        "qiba_dt2p5_k_abs_med": qr["ref_2p5s_qiba_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_dt5_k_abs_med": qr["dec2_5p0s_qiba_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_dt10_k_abs_med": qr["dec4_10p0s_qiba_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_dt10_k_ci_lo": qr["dec4_10p0s_qiba_aif"]["ktrans_error"]["abs_ci95_lo"],
        "qiba_dt10_k_ci_hi": qr["dec4_10p0s_qiba_aif"]["ktrans_error"]["abs_ci95_hi"],
        "qiba_dt10_k_mean_abs": qr["dec4_10p0s_qiba_aif"]["ktrans_error"]["abs_mean_pct"],
        "qiba_dt15_k_abs_med": qr["dec6_15p0s_qiba_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_dt15_k_ci_lo": qr["dec6_15p0s_qiba_aif"]["ktrans_error"]["abs_ci95_lo"],
        "qiba_dt15_k_ci_hi": qr["dec6_15p0s_qiba_aif"]["ktrans_error"]["abs_ci95_hi"],
        "qiba_parker0p5_k_abs_med": qr["native_0p5s_parker_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_parker0p5_k_ci_lo": qr["native_0p5s_parker_aif"]["ktrans_error"]["abs_ci95_lo"],
        "qiba_parker0p5_k_ci_hi": qr["native_0p5s_parker_aif"]["ktrans_error"]["abs_ci95_hi"],
        "qiba_parker0p5_ve_abs_med": qr["native_0p5s_parker_aif"]["ve_error"]["abs_median_pct"],
        "qiba_parker10_k_abs_med": qr["dec4_10p0s_parker_aif"]["ktrans_error"]["abs_median_pct"],
        "qiba_parker10_k_ci_lo": qr["dec4_10p0s_parker_aif"]["ktrans_error"]["abs_ci95_lo"],
        "qiba_parker10_k_ci_hi": qr["dec4_10p0s_parker_aif"]["ktrans_error"]["abs_ci95_hi"],
    }

    payload: dict[str, Any] = {
        "project": "Tracer",
        "stage": "CP2b_empirical_public_benchmarks",
        "data_source": "public_benchmark_cached",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "cache_file": "data/cache/dce_mri_snapshot.npz",
        "cache_sha256": snapshot.cache_sha256,
        "provenance": {
            "tcia_collection": snapshot.manifest["tcia_qin_breast"]["collection"],
            "tcia_doi": snapshot.manifest["tcia_qin_breast"]["doi"],
            "zenodo_qiba_doi": snapshot.manifest["zenodo_qiba_v10_dro"]["doi"],
            "zenodo_qiba_url": snapshot.manifest["zenodo_qiba_v10_dro"]["download_url"],
        },
        "headline": headline,
        "qin_breast": {
            "patients": patient_summaries,
            "comparisons": qin_comparisons,
            "per_roi": per_roi_records,
            "showcase": showcase_patient,
        },
        "qiba_v10_dro": {
            "regimes": qiba_results,
            "showcase": qiba_showcase,
        },
    }
    digest = compute_payload_sha256(payload)
    return {**payload, "payload_sha256": digest}
