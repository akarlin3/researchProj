#!/usr/bin/env python3
"""Fetch, parse, and cache real public DCE-MRI benchmarks for Tracer CP2b.

Sources (zero-login public APIs):
1. TCIA NBIA Public REST API — QIN-BREAST clinical 3T DCE-MRI
   DOI: 10.7937/K9/TCIA.2016.21JUEBH0 (Li et al., 2016)
2. Zenodo — QIBA v10 Tofts 3T SPGR DCE-MRI Digital Reference Object (DRO)
   DOI: 10.5281/zenodo.10257261 (Barboriak et al., 2020)

Raw DICOM archives are saved under data/raw/ (git-ignored). Compact extracted
concentration-time arrays are cached in data/cache/dce_mri_snapshot.npz alongside
data/cache/manifest.json with full SHA-256 provenance digests.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile
from typing import Any

import numpy as np
import pydicom
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracer.data_loader import (
    DEFAULT_CACHE_DIR,
    MANIFEST_FILENAME,
    SNAPSHOT_FILENAME,
    sha256_file,
    verify_cache_integrity,
)
from tracer.pk_forward import PKParams, extended_tofts_concentration

RAW_DIR = ROOT / "data" / "raw"

TCIA_API_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
TCIA_DOI = "10.7937/K9/TCIA.2016.21JUEBH0"
TCIA_SERIES: tuple[tuple[str, str], ...] = (
    ("QIN-BREAST-01-0048", "1.3.6.1.4.1.14519.5.2.1.8162.7003.296776831803444356239666956421"),
    ("QIN-BREAST-01-0050", "1.3.6.1.4.1.14519.5.2.1.8162.7003.182667785335822558005083168254"),
    ("QIN-BREAST-01-0052", "1.3.6.1.4.1.14519.5.2.1.8162.7003.229050888001654032547283266801"),
    ("QIN-BREAST-01-0053", "1.3.6.1.4.1.14519.5.2.1.8162.7003.247579821152432154717998984947"),
)

ZENODO_QIBA_URL = "https://zenodo.org/api/records/10257261/files/QIBA_v10_Tofts.zip/content"
ZENODO_QIBA_DOI = "10.5281/zenodo.10257261"

# Literature 3T SPGR physical constants for TCIA QIN-BREAST (Gd-DTPA, 3T Philips)
CLINICAL_T10_TISSUE_S = 1.44
CLINICAL_T10_BLOOD_S = 1.66
CLINICAL_R1_PER_MM_S = 4.1
CLINICAL_HCT = 0.42
ROIS_PER_PATIENT = 8

# Published QIBA v10 Tofts DRO 3T physical constants (Dynamic_v10_beta1_description_rev2.pdf)
QIBA_T10_TISSUE_S = 1.500
QIBA_T10_BLOOD_S = 1.932
QIBA_R1_PER_MM_S = 3.7
QIBA_HCT = 0.45
QIBA_KTRANS_GRID = (0.01, 0.02, 0.05, 0.10, 0.20, 0.35)
QIBA_VE_GRID = (0.01, 0.05, 0.10, 0.20, 0.50)


def download_if_missing(url: str, dest: Path) -> Path:
    """Download public benchmark archive into data/raw/ if not already cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[Tracer] Downloading {dest.name} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "TracerPublicBenchmarkFetcher/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def spgr_signal_to_concentration(
    signal: np.ndarray,
    s0: float,
    tr_s: float,
    flip_angle_deg: float,
    t10_s: float,
    r1_per_mm_s: float,
) -> np.ndarray:
    """Invert steady-state SPGR signal equation S(t)/S0 -> gadolinium concentration C(t) [mM]."""
    alpha = np.deg2rad(float(flip_angle_deg))
    cos_a = float(np.cos(alpha))
    e10 = float(np.exp(-tr_s / t10_s))
    a_factor = (1.0 - e10) / (1.0 - e10 * cos_a)
    ratio = np.asarray(signal, dtype=np.float64) / max(float(s0), 1e-12)
    b_val = np.clip(ratio * a_factor, 1e-9, 0.995)
    e1 = np.clip((1.0 - b_val) / (1.0 - b_val * cos_a), 1e-12, 1.0 - 1e-12)
    r1_t = -np.log(e1) / tr_s
    r10 = 1.0 / t10_s
    return np.maximum(0.0, (r1_t - r10) / r1_per_mm_s)


def _quick_et_fit_quality(
    t_s: np.ndarray,
    ct_mm: np.ndarray,
    cp_mm: np.ndarray,
) -> tuple[float, float, float, float]:
    """Screen candidate enhancing lesion ROIs for physiological Extended-Tofts model fit."""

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
        bounds=([1e-4, 0.02, 0.0], [2.5, 0.95, 0.35]),
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=250,
    )
    ktrans, ve, vp = float(res.x[0]), float(res.x[1]), float(res.x[2])
    pred = extended_tofts_concentration(t_s, cp_mm, PKParams(ktrans, ve, vp))
    ss_res = float(np.sum((ct_mm - pred) ** 2))
    ss_tot = float(np.sum((ct_mm - float(np.mean(ct_mm))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return ktrans, ve, vp, r2


def extract_qin_breast_patient(
    patient_id: str,
    series_uid: str,
    zip_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Parse 4D DICOM volume from TCIA QIN-BREAST ZIP and extract vascular AIF + 8 tumor ROIs."""
    with zipfile.ZipFile(zip_path) as zf:
        dcm_names = sorted(n for n in zf.namelist() if n.lower().endswith(".dcm"))
        records: list[tuple[int, float, float, np.ndarray]] = []
        meta_ds = None
        for name in dcm_names:
            ds = pydicom.dcmread(io.BytesIO(zf.read(name)))
            if meta_ds is None:
                meta_ds = ds
            sloc = round(float(getattr(ds, "SliceLocation", ds.ImagePositionPatient[2])), 3)
            t_ms = float(ds.TriggerTime)
            tpos = int(ds.TemporalPositionIdentifier)
            records.append((tpos, sloc, t_ms, ds.pixel_array.astype(np.float64)))

    assert meta_ds is not None
    tr_ms = float(meta_ds.RepetitionTime)
    te_ms = float(meta_ds.EchoTime)
    fa_deg = float(meta_ds.FlipAngle)
    b0_t = float(meta_ds.MagneticFieldStrength)
    series_desc = str(getattr(meta_ds, "SeriesDescription", "dynamic"))
    manufacturer = str(getattr(meta_ds, "Manufacturer", "Philips Medical Systems"))

    tpos_vals = sorted(set(r[0] for r in records))
    sloc_vals = sorted(set(r[1] for r in records))
    n_t, n_z = len(tpos_vals), len(sloc_vals)
    h, w = records[0][3].shape

    vol = np.zeros((n_t, n_z, h, w), dtype=np.float64)
    t_s = np.zeros(n_t, dtype=np.float64)
    t_map = {tp: i for i, tp in enumerate(tpos_vals)}
    z_map = {sl: i for i, sl in enumerate(sloc_vals)}
    for tp, sl, t_ms, arr in records:
        ti, zi = t_map[tp], z_map[sl]
        vol[ti, zi] = arr
        t_s[ti] = t_ms / 1000.0

    # Baseline signal from the 3 pre-contrast acquisitions (indices 0..2)
    s0 = vol[:3].mean(axis=0)
    s0_cv = vol[:3].std(axis=0) / np.maximum(s0, 1e-6)
    p20 = float(np.percentile(s0[s0 > 0], 20))
    tissue_mask = (s0 > max(30.0, p20)) & (s0_cv < 0.12)

    rel = np.zeros_like(vol)
    rel[:, tissue_mask] = (vol[:, tissue_mask] - s0[tissue_mask]) / s0[tissue_mask]
    d_sig = vol - s0[None]

    early_rel = rel[3:8].max(axis=0)
    late_rel = rel[-5:].mean(axis=0)
    washout = early_rel / np.maximum(late_rel, 0.1)

    # Patient-specific vascular/arterial ROI: highest rapid wash-in with strong washout
    ds_thresh = float(np.percentile(d_sig[4:8].max(axis=0)[tissue_mask], 97))
    vasc_cand = (
        tissue_mask
        & (early_rel > 2.5)
        & (washout > 1.5)
        & (d_sig[4:8].max(axis=0) > ds_thresh)
    )
    score = np.where(vasc_cand, early_rel * np.minimum(washout, 3.0), -1.0)
    flat_idx = np.argsort(score.ravel())[::-1]
    n_vasc = min(25, int(vasc_cand.sum()))
    v_coords = np.unravel_index(flat_idx[:n_vasc], score.shape)
    s_vasc = vol[:, v_coords[0], v_coords[1], v_coords[2]].mean(axis=1)
    cb_vasc = spgr_signal_to_concentration(
        s_vasc,
        float(s_vasc[:3].mean()),
        tr_ms / 1000.0,
        fa_deg,
        CLINICAL_T10_BLOOD_S,
        CLINICAL_R1_PER_MM_S,
    )
    cp_vasc = cb_vasc / (1.0 - CLINICAL_HCT)

    # Enhancing breast lesion sub-ROIs (8x8 pixel spatial blocks excluding vascular cluster)
    vasc_mask_3d = np.zeros_like(tissue_mask)
    vasc_mask_3d[v_coords] = True
    peak_rel = rel[4:].max(axis=0)
    lesion_mask = (
        tissue_mask & (~vasc_mask_3d) & (peak_rel > 1.0) & (late_rel > 0.5) & (early_rel < 4.5)
    )

    candidates: list[tuple[float, float, int, int, int, int, np.ndarray]] = []
    for z in range(1, n_z - 1):
        for y0 in range(0, h, 8):
            for x0 in range(0, w, 8):
                sub = lesion_mask[z, y0 : y0 + 8, x0 : x0 + 8]
                cnt = int(sub.sum())
                if cnt < 12:
                    continue
                s_roi = vol[:, z, y0 : y0 + 8, x0 : x0 + 8][:, sub].mean(axis=1)
                ct = spgr_signal_to_concentration(
                    s_roi,
                    float(s_roi[:3].mean()),
                    tr_ms / 1000.0,
                    fa_deg,
                    CLINICAL_T10_TISSUE_S,
                    CLINICAL_R1_PER_MM_S,
                )
                if 0.15 <= float(ct.max()) <= 1.20 and float(ct[:3].max()) < 0.05:
                    kv, vev, vpv, r2 = _quick_et_fit_quality(t_s, ct, cp_vasc)
                    if r2 >= 0.85 and 0.03 <= kv <= 1.5 and 0.05 <= vev <= 0.90 and vpv < 0.30:
                        candidates.append((r2, float(ct.max()), z, y0, x0, cnt, ct))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked: list[tuple[float, float, int, int, int, int, np.ndarray]] = []
    for cand in candidates:
        if all(
            abs(cand[2] - p[2]) + abs(cand[3] - p[3]) / 8.0 + abs(cand[4] - p[4]) / 8.0 >= 2.0
            for p in picked
        ):
            picked.append(cand)
        if len(picked) == ROIS_PER_PATIENT:
            break

    if len(picked) != ROIS_PER_PATIENT:
        raise RuntimeError(
            f"Expected {ROIS_PER_PATIENT} enhancing ROIs for {patient_id}, found {len(picked)}"
        )

    ct_rois = np.stack([p[6] for p in picked], axis=0)
    roi_coords = np.array([[p[2], p[3], p[4], p[5]] for p in picked], dtype=np.int32)

    key = patient_id.replace("-", "_")
    arrays = {
        f"qin_{key}_t_s": t_s.astype(np.float64),
        f"qin_{key}_cp_vasc": cp_vasc.astype(np.float64),
        f"qin_{key}_ct_rois": ct_rois.astype(np.float64),
        f"qin_{key}_roi_coords": roi_coords,
    }
    meta = {
        "patient_id": patient_id,
        "series_instance_uid": series_uid,
        "download_url": f"{TCIA_API_BASE}/getImage?SeriesInstanceUID={series_uid}",
        "raw_archive": zip_path.name,
        "raw_sha256": sha256_file(zip_path),
        "n_dicom_files": len(dcm_names),
        "n_slices": n_z,
        "n_timepoints": n_t,
        "n_vascular_voxels": n_vasc,
        "n_lesion_rois": len(picked),
        "median_dt_s": round(float(np.median(np.diff(t_s))), 3),
        "duration_s": round(float(t_s[-1] - t_s[0]), 2),
        "cp_vasc_peak_mm": round(float(cp_vasc.max()), 4),
        "dicom_metadata": {
            "manufacturer": manufacturer,
            "series_description": series_desc,
            "rows": h,
            "columns": w,
            "tr_ms": round(tr_ms, 4),
            "te_ms": round(te_ms, 4),
            "flip_angle_deg": round(fa_deg, 2),
            "field_strength_t": round(b0_t, 2),
        },
    }
    return arrays, meta


def extract_qiba_v10_dro(zip_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Parse Zenodo QIBA v10 Tofts 3T SPGR DRO (661 frames, dt=0.5s, 30 ground-truth patches)."""
    with zipfile.ZipFile(zip_path) as zf:
        dyn_files = sorted(
            n
            for n in zf.namelist()
            if not n.startswith("__MACOSX")
            and not Path(n).name.startswith("._")
            and "QIBA_v10_Tofts_Siemens/DICOM_dyn/" in n
            and n.lower().endswith(".dcm")
        )
        imgs: list[np.ndarray] = []
        times_s: list[float] = []
        meta_ds = None
        for name in dyn_files:
            ds = pydicom.dcmread(io.BytesIO(zf.read(name)))
            if meta_ds is None:
                meta_ds = ds
            at = str(ds.AcquisitionTime)
            t_sec = int(at[0:2]) * 3600.0 + int(at[2:4]) * 60.0 + float(at[4:])
            times_s.append(t_sec)
            imgs.append(ds.pixel_array.astype(np.float64))

    assert meta_ds is not None
    t_s = np.asarray(times_s, dtype=np.float64) - float(times_s[0])
    vol = np.stack(imgs, axis=0)  # (661, 80, 50)
    tr_ms = float(meta_ds.RepetitionTime)
    fa_deg = float(meta_ds.FlipAngle)
    b0_t = float(getattr(meta_ds, "MagneticFieldStrength", 3.0))

    # Vascular strip (bottom 10x50 rows 70..79, interior cols 5..44, rows 72..77)
    s_blood = vol[:, 72:78, 5:45].mean(axis=(1, 2))
    cb_qiba = spgr_signal_to_concentration(
        s_blood,
        float(s_blood[:10].mean()),
        tr_ms / 1000.0,
        fa_deg,
        QIBA_T10_BLOOD_S,
        QIBA_R1_PER_MM_S,
    )
    cp_qiba = cb_qiba / (1.0 - QIBA_HCT)

    ct_patches: list[np.ndarray] = []
    ktrans_true: list[float] = []
    ve_true: list[float] = []
    for iy, kt in enumerate(QIBA_KTRANS_GRID):
        for ix, ve in enumerate(QIBA_VE_GRID):
            y0, x0 = 10 + iy * 10, ix * 10
            s_tis = vol[:, y0 + 2 : y0 + 8, x0 + 2 : x0 + 8].mean(axis=(1, 2))
            ct = spgr_signal_to_concentration(
                s_tis,
                float(s_tis[:10].mean()),
                tr_ms / 1000.0,
                fa_deg,
                QIBA_T10_TISSUE_S,
                QIBA_R1_PER_MM_S,
            )
            ct_patches.append(ct)
            ktrans_true.append(float(kt))
            ve_true.append(float(ve))

    arrays = {
        "qiba_t_s": t_s.astype(np.float64),
        "qiba_cp_mm": cp_qiba.astype(np.float64),
        "qiba_ct_patches_mm": np.stack(ct_patches, axis=0).astype(np.float64),
        "qiba_ktrans_true": np.asarray(ktrans_true, dtype=np.float64),
        "qiba_ve_true": np.asarray(ve_true, dtype=np.float64),
    }
    meta = {
        "dataset_name": "QIBA v10 Tofts DCE-MRI Digital Reference Object (3T Siemens DICOM)",
        "doi": ZENODO_QIBA_DOI,
        "download_url": ZENODO_QIBA_URL,
        "raw_archive": zip_path.name,
        "raw_sha256": sha256_file(zip_path),
        "n_dicom_files": len(dyn_files),
        "n_timepoints": len(t_s),
        "dt_s": round(float(np.median(np.diff(t_s))), 4),
        "duration_s": round(float(t_s[-1] - t_s[0]), 2),
        "n_patches": len(ct_patches),
        "ktrans_grid_per_min": list(QIBA_KTRANS_GRID),
        "ve_grid": list(QIBA_VE_GRID),
        "cp_peak_mm": round(float(cp_qiba.max()), 4),
        "dicom_metadata": {
            "tr_ms": round(tr_ms, 4),
            "flip_angle_deg": round(fa_deg, 2),
            "field_strength_t": round(b0_t, 2),
            "t10_tissue_s": QIBA_T10_TISSUE_S,
            "t10_blood_s": QIBA_T10_BLOOD_S,
            "r1_per_mm_s": QIBA_R1_PER_MM_S,
            "hematocrit": QIBA_HCT,
        },
    }
    return arrays, meta


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    npz_payload: dict[str, np.ndarray] = {}
    patient_metas: list[dict[str, Any]] = []

    for patient_id, series_uid in TCIA_SERIES:
        url = f"{TCIA_API_BASE}/getImage?SeriesInstanceUID={series_uid}"
        zip_path = download_if_missing(url, RAW_DIR / f"{patient_id}.zip")
        arrays, meta = extract_qin_breast_patient(patient_id, series_uid, zip_path)
        npz_payload.update(arrays)
        patient_metas.append(meta)
        print(
            f"[Tracer] Parsed {patient_id}: {meta['n_dicom_files']} DICOMs, "
            f"dt={meta['median_dt_s']}s, Cp_peak={meta['cp_vasc_peak_mm']} mM, "
            f"{meta['n_lesion_rois']} tumor ROIs"
        )

    qiba_zip = download_if_missing(ZENODO_QIBA_URL, RAW_DIR / "QIBA_v10_Tofts.zip")
    qiba_arrays, qiba_meta = extract_qiba_v10_dro(qiba_zip)
    npz_payload.update(qiba_arrays)
    print(
        f"[Tracer] Parsed QIBA v10 DRO: {qiba_meta['n_dicom_files']} DICOMs, "
        f"dt={qiba_meta['dt_s']}s, Cp_peak={qiba_meta['cp_peak_mm']} mM, "
        f"{qiba_meta['n_patches']} ground-truth patches"
    )

    snapshot_path = DEFAULT_CACHE_DIR / SNAPSHOT_FILENAME
    np.savez_compressed(snapshot_path, **npz_payload)
    cache_sha = sha256_file(snapshot_path)
    cache_size = snapshot_path.stat().st_size

    manifest: dict[str, Any] = {
        "project": "Tracer",
        "schema_version": "1.0",
        "data_source": "public_benchmark_cached",
        "cache_file": SNAPSHOT_FILENAME,
        "cache_bytes": int(cache_size),
        "cache_sha256": cache_sha,
        "spgr_clinical_constants": {
            "t10_tissue_s": CLINICAL_T10_TISSUE_S,
            "t10_blood_s": CLINICAL_T10_BLOOD_S,
            "r1_per_mm_s": CLINICAL_R1_PER_MM_S,
            "hematocrit": CLINICAL_HCT,
        },
        "tcia_qin_breast": {
            "collection": "QIN-BREAST",
            "doi": TCIA_DOI,
            "api_series_endpoint": f"{TCIA_API_BASE}/getSeries?Collection=QIN-BREAST&Modality=MR",
            "n_patients": len(patient_metas),
            "total_lesion_rois": sum(m["n_lesion_rois"] for m in patient_metas),
            "patients": patient_metas,
        },
        "zenodo_qiba_v10_dro": qiba_meta,
    }

    manifest_path = DEFAULT_CACHE_DIR / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # Round-trip cryptographic verification
    _, verified_sha = verify_cache_integrity(DEFAULT_CACHE_DIR)
    assert verified_sha == cache_sha
    print(
        f"[Tracer] Wrote {snapshot_path} ({cache_size / 1024:.1f} KiB, sha256={cache_sha[:16]}...) "
        f"and {manifest_path}"
    )


if __name__ == "__main__":
    main()
