"""Offline loader and SHA-256 verifier for the cached public DCE-MRI benchmark snapshot."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT_DIR / "data" / "cache"
SNAPSHOT_FILENAME = "dce_mri_snapshot.npz"
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class ClinicalPatientData:
    """Extracted dynamic DCE-MRI curves for one real TCIA QIN-BREAST patient."""

    patient_id: str
    series_uid: str
    t_s: np.ndarray
    cp_vasc_mm: np.ndarray
    ct_rois_mm: np.ndarray
    roi_coords: np.ndarray
    tr_ms: float
    fa_deg: float
    b0_t: float


@dataclass(frozen=True)
class QibaDroData:
    """Extracted 3T SPGR dynamic curves and ground truth from Zenodo QIBA v10 Tofts DRO."""

    t_s: np.ndarray
    cp_mm: np.ndarray
    ct_patches_mm: np.ndarray
    ktrans_true_per_min: np.ndarray
    ve_true: np.ndarray
    tr_ms: float
    fa_deg: float
    b0_t: float


@dataclass(frozen=True)
class BenchmarkSnapshot:
    """Verified offline container holding TCIA QIN-BREAST and QIBA v10 DRO benchmark arrays."""

    manifest: dict[str, Any]
    cache_sha256: str
    clinical_patients: tuple[ClinicalPatientData, ...]
    qiba_dro: QibaDroData


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_cache_integrity(cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[dict[str, Any], str]:
    """Verify manifest.json and exact SHA-256 checksum of dce_mri_snapshot.npz."""
    manifest_path = cache_dir / MANIFEST_FILENAME
    snapshot_path = cache_dir / SNAPSHOT_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing benchmark manifest: {manifest_path}. Run scripts/fetch_benchmark.py first."
        )
    if not snapshot_path.exists():
        raise FileNotFoundError(
            f"Missing benchmark snapshot: {snapshot_path}. Run scripts/fetch_benchmark.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("cache_sha256", ""))
    if not expected_sha:
        raise ValueError(f"Manifest {manifest_path} is missing required 'cache_sha256' field.")

    actual_sha = sha256_file(snapshot_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {snapshot_path}: expected {expected_sha}, got {actual_sha}"
        )
    if manifest.get("data_source") != "public_benchmark_cached":
        raise ValueError(
            f"Unexpected data_source in {manifest_path}: {manifest.get('data_source')!r}"
        )
    return manifest, actual_sha


def load_benchmark_snapshot(cache_dir: Path = DEFAULT_CACHE_DIR) -> BenchmarkSnapshot:
    """Load and cryptographically verify the offline DCE-MRI public benchmark snapshot."""
    manifest, actual_sha = verify_cache_integrity(cache_dir)
    snapshot_path = cache_dir / SNAPSHOT_FILENAME

    with np.load(snapshot_path, allow_pickle=False) as npz:
        patients: list[ClinicalPatientData] = []
        for entry in manifest["tcia_qin_breast"]["patients"]:
            pid = str(entry["patient_id"])
            key = pid.replace("-", "_")
            patients.append(
                ClinicalPatientData(
                    patient_id=pid,
                    series_uid=str(entry["series_instance_uid"]),
                    t_s=np.asarray(npz[f"qin_{key}_t_s"], dtype=np.float64),
                    cp_vasc_mm=np.asarray(npz[f"qin_{key}_cp_vasc"], dtype=np.float64),
                    ct_rois_mm=np.asarray(npz[f"qin_{key}_ct_rois"], dtype=np.float64),
                    roi_coords=np.asarray(npz[f"qin_{key}_roi_coords"], dtype=np.int32),
                    tr_ms=float(entry["dicom_metadata"]["tr_ms"]),
                    fa_deg=float(entry["dicom_metadata"]["flip_angle_deg"]),
                    b0_t=float(entry["dicom_metadata"]["field_strength_t"]),
                )
            )

        q_meta = manifest["zenodo_qiba_v10_dro"]["dicom_metadata"]
        qiba = QibaDroData(
            t_s=np.asarray(npz["qiba_t_s"], dtype=np.float64),
            cp_mm=np.asarray(npz["qiba_cp_mm"], dtype=np.float64),
            ct_patches_mm=np.asarray(npz["qiba_ct_patches_mm"], dtype=np.float64),
            ktrans_true_per_min=np.asarray(npz["qiba_ktrans_true"], dtype=np.float64),
            ve_true=np.asarray(npz["qiba_ve_true"], dtype=np.float64),
            tr_ms=float(q_meta["tr_ms"]),
            fa_deg=float(q_meta["flip_angle_deg"]),
            b0_t=float(q_meta["field_strength_t"]),
        )

    return BenchmarkSnapshot(
        manifest=manifest,
        cache_sha256=actual_sha,
        clinical_patients=tuple(patients),
        qiba_dro=qiba,
    )
