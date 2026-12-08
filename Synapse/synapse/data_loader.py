"""Public-benchmark loader for Synapse CP2b: PhysioNet EEGBCI (eegmmidb v1.0.0) 64-channel scalp EEG.

Architecture (mirrors Monsoon/Quark): live zero-auth HTTP fetch -> compact processed snapshot
(`data/cache/eegbci_snapshot.npz` + SHA-256 `manifest.json`) -> deterministic offline replay, with a
clearly-labelled PCG64(42) synthetic fallback when neither live nor cached data are available.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT_PATH = CACHE_DIR / "eegbci_snapshot.npz"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

DATASET_ID = "physionet:eegmmidb/1.0.0"
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
SUBJECT = "S001"
RUNS: tuple[str, ...] = ("R01", "R03", "R04")
RUN_LABELS: dict[str, str] = {
    "R01": "baseline_eyes_open",
    "R03": "motor_execution_fists",
    "R04": "motor_imagery_fists",
}
BAND_HZ: tuple[float, float] = (1.0, 40.0)
SOURCE_LIVE = "public_benchmark_live"
SOURCE_CACHED = "public_benchmark_cached"
SOURCE_FALLBACK = "synthetic_fallback"
FALLBACK_SEED = 42

# 10-10 sub-montages (eegmmidb labels, trailing dots stripped, case-normalised).
MONTAGE_16: tuple[str, ...] = (
    "FP1", "FP2", "F7", "F3", "F4", "F8", "T7", "C3", "C4", "T8", "P7", "P3", "P4", "P8", "O1", "O2",
)
MONTAGE_32: tuple[str, ...] = MONTAGE_16 + (
    "FZ", "CZ", "PZ", "OZ", "AF3", "AF4", "FC5", "FC1", "FC2", "FC6", "CP5", "CP1", "CP2", "CP6", "PO3", "PO4",
)


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_edf(blob: bytes) -> tuple[list[str], float, np.ndarray]:
    """Minimal EDF/EDF+ reader (16-bit little-endian records). Returns (labels, fs, data[ch, t]) in uV."""
    hdr = blob[:256]
    n_bytes_header = int(hdr[184:192].decode("ascii").strip())
    n_records = int(hdr[236:244].decode("ascii").strip())
    rec_dur = float(hdr[244:252].decode("ascii").strip())
    ns = int(hdr[252:256].decode("ascii").strip())
    sh = blob[256:256 + ns * 256]

    def field(offset: int, width: int) -> list[str]:
        base = offset * ns
        return [sh[base + i * width: base + (i + 1) * width].decode("ascii", "replace").strip() for i in range(ns)]

    labels = field(0, 16)
    pmin = np.array([float(v) for v in field(104, 8)])
    pmax = np.array([float(v) for v in field(112, 8)])
    dmin = np.array([float(v) for v in field(120, 8)])
    dmax = np.array([float(v) for v in field(128, 8)])
    nsamp = np.array([int(v) for v in field(216, 8)])
    raw = np.frombuffer(blob, dtype="<i2", offset=n_bytes_header, count=int(n_records * nsamp.sum()))
    raw = raw.reshape(n_records, int(nsamp.sum()))
    keep = [i for i, lab in enumerate(labels) if "annotation" not in lab.lower()]
    fs = float(nsamp[keep[0]]) / rec_dur
    offsets = np.concatenate([[0], np.cumsum(nsamp)])
    chans = []
    for i in keep:
        seg = raw[:, offsets[i]:offsets[i + 1]].reshape(-1).astype(np.float64)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        chans.append((seg - dmin[i]) * gain + pmin[i])
    norm_labels = [labels[i].replace(".", "").upper() for i in keep]
    return norm_labels, fs, np.vstack(chans)


def bandpass_fft(data: np.ndarray, fs: float, band: tuple[float, float] = BAND_HZ) -> np.ndarray:
    """Zero-phase brick-wall FFT band-pass (deterministic, dependency-free)."""
    centred = data - data.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(centred, axis=1)
    freqs = np.fft.rfftfreq(centred.shape[1], d=1.0 / fs)
    spec[:, (freqs < band[0]) | (freqs > band[1])] = 0.0
    return np.fft.irfft(spec, n=centred.shape[1], axis=1)


def split_half_covariances(data: np.ndarray) -> np.ndarray:
    """Return [2, M, M] sample covariances of the first and second temporal halves."""
    half = data.shape[1] // 2
    out = []
    for seg in (data[:, :half], data[:, half:2 * half]):
        seg = seg - seg.mean(axis=1, keepdims=True)
        out.append(seg @ seg.T / float(seg.shape[1] - 1))
    return np.stack(out)


def _http_get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "synapse-benchmark-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
        return resp.read()


def fetch_live(raw_dir: Path | None = RAW_DIR) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Download the EDF+ runs, band-pass 1-40 Hz, and reduce to split-half channel covariances."""
    covs, raw_meta = [], []
    labels_ref: list[str] | None = None
    fs_ref = 0.0
    n_samples = []
    for run in RUNS:
        url = f"{BASE_URL}/{SUBJECT}/{SUBJECT}{run}.edf"
        blob = _http_get(url)
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{SUBJECT}{run}.edf").write_bytes(blob)
        labels, fs, data = read_edf(blob)
        if labels_ref is None:
            labels_ref, fs_ref = labels, fs
        elif labels != labels_ref or fs != fs_ref:
            raise ValueError(f"Channel/sampling mismatch in {url}")
        covs.append(split_half_covariances(bandpass_fft(data, fs)))
        n_samples.append(int(data.shape[1]))
        raw_meta.append({"run": run, "label": RUN_LABELS[run], "url": url, "raw_sha256": sha256_bytes(blob),
                         "n_bytes": len(blob), "n_samples": int(data.shape[1])})
    arrays = {
        "cov_halves": np.stack(covs).astype(np.float64),  # [run, half, ch, ch] in uV^2
        "channel_names": np.array(labels_ref),
        "runs": np.array(RUNS),
        "sfreq_hz": np.array(fs_ref),
        "n_samples": np.array(n_samples, dtype=np.int64),
    }
    meta = {
        "dataset": DATASET_ID,
        "base_url": BASE_URL,
        "subject": SUBJECT,
        "runs": raw_meta,
        "preprocessing": f"mean removal; zero-phase FFT band-pass {BAND_HZ[0]:g}-{BAND_HZ[1]:g} Hz; "
                         "split-half sample covariance per run",
        "license": "Open Data Commons Attribution License v1.0 (PhysioNet)",
    }
    return arrays, meta


def write_snapshot(arrays: dict[str, np.ndarray], meta: dict[str, Any], fetched_utc: str) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    blob = buf.getvalue()
    SNAPSHOT_PATH.write_bytes(blob)
    manifest = {
        **meta,
        "snapshot_file": SNAPSHOT_PATH.name,
        "snapshot_sha256": sha256_bytes(blob),
        "snapshot_bytes": len(blob),
        "fetched_utc": fetched_utc,
        "schema": {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_npz(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def synthetic_fallback(seed: int = FALLBACK_SEED) -> dict[str, np.ndarray]:
    """Deterministic PCG64 stand-in with the same schema (volume-conduction-like exponential spectrum)."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    names = list(MONTAGE_32) + [f"X{i:02d}" for i in range(32)]
    m = len(names)
    u, _ = np.linalg.qr(rng.standard_normal((m, m)))
    lam = 100.0 * np.exp(-0.35 * np.arange(m)) + 0.05
    covs = []
    for _run in RUNS:
        halves = []
        for _h in range(2):
            x = (u * np.sqrt(lam)) @ rng.standard_normal((m, 4000))
            halves.append(x @ x.T / 3999.0)
        covs.append(np.stack(halves))
    return {
        "cov_halves": np.stack(covs),
        "channel_names": np.array(names),
        "runs": np.array(RUNS),
        "sfreq_hz": np.array(160.0),
        "n_samples": np.array([8000, 8000, 8000], dtype=np.int64),
    }


def load_benchmark(prefer_live: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return (arrays, provenance). Order: live (if requested) -> verified cache -> synthetic fallback."""
    if prefer_live:
        try:
            arrays, meta = fetch_live(raw_dir=None)
            return arrays, {"data_source": SOURCE_LIVE, "dataset": DATASET_ID, "snapshot_sha256": None}
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[synapse] live fetch failed ({exc!r}); falling back to cache")
    if SNAPSHOT_PATH.is_file() and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        blob = SNAPSHOT_PATH.read_bytes()
        digest = sha256_bytes(blob)
        if digest == manifest.get("snapshot_sha256"):
            return _load_npz(blob), {"data_source": SOURCE_CACHED, "dataset": DATASET_ID,
                                     "snapshot_sha256": digest, "fetched_utc": manifest.get("fetched_utc")}
        print(f"[synapse] cache checksum mismatch ({digest[:12]} != manifest); using synthetic fallback")
    return synthetic_fallback(), {"data_source": SOURCE_FALLBACK, "dataset": DATASET_ID, "snapshot_sha256": None}
