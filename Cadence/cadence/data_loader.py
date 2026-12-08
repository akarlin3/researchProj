"""Public-benchmark loader for Cadence CP2b: OpenSLR SLR28 (RIRS_NOISES) real measured room impulse responses.

The 1.3 GB `rirs_noises.zip` is never downloaded whole: its central directory and 19 selected members are streamed
with HTTP Range requests, channel 0 of each real RIR is kept as int16 (truncated to <= 4 s), and the result is cached
as `data/cache/slr28_rirs_snapshot.npz` + SHA-256 `manifest.json` for deterministic offline replay. A clearly
labelled PCG64(42) synthetic fallback is used only when neither live nor cached data are available.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any
import urllib.request
import wave
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT_PATH = CACHE_DIR / "slr28_rirs_snapshot.npz"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

DATASET_ID = "openslr:SLR28/rirs_noises"
ZIP_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
MEMBER_PREFIX = "RIRS_NOISES/real_rirs_isotropic_noises/"
FS_HZ = 16000
MAX_SECONDS = 4.0
SELECTED_RIRS: tuple[str, ...] = (
    "air_type1_air_binaural_booth_0_1.wav",
    "air_type1_air_binaural_office_0_1.wav",
    "air_type1_air_binaural_meeting_0_1.wav",
    "air_type1_air_binaural_lecture_0_1.wav",
    "air_type1_air_binaural_stairway_1_1_90.wav",
    "air_type1_air_binaural_aula_carolina_1_1_90_3.wav",
    "air_type1_air_binaural_aula_carolina_1_3_90_3.wav",
    "air_type1_air_binaural_aula_carolina_1_5_90_3.wav",
    "RVB2014_type1_rir_smallroom1_near_angla.wav",
    "RVB2014_type1_rir_mediumroom1_near_angla.wav",
    "RVB2014_type1_rir_largeroom1_near_angla.wav",
    "RVB2014_type1_rir_largeroom1_far_angla.wav",
    "RWCP_type1_rir_circle_ane_imp090.wav",
    "RWCP_type1_rir_circle_e1a_imp090.wav",
    "RWCP_type1_rir_circle_e1b_imp090.wav",
    "RWCP_type1_rir_circle_e1c_imp090.wav",
    "RWCP_type1_rir_cirline_e2a_imp090.wav",
    "RWCP_type1_rir_cirline_jr1_imp090.wav",
    "RWCP_type1_rir_cirline_ofc_imp090.wav",
)
SOURCE_LIVE = "public_benchmark_live"
SOURCE_CACHED = "public_benchmark_cached"
SOURCE_FALLBACK = "synthetic_fallback"


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (lets zipfile read single members of a remote zip)."""

    def __init__(self, url: str, timeout: float = 120.0) -> None:
        self.url, self.timeout, self.pos = url, timeout, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cadence-benchmark-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
            self.size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        return self.pos

    def readinto(self, buf) -> int:  # type: ignore[no-untyped-def]
        n = len(buf)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}",
                                                        "User-Agent": "cadence-benchmark-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            data = resp.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def decode_wav_channel0(blob: bytes) -> tuple[np.ndarray, int, int]:
    with wave.open(io.BytesIO(blob)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM RIR")
        n_ch, fs = w.getnchannels(), w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, n_ch)
    return pcm[:, 0].copy(), fs, n_ch


def fetch_live(raw_dir: Path | None = RAW_DIR) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(ZIP_URL), buffer_size=1 << 16))
    signals, lengths, members = [], [], []
    for name in SELECTED_RIRS:
        blob = zf.read(MEMBER_PREFIX + name)
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / name).write_bytes(blob)
        pcm, fs, n_ch = decode_wav_channel0(blob)
        if fs != FS_HZ:
            raise ValueError(f"{name}: unexpected sampling rate {fs}")
        pcm = pcm[: int(MAX_SECONDS * fs)]
        signals.append(pcm)
        lengths.append(pcm.size)
        members.append({"member": MEMBER_PREFIX + name, "raw_sha256": sha256_bytes(blob), "n_bytes": len(blob),
                        "n_channels": n_ch, "kept_samples": int(pcm.size)})
    packed = np.zeros((len(signals), max(lengths)), dtype=np.int16)
    for i, sig in enumerate(signals):
        packed[i, : sig.size] = sig
    arrays = {"rir_int16": packed, "lengths": np.array(lengths, dtype=np.int64),
              "names": np.array(SELECTED_RIRS), "fs_hz": np.array(FS_HZ)}
    meta = {"dataset": DATASET_ID, "zip_url": ZIP_URL, "zip_bytes": zf.fp.raw.size if hasattr(zf.fp, "raw") else None,
            "members": members, "license": "Apache License 2.0 (OpenSLR SLR28)",
            "preprocessing": f"channel 0, 16-bit PCM, truncated to <= {MAX_SECONDS:g} s; zero-padded rows"}
    return arrays, meta


def write_snapshot(arrays: dict[str, np.ndarray], meta: dict[str, Any], fetched_utc: str | None = None) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    blob = buf.getvalue()
    SNAPSHOT_PATH.write_bytes(blob)
    manifest = {**meta, "snapshot_file": SNAPSHOT_PATH.name, "snapshot_sha256": sha256_bytes(blob),
                "snapshot_bytes": len(blob),
                "fetched_utc": fetched_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "schema": {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()}}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_npz(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def synthetic_fallback(seed: int = 42) -> dict[str, np.ndarray]:
    """Deterministic PCG64 exponential-decay RIRs (T60 0.2-2.0 s) with the snapshot schema."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    t60s = np.linspace(0.2, 2.0, len(SELECTED_RIRS))
    n = int(MAX_SECONDS * FS_HZ)
    t = np.arange(n) / FS_HZ
    rows = []
    for t60 in t60s:
        rir = np.exp(-3.0 * np.log(10.0) * t / t60) * rng.standard_normal(n)
        rir[0] = 4.0
        rir += 1e-4 * rng.standard_normal(n)
        rows.append(np.round(8000.0 * rir / np.max(np.abs(rir))).astype(np.int16))
    return {"rir_int16": np.stack(rows), "lengths": np.full(len(rows), n, dtype=np.int64),
            "names": np.array([f"synthetic_{i:02d}" for i in range(len(rows))]), "fs_hz": np.array(FS_HZ)}


def load_benchmark(prefer_live: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if prefer_live:
        try:
            arrays, _ = fetch_live(raw_dir=None)
            return arrays, {"data_source": SOURCE_LIVE, "dataset": DATASET_ID, "snapshot_sha256": None}
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[cadence] live fetch failed ({exc!r}); falling back to cache")
    if SNAPSHOT_PATH.is_file() and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        blob = SNAPSHOT_PATH.read_bytes()
        digest = sha256_bytes(blob)
        if digest == manifest.get("snapshot_sha256"):
            return _load_npz(blob), {"data_source": SOURCE_CACHED, "dataset": DATASET_ID,
                                     "snapshot_sha256": digest, "fetched_utc": manifest.get("fetched_utc")}
        print(f"[cadence] cache checksum mismatch ({digest[:12]}); using synthetic fallback")
    return synthetic_fallback(), {"data_source": SOURCE_FALLBACK, "dataset": DATASET_ID, "snapshot_sha256": None}
