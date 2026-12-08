"""Public-benchmark loader for Quench CP2b: NIST PFHub Benchmark 1 (spinodal decomposition, 1a/1b).

Live zero-auth fetch of the PFHub result pages (pages.nist.gov/pfhub) whose embedded Plotly payloads carry every
community upload's free-energy trajectory F(t) -> compact `data/cache/pfhub_bm1_reference.json` + SHA-256
`manifest.json` -> deterministic offline replay, with a labelled synthetic fallback when no cache is available.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html as htmllib
import json
from pathlib import Path
import re
from typing import Any
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT_PATH = CACHE_DIR / "pfhub_bm1_reference.json"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

DATASET_ID = "nist-pfhub:benchmark1"
SPEC_URL = "https://pages.nist.gov/pfhub/benchmarks/benchmark1.ipynb/"
RESULT_URLS = {
    "1a": "https://pages.nist.gov/pfhub/results/benchmark1a.1.ipynb/",
    "1b": "https://pages.nist.gov/pfhub/results/benchmark1b.1.ipynb/",
}
SPEC_TOKENS = ("0.105", "0.087", "0.025", "0.15", "0.07", "0.02")  # IC wavenumbers in the official spec
SOURCE_LIVE = "public_benchmark_live"
SOURCE_CACHED = "public_benchmark_cached"
SOURCE_FALLBACK = "synthetic_fallback"
MAX_POINTS = 240


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _http_get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "quench-benchmark-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
        return resp.read()


def extract_free_energy_traces(page: str) -> list[dict[str, Any]]:
    """Parse the first Plotly figure (free energy vs simulated time) from a PFHub result page."""
    m = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', page)
    if m is None:
        raise ValueError("No Plotly payload found in PFHub result page")
    data, _ = json.JSONDecoder().raw_decode(page[m.end():])
    traces = []
    for tr in data:
        if "Free Energy" not in tr.get("hovertemplate", ""):
            continue
        t = np.asarray(tr["x"], dtype=float)
        f = np.asarray(tr["y"], dtype=float)
        ok = np.isfinite(t) & np.isfinite(f)
        t, f = t[ok], f[ok]
        order = np.argsort(t, kind="stable")
        t, f = t[order], f[order]
        if t.size > MAX_POINTS:  # keep exact uploaded samples on a log-spaced index subset
            pos = np.unique(np.searchsorted(t, np.geomspace(max(t[t > 0].min(), 1e-3), t.max(), MAX_POINTS)))
            pos = np.unique(np.concatenate([[0], np.clip(pos, 0, t.size - 1), [t.size - 1]]))
            t, f = t[pos], f[pos]
        traces.append({"name": str(tr["name"]), "n_uploaded_points": int(len(tr["x"])),
                       "time": [float(v) for v in t], "free_energy": [float(v) for v in f]})
    return traces


def fetch_live(raw_dir: Path | None = RAW_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    spec_blob = _http_get(SPEC_URL)
    spec_text = htmllib.unescape(re.sub(r"<[^>]+>", " ", spec_blob.decode("utf-8", "replace")))
    missing = [tok for tok in SPEC_TOKENS if tok not in spec_text]
    if missing:
        raise ValueError(f"PFHub BM1 specification page is missing expected IC tokens {missing}")
    snapshot: dict[str, Any] = {"benchmark": "PFHub Benchmark 1 (spinodal decomposition)",
                                "parameters": {"c0": 0.5, "epsilon": 0.01, "c_alpha": 0.3, "c_beta": 0.7,
                                               "rho_s": 5.0, "kappa": 2.0, "M": 5.0, "domain": [200.0, 200.0]},
                                "variants": {}}
    pages = []
    for variant, url in RESULT_URLS.items():
        blob = _http_get(url)
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"benchmark{variant}.html").write_bytes(blob)
        traces = extract_free_energy_traces(blob.decode("utf-8"))
        snapshot["variants"][variant] = traces
        pages.append({"variant": variant, "url": url, "raw_sha256": sha256_bytes(blob), "n_bytes": len(blob),
                      "n_traces": len(traces)})
    meta = {"dataset": DATASET_ID, "spec_url": SPEC_URL, "spec_sha256": sha256_bytes(spec_blob),
            "result_pages": pages, "license": "NIST public-domain software/data (PFHub, usnistgov/pfhub)",
            "preprocessing": f"Plotly free-energy traces; >{MAX_POINTS}-point uploads subsampled on a "
                             "log-spaced index grid (exact uploaded values retained)"}
    return snapshot, meta


def write_snapshot(snapshot: dict[str, Any], meta: dict[str, Any], fetched_utc: str | None = None) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(snapshot, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    SNAPSHOT_PATH.write_bytes(blob)
    manifest = {**meta, "snapshot_file": SNAPSHOT_PATH.name, "snapshot_sha256": sha256_bytes(blob),
                "snapshot_bytes": len(blob),
                "fetched_utc": fetched_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def synthetic_fallback() -> dict[str, Any]:
    """Deterministic stand-in: a smooth coarsening law F(t) = F_inf + (F0 - F_inf)/(1 + (t/tau)^0.6)."""
    t = np.geomspace(1.0, 1e4, 60)
    traces = []
    for k, (finf, tau) in enumerate(((60.0, 40.0), (62.0, 45.0), (58.0, 38.0))):
        f = finf + (319.09 - finf) / (1.0 + (t / tau) ** 0.6)
        traces.append({"name": f"synthetic_{k}", "n_uploaded_points": t.size,
                       "time": [float(v) for v in t], "free_energy": [float(v) for v in f]})
    return {"benchmark": "synthetic fallback", "parameters": {}, "variants": {"1a": traces, "1b": traces}}


def load_benchmark(prefer_live: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    if prefer_live:
        try:
            snap, _ = fetch_live(raw_dir=None)
            return snap, {"data_source": SOURCE_LIVE, "dataset": DATASET_ID, "snapshot_sha256": None}
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[quench] live fetch failed ({exc!r}); falling back to cache")
    if SNAPSHOT_PATH.is_file() and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        blob = SNAPSHOT_PATH.read_bytes()
        digest = sha256_bytes(blob)
        if digest == manifest.get("snapshot_sha256"):
            return json.loads(blob), {"data_source": SOURCE_CACHED, "dataset": DATASET_ID,
                                      "snapshot_sha256": digest, "fetched_utc": manifest.get("fetched_utc")}
        print(f"[quench] cache checksum mismatch ({digest[:12]}); using synthetic fallback")
    return synthetic_fallback(), {"data_source": SOURCE_FALLBACK, "dataset": DATASET_ID, "snapshot_sha256": None}
