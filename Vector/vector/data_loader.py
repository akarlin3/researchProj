"""Public-benchmark loader for Vector CP2b: CMU Delphi Epidata FluView (CDC ILINet) reporting-lag vintages.

Zero-auth queries of https://api.delphi.cmu.edu/epidata/fluview/ for the national and four HHS-region ILINet series
(2010w40-2020w20, ten pre-COVID seasons) at fixed reporting lags 0, 1, 2, 4, 8 weeks plus the latest (final) issue,
cached as `data/cache/delphi_fluview_vintages.csv` + SHA-256 `manifest.json` for deterministic offline replay, with
a clearly labelled PCG64(42) synthetic fallback when neither live nor cached data are available.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
SNAPSHOT_PATH = CACHE_DIR / "delphi_fluview_vintages.csv"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

DATASET_ID = "delphi-epidata:fluview"
API_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
REGIONS: tuple[str, ...] = ("nat", "hhs2", "hhs4", "hhs6", "hhs9")
EPIWEEKS = "201040-202020"
LAGS: tuple[int, ...] = (0, 1, 2, 4, 8)
VINTAGES: tuple[str, ...] = tuple(f"lag{lag}" for lag in LAGS) + ("final",)
COLUMNS = ("region", "epiweek", "vintage", "issue", "lag", "num_ili", "num_patients", "wili")
SOURCE_LIVE = "public_benchmark_live"
SOURCE_CACHED = "public_benchmark_cached"
SOURCE_FALLBACK = "synthetic_fallback"


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _query(params: dict[str, str]) -> tuple[str, list[dict[str, Any]]]:
    url = API_URL + "?" + urllib.parse.urlencode(params, safe=",-")
    req = urllib.request.Request(url, headers={"User-Agent": "vector-benchmark-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed https endpoint
        payload = json.loads(resp.read())
    if payload.get("result") != 1:
        raise RuntimeError(f"Delphi Epidata error for {url}: {payload.get('message')}")
    return url, payload["epidata"]


def fetch_live() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    queries = []
    base = {"regions": ",".join(REGIONS), "epiweeks": EPIWEEKS}
    for vintage in VINTAGES:
        params = dict(base)
        if vintage != "final":
            params["lag"] = vintage[3:]
        url, data = _query(params)
        queries.append({"vintage": vintage, "url": url, "n_rows": len(data)})
        for rec in data:
            if rec.get("num_ili") is None or rec.get("num_patients") is None:
                continue
            rows.append({"region": rec["region"], "epiweek": int(rec["epiweek"]), "vintage": vintage,
                         "issue": int(rec["issue"]), "lag": int(rec["lag"]), "num_ili": int(rec["num_ili"]),
                         "num_patients": int(rec["num_patients"]), "wili": round(float(rec["wili"]), 5)})
    rows.sort(key=lambda r: (r["region"], r["epiweek"], VINTAGES.index(r["vintage"])))
    meta = {"dataset": DATASET_ID, "api_url": API_URL, "regions": list(REGIONS), "epiweeks": EPIWEEKS,
            "vintages": list(VINTAGES), "queries": queries,
            "license": "Delphi Epidata API terms (public, attribution); underlying CDC ILINet data are public domain"}
    return rows, meta


def rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in COLUMNS})
    return buf.getvalue().encode("utf-8")


def parse_csv_bytes(blob: bytes) -> list[dict[str, Any]]:
    out = []
    for r in csv.DictReader(io.StringIO(blob.decode("utf-8"))):
        out.append({"region": r["region"], "epiweek": int(r["epiweek"]), "vintage": r["vintage"],
                    "issue": int(r["issue"]), "lag": int(r["lag"]), "num_ili": int(r["num_ili"]),
                    "num_patients": int(r["num_patients"]), "wili": float(r["wili"])})
    return out


def write_snapshot(rows: list[dict[str, Any]], meta: dict[str, Any], fetched_utc: str | None = None) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blob = rows_to_csv_bytes(rows)
    SNAPSHOT_PATH.write_bytes(blob)
    manifest = {**meta, "snapshot_file": SNAPSHOT_PATH.name, "snapshot_sha256": sha256_bytes(blob),
                "snapshot_bytes": len(blob), "n_rows": len(rows), "columns": list(COLUMNS),
                "fetched_utc": fetched_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _epiweeks_range(start: int = 201040, end: int = 202020) -> list[int]:
    weeks, y, w = [], start // 100, start % 100
    while y * 100 + w <= end:
        weeks.append(y * 100 + w)
        w += 1
        if w > (53 if y in (2014, 2020) else 52):
            y, w = y + 1, 1
    return weeks


def _advance(epiweek: int, k: int) -> int:
    weeks = _epiweeks_range(201040, 202152)
    return weeks[weeks.index(epiweek) + k]


def synthetic_fallback(seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic PCG64 seasonal ILI curves with multiplicative under-reporting that decays with lag."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    weeks = _epiweeks_range()
    rows = []
    for region in REGIONS:
        base = 20000.0 if region == "nat" else 4000.0
        for i, ew in enumerate(weeks):
            phase = ((i + 12) % 52) / 52.0
            final = base * (1.0 + 4.0 * np.exp(-((phase - 0.35) / 0.08) ** 2)) * rng.lognormal(0.0, 0.05)
            for vintage, lag in zip(VINTAGES, LAGS + (104,)):
                frac = 1.0 - 0.12 * np.exp(-lag / 2.0) if vintage != "final" else 1.0
                val = int(round(final * frac))
                rows.append({"region": region, "epiweek": ew, "vintage": vintage, "issue": _advance(ew, lag),
                             "lag": lag, "num_ili": val, "num_patients": int(val * 40), "wili": 2.5})
    return rows


def load_benchmark(prefer_live: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if prefer_live:
        try:
            rows, _ = fetch_live()
            return rows, {"data_source": SOURCE_LIVE, "dataset": DATASET_ID, "snapshot_sha256": None}
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[vector] live fetch failed ({exc!r}); falling back to cache")
    if SNAPSHOT_PATH.is_file() and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        blob = SNAPSHOT_PATH.read_bytes()
        digest = sha256_bytes(blob)
        if digest == manifest.get("snapshot_sha256"):
            return parse_csv_bytes(blob), {"data_source": SOURCE_CACHED, "dataset": DATASET_ID,
                                           "snapshot_sha256": digest, "fetched_utc": manifest.get("fetched_utc")}
        print(f"[vector] cache checksum mismatch ({digest[:12]}); using synthetic fallback")
    return synthetic_fallback(), {"data_source": SOURCE_FALLBACK, "dataset": DATASET_ID, "snapshot_sha256": None}
