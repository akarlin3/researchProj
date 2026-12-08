"""Public-benchmark loader for Parallax CP2b: ESA Gaia DR3 stratified sample + Bailer-Jones (2021) distances.

Three fixed sky fields spanning dust columns (North Galactic Pole, Taurus, Galactic bulge window) are queried
for `gaiadr3.gaia_source` sources with GSP-Phot extinction and joined to the Bailer-Jones et al. (2021) geometric
distances. Primary endpoint: ESA Gaia Archive TAP+ (ADQL, CSV, no login). Because the anonymous ESA queue is
frequently saturated (HTTP 429), the fetcher falls back to the CDS VizieR mirrors of the same catalogues
(I/355/gaiadr3, I/352/gedr3dis) and records which endpoint served the data. A deterministic stratified subsample
(<= 1000 sources per parallax_over_error band) is cached as `data/cache/gaia_dr3_sample.csv` + SHA-256
`manifest.json`; a labelled PCG64(42) synthetic fallback is used only when neither live nor cached data exist.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT_PATH = CACHE_DIR / "gaia_dr3_sample.csv"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

DATASET_ID = "esa-gaia:dr3/gaia_source+bailer-jones2021"
ESA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
VIZIER_MIRRORS = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv")
# (name, ra_deg, dec_deg, radius_deg)
FIELDS: tuple[tuple[str, float, float, float], ...] = (
    ("ngp", 192.86, 27.13, 1.0),
    ("taurus", 60.0, 20.0, 0.7),
    ("bulge", 270.0, -30.0, 0.1),
)
STRATA: tuple[tuple[str, float, float], ...] = (("low", -np.inf, 5.0), ("medium", 5.0, 20.0), ("high", 20.0, np.inf))
PER_STRATUM = 1000
COLUMNS = ("source_id", "field", "l", "b", "parallax", "parallax_error", "parallax_over_error", "phot_g_mean_mag",
           "bp_rp", "ag_gspphot", "ruwe", "r_med_geo", "r_lo_geo", "r_hi_geo", "snr_stratum")
SOURCE_LIVE = "public_benchmark_live"
SOURCE_CACHED = "public_benchmark_cached"
SOURCE_FALLBACK = "synthetic_fallback"
UA = {"User-Agent": "parallax-benchmark-fetcher/1.0"}


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _get(url: str, timeout: float = 300.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def esa_adql(field: tuple[str, float, float, float]) -> str:
    _, ra, dec, rad = field
    return (
        "SELECT g.source_id, g.l, g.b, g.parallax, g.parallax_error, g.parallax_over_error, g.phot_g_mean_mag, "
        "g.bp_rp, g.ag_gspphot, g.ruwe, d.r_med_geo, d.r_lo_geo, d.r_hi_geo "
        "FROM gaiadr3.gaia_source AS g LEFT OUTER JOIN external.gaiaedr3_distance AS d ON g.source_id = d.source_id "
        f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, {rad})) "
        "AND g.ag_gspphot IS NOT NULL AND g.parallax IS NOT NULL"
    )


def _fetch_esa(field: tuple[str, float, float, float], retries: int = 3) -> tuple[list[dict[str, str]], str]:
    params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": esa_adql(field)}
    url = ESA_TAP_SYNC + "?" + urllib.parse.urlencode(params)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            text = _get(url).decode("utf-8")
            return list(csv.DictReader(io.StringIO(text))), url
        except urllib.error.HTTPError as exc:  # 429 = anonymous queue saturated
            last = exc
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"ESA Gaia TAP+ unavailable: {last!r}")


def _parse_vizier_tsv(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return []
    header = [h.strip() for h in lines[0].split("\t")]
    rows = []
    for ln in lines[3:]:  # skip units + dashes rows
        cells = [c.strip() for c in ln.split("\t")]
        if len(cells) == len(header):
            rows.append(dict(zip(header, cells)))
    return rows


def _fetch_vizier(field: tuple[str, float, float, float], mirror: str) -> tuple[list[dict[str, str]], list[str]]:
    _, ra, dec, rad = field
    cone = {"-c": f"{ra:+.4f} {dec:+.4f}", "-c.rd": f"{rad}", "-out.max": "100000"}
    q_main = {"-source": "I/355/gaiadr3", "-out": "Source,GLON,GLAT,Plx,e_Plx,RPlx,Gmag,BP-RP,AG,RUWE",
              "AG": ">=0", **cone}
    q_dist = {"-source": "I/352/gedr3dis", "-out": "Source,rgeo,b_rgeo,B_rgeo", **cone}
    url_main = mirror + "?" + urllib.parse.urlencode(q_main)
    url_dist = mirror + "?" + urllib.parse.urlencode(q_dist)
    main = _parse_vizier_tsv(_get(url_main).decode("utf-8"))
    dist = {r["Source"]: r for r in _parse_vizier_tsv(_get(url_dist).decode("utf-8"))}
    if not main:
        raise RuntimeError(f"VizieR mirror {mirror} returned no rows")
    rows = []
    for r in main:
        d = dist.get(r["Source"], {})
        rows.append({"source_id": r["Source"], "l": r["GLON"], "b": r["GLAT"], "parallax": r["Plx"],
                     "parallax_error": r["e_Plx"], "parallax_over_error": r["RPlx"], "phot_g_mean_mag": r["Gmag"],
                     "bp_rp": r["BP-RP"], "ag_gspphot": r["AG"], "ruwe": r["RUWE"], "r_med_geo": d.get("rgeo", ""),
                     "r_lo_geo": d.get("b_rgeo", ""), "r_hi_geo": d.get("B_rgeo", "")})
    return rows, [url_main, url_dist]


def _num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def stratified_sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic stratification: per parallax_over_error band, sort by source_id and take an even stride."""
    clean = [r for r in rows if np.isfinite(r["parallax"]) and np.isfinite(r["parallax_error"])
             and np.isfinite(r["ag_gspphot"]) and np.isfinite(r["r_med_geo"]) and r["parallax_error"] > 0]
    out = []
    for name, lo, hi in STRATA:
        band = sorted((r for r in clean if lo <= r["parallax_over_error"] < hi), key=lambda r: int(r["source_id"]))
        if len(band) > PER_STRATUM:
            idx = np.floor(np.arange(PER_STRATUM) * len(band) / PER_STRATUM).astype(int)
            band = [band[i] for i in idx]
        for r in band:
            out.append({**r, "snr_stratum": name})
    return out


def fetch_live(raw_dir: Path | None = RAW_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pooled: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    endpoint = None
    for field in FIELDS:
        rows: list[dict[str, str]] | None = None
        try:
            rows, url = _fetch_esa(field)
            endpoint, urls = "esa_gaia_tap_plus", [url]
        except Exception as exc:  # noqa: BLE001 - fall back to the CDS VizieR mirrors of the same catalogues
            print(f"[parallax] ESA TAP+ failed for field {field[0]} ({exc}); trying VizieR mirrors")
            for mirror in VIZIER_MIRRORS:
                try:
                    rows, urls = _fetch_vizier(field, mirror)
                    endpoint = f"cds_vizier_mirror:{urllib.parse.urlparse(mirror).netloc}"
                    break
                except Exception as exc2:  # noqa: BLE001
                    print(f"[parallax] VizieR mirror {mirror} failed ({exc2})")
        if rows is None:
            raise RuntimeError(f"No Gaia DR3 endpoint answered for field {field[0]}")
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"gaia_{field[0]}.json").write_text(json.dumps(rows), encoding="utf-8")
        queries.append({"field": field[0], "ra_deg": field[1], "dec_deg": field[2], "radius_deg": field[3],
                        "endpoint": endpoint, "urls": urls, "n_rows": len(rows)})
        for r in rows:
            pooled.append({"source_id": str(r["source_id"]).strip(), "field": field[0],
                           **{k: _num(r[k]) for k in COLUMNS[2:-1]}})
    sample = stratified_sample(pooled)
    meta = {"dataset": DATASET_ID, "esa_tap_sync": ESA_TAP_SYNC, "esa_adql_template": esa_adql(("f", 0.0, 0.0, 1.0)),
            "vizier_catalogues": ["I/355/gaiadr3 (Gaia DR3 gaia_source)", "I/352/gedr3dis (Bailer-Jones+ 2021)"],
            "fields": queries, "strata": [[n, lo, hi] for n, lo, hi in STRATA], "per_stratum": PER_STRATUM,
            "n_pooled": len(pooled), "license": "ESA Gaia data: CC BY-SA 3.0 IGO (cite Gaia Collaboration)"}
    return sample, meta


def rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in COLUMNS})
    return buf.getvalue().encode("utf-8")


def parse_csv_bytes(blob: bytes) -> list[dict[str, Any]]:
    out = []
    for r in csv.DictReader(io.StringIO(blob.decode("utf-8"))):
        out.append({"source_id": r["source_id"], "field": r["field"], "snr_stratum": r["snr_stratum"],
                    **{k: _num(r[k]) for k in COLUMNS[2:-1]}})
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


def synthetic_fallback(seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic PCG64 stand-in with the snapshot schema (exponentially decreasing space density)."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    rows = []
    for name, lo, hi in STRATA:
        for k in range(300):
            r_true = float(rng.gamma(3.0, 450.0)) + 20.0
            snr_target = {"low": 2.5, "medium": 10.0, "high": 40.0}[name]
            sig = (1000.0 / r_true) / snr_target
            plx = 1000.0 / r_true + sig * float(rng.standard_normal())
            ag = float(rng.gamma(1.5, 0.3))
            rows.append({"source_id": str(10_000_000 + len(rows)), "field": "synthetic", "l": 0.0, "b": 45.0,
                         "parallax": plx, "parallax_error": sig, "parallax_over_error": plx / sig,
                         "phot_g_mean_mag": 15.0, "bp_rp": 0.8 + 0.5 * ag, "ag_gspphot": ag, "ruwe": 1.0,
                         "r_med_geo": r_true, "r_lo_geo": 0.8 * r_true, "r_hi_geo": 1.2 * r_true,
                         "snr_stratum": name})
    return rows


def load_benchmark(prefer_live: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if prefer_live:
        try:
            rows, _ = fetch_live(raw_dir=None)
            return rows, {"data_source": SOURCE_LIVE, "dataset": DATASET_ID, "snapshot_sha256": None}
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[parallax] live fetch failed ({exc!r}); falling back to cache")
    if SNAPSHOT_PATH.is_file() and MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        blob = SNAPSHOT_PATH.read_bytes()
        digest = sha256_bytes(blob)
        if digest == manifest.get("snapshot_sha256"):
            return parse_csv_bytes(blob), {"data_source": SOURCE_CACHED, "dataset": DATASET_ID,
                                           "snapshot_sha256": digest, "fetched_utc": manifest.get("fetched_utc")}
        print(f"[parallax] cache checksum mismatch ({digest[:12]}); using synthetic fallback")
    return synthetic_fallback(), {"data_source": SOURCE_FALLBACK, "dataset": DATASET_ID, "snapshot_sha256": None}
