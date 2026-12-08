#!/usr/bin/env python3
"""Fetch and cache public FRED/ALFRED inflation and expectation CSVs for Project Ledger.

Downloaded raw CSVs are stored under ``Ledger/data/raw/`` (git-ignored). When
network access is unavailable, the script reports cached vs. unavailable series
cleanly without failing the offline deterministic fixture workflow.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

LEDGER_ROOT = Path(__file__).resolve().parent.parent
if str(LEDGER_ROOT) not in sys.path:
    sys.path.insert(0, str(LEDGER_ROOT))

from ledger.data import (  # noqa: E402
    DEFAULT_PUBLIC_EXPECTATION_SERIES,
    DEFAULT_PUBLIC_REALIZED_SERIES,
    DEFAULT_PUBLIC_SURVEY_SERIES,
    fetch_fred_series,
    fetch_nyfed_sce_series,
    fetch_philly_spf_series,
)

DEFAULT_CACHE_DIR = LEDGER_ROOT / "data" / "raw"


def default_series_ids() -> List[str]:
    """Return canonical FRED series IDs fetched by Project Ledger."""
    expectation_ids = [item[0] for item in DEFAULT_PUBLIC_EXPECTATION_SERIES]
    return list(DEFAULT_PUBLIC_REALIZED_SERIES) + expectation_ids + ["FEDFUNDS"]


def fetch_all_public_series(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    series_ids: Optional[List[str]] = None,
    vintage_date: Optional[str] = None,
    force_refresh: bool = False,
    timeout: float = 15.0,
    include_surveys: bool = True,
) -> Dict[str, object]:
    """Fetch/cache all requested public FRED and NY Fed / Philly Fed survey series."""
    ids = series_ids or default_series_ids()
    results: Dict[str, Dict[str, object]] = {}
    fetched = 0
    cached = 0
    failed = 0

    for sid in ids:
        try:
            obs, origin = fetch_fred_series(
                sid,
                cache_dir=cache_dir,
                timeout=timeout,
                vintage_date=vintage_date,
                force_refresh=force_refresh,
                allow_network=True,
            )
            if origin == "network":
                fetched += 1
            else:
                cached += 1
            results[sid] = {
                "status": "ok",
                "origin": origin,
                "count": len(obs),
                "start_date": obs[0][0].isoformat(),
                "end_date": obs[-1][0].isoformat(),
            }
        except RuntimeError as exc:
            failed += 1
            results[sid] = {
                "status": "unavailable",
                "error": str(exc),
            }

    if include_surveys and series_ids is None:
        survey_results: Dict[str, tuple] = {}
        try:
            survey_results.update(
                fetch_nyfed_sce_series(
                    cache_dir=cache_dir,
                    timeout=timeout,
                    force_refresh=force_refresh,
                    allow_network=True,
                )
            )
        except RuntimeError as exc:
            results["NYFED_SCE_FETCH"] = {"status": "unavailable", "error": str(exc)}
        try:
            survey_results.update(
                fetch_philly_spf_series(
                    cache_dir=cache_dir,
                    timeout=timeout,
                    force_refresh=force_refresh,
                    allow_network=True,
                )
            )
        except RuntimeError as exc:
            results["PHILLY_SPF_FETCH"] = {"status": "unavailable", "error": str(exc)}

        for sid, _, _ in DEFAULT_PUBLIC_SURVEY_SERIES:
            if sid in survey_results:
                obs, origin = survey_results[sid]
                if origin == "network":
                    fetched += 1
                else:
                    cached += 1
                results[sid] = {
                    "status": "ok",
                    "origin": origin,
                    "count": len(obs),
                    "start_date": obs[0][0].isoformat(),
                    "end_date": obs[-1][0].isoformat(),
                }
            else:
                failed += 1
                results[sid] = {
                    "status": "unavailable",
                    "error": f"Survey series {sid!r} could not be fetched or loaded from cache.",
                }

    total_count = len(ids) + (len(DEFAULT_PUBLIC_SURVEY_SERIES) if (include_surveys and series_ids is None) else 0)
    return {
        "cache_dir": str(cache_dir),
        "vintage_date": vintage_date,
        "summary": {
            "total": total_count,
            "fetched_network": fetched,
            "loaded_cache": cached,
            "unavailable": failed,
        },
        "series": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and cache public FRED/ALFRED series for Project Ledger."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory to store downloaded raw CSVs (git-ignored).",
    )
    parser.add_argument(
        "--series",
        nargs="+",
        default=None,
        help="Optional subset of FRED series IDs to fetch.",
    )
    parser.add_argument(
        "--vintage-date",
        type=str,
        default=None,
        help="Optional ALFRED vintage date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a cached CSV already exists.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-request HTTP timeout in seconds.",
    )
    args = parser.parse_args()

    manifest = fetch_all_public_series(
        cache_dir=args.cache_dir,
        series_ids=args.series,
        vintage_date=args.vintage_date,
        force_refresh=args.force,
        timeout=args.timeout,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
