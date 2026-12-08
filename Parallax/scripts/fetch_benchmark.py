#!/usr/bin/env python3
"""Zero-auth live fetch of ESA Gaia DR3 (+Bailer-Jones 2021 distances) stratified sample -> data/cache/gaia_dr3_sample.csv + manifest.json."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parallax.data_loader import SNAPSHOT_PATH, fetch_live, write_snapshot  # noqa: E402


def main() -> int:
    rows, meta = fetch_live()
    manifest = write_snapshot(rows, meta)
    print(f"Wrote {SNAPSHOT_PATH.relative_to(ROOT)} ({manifest['n_rows']} rows, {manifest['snapshot_bytes']} B, "
          f"sha256={manifest['snapshot_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
