#!/usr/bin/env python3
"""Zero-auth HTTP-Range fetch of 19 real OpenSLR SLR28 RIRs -> data/cache/slr28_rirs_snapshot.npz + manifest.json."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cadence.data_loader import SNAPSHOT_PATH, fetch_live, write_snapshot  # noqa: E402


def main() -> int:
    arrays, meta = fetch_live()
    manifest = write_snapshot(arrays, meta, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    print(f"Wrote {SNAPSHOT_PATH.relative_to(ROOT)} ({manifest['snapshot_bytes']} B, "
          f"sha256={manifest['snapshot_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
