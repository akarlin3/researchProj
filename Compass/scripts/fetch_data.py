#!/usr/bin/env python3
"""Fetch and cache OSIPI TF2.4 / clinical abdominal IVIM protocols for Compass v0.2."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compass.data_loader import fetch_and_cache_ivim_protocols


def main() -> None:
    manifest = fetch_and_cache_ivim_protocols()
    info = manifest["files"]["ivim_protocols.json"]
    print(
        f"[Compass] Cached ivim_protocols.json ({info['bytes']} B, "
        f"data_source={manifest['data_source']}, sha256={info['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
