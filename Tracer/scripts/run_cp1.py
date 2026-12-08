#!/usr/bin/env python3
"""Run deterministic CP1 benchmark for Tracer and write results/cp1_summary.json."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracer.aif_aliasing import run_cp1_study


def main() -> None:
    out_path = ROOT / "results" / "cp1_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = run_cp1_study(n_trials=40, seed=42)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[Tracer] Wrote {out_path} (payload_sha256={summary['payload_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
