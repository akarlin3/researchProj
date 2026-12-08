#!/usr/bin/env python3
"""Run deterministic CP2 sweep for Tracer and write results/cp2_sweep.json."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracer.cp2_sweep import run_cp2_study


def main() -> None:
    t0 = time.perf_counter()
    out_path = ROOT / "results" / "cp2_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweep = run_cp2_study(seed=42, n_trials_primary=40, n_trials_grid=16, n_boot=2000)
    out_path.write_text(json.dumps(sweep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(
        f"[Tracer] Wrote {out_path} in {elapsed:.2f}s "
        f"(payload_sha256={sweep['payload_sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
