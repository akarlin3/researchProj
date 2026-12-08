#!/usr/bin/env python3
"""Run all Project Procrustes experiments (seed = 20261111) and write results/procrustes_results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from procrustes.experiments import MASTER_SEED, run_procrustes_suite


def main() -> int:
    out_path = ROOT / "results" / "procrustes_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running Project Procrustes benchmark suite (seed={MASTER_SEED})...")
    results = run_procrustes_suite(seed=MASTER_SEED)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved results -> {out_path} ({results['metadata']['runtime_seconds']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
