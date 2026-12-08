#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Quench 1/4] Running CP1 finite-size & coarse-graining benchmark (seed=42, PCG64) ==="
python3 scripts/run_quench.py

echo "=== [Quench 2/4] Running CP2 24-cell L x quench-regime phase sweep (seed=42, PCG64) ==="
python3 scripts/run_cp2.py

echo "=== [Quench 3/4] Running CP2b empirical NIST PFHub Benchmark 1 validation + B=2000 bootstrap CIs ==="
python3 scripts/run_empirical.py

echo "=== [Quench 4/4] Running pytest suite ==="
PYTHONPATH=. pytest -q
