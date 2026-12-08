#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Tracer 1/4] Generating deterministic results/cp1_summary.json ==="
python3 scripts/run_cp1.py

echo "=== [Tracer 2/4] Generating deterministic results/cp2_sweep.json ==="
python3 scripts/run_cp2.py

echo "=== [Tracer 3/4] Running offline public-benchmark validation (results/empirical_summary.json) ==="
python3 scripts/run_empirical.py

echo "=== [Tracer 4/4] Running pytest -q ==="
PYTHONPATH=. pytest -q
