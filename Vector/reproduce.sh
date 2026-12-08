#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Vector 1/4] Running CP1 outbreak reporting-lag benchmark (seed=42, PCG64) ==="
python3 scripts/run_vector.py

echo "=== [Vector 2/4] Running CP2 5x5 reporting-delay x asymmetric-loss sweep (seed=42, PCG64) ==="
python3 scripts/run_cp2.py

echo "=== [Vector 3/4] Running CP2b empirical CMU Delphi FluView validation with MBB CIs & paired tests ==="
python3 scripts/run_empirical.py
(cd results && sha256sum -c cp1_summary.json.sha256 cp2_sweep.json.sha256 empirical_summary.json.sha256)

echo "=== [Vector 4/4] Running pytest suite ==="
PYTHONPATH=. pytest -q
