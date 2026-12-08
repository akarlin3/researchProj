#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Cadence 1/4] Running CP1 acoustic benchmark (seed=42, PCG64) ==="
python3 scripts/run_cadence.py

echo "=== [Cadence 2/4] Running CP2 2D RT60 x SNR & ERB filterbank sweep (seed=42, PCG64) ==="
python3 scripts/run_cp2.py

echo "=== [Cadence 3/4] Running CP2b empirical OpenSLR SLR28 real-RIR validation + clustered inference ==="
python3 scripts/run_empirical.py

echo "=== [Cadence 4/4] Running pytest suite ==="
PYTHONPATH=. pytest -q
