#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Synapse 1/4] Running CP1 forward/inverse benchmark (seed=42, PCG64) ==="
python3 scripts/run_synapse.py

echo "=== [Synapse 2/4] Running CP2 2D rank x SNR & sensor-density sweeps (seed=42, PCG64) ==="
python3 scripts/run_cp2.py

echo "=== [Synapse 3/4] Running CP2b empirical PhysioNet EEGMMIDB validation + paired bootstrap/tests (cached snapshot) ==="
python3 scripts/run_empirical.py
(cd results && sha256sum -c cp1_summary.sha256 cp2_sweep.sha256 empirical_summary.sha256)

echo "=== [Synapse 4/4] Running pytest suite ==="
PYTHONPATH=. pytest -q
