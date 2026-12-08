#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Parallax 1/4] Regenerating CP1 benchmark summary + .sha256 (seed=42, PCG64) ==="
python3 scripts/run_parallax.py

echo "=== [Parallax 2/4] Regenerating CP2 2D SNR x misspecification sweep + .sha256 (seed=42, PCG64) ==="
python3 scripts/run_cp2.py

echo "=== [Parallax 3/4] Running CP2b empirical Gaia DR3 validation (B=2,000 CIs & tests, cached snapshot) ==="
python3 scripts/run_empirical.py

echo "=== [Parallax 4/4] Running pytest suite ==="
PYTHONPATH=. pytest -q
