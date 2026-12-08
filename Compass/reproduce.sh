#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "=== [Compass v1.0.0 1/4] Verifying cached OSIPI/clinical IVIM protocols ==="
if [ ! -f data/cache/manifest.json ]; then
  python3 scripts/fetch_data.py
fi

echo "=== [Compass v1.0.0 2/4] Running deterministic 2D SNR x Budget benchmark + Rician ablation (seed=20261205) ==="
python3 scripts/run_benchmark.py
(cd results && sha256sum -c compass_metrics.sha256)

echo "=== [Compass v1.0.0 3/4] Running CLI smoke check and verify_consistency() gate ==="
python3 -m compass.cli --tissue liver --budget 8 --snr 40 --seed 20261205 >/dev/null
python3 -c "from compass.benchmark import verify_consistency; print(verify_consistency())"
# Optional local figure rendering (excluded from default code-only reproduction):
# python3 scripts/make_figures.py

echo "=== [Compass v1.0.0 4/4] Running pytest verification suite ==="
pytest -q
