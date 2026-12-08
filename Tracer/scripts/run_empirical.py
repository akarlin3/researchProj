#!/usr/bin/env python3
"""Run deterministic offline CP2b public-benchmark validation and write results/empirical_summary.json."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracer.empirical_validation import run_empirical_study


def main() -> None:
    out_path = ROOT / "results" / "empirical_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = run_empirical_study(seed=42, n_boot=2000)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    hl = summary["headline"]
    print(f"[Tracer] Wrote {out_path}")
    print(f"  data_source={summary['data_source']} | cache_sha256={summary['cache_sha256'][:16]}...")
    print(f"  payload_sha256={summary['payload_sha256']}")
    print(
        f"  TCIA QIN-BREAST ({hl['qin_n_patients']} patients, {hl['qin_n_rois']} ROIs, "
        f"dt={hl['qin_median_dt_s']}s): "
        f"ET Parker Ktrans={hl['qin_et_parker_k_signed_med']:+.2f}% "
        f"(CI [{hl['qin_et_parker_k_ci_lo']:+.2f}, {hl['qin_et_parker_k_ci_hi']:+.2f}]), "
        f"ST Parker Ktrans={hl['qin_st_parker_k_signed_med']:+.2f}%, "
        f"ET ve={hl['qin_et_parker_ve_signed_med']:+.2f}%"
    )
    print(
        f"  QIBA v10 DRO ({hl['qiba_n_patches']} patches): "
        f"dt=0.5s={hl['qiba_native_k_abs_med']:.2f}%, "
        f"dt=5s={hl['qiba_dt5_k_abs_med']:.2f}%, "
        f"dt=10s={hl['qiba_dt10_k_abs_med']:.2f}%, "
        f"dt=15s={hl['qiba_dt15_k_abs_med']:.2f}%, "
        f"Parker 0.5s={hl['qiba_parker0p5_k_abs_med']:.2f}%, "
        f"Parker 10s={hl['qiba_parker10_k_abs_med']:.2f}%"
    )


if __name__ == "__main__":
    main()
