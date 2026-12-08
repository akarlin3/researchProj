#!/usr/bin/env python3
"""Run deterministic Compass v1.0.0 2D stress benchmark + Rician ablation and write JSON + Markdown summary."""
from __future__ import annotations

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compass.benchmark import DEFAULT_SEED, run_compass_benchmark, write_results


def main() -> None:
    t0 = time.perf_counter()
    metrics = run_compass_benchmark(seed=DEFAULT_SEED)
    jpath, mpath, digest = write_results(metrics, ROOT / "results")
    elapsed = time.perf_counter() - t0
    h = metrics["headline"]
    st = metrics["statistical_tests"]["matched_k8_vs_clinical_osipi"]
    r15 = metrics["statistical_tests"]["rician_vs_gaussian_snr15"]
    print(f"[Compass v1.0.0] Wrote {jpath.name} + {mpath.name} in {elapsed:.1f}s (sha256={digest[:16]}...)")
    print(
        f"  K=8 pooled RMSE: uniform={h['k8_uniform_rmse']:.5f} | clinical={h['k8_clinical_rmse']:.5f} | "
        f"static_crlb={h['k8_static_crlb_rmse']:.5f} | compass_rician={h['k8_compass_rmse']:.5f} "
        f"({h['k8_rmse_red_vs_clinical_pct']:+.1f}% vs clinical, p={st['rmse_reduction']['wilcoxon_p']:.4g})"
    )
    print(
        f"  K=8 pooled railing: uniform={h['k8_uniform_railing_pct']}% | clinical={h['k8_clinical_railing_pct']}% | "
        f"compass_rician={h['k8_compass_railing_pct']}% ({h['k8_railing_red_vs_clinical_pct']:+.1f}% vs clinical, "
        f"p={st['railing_reduction']['wilcoxon_p']:.4g}) | K=16 clinical railing={h['k16_clinical_railing_pct']}%"
    )
    print(
        f"  SNR=15 Rician ablation floor waste (<2sigma): rician={h['snr15_rician_floor_waste_pct']:.2f}% "
        f"vs gaussian={h['snr15_gaussian_floor_waste_pct']:.2f}% ({h['snr15_floor_waste_red_pct']:+.1f}%, "
        f"p={r15['floor_waste_delta_gauss_minus_rician']['wilcoxon_p']:.4g})"
    )
    print(f"  Steered median b (SNR 40, K=8): liver={h['liver_median_b']} vs tumor={h['tumor_median_b']} s/mm^2")
    sh = metrics["submodularity_tightness"]["headline"]
    print(
        f"  Submodularity exhaustive tightness (M={sh['n_candidate_grid']}, N={sh['n_draws']}, PCG64(42), B=2000): "
        f"cold c={sh['cold_curvature_mean_across_snr']:.4f} (bound={sh['cold_cc_bound_mean_across_snr']:.4f}, "
        f"K=4/6/8={sh['cold_k_04_ratio_mean']:.4f}/{sh['cold_k_06_ratio_mean']:.4f}/{sh['cold_k_08_ratio_mean']:.4f}) | "
        f"pilot c={sh['pilot_curvature_mean_across_snr']:.4f} (bound={sh['pilot_cc_bound_mean_across_snr']:.4f}, "
        f"K=4/6/8={sh['pilot_k_04_ratio_mean']:.4f}/{sh['pilot_k_06_ratio_mean']:.4f}/{sh['pilot_k_08_ratio_mean']:.4f}) | "
        f"violations={sh['total_bound_violations']}"
    )


if __name__ == "__main__":
    main()
