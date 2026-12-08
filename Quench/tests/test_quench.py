"""Tests for Quench: determinism, R1-R3 refutations, CP2 sweep, and SHA-256 results integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from quench.coarse_grain import (
    block_coarse_grain_2d,
    run_cp2_phase_sweep,
    run_quench_benchmark,
)
from quench.quench_sim import DEFAULT_SEED, simulate_quench_ensemble

ROOT = Path(__file__).resolve().parent.parent


def _payload_sha256(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_determinism_and_pcg64() -> None:
    e1 = simulate_quench_ensemble(seed=DEFAULT_SEED, lattice_size=16, n_replicas=12, n_steps=40)
    e2 = simulate_quench_ensemble(seed=DEFAULT_SEED, lattice_size=16, n_replicas=12, n_steps=40)
    e3 = simulate_quench_ensemble(seed=DEFAULT_SEED + 2, lattice_size=16, n_replicas=12, n_steps=40)

    assert e1.rng_name == "PCG64"
    np.testing.assert_allclose(e1.final_fields, e2.final_fields, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(e1.passage_times, e2.passage_times, rtol=0.0, atol=0.0)
    assert not np.allclose(e1.final_fields, e3.final_fields)


def test_block_coarse_graining_and_survival_scaling() -> None:
    ens = simulate_quench_ensemble(seed=DEFAULT_SEED, lattice_size=16, n_replicas=16, n_steps=50)
    cg2 = block_coarse_grain_2d(ens.mid_fields, block_size=2)
    cg4 = block_coarse_grain_2d(ens.mid_fields, block_size=4)
    assert cg2.shape == (16, 8, 8)
    assert cg4.shape == (16, 4, 4)
    np.testing.assert_allclose(np.mean(ens.mid_fields, axis=(1, 2)), np.mean(cg4, axis=(1, 2)))


def test_r1_r2_r3_refutations_from_assumptions() -> None:
    summary = run_quench_benchmark(seed=DEFAULT_SEED)
    m = summary["metrics"]
    checks = summary["refutation_checks"]

    # R1: Deep quench prolongs survival by > 0.30 and increases median passage lifetime
    assert checks["R1_deep_quench_prolongs_metastable_survival"] is True
    assert m["deep_survived_frac"] > m["shallow_survived_frac"] + 0.30
    assert m["deep_median_lifetime"] > m["l24_median_lifetime"]

    # R2: Non-exponential aging hazard (Weibull k > 1.15 at L=24)
    assert checks["R2_nucleation_hazard_exhibits_aging_weibull_gt_1"] is True
    assert m["l24_weibull_k"] > 1.15

    # R3: Sub-grid cubic closure defect grows monotonically b=2 -> b=4 -> b=8 and exceeds deep quench
    assert checks["R3_subgrid_cubic_closure_error_grows_with_coarse_scale_and_criticality"] is True
    assert m["closure_defect_b2"] < m["closure_defect_b4"] < m["closure_defect_b8"]
    assert m["closure_defect_b4"] > m["closure_defect_deep_b4"]
    assert m["continuum_rmse_shallow"] > m["continuum_rmse_deep"]


def test_cp2_sweep_determinism_and_artifacts() -> None:
    s1 = run_cp2_phase_sweep(seed=DEFAULT_SEED, n_replicas=8, n_steps=36)
    s2 = run_cp2_phase_sweep(seed=DEFAULT_SEED, n_replicas=8, n_steps=36)
    assert s1 == s2

    cp1_disk = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    cp2_disk = json.loads((ROOT / "results" / "cp2_sweep.json").read_text(encoding="utf-8"))
    assert cp1_disk["payload_sha256"] == _payload_sha256(cp1_disk)
    assert cp2_disk["payload_sha256"] == _payload_sha256(cp2_disk)
    assert cp2_disk["headline"]["n_grid_cells"] == 24
    assert len(cp2_disk["cell_records"]) == 24


def test_results_checksums_and_ungated_state() -> None:
    for art in ("cp1_summary.json", "cp2_sweep.json", "empirical_summary.json"):
        p = ROOT / "results" / art
        sc = ROOT / "results" / f"{art}.sha256"
        assert sc.is_file(), f"Missing sidecar {sc.name}"
        expected = hashlib.sha256(p.read_bytes()).hexdigest()
        assert sc.read_text(encoding="utf-8").strip().split()[0] == expected

    assert not (ROOT / "release_gate.py").exists()
    assert not (ROOT / "release_config.json").exists()


# --- CP2b empirical public-benchmark validation (NIST PFHub Benchmark 1) ----------------------------


def _emp_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_cached_pfhub_snapshot_schema_and_checksum() -> None:
    from quench.data_loader import MANIFEST_PATH, SNAPSHOT_PATH, load_benchmark, sha256_file

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "nist-pfhub:benchmark1"
    assert sha256_file(SNAPSHOT_PATH) == manifest["snapshot_sha256"]
    assert SNAPSHOT_PATH.stat().st_size < 2_000_000
    snap, prov = load_benchmark()
    assert prov["data_source"] == "public_benchmark_cached"
    assert set(snap["variants"]) == {"1a", "1b"}
    for traces in snap["variants"].values():
        assert len(traces) >= 10
        for tr in traces:
            assert len(tr["time"]) == len(tr["free_energy"]) >= 2
            assert all(b >= a for a, b in zip(tr["time"], tr["time"][1:]))
    assert snap["parameters"]["kappa"] == 2.0 and snap["parameters"]["M"] == 5.0


def test_cahn_hilliard_initial_energy_matches_pfhub_spec() -> None:
    from quench.cahn_hilliard import free_energy, initial_condition

    f0 = free_energy(initial_condition(200, 1.0, "1b"), 1.0, "1b")
    assert abs(f0 - 319.09) < 0.2


def test_empirical_summary_against_community_consensus() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert emp["payload_sha256"] == _emp_sha(emp)
    assert emp["data_source"] in {"public_benchmark_cached", "public_benchmark_live"}
    assert emp["bootstrap_config"] == {"B": 2000, "seed": 42, "rng": "PCG64"}
    hl = emp["headline"]
    assert hl["fine_mare_1a"] < 0.05 and hl["fine_mare_1b"] < 0.05
    assert hl["fine_mare_ci_lo_1a"] <= hl["fine_mare_1a"] <= hl["fine_mare_ci_hi_1a"]
    assert hl["fine_mare_ci_lo_1b"] <= hl["fine_mare_1b"] <= hl["fine_mare_ci_hi_1b"]
    assert hl["fine_env_1a"] >= 0.8 and hl["fine_env_1b"] >= 0.8
    assert hl["cg_b2_t1e3_1a"] < 0.0 and hl["cg_b4_t1e3_1a"] < 0.0 < hl["cg_b8_t1e3_1a"]
    assert hl["cg_b8_b4_wilcoxon_p_1a"] < 0.01 and hl["cg_b8_b4_wilcoxon_p_1b"] < 0.01
    assert 0.1 < hl["growth_exp_1a"] < 0.4
    assert hl["growth_exp_ci_lo_1a"] < hl["growth_exp_1a"] < hl["growth_exp_ci_hi_1a"]
    assert hl["growth_vs_lsw_p_1a"] < 0.01 and hl["growth_vs_ac_p_1a"] < 0.001
    assert hl["growth_vs_lsw_p_1b"] < 0.001 and hl["growth_vs_ac_p_1b"] < 0.001
    assert hl["slope_diff_wald_p_1a"] > 0.05 and hl["slope_diff_wald_p_1b"] > 0.05
