"""Tests for Vector: determinism, R1–R3 refutations, CP2 sweep, and SHA-256 results integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from vector.lag_decision import run_vector_benchmark, run_vector_cp2_sweep
from vector.outbreak_sim import DEFAULT_SEED, discrete_reporting_delay_pmf, simulate_seir_reporting_lag

ROOT = Path(__file__).resolve().parent.parent


def _payload_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_determinism_and_pcg64() -> None:
    e1 = simulate_seir_reporting_lag(seed=DEFAULT_SEED, n_trajectories=12, n_days=56)
    e2 = simulate_seir_reporting_lag(seed=DEFAULT_SEED, n_trajectories=12, n_days=56)
    e3 = simulate_seir_reporting_lag(seed=DEFAULT_SEED + 7, n_trajectories=12, n_days=56)

    assert e1.rng_name == "PCG64"
    np.testing.assert_allclose(e1.true_incidence, e2.true_incidence, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(e1.preliminary_reported, e2.preliminary_reported, rtol=0.0, atol=0.0)
    assert not np.allclose(e1.true_incidence, e3.true_incidence)

    pmf = discrete_reporting_delay_pmf()
    np.testing.assert_allclose(np.sum(pmf), 1.0, atol=1e-12)


def test_r1_r2_r3_refutations_from_assumptions() -> None:
    summary = run_vector_benchmark(seed=DEFAULT_SEED)
    m = summary["metrics"]
    refs = summary["refutation_checks"]

    # R1: Right-Truncation Surge Collapse (< 0.45 prelim capture, < 0.25 lag-naive surge coverage)
    assert m["prelim_underreport_ratio"] < 0.45
    assert m["naive_surge_cov"] < 0.25
    assert refs["R1_reporting_lag_severely_undercovers_naive_surge_bands"] is True

    # R2: Regime-Aware ACI Coverage Restoration (>= 0.84 and > static + 0.08)
    assert m["regime_aci_surge_cov"] >= 0.84
    assert m["regime_aci_surge_cov"] > m["static_conformal_surge_cov"] + 0.08
    assert refs["R2_regime_aware_aci_outperforms_static_conformal_coverage"] is True

    # R3: Asymmetric Regret & Trigger Delay Reduction (> 50% regret cut, > 1.5d faster trigger)
    assert m["regime_aci_regret"] < 0.50 * m["naive_regret"]
    assert m["aci_trigger_delay_days"] + 1.5 < m["naive_trigger_delay_days"]
    assert refs["R3_nowcast_aci_slashes_asymmetric_regret_and_trigger_delay"] is True

    disk_summary = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    assert disk_summary["payload_sha256"] == _payload_sha(disk_summary)


def test_cp2_sweep_determinism_and_structure() -> None:
    s1 = run_vector_cp2_sweep(seed=DEFAULT_SEED)
    s2 = run_vector_cp2_sweep(seed=DEFAULT_SEED)
    assert _payload_sha(s1) == _payload_sha(s2)

    disk_sweep = json.loads((ROOT / "results" / "cp2_sweep.json").read_text(encoding="utf-8"))
    assert disk_sweep["payload_sha256"] == _payload_sha(disk_sweep)
    assert disk_sweep["payload_sha256"] == _payload_sha(s1)
    assert disk_sweep["headline"]["n_grid_cells"] == 25
    assert disk_sweep["axes"]["mean_delay_days"] == [1.0, 2.5, 4.5, 7.0, 10.0]
    assert disk_sweep["axes"]["loss_ratio"] == [1.0, 2.5, 5.0, 8.5, 15.0]
    assert disk_sweep["headline"]["aci_cov_min"] >= 0.84
    assert disk_sweep["headline"]["max_naive_regret"] > 20.0 * disk_sweep["headline"]["aci_regret_at_max_cell"]


def test_results_checksums_and_ungated_status() -> None:
    for rel_json in (
        "results/cp1_summary.json",
        "results/cp2_sweep.json",
        "results/empirical_summary.json",
    ):
        jp = ROOT / rel_json
        sp = ROOT / f"{rel_json}.sha256"
        assert sp.is_file(), f"Missing sidecar {sp}"
        expected = sp.read_text(encoding="utf-8").strip().split()[0]
        actual = hashlib.sha256(jp.read_bytes()).hexdigest()
        assert actual == expected

    # Vector is the primary UN-GATED study
    assert not (ROOT / "release_gate.py").exists()
    assert not (ROOT / "release_config.json").exists()


# --- CP2b empirical public-benchmark validation (CMU Delphi FluView reporting-lag vintages) ---------


def _emp_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_cached_fluview_snapshot_schema_and_checksum() -> None:
    from vector.data_loader import COLUMNS, MANIFEST_PATH, SNAPSHOT_PATH, VINTAGES, load_benchmark, sha256_file

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "delphi-epidata:fluview"
    assert sha256_file(SNAPSHOT_PATH) == manifest["snapshot_sha256"]
    assert SNAPSHOT_PATH.stat().st_size < 2_000_000
    assert SNAPSHOT_PATH.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLUMNS)
    rows, prov = load_benchmark()
    assert prov["data_source"] == "public_benchmark_cached"
    assert len(rows) == manifest["n_rows"]
    assert {r["vintage"] for r in rows} == set(VINTAGES)
    for r in rows:
        if r["vintage"] != "final":
            assert r["lag"] == int(r["vintage"][3:])
        assert r["issue"] >= r["epiweek"] and r["num_ili"] >= 0


def test_assert_no_lookahead_guard() -> None:
    import pytest

    from vector.empirical import LookAheadError, assert_no_lookahead

    assert_no_lookahead([3, 7, 10], 10)
    assert_no_lookahead([], 0)
    with pytest.raises(LookAheadError):
        assert_no_lookahead([3, 11], 10)


def test_online_pipeline_never_reads_future_vintages() -> None:
    from vector.data_loader import load_benchmark
    from vector.empirical import build_panels, run_region

    rows, _ = load_benchmark()
    panel = build_panels(rows)["nat"]
    res = run_region(panel)  # assert_no_lookahead raises inside the loop on any violation
    assert res["lookahead_checks"] > 300
    # Each lag-L vintage must be issued exactly L weeks after its epiweek inside the panel
    for lag in (0, 1, 2, 4, 8):
        ip = panel.issue_pos[f"lag{lag}"]
        ok = np.isfinite(ip)
        assert np.all(ip[ok] == np.arange(len(panel.weeks))[ok] + lag)


def test_empirical_summary_coverage_and_provenance() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert emp["payload_sha256"] == _emp_sha(emp)
    assert emp["data_source"] in {"public_benchmark_cached", "public_benchmark_live"}
    hl = emp["headline"]
    assert hl["rev_median_lag0"] < hl["rev_median_lag2"] < hl["rev_median_lag8"] <= 1.01
    assert hl["cov_naive_lag"] < hl["cov_regime_aci"]
    assert abs(hl["cov_regime_aci"] - 0.90) < 0.05
    assert hl["width_regime_aci"] < hl["width_static_conformal"]
    assert hl["n_lookahead_checks"] >= hl["n_scored"]


def test_empirical_mbb_cis_paired_tests_seasons_and_lags() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    cfg = emp["inference_config"]
    assert cfg["bootstrap_reps"] == 2000
    assert cfg["bootstrap_seed"] == 42
    assert cfg["rng"] == "PCG64"

    # Moving-block bootstrap 95% CIs bracket point estimates cleanly
    hl = emp["headline"]
    for rule in ("naive_lag", "static_conformal", "regime_aci", "abstention_gated_aci"):
        assert hl[f"cov_ci_lo_{rule}"] <= hl[f"cov_{rule}"] <= hl[f"cov_ci_hi_{rule}"]
        assert hl[f"regret_ci_lo_{rule}"] <= hl[f"regret_{rule}"] <= hl[f"regret_ci_hi_{rule}"]
        # Additive regret decomposition: false_mob + overflow == total
        assert abs(hl[f"false_mob_regret_{rule}"] + hl[f"overflow_regret_{rule}"] - hl[f"regret_{rule}"]) < 5e-4

    # Formal paired hypothesis tests confirm significant coverage restoration & abstention regret reduction
    pt = emp["paired_tests"]
    assert pt["cov_aci_vs_naive"]["dm_pvalue"] < 1e-4
    assert pt["cov_aci_vs_naive"]["wilcoxon_pvalue"] < 1e-4
    assert pt["cov_aci_vs_naive"]["block_perm_pvalue"] <= 0.001
    assert pt["surgecov_aci_vs_naive"]["dm_pvalue"] < 1e-4
    assert pt["regret_abstain_vs_aci"]["mean_diff"] < -0.10
    assert pt["regret_abstain_vs_aci"]["dm_pvalue"] < 1e-4
    assert pt["regret_abstain_vs_aci"]["wilcoxon_pvalue"] < 1e-4

    # 9 scored epidemic seasons + 4 operational input reporting lags
    assert len(emp["per_season"]) == 9
    assert set(emp["by_input_lag"]) == {"lag0", "lag1", "lag2", "lag4"}
    for lk in ("lag0", "lag1", "lag2", "lag4"):
        entry = emp["by_input_lag"][lk]
        assert entry["abstention_gated_aci"]["mean_regret"] < entry["regime_aci"]["mean_regret"]
        assert entry["abstention_gated_aci"]["mean_regret"] < entry["naive_lag"]["mean_regret"]
