"""Tests for Synapse: determinism (CP1+CP2), R1-R3 refutations, and SHA-256 results integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from synapse.inverse_wall import (
    compute_fisher_crlb_metrics,
    evaluate_identifiability_wall,
    run_cp2_phase_sweep,
)
from synapse.neural_sim import DEFAULT_SEED, generate_coupled_neural_observations

ROOT = Path(__file__).resolve().parent.parent


def _sha256_payload(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_determinism_and_pcg64() -> None:
    obs_a = generate_coupled_neural_observations(seed=DEFAULT_SEED)
    obs_b = generate_coupled_neural_observations(seed=DEFAULT_SEED)
    obs_c = generate_coupled_neural_observations(seed=DEFAULT_SEED + 1)

    assert obs_a.rng_name == "PCG64"
    np.testing.assert_array_equal(obs_a.spike_counts, obs_b.spike_counts)
    np.testing.assert_allclose(obs_a.eeg_noisy, obs_b.eeg_noisy, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(obs_a.bold_noisy, obs_b.bold_noisy, rtol=0.0, atol=0.0)
    assert not np.allclose(obs_a.eeg_noisy, obs_c.eeg_noisy)


def test_preregistered_refutations_r1_r2_r3() -> None:
    summary = evaluate_identifiability_wall(seed=DEFAULT_SEED)
    m = summary["metrics"]
    ref = summary["refutation_checks"]

    # R1: CRLB conditioning collapse (>10x inflation and rCRLB > 0.50 in wall)
    assert m["wall_rel_crlb"] > 10.0 * m["well_rel_crlb"]
    assert m["wall_rel_crlb"] > 0.50
    assert ref["R1_rank_degradation_collapses_crlb"] is True

    # R2: Minimum-norm null-space aliasing (>0.50 in wall, <0.05 in well-conditioned anchor)
    assert m["wall_leakage"] > 0.50
    assert m["well_leakage"] < 0.05
    assert ref["R2_tikhonov_leakage_exceeds_half_in_wall"] is True

    # R3: Hemodynamic temporal coarse-graining (>20 dB attenuation at 1.5 Hz)
    assert m["bold_highfreq_atten_db"] > 20.0
    assert ref["R3_hemodynamic_filter_attenuates_fast_modes"] is True


def test_cp2_sweep_determinism_and_nullspace_floor() -> None:
    cp2_a = run_cp2_phase_sweep(seed=DEFAULT_SEED, n_trials=2)
    cp2_b = run_cp2_phase_sweep(seed=DEFAULT_SEED, n_trials=2)
    assert cp2_a == cp2_b

    cp2_path = ROOT / "results" / "cp2_sweep.json"
    assert cp2_path.is_file(), "Run scripts/run_cp2.py before pytest"
    disk_cp2 = json.loads(cp2_path.read_text(encoding="utf-8"))
    assert disk_cp2["seed"] == 42
    assert disk_cp2["rng"] == "PCG64"
    assert disk_cp2["payload_sha256"] == _sha256_payload(disk_cp2)
    assert disk_cp2["headline"]["n_phase_cells"] == 30
    assert disk_cp2["headline"]["n_sensor_cells"] == 30
    # Underdetermined M=8 < P=12 must stay at or above (P-M)/P = 1/3 leakage floor
    assert disk_cp2["headline"]["leak_m08_snr35"] >= (12.0 - 8.0) / 12.0 - 1e-5
    assert disk_cp2["headline"]["leak_m36_snr35"] < 1e-3


def test_results_checksums_and_ungated_state() -> None:
    summary_file = ROOT / "results" / "cp1_summary.json"
    assert summary_file.is_file(), "Run scripts/run_synapse.py before pytest"
    disk_cp1 = json.loads(summary_file.read_text(encoding="utf-8"))
    assert disk_cp1["seed"] == 42
    assert disk_cp1["payload_sha256"] == _sha256_payload(disk_cp1)

    for stem in ("cp1_summary", "cp2_sweep", "empirical_summary"):
        json_p = ROOT / "results" / f"{stem}.json"
        sha_p = ROOT / "results" / f"{stem}.sha256"
        assert sha_p.is_file(), f"Missing sidecar {sha_p}"
        recorded_sha, recorded_name = sha_p.read_text(encoding="utf-8").strip().split()
        assert recorded_name == json_p.name
        assert recorded_sha == hashlib.sha256(json_p.read_bytes()).hexdigest()

    # Primary studies must remain strictly UN-GATED
    assert not (ROOT / "release_gate.py").exists()
    assert not (ROOT / "release_config.json").exists()


# --- CP2b empirical public-benchmark validation (PhysioNet EEGBCI) ---------------------------------


def test_cached_public_snapshot_schema_and_checksum() -> None:
    from synapse.data_loader import MANIFEST_PATH, SNAPSHOT_PATH, load_benchmark, sha256_file

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "physionet:eegmmidb/1.0.0"
    assert sha256_file(SNAPSHOT_PATH) == manifest["snapshot_sha256"]
    assert SNAPSHOT_PATH.stat().st_size < 2_000_000
    assert len(manifest["runs"]) == 3 and all(len(r["raw_sha256"]) == 64 for r in manifest["runs"])
    arrays, prov = load_benchmark()
    assert prov["data_source"] == "public_benchmark_cached"
    assert arrays["cov_halves"].shape == (3, 2, 64, 64)
    assert float(arrays["sfreq_hz"]) == 160.0
    names = [str(n) for n in arrays["channel_names"]]
    assert {"CZ", "FP1", "O2", "T7"} <= set(names)
    for cov in arrays["cov_halves"].reshape(-1, 64, 64):
        np.testing.assert_allclose(cov, cov.T, atol=1e-8)
        assert np.linalg.eigvalsh(cov).min() > 0.0


def test_empirical_summary_metrics_and_provenance() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert emp["payload_sha256"] == _sha256_payload(emp)
    assert emp["data_source"] in {"public_benchmark_cached", "public_benchmark_live"}
    hl = emp["headline"]
    # Real EEG sits near the CP2 sensor-sweep decay and far from the gamma=0.72 wall corner.
    assert 0.1 < hl["gamma_mean"] < 0.4
    assert hl["erank_m16"] < hl["erank_m32"] < hl["erank_m64"]
    assert hl["nerank_m64"] < hl["nerank_m32"] < hl["nerank_m16"]
    assert hl["log10cond_m16"] < hl["log10cond_m32"] < hl["log10cond_m64"]
    assert hl["leak_snr20_m64"] < hl["leak_snr20_m32"] < hl["leak_snr20_m16"] < 0.05
    assert hl["leak_snr10_m64"] < 0.05 < hl["leak_snr10_m32"] < hl["leak_snr10_m16"]
    assert hl["wrmse_snr10_m64"] < 0.45 < hl["wrmse_snr10_m32"] < hl["wrmse_snr10_m16"]
    assert 0.8 < hl["overlap_m64"] <= 1.0

    # Paired bootstrap 95% CIs (B=2000, PCG64(42)) and exact Wilcoxon / permutation tests on 6 epochs
    pt = emp["paired_tests"]
    assert pt["n_epochs"] == 6
    assert pt["bootstrap_resamples"] == 2000
    assert pt["bootstrap_seed"] == 42
    assert pt["bootstrap_rng"] == "PCG64"
    assert pt["n_exact_permutations"] == 64

    bs = emp["bootstrap_summary"]
    for mkey in ("m64", "m32", "m16"):
        for metric in ("effective_rank", "log10_cond", "leak_snr10", "rcrlb_snr20", "wrmse_snr10"):
            entry = bs[mkey][metric]
            assert entry["ci95_lo"] <= entry["mean"] <= entry["ci95_hi"]

    for ckey in ("m64_vs_m32", "m32_vs_m16", "m64_vs_m16"):
        for metric in ("effective_rank", "log10_cond", "leak_snr10", "leak_snr20", "rcrlb_snr20", "wrmse_snr10"):
            res = pt["contrasts"][ckey][metric]
            assert res["n_monotonic"] == 6
            assert np.isclose(res["wilcoxon_p_exact"], 0.03125, atol=1e-6)
            assert np.isclose(res["perm_p_exact"], 0.03125, atol=1e-6)
            assert res["ci95_lo"] <= res["mean_diff"] <= res["ci95_hi"]
            assert (res["ci95_lo"] > 0.0) or (res["ci95_hi"] < 0.0)


def test_synthetic_fallback_is_deterministic_and_labelled() -> None:
    from synapse.data_loader import synthetic_fallback
    from synapse.empirical import run_empirical_validation

    a, b = synthetic_fallback(), synthetic_fallback()
    np.testing.assert_array_equal(a["cov_halves"], b["cov_halves"])
    cp2 = json.loads((ROOT / "results" / "cp2_sweep.json").read_text(encoding="utf-8"))
    res_a = run_empirical_validation(a, cp2)
    res_b = run_empirical_validation(b, cp2)
    assert res_a == res_b
    assert res_a["headline"]["n_channels_full"] == 64
    assert res_a["paired_tests"]["bootstrap_resamples"] == 2000
