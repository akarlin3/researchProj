"""Tests for Cadence: determinism, R1-R3 refutations, CP2 sweep,
SLR28 room-clustered bootstrap & exact paired tests, and SHA-256 sidecars."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from cadence.acoustic_sim import DEFAULT_SEED, erb_filterbank_matrix, generate_room_timbre_batch
from cadence.spectral_wall import run_cadence_benchmark, run_cadence_cp2_sweep

ROOT = Path(__file__).resolve().parent.parent


def test_determinism_and_pcg64() -> None:
    b1 = generate_room_timbre_batch(seed=DEFAULT_SEED, n_notes=16)
    b2 = generate_room_timbre_batch(seed=DEFAULT_SEED, n_notes=16)
    b3 = generate_room_timbre_batch(seed=DEFAULT_SEED + 6, n_notes=16)

    assert b1.rng_name == "PCG64"
    np.testing.assert_allclose(b1.erb_obs_db, b2.erb_obs_db, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(b1.rir_samples, b2.rir_samples, rtol=0.0, atol=0.0)
    assert not np.allclose(b1.erb_obs_db, b3.erb_obs_db)

    erb = erb_filterbank_matrix(b1.freqs_hz, n_bands=12)
    np.testing.assert_allclose(np.sum(erb, axis=1), 1.0, atol=1e-12)


def test_r1_r2_r3_refutations_and_cp1_artifact() -> None:
    summary = run_cadence_benchmark(seed=DEFAULT_SEED)
    m = summary["metrics"]
    ref = summary["refutation_checks"]

    # R1: Psychoacoustic ERB coarse-graining (32 -> 6 bands) inflates CRLB(F2) > 2x and worsens F2 RMSE
    assert ref["R1_psychoacoustic_erb_coarse_graining_inflates_formant_crlb"] is True
    assert m["matched_coarse_crlb_f2"] > 2.0 * m["matched_fine_crlb_f2"]
    assert m["matched_coarse_f2_rmse"] > m["matched_fine_f2_rmse"]

    # R2: Room-acoustic misspecification aliases into spectral tilt (>4x RMSE, 90% cov < 0.25)
    assert ref["R2_room_misspecification_aliases_into_spectral_tilt"] is True
    assert m["misspec_fine_tilt_rmse"] > 4.0 * m["matched_fine_tilt_rmse"]
    assert m["misspec_fine_cov90_tilt"] < 0.25

    # R3: Compounded room misspecification + 6-band ERB degrades F2 RMSE > 2.5x vs matched 32-band
    assert ref["R3_compounded_room_and_erb_wall_degrades_formant_recovery"] is True
    assert m["misspec_coarse_f2_rmse"] > 2.5 * m["matched_fine_f2_rmse"]

    disk_summary = json.loads((ROOT / "results" / "cp1_summary.json").read_text(encoding="utf-8"))
    assert len(disk_summary["payload_sha256"]) == 64
    assert disk_summary["metrics"] == m


def test_cp2_sweep_determinism_and_monotonicity() -> None:
    s1 = run_cadence_cp2_sweep(seed=DEFAULT_SEED, n_notes=8)
    s2 = run_cadence_cp2_sweep(seed=DEFAULT_SEED, n_notes=8)
    assert s1 == s2

    disk_cp2 = json.loads((ROOT / "results" / "cp2_sweep.json").read_text(encoding="utf-8"))
    assert len(disk_cp2["payload_sha256"]) == 64
    assert disk_cp2["headline"]["n_grid_cells"] == 20
    assert disk_cp2["headline"]["max_misspec_tilt_rmse"] > 4.0 * disk_cp2["headline"]["min_misspec_tilt_rmse"]
    assert disk_cp2["headline"]["erb6_t100_crlb_f2"] > 2.5 * disk_cp2["headline"]["erb44_t100_crlb_f2"]


def test_sha256_sidecar_locks_all_results() -> None:
    for stem in ("cp1_summary", "cp2_sweep", "empirical_summary"):
        json_p = ROOT / "results" / f"{stem}.json"
        sha_p = ROOT / "results" / f"{stem}.sha256"
        assert json_p.is_file() and sha_p.is_file()
        actual = hashlib.sha256(json_p.read_bytes()).hexdigest()
        recorded = sha_p.read_text(encoding="utf-8").strip().split()[0]
        assert actual == recorded


def test_ungated_state() -> None:
    # Cadence is Primary UN-GATED
    assert not (ROOT / "release_gate.py").exists()
    assert not (ROOT / "release_config.json").exists()


# --- CP2b empirical public-benchmark validation (OpenSLR SLR28 real RIRs) --------------------------


def _emp_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k != "payload_sha256"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_cached_slr28_snapshot_schema_and_checksum() -> None:
    from cadence.data_loader import MANIFEST_PATH, SELECTED_RIRS, SNAPSHOT_PATH, load_benchmark, sha256_file

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["dataset"] == "openslr:SLR28/rirs_noises"
    assert sha256_file(SNAPSHOT_PATH) == manifest["snapshot_sha256"]
    assert SNAPSHOT_PATH.stat().st_size < 2_000_000
    assert len(manifest["members"]) == len(SELECTED_RIRS) and 12 <= len(SELECTED_RIRS) <= 20
    arrays, prov = load_benchmark()
    assert prov["data_source"] == "public_benchmark_cached"
    assert int(arrays["fs_hz"]) == 16000 and arrays["rir_int16"].dtype == np.int16
    assert [str(n) for n in arrays["names"]] == list(SELECTED_RIRS)
    assert np.all(arrays["lengths"] > 1000) and np.all(arrays["lengths"] <= 64000)


def test_schroeder_rt60_recovers_synthetic_decay() -> None:
    from cadence.empirical import schroeder_rt60

    rng = np.random.default_rng(np.random.PCG64(42))
    t = np.arange(32000) / 16000.0
    rir = np.exp(-3.0 * np.log(10.0) * t / 0.8) * rng.standard_normal(t.size)
    rir[0] = 5.0
    est = schroeder_rt60(rir, 16000)
    assert est["method"] == "T20" and abs(est["rt60_sec"] - 0.8) < 0.08


def test_empirical_summary_real_room_metrics_and_clustered_inference() -> None:
    emp = json.loads((ROOT / "results" / "empirical_summary.json").read_text(encoding="utf-8"))
    assert emp["payload_sha256"] == _emp_sha(emp)
    assert emp["data_source"] in {"public_benchmark_cached", "public_benchmark_live"}
    hl = emp["headline"]
    assert min(hl["n_low"], hl["n_med"], hl["n_high"]) >= 3
    assert hl["n_room_clusters"] == 16 and hl["n_boot"] == 2000
    assert hl["rt60_low"] < hl["rt60_med"] < hl["rt60_high"] and hl["rt60_max"] > 2.0
    assert hl["erbmis_low"] < hl["erbmis_med"] < hl["erbmis_high"]
    assert hl["f2m_low"] < hl["f2m_high"] and hl["spearman_rt_f2"] > 0.3
    assert 0.0 < hl["erbret_mean"] < 1.0

    si = emp["statistical_inference"]
    assert si["seed"] == 42 and si["rng"] == "PCG64" and si["n_boot"] == 2000
    assert si["n_room_clusters"] == 16

    # Verify CI containment for all strata and paired tests
    for stratum in ("low", "medium", "high"):
        for metric, stats in si["bootstrap_strata"][stratum].items():
            assert stats["ci_lo"] <= stats["mean"] + 1e-6 <= stats["ci_hi"] + 2e-6, (stratum, metric)

    pt = si["paired_cluster_tests"]
    f2_cmp = pt["f2_model_vs_flat_erb24"]
    assert f2_cmp["n_clusters"] == 16 and f2_cmp["n_perms"] == 65536
    assert f2_cmp["mean_diff"] > 0.3 and f2_cmp["wilcoxon_p"] < 0.005 and f2_cmp["perm_p"] < 0.005
    assert f2_cmp["ci_lo"] > 0.0 and f2_cmp["ci_lo"] <= f2_cmp["mean_diff"] <= f2_cmp["ci_hi"]

    tilt_cmp = pt["tilt_model_vs_flat_erb24"]
    assert tilt_cmp["mean_diff"] > 0.1 and tilt_cmp["wilcoxon_p"] < 0.01 and tilt_cmp["perm_p"] < 0.01

    ret_cmp = pt["retained_erb24_vs_erb6"]
    assert ret_cmp["mean_diff"] > 0.4 and ret_cmp["wilcoxon_p"] < 0.001 and ret_cmp["perm_p"] < 0.001

    sp = si["cluster_spearman"]
    assert sp["rt60_vs_erb_misfit"]["perm_p"] < 0.05
    assert sp["rt60_vs_f2_matched"]["perm_p"] < 0.05
