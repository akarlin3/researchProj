"""Unit and property tests for Project Quark."""

from __future__ import annotations

import sys
from pathlib import Path

QUARK_ROOT = Path(__file__).resolve().parents[1]
if str(QUARK_ROOT) not in sys.path:
    sys.path.insert(0, str(QUARK_ROOT))

import pytest

from quark.calibration import (
    DEFAULT_SEED,
    conformal_jet_tagging_eval,
    conformal_mondrian_jet_tagging_eval,
    conformal_quantile,
    evaluate_calorimetry_conformal,
    evaluate_mondrian_calorimetry_conformal,
    evaluate_multi_generator_pileup_stress,
    generate_jet_dataset,
    generate_pileup_jet_dataset,
    sweep_mondrian_pt_rapidity_grid,
    sweep_pileup_mu_stress,
    weighted_conformal_quantile,
)
from quark.data_loader import load_quark_benchmark_data
from quark.shift_monitor import (
    compute_ks_statistic,
    compute_psi,
    compute_wasserstein_1d,
    monitor_generator_shift,
    monitor_multi_regime_shifts,
)


def test_nominal_calorimetry_conformal_coverage() -> None:
    cal = generate_jet_dataset(600, generator="pythia_nominal", seed=DEFAULT_SEED)
    test = generate_jet_dataset(800, generator="pythia_nominal", seed=DEFAULT_SEED + 1)
    res = evaluate_calorimetry_conformal(cal, test, alpha=0.10, weighted=False)
    assert 0.85 <= res["marginal_coverage"] <= 0.95
    assert res["interval_width_gev"] > 0.0


def test_exact_baseline_rng_preservation() -> None:
    cal, nom, shf, _ = load_quark_benchmark_data(seed=DEFAULT_SEED, n_cal=800, n_eval=1000)
    res_nom = evaluate_calorimetry_conformal(cal, nom, alpha=0.10, weighted=False)
    res_shf = evaluate_calorimetry_conformal(cal, shf, alpha=0.10, weighted=False)
    res_wgt = evaluate_calorimetry_conformal(cal, shf, alpha=0.10, weighted=True)
    assert res_nom["marginal_coverage"] == 0.92
    assert res_nom["worst_bin_coverage"] == 0.40
    assert res_shf["marginal_coverage"] == 0.756
    assert res_wgt["marginal_coverage"] == 0.957

    mon_nom = monitor_generator_shift(cal, nom)
    mon_shf = monitor_generator_shift(cal, shf)
    assert mon_nom.max_psi == 0.0324
    assert mon_nom.max_ks == 0.0463
    assert mon_shf.max_psi == 1.219
    assert mon_shf.max_ks == 0.4245


def test_mondrian_lifts_high_pt_coverage_and_handles_fallback() -> None:
    cal, nom, _, _ = load_quark_benchmark_data(seed=DEFAULT_SEED, n_cal=800, n_eval=1000)
    glob_res = evaluate_calorimetry_conformal(cal, nom, alpha=0.10, weighted=False)
    mond_res = evaluate_mondrian_calorimetry_conformal(
        cal, nom, alpha=0.10, weighted=False, min_cell_count=12
    )
    assert mond_res["conditional_coverage_by_pt"]["pt_400_plus"] > 0.80
    assert mond_res["worst_bin_coverage"] > glob_res["worst_bin_coverage"] + 0.40
    assert mond_res["cell_fallback_level"]["pt_400_plus_central"] == "pt_bin"
    assert mond_res["cell_fallback_level"]["pt_100_200_central"] == "cell"

    # Force global fallback when min_cell_count exceeds calibration sample size
    fallback_res = evaluate_mondrian_calorimetry_conformal(
        cal[:40], nom[:100], alpha=0.10, weighted=False, min_cell_count=100
    )
    assert all(level == "global" for level in fallback_res["cell_fallback_level"].values())


def test_multi_generator_pileup_stress_and_multi_regime_monitor() -> None:
    cal = generate_jet_dataset(800, generator="pythia_nominal", seed=DEFAULT_SEED)
    stress = evaluate_multi_generator_pileup_stress(
        cal_events=cal, seed=DEFAULT_SEED, n_cal=800, n_eval=500, alpha=0.10
    )
    assert set(stress.keys()) == {
        "pythia_nominal",
        "herwig_shifted",
        "sherpa_cluster_shifted",
        "pythia_high_pileup",
    }
    assert stress["pythia_high_pileup"]["mean_pileup_mu"] > 50.0
    assert (
        stress["pythia_high_pileup"]["global_unweighted"]["marginal_coverage"]
        < stress["pythia_nominal"]["global_unweighted"]["marginal_coverage"]
    )
    assert stress["sherpa_cluster_shifted"]["global_weighted"]["marginal_coverage"] >= 0.88

    sherpa = generate_jet_dataset(500, generator="sherpa_cluster_shifted", seed=DEFAULT_SEED + 3)
    pileup = generate_jet_dataset(500, generator="pythia_high_pileup", seed=DEFAULT_SEED + 4)
    multi = monitor_multi_regime_shifts(
        cal, {"sherpa": sherpa, "pileup": pileup}
    )
    assert multi["sherpa"]["alert_level"] == "shift_detected"
    assert multi["pileup"]["alert_level"] == "shift_detected"
    assert multi["pileup"]["pileup_mu_wasserstein_1d"] > 25.0
    assert (
        multi["pileup"]["eta_stratified_shift"]["forward"]["pred_energy_w1_gev"]
        > multi["pileup"]["eta_stratified_shift"]["central"]["pred_energy_w1_gev"]
    )


def test_generator_shift_degrades_coverage_and_triggers_monitor() -> None:
    cal = generate_jet_dataset(600, generator="pythia_nominal", seed=DEFAULT_SEED)
    nom = generate_jet_dataset(800, generator="pythia_nominal", seed=DEFAULT_SEED + 1)
    shf = generate_jet_dataset(800, generator="herwig_shifted", seed=DEFAULT_SEED + 2)

    res_nom = evaluate_calorimetry_conformal(cal, nom, alpha=0.10, weighted=False)
    res_shf = evaluate_calorimetry_conformal(cal, shf, alpha=0.10, weighted=False)
    assert res_shf["marginal_coverage"] < res_nom["marginal_coverage"]

    mon_nom = monitor_generator_shift(cal, nom)
    mon_shf = monitor_generator_shift(cal, shf)
    assert mon_nom.alert_level == "nominal"
    assert mon_shf.alert_level == "shift_detected"
    assert mon_shf.max_psi > mon_nom.max_psi
    assert mon_shf.max_ks > mon_nom.max_ks


def test_weighted_quantile_and_tagging_sets() -> None:
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert conformal_quantile(scores, alpha=0.2) == 5.0
    assert weighted_conformal_quantile(scores, [1.0, 1.0, 1.0, 1.0, 10.0], alpha=0.2) == 5.0

    cal = generate_jet_dataset(400, generator="pythia_nominal", seed=DEFAULT_SEED)
    test = generate_jet_dataset(400, generator="pythia_nominal", seed=DEFAULT_SEED + 10)
    tag = conformal_jet_tagging_eval(cal, test, alpha=0.10)
    assert 0.84 <= tag["empirical_coverage"] <= 0.96
    assert 0.0 <= tag["avg_set_size"] <= 2.0


def test_shift_distance_properties() -> None:
    xs = [float(i) for i in range(100)]
    assert compute_ks_statistic(xs, xs) == 0.0
    assert compute_wasserstein_1d(xs, xs) == 0.0
    assert compute_psi(xs, xs) < 1e-9
    shifted = [x + 15.0 for x in xs]
    assert abs(compute_wasserstein_1d(xs, shifted) - 15.0) < 1e-9


def test_mondrian_pt_rapidity_grid_sweep_and_fallback_monotonicity() -> None:
    cal, nom, _, _ = load_quark_benchmark_data(seed=DEFAULT_SEED, n_cal=800, n_eval=1000)
    grid = sweep_mondrian_pt_rapidity_grid(
        cal,
        nom,
        alpha=0.10,
        eta_splits=(0.30, 0.45, 0.65),
        min_cell_counts=(8, 12, 30),
        weighted=False,
    )
    assert len(grid) == 9
    # Determinism check
    grid_repeat = sweep_mondrian_pt_rapidity_grid(
        cal,
        nom,
        alpha=0.10,
        eta_splits=(0.30, 0.45, 0.65),
        min_cell_counts=(8, 12, 30),
        weighted=False,
    )
    assert grid == grid_repeat

    # Larger min_cell_count must never increase direct cell-level specialization
    for eta_s in (0.30, 0.45, 0.65):
        c8 = grid[f"eta_{eta_s:.2f}_min_8"]
        c12 = grid[f"eta_{eta_s:.2f}_min_12"]
        c30 = grid[f"eta_{eta_s:.2f}_min_30"]
        assert c8["n_cell_level"] >= c12["n_cell_level"] >= c30["n_cell_level"]
        assert c12["high_pt_coverage"] >= 0.75
        assert 0.85 <= c12["marginal_coverage"] <= 0.96


def test_pileup_mu_stress_sweep_monotone_degradation_and_shift_growth() -> None:
    cal = generate_jet_dataset(800, generator="pythia_nominal", seed=DEFAULT_SEED)
    sweep = sweep_pileup_mu_stress(
        cal_events=cal,
        mu_levels=(25.0, 45.0, 65.0, 85.0),
        seed=DEFAULT_SEED,
        n_eval=600,
        alpha=0.10,
    )
    assert list(sweep.keys()) == ["mu_25", "mu_45", "mu_65", "mu_85"]

    # Monotone pileup Wasserstein growth and coverage decay under rising <mu>
    w1_vals = [sweep[k]["pileup_mu_wasserstein_1d"] for k in ("mu_25", "mu_45", "mu_65", "mu_85")]
    cov_vals = [
        sweep[k]["global_unweighted"]["marginal_coverage"]
        for k in ("mu_25", "mu_45", "mu_65", "mu_85")
    ]
    assert w1_vals[0] == 0.0
    assert w1_vals[0] < w1_vals[1] < w1_vals[2] < w1_vals[3]
    assert cov_vals[0] > cov_vals[1] > cov_vals[2] > cov_vals[3]
    assert sweep["mu_25"]["shift_alert_level"] == "nominal"
    assert sweep["mu_65"]["shift_alert_level"] == "shift_detected"
    assert sweep["mu_85"]["shift_alert_level"] == "shift_detected"
    # High-pT Mondrian retains higher conditional coverage than global unweighted at elevated pileup
    assert (
        sweep["mu_65"]["mondrian_unweighted"]["conditional_coverage_by_pt"]["pt_400_plus"]
        > sweep["mu_65"]["global_unweighted"]["conditional_coverage_by_pt"]["pt_400_plus"]
    )


def test_mondrian_jet_tagging_conformal_sets_and_validation() -> None:
    cal = generate_jet_dataset(600, generator="pythia_nominal", seed=DEFAULT_SEED)
    nom = generate_jet_dataset(600, generator="pythia_nominal", seed=DEFAULT_SEED + 5)
    m_tag = conformal_mondrian_jet_tagging_eval(cal, nom, alpha=0.10, min_cell_count=12)
    assert 0.84 <= m_tag["empirical_coverage"] <= 0.96
    assert 0.0 <= m_tag["avg_set_size"] <= 2.0
    assert m_tag["worst_bin_coverage"] >= 0.70

    # Forced global fallback
    fb_tag = conformal_mondrian_jet_tagging_eval(cal[:30], nom[:50], alpha=0.10, min_cell_count=100)
    assert all(lvl == "global" for lvl in fb_tag["cell_fallback_level"].values())

    # Input validation
    with pytest.raises(ValueError):
        generate_jet_dataset(10, generator="unknown_gen")
    with pytest.raises(ValueError):
        generate_pileup_jet_dataset(0, target_mu=40.0)
    with pytest.raises(ValueError):
        generate_pileup_jet_dataset(10, target_mu=-5.0)
    with pytest.raises(ValueError):
        sweep_mondrian_pt_rapidity_grid(cal, nom, eta_splits=(), min_cell_counts=(12,))
    with pytest.raises(ValueError):
        conformal_quantile([], alpha=0.10)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0], alpha=1.0)


def test_public_benchmark_loader_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import csv
    import json
    import math

    monkeypatch.delenv("QUARK_DATA_PATH", raising=False)

    sample_row = {
        "pt_gev": 250.0,
        "mass_gev": 82.5,
        "tau21": 0.41,
        "em_fraction": 0.34,
        "n_constituents": 44,
        "true_energy_gev": 300.0,
        "pred_energy_gev": 292.0,
        "true_label": 1,
        "tagger_prob": 0.87,
    }
    json_payload = {
        "calibration": [sample_row],
        "nominal_eval": [{**sample_row, "abs_eta": 0.55}],
        "shifted_eval": [{**sample_row, "pileup_mu": 60.0}],
    }

    # Verify public_cache resolution across JetClass, TopTagging, and CMSOpenData
    for expected_tag, filename in (
        ("public_cache:JetClass", "jetclass_benchmark.json"),
        ("public_cache:TopTagging", "top_tagging_benchmark.json"),
        ("public_cache:CMSOpenData", "cms_open_data_jets.json"),
    ):
        cache_dir = tmp_path / expected_tag.replace(":", "_")
        cache_dir.mkdir()
        (cache_dir / filename).write_text(json.dumps(json_payload), encoding="utf-8")
        cal, nom, shf, source = load_quark_benchmark_data(data_dir=cache_dir)
        assert source == expected_tag
        assert len(cal) == len(nom) == len(shf) == 1
        assert abs(cal[0].abs_eta - math.acosh(300.0 / 250.0)) < 1e-9
        assert nom[0].abs_eta == 0.55
        assert shf[0].pileup_mu == 60.0

    # Verify QUARK_DATA_PATH CSV hook
    csv_path = tmp_path / "custom_jets.csv"
    fieldnames = ["split", *sample_row.keys()]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({"split": "calibration", **sample_row})
        writer.writerow({"split": "nominal_eval", **sample_row})
        writer.writerow({"split": "shifted_eval", **sample_row})

    monkeypatch.setenv("QUARK_DATA_PATH", str(csv_path))
    cal_csv, nom_csv, shf_csv, csv_source = load_quark_benchmark_data(data_dir=tmp_path)
    assert csv_source == "public_file:custom_jets.csv"
    assert len(cal_csv) == len(nom_csv) == len(shf_csv) == 1


