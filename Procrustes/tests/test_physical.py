"""Unit tests for procrustes.physical: laboratory 1H NMR CPMG T2 relaxometry benchmark."""

from __future__ import annotations

from procrustes.physical import load_physical_cpmg_cohort, run_physical_cpmg_benchmark


def test_physical_cpmg_archive_loads_offline_and_audits_model_reduction() -> None:
    cohort = load_physical_cpmg_cohort()
    assert len(cohort.spec_names) == 33
    assert cohort.y.shape == (261, 64)
    assert cohort.u.shape == (261, 64)
    assert int(cohort.has_quad.sum()) == 174

    res = run_physical_cpmg_benchmark(alpha=0.10, diagnostic_alpha=0.05, seed=20261111)
    d1 = res["diagnostics"]["one_compartment"]
    d2 = res["diagnostics"]["two_compartment"]

    # Rice high-frequency noise estimator is invariant to 1-comp vs 2-comp model order
    assert abs(d1["mean_sigma_rice"] - d2["mean_sigma_rice"]) < 5e-4
    assert d1["mean_sigma_rms"] > d2["mean_sigma_rms"]
    assert d1["mean_tangent_energy_fraction"] > 0.90

    # Cohort Kernel MMD rejects 1-comp reduction vs hardware quadrature noise and drops >15x under 2-comp
    assert d1["cohort_mmd_power_n60"] == 1.0
    assert d2["mmd2_reduction_factor"] > 15.0

    m = res["methods"]
    assert m["laplace_1c"]["coverage"] < 0.30
    assert m["synthetic_scp_1c"]["coverage"] < 0.25
    assert 0.85 <= m["pooled_oracle_scp_1c"]["coverage"] <= 0.96
    assert 0.85 <= m["mondrian_oracle_scp_1c"]["coverage"] <= 0.96
    assert 0.85 <= m["expanded_oracle_scp_2c"]["coverage"] <= 0.96

    # Mondrian Q_LB stratification slashes clean-T1 WIF > 4x and narrows |Delta_cond|
    assert m["mondrian_oracle_scp_1c"]["t1_wif_reduction_factor"] > 4.5
    assert m["mondrian_oracle_scp_1c"]["abs_tercile_gap"] < m["pooled_oracle_scp_1c"]["abs_tercile_gap"]
    assert m["expanded_oracle_scp_2c"]["width_inflation_factor"] < 0.25 * m["pooled_oracle_scp_1c"]["width_inflation_factor"]
