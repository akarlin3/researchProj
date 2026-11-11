"""Unit tests for Forge DPBN optimization strategies under fixed integral tumor dose."""
from __future__ import annotations

import numpy as np

from forge.dose_engine import (
    DoseEngineConfig,
    build_baseline_soc_field,
    compute_dvh_metrics,
    compute_lkb_ntcp,
    compute_tcp,
)
from forge.phantom import (
    PhantomConfig,
    SplitConformalCalibrator,
    fit_ivim_parameters,
    generate_tumor_dro,
    simulate_ivim_acquisition,
)
from forge.prescriptions import (
    PrescriptionConfig,
    naive_point_estimate_dpbn,
    oracle_dpbn,
    robust_minimax_cvar_dpbn,
    uniform_soc_boost,
)


def test_all_three_prescriptions_conserve_integral_dose_and_robust_caps_ntcp():
    dro = generate_tumor_dro(PhantomConfig(seed=20261111))
    dcfg = DoseEngineConfig(sigma_dose_mm=1.5)
    pcfg = PrescriptionConfig()
    base = build_baseline_soc_field(dro, dcfg)
    cal = SplitConformalCalibrator.fit(dro, snr=15.0, alpha=0.10, n_cal_scans=80, cal_seed=1234)

    soc = uniform_soc_boost(dro, dcfg, sigma_dose_mm=1.5, base_soc_dose=base)
    ora = oracle_dpbn(dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)

    assert np.isclose(float(np.mean(soc["dose"][dro.tumor_mask])), dcfg.dose_ref_gy, atol=1e-8)
    assert np.isclose(float(np.mean(ora["dose"][dro.tumor_mask])), dcfg.dose_ref_gy, atol=1e-8)
    assert compute_tcp(ora["dose"], dro, dcfg)["tcp_total"] > compute_tcp(soc["dose"], dro, dcfg)["tcp_total"]
    assert compute_lkb_ntcp(ora["dose"], dro.oar_mask, dcfg)["ntcp"] < dcfg.ntcp_cap

    rng = np.random.default_rng(20261111 + 5)
    tcp_n, tcp_r, d95_n, d95_r, v107_n, v107_r = [], [], [], [], [], []
    for _ in range(25):
        sig = simulate_ivim_acquisition(dro, snr=15.0, rng=rng)
        fd = fit_ivim_parameters(sig, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)
        iv = cal.predict_intervals(fd)

        dn = naive_point_estimate_dpbn(fd, dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]
        dr = robust_minimax_cvar_dpbn(fd, iv, dro, dcfg, pcfg, sigma_dose_mm=1.5, base_soc_dose=base)["dose"]

        assert np.isclose(float(np.mean(dn[dro.tumor_mask])), dcfg.dose_ref_gy, atol=1e-8)
        assert np.isclose(float(np.mean(dr[dro.tumor_mask])), dcfg.dose_ref_gy, atol=1e-8)

        # Robust plan must strictly satisfy OAR NTCP < 5% on every realization
        assert compute_lkb_ntcp(dr, dro.oar_mask, dcfg)["ntcp"] < dcfg.ntcp_cap

        mn = compute_dvh_metrics(dn, dro, dcfg)
        mr = compute_dvh_metrics(dr, dro, dcfg)
        tcp_n.append(compute_tcp(dn, dro, dcfg)["tcp_total"])
        tcp_r.append(compute_tcp(dr, dro, dcfg)["tcp_total"])
        d95_n.append(mn["d95_gy"])
        d95_r.append(mr["d95_gy"])
        v107_n.append(mn["v107_spurious_normoxic_pct"])
        v107_r.append(mr["v107_spurious_normoxic_pct"])

    assert float(np.mean(tcp_r)) > float(np.mean(tcp_n)) + 0.08
    assert float(np.mean(d95_r)) > float(np.mean(d95_n)) + 2.0
    assert float(np.mean(v107_r)) < float(np.mean(v107_n)) * 0.25
