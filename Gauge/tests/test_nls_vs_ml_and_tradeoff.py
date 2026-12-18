import numpy as np

from gauge.cohort import DEFAULT_B_VALUES, generate_cohort
from gauge.estimators import (
    fit_nlls,
    fit_nlls_batch,
    fit_segmented_nlls,
    fit_segmented_nlls_batch,
    fit_simultaneous_nlls_fast,
)
from gauge.forward import ivim_signal
from gauge.nls_vs_ml import evaluate_seed_nls_vs_ml_and_tradeoff


def test_segmented_and_fast_nlls_recover_noiseless_signal():
    b = DEFAULT_B_VALUES
    D_t, Ds_t, f_t = 1.1e-3, 55.0e-3, 0.22
    sig = ivim_signal(b, D_t, Ds_t, f_t, S0=1.0)
    seg = fit_segmented_nlls(sig, b, dstar_bounds=(10.0, 100.0), return_s0=True, return_se=True)
    sim = fit_nlls(sig, b, dstar_bounds=(10.0, 100.0), return_s0=True, return_se=True)
    seg_b, se_seg_b = fit_segmented_nlls_batch(sig[None, :], b, dstar_bounds=(10.0, 100.0), return_se=True)
    sim_f, se_sim_f = fit_simultaneous_nlls_fast(sig[None, :], b, dstar_bounds=(10.0, 100.0), return_se=True)

    assert abs(seg["D"] - D_t) < 1e-4
    assert abs(seg["f"] - f_t) < 2e-2
    assert abs(seg["Dstar"] - Ds_t) < 5e-3
    assert abs(sim["Dstar"] - Ds_t) < 1e-5
    assert abs(seg_b[0, 1] - seg["Dstar"]) < 1e-4
    assert abs(sim_f[0, 1] - Ds_t) < 1e-5
    assert np.isfinite(seg["se_Dstar"]) and seg["se_Dstar"] >= 0.0
    assert np.isfinite(se_seg_b[0, 1]) and se_seg_b[0, 1] >= 0.0
    assert np.isfinite(se_sim_f[0, 1]) and se_sim_f[0, 1] >= 0.0


def test_batch_nlls_helpers_equivalence_and_bounds():
    cohort = generate_cohort(50, 20, 40, seed=20260613)
    sig = cohort.signals["test"]
    b = cohort.b
    th_seg_b, se_seg_b = fit_segmented_nlls_batch(sig, b, dstar_bounds=(10.0, 100.0), return_se=True)
    th_seg_s = np.array([
        [fit_segmented_nlls(s, b, dstar_bounds=(10.0, 100.0))[k] for k in ("D", "Dstar", "f")]
        for s in sig
    ])
    assert th_seg_b.shape == (40, 3) and se_seg_b.shape == (40, 3)
    np.testing.assert_allclose(th_seg_b[:, 0], th_seg_s[:, 0], atol=1e-6)
    assert np.median(np.abs(th_seg_b[:, 1] - th_seg_s[:, 1])) < 1e-4
    th_sim, se_sim = fit_simultaneous_nlls_fast(sig, b, dstar_bounds=(10.0, 100.0), return_se=True)
    assert th_sim.shape == (40, 3) and se_sim.shape == (40, 3)
    assert np.all((th_seg_b[:, 1] >= 10e-3 - 1e-9) & (th_seg_b[:, 1] <= 100e-3 + 1e-9))
    assert np.all((th_sim[:, 1] >= 10e-3 - 1e-9) & (th_sim[:, 1] <= 100e-3 + 1e-9))


def test_nls_vs_ml_and_tradeoff_seed0():
    res = evaluate_seed_nls_vs_ml_and_tradeoff(20260613)
    cqr_t = res["tradeoff"]["CQR"]
    mdn_t = res["tradeoff"]["conformalized-MDN"]
    assert 0.87 <= cqr_t["standard_marginal"]["marg_cov"] <= 0.93
    assert cqr_t["standard_marginal"]["hi_cov"] < 0.88
    assert cqr_t["symmetric_inflation"]["hi_cov"] >= 0.87
    assert cqr_t["symmetric_inflation"]["pct_domain_clip"] > cqr_t["standard_marginal"]["pct_domain_clip"]
    assert cqr_t["response_dependent_mondrianY"]["hi_cov"] >= 0.87
    assert cqr_t["response_dependent_mondrianY"]["pct_domain_hull"] > cqr_t["standard_marginal"]["pct_domain_clip"]
    assert mdn_t["symmetric_inflation"]["pct_domain_clip"] > mdn_t["standard_marginal"]["pct_domain_clip"]
    assert mdn_t["response_dependent_mondrianY"]["pct_domain_hull"] > mdn_t["standard_marginal"]["pct_domain_clip"]
    est = res["estimators_22b"]
    assert "Seg-NLLS [10,100] (Split-Conf)" in est
    assert "Sim-NLLS [10,100] (Split-Conf)" in est
    assert "conformalized-MDN" in est
