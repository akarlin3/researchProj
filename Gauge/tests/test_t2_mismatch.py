import numpy as np

from gauge.forward import (
    DEFAULT_T2_BLOOD,
    DEFAULT_T2_TISSUE,
    crlb_dstar_2d_batch,
    ivim_reference_signal_2d,
    ivim_signal_2d,
)
from gauge.t2_mismatch import evaluate_seed_t2_mismatch, _sample_true_t2


def test_per_voxel_t2_forward_equivalence():
    b = np.array([0.0, 20.0, 80.0, 400.0])
    te = np.array([45.0, 45.0, 90.0, 90.0])
    D = np.array([1.1e-3, 1.8e-3])
    Ds = np.array([25e-3, 80e-3])
    f = np.array([0.15, 0.25])
    s_scalar = ivim_signal_2d(
        b[None, :],
        te[None, :],
        D[:, None],
        Ds[:, None],
        f[:, None],
        T2_tissue=DEFAULT_T2_TISSUE,
        T2_blood=DEFAULT_T2_BLOOD,
    )
    t2t = np.full((2, 1), DEFAULT_T2_TISSUE)
    t2b = np.full((2, 1), DEFAULT_T2_BLOOD)
    s_vec = ivim_signal_2d(
        b[None, :],
        te[None, :],
        D[:, None],
        Ds[:, None],
        f[:, None],
        T2_tissue=t2t,
        T2_blood=t2b,
    )
    np.testing.assert_allclose(s_vec, s_scalar, rtol=1e-12, atol=1e-12)

    ref_s = ivim_reference_signal_2d(45.0, f, T2_tissue=DEFAULT_T2_TISSUE, T2_blood=DEFAULT_T2_BLOOD)
    ref_v = ivim_reference_signal_2d(
        45.0,
        f,
        T2_tissue=np.full(2, DEFAULT_T2_TISSUE),
        T2_blood=np.full(2, DEFAULT_T2_BLOOD),
    )
    np.testing.assert_allclose(ref_v, ref_s, rtol=1e-12, atol=1e-12)

    snr = np.array([30.0, 50.0])
    c_s = crlb_dstar_2d_batch(b, te, D, Ds, f, snr, T2_tissue=DEFAULT_T2_TISSUE, T2_blood=DEFAULT_T2_BLOOD)
    c_v = crlb_dstar_2d_batch(
        b,
        te,
        D,
        Ds,
        f,
        snr,
        T2_tissue=np.full(2, DEFAULT_T2_TISSUE),
        T2_blood=np.full(2, DEFAULT_T2_BLOOD),
    )
    np.testing.assert_allclose(c_v, c_s, rtol=1e-12, atol=1e-12)


def test_t2_sample_bounds_and_deterministic_seed():
    rng = np.random.default_rng(123)
    zt = rng.normal(0.0, 1.0, size=200)
    zb = rng.normal(0.0, 1.0, size=200)
    t2t, t2b = _sample_true_t2(200, "random", 1.0, 1.0, 0.25, zt, zb)
    assert t2t.shape == (200,)
    assert t2b.shape == (200,)
    assert np.all((t2t >= 15.0) & (t2t <= 250.0))
    assert np.all((t2b >= 40.0) & (t2b <= 450.0))


def test_t2_mismatch_single_seed_runs():
    res = evaluate_seed_t2_mismatch(20260613, include_recal=True)
    r3 = res["schemes"]["joint-(b,TE) (33: 11bx3TE)"]
    assert "nominal (0%, 0%)" in r3
    assert "voxel random T2 (CV=25%)" in r3
    nom = r3["nominal (0%, 0%)"]
    assert 0.86 <= nom["cqr_marg_cov"] <= 0.94
    assert nom["cqr_hi_cov"] < 0.90
    assert nom["cqr_mean_width"] > 0.0
    assert nom["cqr_mae_dstar"] > 0.0
    rc = res["recal"]["joint-(b,TE) (33: 11bx3TE)"]["voxel random T2 (CV=25%)"]
    assert 0.85 <= rc["cqr_marg_cov"] <= 0.95
