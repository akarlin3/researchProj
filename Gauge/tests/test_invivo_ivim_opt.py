import json
import os

import nibabel as nib
import numpy as np

from gauge.invivo import (
    MULTIECHO_OPEN_DATA_SURVEY,
    load_shell_averaged_nifti,
    run_ivim_opt_organ,
)


def test_load_shell_averaged_nifti_and_run_offline(tmp_path):
    """Offline synthetic NIfTI check verifying shell averaging, SNR, and no-coverage-claim flag."""
    b_raw = np.array([0, 0, 0, 10, 10, 30, 50, 80, 150, 300, 500, 600], dtype=float)
    nx, ny, nz = 8, 8, 3
    vol = np.zeros((nx, ny, nz, len(b_raw)), dtype=float)
    rng = np.random.default_rng(7)
    for x in range(1, 7):
        for y in range(1, 7):
            clean = 100.0 * (0.2 * np.exp(-b_raw * 40e-3) + 0.8 * np.exp(-b_raw * 1.1e-3))
            vol[x, y, 1, :] = clean + rng.normal(0.0, 2.0, size=len(b_raw))
    nii_p = tmp_path / "syn_multi_b.nii.gz"
    bval_p = tmp_path / "syn_multi_b.bval"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nii_p))
    np.savetxt(str(bval_p), b_raw[None, :], fmt="%.0f")

    loaded = load_shell_averaged_nifti(str(nii_p), str(bval_p))
    assert len(loaded["b_uniq"]) == 9
    assert loaded["b_counts"][0] == 3
    assert loaded["slice_idx"] == 1
    assert loaded["snr_b0_single"] is not None

    out = run_ivim_opt_organ(
        "Test Organ",
        str(nii_p),
        str(bval_p),
        seed=20260613,
        max_voxels=30,
        n_train=300,
        n_cal=200,
        fig_name=None,
    )
    assert out["no_coverage_claim_in_vivo"] is True
    assert len(out["cqr"]["wDstar_pct_10_50_90_e3"]) == 3
    assert len(out["conformalized_mdn"]["wDstar_pct_10_50_90_e3"]) == 3
    assert len(MULTIECHO_OPEN_DATA_SURVEY) >= 3


def test_real_ivim_opt_provenance_schema_if_present():
    prov_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        "invivo_ivim_opt_provenance.json",
    )
    if not os.path.exists(prov_path):
        return
    prov = json.load(open(prov_path))
    if "abdomen" not in prov and "brain" not in prov:
        return
    assert prov.get("no_coverage_claim_in_vivo") is True
    if "abdomen" in prov and prov["abdomen"]:
        assert len(prov["abdomen"]["b_unique_s_per_mm2"]) >= 12
    if "brain" in prov and prov["brain"]:
        assert len(prov["brain"]["b_unique_s_per_mm2"]) >= 12
