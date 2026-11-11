"""Unit tests for procrustes.diagnostics: scale-invariant Ljung-Box, Rice separation, and Kernel MMD."""

from __future__ import annotations

import numpy as np
import pytest

from procrustes.dgp import DGPConfig, generate_dataset
from procrustes.diagnostics import (
    analyze_residuals,
    kernel_mmd_residual_test,
    ljung_box_statistic,
)
from procrustes.methods import fit_two_compartment_nlls


def test_ljung_box_exact_scale_invariance() -> None:
    rng = np.random.default_rng(20261111)
    r = rng.normal(0.0, 1.0, size=(20, 64))
    q1 = ljung_box_statistic(r, max_lag=8)
    q2 = ljung_box_statistic(7.5 * r, max_lag=8)
    np.testing.assert_allclose(q1, q2, rtol=1e-12, atol=1e-12)


def test_white_noise_invariance_vs_structural_misfit_detection() -> None:
    rng = np.random.default_rng(20261111)
    sigma0 = 0.0045
    ref_ds = generate_dataset(180, DGPConfig(family="three_compartment", epsilon=0.0, sigma0=sigma0), rng)
    ref_fit = fit_two_compartment_nlls(ref_ds.y, ref_ds.t)
    ref_res = analyze_residuals(ref_ds.y, ref_ds.t, precomputed_fit=ref_fit)

    # Pure 2.5x white-noise inflation (epsilon = 0): Rice tracks 2.5*sigma0, Kernel MMD does NOT reject
    wn_ds = generate_dataset(180, DGPConfig(family="three_compartment", epsilon=0.0, sigma0=2.5 * sigma0), rng)
    wn_fit = fit_two_compartment_nlls(wn_ds.y, wn_ds.t)
    wn_res = analyze_residuals(wn_ds.y, wn_ds.t, precomputed_fit=wn_fit)

    assert abs(float(np.mean(wn_res.sigma_rice)) - 2.5 * sigma0) / (2.5 * sigma0) < 0.12
    mmd_wn = kernel_mmd_residual_test(
        wn_res.unit_studentized, ref_res.unit_studentized, alpha=0.05, n_permutations=200, seed=20261111
    )
    assert not mmd_wn.rejected, f"Kernel MMD falsely rejected pure white-noise inflation (p={mmd_wn.p_value:.3f})"


@pytest.mark.parametrize("family", ["three_compartment", "power_law_tail", "correlated_noise"])
def test_kernel_mmd_detects_all_three_misspecification_families(family: str) -> None:
    rng = np.random.default_rng(20261111)
    sigma0 = 0.0045
    ref_ds = generate_dataset(160, DGPConfig(family="three_compartment", epsilon=0.0, sigma0=sigma0), rng)
    ref_res = analyze_residuals(ref_ds.y, ref_ds.t, precomputed_fit=fit_two_compartment_nlls(ref_ds.y, ref_ds.t))

    mis_ds = generate_dataset(160, DGPConfig(family=family, epsilon=0.20, sigma0=sigma0), rng)  # type: ignore[arg-type]
    mis_res = analyze_residuals(mis_ds.y, mis_ds.t, precomputed_fit=fit_two_compartment_nlls(mis_ds.y, mis_ds.t))

    mmd_res = kernel_mmd_residual_test(
        mis_res.unit_studentized, ref_res.unit_studentized, alpha=0.05, n_permutations=200, seed=20261111
    )
    assert mmd_res.rejected and mmd_res.p_value <= 0.02
