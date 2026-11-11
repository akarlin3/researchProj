"""Synthetic tumor Digital Reference Object (DRO) and quantitative IVIM-DWI forward/inverse module.

Couples Lattice/Matrix-style synthetic quantitative diffusion-perfusion imaging phantoms
to spatially varying tumor hypoxia, cellularity, microvascular perfusion gradients, and
split-conformal parameter uncertainty intervals (supporting both 2D slices and 3D volumes)
with zero clinical patient data dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

# Tissue compartment labels
NORMAL: int = 0
NORMOXIC_TUMOR: int = 1
HYPOXIC_SHELL: int = 2
HYPOXIC_CORE: int = 3
OAR: int = 4
LUMEN_AIR: int = 5


@dataclass(frozen=True)
class PhantomConfig:
    """Configuration for 2D or 3D synthetic tumor Digital Reference Object (DRO)."""

    shape_dose: Tuple[int, ...] = (72, 72)
    dx_dose_mm: float = 1.0
    upsample_factor: int = 3  # 3.0 mm DWI voxel edge on a 1.0 mm TPS dose grid
    slice_thickness_mm: float = 3.0
    seed: int = 20261111

    # Tumor and OAR geometric parameters (mm)
    tumor_radius_mm: float = 18.0
    lobulation_amp: float = 0.05
    core_offset_mm: Tuple[float, float] = (-2.5, 1.0)
    pocket_offset_mm: Tuple[float, float] = (9.5, -1.5)
    oar_gap_min_mm: float = 0.0
    oar_thickness_mm: float = 4.5
    oar_half_height_mm: float = 13.0

    # Biophysical IVIM and oxygenation parameters
    f_core_min: float = 0.030
    f_rim_span: float = 0.190
    f_normal: float = 0.150
    D_core_min: float = 0.84e-3
    D_rim_span: float = 0.24e-3
    D_normal: float = 1.48e-3
    Dstar_core_min: float = 8.5e-3
    Dstar_rim_span: float = 16.0e-3
    Dstar_normal: float = 15.0e-3

    # Multi-b online MR-Linac IVIM acquisition protocol (s/mm^2)
    bvals: Tuple[float, ...] = (0.0, 20.0, 50.0, 100.0, 250.0, 600.0)
    b_split: float = 200.0

    @property
    def ndim(self) -> int:
        return len(self.shape_dose)

    @property
    def dx_img_mm(self) -> float:
        return self.dx_dose_mm * self.upsample_factor

    @property
    def shape_img(self) -> Tuple[int, ...]:
        return tuple(s // self.upsample_factor for s in self.shape_dose)

    @property
    def dose_voxel_volume_mm3(self) -> float:
        if self.ndim == 2:
            return (self.dx_dose_mm ** 2) * self.slice_thickness_mm
        return self.dx_dose_mm ** 3

    @property
    def img_voxel_volume_mm3(self) -> float:
        if self.ndim == 2:
            return (self.dx_img_mm ** 2) * self.slice_thickness_mm
        return self.dx_img_mm ** 3


@dataclass
class SyntheticTumorDRO:
    """2D or 3D Digital Reference Object holding ground-truth biophysical and imaging fields."""

    cfg: PhantomConfig
    labels: np.ndarray
    tumor_mask: np.ndarray
    hypoxic_core_mask: np.ndarray
    hypoxic_shell_mask: np.ndarray
    normoxic_rim_mask: np.ndarray
    oar_mask: np.ndarray
    dist_from_tumor_mm: np.ndarray
    dist_to_oar_mm: np.ndarray

    # Ground-truth voxel-level quantitative fields on the fine dose grid
    f_true: np.ndarray
    D_true: np.ndarray
    Dstar_true: np.ndarray
    cellularity_true: np.ndarray
    po2_mmhg_true: np.ndarray

    # Coarser quantitative imaging grid fields (partial-volume block-averaged)
    tumor_mask_img: np.ndarray
    dist_to_oar_img_mm: np.ndarray
    f_img_true: np.ndarray
    D_img_true: np.ndarray
    Dstar_img_true: np.ndarray
    clean_signal_img: np.ndarray
    lumen_mask: Optional[np.ndarray] = None


def compute_cellularity_and_po2(
    f_arr: np.ndarray,
    D_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map microvascular perfusion fraction `f` and water diffusivity `D` to cellularity and pO2.

    Cellularity volume fraction `phi_c` is inversely coupled to tissue water diffusivity `D`,
    while local oxygen tension `pO2` (mmHg) follows a Krogh-Hill oxygen supply-consumption
    balance between microvascular perfusion supply `f` and cellular metabolic demand `phi_c`.
    """
    f_c = np.clip(np.asarray(f_arr, dtype=float), 0.005, 0.65)
    d_c = np.clip(np.asarray(D_arr, dtype=float), 0.40e-3, 2.50e-3)
    phi_c = np.clip(0.68 - 0.28 * ((d_c * 1e3 - 0.80) / 0.50), 0.28, 0.78)
    supply = (f_c / 0.105) ** 2.2
    demand = (phi_c / 0.50) ** 2.2
    po2_mmhg = 38.0 * supply / (supply + demand)
    return phi_c, po2_mmhg


def _block_reduce_mean(arr: np.ndarray, factor: int, spatial_ndim: int) -> np.ndarray:
    """Average `arr` over non-overlapping `factor`-sized spatial blocks along leading axes."""
    if factor == 1:
        return arr.copy()
    lead_shape = arr.shape[:spatial_ndim]
    tail_shape = arr.shape[spatial_ndim:]
    reshaped_axes = []
    reduce_axes = []
    for i, s in enumerate(lead_shape):
        if s % factor != 0:
            raise ValueError(f"Dimension {s} at axis {i} not divisible by upsample_factor={factor}")
        reshaped_axes.extend([s // factor, factor])
        reduce_axes.append(2 * i + 1)
    reshaped = arr.reshape(*reshaped_axes, *tail_shape)
    return reshaped.mean(axis=tuple(reduce_axes))


def _block_reduce_min(arr: np.ndarray, factor: int, spatial_ndim: int) -> np.ndarray:
    """Minimum of `arr` over non-overlapping `factor`-sized spatial blocks."""
    if factor == 1:
        return arr.copy()
    lead_shape = arr.shape[:spatial_ndim]
    reshaped_axes = []
    reduce_axes = []
    for i, s in enumerate(lead_shape):
        reshaped_axes.extend([s // factor, factor])
        reduce_axes.append(2 * i + 1)
    return arr.reshape(*reshaped_axes).min(axis=tuple(reduce_axes))


# ---------------------------------------------------------------------------
# Clean-room IVIM signal families (Lattice continuity-limit invariant)
# ---------------------------------------------------------------------------

def ivim_biexp(bvals: np.ndarray, D: np.ndarray, Dstar: np.ndarray, f: np.ndarray, s0: float = 1.0) -> np.ndarray:
    """Canonical bi-exponential IVIM signal `S(b) = s0 * [f exp(-b D*) + (1-f) exp(-b D)]`."""
    b = np.asarray(bvals, dtype=float)
    D_a = np.asarray(D, dtype=float)[..., None]
    Ds_a = np.asarray(Dstar, dtype=float)[..., None]
    f_a = np.asarray(f, dtype=float)[..., None]
    return s0 * (f_a * np.exp(-b * Ds_a) + (1.0 - f_a) * np.exp(-b * D_a))


def ivim_stretched(
    bvals: np.ndarray,
    D: np.ndarray,
    Dstar: np.ndarray,
    f: np.ndarray,
    beta_stretch: float = 1.0,
    s0: float = 1.0,
) -> np.ndarray:
    """Stretched-exponential perfusion IVIM family (reduces exactly to `ivim_biexp` at `beta_stretch=1`)."""
    b = np.asarray(bvals, dtype=float)
    D_a = np.asarray(D, dtype=float)[..., None]
    Ds_a = np.asarray(Dstar, dtype=float)[..., None]
    f_a = np.asarray(f, dtype=float)[..., None]
    perf = np.exp(-np.power(np.clip(b * Ds_a, 0.0, None), beta_stretch))
    return s0 * (f_a * perf + (1.0 - f_a) * np.exp(-b * D_a))


def ivim_dispersion_gamma(
    bvals: np.ndarray,
    D: np.ndarray,
    Dstar_mean: np.ndarray,
    f: np.ndarray,
    k_shape: float = 4.0,
    s0: float = 1.0,
) -> np.ndarray:
    """Gamma microvascular velocity-dispersion IVIM family (reduces to `ivim_biexp` as `k_shape -> inf`)."""
    b = np.asarray(bvals, dtype=float)
    D_a = np.asarray(D, dtype=float)[..., None]
    mu_a = np.asarray(Dstar_mean, dtype=float)[..., None]
    f_a = np.asarray(f, dtype=float)[..., None]
    perf = np.power(1.0 + b * mu_a / float(k_shape), -float(k_shape))
    return s0 * (f_a * perf + (1.0 - f_a) * np.exp(-b * D_a))


def add_rician_noise(
    clean_signal: np.ndarray,
    snr: float,
    rng: np.random.Generator,
    s0: float = 1.0,
) -> np.ndarray:
    """Add Rician magnitude noise parameterized by `SNR = s0 / sigma` at `b = 0`."""
    if snr <= 0:
        raise ValueError(f"SNR must be strictly positive, got {snr}")
    sigma = float(s0) / float(snr)
    re = clean_signal + rng.normal(0.0, sigma, size=clean_signal.shape)
    im = rng.normal(0.0, sigma, size=clean_signal.shape)
    return np.sqrt(re * re + im * im)


def generate_tumor_dro(cfg: Optional[PhantomConfig] = None) -> SyntheticTumorDRO:
    """Generate a reproducible 2D or 3D synthetic tumor Digital Reference Object (DRO)."""
    if cfg is None:
        cfg = PhantomConfig()
    if cfg.ndim not in (2, 3):
        raise ValueError(f"PhantomConfig.shape_dose must be 2D or 3D, got {cfg.shape_dose}")

    rng = np.random.default_rng(cfg.seed)
    dx = cfg.dx_dose_mm

    if cfg.ndim == 2:
        ny, nx = cfg.shape_dose
        yy, xx = np.mgrid[0:ny, 0:nx] * dx
        cy, cx = (ny - 1) * dx / 2.0, (nx - 1) * dx / 2.0
        zz = np.zeros_like(xx)
        cz = 0.0
        z_scale = 1.0
    else:
        nz, ny, nx = cfg.shape_dose
        zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx] * dx
        cz, cy, cx = (nz - 1) * dx / 2.0, (ny - 1) * dx / 2.0, (nx - 1) * dx / 2.0
        z_scale = 1.15  # slightly oblate 3D spheroid

    theta = np.arctan2(yy - cy, xx - cx)
    r_3d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + ((zz - cz) * z_scale) ** 2)
    r_tum_boundary = cfg.tumor_radius_mm * (1.0 + cfg.lobulation_amp * np.cos(2.0 * theta - 0.4))
    tumor_mask = r_3d <= r_tum_boundary

    # Primary chronic hypoxic core + secondary eccentric hypoxic pocket near the +x OAR-facing side
    ox1, oy1 = cfg.core_offset_mm
    ox2, oy2 = cfg.pocket_offset_mm
    r_core1 = np.sqrt((xx - (cx + ox1)) ** 2 + (yy - (cy + oy1)) ** 2 + ((zz - cz) * z_scale) ** 2)
    r_core2 = np.sqrt((xx - (cx + ox2)) ** 2 + (yy - (cy + oy2)) ** 2 + ((zz - cz) * z_scale) ** 2)

    s1 = 1.0 / (1.0 + np.exp(-(r_core1 - 8.5) / 1.8))
    s2 = 1.0 - 0.80 * np.exp(-((r_core2 / 4.2) ** 2))
    s_curve = np.clip(s1 * s2, 0.0, 1.0)

    f_base = np.where(tumor_mask, cfg.f_core_min + cfg.f_rim_span * s_curve, cfg.f_normal)
    D_base = np.where(tumor_mask, cfg.D_core_min + cfg.D_rim_span * s_curve, cfg.D_normal)
    Ds_base = np.where(tumor_mask, cfg.Dstar_core_min + cfg.Dstar_rim_span * s_curve, cfg.Dstar_normal)

    # Smooth spatially correlated microvascular & cellular heterogeneity
    sigma_het_vox = max(2.0 / dx, 0.8)
    het_f = gaussian_filter(rng.normal(0.0, 1.0, size=cfg.shape_dose), sigma=sigma_het_vox)
    het_f = het_f / max(float(np.std(het_f)), 1e-8) * 0.010
    het_D = gaussian_filter(rng.normal(0.0, 1.0, size=cfg.shape_dose), sigma=sigma_het_vox)
    het_D = het_D / max(float(np.std(het_D)), 1e-8) * 0.075e-3

    f_true = np.clip(f_base + het_f, 0.018, 0.35)
    D_true = np.clip(D_base + het_D, 0.60e-3, 1.65e-3)
    Dstar_true = np.clip(Ds_base, 4.0e-3, 50.0e-3)

    cellularity_true, po2_mmhg_true = compute_cellularity_and_po2(f_true, D_true)

    hypoxic_core_mask = tumor_mask & (po2_mmhg_true < 6.0)
    hypoxic_shell_mask = tumor_mask & (po2_mmhg_true >= 6.0) & (po2_mmhg_true < 10.0)
    normoxic_rim_mask = tumor_mask & (po2_mmhg_true >= 10.0)

    dist_from_tumor_mm = distance_transform_edt(~tumor_mask) * dx
    oar_mask = (
        (~tumor_mask)
        & (dist_from_tumor_mm >= cfg.oar_gap_min_mm)
        & (dist_from_tumor_mm <= cfg.oar_thickness_mm)
        & (xx > cx + 11.0)
        & (np.abs(yy - cy) <= cfg.oar_half_height_mm)
    )
    if cfg.ndim == 3:
        oar_mask = oar_mask & (np.abs(zz - cz) <= cfg.oar_half_height_mm)

    dist_to_oar_mm = distance_transform_edt(~oar_mask) * dx

    labels = np.full(cfg.shape_dose, NORMAL, dtype=np.int16)
    labels[normoxic_rim_mask] = NORMOXIC_TUMOR
    labels[hypoxic_shell_mask] = HYPOXIC_SHELL
    labels[hypoxic_core_mask] = HYPOXIC_CORE
    labels[oar_mask] = OAR

    # Downsample to quantitative MRI voxel grid via partial-volume integration
    uf = cfg.upsample_factor
    tumor_mask_img = _block_reduce_mean(tumor_mask.astype(float), uf, cfg.ndim) >= 0.5
    dist_to_oar_img_mm = _block_reduce_min(dist_to_oar_mm, uf, cfg.ndim)
    f_img_true = _block_reduce_mean(f_true, uf, cfg.ndim)
    D_img_true = _block_reduce_mean(D_true, uf, cfg.ndim)
    Dstar_img_true = _block_reduce_mean(Dstar_true, uf, cfg.ndim)

    bvals = np.asarray(cfg.bvals, dtype=float)
    clean_fine = ivim_biexp(bvals, D_true, Dstar_true, f_true, s0=1.0)
    clean_signal_img = _block_reduce_mean(clean_fine, uf, cfg.ndim)

    return SyntheticTumorDRO(
        cfg=cfg,
        labels=labels,
        tumor_mask=tumor_mask,
        hypoxic_core_mask=hypoxic_core_mask,
        hypoxic_shell_mask=hypoxic_shell_mask,
        normoxic_rim_mask=normoxic_rim_mask,
        oar_mask=oar_mask,
        dist_from_tumor_mm=dist_from_tumor_mm,
        dist_to_oar_mm=dist_to_oar_mm,
        f_true=f_true,
        D_true=D_true,
        Dstar_true=Dstar_true,
        cellularity_true=cellularity_true,
        po2_mmhg_true=po2_mmhg_true,
        tumor_mask_img=tumor_mask_img,
        dist_to_oar_img_mm=dist_to_oar_img_mm,
        f_img_true=f_img_true,
        D_img_true=D_img_true,
        Dstar_img_true=Dstar_img_true,
        clean_signal_img=clean_signal_img,
    )


def generate_anatomical_concave_dro(cfg: Optional[PhantomConfig] = None) -> SyntheticTumorDRO:
    """Generate a non-circular concave clinical-contour DRO wrapping around a luminal serial OAR.

    Models an axial pelvic/abdominal anatomy (e.g., a horseshoe prostate peripheral-zone
    GTV wrapping posteriorly around the anterior and anterolateral rectal wall, or a
    pancreatic head GTV abutting the duodenal C-loop) with an internal gas-filled luminal
    air cavity (`lumen_mask`) that induces 1.5 T Lorentz electron-return-effect (ERE)
    mucosal dose enhancement during MR-Linac IMRT delivery.
    """
    if cfg is None:
        cfg = PhantomConfig()
    if cfg.ndim != 2:
        raise ValueError(f"Anatomical concave IMRT DRO requires 2D axial shape_dose, got {cfg.shape_dose}")

    rng = np.random.default_rng(cfg.seed + 404)
    dx = cfg.dx_dose_mm
    ny, nx = cfg.shape_dose
    yy, xx = np.mgrid[0:ny, 0:nx] * dx
    cy, cx = (ny - 1) * dx / 2.0, (nx - 1) * dx / 2.0

    # Gas-filled luminal cavity + concentric 3.6 mm serial mucosal OAR wall
    cx_r, cy_r = cx, cy - 9.0
    r_lumen = np.sqrt(((xx - cx_r) / 7.0) ** 2 + ((yy - cy_r) / 6.0) ** 2)
    lumen_mask = r_lumen <= 1.0
    r_oar_out = np.sqrt(((xx - cx_r) / 10.6) ** 2 + ((yy - cy_r) / 9.6) ** 2)
    oar_mask = (r_oar_out <= 1.0) & (~lumen_mask)
    dist_from_lumen_organ = distance_transform_edt(~(oar_mask | lumen_mask)) * dx

    # Concave horseshoe GTV: anterior body + bilateral posterolateral horns wrapping the OAR
    r_ant = ((xx - cx) / 20.5) ** 2 + ((yy - (cy + 5.5)) / 14.5) ** 2 <= 1.0
    r_horn_l = ((xx - (cx - 13.8)) / 7.2) ** 2 + ((yy - (cy - 4.2)) / 10.2) ** 2 <= 1.0
    r_horn_r = ((xx - (cx + 13.8)) / 7.2) ** 2 + ((yy - (cy - 4.2)) / 10.2) ** 2 <= 1.0
    raw_gtv = gaussian_filter((r_ant | r_horn_l | r_horn_r).astype(float), sigma=1.6 / dx) >= 0.42
    tumor_mask = raw_gtv & (dist_from_lumen_organ >= 1.5) & (~oar_mask) & (~lumen_mask)

    # Bilateral posterolateral peripheral-zone chronic hypoxic cores (~20% of GTV volume)
    r_hyp_l = np.sqrt(((xx - (cx - 12.2)) / 6.6) ** 2 + ((yy - (cy + 1.2)) / 7.4) ** 2)
    r_hyp_r = np.sqrt(((xx - (cx + 11.8)) / 5.8) ** 2 + ((yy - (cy + 2.2)) / 6.5) ** 2)
    s_l = 1.0 / (1.0 + np.exp(-(r_hyp_l - 0.95) / 0.20))
    s_r = 1.0 / (1.0 + np.exp(-(r_hyp_r - 0.90) / 0.22))
    s_curve = np.clip(s_l * s_r, 0.0, 1.0)

    f_base = np.where(tumor_mask, cfg.f_core_min + cfg.f_rim_span * s_curve, cfg.f_normal)
    D_base = np.where(tumor_mask, cfg.D_core_min + cfg.D_rim_span * s_curve, cfg.D_normal)
    Ds_base = np.where(tumor_mask, cfg.Dstar_core_min + cfg.Dstar_rim_span * s_curve, cfg.Dstar_normal)

    sigma_het_vox = max(2.0 / dx, 0.8)
    het_f = gaussian_filter(rng.normal(0.0, 1.0, size=cfg.shape_dose), sigma=sigma_het_vox)
    het_f = het_f / max(float(np.std(het_f)), 1e-8) * 0.010
    het_D = gaussian_filter(rng.normal(0.0, 1.0, size=cfg.shape_dose), sigma=sigma_het_vox)
    het_D = het_D / max(float(np.std(het_D)), 1e-8) * 0.075e-3

    f_true = np.where(lumen_mask, 0.005, np.clip(f_base + het_f, 0.018, 0.35))
    D_true = np.where(lumen_mask, 2.40e-3, np.clip(D_base + het_D, 0.60e-3, 1.65e-3))
    Dstar_true = np.clip(Ds_base, 4.0e-3, 50.0e-3)

    cellularity_true, po2_mmhg_true = compute_cellularity_and_po2(f_true, D_true)
    cellularity_true = np.where(lumen_mask, 0.0, cellularity_true)

    hypoxic_core_mask = tumor_mask & (po2_mmhg_true < 6.0)
    hypoxic_shell_mask = tumor_mask & (po2_mmhg_true >= 6.0) & (po2_mmhg_true < 10.0)
    normoxic_rim_mask = tumor_mask & (po2_mmhg_true >= 10.0)

    dist_from_tumor_mm = distance_transform_edt(~tumor_mask) * dx
    dist_to_oar_mm = distance_transform_edt(~oar_mask) * dx

    labels = np.full(cfg.shape_dose, NORMAL, dtype=np.int16)
    labels[normoxic_rim_mask] = NORMOXIC_TUMOR
    labels[hypoxic_shell_mask] = HYPOXIC_SHELL
    labels[hypoxic_core_mask] = HYPOXIC_CORE
    labels[oar_mask] = OAR
    labels[lumen_mask] = LUMEN_AIR

    uf = cfg.upsample_factor
    tumor_mask_img = _block_reduce_mean(tumor_mask.astype(float), uf, cfg.ndim) >= 0.5
    dist_to_oar_img_mm = _block_reduce_min(dist_to_oar_mm, uf, cfg.ndim)
    f_img_true = _block_reduce_mean(f_true, uf, cfg.ndim)
    D_img_true = _block_reduce_mean(D_true, uf, cfg.ndim)
    Dstar_img_true = _block_reduce_mean(Dstar_true, uf, cfg.ndim)

    bvals = np.asarray(cfg.bvals, dtype=float)
    clean_fine = ivim_biexp(bvals, D_true, Dstar_true, f_true, s0=1.0)
    clean_fine[lumen_mask] = 0.02  # signal void inside luminal air cavity
    clean_signal_img = _block_reduce_mean(clean_fine, uf, cfg.ndim)

    return SyntheticTumorDRO(
        cfg=cfg,
        labels=labels,
        tumor_mask=tumor_mask,
        hypoxic_core_mask=hypoxic_core_mask,
        hypoxic_shell_mask=hypoxic_shell_mask,
        normoxic_rim_mask=normoxic_rim_mask,
        oar_mask=oar_mask,
        dist_from_tumor_mm=dist_from_tumor_mm,
        dist_to_oar_mm=dist_to_oar_mm,
        f_true=f_true,
        D_true=D_true,
        Dstar_true=Dstar_true,
        cellularity_true=cellularity_true,
        po2_mmhg_true=po2_mmhg_true,
        tumor_mask_img=tumor_mask_img,
        dist_to_oar_img_mm=dist_to_oar_img_mm,
        f_img_true=f_img_true,
        D_img_true=D_img_true,
        Dstar_img_true=Dstar_img_true,
        clean_signal_img=clean_signal_img,
        lumen_mask=lumen_mask,
    )


def simulate_ivim_acquisition(
    dro: SyntheticTumorDRO,
    snr: float,
    rng: np.random.Generator,
    family: str = "biexp",
) -> np.ndarray:
    """Acquire a synthetic multi-b Rician-corrupted DWI dataset on the imaging voxel grid."""
    bvals = np.asarray(dro.cfg.bvals, dtype=float)
    if family == "biexp":
        clean = dro.clean_signal_img
    elif family == "stretched":
        clean_fine = ivim_stretched(bvals, dro.D_true, dro.Dstar_true, dro.f_true, beta_stretch=0.85)
        clean = _block_reduce_mean(clean_fine, dro.cfg.upsample_factor, dro.cfg.ndim)
    elif family == "dispersion_gamma":
        clean_fine = ivim_dispersion_gamma(bvals, dro.D_true, dro.Dstar_true, dro.f_true, k_shape=3.0)
        clean = _block_reduce_mean(clean_fine, dro.cfg.upsample_factor, dro.cfg.ndim)
    else:
        raise ValueError(f"Unknown IVIM signal family: {family!r}")
    return add_rician_noise(clean, snr=snr, rng=rng, s0=1.0)


def fit_ivim_parameters(
    signal: np.ndarray,
    bvals: Tuple[float, ...] = (0.0, 20.0, 50.0, 100.0, 250.0, 600.0),
    b_split: float = 200.0,
) -> Dict[str, np.ndarray]:
    """Vectorized two-step segmented IVIM estimator returning point estimates and residual scales."""
    b = np.asarray(bvals, dtype=float)
    sig = np.asarray(signal, dtype=float)
    s0 = np.maximum(sig[..., 0], 1e-4)
    snorm = np.clip(sig / s0[..., None], 1e-5, 2.5)

    hi = b >= b_split
    if int(np.sum(hi)) < 2:
        hi = b >= np.sort(b)[-2]
    b_hi = b[hi]
    bm = float(np.mean(b_hi))
    sxx = float(np.sum((b_hi - bm) ** 2))

    y_hi = np.log(snorm[..., hi])
    ym = np.mean(y_hi, axis=-1)
    slope = np.sum((y_hi - ym[..., None]) * (b_hi - bm), axis=-1) / sxx
    inter = ym - slope * bm

    D_hat = np.clip(-slope, 0.35e-3, 2.20e-3)
    f_hat = np.clip(1.0 - np.exp(inter), 0.0, 0.60)

    lo = (b > 0.0) & (b < b_split)
    if int(np.sum(lo)) >= 2:
        b_lo = b[lo]
        mono_lo = (1.0 - f_hat)[..., None] * np.exp(-b_lo * D_hat[..., None])
        resid_lo = np.clip(snorm[..., lo] - mono_lo, 1e-4, 2.0)
        y_lo = np.log(resid_lo / np.maximum(f_hat[..., None], 1e-3))
        b_lo_m = float(np.mean(b_lo))
        slope_lo = np.sum((y_lo - np.mean(y_lo, axis=-1, keepdims=True)) * (b_lo - b_lo_m), axis=-1) / float(
            np.sum((b_lo - b_lo_m) ** 2)
        )
        Dstar_hat = np.clip(-slope_lo, 2.5e-3, 100.0e-3)
    else:
        Dstar_hat = np.full_like(D_hat, 15.0e-3)

    pred = f_hat[..., None] * np.exp(-b * Dstar_hat[..., None]) + (1.0 - f_hat[..., None]) * np.exp(
        -b * D_hat[..., None]
    )
    rss_std = np.sqrt(np.mean((snorm - pred) ** 2, axis=-1) + 1e-6)

    # Estimate empirical SNR directly from background/curve residual if needed
    return {
        "f_hat": f_hat,
        "D_hat": D_hat,
        "Dstar_hat": Dstar_hat,
        "s0_hat": s0,
        "rss_std": rss_std,
    }


@dataclass
class SplitConformalCalibrator:
    """Split-conformal interval calibrator for quantitative IVIM `(f, D)` estimates.

    Calibrates finite-sample-valid `(1 - alpha)` prediction intervals on an independent
    synthetic calibration cohort at a given acquisition SNR without accessing test truth.
    """

    alpha: float = 0.10  # 90% nominal conformal coverage
    snr: float = 20.0
    q_f: float = 1.645
    q_D: float = 1.645

    @staticmethod
    def _heuristic_scales(snr: float, rss_std: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scale_f = np.maximum(0.55 / float(snr) + 0.55 * rss_std, 1e-4)
        scale_D = np.maximum(0.45e-3 / float(snr) + 0.40e-3 * rss_std, 1e-6)
        return scale_f, scale_D

    @classmethod
    def fit(
        cls,
        dro: SyntheticTumorDRO,
        snr: float,
        alpha: float = 0.10,
        n_cal_scans: int = 120,
        cal_seed: int = 990000,
    ) -> "SplitConformalCalibrator":
        """Fit split-conformal quantiles on an independent synthetic calibration cohort."""
        rng_cal = np.random.default_rng(cal_seed + int(round(snr * 100)))
        mask = dro.tumor_mask_img
        clean_tum = dro.clean_signal_img[mask]  # (V_tum, nb)
        f_ref = dro.f_img_true[mask]
        D_ref = dro.D_img_true[mask]

        # Generate independent calibration realizations
        batched_clean = np.broadcast_to(clean_tum[None, :, :], (n_cal_scans, clean_tum.shape[0], clean_tum.shape[1]))
        noisy = add_rician_noise(batched_clean, snr=snr, rng=rng_cal, s0=1.0)
        est = fit_ivim_parameters(noisy, bvals=dro.cfg.bvals, b_split=dro.cfg.b_split)

        scale_f, scale_D = cls._heuristic_scales(snr, est["rss_std"])
        scores_f = np.abs(est["f_hat"] - f_ref[None, :]) / scale_f
        scores_D = np.abs(est["D_hat"] - D_ref[None, :]) / scale_D

        n_tot = scores_f.size
        level = min((1.0 - alpha) * (1.0 + 1.0 / n_tot), 1.0)
        q_f = float(np.quantile(scores_f, level))
        q_D = float(np.quantile(scores_D, level))
        return cls(alpha=alpha, snr=float(snr), q_f=q_f, q_D=q_D)

    def predict_intervals(self, fit_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Return calibrated `(1 - alpha)` conformal intervals `[f_lo, f_hi]` and `[D_lo, D_hi]`."""
        fh = fit_dict["f_hat"]
        Dh = fit_dict["D_hat"]
        scale_f, scale_D = self._heuristic_scales(self.snr, fit_dict["rss_std"])
        hw_f = self.q_f * scale_f
        hw_D = self.q_D * scale_D
        return {
            "f_lo": np.clip(fh - hw_f, 0.0, 0.65),
            "f_hi": np.clip(fh + hw_f, 0.0, 0.65),
            "f_halfwidth": hw_f,
            "D_lo": np.clip(Dh - hw_D, 0.35e-3, 2.20e-3),
            "D_hi": np.clip(Dh + hw_D, 0.35e-3, 2.20e-3),
            "D_halfwidth": hw_D,
        }
