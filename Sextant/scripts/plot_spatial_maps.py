"""
scripts/plot_spatial_maps.py

Generates paper/figures/fig_spatial_maps.pdf showing 2D axial slices of
S0, D, f, and D* overlaid with lower/upper boundary-railed masks for the
OSIPI abdominal cohort and TCGA-LIHC 4-b liver cohort (Reviewer 2 Specific 2).
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def reconstruct_slice(
    vol_4d: np.ndarray,
    roi_mask_3d: np.ndarray,
    D_fit: np.ndarray,
    f_fit: np.ndarray,
    Dstar_fit: np.ndarray,
    lower_rail_mask: np.ndarray,
    upper_rail_mask: np.ndarray,
    slice_idx: int | None = None,
) -> dict:
    """
    Maps 1D fitted ROI vectors back onto the 3D volume grid and extracts the
    axial slice with the largest ROI cross-section (or user-specified slice_idx).
    """
    nx, ny, nz = roi_mask_3d.shape
    D_vol = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    f_vol = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    Dstar_vol = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    rail_code_vol = np.zeros((nx, ny, nz), dtype=int)  # 0=none, 1=lower, 2=upper

    D_vol[roi_mask_3d] = D_fit * 1e3        # in 10^-3 mm^2/s
    f_vol[roi_mask_3d] = f_fit * 100.0      # in %
    Dstar_vol[roi_mask_3d] = Dstar_fit * 1e3  # in 10^-3 mm^2/s

    codes = np.zeros_like(D_fit, dtype=int)
    codes[lower_rail_mask] = 1
    codes[upper_rail_mask] = 2
    rail_code_vol[roi_mask_3d] = codes

    if slice_idx is None:
        # Select axial slice with maximum number of high-SNR ROI voxels
        voxel_counts = np.sum(roi_mask_3d, axis=(0, 1))
        slice_idx = int(np.argmax(voxel_counts))

    s0_slice = np.rot90(vol_4d[:, :, slice_idx, 0])
    d_slice = np.rot90(D_vol[:, :, slice_idx])
    f_slice = np.rot90(f_vol[:, :, slice_idx])
    dstar_slice = np.rot90(Dstar_vol[:, :, slice_idx])
    rail_slice = np.rot90(rail_code_vol[:, :, slice_idx])
    mask_slice = np.rot90(roi_mask_3d[:, :, slice_idx])

    return {
        "slice_idx": slice_idx,
        "s0": s0_slice,
        "D": d_slice,
        "f": f_slice,
        "Dstar": dstar_slice,
        "rail": rail_slice,
        "mask": mask_slice,
    }


def plot_two_cohort_spatial_figure(
    osipi_slice: dict,
    lihc_slice: dict,
    out_path: Path = Path("paper/figures/fig_spatial_maps.pdf"),
) -> None:
    """
    Renders the 2x4 multi-panel spatial figure and saves to PDF and PNG.
    """
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2), constrained_layout=True)

    rows = [
        ("OSIPI Human Abdomen (12-b, 3T)", osipi_slice),
        ("TCGA-LIHC Liver (4-b, 1.5T)", lihc_slice),
    ]

    # Overlay colormap: 1 -> Cyan (lower bound), 2 -> Magenta (upper bound)
    rail_cmap = ListedColormap(["#00E5FF", "#FF1744"])

    for r_idx, (cohort_label, sdata) in enumerate(rows):
        ax_s0, ax_d, ax_f, ax_ds = axes[r_idx]

        # Background anatomical S0 normalized to [0, 99th percentile]
        s0 = sdata["s0"]
        s0_vmax = np.nanpercentile(s0[s0 > 0], 99) if np.any(s0 > 0) else 1.0

        # Column 1: Baseline S0 + ROI contour
        im0 = ax_s0.imshow(s0, cmap="gray", vmin=0, vmax=s0_vmax)
        ax_s0.contour(sdata["mask"], levels=[0.5], colors="#FFD600", linewidths=0.8)
        ax_s0.set_title(f"{cohort_label}\n(A) Baseline $S_0$ & ROI")
        fig.colorbar(im0, ax=ax_s0, fraction=0.046, pad=0.03, label="Signal (a.u.)")

        # Column 2: Tissue Diffusivity D
        ax_d.imshow(s0, cmap="gray", vmin=0, vmax=s0_vmax, alpha=0.45)
        im_d = ax_d.imshow(sdata["D"], cmap="viridis", vmin=0.5, vmax=3.0)
        ax_d.set_title("(B) Tissue Diffusivity $D$")
        fig.colorbar(
            im_d, ax=ax_d, fraction=0.046, pad=0.03,
            label=r"$D$ ($\times 10^{-3}\ \mathrm{mm^2/s}$)"
        )

        # Column 3: Perfusion Fraction f
        ax_f.imshow(s0, cmap="gray", vmin=0, vmax=s0_vmax, alpha=0.45)
        im_f = ax_f.imshow(sdata["f"], cmap="magma", vmin=0.0, vmax=40.0)
        ax_f.set_title("(C) Perfusion Fraction $f$")
        fig.colorbar(im_f, ax=ax_f, fraction=0.046, pad=0.03, label=r"$f$ (%)")

        # Column 4: D* with binary Railing Overlay
        ax_ds.imshow(s0, cmap="gray", vmin=0, vmax=s0_vmax, alpha=0.45)
        im_ds = ax_ds.imshow(sdata["Dstar"], cmap="cividis", vmin=3.0, vmax=50.0)
        rail_masked = np.ma.masked_where(sdata["rail"] == 0, sdata["rail"])
        ax_ds.imshow(rail_masked, cmap=rail_cmap, vmin=1, vmax=2, alpha=0.85)
        ax_ds.set_title(r"(D) $D^*$ + Boundary-Railed Mask")
        fig.colorbar(
            im_ds, ax=ax_ds, fraction=0.046, pad=0.03,
            label=r"$D^*$ ($\times 10^{-3}\ \mathrm{mm^2/s}$)"
        )

        for ax in (ax_s0, ax_d, ax_f, ax_ds):
            ax.axis("off")

    legend_handles = [
        Patch(facecolor="#FF1744", edgecolor="none", label=r"Upper-railed ($D^*_{\max}$)"),
        Patch(facecolor="#00E5FF", edgecolor="none", label=r"Lower-railed ($D^*_{\min}$)"),
        Patch(facecolor="none", edgecolor="#FFD600", label="Analysed high-SNR ROI"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, -0.04),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[ plot_spatial_maps ] Saved {out_path}")


def main() -> None:
    import glob
    import os
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "sextant-core"))

    from sextant.cohorts import _background_sigma
    from sextant.fashion_reuse import load_railing
    from sextant.railing import fit_params, rail_mask

    R = load_railing()
    snr_floor = float(R["SNR_FLOOR"])
    lower_rail = float(R["DSTAR_LOWER_RAIL"])
    upper_rail = float(R["DSTAR_UPPER_RAIL"])

    # 1. OSIPI full abdomen
    extract_dir = root / "data" / "osipi" / "extracted"
    img_path = str(extract_dir / "abdomen.nii.gz")
    mask_path = str(extract_dir / "mask_full_temp.nii.gz")
    bval_path = str(extract_dir / "abdomen.bval")
    img, mask, coords, bvals_raw, fit_signals, snrs = R["load_voxels"](
        img_path, mask_path, bval_path
    )
    hi = snrs >= snr_floor
    coords_hi = coords[hi]
    signals_hi = np.asarray(fit_signals[hi], dtype=float)

    full_mask_3d = np.zeros(mask.shape, dtype=bool)
    full_mask_3d[coords_hi[:, 0], coords_hi[:, 1], coords_hi[:, 2]] = True
    osipi_slice_idx = int(np.argmax(np.sum(full_mask_3d, axis=(0, 1))))

    in_slice = coords_hi[:, 2] == osipi_slice_idx
    slice_coords = coords_hi[in_slice]
    slice_signals = signals_hi[in_slice]
    osipi_mask_3d = np.zeros(mask.shape, dtype=bool)
    osipi_mask_3d[slice_coords[:, 0], slice_coords[:, 1], slice_coords[:, 2]] = True

    osipi_params = fit_params(slice_signals, bvals=R["TARGET_BVALS"], wide=False)
    _, osipi_lo, osipi_hi = rail_mask(osipi_params[:, 1], lower_rail, upper_rail)
    # Build 4D volume with b=0 average in channel 0 for anatomical S0 display
    s0_3d = np.mean(img[..., bvals_raw == 0], axis=-1)[..., None]
    osipi_slice = reconstruct_slice(
        vol_4d=s0_3d,
        roi_mask_3d=osipi_mask_3d,
        D_fit=osipi_params[:, 0],
        f_fit=osipi_params[:, 2],
        Dstar_fit=osipi_params[:, 1],
        lower_rail_mask=osipi_lo,
        upper_rail_mask=osipi_hi,
        slice_idx=osipi_slice_idx,
    )

    # 2. TCGA-LIHC 4-b liver
    lihc_files = sorted(glob.glob(str(root / "data" / "tcga_lihc" / "liver_4b*.npz")))
    if not lihc_files:
        raise FileNotFoundError("TCGA-LIHC 4-b data not found in data/tcga_lihc/")
    d = np.load(lihc_files[0])
    signals4d = np.asarray(d["signals4d"], dtype=float)
    bvals = np.asarray(d["bvals"], dtype=float)
    order = np.argsort(bvals)
    bvals = bvals[order]
    signals4d = signals4d[..., order]
    H, W, Z, nb = signals4d.shape
    s0 = signals4d[..., 0]
    sigma = float(np.median([_background_sigma(signals4d[:, :, z, 0]) for z in range(Z)]))
    snr_map = np.where(s0 > 0, s0 / sigma, 0.0)
    valid_3d = (s0 > 0) & np.isfinite(signals4d).all(axis=-1) & (snr_map >= snr_floor)
    lihc_slice_idx = int(np.argmax(np.sum(valid_3d, axis=(0, 1))))

    lihc_mask_3d = np.zeros((H, W, Z), dtype=bool)
    lihc_mask_3d[:, :, lihc_slice_idx] = valid_3d[:, :, lihc_slice_idx]
    lihc_vox_sig = signals4d[lihc_mask_3d]
    lihc_fit_sig = lihc_vox_sig / lihc_vox_sig[:, :1]
    lihc_params = fit_params(lihc_fit_sig, bvals=bvals, wide=False)
    _, lihc_lo, lihc_hi = rail_mask(lihc_params[:, 1], lower_rail, upper_rail)

    lihc_slice = reconstruct_slice(
        vol_4d=signals4d,
        roi_mask_3d=lihc_mask_3d,
        D_fit=lihc_params[:, 0],
        f_fit=lihc_params[:, 2],
        Dstar_fit=lihc_params[:, 1],
        lower_rail_mask=lihc_lo,
        upper_rail_mask=lihc_hi,
        slice_idx=lihc_slice_idx,
    )

    out_pdf = root / "paper" / "figures" / "fig_spatial_maps.pdf"
    plot_two_cohort_spatial_figure(osipi_slice, lihc_slice, out_path=out_pdf)


if __name__ == "__main__":
    main()
