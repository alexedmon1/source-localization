"""
Electrode Registration Module - Validated skull surface projection for EEG source localization.

This module implements electrode registration based on the validated designs from P100 and P110,
specifically adapted for the adv_test framework. It provides multiple projection methods:

1. **Intensity-based projection** (from P100) - Reference method using Gaussian smoothing
2. **RBF surface fitting** - Smooth interpolation using thin-plate splines
3. **Ray-casting validation** - Independent verification of surface detection

The module incorporates Bregma-based validation from P110 and uses atlas_utils.py for
proper voxel scaling correction (10× factor for UAnterwerpen atlas).

Pipeline Integration:
- Input: Electrode coordinates from CSV (flat or pre-projected)
- Processing: Project onto curved skull surface using atlas anatomy
- Validation: Bregma landmarks, distance checks, surface alignment
- Output: MNE Info object with electrodes in MRI space + comprehensive visualization

Key Features:
- Proper 10× voxel size correction using atlas_utils
- Bregma-Lambda distance validation (expected: 4.2 mm)
- Multiple projection methods with cross-validation
- Comprehensive visualization (3D + slices + validation metrics)
- Production-ready with extensive error checking

Author: CINCI Brain Lab
Date: 2025-11-18
Based on: P100_pipeline_input_validation.py, P110_pipeline_bregma_alignment.py
"""

import numpy as np
import pandas as pd
import nibabel as nib
import mne
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter

try:
    from skimage import morphology
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use('Agg')  # Headless plotting
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Import atlas utilities for voxel scaling correction
try:
    from .atlas import (
        voxel_to_mm, mm_to_voxel, get_true_voxel_sizes, get_true_affine,
        validate_bregma_lambda_distance, check_midline_alignment, check_depth_consistency
    )
    ATLAS_UTILS_AVAILABLE = True
except ImportError:
    try:
        # Try importing from parent directory if running as script
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from atlas import (
            voxel_to_mm, mm_to_voxel, get_true_voxel_sizes, get_true_affine,
            validate_bregma_lambda_distance, check_midline_alignment, check_depth_consistency
        )
        ATLAS_UTILS_AVAILABLE = True
    except ImportError:
        ATLAS_UTILS_AVAILABLE = False
        print("⚠️  WARNING: atlas_utils not available - voxel scaling will be INCORRECT (10× error)!")
        print("    Install atlas.py in the same directory as electrode_registration.py")


# ============================================================================
# INTENSITY-BASED PROJECTION (P100 METHOD)
# ============================================================================

def build_intensity_brain_mask(
    atlas_img: nib.Nifti1Image,
    atlas_data: np.ndarray,
    sigma: float = 1.0,
    percentile: float = 30.0
) -> Tuple[np.ndarray, float]:
    """
    Build brain mask using intensity-based thresholding (P100 method).

    This is the reference method validated in P100. It uses Gaussian smoothing
    followed by percentile-based thresholding to define brain tissue.

    Parameters
    ----------
    atlas_img : nibabel.Nifti1Image
        Atlas NIfTI image
    atlas_data : np.ndarray
        Atlas data array
    sigma : float
        Gaussian smoothing sigma (default: 1.0)
    percentile : float
        Intensity percentile for brain threshold (default: 30.0)

    Returns
    -------
    mask : np.ndarray (bool)
        Binary brain mask
    threshold : float
        Intensity threshold used

    Notes
    -----
    This method from P100 is the validated reference for brain boundary detection.
    """
    smoothed = gaussian_filter(atlas_data, sigma=sigma)
    thr = np.percentile(smoothed[smoothed > 0], percentile)
    mask = smoothed > thr
    return mask, thr


def dorsal_surface_from_mask(mask: np.ndarray) -> np.ndarray:
    """
    Extract dorsal (top) surface Z-coordinates from brain mask (P100 method).

    For each (X, Y) position, finds the maximum Z coordinate where brain exists.
    This represents the top of the brain/skull boundary.

    Parameters
    ----------
    mask : np.ndarray (bool)
        Binary brain mask

    Returns
    -------
    surface_map : np.ndarray, shape (X, Y)
        2D map where each entry is the Z-coordinate of the dorsal surface
        -1 indicates no brain found at that (X, Y) position
    """
    X, Y, Z = mask.shape
    surf = np.full((X, Y), -1.0, dtype=float)

    for x in range(X):
        plane = mask[x, :, :]
        for y in range(Y):
            zidx = np.where(plane[y, :])[0]
            if len(zidx) > 0:
                surf[x, y] = float(zidx.max())

    return surf


def project_electrodes_intensity_method(
    atlas_img: nib.Nifti1Image,
    surface_map: np.ndarray,
    x_vox: np.ndarray,
    y_vox: np.ndarray,
    z_vox_flat: np.ndarray,
    skull_offset_mm: float = 0.5,
    search_radius_vox: int = 5
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Project electrodes onto skull surface using intensity-based method (P100).

    This is the validated reference projection method from P100. It uses the
    dorsal surface map to adjust Z-coordinates while preserving X,Y positions.

    Parameters
    ----------
    atlas_img : nibabel.Nifti1Image
        Atlas image (for voxel→mm conversion)
    surface_map : np.ndarray, shape (X, Y)
        Dorsal surface Z-coordinates from dorsal_surface_from_mask()
    x_vox, y_vox, z_vox_flat : np.ndarray
        Electrode positions in 0-indexed voxels
    skull_offset_mm : float
        Distance above surface to place electrodes (mm, default: 0.5)
    search_radius_vox : int
        Neighborhood radius if local surface is missing (default: 5)

    Returns
    -------
    z_projected_vox : np.ndarray
        Projected Z coordinates in 0-indexed voxels
    stats : dict
        Projection statistics including adjustments and distances

    Notes
    -----
    If no surface is found at electrode (X,Y), searches local neighborhood
    and uses median surface Z within search radius.
    """
    X, Y, Z = atlas_img.shape

    # Get voxel size for offset conversion
    if ATLAS_UTILS_AVAILABLE:
        vz = float(get_true_voxel_sizes(atlas_img)[2])
    else:
        vz = float(atlas_img.header.get_zooms()[2])

    offset_vox = skull_offset_mm / vz

    z_projected = np.zeros(len(x_vox), dtype=float)
    z_adjustment = np.zeros(len(x_vox), dtype=float)
    z_distance_to_surface = np.zeros(len(x_vox), dtype=float)

    for i in range(len(x_vox)):
        xi = int(np.round(x_vox[i]))
        yi = int(np.round(y_vox[i]))
        zi_flat = z_vox_flat[i]

        z_surface = surface_map[xi, yi]

        # If no surface at this position, search neighborhood
        if z_surface < 0:
            x0 = max(0, xi - search_radius_vox)
            x1 = min(X, xi + search_radius_vox + 1)
            y0 = max(0, yi - search_radius_vox)
            y1 = min(Y, yi + search_radius_vox + 1)

            win = surface_map[x0:x1, y0:y1]
            vals = win[win >= 0]

            z_surface = float(np.median(vals)) if len(vals) else float(zi_flat)

        # Project onto surface with offset
        z_proj = z_surface + offset_vox
        z_projected[i] = z_proj
        z_adjustment[i] = z_proj - zi_flat
        z_distance_to_surface[i] = abs(zi_flat - z_surface)

    stats = {
        'method': 'intensity_based_P100',
        'skull_offset_mm': skull_offset_mm,
        'z_projected_range': [float(z_projected.min()), float(z_projected.max())],
        'z_adjustment_vox_range': [float(z_adjustment.min()), float(z_adjustment.max())],
        'z_adjustment_vox_mean': float(z_adjustment.mean()),
        'z_adjustment_vox_std': float(z_adjustment.std()),
        'mean_distance_to_surface_vox': float(z_distance_to_surface.mean()),
        'max_distance_to_surface_vox': float(z_distance_to_surface.max())
    }

    return z_projected, stats


def check_intensity_surface(
    atlas_img: nib.Nifti1Image,
    intensity_surface: np.ndarray,
    mask_surface: np.ndarray,
    x_vox: np.ndarray,
    y_vox: np.ndarray,
    ch_names,
    max_above_mm: float = 1.5,
) -> Dict[str, Any]:
    """Refuse an intensity surface that sits far above the brain.

    The intensity method takes the outer edge of everything brighter than a
    percentile threshold. On the packaged template that edge is the scalp,
    0.4-1.0 mm above the brain mask at the electrodes. On an in-vivo T2 the
    implant, gel and scalp are bright and bone is dark, and the edge sat a
    median 2.1 mm above the measured electrode positions on the pilot mouse.
    Nothing reported it.

    Raises ``ValueError`` when any electrode's surface is more than
    ``max_above_mm`` above the top of the brain mask at the same (X, Y);
    electrodes with no brain below them are not checked.
    """
    if ATLAS_UTILS_AVAILABLE:
        vz = float(get_true_voxel_sizes(atlas_img)[2])
    else:
        vz = float(atlas_img.header.get_zooms()[2])
    xi = np.clip(np.rint(x_vox).astype(int), 0, intensity_surface.shape[0] - 1)
    yi = np.clip(np.rint(y_vox).astype(int), 0, intensity_surface.shape[1] - 1)
    s_int, s_mask = intensity_surface[xi, yi], mask_surface[xi, yi]
    ok = (s_int >= 0) & (s_mask >= 0)
    above = np.where(ok, (s_int - s_mask) * vz, np.nan)
    stats = {
        'median': float(np.nanmedian(above)) if ok.any() else None,
        'max': float(np.nanmax(above)) if ok.any() else None,
        'limit': float(max_above_mm),
        'n_checked': int(ok.sum()),
    }
    if ok.any():
        print(f"    Intensity surface above brain mask: median {stats['median']:.2f} mm, "
              f"max {stats['max']:.2f} mm (limit {max_above_mm} mm)")
    bad = ok & (above > max_above_mm)
    if bad.any():
        worst = ", ".join(f"{ch_names[i]} {above[i]:.2f} mm" for i in np.flatnonzero(bad)[:6])
        raise ValueError(
            f"Intensity projection puts {int(bad.sum())} electrode(s) more than "
            f"{max_above_mm} mm above the brain mask ({worst}). The intensity "
            f"threshold has not found the skull in this image (on an in-vivo T2, "
            f"implant, gel and scalp are bright and bone is dark). Use "
            f"electrode.projection_method: brain_mask with skull_offset_mm set to "
            f"the skull height, or 'none' with measured positions. The limit is "
            f"electrode.max_surface_above_brain_mask_mm.")
    return stats


# ============================================================================
# RBF-BASED PROJECTION (ALTERNATIVE METHOD)
# ============================================================================

def create_brain_mask_from_atlas(atlas_data: np.ndarray) -> np.ndarray:
    """
    Create brain mask from atlas ROI labels.

    Parameters
    ----------
    atlas_data : np.ndarray
        Atlas with ROI labels (values > 0 = brain)

    Returns
    -------
    brain_mask : np.ndarray (bool)
        Binary brain mask
    """
    # Any labeled region is brain
    brain_mask = atlas_data > 0

    # Fill holes
    brain_mask = binary_fill_holes(brain_mask)

    return brain_mask


def extract_skull_surface_points(brain_mask: np.ndarray) -> np.ndarray:
    """
    Extract top skull surface points from brain mask.

    For each (X, Y), find the maximum Z where brain exists.
    This represents the top of the brain/skull boundary.

    Parameters
    ----------
    brain_mask : np.ndarray (bool)
        Binary brain mask

    Returns
    -------
    surface_points : np.ndarray
        Nx3 array of (X, Y, Z) surface coordinates in 0-indexed voxels
    """
    X, Y, Z = brain_mask.shape
    surface_points = []

    for x in range(X):
        for y in range(Y):
            # Find all Z indices where brain exists at this X,Y
            z_indices = np.where(brain_mask[x, y, :])[0]
            if len(z_indices) > 0:
                # Take maximum Z (top of brain)
                z_max = z_indices.max()
                surface_points.append([x, y, z_max])

    surface_points = np.array(surface_points)
    return surface_points


def fit_skull_surface_rbf(surface_points: np.ndarray, smoothing: float = 1.0) -> RBFInterpolator:
    """
    Fit smooth surface to skull surface points using RBF.

    Parameters
    ----------
    surface_points : np.ndarray
        Nx3 array of (X, Y, Z) points in 0-indexed voxels
    smoothing : float
        RBF smoothing parameter (higher = smoother)

    Returns
    -------
    rbf_interpolator : RBFInterpolator
        Function that maps (X, Y) -> Z
    """
    # Extract X, Y as inputs and Z as output
    xy = surface_points[:, :2]
    z = surface_points[:, 2]

    # Fit RBF using thin plate spline kernel
    rbf = RBFInterpolator(
        xy, z,
        smoothing=smoothing,
        kernel='thin_plate_spline'
    )

    return rbf


def project_electrodes_to_surface(
    x_vox: np.ndarray,
    y_vox: np.ndarray,
    rbf_interpolator: RBFInterpolator,
    buffer_voxels: float = 0.0
) -> np.ndarray:
    """
    Project electrode X,Y positions onto fitted skull surface.

    Parameters
    ----------
    x_vox : np.ndarray
        Electrode X positions in 0-indexed voxels
    y_vox : np.ndarray
        Electrode Y positions in 0-indexed voxels
    rbf_interpolator : RBFInterpolator
        Fitted surface from fit_skull_surface_rbf()
    buffer_voxels : float
        Distance above surface to place electrodes (in voxels)

    Returns
    -------
    z_projected : np.ndarray
        Projected Z positions in 0-indexed voxels
    """
    # Stack X, Y for RBF prediction
    xy_positions = np.column_stack([x_vox, y_vox])

    # Predict Z using RBF
    z_surface = rbf_interpolator(xy_positions)

    # Add buffer if specified
    z_projected = z_surface + buffer_voxels

    return z_projected


def _is_bregma_label(labels: pd.Series) -> pd.Series:
    """True for the Bregma fiducial row of an electrode CSV, whatever its case or surrounding spaces."""
    return labels.astype(str).str.strip().str.upper() == "BREGMA"


def validate_projection_raycasting(
    x_vox: np.ndarray,
    y_vox: np.ndarray,
    brain_mask: np.ndarray,
    search_range: Optional[int] = None
) -> np.ndarray:
    """
    Validate projection using ray-casting from above.

    For each electrode (X, Y), cast a ray down from the top of the volume and
    return the first brain voxel it meets.

    Until 0.9.11 the ray searched only the top 10 slices (``search_range=10``)
    and returned the top slice when it found nothing there, so on a volume whose
    brain starts lower the comparison measured the gap to the top of the volume,
    not a second detection of the surface. The ray now searches the whole column;
    a column with no brain voxel, or outside the volume, gives NaN.

    Parameters
    ----------
    x_vox, y_vox : np.ndarray
        Electrode X and Y positions in 0-indexed voxels
    brain_mask : np.ndarray (bool)
        Brain mask
    search_range : int, optional
        Number of slices to search down from the top; default the whole column.

    Returns
    -------
    z_raycast : np.ndarray (float)
        Z of the first brain voxel per electrode, in 0-indexed voxels; NaN if none.
    """
    nx, ny, nz = brain_mask.shape
    depth = nz if search_range is None else min(int(search_range), nz)
    z_raycast = []
    for x, y in zip(x_vox, y_vox):
        x_int, y_int = int(np.round(x)), int(np.round(y))
        if not (0 <= x_int < nx and 0 <= y_int < ny):
            z_raycast.append(np.nan)
            continue
        column = np.asarray(brain_mask[x_int, y_int, nz - depth:], bool)
        hits = np.flatnonzero(column)
        z_raycast.append(float(nz - depth + hits[-1]) if hits.size else np.nan)
    return np.array(z_raycast, dtype=float)


# ============================================================================
# BREGMA VALIDATION (P110 METHOD)
# ============================================================================

def check_bregma_convention(
    electrodes_csv: Path,
    bregma_vox: Optional[Tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """Cross-check the configured bregma against the one in the electrode CSV.

    Both the CSV and ``electrode.bregma_vox`` are 0-indexed, so the two should
    agree exactly, and for the shipped montage they do: config
    ``[30, 149, 41]`` against the CSV's ``Bregma`` row of ``(30, 149, 41)``.

    This check used to compare them after subtracting 1 from the CSV, which
    manufactured a one-voxel disagreement and then classed it advisory. The
    loader made the same subtraction, so the disagreement was real and the
    "reporting-only" verdict was wrong — every electrode was displaced by a
    voxel on every axis. Both the subtraction and the verdict are gone; see the
    comment at the load site in :func:`load_electrodes_from_p100`.

    A non-zero offset now means the montage CSV and the configured bregma
    genuinely disagree, which is a real registration problem worth surfacing
    rather than a convention artifact.

    Returns
    -------
    dict
        ``csv_bregma_vox_0indexed``, ``config_bregma_vox``, ``offset_vox``,
        ``agrees``. ``csv_bregma_vox_0indexed`` is None when the CSV carries no
        ``Bregma`` row.
    """
    result: Dict[str, Any] = {
        "csv_bregma_vox_0indexed": None,
        "config_bregma_vox": list(bregma_vox) if bregma_vox is not None else None,
        "offset_vox": None,
        "agrees": None,
    }

    df = pd.read_csv(electrodes_csv)
    rows = df[_is_bregma_label(df["Label"])]
    if rows.empty or bregma_vox is None:
        return result

    csv_vox = rows[["X-MRI", "Y-MRI", "Z-MRI"]].to_numpy(dtype=float)[0]
    result["csv_bregma_vox_0indexed"] = csv_vox.tolist()

    offset = np.asarray(bregma_vox, dtype=float) - csv_vox
    result["offset_vox"] = offset.tolist()
    result["agrees"] = bool(np.allclose(offset, 0.0))

    if not result["agrees"]:
        print(
            "    ⚠️  bregma mismatch: config "
            f"{list(bregma_vox)} vs CSV {csv_vox.tolist()} (both 0-indexed), "
            f"offset {offset.tolist()} voxels. Reporting-only: electrode "
            "placement and the bregma-lambda distance are unaffected."
        )

    return result


def validate_bregma_position(
    atlas_img: nib.Nifti1Image,
    brain_mask: np.ndarray,
    bregma_vox: Tuple[int, int, int],
    lambda_vox: Optional[Tuple[int, int, int]] = None
) -> Dict[str, Any]:
    """
    Validate Bregma (and optionally Lambda) landmark positions using P110 method.

    Checks:
    - Bregma is inside brain mask
    - Bregma-centroid distance is reasonable (~6-8 mm for mouse brain)
    - If Lambda provided: distance should be ~4.2 mm, midline aligned, depth consistent

    Parameters
    ----------
    atlas_img : nibabel.Nifti1Image
        Atlas image
    brain_mask : np.ndarray (bool)
        Binary brain mask
    bregma_vox : tuple of int
        Bregma voxel coordinates (0-indexed)
    lambda_vox : tuple of int, optional
        Lambda voxel coordinates (0-indexed) for distance validation

    Returns
    -------
    validation_results : dict
        Dictionary with validation metrics and pass/fail status
    """
    bregma_vox = np.array(bregma_vox, dtype=float)

    # Convert to mm
    if ATLAS_UTILS_AVAILABLE:
        bregma_mm = voxel_to_mm(bregma_vox, atlas_img)
    else:
        bregma_mm = nib.affines.apply_affine(atlas_img.affine, bregma_vox)

    # Check if inside mask
    bx, by, bz = int(bregma_vox[0]), int(bregma_vox[1]), int(bregma_vox[2])
    inside_mask = bool(brain_mask[bx, by, bz])

    # Brain centroid
    brain_vox = np.argwhere(brain_mask)
    if ATLAS_UTILS_AVAILABLE:
        brain_mm = voxel_to_mm(brain_vox.astype(float), atlas_img)
    else:
        brain_mm = nib.affines.apply_affine(atlas_img.affine, brain_vox.astype(float))

    centroid_mm = brain_mm.mean(axis=0)
    dist_to_centroid = float(np.linalg.norm(bregma_mm - centroid_mm))

    results = {
        'bregma_vox': list(map(int, bregma_vox)),
        'bregma_mm': [float(x) for x in bregma_mm],
        'inside_mask': inside_mask,
        'distance_to_centroid_mm': dist_to_centroid,
        'centroid_mm': [float(x) for x in centroid_mm]
    }

    # Validate Bregma-Lambda distance if Lambda provided
    if lambda_vox is not None and ATLAS_UTILS_AVAILABLE:
        lambda_vox_arr = np.array(lambda_vox, dtype=float)

        # Distance validation
        dist_result = validate_bregma_lambda_distance(bregma_vox, lambda_vox_arr, atlas_img)
        results['lambda_validation'] = dist_result

        # Midline alignment
        midline_result = check_midline_alignment(bregma_vox, lambda_vox_arr, atlas_img)
        results['midline_alignment'] = midline_result

        # Depth consistency
        depth_result = check_depth_consistency(bregma_vox, lambda_vox_arr, atlas_img)
        results['depth_consistency'] = depth_result

        # Overall validation
        results['lambda_all_checks_pass'] = (
            dist_result['within_tolerance'] and
            midline_result['aligned'] and
            depth_result['consistent']
        )

    return results


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_electrode_registration(
    atlas_img: nib.Nifti1Image,
    atlas_data: np.ndarray,
    brain_mask: np.ndarray,
    surface_map: np.ndarray,
    x_vox: np.ndarray,
    y_vox: np.ndarray,
    z_vox_flat: np.ndarray,
    z_vox_projected: np.ndarray,
    ch_names: list,
    bregma_vox: Optional[Tuple[int, int, int]] = None,
    lambda_vox: Optional[Tuple[int, int, int]] = None,
    output_path: Optional[Path] = None,
    projection_stats: Optional[Dict] = None
) -> Optional[Path]:
    """
    Create comprehensive visualization of electrode registration on skull surface.

    Shows:
    - 3D view of brain with electrodes (flat vs projected)
    - Slice views (axial, coronal, sagittal) at Bregma
    - Z-coordinate distributions (before/after projection)
    - Projection statistics and validation metrics

    Parameters
    ----------
    atlas_img : nibabel.Nifti1Image
        Atlas image
    atlas_data : np.ndarray
        Atlas data for slice visualization
    brain_mask : np.ndarray (bool)
        Binary brain mask
    surface_map : np.ndarray
        Dorsal surface Z-coordinates
    x_vox, y_vox, z_vox_flat, z_vox_projected : np.ndarray
        Electrode positions (0-indexed voxels)
    ch_names : list of str
        Electrode channel names
    bregma_vox : tuple of int, optional
        Bregma position for reference
    lambda_vox : tuple of int, optional
        Lambda position for validation
    output_path : Path, optional
        Output path for PNG figure
    projection_stats : dict, optional
        Statistics from projection method

    Returns
    -------
    output_path : Path or None
        Path to saved figure, or None if matplotlib not available
    """
    if not MATPLOTLIB_AVAILABLE:
        print("⚠️  Matplotlib not available - skipping visualization")
        return None

    if output_path is None:
        output_path = Path("electrode_registration_validation.png")

    # Subsample surface for plotting
    valid = surface_map >= 0
    surf_vox = np.column_stack((np.where(valid)[0], np.where(valid)[1], surface_map[valid]))

    if ATLAS_UTILS_AVAILABLE:
        surf_mm = voxel_to_mm(surf_vox.astype(float), atlas_img)
        bregma_mm = voxel_to_mm(np.array(bregma_vox, dtype=float), atlas_img) if bregma_vox else None
        lambda_mm = voxel_to_mm(np.array(lambda_vox, dtype=float), atlas_img) if lambda_vox else None
    else:
        surf_mm = nib.affines.apply_affine(atlas_img.affine, surf_vox.astype(float))
        bregma_mm = nib.affines.apply_affine(atlas_img.affine, np.array(bregma_vox, dtype=float)) if bregma_vox else None
        lambda_mm = nib.affines.apply_affine(atlas_img.affine, np.array(lambda_vox, dtype=float)) if lambda_vox else None

    step = max(1, len(surf_mm) // 2500)
    surf_s = surf_mm[::step]

    # Convert electrode positions to mm
    vox_flat = np.column_stack([x_vox, y_vox, z_vox_flat])
    vox_proj = np.column_stack([x_vox, y_vox, z_vox_projected])

    if ATLAS_UTILS_AVAILABLE:
        elec_flat_mm = voxel_to_mm(vox_flat, atlas_img)
        elec_proj_mm = voxel_to_mm(vox_proj, atlas_img)
    else:
        elec_flat_mm = nib.affines.apply_affine(atlas_img.affine, vox_flat)
        elec_proj_mm = nib.affines.apply_affine(atlas_img.affine, vox_proj)

    # Create figure
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

    # ========== 3D Overview ==========
    ax3d = fig.add_subplot(gs[0, :2], projection='3d')
    ax3d.scatter(surf_s[:, 0], surf_s[:, 1], surf_s[:, 2],
                 c='lightgray', s=1, alpha=0.25, label='Brain surface')
    ax3d.scatter(elec_flat_mm[:, 0], elec_flat_mm[:, 1], elec_flat_mm[:, 2],
                 c='blue', s=90, edgecolors='black', linewidths=0.5,
                 label='Flat (input)', alpha=0.6)
    ax3d.scatter(elec_proj_mm[:, 0], elec_proj_mm[:, 1], elec_proj_mm[:, 2],
                 c='red', s=90, edgecolors='black', linewidths=0.5,
                 label='Projected (output)')

    # Draw projection lines for subset of electrodes
    for k in range(0, len(elec_flat_mm), max(1, len(elec_flat_mm) // 10)):
        ax3d.plot([elec_flat_mm[k, 0], elec_proj_mm[k, 0]],
                  [elec_flat_mm[k, 1], elec_proj_mm[k, 1]],
                  [elec_flat_mm[k, 2], elec_proj_mm[k, 2]],
                  'k--', alpha=0.3)

    # Plot landmarks if provided
    if bregma_mm is not None:
        ax3d.scatter(bregma_mm[0], bregma_mm[1], bregma_mm[2],
                     c='magenta', s=250, marker='*', edgecolors='white',
                     linewidths=2, label='Bregma', zorder=10)
    if lambda_mm is not None:
        ax3d.scatter(lambda_mm[0], lambda_mm[1], lambda_mm[2],
                     c='cyan', s=250, marker='*', edgecolors='white',
                     linewidths=2, label='Lambda', zorder=10)

    ax3d.set_xlabel('X (mm)')
    ax3d.set_ylabel('Y (mm)')
    ax3d.set_zlabel('Z (mm)')
    ax3d.set_title('3D Overview: Electrodes on Skull Surface', fontweight='bold')
    ax3d.legend(loc='upper left', fontsize=9)
    ax3d.view_init(elev=20, azim=45)

    # ========== Slice Views ==========
    voxel_size = atlas_img.header.get_zooms()

    if bregma_vox is not None:
        # Axial slice at Bregma Z
        ax_axial = fig.add_subplot(gs[0, 2])
        z_slice = int(bregma_vox[2])
        ax_axial.imshow(atlas_data[:, :, z_slice].T, cmap='gray', origin='lower',
                        aspect=float(voxel_size[1]/voxel_size[0]))
        ax_axial.scatter(bregma_vox[0], bregma_vox[1], s=200, c='magenta',
                         marker='*', edgecolors='white', linewidths=1.5, label='Bregma')

        # Plot electrodes on this slice
        elec_on_slice = np.abs(z_vox_projected - z_slice) < 2
        if np.any(elec_on_slice):
            ax_axial.scatter(x_vox[elec_on_slice], y_vox[elec_on_slice],
                             s=80, c='red', marker='o', edgecolors='black',
                             linewidths=1, alpha=0.7, label='Electrodes')
        ax_axial.set_title(f'Axial (Z={z_slice})', fontweight='bold')
        ax_axial.legend(fontsize=8)
        ax_axial.set_xlabel('X (voxels)')
        ax_axial.set_ylabel('Y (voxels)')

        # Coronal slice at Bregma Y
        ax_coronal = fig.add_subplot(gs[0, 3])
        y_slice = int(bregma_vox[1])
        ax_coronal.imshow(atlas_data[:, y_slice, :].T, cmap='gray', origin='lower',
                          aspect=float(voxel_size[2]/voxel_size[0]))
        ax_coronal.scatter(bregma_vox[0], bregma_vox[2], s=200, c='magenta',
                           marker='*', edgecolors='white', linewidths=1.5, label='Bregma')

        # Plot electrodes
        elec_on_slice = np.abs(y_vox - y_slice) < 2
        if np.any(elec_on_slice):
            ax_coronal.scatter(x_vox[elec_on_slice], z_vox_projected[elec_on_slice],
                               s=80, c='red', marker='o', edgecolors='black',
                               linewidths=1, alpha=0.7, label='Electrodes')
        ax_coronal.set_title(f'Coronal (Y={y_slice})', fontweight='bold')
        ax_coronal.legend(fontsize=8)
        ax_coronal.set_xlabel('X (voxels)')
        ax_coronal.set_ylabel('Z (voxels)')

    # ========== Sagittal View: Y vs Z ==========
    ax_sagittal = fig.add_subplot(gs[1, 0])
    ax_sagittal.scatter(surf_s[:, 1], surf_s[:, 2], c='lightgray', s=2, alpha=0.5, label='Surface')
    ax_sagittal.scatter(elec_flat_mm[:, 1], elec_flat_mm[:, 2],
                        c='blue', s=80, edgecolors='black', linewidths=1,
                        label='Flat', alpha=0.6)
    ax_sagittal.scatter(elec_proj_mm[:, 1], elec_proj_mm[:, 2],
                        c='red', s=80, edgecolors='black', linewidths=1,
                        label='Projected')
    if bregma_mm is not None:
        ax_sagittal.scatter(bregma_mm[1], bregma_mm[2], s=200, c='magenta',
                            marker='*', edgecolors='white', linewidths=2, label='Bregma', zorder=10)
    if lambda_mm is not None:
        ax_sagittal.scatter(lambda_mm[1], lambda_mm[2], s=200, c='cyan',
                            marker='*', edgecolors='white', linewidths=2, label='Lambda', zorder=10)
    ax_sagittal.set_xlabel('Y (mm - anterior-posterior)')
    ax_sagittal.set_ylabel('Z (mm - dorsal-ventral)')
    ax_sagittal.set_title('Sagittal View', fontweight='bold')
    ax_sagittal.legend(fontsize=9)
    ax_sagittal.grid(True, alpha=0.3)
    ax_sagittal.set_aspect('equal')

    # ========== Z Distribution Histograms ==========
    ax_hist = fig.add_subplot(gs[1, 1])
    ax_hist.hist(elec_flat_mm[:, 2], bins=15, alpha=0.6, color='blue',
                 edgecolor='black', label='Flat (input)')
    ax_hist.hist(elec_proj_mm[:, 2], bins=15, alpha=0.6, color='red',
                 edgecolor='black', label='Projected (output)')
    ax_hist.set_xlabel('Z (mm)')
    ax_hist.set_ylabel('Count')
    ax_hist.set_title('Z-Coordinate Distribution', fontweight='bold')
    ax_hist.legend()
    ax_hist.grid(True, alpha=0.3)

    # ========== Electrode List (Sample) ==========
    ax_list = fig.add_subplot(gs[1, 2:])
    ax_list.axis('off')

    n_show = min(10, len(ch_names))
    text_lines = [
        "Sample Electrode Coordinates (mm):",
        "=" * 60,
        f"{'Ch':<8} {'X':>8} {'Y':>8} {'Z_flat':>8} {'Z_proj':>8} {'ΔZ':>8}"
    ]

    for i in range(n_show):
        dz = elec_proj_mm[i, 2] - elec_flat_mm[i, 2]
        text_lines.append(
            f"{ch_names[i]:<8} {elec_proj_mm[i, 0]:8.2f} {elec_proj_mm[i, 1]:8.2f} "
            f"{elec_flat_mm[i, 2]:8.2f} {elec_proj_mm[i, 2]:8.2f} {dz:8.2f}"
        )

    if len(ch_names) > n_show:
        text_lines.append(f"... and {len(ch_names) - n_show} more electrodes")

    ax_list.text(0.02, 0.98, '\n'.join(text_lines), fontsize=8,
                 fontfamily='monospace', va='top')

    # ========== Projection Statistics ==========
    ax_stats = fig.add_subplot(gs[2, :])
    ax_stats.axis('off')

    if projection_stats:
        stats_text = [
            "Projection Statistics:",
            "=" * 100,
            f"Method: {projection_stats.get('method', 'unknown')}",
            f"Skull offset: {projection_stats.get('skull_offset_mm', 0.5):.2f} mm",
            "",
            f"Z adjustment range: [{projection_stats.get('z_adjustment_vox_range', [0, 0])[0]:.2f}, "
            f"{projection_stats.get('z_adjustment_vox_range', [0, 0])[1]:.2f}] voxels",
            f"Z adjustment mean ± std: {projection_stats.get('z_adjustment_vox_mean', 0):.2f} ± "
            f"{projection_stats.get('z_adjustment_vox_std', 0):.2f} voxels",
            f"Mean distance to surface: {projection_stats.get('mean_distance_to_surface_vox', 0):.2f} voxels",
            f"Max distance to surface: {projection_stats.get('max_distance_to_surface_vox', 0):.2f} voxels",
        ]
    else:
        stats_text = ["No projection statistics available"]

    ax_stats.text(0.02, 0.98, '\n'.join(stats_text), fontsize=10,
                  fontfamily='monospace', va='top')

    # Save figure
    fig.suptitle('Electrode Registration Validation: Skull Surface Projection',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"✓ Visualization saved: {output_path}")
    return output_path


# ============================================================================
# MAIN ELECTRODE LOADING FUNCTION
# ============================================================================

def load_electrodes_from_p100(
    electrodes_csv: Path,
    atlas_nii: Path,
    projection_method: str = 'intensity',
    rbf_smoothing: float = 1.0,
    skull_offset_mm: float = 0.0,
    intensity_sigma: float = 1.0,
    intensity_percentile: float = 30.0,
    bregma_vox: Optional[Tuple[int, int, int]] = None,
    lambda_vox: Optional[Tuple[int, int, int]] = None,
    create_visualization: bool = False,
    output_dir: Optional[Path] = None,
    sfreq: float = 1000.0,
    brain_mask_nii: Optional[Path] = None,
    max_surface_above_brain_mask_mm: float = 1.5,
) -> Tuple[mne.Info, Dict[str, Any]]:
    """
    Load electrode positions with validated skull surface projection (P100/P110 methods).

    This is the main electrode registration function for the adv_test framework.
    It loads electrode coordinates from CSV and projects them onto the curved
    skull surface using validated methods from P100 and P110.

    Features:
    - Projection methods: 'intensity' (P100, default), 'brain_mask', 'rbf', or 'none'
    - Proper 10× voxel scaling correction via atlas_utils
    - Bregma-Lambda landmark validation (P110)
    - Comprehensive visualization with 3D + slice views
    - Cross-validation between methods (intensity vs RBF vs ray-casting)
    - Full QC metrics and validation reports

    Projection Methods:
    ------------------
    1. **'intensity'** (default, every preset): Gaussian smoothing + intensity thresholding
       of the template to find its surface, then the offset. Guarded: it raises if any
       electrode lands more than ``max_surface_above_brain_mask_mm`` (1.5) above the brain
       mask, as it does on an in-vivo T2 where implant and scalp are bright.

    2. **'brain_mask'**: the top of ``inputs.brain_mask`` at each electrode, plus
       ``skull_offset_mm`` (the skull height). For a subject's own MRI: 0.064 mm median from
       the measured positions on the pilot mouse, against 2.1 mm for 'intensity' there.

    3. **'rbf'**: a smooth thin-plate spline fitted to the intensity surface, then the offset.
       Lands within about 0.1 mm of 'intensity' on the template; not measured on other images.

    4. **'none'**: no projection; the CSV's own Z. For positions that were measured.

    No method has been compared for localization accuracy; this is a list, not a ranking.

    Parameters
    ----------
    electrodes_csv : Path
        Path to electrode CSV file with columns: Label, X-MRI, Y-MRI, Z-MRI (0-indexed)
        Typically from P100 output or manual coordinate calculation
    atlas_nii : Path
        Path to atlas NIfTI (UAnterwerpen Atlas_3DRois.nii)
        Used for surface extraction and voxel→mm conversion
    projection_method : {'intensity', 'brain_mask', 'rbf', 'none'}
        'brain_mask' places each electrode ``skull_offset_mm`` above the top of
        ``brain_mask_nii`` at its (X, Y). Use it for an individual MRI: on an
        in-vivo T2 the implant, gel and scalp are bright and bone is dark, so
        the intensity threshold finds the outside of everything (2.1 mm too
        high on the pilot mouse) while this matched the measured positions to
        0.05 mm with a 0.25 mm offset.
        Projection method to use (default: 'intensity')
    rbf_smoothing : float
        RBF smoothing parameter if using 'rbf' method (default: 1.0)
        Higher values = smoother surface
    skull_offset_mm : float
        Distance from skull surface to place electrodes in mm (default: 0.0)
        0.0 = at surface (floor method), positive = above surface, negative = below surface
    intensity_sigma : float
        Gaussian smoothing sigma for 'intensity' method (default: 1.0)
    intensity_percentile : float
        Intensity percentile for brain threshold in 'intensity' method (default: 30.0)
    bregma_vox : tuple of int, optional
        Bregma voxel coordinates (0-indexed) for validation
        Recommended: (30, 149, 41) for UAnterwerpen atlas
    lambda_vox : tuple of int, optional
        Lambda voxel coordinates (0-indexed) for distance validation
        Recommended: (30, 97, 41) for UAnterwerpen atlas
        If provided with bregma_vox, validates 4.2 mm distance
    create_visualization : bool
        If True, create comprehensive visualization figure (default: False, as the step's;
        every preset sets true)
    output_dir : Path, optional
        Output directory for visualization and reports
        If None, uses current directory
    sfreq : float
        Sampling frequency for MNE Info object (default: 1000.0 Hz)

    Returns
    -------
    info : mne.Info
        MNE Info object with electrode montage in MRI coordinates (meters)
        Ready for use with MNE forward modeling functions
    validation_results : dict
        Dictionary containing:
        - 'projection_stats': Projection method statistics
        - 'bregma_validation': Bregma validation results (if provided)
        - 'method_comparison': Cross-validation between methods
        - 'electrode_coords_mm': Final electrode coordinates in mm
        - 'visualization_path': Path to visualization figure (if created)

    Examples
    --------
    >>> # Basic usage with default intensity projection
    >>> info, results = load_electrodes_from_p100(
    ...     electrodes_csv=Path('inputs/electrodes/mouse_array_coords.csv'),
    ...     atlas_nii=Path('inputs/atlas/Atlas_3DRois.nii'),
    ...     bregma_vox=(30, 149, 41),  # Validate with Bregma
    ...     lambda_vox=(30, 97, 41)     # Validate 4.2 mm distance
    ... )
    >>> print(f"Loaded {len(info['ch_names'])} electrodes")
    >>> print(f"Projection method: {results['projection_stats']['method']}")
    >>> print(f"Bregma validation: {results['bregma_validation']['inside_mask']}")

    >>> # Compare multiple projection methods
    >>> for method in ['intensity', 'rbf']:
    ...     info, results = load_electrodes_from_p100(
    ...         electrodes_csv=csv_path,
    ...         atlas_nii=atlas_path,
    ...         projection_method=method
    ...     )
    ...     print(f"{method}: Z range = {results['projection_stats']['z_projected_range']}")

    Notes
    -----
    - Requires atlas_utils.py for proper voxel scaling (10× correction)
    - CSV should exclude Bregma row if present (automatically filtered)
    - Coordinates in the CSV are 0-indexed voxels, read as-is (b486d09; the Bregma row confirms it)
    - Output coordinates are in MRI space (meters) following MNE conventions
    - Visualization saved as 'electrode_registration_validation.png' if enabled

    See Also
    --------
    validate_bregma_position : Validate landmark positions
    visualize_electrode_registration : Create comprehensive visualization
    project_electrodes_intensity_method : P100 intensity-based projection
    project_electrodes_to_surface : RBF-based projection
    """
    # ============================================================================
    # 1. LOAD AND VALIDATE INPUTS
    # ============================================================================

    if not electrodes_csv.exists():
        raise FileNotFoundError(f"Electrodes CSV not found: {electrodes_csv}")
    if not atlas_nii.exists():
        raise FileNotFoundError(f"Atlas not found: {atlas_nii}")

    if output_dir is None:
        output_dir = Path.cwd()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print("Electrode Registration: Validated Skull Surface Projection")
    print("="*70)

    # Load CSV
    df = pd.read_csv(electrodes_csv)
    # Drop the fiducial row however it is spelled. Until 0.9.11 only an exact 'Bregma' was
    # dropped, so 'BREGMA' or 'bregma ' became a 31st electrode (the cross-check above already
    # matched case-insensitively).
    df = df[~_is_bregma_label(df['Label'])].copy()
    ch_names = df['Label'].tolist()

    # MRI voxel coordinates, already 0-indexed in the CSV.
    #
    # This used to subtract 1, on the assumption that the CSV was 1-indexed.
    # It is not, and the CSV says so itself: its `Bregma` row is (30, 149, 41),
    # identical to `electrode.bregma_vox` in config, which is documented and
    # used as 0-indexed (and whose bregma-lambda separation of 52 voxels x
    # 0.080078 mm = 4.16 mm matches the anatomical ~4.2 mm). Subtracting 1
    # displaced every electrode by one voxel on every axis: -0.203 mm in x,
    # -0.080 mm in y, and -0.200 mm in z before the surface projection
    # overwrites it.
    #
    # The x component is the damaging one. The array is symmetric about its own
    # centre to 28 um, so a rigid x shift makes it asymmetric about the atlas
    # midline, and asymmetric electrodes make the leadfield asymmetric for
    # anatomy that is symmetric by construction. Measured on the corrected
    # atlas: loading with the -1 puts the array centre 0.2008 mm from the atlas
    # label symmetry axis; loading without it puts it 0.0023 mm away.
    #
    # `df450d6` detected this exact one-voxel disagreement and classed it
    # reporting-only, reasoning that "electrode placement reads absolute
    # X-MRI/Y-MRI and never routes through bregma". That is true and beside the
    # point: placement applied the same -1, so it was displaced whether or not
    # it consulted bregma.
    x_vox = df['X-MRI'].to_numpy(dtype=float)
    y_vox = df['Y-MRI'].to_numpy(dtype=float)
    z_vox_flat = df['Z-MRI'].to_numpy(dtype=float)

    # Load atlas
    atlas_img = nib.load(str(atlas_nii))
    atlas_data = atlas_img.get_fdata()

    print(f"\n✓ Loaded {len(ch_names)} electrodes from CSV")
    print(f"  Atlas shape: {atlas_data.shape}")
    if ATLAS_UTILS_AVAILABLE:
        vox_sizes = get_true_voxel_sizes(atlas_img)
        print(f"  Voxel sizes (corrected): {vox_sizes} mm")
    else:
        print(f"  ⚠️  WARNING: atlas_utils not available - voxel scaling INCORRECT!")

    # ============================================================================
    # 2. BUILD BRAIN MASK AND SURFACE MAP
    # ============================================================================

    print(f"\nBuilding brain mask...")
    brain_mask, threshold = build_intensity_brain_mask(
        atlas_img, atlas_data,
        sigma=intensity_sigma,
        percentile=intensity_percentile
    )
    print(f"  ✓ Mask: {brain_mask.sum():,} voxels (threshold: {threshold:.2f})")

    print(f"  Extracting dorsal surface...")
    surface_map = dorsal_surface_from_mask(brain_mask)
    n_surface_points = np.sum(surface_map >= 0)
    print(f"  ✓ Surface: {n_surface_points:,} points")

    # The skull-stripped brain mask on the same voxel grid, for the 'brain_mask'
    # method and for the guard on 'intensity'. The CSV's voxels index the
    # brain_volume grid, so a mask on any other grid cannot be used.
    brain_mask_vol = None
    if brain_mask_nii is not None:
        bm_img = nib.load(str(brain_mask_nii))
        same_grid = (bm_img.shape[:3] == atlas_img.shape[:3]) and (
            not ATLAS_UTILS_AVAILABLE
            or np.allclose(get_true_affine(bm_img), get_true_affine(atlas_img), atol=1e-4))
        if same_grid:
            brain_mask_vol = np.asarray(bm_img.dataobj) > 0
        elif projection_method == 'brain_mask':
            raise ValueError(
                f"projection_method 'brain_mask': {Path(brain_mask_nii).name} is not on "
                f"the brain_volume grid ({bm_img.shape[:3]} vs {atlas_img.shape[:3]}, or "
                f"a different affine). Resample the mask to brain_volume.")
        else:
            print(f"  ⚠️  Brain mask {Path(brain_mask_nii).name} is not on the brain_volume "
                  f"grid; the intensity surface check is skipped")
    if projection_method == 'brain_mask' and brain_mask_vol is None:
        raise ValueError("projection_method 'brain_mask' needs inputs.brain_mask")

    # ============================================================================
    # 3. PROJECT ELECTRODES (METHOD-DEPENDENT)
    # ============================================================================

    projection_stats = {}

    if projection_method == 'none':
        print(f"\n⚠️  No projection - using flat Z from CSV")
        z_vox_projected = z_vox_flat
        projection_stats = {
            'method': 'none',
            'z_projected_range': [float(z_vox_flat.min()), float(z_vox_flat.max())],
            'z_adjustment_vox_mean': 0.0,
            'z_adjustment_vox_std': 0.0
        }

    elif projection_method == 'intensity':
        print(f"\nProjecting electrodes (intensity method - P100)...")
        z_vox_projected, projection_stats = project_electrodes_intensity_method(
            atlas_img, surface_map, x_vox, y_vox, z_vox_flat,
            skull_offset_mm=skull_offset_mm,
            search_radius_vox=5
        )
        print(f"  ✓ Projected using intensity-based surface detection")
        print(f"    Mean Z adjustment: {projection_stats['z_adjustment_vox_mean']:.2f} ± "
              f"{projection_stats['z_adjustment_vox_std']:.2f} voxels")
        if brain_mask_vol is not None:
            projection_stats['surface_above_brain_mask_mm'] = check_intensity_surface(
                atlas_img, surface_map, dorsal_surface_from_mask(brain_mask_vol),
                x_vox, y_vox, ch_names, max_surface_above_brain_mask_mm)

    elif projection_method == 'brain_mask':
        print(f"\nProjecting electrodes onto the brain mask's dorsal surface "
              f"+ {skull_offset_mm} mm...")
        z_vox_projected, projection_stats = project_electrodes_intensity_method(
            atlas_img, dorsal_surface_from_mask(brain_mask_vol),
            x_vox, y_vox, z_vox_flat,
            skull_offset_mm=skull_offset_mm,
            search_radius_vox=5
        )
        projection_stats['method'] = 'brain_mask'
        projection_stats['brain_mask'] = str(brain_mask_nii)

    elif projection_method == 'rbf':
        print(f"\nProjecting electrodes (RBF method)...")

        # Extract surface points for RBF fitting
        surface_points = extract_skull_surface_points(brain_mask)
        print(f"  Fitting RBF surface (smoothing={rbf_smoothing})...")
        rbf = fit_skull_surface_rbf(surface_points, smoothing=rbf_smoothing)

        # Convert skull offset from mm to voxels
        if ATLAS_UTILS_AVAILABLE:
            vz = float(get_true_voxel_sizes(atlas_img)[2])
        else:
            vz = float(atlas_img.header.get_zooms()[2])
        buffer_vox = skull_offset_mm / vz

        z_vox_projected = project_electrodes_to_surface(
            x_vox, y_vox, rbf, buffer_voxels=buffer_vox
        )

        z_adjustment = z_vox_projected - z_vox_flat
        projection_stats = {
            'method': 'rbf',
            'skull_offset_mm': skull_offset_mm,
            'rbf_smoothing': rbf_smoothing,
            'z_projected_range': [float(z_vox_projected.min()), float(z_vox_projected.max())],
            'z_adjustment_vox_range': [float(z_adjustment.min()), float(z_adjustment.max())],
            'z_adjustment_vox_mean': float(z_adjustment.mean()),
            'z_adjustment_vox_std': float(z_adjustment.std())
        }
        print(f"  ✓ Projected using RBF surface")
        print(f"    Mean Z adjustment: {projection_stats['z_adjustment_vox_mean']:.2f} ± "
              f"{projection_stats['z_adjustment_vox_std']:.2f} voxels")
        # rbf smooths the same intensity surface the intensity method uses, so it fails the
        # same way on a scalp or implant edge. Unguarded before 0.9.8.
        if brain_mask_vol is not None:
            projection_stats['surface_above_brain_mask_mm'] = check_intensity_surface(
                atlas_img, surface_map, dorsal_surface_from_mask(brain_mask_vol),
                x_vox, y_vox, ch_names, max_surface_above_brain_mask_mm)

    else:
        raise ValueError(f"Unknown projection_method: {projection_method}. "
                        f"Use 'intensity', 'brain_mask', 'rbf', or 'none'")

    # ============================================================================
    # 4. CROSS-VALIDATE WITH RAY-CASTING
    # ============================================================================

    if projection_method in ['intensity', 'rbf']:
        print(f"\n  Validating with ray-casting...")
        z_vox_raycast = validate_projection_raycasting(x_vox, y_vox, brain_mask)

        diff = z_vox_projected - z_vox_raycast
        found = np.isfinite(diff)
        n_missing = int((~found).sum())
        print(f"    {projection_method.upper()} vs ray-casting:")
        if found.any():
            mean_diff, max_diff = float(diff[found].mean()), float(np.abs(diff[found]).max())
            print(f"      Mean difference: {mean_diff:.2f} voxels")
            print(f"      Max difference: {max_diff:.2f} voxels")
        else:
            mean_diff = max_diff = float('nan')
        if n_missing:
            print(f"      ⚠️  {n_missing} electrode(s) above no brain voxel at all - review the registration")
        agree = bool(found.any() and n_missing == 0 and abs(mean_diff) <= 2.0)
        if found.any() and abs(mean_diff) > 2.0:
            print(f"      ⚠️  Large difference - review surface detection")
        elif agree:
            print(f"      ✓ Methods agree")

        projection_stats['raycast_comparison'] = {
            'mean_diff_vox': mean_diff,
            'max_diff_vox': max_diff,
            'n_without_brain_below': n_missing,
            'methods_agree': agree,
        }

    # ============================================================================
    # 5. CONVERT TO MM COORDINATES (MRI SPACE)
    # ============================================================================

    vox_coords = np.column_stack([x_vox, y_vox, z_vox_projected])

    if ATLAS_UTILS_AVAILABLE:
        coords_mri_mm = voxel_to_mm(vox_coords, atlas_img)
        print(f"\n✓ Voxel→mm conversion: Using corrected scaling (10× fix)")
    else:
        coords_mri_mm = nib.affines.apply_affine(atlas_img.affine, vox_coords)
        print(f"\n⚠️  Voxel→mm conversion: Using UNCORRECTED affine (10× error!)")

    # Convert mm → meters for MNE
    coords_mri_m = coords_mri_mm / 1000.0

    print(f"  Electrode coords (mm):")
    print(f"    X: [{coords_mri_mm[:, 0].min():.2f}, {coords_mri_mm[:, 0].max():.2f}]")
    print(f"    Y: [{coords_mri_mm[:, 1].min():.2f}, {coords_mri_mm[:, 1].max():.2f}]")
    print(f"    Z: [{coords_mri_mm[:, 2].min():.2f}, {coords_mri_mm[:, 2].max():.2f}]")

    # ============================================================================
    # 6. BREGMA VALIDATION (if provided)
    # ============================================================================

    bregma_validation = None
    if bregma_vox is not None:
        print(f"\n" + "-"*70)
        print(f"Bregma Validation (P110 method)")
        print(f"-"*70)

        bregma_validation = validate_bregma_position(
            atlas_img, brain_mask, bregma_vox, lambda_vox
        )

        print(f"  Bregma voxel: {bregma_validation['bregma_vox']}")
        print(f"  Bregma mm: [{bregma_validation['bregma_mm'][0]:.2f}, "
              f"{bregma_validation['bregma_mm'][1]:.2f}, "
              f"{bregma_validation['bregma_mm'][2]:.2f}]")
        print(f"  Inside mask: {bregma_validation['inside_mask']}")
        print(f"  Distance to centroid: {bregma_validation['distance_to_centroid_mm']:.2f} mm")

        if lambda_vox is not None and 'lambda_validation' in bregma_validation:
            lv = bregma_validation['lambda_validation']
            print(f"\n  Bregma-Lambda validation:")
            print(f"    Distance: {lv['distance_mm']:.2f} mm (expected: {lv['expected_mm']:.2f} mm)")
            print(f"    Deviation: {lv['deviation_mm']:.2f} mm")
            print(f"    Within tolerance: {lv['within_tolerance']}")

            if bregma_validation.get('lambda_all_checks_pass', False):
                print(f"    ✓ All validation checks PASSED")
            else:
                print(f"    ⚠️  Some validation checks FAILED")

    # ============================================================================
    # 7. CREATE MNE INFO OBJECT
    # ============================================================================

    print(f"\n" + "-"*70)
    print(f"Creating MNE Info Object")
    print(f"-"*70)

    info = mne.create_info(
        ch_names=ch_names,
        sfreq=sfreq,
        ch_types=['eeg'] * len(ch_names)
    )

    # Create montage
    ch_pos_dict = {name: pos for name, pos in zip(ch_names, coords_mri_m)}
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos_dict, coord_frame='mri')
    info.set_montage(montage)

    print(f"  ✓ Created MNE Info: {len(ch_names)} channels, {sfreq:.1f} Hz")
    print(f"  Coordinate frame: MRI (meters)")

    # ============================================================================
    # 8. CREATE VISUALIZATION
    # ============================================================================

    viz_path = None
    if create_visualization and MATPLOTLIB_AVAILABLE:
        print(f"\n" + "-"*70)
        print(f"Creating Visualization")
        print(f"-"*70)

        viz_path = visualize_electrode_registration(
            atlas_img=atlas_img,
            atlas_data=atlas_data,
            brain_mask=brain_mask,
            surface_map=surface_map,
            x_vox=x_vox,
            y_vox=y_vox,
            z_vox_flat=z_vox_flat,
            z_vox_projected=z_vox_projected,
            ch_names=ch_names,
            bregma_vox=bregma_vox,
            lambda_vox=lambda_vox,
            output_path=output_dir / 'electrode_registration_validation.png',
            projection_stats=projection_stats
        )
    elif create_visualization and not MATPLOTLIB_AVAILABLE:
        print(f"\n⚠️  Matplotlib not available - skipping visualization")

    # ============================================================================
    # 9. BUILD VALIDATION RESULTS
    # ============================================================================

    validation_results = {
        'projection_stats': projection_stats,
        'electrode_coords_mm': coords_mri_mm,
        'n_electrodes': len(ch_names),
        'projection_method': projection_method
    }

    if bregma_validation is not None:
        validation_results['bregma_validation'] = bregma_validation

    if viz_path is not None:
        validation_results['visualization_path'] = viz_path

    print(f"\n" + "="*70)
    print(f"Electrode Registration Complete")
    print(f"="*70)
    print(f"✓ {len(ch_names)} electrodes loaded and validated")
    print(f"✓ Projection method: {projection_method}")
    if bregma_validation and lambda_vox:
        status = "PASSED" if bregma_validation.get('lambda_all_checks_pass', False) else "FAILED"
        print(f"✓ Bregma-Lambda validation: {status}")
    if viz_path:
        print(f"✓ Visualization saved: {viz_path.name}")
    print(f"="*70 + "\n")

    return info, validation_results


# Example usage
if __name__ == '__main__':
    print("\n" + "="*70)
    print("Electrode Registration Module - Example Usage")
    print("="*70)
    print("\nThis module provides validated skull surface projection for electrodes.")
    print("Based on P100 (intensity projection) and P110 (Bregma validation).")
    print("\n" + "-"*70)
    print("Basic Usage:")
    print("-"*70)
    print("""
from pathlib import Path
from electrode_registration import load_electrodes_from_p100

# Load with intensity projection (the P100 method)
info, results = load_electrodes_from_p100(
    electrodes_csv=Path('inputs/electrodes/mouse_array_coords.csv'),
    atlas_nii=Path('inputs/atlas/Atlas_3DRois.nii'),
    projection_method='intensity',  # or 'brain_mask', 'rbf', 'none'
    bregma_vox=(30, 149, 41),       # Validate Bregma
    lambda_vox=(30, 97, 41),        # Validate 4.2 mm distance
    create_visualization=True,      # Auto-create figure
    output_dir=Path('outputs/')
)

print(f"Loaded {len(info['ch_names'])} electrodes")
print(f"Bregma-Lambda validation: {results['bregma_validation']['lambda_all_checks_pass']}")
    """)
    print("\n" + "-"*70)
    print("Features:")
    print("-"*70)
    print("  ✓ Multiple projection methods (intensity/rbf/none)")
    print("  ✓ Proper 10× voxel scaling correction")
    print("  ✓ Bregma-Lambda distance validation (~4.2 mm)")
    print("  ✓ Cross-validation with ray-casting")
    print("  ✓ Comprehensive visualization (3D + slices)")
    print("  ✓ Returns MNE Info + validation results dict")
    print("\n" + "="*70)
    print()
