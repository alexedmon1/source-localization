"""Shell-based source space implementation.

Creates sources on concentric shells that match the BEM geometry (spherical or
ellipsoidal). This approach addresses the ill-conditioning problem of Cartesian
volumetric grids by:

1. Placing sources at explicit depth levels (shells)
2. Ensuring uniform electrode distance within each shell
3. Reducing redundancy between sources (different shells = different depths)
4. Allowing adaptive density (more sources near surface where resolution is better)

**Created:** 2026-01-28
**Last Updated:** 2026-01-28
"""

import mne
import numpy as np



#: Monte Carlo pool density for shells. Until 0.9.2 the code defaults were 12 shells x 400 points
#: while the guide, CLAUDE.md and the measured FORGE runs used 24 x 1200.
POOL_N_SHELLS = 24
POOL_POINTS_PER_SHELL = 1200

def create_source_space(config, previous_outputs):
    """
    Create shell-based source space with concentric shells matching BEM geometry.

    For sphere BEM: Creates concentric spherical shells
    For ellipsoid BEM: Creates concentric ellipsoidal shells

    Parameters
    ----------
    config : Config
        Pipeline configuration with source_space.shell_based section
    previous_outputs : dict
        Previous pipeline outputs containing 'bem_params'

    Returns
    -------
    src : mne.SourceSpaces
        Shell-based source space
    source_coords_mm : ndarray, shape (n_sources, 3)
        Source coordinates in mm
    n_sources : int
        Number of sources
    """
    # Get BEM parameters and configuration
    bem_params = previous_outputs['bem_params']
    bem_type = config['pipeline']['bem_type']

    # Get shell configuration (support both 'shell' and 'shell_based' for compatibility)
    shell_config = config['source_space'].get('shell', config['source_space'].get('shell_based', {}))
    n_shells = shell_config.get('n_shells', 3)

    # Under Monte Carlo sampling this source space is the *pool* that draws are
    # taken from, not the deployed grid, so it is built dense: more shells, more
    # points per shell. The deployed density is a property of each draw
    # (monte_carlo.n_sources).
    from .pool import is_pool_sampling, pool_config
    _mc = pool_config(config)
    _is_mc = is_pool_sampling(config)
    if _is_mc:
        n_shells = int(_mc.get('pool_n_shells', POOL_N_SHELLS))
    shell_scales = shell_config.get('shell_scales', None)
    min_points = shell_config.get('min_points_per_shell', 20)
    max_points = shell_config.get('max_points_per_shell', 100)
    if _is_mc:
        max_points = int(_mc.get('pool_points_per_shell', POOL_POINTS_PER_SHELL))
        # `pool_n_shells` was silently ignored whenever the config supplied an
        # explicit `shell_scales` list -- which every shell preset does. The
        # auto-compute below only fires when shell_scales is None, so the pool
        # was always the deployed 4 surfaces made denser, never more numerous,
        # and could not sample the radial dimension at all. It still printed
        # "Number of shells: 24" while building 4.
        #
        # Under Monte Carlo the pool is resampled radially across the span the
        # deployed scales cover, so `pool_n_shells` means what it says. The
        # deployed (non-MC) path is untouched: it keeps its own scales exactly.
        if shell_scales is not None and n_shells != len(shell_scales):
            lo, hi = float(min(shell_scales)), float(max(shell_scales))
            shell_scales = np.linspace(lo, hi, n_shells).tolist()
            print(f'    Monte Carlo pool: resampled {n_shells} shells across '
                  f'the deployed span {lo:.2f}-{hi:.2f}')
        print(f'    Monte Carlo pool: {n_shells} shells x {max_points} points')
    scale_by_area = shell_config.get('scale_by_area', True)
    distribution = shell_config.get('distribution', 'fibonacci')  # 'fibonacci' or 'latlon'

    print(f"  Creating shell-based source space:")
    print(f"    BEM type: {bem_type}")
    print(f"    Number of shells: {n_shells}")
    print(f"    Distribution: {distribution}")

    # Auto-compute shell scales if not provided (uniform spacing from 0.4 to 0.8)
    # Outer scale 0.8 matches surface inset_factor for consistent electrode distance
    if shell_scales is None:
        shell_scales = np.linspace(0.4, 0.8, n_shells).tolist()

    print(f"    Shell scales: {[f'{s:.2f}' for s in shell_scales]}")

    # Compute points per shell
    if scale_by_area:
        # Surface area scales with scale^2, allocate points proportionally
        max_scale_sq = max(shell_scales) ** 2
        points_per_shell = [
            int(min_points + (max_points - min_points) * (s ** 2 / max_scale_sq))
            for s in shell_scales
        ]
        print(f"    Points per shell (area-scaled): {points_per_shell}")
    else:
        # One count per shell actually built. Before 0.9.8 this used n_shells, and zip() below
        # silently dropped every scale past it when shell_scales was the longer list.
        points_per_shell = [max_points] * len(shell_scales)
        print(f"    Points per shell (uniform): {points_per_shell}")

    # Generate sources for each shell
    all_vertices = []
    all_normals = []

    # Offset angle for odd shells to prevent radial alignment
    # For fibonacci: rotate 30° around Z-axis
    # For latlon: offset longitude by 30°
    odd_shell_offset = np.pi / 6.0  # 30 degrees

    for shell_idx, (scale, n_pts) in enumerate(zip(shell_scales, points_per_shell)):
        # Generate unit sphere points using selected distribution method
        if distribution == 'latlon':
            # Latitude-longitude grid (onion pattern)
            phi_offset = odd_shell_offset if (shell_idx % 2 == 1) else 0.0
            unit_pts = latlon_sphere(n_pts, phi_offset=phi_offset)
        else:
            # Fibonacci spiral (default)
            unit_pts = fibonacci_sphere(n_pts)

            # For odd shells, rotate points around Z-axis to break radial alignment
            if shell_idx % 2 == 1:
                cos_r = np.cos(odd_shell_offset)
                sin_r = np.sin(odd_shell_offset)
                x_rot = unit_pts[:, 0] * cos_r - unit_pts[:, 2] * sin_r
                z_rot = unit_pts[:, 0] * sin_r + unit_pts[:, 2] * cos_r
                unit_pts = np.column_stack([x_rot, unit_pts[:, 1], z_rot])

        if bem_type == 'sphere':
            vertices_mm, normals = _sphere_shell(unit_pts, scale, bem_params)
        elif bem_type == 'ellipsoid':
            vertices_mm, normals = _ellipsoid_shell(unit_pts, scale, bem_params)
        else:
            raise ValueError(f"Unknown BEM type: {bem_type}")

        all_vertices.append(vertices_mm)
        all_normals.append(normals)

        offset_str = " (offset 30°)" if (shell_idx % 2 == 1) else ""
        print(f"    Shell {shell_idx + 1}: scale={scale:.2f}, "
              f"{len(vertices_mm)} sources{offset_str}")

    # Combine all shells
    vertices_mm = np.vstack(all_vertices)
    normals = np.vstack(all_normals)

    n_sources = len(vertices_mm)
    print(f"    Total sources: {n_sources}")

    # Optional: Filter to dorsal hemisphere only (Z > center)
    filter_dorsal = shell_config.get('filter_dorsal', False)

    if filter_dorsal:
        center_mm = np.array(bem_params['center_mm'])
        center_z = center_mm[2]
        dorsal_mask = vertices_mm[:, 2] > center_z

        n_before = len(vertices_mm)
        vertices_mm = vertices_mm[dorsal_mask]
        normals = normals[dorsal_mask]
        n_sources = len(vertices_mm)

        print(f"    Dorsal filtering (Z > {center_z:.3f} mm):")
        print(f"      Before: {n_before} sources")
        print(f"      After: {n_sources} sources ({100 * n_sources / n_before:.1f}%)")

    # Optional: Filter sources outside brain volume (using brain mask, not ROI labels)
    filter_exterior = shell_config.get('filter_exterior', True)  # Default True

    if filter_exterior:
        # Any failure here raises. Until the 2026-11-18 audit the whole filter sat in a
        # try/except that printed a warning and went on with every source, the rim and
        # outside-the-brain ones included.
        from pathlib import Path
        import nibabel as nib

        # Brain mask for SOURCE PLACEMENT. Deliberately not the mask the BEM
        # is fitted to: the shipped mask carries a ~0.4 mm non-brain surface
        # rim, and this shell space put 14.4% of its sources inside it. See
        # utils.atlas.resolve_source_brain_mask.
        from ..utils.atlas import resolve_source_brain_mask
        brain_mask_path = resolve_source_brain_mask(config)
        print(f"    Source-placement brain mask: {brain_mask_path.name}")

        brain_img = nib.load(brain_mask_path)
        brain_data = brain_img.get_fdata()

        # Detects the file's convention. Scaling by 0.1 by hand (before 0.9.8) was right
        # only for an inflated header; a true-unit mask lost every source.
        from ..utils.atlas import get_true_affine
        affine = get_true_affine(brain_img)

        # Inverse affine to convert mm to voxels
        inv_affine = np.linalg.inv(affine)

        # Map sources to voxels
        voxel_coords = nib.affines.apply_affine(inv_affine, vertices_mm)
        voxel_coords_int = np.round(voxel_coords).astype(int)

        # Check which sources are inside the brain mask
        n_before = len(vertices_mm)
        inside_brain_mask = np.zeros(n_before, dtype=bool)

        for i, vox in enumerate(voxel_coords_int):
            # Check if voxel is within bounds and inside brain
            if (0 <= vox[0] < brain_data.shape[0] and
                0 <= vox[1] < brain_data.shape[1] and
                0 <= vox[2] < brain_data.shape[2]):
                if brain_data[vox[0], vox[1], vox[2]] > 0:
                    inside_brain_mask[i] = True

        # Filter to keep only sources inside brain
        vertices_mm = vertices_mm[inside_brain_mask]
        normals = normals[inside_brain_mask]
        n_sources = len(vertices_mm)

        n_exterior = n_before - n_sources
        if n_exterior > 0:
            print(f"    Brain mask filtering:")
            print(f"      Before: {n_before} sources")
            print(f"      After: {n_sources} sources (removed {n_exterior} outside brain)")
        if n_sources == 0:
            raise ValueError(f"No shell source lies inside the source-placement mask {brain_mask_path}: "
                             "check that it is on the same grid and in the same units as the brain volume.")

    # Convert to meters for MNE
    vertices_m = vertices_mm / 1000.0

    # Create MNE-compatible source space dictionary
    # Use 'vol' type since these are volumetric sources (not on a cortical surface)
    src_dict = {
        'rr': np.array(vertices_m, dtype=np.float64),  # Source positions (meters)
        'nn': np.array(normals, dtype=np.float64),  # Normal vectors (radial)
        'nuse': n_sources,
        'inuse': np.ones(n_sources, dtype=np.int32),
        'vertno': np.arange(n_sources, dtype=np.int32),
        'type': 'vol',  # Volumetric type (not surface)
        'coord_frame': mne.io.constants.FIFF.FIFFV_COORD_MRI,
        'id': 1,  # Source space ID
        'np': n_sources,
        'ntri': 0,  # No triangulation for shell-based
        'tris': np.array([], dtype=np.int32).reshape(0, 3),
        'nearest': None,
        'nearest_dist': None,
        'pinfo': None,
        'patch_inds': None,
        'dist': None,
        'dist_limit': None,
        'interpolator': None,
        # Required for MNE repr (volumetric source spaces need shape)
        'shape': (n_sources, 1, 1),  # Dummy shape for shell-based
        'mri_width': n_sources,
        'mri_height': 1,
        'mri_depth': 1,
    }

    # Wrap in MNE SourceSpaces object
    src = mne.SourceSpaces([src_dict])

    print(f"    ✓ Created shell-based source space with {n_sources:,} sources")

    return src, vertices_mm, n_sources


def latlon_sphere(n_points, phi_offset=0.0):
    """
    Generate points on a unit sphere using latitude-longitude grid.

    Creates an "onion layer" pattern with regular spacing in latitude and longitude.
    Points are placed at regular latitude intervals, with longitude points scaled
    by cos(latitude) to maintain roughly uniform spacing.

    Parameters
    ----------
    n_points : int
        Number of points to generate (exactly, since 0.9.11)
    phi_offset : float
        Angular offset in radians for longitude. Used to offset alternating
        shells so sources don't align radially.

    Returns
    -------
    points : ndarray, shape (n_points, 3)
        Points on the unit sphere
    """
    if n_points <= 0:
        return np.array([]).reshape(0, 3)

    if n_points == 1:
        return np.array([[0, 0, 1]])

    # Latitude bands about as far apart as points along the equator (spacing pi / n_lat both
    # ways) need n_lat ~ sqrt(pi * n / 4); the n points are then shared out over the bands in
    # proportion to cos(latitude), largest remainder first, so exactly n_points come back.
    # Until 0.9.11 n_lat = sqrt(2n / pi) with int(2 n_lat cos) per band, which gave 60-76% of
    # the requested points (8 / pi^2 of them before rounding down).
    n_lat = min(n_points, max(3, int(round(np.sqrt(np.pi * n_points / 4)))))
    lats = np.pi * (np.arange(n_lat) + 0.5) / n_lat - np.pi / 2   # band centres, poles avoided
    weights = np.cos(lats)
    share = weights / weights.sum() * (n_points - n_lat)         # every band gets at least one
    counts = 1 + np.floor(share).astype(int)
    rest = n_points - counts.sum()
    if rest > 0:
        counts[np.argsort(-(share - np.floor(share)), kind="stable")[:rest]] += 1

    points = []
    for lat, n_lon in zip(lats, counts):
        lon = 2 * np.pi * np.arange(n_lon) / n_lon + phi_offset
        points.append(np.column_stack([np.cos(lat) * np.cos(lon),
                                       np.full(n_lon, np.sin(lat)),   # Y is "up" in our convention
                                       np.cos(lat) * np.sin(lon)]))
    return np.concatenate(points)


def fibonacci_sphere(n_points, theta_offset=0.0):
    """
    Generate n_points approximately uniformly distributed on a unit sphere.

    Uses the Fibonacci spiral (golden angle) method, which produces a near-uniform
    distribution for any number of points.

    Parameters
    ----------
    n_points : int
        Number of points to generate
    theta_offset : float
        Angular offset in radians to rotate the spiral pattern. Used to offset
        alternating shells so that sources don't align radially.

    Returns
    -------
    points : ndarray, shape (n_points, 3)
        Points on the unit sphere

    References
    ----------
    Gonzalez (2010) "Measurement of Areas on a Sphere Using Fibonacci and
    Latitude-Longitude Lattices"
    """
    if n_points <= 0:
        return np.array([]).reshape(0, 3)

    if n_points == 1:
        return np.array([[0, 0, 1]])

    indices = np.arange(n_points)
    phi = np.pi * (3.0 - np.sqrt(5.0))  # Golden angle in radians (~2.4)

    # y goes from 1 to -1 (top to bottom of sphere)
    y = 1.0 - (indices / (n_points - 1)) * 2.0

    # Radius at each y level (distance from y-axis)
    radius = np.sqrt(1.0 - y ** 2)

    # Theta angle for each point (golden angle spiral) + offset
    theta = phi * indices + theta_offset

    # Convert to Cartesian coordinates
    x = np.cos(theta) * radius
    z = np.sin(theta) * radius

    return np.column_stack([x, y, z])


def _sphere_shell(unit_pts, scale, bem_params):
    """
    Transform unit sphere points to a spherical shell.

    Parameters
    ----------
    unit_pts : ndarray, shape (n_points, 3)
        Points on unit sphere
    scale : float
        Scale factor (0, 1] relative to brain radius
    bem_params : dict
        BEM parameters with 'center_mm' and 'brain_radius_mm'

    Returns
    -------
    vertices_mm : ndarray, shape (n_points, 3)
        Source positions in mm
    normals : ndarray, shape (n_points, 3)
        Normal vectors (pointing radially outward)
    """
    center_mm = np.array(bem_params['center_mm'])
    brain_radius_mm = bem_params['brain_radius_mm']

    # Scale to shell radius
    shell_radius_mm = brain_radius_mm * scale

    # Transform: scale by radius and translate to center
    vertices_mm = unit_pts * shell_radius_mm + center_mm

    # Normals are radial (same as unit sphere points)
    normals = unit_pts.copy()

    return vertices_mm, normals


def _ellipsoid_shell(unit_pts, scale, bem_params):
    """
    Transform unit sphere points to an ellipsoidal shell.

    Parameters
    ----------
    unit_pts : ndarray, shape (n_points, 3)
        Points on unit sphere
    scale : float
        Scale factor (0, 1] relative to ellipsoid semi-axes
    bem_params : dict
        BEM parameters with 'center_mm', 'semi_axes_mm', 'rotation_matrix'

    Returns
    -------
    vertices_mm : ndarray, shape (n_points, 3)
        Source positions in mm
    normals : ndarray, shape (n_points, 3)
        Normal vectors (perpendicular to ellipsoid surface)
    """
    center_mm = np.array(bem_params['center_mm'])
    semi_axes_mm = np.array(bem_params['semi_axes_mm'])
    rotation = np.array(bem_params['rotation_matrix'])

    # Scale semi-axes for this shell
    shell_semi_axes = semi_axes_mm * scale

    # Transform unit sphere to ellipsoid:
    # 1. Scale by semi-axes
    vertices_scaled = unit_pts * shell_semi_axes[np.newaxis, :]

    # 2. Rotate according to principal axes
    vertices_rotated = vertices_scaled @ rotation.T

    # 3. Translate to ellipsoid center
    vertices_mm = vertices_rotated + center_mm[np.newaxis, :]

    # Compute normals for ellipsoid surface
    # Normal at point on ellipsoid is gradient of F(x,y,z) = (x/a)^2 + (y/b)^2 + (z/c)^2 - 1
    # In local (unrotated) coordinates: n = [2x/a^2, 2y/b^2, 2z/c^2]
    # Simplified: n_local = point_local / semi_axes^2
    normals_local = unit_pts * shell_semi_axes[np.newaxis, :] / (shell_semi_axes[np.newaxis, :] ** 2)
    # Simplifies to: normals_local = unit_pts / shell_semi_axes

    # Normalize to unit length
    normals_local = normals_local / np.linalg.norm(normals_local, axis=1, keepdims=True)

    # Rotate normals to world coordinates
    normals = normals_local @ rotation.T

    return vertices_mm, normals
