"""Non-default options of the three volumetric source spaces (options inventory 03, "untested").

Each option is checked for a property its meaning implies, against the atlas or the BEM read
independently here (label volumes through ``utils.atlas.get_true_affine``), not for running:

* **roi_based**: fixed ``sources_per_roi`` gives that many per ROI; ``random`` puts every source in
  a voxel of its own label and is reproducible under ``seed``; ``pca`` with two sources sits
  symmetric about the ROI's voxel centroid along its first principal axis; ``centroid`` is the
  voxel centroid; ``stratified`` is a k-means fixed point; ``enforce_lr_symmetry`` makes the right
  side the left mirrored about X=0; ``include_categories`` keeps exactly those categories;
  adaptive allocation is monotone in ROI volume.
* **cartesian**: a numeric ``spacing_mm`` gives a lattice of that pitch anchored at voxel 0;
  ``auto`` gives the pitch (V / (n_ch * target))^(1/3), clamped to [1, 3] mm; ``inset_factor``
  bounds the normalised BEM distance; ``use_brain_mask`` / ``apply_bem_constraint`` false give
  supersets of the default; the ``volumetric`` section wins over ``cartesian``.
* **shell**: radii are scales x BEM axes (rotated ellipsoid included); counts follow the
  area-scaling formula; ``distribution`` changes the per-shell layout; ``filter_dorsal`` keeps
  z > centre; ``filter_exterior`` false is a superset whose complement lies outside the mask.

Builders are called directly; the BEM parameters come from the real (cached) BEM step.
"""
import contextlib
import copy
import io
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial import cKDTree

from source_localization import Pipeline
from source_localization.source_space import cartesian_based, roi_based, shell_based
from source_localization.steps import bem_model, electrode_registration
from source_localization.utils.atlas import get_true_affine, resolve_source_brain_mask

PKG = Path(roi_based.__file__).parent.parent


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def _geometry(preset, tmp, atlas=None):
    kw = {"outputs.dir": str(tmp), "outputs.save_intermediate": False}
    p = Pipeline.from_preset(preset, atlas=atlas, **kw) if atlas else Pipeline.from_preset(preset, **kw)
    prev = {}
    prev.update(_quiet(electrode_registration.run, p.config, prev))
    prev.update(_quiet(bem_model.run, p.config, prev))
    return p.config.to_dict(), prev


@pytest.fixture(scope="module")
def ell(tmp_path_factory):
    return _geometry("ellipsoid_cartesian", tmp_path_factory.mktemp("ell"))


@pytest.fixture(scope="module")
def sph(tmp_path_factory):
    return _geometry("sphere_cartesian", tmp_path_factory.mktemp("sph"))


def _mask_contains(path, xyz):
    """Is each mm position in a non-zero voxel of the volume at ``path``?"""
    nii = nib.load(path)
    data = nii.get_fdata()
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(get_true_affine(nii)), xyz)).astype(int)
    ok = np.all((v >= 0) & (v < data.shape), axis=1)
    out = np.zeros(len(xyz), bool)
    out[ok] = data[tuple(v[ok].T)] > 0
    return out


def _as_set(xyz, decimals=6):
    return {tuple(r) for r in np.round(xyz, decimals)}


# ====================================================================== roi_based
@pytest.fixture(scope="module")
def allen32(tmp_path_factory):
    cfg = Pipeline.from_preset("roi_based_ellipsoid", atlas="allen32",
                               **{"outputs.dir": str(tmp_path_factory.mktemp("rb"))}).config.to_dict()
    nii = nib.load(PKG / cfg["inputs"]["brain_labels"])
    mapping = json.loads((PKG / cfg["inputs"]["roi_mapping"]).read_text())
    return cfg, nii.get_fdata().astype(int), get_true_affine(nii), mapping


def _rb(allen32, **rb):
    cfg = copy.deepcopy(allen32[0])
    cfg["source_space"]["roi_based"] = rb
    src, xyz, n = _quiet(roi_based.create_source_space, cfg, {})
    ids = np.asarray(src[0]["roi_assignments"]).astype(int)
    assert len(xyz) == n == len(ids)
    return xyz, ids


def _roi_vox_mm(allen32, roi):
    _, lab, aff, _ = allen32
    return nib.affines.apply_affine(aff, np.argwhere(lab == roi))


def test_roi_fixed_sources_per_roi_gives_that_many_in_every_roi(allen32):
    """adaptive_sources false: every one of the 32 parcels gets exactly sources_per_roi."""
    for k in (2, 3):
        _, ids = _rb(allen32, adaptive_sources=False, sources_per_roi=k, placement_strategy="pca")
        counts = np.bincount(ids, minlength=33)[1:]
        assert (counts == k).all(), counts


def test_roi_fixed_without_count_raises(allen32):
    with pytest.raises(ValueError, match="sources_per_roi"):
        _rb(allen32, adaptive_sources=False)


def test_roi_random_sits_in_own_label_and_is_seeded(allen32):
    """random draws label voxels: every source is a voxel of its own parcel, and the seed fixes it."""
    _, lab, aff, _ = allen32
    a, ids = _rb(allen32, adaptive_sources=False, sources_per_roi=4, placement_strategy="random", seed=5)
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(aff), a)).astype(int)
    assert (lab[tuple(v.T)] == ids).all()
    assert len(_as_set(a)) == len(a)                                     # without replacement
    b, _ = _rb(allen32, adaptive_sources=False, sources_per_roi=4, placement_strategy="random", seed=5)
    c, _ = _rb(allen32, adaptive_sources=False, sources_per_roi=4, placement_strategy="random", seed=6)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("sym", [True, False])
def test_roi_pca_pair_straddles_centroid_along_first_axis(allen32, sym):
    # The raw pca geometry, before containment moves strays (legacy keeps it as placed).
    """pca, two per ROI: the pair's midpoint is the ROI centroid, the pair runs along PC1, and each
    sits 0.8 std(PC1) from it. With symmetry on this holds for the left parcels (the right ones are
    mirrored, tested below); with it off, for every parcel."""
    xyz, ids = _rb(allen32, placement_rule="legacy", adaptive_sources=False, sources_per_roi=2, placement_strategy="pca",
                   enforce_lr_symmetry=sym)
    n_hemi = allen32[3]["n_rois_per_hemisphere"]
    for roi in range(1, 2 * n_hemi + 1):
        if sym and roi > n_hemi:
            continue
        pts = _roi_vox_mm(allen32, roi)
        pair = xyz[ids == roi]
        assert len(pair) == 2
        c = pts.mean(axis=0)
        np.testing.assert_allclose(pair.mean(axis=0), c, atol=1e-4)  # two affines, 4e-5 mm apart
        # PC1 in mm (the module fits PCA in voxel space; the affine is diagonal, so the mm
        # direction is the voxel direction scaled, and the separation is 2 * 0.8 * std there).
        vox = np.argwhere(allen32[1] == roi).astype(float)
        u, s, vt = np.linalg.svd(vox - vox.mean(axis=0), full_matrices=False)
        sd = (vox - vox.mean(axis=0)) @ vt[0]
        step_vox = 0.8 * sd.std() * vt[0]
        step_mm = allen32[2][:3, :3] @ step_vox
        d = pair[1] - pair[0]
        np.testing.assert_allclose(np.abs(d), np.abs(2 * step_mm), atol=1e-4)


@pytest.mark.parametrize("strategy", ["pca", "centroid"])
def test_roi_lr_symmetry_mirrors_left_about_x0(allen32, strategy):
    """enforce_lr_symmetry: equal counts per pair, right positions = left mirrored about X=0."""
    n_hemi = allen32[3]["n_rois_per_hemisphere"]
    xyz, ids = _rb(allen32, adaptive_sources=True, max_total_sources=200, placement_strategy=strategy,
                   enforce_lr_symmetry=True)
    for left in range(1, n_hemi + 1):
        L, R = xyz[ids == left], xyz[ids == left + n_hemi]
        assert len(L) == len(R) > 0
        np.testing.assert_allclose(R, L * [-1, 1, 1], atol=1e-9)

    # Off: each side is placed from its own voxels, so at least one pair is not a mirror.
    xyz, ids = _rb(allen32, adaptive_sources=False, sources_per_roi=1, placement_strategy=strategy,
                   enforce_lr_symmetry=False)
    gaps = [np.abs(xyz[ids == l][0] * [-1, 1, 1] - xyz[ids == l + n_hemi][0]).max()
            for l in range(1, n_hemi + 1)]
    assert max(gaps) > 0.05


def test_roi_centroid_is_the_voxel_centroid(allen32):
    """centroid, symmetry off: one source per ROI at its voxel centroid, whatever sources_per_roi."""
    xyz, ids = _rb(allen32, placement_rule="legacy", adaptive_sources=False, sources_per_roi=3, placement_strategy="centroid",
                   enforce_lr_symmetry=False)
    assert sorted(ids) == list(range(1, 33))
    for p, roi in zip(xyz, ids):
        np.testing.assert_allclose(p, _roi_vox_mm(allen32, roi).mean(axis=0), atol=1e-4)


def test_roi_stratified_is_a_kmeans_fixed_point(allen32):
    """stratified: each ROI's centres are the means of the voxels nearest to them (Lloyd fixed point).
    k-means runs on voxel indices, so "nearest" is measured in voxel units (the voxels are anisotropic,
    0.20 x 0.08 x 0.20 mm, and the fixed point does not hold in mm)."""
    _, lab, aff, _ = allen32
    xyz, ids = _rb(allen32, placement_rule="legacy", adaptive_sources=False, sources_per_roi=3, placement_strategy="stratified")
    for roi in range(1, 33):
        pts = np.argwhere(lab == roi).astype(float)
        cen = nib.affines.apply_affine(np.linalg.inv(aff), xyz[ids == roi])
        assert len(cen) == 3
        nearest = cKDTree(cen).query(pts)[1]
        # sklearn stops once the centres move less than tol=1e-4 x the mean per-axis variance, i.e.
        # by ~1% of the ROI's spread; allow 2% (cells span tens of voxels, the centres many).
        tol = 0.02 * np.sqrt(pts.var(axis=0).mean())
        for j in range(3):
            assert np.linalg.norm(pts[nearest == j].mean(axis=0) - cen[j]) < tol


def test_roi_include_categories_keeps_exactly_those(allen32):
    mapping = allen32[3]
    want = set(mapping["categories"]["cortical"]) | set(mapping["categories"]["thalamic"])
    _, ids = _rb(allen32, adaptive_sources=False, sources_per_roi=1, placement_strategy="centroid",
                 include_categories=["cortical", "thalamic"])
    assert set(ids) == want


def test_roi_adaptive_allocation_is_monotone_in_volume(allen32):
    """adaptive: a larger ROI never gets fewer sources, and every ROI gets at least one."""
    _, lab, _, _ = allen32
    for budget in (60, 200):
        _, ids = _rb(allen32, adaptive_sources=True, max_total_sources=budget, placement_strategy="pca",
                     enforce_lr_symmetry=False)
        counts = np.bincount(ids, minlength=33)[1:]
        vols = np.bincount(lab.ravel(), minlength=33)[1:]
        order = np.argsort(vols, kind="stable")
        assert (counts >= 1).all()
        assert (np.diff(counts[order]) >= 0).all()
        assert counts[order[-1]] >= 3 * counts[order[0]]                # volume, not a flat split
        assert abs(counts.sum() - budget) <= 32 / 2                     # rounding, at most 1/2 each


def test_roi_adaptive_respects_max_total_sources(allen32):
    _, ids = _rb(allen32, adaptive_sources=True, max_total_sources=60, placement_strategy="pca",
                 enforce_lr_symmetry=False)
    assert len(ids) <= 60


def _label_at(allen32, xyz):
    _, lab, aff, _ = allen32
    v = np.rint(nib.affines.apply_affine(np.linalg.inv(aff), xyz)).astype(int)
    return lab[tuple(v.T)], v


@pytest.mark.parametrize("strategy", ["pca", "centroid", "stratified"])
def test_roi_sources_sit_in_their_own_parcel(allen32, strategy):
    """placement_rule contained (0.9.8 default): every source's voxel is its own parcel's, none shared."""
    xyz, ids = _rb(allen32, adaptive_sources=True, max_total_sources=200, placement_strategy=strategy)
    at, v = _label_at(allen32, xyz)
    assert (at == ids).all()
    assert len({(i, *t) for i, t in zip(ids, map(tuple, v))}) == len(ids) or strategy == "centroid"


@pytest.mark.parametrize("budget", [60, 200])
@pytest.mark.parametrize("sym", [True, False])
def test_roi_budget_is_split_exactly(allen32, budget, sym):
    """contained: the budget is met exactly (one short at most, when only an L/R pair could take it)."""
    _, ids = _rb(allen32, adaptive_sources=True, max_total_sources=budget, placement_strategy="pca",
                 enforce_lr_symmetry=sym)
    assert budget - (1 if sym else 0) <= len(ids) <= budget


def test_roi_budget_below_one_per_roi_raises(allen32):
    with pytest.raises(ValueError, match="cannot give each"):
        _rb(allen32, adaptive_sources=True, max_total_sources=20, placement_strategy="pca")


def test_roi_containment_moves_only_the_strays(allen32):
    """With equal counts, contained keeps every legacy source already in its parcel where it was."""
    kw = dict(adaptive_sources=False, sources_per_roi=3, placement_strategy="pca")
    old, ids_old = _rb(allen32, placement_rule="legacy", **kw)
    new, ids_new = _rb(allen32, **kw)
    np.testing.assert_array_equal(ids_old, ids_new)
    at_old, _ = _label_at(allen32, old)
    stay = at_old == ids_old
    pairs_moved = ~stay
    assert pairs_moved.any()                                        # there were strays to move
    # A source in its parcel keeps its place unless its mirror partner had to move.
    same = np.all(np.isclose(old, new, atol=1e-9), axis=1)
    assert same.sum() >= stay.sum() - pairs_moved.sum()
    assert (_label_at(allen32, new)[0] == ids_new).all()


def test_roi_legacy_reproduces_0_9_7(allen32):
    """placement_rule legacy: 0.9.7's overshoot (204 for 200) and its 19 sources in another parcel."""
    xyz, ids = _rb(allen32, adaptive_sources=True, max_total_sources=200, placement_strategy="pca",
                   placement_rule="legacy")
    at, _ = _label_at(allen32, xyz)
    assert len(ids) == 204
    assert int(((at > 0) & (at != ids)).sum()) == 19


def test_roi_placement_rule_is_recorded_and_checked(allen32):
    cfg = Pipeline.from_preset("roi_based_ellipsoid").config.to_dict()
    assert cfg["source_space"]["roi_based"]["placement_rule"] == "contained"
    with pytest.raises(ValueError, match="placement_rule"):
        _rb(allen32, adaptive_sources=True, max_total_sources=200, placement_rule="snap")


# ====================================================================== cartesian
def _cart(geom, section="volumetric", inputs=None, **opts):
    cfg, prev = geom
    cfg = copy.deepcopy(cfg)
    cfg["source_space"].pop("volumetric", None)
    cfg["source_space"].pop("cartesian", None)
    if isinstance(section, dict):
        cfg["source_space"].update(section)
    else:
        cfg["source_space"][section] = opts
    cfg["inputs"].update(inputs or {})
    return _quiet(cartesian_based.create_source_space, cfg, prev)[1]


def _lattice_check(xyz, spacing, cfg):
    """Every point is origin + k * spacing (anchored at voxel 0), and the nearest neighbour is spacing."""
    origin = get_true_affine(nib.load(PKG / cfg["inputs"]["brain_volume"]))[:3, 3]
    k = (xyz - origin) / spacing
    np.testing.assert_allclose(k, np.rint(k), atol=1e-6)
    nn = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    np.testing.assert_allclose(nn, spacing, rtol=1e-9)


@pytest.mark.parametrize("geom_name", ["ell", "sph"])
@pytest.mark.parametrize("spacing", [0.7, 1.0])
def test_cartesian_numeric_spacing_is_the_lattice_pitch(request, geom_name, spacing):
    geom = request.getfixturevalue(geom_name)
    xyz = _cart(geom, spacing_mm=spacing)
    _lattice_check(xyz, spacing, geom[0])
    assert _mask_contains(resolve_source_brain_mask(geom[0]), xyz).all()


def _auto_spacing(target, n_ch=30):
    nii = nib.load(PKG / "data/atlas/Atlas_3DRois_brain.nii.gz")
    vol = (nii.get_fdata() > 0).sum() * abs(np.linalg.det(get_true_affine(nii)[:3, :3]))
    return float(np.clip((vol / (n_ch * target)) ** (1 / 3), 1.0, 3.0))


@pytest.mark.parametrize("target", [3, 7, 12])
def test_cartesian_auto_spacing_and_count(ell, target):
    """auto: pitch = (V / (n_ch * target))^(1/3), V the BEM brain mask's volume (563.7 mm3). On that
    same mask with no BEM inset, the lattice count is V / pitch^3 = n_ch * target up to the lattice's
    boundary error, which at a 1.2-1.8 mm pitch over a 563.7 mm3 volume is a few percent (measured
    0.97-1.01); 10% is the stated tolerance."""
    assert len(ell[1]["info"]["ch_names"]) == 30
    h = _auto_spacing(target)
    xyz = _cart(ell, spacing_mm="auto", target_sources_per_channel=target, apply_bem_constraint=False,
                inputs={"source_brain_mask": str(PKG / "data/atlas/Atlas_3DRois_brain.nii.gz")})
    _lattice_check(xyz, h, ell[0])
    assert abs(len(xyz) / (30 * target) - 1) < 0.10, (len(xyz), 30 * target)


@pytest.mark.parametrize("target,clamped", [(100, 1.0), (0.5, 3.0)])
def test_cartesian_auto_spacing_is_clamped(ell, target, clamped):
    assert _auto_spacing(target) == clamped
    _lattice_check(_cart(ell, spacing_mm="auto", target_sources_per_channel=target), clamped, ell[0])


def test_cartesian_inset_factor_bounds_the_bem_distance(ell, sph):
    c, ax = np.array(ell[1]["bem_params"]["center_mm"]), np.array(ell[1]["bem_params"]["semi_axes_mm"])
    R = np.array(ell[1]["bem_params"]["rotation_matrix"])
    prev = None
    for inset in (0.5, 0.7, 0.9):
        xyz = _cart(ell, spacing_mm=0.7, inset_factor=inset)
        assert (np.linalg.norm(((xyz - c) @ R) / ax, axis=1) <= inset + 1e-12).all()
        if prev is not None:
            assert prev < _as_set(xyz) and len(xyz) > len(prev)
        prev = _as_set(xyz)
    cs, r = np.array(sph[1]["bem_params"]["center_mm"]), sph[1]["bem_params"]["brain_radius_mm"]
    for inset in (0.5, 0.9):
        xyz = _cart(sph, spacing_mm=0.7, inset_factor=inset)
        assert (np.linalg.norm(xyz - cs, axis=1) <= r * inset + 1e-12).all()


@pytest.mark.parametrize("geom_name", ["ell", "sph"])
def test_cartesian_mask_and_bem_switches_give_supersets(request, geom_name):
    geom = request.getfixturevalue(geom_name)
    mask = resolve_source_brain_mask(geom[0])
    default = _cart(geom, spacing_mm=1.0)
    no_mask = _cart(geom, spacing_mm=1.0, use_brain_mask=False)
    no_bem = _cart(geom, spacing_mm=1.0, apply_bem_constraint=False)
    assert _as_set(default) < _as_set(no_mask)
    assert not _mask_contains(mask, no_mask).all()                    # it really left the mask
    assert _as_set(default) < _as_set(no_bem)
    assert _mask_contains(mask, no_bem).all()                          # only the BEM bound was lifted
    # And no_bem is the whole lattice inside the mask.
    vol = nib.load(PKG / geom[0]["inputs"]["brain_volume"])
    aff = get_true_affine(vol)
    axes = [aff[i, 3] + aff[i, i] * np.arange(0, vol.shape[i], 1.0 / aff[i, i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    assert len(no_bem) == _mask_contains(mask, grid).sum()


def test_cartesian_volumetric_section_wins(ell):
    vol, cart = _cart(ell, spacing_mm=1.0), _cart(ell, "cartesian", spacing_mm=0.7)
    _lattice_check(cart, 0.7, ell[0])
    both = _cart(ell, {"volumetric": {"spacing_mm": 1.0}, "cartesian": {"spacing_mm": 0.7}})
    np.testing.assert_array_equal(both, vol)


# ====================================================================== shell
ROTATED = {  # a non-axis-aligned ellipsoid, to exercise the rotation path
    "center_mm": [0.1, -0.5, -0.3],
    "semi_axes_mm": [5.8, 8.1, 4.0],
    "rotation_matrix": (lambda t: [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])(0.3),
}


def _shell(geom, section="shell", bem_params=None, **opts):
    cfg, prev = geom
    cfg = copy.deepcopy(cfg)
    cfg["pipeline"]["bem_type"] = "ellipsoid" if "semi_axes_mm" in (bem_params or prev["bem_params"]) \
        else "sphere"
    if isinstance(section, dict):
        cfg["source_space"].update(section)
    else:
        cfg["source_space"][section] = opts
    prev = {**prev, "bem_params": bem_params or prev["bem_params"]}
    return _quiet(shell_based.create_source_space, cfg, prev)[1]


def _norm_radius(xyz, bp):
    c = np.array(bp["center_mm"])
    if "semi_axes_mm" in bp:
        return np.linalg.norm(((xyz - c) @ np.array(bp["rotation_matrix"])) / bp["semi_axes_mm"], axis=1)
    return np.linalg.norm(xyz - c, axis=1) / bp["brain_radius_mm"]


@pytest.mark.parametrize("which", ["ell", "sph", "rotated"])
def test_shell_radii_and_counts(request, ell, which):
    """shell_scales x BEM axes, with min + (max - min) * s^2 / s_max^2 points per shell (fibonacci)."""
    geom = ell if which in ("ell", "rotated") else request.getfixturevalue("sph")
    bp = ROTATED if which == "rotated" else geom[1]["bem_params"]
    scales, lo, hi = [0.3, 0.6, 0.9], 15, 70
    xyz = _shell(geom, bem_params=bp, shell_scales=scales, n_shells=3, min_points_per_shell=lo,
                 max_points_per_shell=hi, filter_exterior=False)
    r = _norm_radius(xyz, bp)
    want = [int(lo + (hi - lo) * s ** 2 / max(scales) ** 2) for s in scales]
    for s, n in zip(scales, want):
        assert np.isclose(r, s, atol=1e-9).sum() == n
    assert len(xyz) == sum(want)


def test_shell_n_shells_alone_spans_0p4_to_0p8(ell):
    xyz = _shell(ell, n_shells=5, filter_exterior=False)
    got = np.unique(np.round(_norm_radius(xyz, ell[1]["bem_params"]), 9))
    np.testing.assert_allclose(got, np.linspace(0.4, 0.8, 5))


def test_shell_uniform_counts_without_area_scaling(ell):
    xyz = _shell(ell, shell_scales=[0.3, 0.9], n_shells=2, max_points_per_shell=50, scale_by_area=False,
                 filter_exterior=False)
    r = _norm_radius(xyz, ell[1]["bem_params"])
    assert np.isclose(r, 0.3).sum() == np.isclose(r, 0.9).sum() == 50


def test_shell_scales_win_over_n_shells_without_area_scaling(ell):
    xyz = _shell(ell, shell_scales=[0.25, 0.5, 0.75, 0.95], max_points_per_shell=40, scale_by_area=False,
                 filter_exterior=False)
    assert len(np.unique(np.round(_norm_radius(xyz, ell[1]["bem_params"]), 9))) == 4


def test_shell_distribution_latlon_vs_fibonacci(ell):
    """In the shell's unit-sphere frame, latlon points lie on n_lat latitude rings (constant y);
    fibonacci gives each point its own y."""
    bp, n = ell[1]["bem_params"], 80
    c, ax, R = np.array(bp["center_mm"]), np.array(bp["semi_axes_mm"]), np.array(bp["rotation_matrix"])
    for dist in ("latlon", "fibonacci"):
        xyz = _shell(ell, shell_scales=[0.6], n_shells=1, max_points_per_shell=n, scale_by_area=False,
                     filter_exterior=False, distribution=dist)
        unit = ((xyz - c) @ R) / (ax * 0.6)
        np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1.0)
        n_y = len(np.unique(np.round(unit[:, 1], 9)))
        if dist == "latlon":
            assert n_y == max(3, int(round(np.sqrt(np.pi * n / 4))))
            assert len(xyz) == n                                        # exactly n since 0.9.11 (was ~8n/pi^2)
        else:
            assert n_y == len(xyz) == n


@pytest.mark.parametrize("geom_name", ["ell", "sph"])
def test_shell_filter_dorsal_keeps_z_above_centre(request, geom_name):
    geom = request.getfixturevalue(geom_name)
    opts = dict(shell_scales=[0.5, 0.75, 0.95], n_shells=3, filter_exterior=False)
    full, dorsal = _shell(geom, **opts), _shell(geom, filter_dorsal=True, **opts)
    cz = geom[1]["bem_params"]["center_mm"][2]
    assert (dorsal[:, 2] > cz).all()
    np.testing.assert_array_equal(dorsal, full[full[:, 2] > cz])


@pytest.mark.parametrize("geom_name", ["ell", "sph"])
def test_shell_filter_exterior_false_is_the_unfiltered_superset(request, geom_name):
    geom = request.getfixturevalue(geom_name)
    opts = dict(shell_scales=[0.25, 0.5, 0.75, 0.95], n_shells=4)
    kept, every = _shell(geom, **opts), _shell(geom, filter_exterior=False, **opts)
    inside = _mask_contains(resolve_source_brain_mask(geom[0]), every)
    assert 0 < inside.sum() < len(every)
    np.testing.assert_array_equal(kept, every[inside])


def test_shell_based_section_is_an_alias_and_shell_wins(ell):
    a = _shell(ell, n_shells=2, filter_exterior=False)
    b = _shell(ell, "shell_based", n_shells=2, filter_exterior=False)
    np.testing.assert_array_equal(a, b)
    both = _shell(ell, {"shell": {"n_shells": 2, "filter_exterior": False},
                        "shell_based": {"n_shells": 5, "filter_exterior": False}})
    np.testing.assert_array_equal(both, a)


def test_shell_filter_exterior_reads_a_true_unit_mask(ell, tmp_path):
    src = nib.load(resolve_source_brain_mask(ell[0]))
    true_unit = tmp_path / "srcmask_true_units.nii.gz"
    nib.save(nib.Nifti1Image(src.get_fdata().astype(np.uint8), get_true_affine(src)), true_unit)
    assert not nib.load(true_unit).header.get_zooms()[0] > 1                # really the other convention
    opts = dict(shell_scales=[0.5, 0.75, 0.95], n_shells=3)
    default = _shell(ell, **opts)
    cfg = copy.deepcopy(ell[0])
    cfg["inputs"]["source_brain_mask"] = str(true_unit)
    np.testing.assert_array_equal(_shell((cfg, ell[1]), **opts), default)


def test_sphere_cartesian_grid_stops_below_the_dorsal_brain(sph, ell):
    """What study qc's ``source_coverage: dorsal gap`` (study/run_status.py) says of sphere_cartesian: its 0.80
    inset of the electrode-centred sphere, whose top is the brain's top, removes the dorsal brain (measured
    2026-12-09: sources stop at z = 0.66 mm, the mask reaches 2.9 mm), while ellipsoid_cartesian's grid reaches
    2.05 mm and inset 1 closes the gap. If this fails, the coverage flag and its documentation need revisiting."""
    mask = nib.load(resolve_source_brain_mask(sph[0]))
    aff = get_true_affine(mask)
    top = nib.affines.apply_affine(aff, np.argwhere(mask.get_fdata() > 0))[:, 2].max()
    sphere = _quiet(cartesian_based.create_source_space, sph[0], sph[1])[1]          # the preset as shipped
    ellipsoid = _quiet(cartesian_based.create_source_space, ell[0], ell[1])[1]
    assert top - sphere[:, 2].max() > 2.0, (top, sphere[:, 2].max())
    assert top - ellipsoid[:, 2].max() < 1.0, (top, ellipsoid[:, 2].max())
    full = _cart(sph, spacing_mm=sph[0]["source_space"]["volumetric"]["spacing_mm"], inset_factor=1.0)
    assert top - full[:, 2].max() < 1.0, (top, full[:, 2].max())
