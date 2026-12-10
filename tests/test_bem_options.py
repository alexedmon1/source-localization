"""The head-model options no preset uses, checked for what they mean (options inventory, section 02).

Every assertion here is a property the option promises, computed independently of the builder where
possible (from the packaged brain mask read through ``utils/atlas.py``):

* **sphere**: ``radius_percentile`` puts that fraction of the mask inside the brain sphere;
  ``radii_ratios`` sets the outer layers; ``electrode_centered`` puts the centre under the array with
  the top at the brain top; ``brain_radius_mm: auto_ellipsoid`` is the geometric mean of the fitted
  ellipsoid, for ``ellipsoid_method`` pca and any ``ellipsoid_margin``.
* **ellipsoid**: ``ellipsoid_margin`` scales the semi-axes linearly; ``pca`` is the mask's principal
  axes and the surfaces are built in that frame; ``axis_extensions_mm`` is added after the margin;
  skull and scalp move by layer axes = inner axes x (1 + t / mean inner axis); ``scale_factor``
  scales the whole head about the origin.
* **numerical: false** (analytic Berg-Scherg) through the forward step agrees with the numerical sphere.
* **use_cache / force_recreate** through ``bem_model.run``, counting builder calls.

``test_bem_brain_mask.py`` already covers ``validate_bem_cache`` against each geometry key; here the
same is checked through ``run()``, where it decides which model is returned.

Geometry only (no BEM solve) except the analytic/numerical forward pair, which takes ~6 s.
"""
import contextlib
import io
import json
import pickle
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.bem import ellipsoid, sphere
from source_localization.bem.solution import (ANALYTIC_TAG, SOLVER_TAG, TAG_KEY, check_nesting,
                                              mne_order)
from source_localization.steps import (bem_model, electrode_registration, forward_solution,
                                       source_space)
from source_localization.utils.atlas import get_true_affine, resolve_bem_brain_mask


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _config(preset, out=None, head_model=None, **overrides):
    ov = {"outputs.save_intermediate": False, "electrode.create_visualization": False}
    if out is not None:
        ov["outputs.dir"] = str(out)
    return Pipeline.from_preset(preset, head_model=head_model, **{**ov, **overrides}).config


def _sphere(**ov):
    # shell_sphere is centred under the electrodes from 0.9.12; these options act on the brain-centred sphere.
    ov = {"electrode_centered": False, **ov}
    return _quiet(sphere.create_bem, _config("shell_sphere", **{f"bem.sphere.{k}": v for k, v in ov.items()}), {})


def _ellipsoid(head_model=None, **ov):
    return _quiet(ellipsoid.create_bem, _config("shell_ellipsoid", head_model=head_model,
                                                **{f"bem.ellipsoid.{k}": v for k, v in ov.items()}), {})


@pytest.fixture(scope="module")
def mask_mm():
    """Brain-mask voxel centres in mm, read independently of the builders."""
    nii = nib.load(resolve_bem_brain_mask(_config("shell_sphere")))
    vox = np.argwhere(nii.get_fdata() > 0)
    return nib.affines.apply_affine(get_true_affine(nii), vox)


@pytest.fixture(scope="module")
def info():
    return _quiet(electrode_registration.run, _config("sphere_cartesian"), {})["info"]


# ------------------------------------------------------------------ sphere
@pytest.mark.parametrize("pct", [50.0, 80.0, 99.0])
def test_radius_percentile_puts_that_fraction_of_the_mask_inside(mask_mm, pct):
    _, p = _sphere(brain_radius_mm=None, radius_percentile=pct)
    np.testing.assert_allclose(p["center_mm"], mask_mm.mean(axis=0), atol=1e-9)
    inside = (np.linalg.norm(mask_mm - p["center_mm"], axis=1) <= p["brain_radius_mm"]).mean()
    assert inside == pytest.approx(pct / 100, abs=0.002)


def test_radii_ratios_set_the_outer_layers():
    bem, p = _sphere(radii_ratios=[0.8, 0.9, 1.0])
    r = p["brain_radius_mm"]
    np.testing.assert_allclose(p["radii_mm"], [r, r * 0.9 / 0.8, r / 0.8])
    for surf, want in zip(bem["surfs"], p["radii_mm"]):           # the shells are at those radii
        d = np.linalg.norm(surf["rr"] * 1000 - p["center_mm"], axis=1)
        np.testing.assert_allclose(d, want, rtol=1e-4)                # MNE's ico is single precision


@pytest.mark.parametrize("radius", [None, 6.0])
def test_electrode_centred_sphere_sits_under_the_array_with_its_top_at_the_brain_top(mask_mm, info, radius):
    cfg = _config("sphere_cartesian", **{"bem.sphere.brain_radius_mm": radius})
    _, p = _quiet(sphere.create_bem, cfg, {"info": info})
    elec = np.array([ch["loc"][:3] for ch in info["chs"]]) * 1000
    c, r = np.array(p["center_mm"]), p["brain_radius_mm"]
    np.testing.assert_allclose(c[:2], elec.mean(axis=0)[:2], atol=1e-9)
    assert c[2] + r == pytest.approx(mask_mm[:, 2].max(), abs=1e-9)
    ext = np.ptp(mask_mm, axis=0)
    assert r == pytest.approx((ext[0] + ext[1]) / 4 if radius is None else radius, abs=1e-9)
    # The brain-centred sphere (electrode_centered off) sits elsewhere: centroid, not under the array.
    # Asking for electrode_centered without the positions raises since 0.9.11 (it used to fall back to this).
    brain_centred = _config("sphere_cartesian", **{"bem.sphere.brain_radius_mm": radius,
                                                   "bem.sphere.electrode_centered": False})
    _, q = _quiet(sphere.create_bem, brain_centred, {"info": info})
    np.testing.assert_allclose(q["center_mm"], mask_mm.mean(axis=0), atol=1e-9)
    assert abs(q["center_mm"][2] - c[2]) > 1.0


def test_electrode_centred_sphere_accepts_auto_ellipsoid(mask_mm, info):
    cfg = _config("sphere_cartesian", **{"bem.sphere.brain_radius_mm": "auto_ellipsoid"})
    _, p = _quiet(sphere.create_bem, cfg, {"info": info})
    sd = mask_mm.std(axis=0)
    assert p["brain_radius_mm"] == pytest.approx(1.23 * 2 * np.prod(sd) ** (1 / 3), rel=1e-9)


def test_auto_ellipsoid_radius_is_the_geometric_mean_of_the_fit(mask_mm):
    """axis_aligned: margin x 2 x (product of per-axis SDs)^(1/3). pca: the same over the principal
    axes, i.e. margin x 2 x det(cov)^(1/6), which Hadamard's inequality puts below axis_aligned."""
    sd = mask_mm.std(axis=0)
    det = np.linalg.det(np.cov(mask_mm.T, ddof=0))
    got = {}
    for method in ("axis_aligned", "pca"):
        for margin in (1.0, 1.23, 1.5):
            _, p = _sphere(brain_radius_mm="auto_ellipsoid", ellipsoid_method=method, ellipsoid_margin=margin)
            np.testing.assert_allclose(p["center_mm"], mask_mm.mean(axis=0), atol=1e-9)
            got[method, margin] = p["brain_radius_mm"]
        for margin in (1.0, 1.23, 1.5):
            assert got[method, margin] == pytest.approx(margin * got[method, 1.0], rel=1e-12)
    assert got["axis_aligned", 1.0] == pytest.approx(2 * np.prod(sd) ** (1 / 3), rel=1e-9)
    assert got["pca", 1.0] == pytest.approx(2 * det ** (1 / 6), rel=1e-9)
    assert got["pca", 1.0] < got["axis_aligned", 1.0]


# ------------------------------------------------------------------ ellipsoid
def _local(surf, p):
    """Surface vertices in the ellipsoid's own frame, divided by the brain semi-axes."""
    R = np.array(p["rotation_matrix"])
    return (surf["rr"] * 1000 - p["center_mm"]) @ R


def test_ellipsoid_margin_scales_the_semi_axes_linearly(mask_mm):
    sd = mask_mm.std(axis=0)
    for margin in (1.0, 1.23, 1.5):
        bem, p = _ellipsoid(ellipsoid_margin=margin)
        np.testing.assert_allclose(p["center_mm"], mask_mm.mean(axis=0), atol=1e-9)
        np.testing.assert_allclose(p["semi_axes_mm"], margin * 2 * sd, rtol=1e-12)
        # ...and the brain surface is that ellipsoid.
        q = _local(bem["surfs"][0], p) / p["semi_axes_mm"]
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-9)


def test_pca_ellipsoid_is_the_masks_principal_axes(mask_mm):
    bem, p = _ellipsoid(ellipsoid_method="pca", ellipsoid_margin=1.1)
    R, a = np.array(p["rotation_matrix"]), np.array(p["semi_axes_mm"])
    # Real, not complex: the fit uses eigh on the symmetric covariance. With eig, numpy 2.5 returns
    # complex128 whatever the matrix (2.4 returned float64 when every eigenvalue was real), and the whole
    # ellipsoid came out complex -- MNE's surface check died inside _get_solids.
    assert R.dtype.kind == "f" and a.dtype.kind == "f"
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    cov = np.cov(mask_mm.T, ddof=0)
    D = R.T @ cov @ R                                                 # R diagonalises the covariance
    np.testing.assert_allclose(D - np.diag(np.diag(D)), 0, atol=1e-9 * np.abs(D).max())
    np.testing.assert_allclose(a, 1.1 * 2 * np.sqrt(np.diag(D)), rtol=1e-9)
    assert list(a) == sorted(a, reverse=True)
    assert not np.allclose(R, np.eye(3), atol=0.05)                   # the mask really is tilted

    # Every surface is built in that frame: vertices on the ellipsoid, normals = its gradient.
    for k, surf in enumerate(bem["surfs"]):
        loc = _local(surf, p)
        axes = a * (np.linalg.norm(loc / a, axis=1).mean())           # this layer's axes (inflated)
        np.testing.assert_allclose(np.linalg.norm(loc / axes, axis=1), 1.0, atol=1e-9)
        g = (loc / axes ** 2) @ R.T
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        np.testing.assert_allclose(surf["nn"], g, atol=1e-9)
    check_nesting(mne_order(bem["surfs"]))                            # the three still nest


@pytest.fixture(scope="module")
def cartesian_pca():
    out = {}
    for method in ("axis_aligned", "pca"):
        cfg = _config("ellipsoid_cartesian", **{"bem.ellipsoid.ellipsoid_method": method,
                                                "bem.ellipsoid.use_cache": False})
        prev = {}
        for m in (electrode_registration, bem_model, source_space):
            prev.update(_quiet(m.run, cfg, prev))
        inset = (cfg["source_space"].get("volumetric") or {}).get("inset_factor", 0.80)
        p = prev["bem_params"]
        X = np.asarray(prev["source_coords_mm"])
        q = ((X - p["center_mm"]) @ np.array(p["rotation_matrix"])) / p["semi_axes_mm"]
        out[method] = (np.linalg.norm(q, axis=1), inset)
    return out


def test_cartesian_sources_respect_the_inset_on_an_axis_aligned_ellipsoid(cartesian_pca):
    d, inset = cartesian_pca["axis_aligned"]
    assert d.max() <= inset + 1e-9


def test_cartesian_sources_respect_the_inset_on_a_pca_ellipsoid(cartesian_pca):
    d, inset = cartesian_pca["pca"]
    assert d.max() <= inset + 1e-9


def test_axis_extensions_are_added_after_the_margin_and_offset_moves_only_the_centre():
    for margin in (1.0, 1.5):
        _, base = _ellipsoid(ellipsoid_margin=margin)
        _, ext = _ellipsoid(ellipsoid_margin=margin, axis_extensions_mm=[0.2, 1.5, 0.0],
                            center_offset_mm=[0.0, 0.8, -0.3])
        np.testing.assert_allclose(np.subtract(ext["semi_axes_mm"], base["semi_axes_mm"]),
                                   [0.2, 1.5, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.subtract(ext["center_mm"], base["center_mm"]),
                                   [0.0, 0.8, -0.3], atol=1e-12)


@pytest.mark.parametrize("skull, scalp", [(0.5, 0.3), (0.8, 0.6), (0.2, 1.0)])
def test_skull_and_scalp_thickness_move_the_layers_by_the_rule(skull, scalp):
    """layer axes = inner axes x (1 + t / mean inner axis): each layer is the one inside it scaled
    about the centre, its mean semi-axis larger by exactly t."""
    bem, p = _ellipsoid(head_model="scalp", skull_thickness_mm=skull, scalp_thickness_mm=scalp)   # three layers
    a = np.array(p["semi_axes_mm"])
    b, s, h = (_local(surf, p) for surf in bem["surfs"])
    for inner, outer, t in ((b, s, skull), (s, h, scalp)):
        inner_axes = a * np.linalg.norm(inner / a, axis=1).mean()
        f = 1 + t / inner_axes.mean()
        np.testing.assert_allclose(outer, inner * f, atol=1e-9)
        assert (inner_axes * f).mean() - inner_axes.mean() == pytest.approx(t, abs=1e-12)
    assert (p["skull_thickness_mm"], p["scalp_thickness_mm"]) == (skull, scalp)
    np.testing.assert_allclose(_ellipsoid()[1]["semi_axes_mm"], a)   # the brain layer does not move


@pytest.mark.parametrize("bem_type", ["ellipsoid", "sphere"])
def test_scale_factor_scales_the_whole_head_about_the_origin(bem_type):
    build = _ellipsoid if bem_type == "ellipsoid" else _sphere
    bem1, p1 = build()
    bem2, p2 = build(scale_factor=1.4)
    np.testing.assert_allclose(p2["center_mm"], 1.4 * np.array(p1["center_mm"]), rtol=1e-12)
    for s1, s2 in zip(bem1["surfs"], bem2["surfs"]):
        np.testing.assert_allclose(s2["rr"], 1.4 * s1["rr"], rtol=1e-9, atol=1e-15)
    assert p2["scale_factor"] == 1.4


# ------------------------------------------------------------------ analytic sphere through the forward
@pytest.fixture(scope="module")
def sphere_forwards(tmp_path_factory):
    """sphere_cartesian (electrode-centred) forwards with the analytic and the numerical sphere."""
    out = {}
    for numerical in (False, True):
        cfg = _config("sphere_cartesian", tmp_path_factory.mktemp(f"num{numerical}"),
                      **{"bem.sphere.numerical": numerical})
        prev = {}
        for m in (electrode_registration, bem_model, source_space, forward_solution):
            prev.update(_quiet(m.run, cfg, prev))
        out[numerical] = prev
    return out


def test_analytic_sphere_is_the_configured_sphere(sphere_forwards):
    a = sphere_forwards[False]
    bem, p = a["bem"], a["bem_params"]
    assert isinstance(bem, mne.bem.ConductorModel) and bem["is_sphere"]
    assert p["numerical"] is False
    np.testing.assert_allclose(bem["r0"], np.array(p["center_mm"]) / 1000)
    np.testing.assert_allclose([layer["rad"] for layer in bem["layers"]], np.array(p["radii_mm"]) / 1000)
    np.testing.assert_allclose([layer["sigma"] for layer in bem["layers"]], p["conductivities"])
    assert a["fwd"][TAG_KEY] == ANALYTIC_TAG
    assert sphere_forwards[True]["fwd"][TAG_KEY] == SOLVER_TAG
    np.testing.assert_allclose(p["radii_mm"], sphere_forwards[True]["bem_params"]["radii_mm"])


def test_analytic_and_numerical_sphere_leadfields_agree(sphere_forwards):
    """Measured on sphere_cartesian (2026-11-17): analytic/numerical column norm median 1.112
    (range 1.017-1.626), |cos| median 0.995 (min 0.928). The ico-3 numerical sphere is ~0.92 of the
    exact series in magnitude (cca05fc), so ~1.09 is expected; the bounds allow a finer mesh."""
    fa, fn = sphere_forwards[False]["fwd"], sphere_forwards[True]["fwd"]
    assert fa["sol"]["row_names"] == fn["sol"]["row_names"]
    np.testing.assert_allclose(fa["source_rr"], fn["source_rr"])
    Ga, Gn = fa["sol"]["data"], fn["sol"]["data"]
    assert np.isfinite(Ga).all() and Ga.shape == Gn.shape
    na, nn = np.linalg.norm(Ga, axis=0), np.linalg.norm(Gn, axis=0)
    ratio, cos = na / nn, np.abs((Ga * Gn).sum(axis=0)) / (na * nn)
    assert 1.0 < np.median(ratio) < 1.25
    assert ratio.min() > 0.9 and ratio.max() < 2.0
    assert np.median(cos) > 0.99 and cos.min() > 0.9


# ------------------------------------------------------------------ the cache through run()
@pytest.fixture
def counted(monkeypatch):
    """Count builder calls made by bem_model.run."""
    calls = {"ellipsoid": 0, "sphere": 0, "real": {}}
    for name, mod in (("ellipsoid", ellipsoid), ("sphere", sphere)):
        real = calls["real"][name] = mod.create_bem

        def wrapped(config, prev, _real=real, _name=name):
            calls[_name] += 1
            return _real(config, prev)
        monkeypatch.setattr(mod, "create_bem", wrapped)
    return calls


def _run(cfg):
    return _quiet(bem_model.run, cfg, {})


def test_use_cache_loads_the_cache_and_force_recreate_rebuilds(tmp_path, counted):
    cfg = _config("shell_ellipsoid", tmp_path, **{"bem.ellipsoid.use_cache": True,
                                                  "bem.ellipsoid.force_recreate": False})
    model, params = bem_model.get_bem_cache_files(cfg)
    first = _run(cfg)
    assert counted["ellipsoid"] == 1 and model.exists() and params.exists()
    written = json.loads(params.read_text())["creation_date"]

    second = _run(cfg)
    assert counted["ellipsoid"] == 1                                  # loaded, not built
    assert second["bem_params"] == json.loads(json.dumps(first["bem_params"]))
    np.testing.assert_array_equal(second["bem"]["surfs"][0]["rr"], first["bem"]["surfs"][0]["rr"])

    cfg["bem"]["ellipsoid"]["force_recreate"] = True
    _run(cfg)
    assert counted["ellipsoid"] == 2
    assert json.loads(params.read_text())["creation_date"] != written  # and the cache is rewritten


def test_use_cache_false_neither_reads_nor_writes(tmp_path, counted):
    cfg = _config("shell_ellipsoid", tmp_path, **{"bem.ellipsoid.use_cache": False})
    model, params = bem_model.get_bem_cache_files(cfg)
    _run(cfg)
    assert not model.exists() and not params.exists()

    cfg["bem"]["ellipsoid"]["use_cache"] = True                       # write a valid cache
    _run(cfg)
    assert counted["ellipsoid"] == 2 and model.exists()
    stamp = params.stat().st_mtime_ns
    cfg["bem"]["ellipsoid"]["use_cache"] = False
    _run(cfg)
    assert counted["ellipsoid"] == 3 and params.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("bem_type, preset, key, old, new", [
    ("ellipsoid", "shell_ellipsoid", "ellipsoid_margin", 1.23, 1.0),
    ("ellipsoid", "shell_ellipsoid", "skull_thickness_mm", 0.5, 0.9),
    ("sphere", "shell_sphere", "numerical", True, False),
    ("sphere", "shell_sphere", "radius_percentile", 95.0, 80.0),
])
def test_a_changed_setting_is_built_not_served_from_the_cache(tmp_path, counted, bem_type, preset, key, old, new):
    extra = {"bem.sphere.electrode_centered": False} if bem_type == "sphere" else {}   # brain-centred (0.9.12)
    cfg = _config(preset, tmp_path, **{f"bem.{bem_type}.{key}": old, f"bem.{bem_type}.use_cache": True,
                                       f"bem.{bem_type}.force_recreate": False, **extra})
    a = _run(cfg)
    cfg["bem"][bem_type][key] = new
    b = _run(cfg)
    assert counted[bem_type] == 2
    fresh = _quiet(counted["real"][bem_type], cfg, {})[1]           # built directly, uncounted
    assert b["bem_params"] == json.loads(json.dumps(fresh))
    assert b["bem_params"] != a["bem_params"]
    cfg["bem"][bem_type][key] = old                                   # and back: rebuilt again
    _run(cfg)
    assert counted[bem_type] == 3


def test_a_cache_with_stale_surface_ids_is_rebuilt(tmp_path, counted):
    cfg = _config("shell_ellipsoid", tmp_path, **{"bem.ellipsoid.use_cache": True,
                                                  "bem.ellipsoid.force_recreate": False})
    _run(cfg)
    model, _ = bem_model.get_bem_cache_files(cfg)
    stale = pickle.loads(model.read_bytes())
    for surf, sid in zip(stale["surfs"], (4, 3, 1)):                  # pre-7c4ba64 ids
        surf["id"] = sid
    model.write_bytes(pickle.dumps(stale))
    out = _run(cfg)
    assert counted["ellipsoid"] == 2
    assert [s["id"] for s in out["bem"]["surfs"]] == [1, 3, 4]
