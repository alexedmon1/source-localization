"""Non-default electrode and ROI options, checked for what they mean (options inventory 01 and 05).

Before 0.9.7 no test ran ``electrode.projection_method: rbf`` or ``none``, set ``skull_offset_mm``
for ``intensity`` or ``rbf``, touched ``bregma_vox`` / ``lambda_vox``, changed
``max_surface_above_brain_mask_mm`` or ``forward.interpolation_residual_max``, executed
``roi.use_proximity``, or asserted the Monte Carlo refusal of ``skip_roi_extraction``. Here:

* **projection_method: none** puts each electrode at the CSV's voxel, through the brain volume's
  true affine, and nothing else.
* **projection_method: rbf** fits the intensity surface, so on the packaged template it lands
  within half a z-voxel (0.1 mm) of where ``intensity`` puts it (measured: median 0.0015 mm,
  max 0.086 mm over the 30 electrodes).
* **skull_offset_mm** raises every electrode by exactly the offset under intensity, brain_mask
  and rbf, leaves X and Y alone, and is ignored by ``none``.
* **bregma_vox / lambda_vox** are reporting-only: positions are bit-identical with or without
  them, a CSV/config bregma disagreement is reported with its voxel offset, and a bregma-lambda
  distance outside 4.2 +/- 0.3 mm is flagged without raising.
* **use_proximity** puts a source in every parcel that has a labelled voxel within the radius,
  checked by brute force against the label volume read through ``get_true_affine``.
* **monte_carlo / parcel_subspace with skip_roi_extraction** raise before any step runs.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from source_localization import Pipeline
from source_localization.config import Config
from source_localization.steps import eeg_data, roi_extraction
from source_localization.steps import electrode_registration as step1
from source_localization.utils import interpolated_channels as ic
from source_localization.utils.atlas import get_true_affine, get_true_voxel_sizes
from source_localization.utils.electrode_registration import load_electrodes_from_p100

PKG = Path(__import__("source_localization").__file__).parent
VOX = 0.2  # mm, synthetic scene


# ------------------------------------------------------------------ helpers: electrodes
def _quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def _step1(tmp_path, **electrode):
    """Step 1 on the packaged template and montage (roi_based_ellipsoid's inputs)."""
    cfg = Config.from_preset("roi_based_ellipsoid")
    cfg["outputs"]["dir"] = str(tmp_path)
    cfg["outputs"]["save_intermediate"] = False
    cfg["electrode"]["create_visualization"] = False
    cfg["electrode"].update(electrode)
    return _quiet(step1.run, cfg, {})


def _scene(tmp_path):
    """Brain block (z 5-19) under a dark skull, no implant: every method finds a surface."""
    shape = (40, 40, 40)
    t2 = np.zeros(shape, np.float32)
    mask = np.zeros(shape, np.uint8)
    t2[5:35, 5:35, 5:20] = 3.0
    mask[5:35, 5:35, 5:20] = 1
    t2[5:35, 5:35, 20:22] = 0.05
    aff = np.diag([VOX, VOX, VOX, 1.0])
    t2_p, mask_p = tmp_path / "t2.nii.gz", tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(t2, aff), t2_p)
    nib.save(nib.Nifti1Image(mask, aff), mask_p)
    csv = tmp_path / "el.csv"
    pd.DataFrame({"Label": ["E1", "E2", "E3", "E4"],
                  "X-MRI": [12.0, 25.0, 15.0, 28.0], "Y-MRI": [15.0, 11.0, 26.0, 25.0],
                  "Z-MRI": [30.0] * 4}).to_csv(csv, index=False)
    return t2_p, mask_p, csv


def _coords(tmp_path, method, offset):
    tmp_path.mkdir(parents=True, exist_ok=True)
    t2_p, mask_p, csv = _scene(tmp_path)
    (_, res), _ = _quiet(load_electrodes_from_p100, electrodes_csv=csv, atlas_nii=t2_p,
                         projection_method=method, skull_offset_mm=offset,
                         create_visualization=False, output_dir=tmp_path, brain_mask_nii=mask_p)
    return np.asarray(res["electrode_coords_mm"])


# ------------------------------------------------------------------ projection_method
def test_none_places_electrodes_at_the_csv_voxels_through_the_true_affine(tmp_path):
    (out, _) = _step1(tmp_path, projection_method="none", skull_offset_mm=0.7)
    df = pd.read_csv(PKG / "data/electrodes/mouse_array_coords.csv")
    df = df[df["Label"] != "Bregma"]
    vox = df[["X-MRI", "Y-MRI", "Z-MRI"]].to_numpy(float)
    img = nib.load(PKG / "data/atlas/Atlas_3DRois.nii")      # 10x-inflated header
    want = nib.affines.apply_affine(get_true_affine(img), vox)
    assert out["ch_names"] == df["Label"].tolist()
    np.testing.assert_allclose(out["electrodes_mri"], want, atol=1e-6)   # mm; offset ignored
    # The montage's own positions are the same, in metres.
    pos = np.array([ch["loc"][:3] for ch in out["info"]["chs"]])
    np.testing.assert_allclose(pos * 1000, want, atol=1e-6)


def test_rbf_lands_on_the_intensity_surface_of_the_template(tmp_path):
    (rbf, _) = _step1(tmp_path / "r", projection_method="rbf")
    (inten, _) = _step1(tmp_path / "i", projection_method="intensity")
    np.testing.assert_array_equal(rbf["electrodes_mri"][:, :2], inten["electrodes_mri"][:, :2])
    dz = rbf["electrodes_mri"][:, 2] - inten["electrodes_mri"][:, 2]
    # A smooth fit to the same voxel tops: within half a z-voxel everywhere, unbiased overall.
    half_vox = get_true_voxel_sizes(nib.load(PKG / "data/atlas/Atlas_3DRois.nii"))[2] / 2
    assert np.abs(dz).max() <= half_vox
    assert abs(np.median(dz)) < 0.01
    assert rbf["electrode_results"]["projection_stats"]["method"] == "rbf"


@pytest.mark.xfail(strict=True, reason=(
    "rbf fits the same intensity surface as 'intensity' but skips check_intensity_surface "
    "(utils/electrode_registration.py: the guard is only called in the 'intensity' branch), "
    "so an implant/gel surface 2 mm above the brain is accepted silently"))
def test_rbf_is_guarded_like_intensity(tmp_path):
    t2_p, mask_p, csv = _scene(tmp_path)
    t2 = nib.load(t2_p)
    data = np.asarray(t2.dataobj).copy()
    data[5:35, 5:35, 22:35] = 2.0                            # bright implant above the skull
    nib.save(nib.Nifti1Image(data, t2.affine), t2_p)
    with pytest.raises(ValueError, match="above the brain mask"):
        _quiet(load_electrodes_from_p100, electrodes_csv=csv, atlas_nii=t2_p,
               projection_method="rbf", create_visualization=False, output_dir=tmp_path,
               brain_mask_nii=mask_p)


# ------------------------------------------------------------------ skull_offset_mm
@pytest.mark.parametrize("method", ["intensity", "brain_mask", "rbf"])
@pytest.mark.parametrize("offset", [0.3, -0.25])
def test_skull_offset_moves_every_electrode_up_by_exactly_the_offset(tmp_path, method, offset):
    base = _coords(tmp_path / "a", method, 0.0)
    moved = _coords(tmp_path / "b", method, offset)
    np.testing.assert_array_equal(moved[:, :2], base[:, :2])
    np.testing.assert_allclose(moved[:, 2] - base[:, 2], offset, atol=1e-9)


def test_none_ignores_skull_offset(tmp_path):
    np.testing.assert_array_equal(_coords(tmp_path / "a", "none", 0.0),
                                  _coords(tmp_path / "b", "none", 0.4))


# ------------------------------------------------------------------ bregma_vox / lambda_vox
def test_bregma_and_lambda_do_not_move_electrodes(tmp_path):
    runs = [_step1(tmp_path / str(i), bregma_vox=b, lambda_vox=l)[0]["electrodes_mri"]
            for i, (b, l) in enumerate([(None, None),
                                        ([30, 149, 41], [30, 97, 41]),
                                        ([33, 160, 38], [27, 60, 44])])]
    for r in runs[1:]:
        np.testing.assert_array_equal(r, runs[0])


def test_bregma_mismatch_with_the_csv_is_reported(tmp_path):
    (ok, _) = _step1(tmp_path / "a", bregma_vox=[30, 149, 41])
    assert ok["bregma_convention"]["agrees"] is True
    assert ok["bregma_convention"]["offset_vox"] == [0.0, 0.0, 0.0]

    (bad, log) = _step1(tmp_path / "b", bregma_vox=[31, 151, 41])
    assert bad["bregma_convention"]["agrees"] is False
    assert bad["bregma_convention"]["offset_vox"] == [1.0, 2.0, 0.0]   # config - CSV
    assert "bregma mismatch" in log


def test_bregma_lambda_distance_is_checked_against_4p2_mm(tmp_path):
    img = nib.load(PKG / "data/atlas/Atlas_3DRois.nii")
    A = get_true_affine(img)

    def dist(b, l):
        return float(np.linalg.norm(nib.affines.apply_affine(A, l) - nib.affines.apply_affine(A, b)))

    (good, log) = _step1(tmp_path / "a", bregma_vox=[30, 149, 41], lambda_vox=[30, 97, 41])
    lv = good["electrode_results"]["bregma_validation"]["lambda_validation"]
    assert lv["distance_mm"] == pytest.approx(dist([30, 149, 41], [30, 97, 41]))
    assert abs(lv["distance_mm"] - 4.2) <= 0.3 and lv["within_tolerance"]
    assert good["electrode_results"]["bregma_validation"]["lambda_all_checks_pass"]
    assert "All validation checks PASSED" in log

    # 69 voxels apart: ~5.5 mm. Flagged, not raised.
    (far, log) = _step1(tmp_path / "b", bregma_vox=[30, 149, 41], lambda_vox=[30, 80, 41])
    lv = far["electrode_results"]["bregma_validation"]["lambda_validation"]
    assert lv["distance_mm"] == pytest.approx(dist([30, 149, 41], [30, 80, 41]))
    assert abs(lv["distance_mm"] - 4.2) > 0.3 and not lv["within_tolerance"]
    assert not far["electrode_results"]["bregma_validation"]["lambda_all_checks_pass"]
    assert "Some validation checks FAILED" in log


# ------------------------------------------------------------------ max_surface_above_brain_mask_mm
def test_max_surface_above_brain_mask_is_the_limit_the_step_applies(tmp_path):
    (out, _) = _step1(tmp_path / "a")
    worst = out["electrode_results"]["projection_stats"]["surface_above_brain_mask_mm"]["max"]
    (ok, _) = _step1(tmp_path / "b", max_surface_above_brain_mask_mm=worst + 0.01)
    assert ok["electrode_results"]["projection_stats"]["surface_above_brain_mask_mm"]["limit"] \
        == pytest.approx(worst + 0.01)
    with pytest.raises(ValueError, match="above the brain mask"):
        _step1(tmp_path / "c", max_surface_above_brain_mask_mm=worst - 0.01)


# ------------------------------------------------------------------ interpolation_residual_max
def test_interpolation_residual_max_is_the_drop_threshold(tmp_path, monkeypatch):
    names = [f"E{i + 1}" for i in range(12)]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 4000))
    w = rng.random(11)
    X[2] = (w / w.sum()) @ np.delete(X, 2, axis=0) + 0.02 * rng.normal(size=4000)  # near-interpolated
    monkeypatch.setattr(ic, "read_restored_channels", lambda p: (["E3"], ["E3"]))

    def handle(**fwd):
        ep = mne.EpochsArray(X.reshape(12, 4, -1).transpose(1, 0, 2),
                             mne.create_info(names, 250.0, "eeg"), verbose=False)
        cfg = {"forward": {"average_reference": True, **fwd},
               "outputs": {"dir": str(tmp_path), "save_intermediate": True}}
        (res, _) = _quiet(eeg_data.handle_interpolated_channels, ep, cfg, "x.set")
        return res, ep

    (excluded, rep), _ = handle()
    r = rep["residuals"]["E3"]
    assert 1e-3 < r < 0.1 and excluded == [] and rep["not_confirmed"] == ["E3"]   # default 1e-3
    (excluded, rep), ep = handle(interpolation_residual_max=r * 1.01)
    assert excluded == ["E3"] and "E3" not in ep.ch_names
    assert rep["residual_max"] == pytest.approx(r * 1.01)
    (excluded, _), ep = handle(interpolation_residual_max=r * 0.99)
    assert excluded == [] and "E3" in ep.ch_names


# ------------------------------------------------------------------ roi.use_proximity
SFREQ = 250.0


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    """sphere_surface (Antwerp labels, atlas-based mapping) on random data."""
    root = tmp_path_factory.mktemp("base")
    ch = [f"E{i}" for i in range(1, 31)]
    ep = mne.EpochsArray(np.random.default_rng(0).normal(size=(4, 30, 250)) * 1e-5,
                         mne.create_info(ch, SFREQ, "eeg"), verbose=False)
    mne.export.export_epochs(str(root / "noise.set"), ep, fmt="eeglab", overwrite=True,
                             verbose=False)
    p = Pipeline.from_preset("sphere_surface")
    _quiet(p.run, eeg_file=str(root / "noise.set"), output_dir=str(root / "out"))
    assert p.step_outputs["forward_solution"].get("roi_assignments") is None
    return p


def _roi_inputs(base_run, rng):
    prev = {}
    for name in ("source_space", "inverse_solution", "forward_solution"):
        prev.update(base_run.step_outputs[name])                        # restricted arrays last
    n = len(prev["source_coords_mm"])
    mag, sig = np.abs(rng.normal(size=(n, 20))), rng.normal(size=(n, 20))
    prev["stc_magnitude"] = mne.VolSourceEstimate(mag, [np.arange(n)], 0, 1 / SFREQ, subject="mouse")
    prev["stc_signed"] = mne.VolSourceEstimate(sig, [np.arange(n)], 0, 1 / SFREQ, subject="mouse")
    prev["stc"] = prev["stc_magnitude"]
    return prev, mag, sig


def _roi_cfg(base_run, out, **roi):
    cfg = base_run.config.to_dict()
    cfg["outputs"]["dir"] = out
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    cfg["roi"] = {**(cfg.get("roi") or {}), **roi}
    return cfg


def _labels(cfg):
    nii = nib.load(PKG / cfg["inputs"]["brain_labels"])
    data = nii.get_fdata()
    names = {int(k): v["name"] for k, v in
             json.loads((PKG / cfg["inputs"]["roi_mapping"]).read_text())["rois"].items()
             if v["name"] not in ("Background", "Exterior")}
    vox = np.argwhere(data > 0)
    ids = data[tuple(vox.T)].astype(int)
    keep = np.isin(ids, list(names))
    A = get_true_affine(nii)                                            # never nii.affine
    return data, A, nib.affines.apply_affine(A, vox[keep]), ids[keep], names


def _within(coords, lab_mm, lab_ids, names, r):
    """Brute force: the parcels with a labelled voxel within r mm of each source."""
    out = []
    for c in coords:
        d2 = ((lab_mm - c) ** 2).sum(axis=1)
        out.append({names[i] for i in np.unique(lab_ids[d2 <= r * r])})
    return out


@pytest.mark.parametrize("radius", [0.5, 2.0])
def test_proximity_assigns_each_source_to_every_parcel_within_the_radius(base_run, tmp_path, radius):
    prev, mag, sig = _roi_inputs(base_run, np.random.default_rng(7))
    cfg = _roi_cfg(base_run, tmp_path, use_proximity=True, proximity_radius_mm=radius)
    (out, _) = _quiet(roi_extraction.run, cfg, prev)
    _, _, lab_mm, lab_ids, names = _labels(cfg)
    want = _within(prev["source_coords_mm"], lab_mm, lab_ids, names, radius)

    got = [set() for _ in want]
    for roi, idx in out["roi_source_mapping"].items():
        for i in idx:
            got[i].add(roi)
    mismatch = [i for i in range(len(want)) if got[i] != want[i]]
    assert not mismatch, f"{len(mismatch)} sources differ, e.g. {mismatch[0]}: " \
                         f"{sorted(got[mismatch[0]])} vs {sorted(want[mismatch[0]])}"
    assert max(len(s) for s in want) > 1                  # the option did spread something
    for roi, idx in out["roi_source_mapping"].items():   # shared sources count in each parcel
        np.testing.assert_allclose(out["roi_stcs_magnitude"][roi], mag[idx].mean(axis=0))
        np.testing.assert_allclose(out["roi_stcs_signed"][roi], sig[idx].mean(axis=0))


def test_small_proximity_radius_reduces_to_the_label_a_source_sits_in(base_run, tmp_path):
    """At half a voxel diagonal, a source's own voxel is always within reach."""
    prev, _, _ = _roi_inputs(base_run, np.random.default_rng(8))
    cfg0 = _roi_cfg(base_run, tmp_path / "n")
    data, A, _, _, names = _labels(cfg0)
    r = 0.5 * float(np.linalg.norm(get_true_voxel_sizes(nib.load(PKG / cfg0["inputs"]["brain_labels"]))))
    (near, _) = _quiet(roi_extraction.run, cfg0, prev)
    (prox, _) = _quiet(roi_extraction.run, _roi_cfg(base_run, tmp_path / "p", use_proximity=True,
                                                   proximity_radius_mm=r), prev)
    owner = {i: roi for roi, idx in near["roi_source_mapping"].items() for i in idx}
    sets = {}
    for roi, idx in prox["roi_source_mapping"].items():
        for i in idx:
            sets.setdefault(i, set()).add(roi)

    vox = np.rint(nib.affines.apply_affine(np.linalg.inv(A), prev["source_coords_mm"])).astype(int)
    inside = singleton = 0
    for i, v in enumerate(vox):
        if not (np.all(v >= 0) and np.all(v < data.shape)) or int(data[tuple(v)]) not in names:
            continue
        inside += 1
        assert owner[i] in sets.get(i, set())             # the default parcel is always kept
        if len(sets[i]) == 1:
            singleton += 1
    assert inside > 0.2 * len(vox)
    assert singleton > 0.5 * inside                        # and away from borders it is the only one
    # Unlike the default, a source with no labelled voxel within r belongs to no parcel at all.
    dropped = [i for i in range(len(vox)) if i not in sets]
    assert dropped and all(i in owner for i in dropped)


# ------------------------------------------------------------------ skip_roi_extraction
@pytest.mark.parametrize("sampling", ["monte_carlo", "parcel_subspace"])
def test_pool_sampling_with_skip_roi_extraction_raises_before_any_step(tmp_path, monkeypatch, sampling):
    def boom(config, previous):
        raise AssertionError("a step ran before the refusal")
    for _, mod in Pipeline.STEPS:
        monkeypatch.setattr(mod, "run", boom)
    p = Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": sampling})
    with pytest.raises(ValueError, match="skip_roi_extraction leaves it with nothing to produce"):
        _quiet(p.run, eeg_file=str(tmp_path / "never_read.set"), output_dir=str(tmp_path / "o"),
               skip_roi_extraction=True)
    assert p.step_outputs == {}
