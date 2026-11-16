"""Electrode projection onto the brain mask, and the guard on the intensity method.

On the pilot mouse's in-vivo T2 the intensity method put electrodes a median
2.1 mm above their measured positions: implant, gel and scalp are bright, bone
is dark, so the threshold finds the outside of everything. Nothing reported it.
"""
from __future__ import annotations

import contextlib
import io

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from source_localization.utils.electrode_registration import load_electrodes_from_p100

VOX = 0.2  # mm, true units (no 10x header)


def _scene(tmp_path, implant=True):
    """Brain block (z < 20), dark skull (z 20-21), and a bright cap above (z 22-34)."""
    shape = (40, 40, 40)
    t2 = np.zeros(shape, np.float32)
    mask = np.zeros(shape, np.uint8)
    t2[5:35, 5:35, 5:20] = 3.0
    mask[5:35, 5:35, 5:20] = 1
    t2[5:35, 5:35, 20:22] = 0.05
    if implant:
        t2[5:35, 5:35, 22:35] = 2.0
    aff = np.diag([VOX, VOX, VOX, 1.0])
    t2_p, mask_p = tmp_path / "t2.nii.gz", tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(t2, aff), t2_p)
    nib.save(nib.Nifti1Image(mask, aff), mask_p)
    csv = tmp_path / "el.csv"
    pd.DataFrame({"Label": ["E1", "E2", "E3", "E4"],
                  "X-MRI": [15.0, 25.0, 15.0, 25.0], "Y-MRI": [15.0, 15.0, 25.0, 25.0],
                  "Z-MRI": [30.0] * 4}).to_csv(csv, index=False)
    return t2_p, mask_p, csv


def _load(t2_p, mask_p, csv, method, offset=0.0, out=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_electrodes_from_p100(
            electrodes_csv=csv, atlas_nii=t2_p, projection_method=method,
            skull_offset_mm=offset, create_visualization=False, output_dir=out,
            brain_mask_nii=mask_p)


def test_intensity_refuses_a_surface_far_above_the_brain(tmp_path):
    t2_p, mask_p, csv = _scene(tmp_path)
    with pytest.raises(ValueError, match="above the brain mask"):
        _load(t2_p, mask_p, csv, "intensity", out=tmp_path)


def test_brain_mask_method_places_electrodes_at_mask_top_plus_offset(tmp_path):
    t2_p, mask_p, csv = _scene(tmp_path)
    _, res = _load(t2_p, mask_p, csv, "brain_mask", offset=0.4, out=tmp_path)
    z_mm = np.asarray(res["electrode_coords_mm"])[:, 2]
    # Top brain voxel index 19 -> 19 * 0.2 = 3.8 mm; + 0.4 mm offset.
    assert np.allclose(z_mm, 19 * VOX + 0.4, atol=1e-6)
    assert res["projection_stats"]["method"] == "brain_mask"


def test_brain_mask_method_refuses_a_mask_on_another_grid(tmp_path):
    t2_p, _, csv = _scene(tmp_path)
    other = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.uint8), np.diag([VOX] * 3 + [1.0])), other)
    with pytest.raises(ValueError, match="not on the brain_volume grid"):
        _load(t2_p, other, csv, "brain_mask", out=tmp_path)


def test_intensity_without_implant_passes_the_guard(tmp_path):
    t2_p, mask_p, csv = _scene(tmp_path, implant=False)
    _, res = _load(t2_p, mask_p, csv, "intensity", out=tmp_path)
    assert res["projection_stats"]["surface_above_brain_mask_mm"]["max"] <= 1.5


def test_packaged_template_passes_the_guard(tmp_path):
    """Presets keep 'intensity': the template's surface is the scalp, under 1.5 mm up."""
    from source_localization.config import Config
    from source_localization.steps import electrode_registration as step

    cfg = Config.from_preset("roi_based_ellipsoid")
    cfg['outputs']['dir'] = str(tmp_path)
    cfg['electrode']['create_visualization'] = False
    for sub in ('data', 'figures'):
        (tmp_path / sub).mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        out = step.run(cfg, {})
    stats = out['electrode_results']['projection_stats']['surface_above_brain_mask_mm']
    assert stats['n_checked'] == 30
    assert 0.2 <= stats['median'] <= 1.0 and stats['max'] <= 1.5
