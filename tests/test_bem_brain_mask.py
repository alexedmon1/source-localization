"""The head model is fitted to inputs.brain_mask, not always to the packaged mask.

Before 0.9.2 bem/ellipsoid.py and bem/sphere.py loaded
data/atlas/Atlas_3DRois_brain.nii.gz directly, so a run on a subject's own MRI
(pilot-eeg-mri Stage A) got a template-fitted head model. Presets name the
packaged file, so their head models must be unchanged.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from source_localization.config import Config
from source_localization.utils.atlas import (
    DEFAULT_BEM_BRAIN_MASK,
    resolve_bem_brain_mask,
)

PKG = Path(__file__).resolve().parents[1] / "src" / "source_localization"


def _half_mask(tmp_path: Path) -> Path:
    """Packaged mask with the left half (lower x voxels) removed."""
    nii = nib.load(PKG / DEFAULT_BEM_BRAIN_MASK)
    data = (nii.get_fdata() > 0).astype(np.uint8)
    data[: data.shape[0] // 2] = 0
    out = tmp_path / "half_mask.nii.gz"
    nib.save(nib.Nifti1Image(data, nii.affine, nii.header), out)
    return out


def _create(bem_type: str, config: Config):
    if bem_type == "ellipsoid":
        from source_localization.bem import ellipsoid as mod
    else:
        from source_localization.bem import sphere as mod
    with contextlib.redirect_stdout(io.StringIO()):
        return mod.create_bem(config, {})


def test_default_resolves_to_packaged_mask():
    assert resolve_bem_brain_mask({}) == PKG / DEFAULT_BEM_BRAIN_MASK
    assert resolve_bem_brain_mask({"inputs": {}}) == PKG / DEFAULT_BEM_BRAIN_MASK


@pytest.mark.parametrize("preset", [
    "shell_ellipsoid", "roi_based_ellipsoid", "ellipsoid_cartesian",
    "sphere_cartesian", "shell_sphere",
])
def test_every_preset_resolves_to_packaged_mask(preset):
    """No preset changes head model under this fix."""
    cfg = Config.from_preset(preset)
    assert resolve_bem_brain_mask(cfg).resolve() == (PKG / DEFAULT_BEM_BRAIN_MASK).resolve()


def test_bem_source_mask_exists():
    """--bem/--source used default_config.yaml, which named Atlas_3DRois_brain.nii (never existed)."""
    cfg = Config.from_bem_source("ellipsoid", "shell")
    assert resolve_bem_brain_mask(cfg).exists()


def test_missing_mask_raises_rather_than_falls_back(tmp_path):
    with pytest.raises(FileNotFoundError, match="brain_mask"):
        resolve_bem_brain_mask({"inputs": {"brain_mask": str(tmp_path / "nope.nii.gz")}})


@pytest.mark.parametrize("bem_type,preset", [
    ("ellipsoid", "shell_ellipsoid"),
    ("sphere", "shell_sphere"),
])
def test_head_model_follows_inputs_brain_mask(tmp_path, bem_type, preset):
    cfg = Config.from_preset(preset)
    if bem_type == "sphere":
        # Brain-centred: the centre's x comes from the mask (electrode-centred, from the electrodes).
        cfg.apply_overrides({"bem.sphere.electrode_centered": False})
    _, default_params = _create(bem_type, cfg)

    cfg['inputs']['brain_mask'] = str(_half_mask(tmp_path))
    _, custom_params = _create(bem_type, cfg)

    # Removing the left half moves the fitted centre to the right (+x).
    shift = custom_params['center_mm'][0] - default_params['center_mm'][0]
    assert shift > 0.5, f"head model centre did not follow the mask (shift {shift:.3f} mm)"


def test_cache_invalidated_when_mask_changes(tmp_path):
    from source_localization.steps import bem_model as step

    cfg = Config.from_preset("shell_ellipsoid")
    cfg['outputs']['dir'] = str(tmp_path / "run")
    with contextlib.redirect_stdout(io.StringIO()):
        bem, params = _create("ellipsoid", cfg)
        step.save_bem_cache(cfg, bem, params)
    _, params_file = step.get_bem_cache_files(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        assert step.validate_bem_cache(cfg, params_file)
        cfg['inputs']['brain_mask'] = str(_half_mask(tmp_path))
        assert not step.validate_bem_cache(cfg, params_file)


@pytest.mark.parametrize("key, value", [
    ("ellipsoid_margin", 1.10),
    ("center_offset_mm", [0.0, 0.8, 0.0]),
    ("axis_extensions_mm", [0.0, 1.5, 0.0]),
    ("skull_thickness_mm", 0.6),
    ("ellipsoid_method", "pca"),
])
def test_cache_invalidated_when_geometry_changes(tmp_path, key, value):
    """Before 0.9.2 only conductivities and n_layers were compared, so e.g. shell_ellipsoid
    rerun after shell_ellipsoid_extended in the same directory got the extended head model."""
    from source_localization.steps import bem_model as step

    cfg = Config.from_preset("shell_ellipsoid")
    cfg['outputs']['dir'] = str(tmp_path / "run")
    with contextlib.redirect_stdout(io.StringIO()):
        bem, params = _create("ellipsoid", cfg)
        step.save_bem_cache(cfg, bem, params)
    _, params_file = step.get_bem_cache_files(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg['bem']['ellipsoid']['use_cache'] = True       # cache switches never invalidate
        cfg['bem']['ellipsoid']['force_recreate'] = False
        assert step.validate_bem_cache(cfg, params_file)
        cfg['bem']['ellipsoid'][key] = value
        assert not step.validate_bem_cache(cfg, params_file)


def test_electrode_centred_sphere_signature_follows_the_electrodes():
    from source_localization.steps.bem_model import geometry_signature

    cfg = Config.from_preset("sphere_cartesian")
    assert cfg['bem']['sphere'].get('electrode_centered')
    chs = [{'loc': np.array([0.001 * i, 0.002, 0.003] + [0.0] * 9)} for i in range(3)]
    moved = [{'loc': ch['loc'] + np.r_[0.0, 0.0, 0.0001, [0.0] * 9]} for ch in chs]
    a = geometry_signature(cfg, {'info': {'chs': chs}})
    assert a == geometry_signature(cfg, {'info': {'chs': [dict(c) for c in chs]}})
    assert a != geometry_signature(cfg, {'info': {'chs': moved}})
