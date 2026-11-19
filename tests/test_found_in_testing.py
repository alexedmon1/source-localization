"""Defects found while testing options (0.9.7) and in later work, left unfixed until the 2026-11-18 audit
(reports/audit_2026-11-18, git-ignored). One test per defect; each fails on the code before the fix."""
from __future__ import annotations

import contextlib
import io

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from source_localization import Pipeline
from source_localization.source_space.shell_based import latlon_sphere
from source_localization.utils.electrode_registration import _is_bregma_label, validate_projection_raycasting


# 1. The ray-cast cross-check searched only the top 10 of the volume's slices.
class TestRaycast:
    def test_finds_a_surface_below_the_top_ten_slices(self):
        mask = np.zeros((4, 4, 50), bool)
        mask[:, :, :21] = True                       # brain top at z = 20, 29 slices below the top
        z = validate_projection_raycasting(np.array([1.0, 2.0]), np.array([1.0, 2.0]), mask)
        np.testing.assert_array_equal(z, [20.0, 20.0])   # the old code returned 49 (the top slice)

    def test_no_brain_below_or_outside_the_volume_is_nan(self):
        mask = np.zeros((4, 4, 50), bool)
        mask[0, 0, :5] = True
        z = validate_projection_raycasting(np.array([0.0, 3.0, 9.0]), np.array([0.0, 3.0, 9.0]), mask)
        assert z[0] == 4.0 and np.isnan(z[1]) and np.isnan(z[2])


# 2. The CSV loader dropped only a row labelled exactly 'Bregma'.
def test_bregma_row_matched_whatever_its_spelling():
    labels = pd.Series(["E1", "Bregma", "BREGMA", " bregma ", "E2", "Bregma2"])
    assert _is_bregma_label(labels).tolist() == [False, True, True, True, False, False]


def test_registration_drops_a_lowercase_bregma_row(tmp_path):
    from source_localization.steps import electrode_registration
    p = Pipeline.from_preset('sphere_cartesian', **{'outputs.dir': str(tmp_path), 'outputs.save_intermediate': False})
    from pathlib import Path
    import source_localization
    path = Path(p.config['inputs']['electrodes_csv'])
    src = pd.read_csv(path if path.is_absolute() else Path(source_localization.__file__).parent / path)
    assert _is_bregma_label(src['Label']).sum() == 1
    src.loc[_is_bregma_label(src['Label']), 'Label'] = 'bregma '
    csv = tmp_path / 'electrodes.csv'
    src.to_csv(csv, index=False)
    p.config['inputs']['electrodes_csv'] = str(csv)
    with contextlib.redirect_stdout(io.StringIO()):
        out = electrode_registration.run(p.config, {})
    names = out['info']['ch_names']
    assert len(names) == 30 and not any('bregma' in n.lower() for n in names)


# 3. latlon shells gave 60-76% of the requested points.
@pytest.mark.parametrize('n', [1, 2, 3, 7, 50, 100, 200, 500, 1200, 5000])
def test_latlon_returns_exactly_the_requested_points(n):
    pts = latlon_sphere(n, phi_offset=np.pi / 6)
    assert pts.shape == (n, 3)
    np.testing.assert_allclose(np.linalg.norm(pts, axis=1), 1.0)
    assert len(np.unique(pts.round(9), axis=0)) == n


def test_latlon_bands_follow_latitude():
    pts = latlon_sphere(1200)
    lat, counts = np.unique(pts[:, 1].round(9), return_counts=True)
    # More points near the equator than near the poles, roughly in proportion to cos(latitude).
    assert counts[len(counts) // 2] > 3 * counts[0]
    np.testing.assert_allclose(counts / counts.sum(), np.cos(np.arcsin(lat)) / np.cos(np.arcsin(lat)).sum(),
                               atol=0.01)


# 5. electrode_centered was ignored without the electrode positions.
def test_electrode_centered_sphere_needs_the_electrodes(tmp_path):
    from source_localization.bem.sphere import create_bem
    p = Pipeline.from_preset('sphere_cartesian', **{'outputs.dir': str(tmp_path), 'bem.sphere.electrode_centered': True})
    with pytest.raises(ValueError, match='electrode_centered needs the electrode positions'):
        with contextlib.redirect_stdout(io.StringIO()):
            create_bem(p.config, {})


# 6. Cartesian auto spacing took the brain volume from the packaged mask whatever inputs.brain_mask said.
class TestAutoSpacingMask:
    INFO = {'ch_names': [f'E{i}' for i in range(1, 31)]}

    def _spacing(self, config):
        from source_localization.source_space.cartesian_based import _calculate_spacing_from_brain_volume
        with contextlib.redirect_stdout(io.StringIO()):
            return _calculate_spacing_from_brain_volume(config, self.INFO)

    def test_presets_spacing_is_unchanged(self, tmp_path):
        p = Pipeline.from_preset('ellipsoid_cartesian', **{'outputs.dir': str(tmp_path)})
        assert self._spacing(p.config) == pytest.approx(1.3897540626568028, abs=1e-12)

    def test_a_runs_own_mask_sets_the_spacing(self, tmp_path):
        from source_localization.utils.atlas import resolve_bem_brain_mask
        p = Pipeline.from_preset('ellipsoid_cartesian', **{'outputs.dir': str(tmp_path)})
        img = nib.load(resolve_bem_brain_mask(p.config))
        data = np.asarray(img.dataobj) > 0
        half = data.copy()
        half[:, : data.shape[1] // 2] = False             # a smaller brain
        own = tmp_path / 'own_mask.nii.gz'
        nib.save(nib.Nifti1Image(half.astype(np.uint8), img.affine, img.header), own)
        p.config['inputs']['brain_mask'] = str(own)
        expected = 1.3897540626568028 * (half.sum() / data.sum()) ** (1 / 3)
        assert self._spacing(p.config) == pytest.approx(expected, rel=1e-9)


# 13. The BEM cache flags had no test; writing one found that --config ignored every override flag.
class TestCliOverrides:
    FLAGS = ['--recreate-bem', '--no-bem-cache', '--snr', '7', '--method', 'dSPM', '--save-source-series',
             '--interpolated-channels', 'keep']

    def _captured_config(self, monkeypatch, argv):
        import sys
        from source_localization import cli
        from source_localization.pipeline import Pipeline
        seen = {}
        monkeypatch.setattr(Pipeline, 'run', lambda self, **kw: seen.setdefault('config', self.config) and {})
        monkeypatch.setattr(sys, 'argv', ['source-localization', 'run', *argv])
        assert cli.main() == 0
        return seen['config']

    def _assert_flags_applied(self, cfg):
        bem = cfg['pipeline']['bem_type']
        assert cfg['bem'][bem]['force_recreate'] is True and cfg['bem'][bem]['use_cache'] is False
        assert cfg['inverse']['snr'] == 7.0 and cfg['inverse']['method'] == 'dSPM'
        assert cfg['outputs']['save_source_series'] is True
        assert cfg['forward']['interpolated_channels'] == 'keep'

    def test_preset(self, monkeypatch, tmp_path):
        self._assert_flags_applied(self._captured_config(
            monkeypatch, ['--preset', 'ellipsoid_cartesian', '--eeg', 'x.set', '--output', str(tmp_path), *self.FLAGS]))

    def test_bem_and_source(self, monkeypatch, tmp_path):
        self._assert_flags_applied(self._captured_config(
            monkeypatch, ['--bem', 'sphere', '--source', 'cartesian', '--eeg', 'x.set', '--output', str(tmp_path),
                          *self.FLAGS]))

    def test_config_file(self, monkeypatch, tmp_path):
        import yaml
        cfg = Pipeline.from_preset('shell_ellipsoid', **{'outputs.dir': str(tmp_path)}).config.to_dict()
        path = tmp_path / 'study.yaml'
        path.write_text(yaml.safe_dump(Pipeline._plain(cfg)))
        got = self._captured_config(monkeypatch, ['--config', str(path), '--eeg', 'x.set', '--output', str(tmp_path),
                                                  *self.FLAGS])
        self._assert_flags_applied(got)


def test_bem_step_honours_the_cache_keys(tmp_path, monkeypatch):
    """force_recreate rebuilds over a valid cache; use_cache false neither reads nor writes one."""
    from source_localization.bem import ellipsoid
    from source_localization.steps import bem_model, electrode_registration
    calls = []
    real = ellipsoid.create_bem
    monkeypatch.setattr(ellipsoid, 'create_bem', lambda c, p: calls.append(1) or real(c, p))
    p = Pipeline.from_preset('ellipsoid_cartesian', **{'outputs.dir': str(tmp_path), 'outputs.save_intermediate': False})
    with contextlib.redirect_stdout(io.StringIO()):
        prev = electrode_registration.run(p.config, {})
        bem_model.run(p.config, prev)                      # builds and caches
        bem_model.run(p.config, prev)                      # reads the cache
        assert len(calls) == 1
        p.config['bem']['ellipsoid']['force_recreate'] = True
        bem_model.run(p.config, prev)
        assert len(calls) == 2
        model_file, _ = bem_model.get_bem_cache_files(p.config)
        model_file.unlink()
        p.config['bem']['ellipsoid'].update(force_recreate=False, use_cache=False)
        bem_model.run(p.config, prev)
        assert len(calls) == 3 and not model_file.exists()
