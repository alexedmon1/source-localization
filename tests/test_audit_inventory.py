"""Items 25-50 of the 2026-11-18 audit (reports/audit_2026-11-18, section 8, git-ignored): defects found by
reading the options inventory's detail files, each with a test that fails on the code before the fix.
The LCMV/DICS and parcel-coverage tests are in test_step_runs.py, beside the runs they reuse."""
from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import json
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.config import Config

PKG = Path(__import__('source_localization').__file__).parent
CH = [f'E{i}' for i in range(1, 31)]


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def _to_source_space(preset, tmp_path, **overrides):
    """Steps 1, 3 and 4 of a preset: the source space and what it was built from."""
    from source_localization.steps import bem_model, electrode_registration, source_space
    p = Pipeline.from_preset(preset, **{'outputs.dir': str(tmp_path), 'outputs.save_intermediate': False,
                                        **overrides})
    prev = _quiet(electrode_registration.run, p.config, {})
    prev.update(_quiet(bem_model.run, p.config, prev))
    return p, prev, (lambda: _quiet(source_space.run, p.config, prev))


# 25. The shell's mask filter caught any exception, printed a warning and kept every source.
class TestShellMaskFilter:
    def test_a_missing_mask_raises(self, tmp_path):
        _, _, build = _to_source_space('shell_ellipsoid', tmp_path,
                                       **{'inputs.source_brain_mask': str(tmp_path / 'absent.nii.gz')})
        with pytest.raises(FileNotFoundError, match='source_brain_mask'):
            build()

    def test_a_mask_no_source_falls_in_raises(self, tmp_path):
        ref = nib.load(PKG / 'data/atlas/Atlas_3DRois_brain_srcmask.nii.gz')
        empty = tmp_path / 'empty.nii.gz'
        nib.save(nib.Nifti1Image(np.zeros(ref.shape, np.uint8), ref.affine, ref.header), empty)
        _, _, build = _to_source_space('shell_ellipsoid', tmp_path, **{'inputs.source_brain_mask': str(empty)})
        with pytest.raises(ValueError, match='No shell source lies inside'):
            build()

    def test_a_relative_mask_is_read_against_the_package_like_every_input(self, tmp_path):
        """It was read against the working directory, where the shell then found no file and skipped."""
        _, _, default = _to_source_space('shell_ellipsoid', tmp_path / 'a')
        _, _, relative = _to_source_space('shell_ellipsoid', tmp_path / 'b', **{
            'inputs.source_brain_mask': 'data/atlas/Atlas_3DRois_brain_srcmask.nii.gz'})
        np.testing.assert_array_equal(default()['source_coords_mm'], relative()['source_coords_mm'])


# 26. A relative --eeg was recorded against the package directory.
def test_a_relative_eeg_path_is_recorded_where_it_was_read(tmp_path, monkeypatch):
    from source_localization.pipeline import _input_file_records
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'rec.set').write_bytes(b'x')
    rec = _input_file_records({'eeg_file': 'rec.set'})['eeg_file']
    assert rec['path'] == str(tmp_path / 'rec.set') and rec['exists'] is True


# 27. Study validation checked the preset only.
@pytest.mark.parametrize('field, value, match', [
    ('pipeline_atlas', 'allen33', 'Unknown atlas'),
    ('pipeline_overrides', {'inverse.snrr': 5.0}, 'did you mean inverse.snr'),
])
def test_study_validation_builds_the_subjects_configuration_once(tmp_path, field, value, match):
    from source_localization.study.config import StudyConfig, SubjectInfo
    eeg = tmp_path / 'a.set'
    eeg.touch()
    cfg = StudyConfig(name='Demo', root_dir=tmp_path, subjects=[SubjectInfo('801', eeg)])
    assert cfg.validate() == []
    setattr(cfg, field, value)
    errors = cfg.validate()
    assert len(errors) == 1 and match in errors[0]


# 28. A config without `electrode:` or `forward:` raised KeyError in a step.
class TestRequiredSections:
    def _cfg(self):
        return Pipeline.from_preset('roi_based_ellipsoid').config.to_dict()

    def test_no_forward_section_is_refused_by_name(self):
        cfg = self._cfg()
        del cfg['forward']
        with pytest.raises(ValueError, match='Missing required config section: forward'):
            Config(cfg)

    def test_a_forward_section_without_its_keys_is_refused(self):
        cfg = self._cfg()
        del cfg['forward']['mindist']
        with pytest.raises(ValueError, match='forward.mindist'):
            Config(cfg)

    def test_no_electrode_section_runs_on_the_defaults(self, tmp_path):
        from source_localization.steps import electrode_registration
        cfg = self._cfg()
        with_section = _quiet(electrode_registration.run, Config(
            {**cfg, 'electrode': {}, 'outputs': {**cfg['outputs'], 'dir': str(tmp_path / 'a'),
                                                 'save_intermediate': False}}), {})
        cfg.pop('electrode')
        cfg['outputs'] = {**cfg['outputs'], 'dir': str(tmp_path / 'b'), 'save_intermediate': False}
        without = _quiet(electrode_registration.run, Config(cfg), {})
        np.testing.assert_array_equal([c['loc'][:3] for c in without['info']['chs']],
                                      [c['loc'][:3] for c in with_section['info']['chs']])


# 29. lambda2: 0 meant 0 on the fixed path and 1/snr**2 under pool sampling.
@pytest.mark.parametrize('override', [{'inverse.lambda2': 0}, {'inverse.lambda2': -0.1},
                                      {'inverse.snr': 0}, {'inverse.snr': 'high'}])
def test_regularisation_must_be_positive(override):
    with pytest.raises(ValueError, match='must be a number > 0'):
        Pipeline.from_preset('shell_ellipsoid', **override)


def test_pool_sampling_reads_lambda2_like_the_fixed_path():
    for step in ('monte_carlo_roi', 'parcel_subspace_roi'):
        src = (PKG / 'steps' / f'{step}.py').read_text()
        assert "get('lambda2') or" not in src and 'get("lambda2") or' not in src


# 30. spectral.primary_band was not checked (KeyError after the band power was computed).
@pytest.mark.parametrize('override, match', [
    ({'spectral.primary_band': 'gamma'}, "primary_band 'gamma' is not one of"),
    ({'spectral.frequency_bands.theta': [10, 4]}, 'fmin < fmax'),
])
def test_spectral_settings_are_checked_when_the_config_is_built(override, match):
    with pytest.raises(ValueError, match=match):
        Pipeline.from_preset('shell_ellipsoid', **override)


# 31. The validation runners ignored the config's inverse settings.
class TestValidationInverse:
    def _runner_apply(self, monkeypatch, inverse_config, spectral=None):
        from source_localization.steps import inverse_solution as inv
        from source_localization.validation.runner import ValidationRunner
        seen = {}

        def fake(name):
            def f(*a, **k):
                seen.update(name=name, args=a, kwargs=k)
                n = 2
                return (np.zeros((n, 5)), np.zeros((n, 5))) if name.startswith('custom') else \
                    (np.zeros((n, 5)), np.zeros((n, 5)), None)
            return f
        for m in ('dSPM', 'MNE', 'sLORETA', 'eLORETA'):
            monkeypatch.setattr(inv, f'apply_inverse_custom_{m}', fake(f'custom_{m}'))
        monkeypatch.setattr(inv, 'apply_inverse_LCMV', fake('LCMV'))
        monkeypatch.setattr(inv, 'apply_inverse_DICS', fake('DICS'))
        runner = ValidationRunner.__new__(ValidationRunner)
        runner.config = {'spectral': spectral} if spectral else {}
        raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(3, 50)) * 1e-6,
                              mne.create_info(['E1', 'E2', 'E3'], 250.0, 'eeg'), verbose=False)
        fwd = {'sol': {'row_names': ['E1', 'E2', 'E3']}}
        runner._apply_inverse(raw, fwd, raw.info, inverse_config)
        return seen

    def test_mne_gets_the_pipelines_depth(self, monkeypatch):
        assert self._runner_apply(monkeypatch, {'method': 'MNE'})['kwargs']['depth'] == 0.0
        assert self._runner_apply(monkeypatch, {'method': 'MNE', 'depth_weighting': 0.8})['kwargs']['depth'] == 0.8

    def test_standardisation_and_eloreta_weights_reach_the_operator(self, monkeypatch):
        got = self._runner_apply(monkeypatch, {'method': 'sLORETA', 'standardisation': 'legacy_per_component'})
        assert got['kwargs']['standardisation'] == 'legacy_per_component'
        got = self._runner_apply(monkeypatch, {'method': 'eLORETA', 'eloreta_weights': 'legacy_scalar'})
        assert got['kwargs']['eloreta_weights'] == 'legacy_scalar'

    def test_beamformers_are_the_pipelines(self, monkeypatch):
        got = self._runner_apply(monkeypatch, {'method': 'LCMV'})
        assert got['name'] == 'LCMV' and got['kwargs']['reg'] == 0.05
        got = self._runner_apply(monkeypatch, {'method': 'DICS'})
        assert got['name'] == 'DICS' and got['kwargs']['freq_band'] == (30, 55)
        got = self._runner_apply(monkeypatch, {'method': 'DICS'},
                                 spectral={'frequency_bands': {'beta': [13, 30]}, 'primary_band': 'beta'})
        assert got['kwargs']['freq_band'] == (13, 30)

    def test_batch_runner_reads_the_presets_inverse_and_refuses_beamformers(self, monkeypatch):
        from source_localization.steps import inverse_solution as inv
        from source_localization.validation.batch_runner import _min_norm_inverse
        seen = {}
        monkeypatch.setattr(inv, 'apply_inverse_custom_MNE', lambda *a, **k: seen.update(a=a, k=k))
        _min_norm_inverse('MNE', {'snr': 5.0, 'depth_weighting': 0.3})('fwd', 'data')
        assert seen['a'][2] == 5.0 and seen['k']['depth'] == 0.3
        with pytest.raises(ValueError, match='not .LCMV.'):
            _min_norm_inverse('LCMV', {})

    @pytest.mark.parametrize('method', ['MNE', 'dSPM', 'sLORETA', 'eLORETA'])
    @pytest.mark.parametrize('standardisation', ['per_source', 'legacy_per_component'])
    def test_the_functions_validation_calls_give_the_pipelines_numbers(self, method, standardisation):
        """Checking the keyword arguments was not enough: the custom MNE took a depth, but weighted it by
        column norm whatever the standardisation, so at depth > 0 the validation MNE was not the pipeline's
        (found verifying item 31, 2026-11-19). Each function the runners call is compared, numbers to numbers,
        with the pipeline's operator applied as inverse_solution.run applies it."""
        from source_localization.steps import inverse_solution as inv
        rng = np.random.default_rng(3)
        G = rng.normal(size=(12, 3 * 9)) * np.repeat(rng.uniform(0.2, 3.0, 9), 3)   # sources of unequal gain
        fwd = {'sol': {'data': G}, 'source_ori': 1, 'nsource': 9}
        x = rng.normal(size=(12, 20))
        kw = {'MNE': {'depth': 0.8, 'standardisation': standardisation},
              'dSPM': {'standardisation': standardisation}, 'sLORETA': {'standardisation': standardisation},
              'eLORETA': {}}[method]
        mag, signed = getattr(inv, f'apply_inverse_custom_{method}')(fwd, x, 3.0, None, verbose=False, **kw)
        W, normalizer, n_comp = inv.compute_inverse_operator(
            fwd, method=method, snr=3.0, depth=0.8, verbose=False, standardisation=standardisation)
        m2, s2 = inv.apply_inverse_to_epoch(W, normalizer, x, 9, n_comp=n_comp)
        np.testing.assert_allclose(mag, m2, rtol=1e-6, atol=1e-9 * np.abs(m2).max())

    def test_robustness_tests_apply_the_pipelines_inverse_settings(self, monkeypatch, tmp_path):
        """RobustnessTest (and ResolutionAnalysis, SeparabilityAnalysis) ran MNE at depth 0.8 and
        lambda2 = 1/snr**2 whatever the run used (found verifying item 31, 2026-11-19)."""
        import pickle
        import yaml
        from source_localization.validation import robustness
        seen = {}
        monkeypatch.setattr(robustness, 'apply_inverse_custom_MNE',
                            lambda *a, **k: (seen.update(k=k), (np.zeros((2, 5)), None))[1])
        info = mne.create_info(['E1', 'E2', 'E3'], 250.0, 'eeg')
        t = robustness.RobustnessTest.__new__(robustness.RobustnessTest)
        t.info, t.fwd, t.inverse_method, t.inverse_snr = info, None, 'mne', 3.0
        for cfg, depth, lam, std in [(None, 0.0, None, 'per_source'),
                                     ({'depth_weighting': 0.8, 'lambda2': 0.2,
                                       'standardisation': 'legacy_per_component'}, 0.8, 0.2, 'legacy_per_component')]:
            inv = cfg or {}
            t.inverse_lambda2 = inv.get('lambda2')
            t.inverse_depth = inv.get('depth_weighting', 0.0)
            t.inverse_standardisation = inv.get('standardisation', 'per_source')
            t._apply_inverse(np.zeros((3, 5)))
            assert (seen['k']['depth'], seen['k']['lambda2'], seen['k']['standardisation']) == (depth, lam, std)
        # from_pipeline_dir reads the run's record
        data = tmp_path / 'data'
        data.mkdir()
        for name in ('step4_forward.pkl', 'step3_source_space.pkl'):
            with open(data / name, 'wb') as f:
                pickle.dump({'info': info}, f)
        (data / 'config_resolved.yaml').write_text(yaml.safe_dump(
            {'config': {'inverse': {'method': 'MNE', 'depth_weighting': 0.8, 'lambda2': 0.25, 'snr': 2.0}}}))
        monkeypatch.setattr(robustness.RobustnessTest, '__init__',
                            lambda self, *a, **k: seen.update(init=k) or None)
        robustness.RobustnessTest.from_pipeline_dir(tmp_path, inverse_method='MNE')
        assert seen['init']['inverse_config'] == {'depth_weighting': 0.8, 'lambda2': 0.25}


# 32. random / stratified placement ignored enforce_lr_symmetry.
@pytest.mark.parametrize('strategy', ['random', 'stratified'])
def test_random_and_stratified_placement_mirror_left_to_right(tmp_path, strategy):
    from source_localization.source_space.roi_based import _get_lr_pairs, _resolve_roi_mapping_path
    p, _, build = _to_source_space('roi_based_ellipsoid', tmp_path, atlas='allen32',
                                   **{'source_space.roi_based.placement_strategy': strategy})
    out = build()
    labels = np.asarray(out['src'][0]['roi_assignments'])
    coords = out['source_coords_mm']
    pairs, _ = _get_lr_pairs(np.unique(labels), _resolve_roi_mapping_path(p.config))
    assert len(pairs) == 16
    for left, right in pairs:
        a, b = coords[labels == left], coords[labels == right]
        assert len(a) == len(b) > 0
        mirrored = a * [-1, 1, 1]
        # every right-hand source is a left-hand one mirrored about x = 0 (to the label grid)
        d = np.linalg.norm(mirrored[:, None] - b[None], axis=2).min(axis=0)
        assert d.max() < 0.25, (left, right, d.max())


# 33. The loader defaulted create_visualization to True, the step to False.
def test_the_loader_and_the_step_share_the_visualization_default():
    from source_localization.utils.electrode_registration import load_electrodes_from_p100
    assert inspect.signature(load_electrodes_from_p100).parameters['create_visualization'].default is False
    assert "get('create_visualization', False)" in (PKG / 'steps/electrode_registration.py').read_text()


# 34. The main CLI refused the legacy atlas names the API accepts.
def test_the_cli_takes_legacy_atlas_names_and_records_the_canonical_one(monkeypatch, tmp_path):
    import sys
    from source_localization import cli
    seen = {}
    monkeypatch.setattr(Pipeline, 'run', lambda self, **kw: seen.setdefault('config', self.config) and {})
    monkeypatch.setattr(sys, 'argv', ['source-localization', 'run', '--preset', 'shell_ellipsoid', '--atlas',
                                      'full', '--eeg', 'x.set', '--output', str(tmp_path)])
    assert cli.main() == 0
    assert seen['config']['provenance']['atlas'] == 'antwerp'
    assert seen['config']['inputs']['brain_labels'].endswith('Atlas_3DRoisLeftRight.Labels.nii')


# 44. config_resolved.yaml left out the defaults steps read with .get().
class TestRecordedDefaults:
    def _record(self, tmp_path, preset, **overrides):
        import yaml
        p = Pipeline.from_preset(preset, **overrides)
        live = json.dumps(Pipeline._plain(p.config.to_dict()), sort_keys=True)
        (tmp_path / 'data').mkdir(parents=True, exist_ok=True)
        rec = yaml.safe_load(p._write_resolved_config(tmp_path).read_text())['config']
        assert json.dumps(Pipeline._plain(p.config.to_dict()), sort_keys=True) == live   # live config untouched
        return rec

    def test_ellipsoid_and_inverse_defaults_are_recorded(self, tmp_path):
        rec = self._record(tmp_path, 'shell_ellipsoid')                    # no scalp since 0.9.15
        assert rec['bem']['ellipsoid']['skull_thickness_mm'] == 0.25
        assert 'scalp_thickness_mm' not in rec['bem']['ellipsoid']             # a no-scalp head refuses it
        assert rec['bem']['ellipsoid']['layers'] == 'brain_skull'
        rec = self._record(tmp_path / 'scalp', 'shell_ellipsoid', **{
            'bem.ellipsoid.layers': 'brain_skull_scalp', 'bem.ellipsoid.n_layers': 3,
            'bem.ellipsoid.conductivities': [0.33, 0.0042, 0.33], 'bem.ellipsoid.skull_thickness_mm': 0.5})
        assert rec['bem']['ellipsoid']['scalp_thickness_mm'] == 0.3           # the default the builder reads
        assert rec['inverse']['signed_orientation'] == 'leadfield'           # D6, 0.9.14
        assert rec['forward']['interpolation_residual_max'] == 1e-3

    def test_sphere_defaults_are_recorded(self, tmp_path):
        rec = self._record(tmp_path, 'shell_sphere')
        assert rec['bem']['sphere']['numerical'] is True and rec['bem']['sphere']['radius_percentile'] == 95.0

    def test_a_no_scalp_head_records_no_scalp(self, tmp_path):
        rec = self._record(tmp_path, 'shell_ellipsoid', **{
            'bem.ellipsoid.layers': 'brain_skull', 'bem.ellipsoid.n_layers': 2,
            'bem.ellipsoid.conductivities': [0.33, 0.0042]})
        assert 'scalp_thickness_mm' not in rec['bem']['ellipsoid']
        Config(rec)                                          # and the record is a valid configuration

    def test_the_recorded_values_are_the_ones_the_code_uses(self, tmp_path):
        """A head model built from the record equals the one built from the preset."""
        from source_localization.bem import ellipsoid, sphere
        # shell_sphere brain-centred: electrode-centred (its 0.9.12 default) needs the registration's info.
        for preset, mod, ov in (('shell_ellipsoid', ellipsoid, {}),
                                ('shell_sphere', sphere, {'bem.sphere.electrode_centered': False})):
            rec = self._record(tmp_path / preset, preset, **ov)
            _, a = _quiet(mod.create_bem, Pipeline.from_preset(preset, **ov).config, {})
            _, b = _quiet(mod.create_bem, Config(rec), {})
            assert set(a) == set(b)
            for key in a:
                if isinstance(a[key], (int, float, list, tuple, np.ndarray)):
                    np.testing.assert_array_equal(a[key], b[key], err_msg=f'{preset}: {key}')

    @pytest.mark.parametrize('preset', ['sphere_cartesian', 'roi_based_ellipsoid'])
    def test_source_space_and_other_step_defaults_are_recorded(self, tmp_path, preset):
        """The record omitted the source-space, sampling, inverse, electrode, roi and output defaults the
        steps read (found verifying item 44, 2026-11-19). A source space built from the record equals the
        preset's, so the recorded values are the ones the code uses."""
        from source_localization.steps import source_space
        rec = self._record(tmp_path / 'rec', preset)
        assert rec['source_space']['source_sampling'] == 'fixed'
        assert rec['inverse']['standardisation'] == 'per_source' and rec['inverse']['eloreta_weights'] == 'block'
        assert rec['inverse']['beamformer_reg'] == 0.05 and rec['inverse']['weight_norm'] == 'unit-noise-gain'
        assert rec['electrode']['max_surface_above_brain_mask_mm'] == 1.5
        assert rec['roi']['proximity_radius_mm'] == 2.0 and rec['outputs']['output_variants'] in ('signed', 'both')
        kind = 'roi_based' if preset.startswith('roi') else 'cartesian'
        expect = ({'enforce_lr_symmetry', 'seed'} if kind == 'roi_based'
                  else {'use_brain_mask', 'apply_bem_constraint', 'inset_factor'})
        name = 'volumetric' if kind == 'cartesian' and isinstance(rec['source_space'].get('volumetric'), dict) else kind
        assert expect <= set(rec['source_space'][name])
        p, prev, build = _to_source_space(preset, tmp_path / 'a')
        a = build()
        q = Pipeline(Config(rec))
        q.config['outputs']['dir'] = str(tmp_path / 'b')
        q.config['outputs']['save_intermediate'] = False
        b = _quiet(source_space.run, q.config, prev)
        np.testing.assert_array_equal(a['source_coords_mm'], b['source_coords_mm'])


# 45. The study recipe did not compare the reference or the electrode settings.
def test_the_study_recipe_flags_reference_and_projection():
    from source_localization.study.results_spec import recipe
    cfg = Pipeline._plain(Pipeline.from_preset('shell_ellipsoid').config.to_dict())
    r = recipe({'config': cfg})
    assert r['average_reference'] is True and r['projection_method'] == 'intensity' and r['skull_offset_mm'] == 0.0


# 47. The continuous-.set fallback (fixed 1 s epochs) had no test.
def test_a_continuous_file_is_cut_into_one_second_epochs(tmp_path):
    from source_localization.steps import eeg_data
    sfreq, n = 250.0, 875                                        # 3.5 s
    data = np.random.default_rng(2).normal(size=(30, n)) * 1e-5
    raw = mne.io.RawArray(data[::-1], mne.create_info(CH[::-1], sfreq, 'eeg'), verbose=False)
    path = tmp_path / 'continuous.set'
    mne.export.export_raw(str(path), raw, fmt='eeglab', overwrite=True, verbose=False)
    info = mne.create_info(CH, sfreq, 'eeg')
    out = _quiet(eeg_data.run, {'inputs': {'eeg_file': str(path)},
                                'forward': {'interpolated_channels': 'keep', 'average_reference': True}},
                 {'info': info})
    ep = out['epochs']
    assert ep.ch_names == CH and len(ep) == 3 and ep.get_data().shape[2] == 250
    ref = data - data.mean(axis=0)                                # the file's data, re-ordered and referenced
    for k in range(3):
        np.testing.assert_allclose(ep.get_data()[k], ref[:, k * 250:(k + 1) * 250], atol=1e-9)


# 48. max_electrode_distance_mm was tested only on the withdrawn surface.
def test_the_electrode_distance_filter_on_a_volumetric_space(tmp_path):
    p, prev, build = _to_source_space('shell_ellipsoid', tmp_path)
    full = build()['source_coords_mm']
    p.config['source_space']['max_electrode_distance_mm'] = 3.0
    kept = build()['source_coords_mm']
    elec = np.array([c['loc'][:3] for c in prev['info']['chs']]) * 1000
    dist = lambda x: np.linalg.norm(x[:, None] - elec[None], axis=2).min(axis=1)
    assert 0 < len(kept) < len(full)
    assert (dist(kept) <= 3.0).all() and (dist(full) <= 3.0).sum() == len(kept)


# 49. study init / discovery, and the analyze and qc flags, had no test.
class TestStudyCommands:
    def _ns(self, **kw):
        return argparse.Namespace(verbose=False, **kw)

    def test_init_discovers_recordings_and_groups_from_folders(self, tmp_path):
        from source_localization.cli import _run_study_command
        for group, sid in (('KO', '801'), ('KO', '829'), ('WT', '914')):
            (tmp_path / group).mkdir(exist_ok=True)
            (tmp_path / group / f'sub-{sid}_rest.set').touch()
        assert _quiet(_run_study_command, self._ns(study_command='init', folder=str(tmp_path), name='Demo',
                                                  participants=None, preset='shell_ellipsoid')) == 0
        from source_localization.study.config import StudyConfig
        cfg = StudyConfig.from_yaml(tmp_path / 'study_config.yaml')
        assert cfg.pipeline_preset == 'shell_ellipsoid' and cfg.pipeline_atlas == 'allen32'   # 0.9.12
        assert sorted((s.group, s.eeg_file.name) for s in cfg.subjects) == [
            ('KO', 'sub-801_rest.set'), ('KO', 'sub-829_rest.set'), ('WT', 'sub-914_rest.set')]

    def _study(self, tmp_path):
        from source_localization.study.config import StudyConfig, SubjectInfo
        eeg = tmp_path / 'a.set'
        eeg.touch()
        return StudyConfig(name='Demo', root_dir=tmp_path, subjects=[SubjectInfo('801', eeg)]).save_yaml(
            tmp_path / 'study_config.yaml')

    def test_analyze_passes_its_flags_and_refuses_an_unknown_band(self, tmp_path, monkeypatch):
        import pandas as pd
        import source_localization.study as study
        from source_localization.cli import _run_study_command
        seen = {}
        monkeypatch.setattr(study, 'analyze_study', lambda **kw: seen.update(kw) or pd.DataFrame(
            {'subject_id': ['801']}))
        ns = dict(study_command='analyze', config=str(self._study(tmp_path)), connectivity=['wpli'], jobs=1,
                  force=False, subjects=None, epoch_length=4.0, band_power_series='signed')
        assert _quiet(_run_study_command, self._ns(bands=['gamma'], **ns)) == 1 and not seen
        assert _quiet(_run_study_command, self._ns(bands=['theta', 'beta'], **ns)) == 0
        assert list(seen['bands']) == ['theta', 'beta'] and seen['bands']['theta'] == study.DEFAULT_BANDS['theta']
        assert seen['connectivity_methods'] == ['wpli'] and seen['epoch_length'] == 4.0
        assert seen['band_power_series'] == 'signed'

    def test_qc_passes_its_threshold_and_output(self, tmp_path, monkeypatch):
        import source_localization.study as study
        from source_localization.cli import _run_study_command
        seen = {}
        monkeypatch.setattr(study, 'run_qc', lambda config, **kw: seen.update(kw) or argparse.Namespace(
            report_path=None))
        assert _quiet(_run_study_command, self._ns(study_command='qc', config=str(self._study(tmp_path)),
                                                  output_dir=None, threshold=3.5,
                                                  output=str(tmp_path / 'qc'))) == 0
        assert seen['outlier_threshold'] == 3.5 and seen['output_dir'] == str(tmp_path / 'qc')


# 50. test_psd_sanity.py could not take --eeg-file (its pytest_addoption was in the test module).
def test_eeg_file_is_a_registered_option(pytestconfig):
    assert pytestconfig.getoption('--eeg-file') is None


# ------------------------------------------------------------------ verifying the audit, 2026-11-19
def test_sources_follow_a_subjects_own_brain_mask(tmp_path):
    """Item 6's pattern in placement: with its own inputs.brain_mask and no source_brain_mask, a run put its
    sources in the packaged template's mask."""
    from source_localization.utils.atlas import resolve_source_brain_mask
    packaged = Config.from_preset('shell_ellipsoid').to_dict()
    assert resolve_source_brain_mask(packaged).name == 'Atlas_3DRois_brain_srcmask.nii.gz'   # presets unchanged
    own = tmp_path / 'own_mask.nii.gz'
    own.write_bytes((PKG / 'data/atlas/Atlas_3DRois_brain.nii.gz').read_bytes())
    cfg = Pipeline.from_preset('shell_ellipsoid', **{'inputs.brain_mask': str(own)}).config.to_dict()
    assert resolve_source_brain_mask(cfg) == own.resolve()
    cfg['inputs']['source_brain_mask'] = 'data/atlas/Atlas_3DRois_brain_srcmask.nii.gz'   # explicit still wins
    assert resolve_source_brain_mask(cfg).name == 'Atlas_3DRois_brain_srcmask.nii.gz'


def test_a_missing_roi_mapping_raises_instead_of_turning_mirroring_off(tmp_path):
    """Item 25's pattern in roi_based: a missing or unreadable roi_mapping silently disabled mirroring."""
    from source_localization.source_space.roi_based import _get_lr_pairs, _resolve_roi_mapping_path
    with pytest.raises(FileNotFoundError, match='roi_mapping'):
        _resolve_roi_mapping_path({'inputs': {'roi_mapping': str(tmp_path / 'absent.json')}})
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    with pytest.raises(ValueError):
        _get_lr_pairs([1, 2], bad)


@pytest.mark.parametrize('section', ['inputs', 'outputs'])
def test_inputs_and_outputs_are_required(section):
    """Item 28's pattern: a config without inputs: or outputs: was accepted and raised KeyError in a step."""
    cfg = Config.from_preset('shell_ellipsoid').to_dict()
    del cfg[section]
    with pytest.raises(ValueError, match=f'Missing required config section: {section}'):
        Config(cfg)


def test_the_fixed_path_defaults_snr_as_the_pool_steps_do():
    """Item 29's pattern: without inverse.snr / lambda2 the fixed path raised KeyError, the pool steps ran at 3.
    Since D4 both read config.INVERSE_SNR_DEFAULT (1); tests/test_inverse_snr_default.py checks the value."""
    import inspect as _inspect
    from source_localization.steps import inverse_solution
    src = _inspect.getsource(inverse_solution.run)
    assert "config['inverse'].get('snr', INVERSE_SNR_DEFAULT)" in src and "config['inverse']['snr']" not in src
    assert "config['inverse']['lambda2']" not in src.split("get('lambda2') is not None")[0]


def test_the_study_recipe_compares_the_inverse_and_head_model():
    """Item 45's pattern: lambda2, depth, standardisation, the BEM layers and conductivities, and the
    Cartesian spacing (the recipe read only the withdrawn surface's) were not compared across a study."""
    from source_localization.study.results_spec import recipe
    cfg = Config.from_preset('ellipsoid_cartesian').to_dict()
    r = recipe({'config': cfg, 'source_localization_version': 'x'})
    assert r['cartesian_spacing_mm'] == cfg['source_space']['volumetric']['spacing_mm']
    assert r['conductivities'] == cfg['bem']['ellipsoid']['conductivities']
    assert {'lambda2', 'depth_weighting', 'standardisation', 'bem_layers'} <= set(r)
    no_scalp = dict(cfg, bem={'ellipsoid': {**cfg['bem']['ellipsoid'], 'layers': 'brain_skull'}})
    assert recipe({'config': no_scalp})['bem_layers'] == 'brain_skull'
