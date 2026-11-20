"""Unknown configuration keys are refused (0.9.11, audit 2026-11-18 item 7; config_schema.py)."""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml

from source_localization import Pipeline
from source_localization.config import Config
from source_localization.config_schema import KNOWN, UNREAD, check_keys
from source_localization.study.config import StudyConfig

PRESETS = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / 'src/source_localization/config/presets')
                 .glob('*.yaml'))


@pytest.mark.parametrize('preset', PRESETS)
def test_every_preset_key_is_known_and_read(preset):
    with warnings.catch_warnings():
        warnings.simplefilter('error')                      # no "has no effect" warning either
        cfg = Pipeline.from_preset(preset).config.to_dict()
    unknown, unread = check_keys(cfg)
    assert unknown == [] and unread == []


@pytest.mark.parametrize('override, hint', [
    ({'inverse.snrr': 5.0}, 'inverse.snr'),
    ({'inverze.snr': 5.0}, 'inverse'),
    ({'source_space.monte_carlo.n_draw': 10}, 'source_space.monte_carlo.n_draws'),
    ({'bem.ellipsoid.skul_thickness_mm': 0.3}, 'bem.ellipsoid.skull_thickness_mm'),
])
def test_a_misspelt_key_is_refused_with_the_nearest_one(override, hint):
    with pytest.raises(ValueError, match=f'did you mean {hint}'):
        Pipeline.from_preset('roi_based_ellipsoid', **override)


def test_an_unknown_section_is_listed_once():
    with pytest.raises(ValueError) as e:
        Pipeline.from_preset('roi_based_ellipsoid', **{'inverze.snr': 5.0, 'inverze.method': 'MNE'})
    assert str(e.value).count('inverze') == 1               # the section only, not each child


def test_unread_keys_warn_and_still_build():
    with pytest.warns(UserWarning, match='bem.ellipsoid.radii_ratios has no effect'):
        Pipeline.from_preset('roi_based_ellipsoid', **{'bem.ellipsoid.radii_ratios': [0.87, 0.92, 1.0]})


def test_keys_nothing_reads_are_not_listed_as_read():
    """Audit item 24: bem.sphere.r0 (the withdrawn roi_based_sphere carried it) is read by no code,
    and parcel-subspace took its SNR from inverse.snr, not a key of its own."""
    with pytest.warns(UserWarning, match='bem.sphere.r0 has no effect'):
        Pipeline.from_preset('shell_sphere', **{'bem.sphere.r0': 'auto'})
    with pytest.raises(ValueError, match='source_space.parcel_subspace.snr'):
        Pipeline.from_preset('shell_ellipsoid', **{'source_space.parcel_subspace.snr': 3.0})


def test_free_sections_take_any_name():
    p = Pipeline.from_preset('roi_based_ellipsoid', **{'spectral.frequency_bands.my_band': [4, 9]})
    assert p.config['spectral']['frequency_bands']['my_band'] == [4, 9]
    Config({**p.config.to_dict(), 'provenance': {'anything': 1, 'nested': {'x': 2}}})


def test_a_config_file_with_a_typo_is_refused(tmp_path):
    cfg = Pipeline.from_preset('shell_ellipsoid').config.to_dict()
    cfg['inverse']['methd'] = 'MNE'
    f = tmp_path / 'c.yaml'
    f.write_text(yaml.safe_dump(Pipeline._plain(cfg)))
    with pytest.raises(ValueError, match='inverse.methd'):
        Config.from_file(f)


def test_a_run_record_is_named_as_such(tmp_path):
    cfg = Pipeline.from_preset('shell_ellipsoid').config.to_dict()
    f = tmp_path / 'config_resolved.yaml'
    f.write_text(yaml.safe_dump({'source_localization_version': '0.9.9', 'config': Pipeline._plain(cfg)}))
    with pytest.raises(ValueError, match="run's record"):
        Config.from_file(f)


def test_withdrawn_sections_get_the_withdrawal_reason_not_unknown_key():
    with pytest.raises(ValueError, match='withdrawn'):
        Pipeline.from_preset('shell_ellipsoid', **{'pipeline.source_type': 'surface',
                                                  'source_space.surface.method': 'anatomical'})


def test_unread_and_known_do_not_overlap():
    assert not (set(UNREAD) & KNOWN)


def test_study_pipeline_section_typo_is_refused():
    with pytest.raises(ValueError, match='presett \\(did you mean preset\\?\\)'):
        StudyConfig.from_dict({'name': 's', 'subjects': [], 'pipeline': {'presett': 'shell_ellipsoid'}}, Path('.'))
    StudyConfig.from_dict({'name': 's', 'subjects': [],
                           'pipeline': {'preset': 'shell_ellipsoid', 'atlas': 'allen32', 'overrides': {}}}, Path('.'))


def test_a_validation_config_still_sets_up(tmp_path):
    """A validation config is a pipeline config plus a ``validation:`` block (docs/validation/README.md).
    The schema refused that block, so every documented validation config failed in
    ValidationRunner.setup() (found verifying item 7, 2026-11-19); no test called setup()."""
    import contextlib
    import io
    import yaml
    from source_localization.validation import ValidationRunner
    cfg = Config.from_preset('sphere_cartesian').to_dict()
    cfg['validation'] = {'snr_levels': [10], 'n_trials': 2, 'grid_spacing_mm': 1.0, 'regime': 'legacy'}
    (tmp_path / 'v.yaml').write_text(yaml.safe_dump(cfg))
    runner = ValidationRunner(config_path=str(tmp_path / 'v.yaml'), output_dir=str(tmp_path / 'out'))
    with contextlib.redirect_stdout(io.StringIO()):
        runner.setup()
    with pytest.raises(ValueError, match='inverse.snrr'):     # the rest of the config is still checked
        Config({**cfg, 'inverse': {**cfg['inverse'], 'snrr': 5}})
