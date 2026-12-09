"""study/run_status.py: is a run's head model / inverse standardisation known to be faulty?"""
import json

import pandas as pd
import pytest
import yaml

from source_localization.bem.solution import SOLVER_TAG, ANALYTIC_TAG, TAG_FILE
from source_localization.steps.inverse_solution import STANDARDISATION_FILE, standardisation_record
from source_localization.study.qc import check_consistency
from source_localization.study.results_spec import METRIC_DOCS
from source_localization.study.run_status import COLUMN_DOCS, run_status


def _run(tmp_path, config=None, sidecar=None, record=None, version='0.5.1'):
    d = tmp_path / 'pipeline' / 'data'
    d.mkdir(parents=True)
    if config is not None:
        (d / 'config_resolved.yaml').write_text(
            yaml.safe_dump({'source_localization_version': version, 'config': config}))
    if sidecar is not None:
        (d / TAG_FILE).write_text(json.dumps({'bem_solver': sidecar}))
    if record is not None:
        (d / STANDARDISATION_FILE).write_text(json.dumps(record))
    return d


def _cfg(bem='ellipsoid', numerical=None, source='shell', sampling=None, method='sLORETA',
         orientation=None, surface_method=None):
    cfg = {'pipeline': {'bem_type': bem, 'source_type': source}, 'inverse': {'method': method}}
    if numerical is not None:
        cfg['bem'] = {'sphere': {'numerical': numerical}}
    if sampling:
        cfg['source_space'] = {'source_sampling': sampling}
    if surface_method:
        cfg.setdefault('source_space', {})['surface'] = {'method': surface_method}
    if orientation:
        cfg['inverse']['orientation'] = orientation
    return cfg


@pytest.mark.parametrize('sidecar, expected', [(SOLVER_TAG, 'correct'), (ANALYTIC_TAG, 'correct'),
                                               ('surfaces inner-first', 'faulty')])
def test_head_model_by_solver_tag_whatever_the_version(tmp_path, sidecar, expected):
    # FORGE's post-fix reruns report 0.8.1 and carry the fix: the tag decides, not the version
    s = run_status(_run(tmp_path, _cfg(), sidecar=sidecar, version='0.8.1'))
    assert s['head_model_status'] == expected and s['head_model_basis'] == 'solver tag'


@pytest.mark.parametrize('cfg, kind, expected', [
    (_cfg('ellipsoid'), 'ellipsoid', 'faulty'),
    (_cfg('sphere'), 'numerical sphere', 'faulty'),             # numerical is the default
    (_cfg('sphere', numerical=True), 'numerical sphere', 'faulty'),
    (_cfg('sphere', numerical=False), 'analytic sphere', 'correct'),
])
def test_head_model_without_a_tag_by_type(tmp_path, cfg, kind, expected):
    s = run_status(_run(tmp_path, cfg))
    assert (s['head_model_status'], s['bem_type']) == (expected, kind)
    assert s['head_model_basis'].startswith('head-model type')


def test_head_model_from_bem_cache_when_there_is_no_config(tmp_path):
    cache = tmp_path / 'bem_cache'
    cache.mkdir()
    (cache / 'sphere_3layer_params.json').write_text(json.dumps({'numerical': False}))
    s = run_status(_run(tmp_path), cache_dirs=[cache])
    assert (s['head_model_status'], s['bem_type']) == ('correct', 'analytic sphere')


def test_head_model_from_the_cache_layout_save_bem_cache_writes(tmp_path):
    # save_bem_cache nests the builder's parameters; the flat key above is the older fake
    cache = tmp_path / 'bem_cache'
    cache.mkdir()
    (cache / 'sphere_3layer_params.json').write_text(
        json.dumps({'bem_type': 'sphere', 'parameters': {'numerical': False}}))
    s = run_status(_run(tmp_path), cache_dirs=[cache])
    assert (s['head_model_status'], s['bem_type']) == ('correct', 'analytic sphere')


def test_nothing_to_go_on_is_unknown(tmp_path):
    s = run_status(_run(tmp_path))
    assert s['head_model_status'] == 'unknown' and s['inverse_status'] == 'unknown'


@pytest.mark.parametrize('cfg, expected', [
    (_cfg(), 'faulty'),                                           # free sLORETA, shell
    (_cfg(method='dSPM'), 'faulty'),
    (_cfg(method='MNE'), 'faulty'),
    (_cfg(sampling='monte_carlo'), 'not affected'),
    (_cfg(method='eLORETA'), 'faulty'),                           # scalar weight before 0.9.2
    (_cfg(method='eLORETA', orientation='fixed'), 'not affected'),
    (_cfg(method='LCMV'), 'not affected'),
    (_cfg(orientation='fixed'), 'not affected'),
    (_cfg(orientation='loose'), 'not affected'),
    (_cfg(source='surface'), 'not affected'),                     # anatomical surface defaults to fixed
    (_cfg(source='surface', surface_method='icosphere'), 'faulty'),
])
def test_inverse_without_a_record_by_configuration(tmp_path, cfg, expected):
    s = run_status(_run(tmp_path, cfg))
    assert s['inverse_status'] == expected


@pytest.mark.parametrize('record, expected', [
    (standardisation_record('sLORETA', 3, None), 'correct'),
    (standardisation_record('sLORETA', 3, None, 'legacy_per_component'), 'faulty'),
    (standardisation_record('sLORETA', 1, None), 'not affected'),
    (standardisation_record('dSPM', 3, True), 'not affected'),
    (standardisation_record('eLORETA', 3, None), 'correct'),                    # block, 0.9.2
    (standardisation_record('eLORETA', 3, None, eloreta_weights='legacy_scalar'), 'faulty'),
    # a 0.9.1 record: free eLORETA, no eloreta_weights key, so the scalar weight
    ({'inverse_standardisation': 'per-source-v1', 'method': 'eLORETA', 'n_comp': 3,
      'orientation': 'free', 'form': 'trace per source (unchanged)'}, 'faulty'),
    (standardisation_record('eLORETA', 1, None), 'not affected'),
    (standardisation_record('eLORETA', 3, True), 'not affected'),
    (dict(standardisation_record('eLORETA', 3, None), eloreta_weights='other'), 'unknown'),
])
def test_inverse_by_its_record(tmp_path, record, expected):
    s = run_status(_run(tmp_path, _cfg(), record=record))
    assert (s['inverse_status'], s['inverse_basis']) == (expected, 'standardisation record')


def test_qc_warns_by_subject():
    df = pd.DataFrame({'subject_id': ['a', 'b', 'c'],
                       'head_model_status': ['correct', 'faulty', 'unknown'],
                       'inverse_status': ['faulty', 'not affected', 'correct']})
    w = check_consistency(df)
    assert any('1 of 3 subjects: head model solved inner surface first' in x and ': b' in x for x in w)
    assert any('head model cannot be checked' in x and ': c' in x for x in w)
    assert any('standardised per component' in x and ': a' in x for x in w)


def test_every_status_column_is_described_in_the_results_spec():
    assert set(COLUMN_DOCS) <= set(METRIC_DOCS)


# ---------------------------------------------------------------- withdrawn source space (0.9.3)
@pytest.mark.parametrize('source, expected', [('hybrid', 'withdrawn'), ('shell', 'current'),
                                              ('surface', 'withdrawn')])
def test_source_space_by_configuration(tmp_path, source, expected):
    s = run_status(_run(tmp_path, _cfg(source=source, sampling='monte_carlo')))
    assert (s['source_space_status'], s['source_space_basis']) == (expected, 'configuration')


def test_hybrid_without_a_config_is_found_from_its_monte_carlo_report(tmp_path):
    d = _run(tmp_path)
    (d / 'monte_carlo_report.json').write_text(json.dumps({'hybrid_draw': 'stratified', 'parcels': []}))
    s = run_status(d)
    assert (s['source_space_status'], s['source_space_basis']) == ('withdrawn', 'Monte Carlo report')


def test_no_record_is_unknown(tmp_path):
    assert run_status(_run(tmp_path))['source_space_status'] == 'unknown'


def test_qc_warns_about_withdrawn_runs_by_subject():
    df = pd.DataFrame({'subject_id': ['a', 'b'], 'source_space_status': ['withdrawn', 'current']})
    w = check_consistency(df)
    assert any('1 of 2 subjects: source space withdrawn (hybrid, 0.9.3; surface, 0.9.10)' in x and ': a' in x for x in w)


# ---------------------------------------------------------------- source coverage (after 0.9.14)
def _sph_cart(centred=True, section='volumetric', sampling=None, **opts):
    cfg = _cfg('sphere', source='cartesian', sampling=sampling)
    cfg.setdefault('bem', {}).setdefault('sphere', {})['electrode_centered'] = centred
    cfg.setdefault('source_space', {})[section] = opts
    return cfg


@pytest.mark.parametrize('cfg, expected', [
    (_sph_cart(), 'dorsal gap'),                                         # sphere_cartesian
    (_sph_cart(sampling='monte_carlo'), 'dorsal gap'),                   # its pool is cut the same way
    (_sph_cart(section='cartesian'), 'dorsal gap'),
    (_sph_cart(inset_factor=0.9), 'dorsal gap'),
    (_sph_cart(centred=False), 'lateral/ventral gap'),
    (_sph_cart(inset_factor=1.0), 'no known gap'),
    (_sph_cart(apply_bem_constraint=False), 'no known gap'),
    (_cfg('ellipsoid', source='cartesian'), 'no known gap'),
    (_cfg('sphere', source='shell'), 'no known gap'),
    (_cfg('ellipsoid', source='roi_based'), 'no known gap'),
])
def test_source_coverage_by_configuration(tmp_path, cfg, expected):
    assert run_status(_run(tmp_path, cfg))['source_coverage'] == expected


def test_source_coverage_reads_the_section_the_step_reads(tmp_path):
    # cartesian_based reads `volumetric` first and only falls back to `cartesian` when it is empty
    cfg = _sph_cart(inset_factor=1.0)
    cfg['source_space']['cartesian'] = {'inset_factor': 0.8}
    assert run_status(_run(tmp_path, cfg))['source_coverage'] == 'no known gap'


def test_source_coverage_without_a_record_is_unknown(tmp_path):
    assert run_status(_run(tmp_path))['source_coverage'] == 'unknown'


@pytest.mark.parametrize('preset, expected', [('sphere_cartesian', 'dorsal gap'),
                                              ('ellipsoid_cartesian', 'no known gap'),
                                              ('shell_sphere', 'no known gap')])
def test_source_coverage_of_the_presets_as_a_run_records_them(tmp_path, preset, expected):
    from source_localization.config import Config, record_defaults
    cfg = Config.from_preset(preset).to_dict()
    record_defaults(cfg)                                                 # as config_resolved.yaml holds it
    assert run_status(_run(tmp_path, cfg, version='0.9.14'))['source_coverage'] == expected


def test_qc_notes_the_coverage_gap_by_subject():
    df = pd.DataFrame({'subject_id': ['a', 'b', 'c'],
                       'source_coverage': ['dorsal gap', 'no known gap', 'lateral/ventral gap']})
    w = check_consistency(df)
    assert any('1 of 3 subjects: information, not a fault: the source grid stops below the dorsal brain' in x
               and x.endswith(': a') for x in w)
    assert any('brain-centred sphere' in x and x.endswith(': c') for x in w)
    assert not any(x.endswith(': b') for x in w)
