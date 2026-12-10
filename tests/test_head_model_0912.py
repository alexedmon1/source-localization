"""0.9.12 head-model changes (decisions of 2026-11-19, D1-D3).

- BEM mesh: ``bem.<type>.n_vertices``, default 2562 (was a hard-coded 642, which left ellipsoid leadfields 11-15%
  low at the median; options inventory section D, D2). 642 reproduces 0.9.11 byte for byte.
- The analytic sphere evaluates the potential on its outer sphere (``bem.sphere.analytic_electrodes: projected``),
  as MNE's BEM path does; ``raw`` reproduces 0.9.11 (section D, D1).
- ``shell_sphere`` is centred under the electrodes.
- study qc / run_status tell the forms apart (``bem_mesh_vertices``, ``analytic_electrodes``).

The 0.9.11 reference numbers below were computed with main 3d52846 (0.9.11, before the change; the supported-set and inverse.snr commits do not touch the head
model) by building the same presets without the new keys.
"""
import contextlib
import hashlib
import io
import json

import numpy as np
import pytest
import yaml

import reference_values as refvals
from source_localization import Pipeline
from source_localization.config import Config
from source_localization.steps import bem_model, electrode_registration, forward_solution, source_space

# Computed on main 3d52846 (before the change) by /tmp/f0912/ref.py; see the module docstring. The
# surface hashes' "values" (refvals.summary of the same surfaces) and REF_ENV were added 2026-12-01 by
# scripts/write_reference_values.py, run in the environment the references were measured in, where both
# hashes still reproduce bit for bit. tests/reference_values.py says why a hash is not portable.
REF_ENV = {"numpy": "2.4.3", "scipy": "1.17.1", "mne": "1.11.0"}
REF_0911 = {
    "shell_ellipsoid_surfaces": {
        "sha256": "e30ac9fde184a5acb783b277d7649f0f6e5a113bca3409c9d16621a7f4bc5a3c", "values": [1.0, 1926.0, 0.1585237191092308, -0.00032305431248506644, -0.008682501908637556,
            0.007519871943781203, 5.78826649836494, -0.34052540742804416, 4.567404534475919, 1.0,
            1926.0, 0.1716051718008193, -0.0003230543124850664, -0.009358785891542227,
            0.008196155926685874, 6.267921163519745, -0.3673956319868298, 4.945008144375182, 1.0,
            1926.0, 0.1794591502937651, -0.00032305431248506644, -0.009764556281285029,
            0.008601926316428676, 6.5561069252141575, -0.3835177667221013, 5.171875595922373]},
    "shell_sphere_surfaces": {
        "sha256": "554bd176d4f82b45c86284a68589b4fa9585b769797f62dce63e27f5397ac3ea", "values": [1.0, 1926.0, 0.16483805748868965, -0.00032305397652074384, -0.007050943683587401,
            0.006440638835478983, 6.256625586380144, 0.020331125972995023, 5.021264422632748, 1.0,
            1926.0, 0.17420966979208047, -0.00032305395721236147, -0.007422761425033333,
            0.006812456576924916, 6.613225309656309, 0.022571290602175293, 5.308416279460522, 1.0,
            1926.0, 0.18921444821956823, -0.00032305392631895005, -0.008017669811346825,
            0.007407364963238408, 7.184618444557636, 0.02615555400886341, 5.768362973706289]},
    "sphere_cartesian_analytic_raw": {"norm": 342540.015761131,
                                      "first": [-6682.457488257573, -3385.580379498336, 4991.195360674321,
                                                -6471.768711151276], "shape": [30, 240]},
}
# scipy 1.18 moves mne.make_sphere_model's Berg-Scherg fit, and with it the analytic leadfield: 9.2e-5
# relative against the reference on this machine, 6.1e-4 on a GitHub runner (measured 2026-12-01). The
# fit is an optimisation, so the shift is not bounded by float precision; 5e-3 keeps the check well
# inside the change it exists to catch (raw against projected electrodes is a factor of 2.19).
ANALYTIC_RTOL = 1e-12 if refvals.packages() == REF_ENV else 5e-3


def _pipeline(preset, outdir, **ov):
    return Pipeline.from_preset(preset, **{'outputs.dir': str(outdir), 'outputs.save_intermediate': False, **ov})


def _steps(p, n=2, prev=None):
    prev = dict(prev or {})
    with contextlib.redirect_stdout(io.StringIO()):
        for m in (electrode_registration, bem_model, source_space, forward_solution)[:n]:
            prev.update(m.run(p.config, prev))
    return prev


def _surf_hash(bem):
    h = hashlib.sha256()
    for s in bem['surfs']:
        h.update(np.ascontiguousarray(s['rr']).tobytes())
        h.update(np.ascontiguousarray(s['tris']).tobytes())
    return h.hexdigest()


def _check_surfaces(bem, key, n_vertices=642):
    """The 0.9.11 surfaces: the hash in the environment it was measured in, and anywhere else the same
    vertex coordinates to rtol 1e-9 with the triangulation compared exactly. These are an icosphere
    scaled by axes fitted to the brain mask, so a different summation order moves the coordinates in
    their last bits only (~1e-15 relative); the triangle indices are integers and either match or do
    not, which a tolerance would not say."""
    surfs = bem['surfs']
    tris = [np.asarray(s['tris']) for s in surfs]
    assert [s['rr'].shape for s in surfs] == [(n_vertices, 3)] * len(surfs)
    assert all(t.shape == (2 * n_vertices - 4, 3) for t in tris)         # closed icosphere
    assert all(np.array_equal(t, tris[0]) for t in tris[1:])             # one triangulation, scaled
    refvals.check_reference(dict(REF_0911[key], env=REF_ENV), digest=_surf_hash(bem),
                            values=np.concatenate([refvals.summary(s['rr']) for s in surfs]),
                            rtol=1e-9, label=f'0.9.11 {key}')


# ------------------------------------------------------------------ mesh
@pytest.mark.parametrize("preset, bem_type", [("shell_ellipsoid", "ellipsoid"), ("roi_based_ellipsoid", "ellipsoid"),
                                              ("sphere_cartesian", "sphere"), ("shell_sphere", "sphere")])
def test_mesh_default_is_2562_and_is_what_gets_built(tmp_path, preset, bem_type):
    p = _pipeline(preset, tmp_path, **{f'bem.{bem_type}.use_cache': False})
    assert p.config['bem'][bem_type]['n_vertices'] == 2562
    out = _steps(p)
    assert [s['np'] for s in out['bem']['surfs']] == [2562] * 3
    assert out['bem_params']['n_vertices'] == 2562


def test_642_reproduces_0911(tmp_path):
    e = _steps(_pipeline('shell_ellipsoid', tmp_path / 'e', head_model='scalp',     # the head before 0.9.15
                         **{'bem.ellipsoid.n_vertices': 642, 'bem.ellipsoid.use_cache': False}))
    _check_surfaces(e['bem'], 'shell_ellipsoid_surfaces')
    s = _steps(_pipeline('shell_sphere', tmp_path / 's', **{'bem.sphere.n_vertices': 642,
                                                             'bem.sphere.electrode_centered': False,
                                                             'bem.sphere.use_cache': False}))
    _check_surfaces(s['bem'], 'shell_sphere_surfaces')


def test_the_mesh_is_written_into_the_run_record(tmp_path):
    from source_localization.config import record_defaults
    cfg = Config.from_preset('shell_ellipsoid').to_dict()
    record_defaults(cfg)
    assert cfg['bem']['ellipsoid']['n_vertices'] == 2562
    cfg = Config.from_preset('sphere_cartesian').to_dict()
    assert cfg['bem']['sphere']['n_vertices'] == 2562
    assert cfg['bem']['sphere']['analytic_electrodes'] == 'projected'


@pytest.mark.parametrize("bad", [1000, 0, True, "2562"])
def test_an_unbuildable_mesh_is_refused(bad):
    with pytest.raises(ValueError, match="n_vertices must be one of"):
        Pipeline.from_preset('shell_ellipsoid', **{'bem.ellipsoid.n_vertices': bad})


def test_an_unknown_analytic_mode_is_refused():
    with pytest.raises(ValueError, match="analytic_electrodes must be one of"):
        Pipeline.from_preset('sphere_cartesian', **{'bem.sphere.analytic_electrodes': 'inside'})


def test_a_642_cache_is_never_served_to_a_2562_run(tmp_path):
    """The cache key covers the mesh: a cached 642 model in the same output directory is rebuilt at 2562,
    including a cache written before 0.9.12, whose section had no n_vertices key."""
    p642 = _pipeline('shell_ellipsoid', tmp_path, **{'bem.ellipsoid.n_vertices': 642})
    assert [s['np'] for s in _steps(p642)['bem']['surfs']] == [642] * 3
    params = tmp_path / 'bem_cache' / 'ellipsoid_3layer_params.json'
    assert params.exists()
    # served when nothing changed
    assert [s['np'] for s in _steps(_pipeline('shell_ellipsoid', tmp_path,
                                              **{'bem.ellipsoid.n_vertices': 642}))['bem']['surfs']] == [642] * 3
    # a 2562 run in the same directory rebuilds
    assert [s['np'] for s in _steps(_pipeline('shell_ellipsoid', tmp_path))['bem']['surfs']] == [2562] * 3
    # a pre-0.9.12 cache: 642 surfaces, signature of a section without n_vertices
    _steps(p642)
    from source_localization.steps.bem_model import geometry_signature
    old_cfg = Config.from_preset('shell_ellipsoid')
    old_cfg._config['outputs']['dir'] = str(tmp_path)
    del old_cfg._config['bem']['ellipsoid']['n_vertices']
    meta = json.loads(params.read_text())
    meta['geometry_signature'] = geometry_signature(old_cfg)
    params.write_text(json.dumps(meta))
    assert [s['np'] for s in _steps(_pipeline('shell_ellipsoid', tmp_path))['bem']['surfs']] == [2562] * 3


# ------------------------------------------------------------------ analytic sphere
def test_analytic_raw_reproduces_0911(tmp_path):
    p = _pipeline('sphere_cartesian', tmp_path, **{'bem.sphere.numerical': False,
                                                    'bem.sphere.analytic_electrodes': 'raw',
                                                    'bem.sphere.use_cache': False})
    G = _steps(p, 4)['fwd']['sol']['data']
    ref = REF_0911['sphere_cartesian_analytic_raw']
    assert list(G.shape) == ref['shape']
    np.testing.assert_allclose(np.linalg.norm(G), ref['norm'], rtol=ANALYTIC_RTOL)
    np.testing.assert_allclose(G[0, :4], ref['first'], rtol=ANALYTIC_RTOL)


@pytest.mark.slow
def test_projected_analytic_sphere_agrees_with_the_numerical_one(tmp_path):
    """Section D, D1: with the electrodes on the outer sphere, analytic and numerical agree to ~1.07-1.10x
    (|cos| 0.999); with the raw positions on the brain-centred sphere they differed ~2x (|cos| 0.94).
    The electrode-centred sphere_cartesian is the cheap case; shell_sphere brain-centred is the strong one."""
    ov = {'bem.sphere.use_cache': False, 'bem.sphere.electrode_centered': False}
    def lead(**kw):
        return _steps(_pipeline('shell_sphere', tmp_path / str(len(list(tmp_path.iterdir()))), **ov, **kw), 4)
    num = lead()['fwd']['sol']['data']
    proj = lead(**{'bem.sphere.numerical': False})['fwd']['sol']['data']
    raw = lead(**{'bem.sphere.numerical': False, 'bem.sphere.analytic_electrodes': 'raw'})['fwd']['sol']['data']

    def compare(a, b):
        na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
        return np.median(na / nb), np.median(np.abs((a * b).sum(0)) / (na * nb))
    r_proj, c_proj = compare(proj, num)
    r_raw, c_raw = compare(raw, num)
    assert 0.95 < r_proj < 1.15 and c_proj > 0.995, (r_proj, c_proj)
    assert r_raw > 1.5 and c_raw < c_proj, (r_raw, c_raw)


def test_projection_puts_every_electrode_on_the_outer_sphere(tmp_path):
    from source_localization.bem.sphere import project_onto_analytic_sphere
    p = _pipeline('shell_sphere', tmp_path, **{'bem.sphere.numerical': False, 'bem.sphere.electrode_centered': False,
                                                'bem.sphere.use_cache': False})
    out = _steps(p)
    bem, info = out['bem'], out['info']
    assert bem['analytic_electrodes'] == 'projected'
    r0, R = np.asarray(bem['r0']), float(bem['layers'][-1]['rad'])
    before = np.linalg.norm(np.array([c['loc'][:3] for c in info['chs']]) - r0, axis=1)
    assert np.median(before / R) < 0.9                       # inside the head: the case being fixed
    proj = project_onto_analytic_sphere(info, bem)
    after = np.linalg.norm(np.array([c['loc'][:3] for c in proj['chs']]) - r0, axis=1)
    np.testing.assert_allclose(after, R, rtol=1e-12)
    np.testing.assert_array_equal(np.array([c['loc'][:3] for c in info['chs']]) - r0 != 0, True)  # copy, not in place
    assert not np.allclose(before, after)


def test_truth_forward_projects_like_the_pipeline(tmp_path):
    """validation.head_models.TruthForward sees only the model: a projected analytic model gives the pipeline's
    leadfield; a model without the key (a finished run's cache) keeps the raw positions it was made with."""
    from source_localization.validation.head_models import HeadModel, TruthForward
    p = _pipeline('shell_sphere', tmp_path, **{'bem.sphere.numerical': False, 'bem.sphere.electrode_centered': False,
                                                'bem.sphere.use_cache': False, 'forward.average_reference': False})
    out = _steps(p, 4)
    pos = np.asarray(out['source_coords_mm'])[:5]
    G = out['fwd']['sol']['data'].reshape(len(out['info']['ch_names']), -1, 3)[:, :5].transpose(1, 0, 2)
    tf = TruthForward(out['info'], out['bem'])
    g, kept = tf.gains(HeadModel(), pos)
    assert kept.all()
    np.testing.assert_allclose(g, G, rtol=1e-6, atol=1e-6 * np.abs(G).max())
    # The forward's info keeps the registered positions: validation.robustness reads its montage from there,
    # and TruthForward must shift before it projects (a projected montage would be shifted after projecting).
    np.testing.assert_array_equal(np.array([c['loc'] for c in out['fwd']['info']['chs']]),
                                  np.array([c['loc'] for c in out['info']['chs']]))
    shifted = HeadModel(shift_mm=(0.3, -0.2, 0.0))
    np.testing.assert_array_equal(TruthForward(out['fwd']['info'], out['bem']).gains(shifted, pos)[0],
                                  TruthForward(out['info'], out['bem']).gains(shifted, pos)[0])
    old = dict(out['bem'])
    old.pop('analytic_electrodes')
    g_raw, _ = TruthForward(out['info'], type(out['bem'])(old)).gains(HeadModel(), pos)
    assert not np.allclose(g_raw, G, rtol=1e-3)


# ------------------------------------------------------------------ shell_sphere
def test_shell_sphere_is_centred_under_the_electrodes(tmp_path):
    p = _pipeline('shell_sphere', tmp_path, **{'bem.sphere.use_cache': False})
    assert p.config['bem']['sphere']['electrode_centered'] is True
    out = _steps(p)
    info = out['info']
    el = np.array([c['loc'][:3] for c in info['chs']]) * 1000
    c = np.asarray(out['bem_params']['center_mm'])
    np.testing.assert_allclose(c[:2], el.mean(0)[:2], atol=1e-9)


# ------------------------------------------------------------------ run identification
def _record(tmp_path, cfg):
    d = tmp_path / 'data'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'config_resolved.yaml').write_text(yaml.safe_dump({'config': cfg}))
    return d


def _cfg(preset, **edits):
    cfg = Config.from_preset(preset).to_dict()
    for path, value in edits.items():
        keys = path.split('.')
        d = cfg
        for k in keys[:-1]:
            d = d[k]
        if value is None:
            d.pop(keys[-1], None)
        else:
            d[keys[-1]] = value
    return cfg


@pytest.mark.parametrize("preset, edits, mesh, analytic", [
    ("shell_ellipsoid", {}, "2562", "n/a"),
    ("shell_ellipsoid", {"bem.ellipsoid.n_vertices": 642}, "642", "n/a"),
    ("shell_ellipsoid", {"bem.ellipsoid.n_vertices": None}, "642 (pre-0.9.12)", "n/a"),
    ("sphere_cartesian", {}, "2562", "n/a"),
    ("sphere_cartesian", {"bem.sphere.numerical": False}, "n/a", "projected"),
    ("sphere_cartesian", {"bem.sphere.numerical": False, "bem.sphere.analytic_electrodes": None},
     "n/a", "raw (pre-0.9.12)"),
])
def test_run_status_reads_the_head_model_form(tmp_path, preset, edits, mesh, analytic):
    from source_localization.study.run_status import run_status
    st = run_status(_record(tmp_path, _cfg(preset, **edits)))
    assert (st['bem_mesh_vertices'], st['analytic_electrodes']) == (mesh, analytic)
    assert st['head_model_form_basis'] == 'configuration'


def test_run_status_falls_back_to_the_bem_cache(tmp_path):
    """No run record: the BEM cache parameters decide; a cache without n_vertices predates 0.9.12."""
    from source_localization.study.run_status import run_status
    p = _pipeline('shell_ellipsoid', tmp_path / 'run')
    _steps(p)
    data = tmp_path / 'run' / 'data'
    data.mkdir(exist_ok=True)
    cache = tmp_path / 'run' / 'bem_cache'
    st = run_status(data, cache_dirs=(cache,))
    assert (st['bem_mesh_vertices'], st['head_model_form_basis']) == ('2562', 'BEM cache')
    params = cache / 'ellipsoid_3layer_params.json'
    meta = json.loads(params.read_text())
    (meta.get('parameters') or meta).pop('n_vertices')
    params.write_text(json.dumps(meta))
    assert run_status(data, cache_dirs=(cache,))['bem_mesh_vertices'] == '642 (pre-0.9.12)'


def test_the_new_columns_are_described_and_in_the_recipe():
    from source_localization.study import qc
    from source_localization.study.results_spec import METRIC_DOCS, recipe
    for col in ('bem_mesh_vertices', 'analytic_electrodes', 'head_model_form_basis'):
        assert col in METRIC_DOCS
        assert col in qc.SubjectMetrics.__dataclass_fields__
    a = recipe({'config': _cfg('shell_ellipsoid')})
    b = recipe({'config': _cfg('shell_ellipsoid', **{'bem.ellipsoid.n_vertices': None})})
    assert (a['bem_mesh_vertices'], b['bem_mesh_vertices']) == ('2562', '642 (pre-0.9.12)')
    s = recipe({'config': _cfg('shell_sphere')})
    assert s['electrode_centered'] is True
