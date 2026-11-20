"""Free-orientation standardisation (0.9.1): axis-invariant, and sLORETA exact.

Before 0.9.1 free-orientation sLORETA and dSPM divided each x/y/z component by
its own diagonal, and MNE's depth weight used each column's own norm, so all
three depended on the head model's axes and sLORETA lost its zero-error
property. See STANDARDISATION_TAG in steps/inverse_solution.py.
"""
import numpy as np
import pytest

from source_localization.steps.inverse_solution import (
    LEGACY_STANDARDISATION_TAG, STANDARDISATION_TAG, _sloreta_block,
    apply_inverse_custom_dSPM, apply_inverse_custom_sLORETA, apply_inverse_to_epoch,
    compute_inverse_operator, standardisation_record,
)

N_CH, N_SRC = 30, 60


def _leadfield(seed=0):
    """Infinite-medium dipole fields: a 6x5 electrode grid above sources in a slab.

    Neighbouring sources have correlated fields, as in a head; an iid random
    leadfield does not, and lets even the per-component form localize.
    """
    rng = np.random.default_rng(seed)
    ex, ey = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 5))
    elec = np.column_stack([ex.ravel(), ey.ravel(), np.full(N_CH, 1.0)])
    src = rng.uniform([-0.8, -0.8, -0.4], [0.8, 0.8, 0.4], size=(N_SRC, 3))
    d = elec[:, None, :] - src[None, :, :]                        # (ch, src, 3)
    G = (d / np.linalg.norm(d, axis=2, keepdims=True) ** 3).reshape(N_CH, 3 * N_SRC)
    return G - G.mean(axis=0)  # average reference, as the pipeline does


def _fwd(G):
    return {'sol': {'data': G}}  # free orientation leaves the forward untouched


def _rotated(G, seed=1):
    """Same physics, each source's x/y/z axes rotated; returns (G', rotations)."""
    rng = np.random.default_rng(seed)
    Qs = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(N_SRC)]
    Gr = G.copy()
    for i, Q in enumerate(Qs):
        Gr[:, 3 * i:3 * i + 3] = G[:, 3 * i:3 * i + 3] @ Q.T
    return Gr, Qs


def _magnitude(G, method, y, standardisation='per_source'):
    # snr 3 (lambda2 1/9) pinned: the written-out formulas below use it (the default became 1 with D4)
    W, norm, n_comp = compute_inverse_operator(_fwd(G), method=method, snr=3.0, verbose=False,
                                               standardisation=standardisation)
    mag, _ = apply_inverse_to_epoch(W, norm, y[:, None], N_SRC, n_comp=n_comp)
    return mag[:, 0]


def _dipole(G, i, q):
    return G[:, 3 * i:3 * i + 3] @ q


def test_sloreta_block_localizes_noise_free_sources_exactly():
    G = _leadfield()
    rng = np.random.default_rng(2)
    hits = legacy_hits = 0
    for i in range(N_SRC):
        q = rng.normal(size=3)
        y = _dipole(G, i, q / np.linalg.norm(q))
        hits += np.argmax(_magnitude(G, 'sLORETA', y)) == i
        legacy_hits += np.argmax(_magnitude(G, 'sLORETA', y, 'legacy_per_component')) == i
    assert hits == N_SRC
    assert legacy_hits < N_SRC  # the fault this fixes is real on this leadfield


@pytest.mark.parametrize('method', ['sLORETA', 'dSPM', 'MNE'])
def test_magnitude_does_not_depend_on_the_axes(method):
    G = _leadfield()
    Gr, Qs = _rotated(G)
    rng = np.random.default_rng(3)
    for i in (0, 17, 42):
        q = rng.normal(size=3)
        y = _dipole(G, i, q)
        assert np.allclose(y, _dipole(Gr, i, Qs[i] @ q))  # same field, same physics
        np.testing.assert_allclose(_magnitude(G, method, y), _magnitude(Gr, method, y),
                                   rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize('method', ['sLORETA', 'dSPM'])
def test_legacy_form_is_axis_dependent_and_reproduces_the_old_formula(method):
    G = _leadfield()
    Gr, _ = _rotated(G)
    y = _dipole(G, 5, np.array([0.3, -0.8, 0.5]))
    assert not np.allclose(_magnitude(G, method, y, 'legacy_per_component'),
                           _magnitude(Gr, method, y, 'legacy_per_component'), rtol=1e-6)
    # The pre-0.9.1 formula, written out
    GGT = G @ G.T
    W = G.T @ np.linalg.inv(GGT + (1 / 9) * np.trace(GGT) / N_CH * np.eye(N_CH))
    d = np.sum(W * G.T, axis=1) if method == 'sLORETA' else np.sum(W ** 2, axis=1)
    old = np.linalg.norm(((W @ y) / (np.sqrt(d) + 1e-10)).reshape(N_SRC, 3), axis=1)
    np.testing.assert_allclose(_magnitude(G, method, y, 'legacy_per_component'), old, rtol=1e-6)


def test_custom_functions_match_the_pipeline_operator():
    G = _leadfield()
    y = np.random.default_rng(4).normal(size=(N_CH, 7))
    for method, fn in (('sLORETA', apply_inverse_custom_sLORETA),
                       ('dSPM', apply_inverse_custom_dSPM)):
        W, norm, n_comp = compute_inverse_operator(_fwd(G), method=method, verbose=False)
        mag_op, _ = apply_inverse_to_epoch(W, norm, y, N_SRC, n_comp=n_comp)
        mag_fn, _ = fn(_fwd(G), y, verbose=False)
        np.testing.assert_allclose(mag_fn, mag_op, rtol=1e-5)


def test_block_matches_the_pilot_measurement_patch():
    """ms1-impact/block-sloreta (e562de3) looped per source; the batched form must agree."""
    G = _leadfield()
    GGT = G @ G.T
    W = G.T @ np.linalg.inv(GGT + (1 / 9) * np.trace(GGT) / N_CH * np.eye(N_CH))
    ref = W.copy()
    for i in range(N_SRC):
        b = slice(3 * i, 3 * i + 3)
        Rb = ref[b] @ G[:, b]
        Rb = (Rb + Rb.T) / 2
        ev, V = np.linalg.eigh(Rb)
        ref[b] = (V / np.sqrt(np.clip(ev, 1e-12 * ev.max(), None))) @ V.T @ ref[b]
    np.testing.assert_allclose(_sloreta_block(W, G, N_SRC), ref, rtol=1e-10, atol=1e-14)


def test_standardisation_record():
    assert standardisation_record('sLORETA', 3, None)['inverse_standardisation'] == STANDARDISATION_TAG
    assert standardisation_record('sLORETA', 3, None)['form'].startswith('3x3')
    assert standardisation_record('sLORETA', 1, None)['form'].startswith('scalar')
    assert standardisation_record('dSPM', 3, np.ones(3))['orientation'] == 'loose'
    legacy = standardisation_record('sLORETA', 3, None, 'legacy_per_component')
    assert legacy['inverse_standardisation'] == LEGACY_STANDARDISATION_TAG


def test_unknown_standardisation_raises():
    with pytest.raises(ValueError, match='standardisation'):
        compute_inverse_operator(_fwd(_leadfield()), verbose=False, standardisation='block')
