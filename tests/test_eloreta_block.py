"""Free-orientation eLORETA with a 3x3 weight per source (1.0.0, ``inverse.eloreta_weights: block``).

* exact: a single noise-free source at any orientation peaks at its own position (Pascual-Marqui 2007),
  at the deployed regularisation; the scalar form before 1.0.0 did not (FORGE shell forward: 0 of 500
  exact, median 3.5 mm, against 500 of 500);
* the weights are a fixed point of W_i = (G_i' K G_i)^(1/2), and nothing normalises after them;
* axis-invariant: rotating the head frame rotates the estimate and leaves its magnitude;
* ``legacy_scalar`` is the earlier operator (bit-identical to main 3e8de4c when this was built);
* fixed and loose orientation do not change.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from source_localization.steps.inverse_solution import (
    ELORETA_WEIGHTS_CHOICES, _eloreta_block, apply_inverse_custom_eLORETA, compute_inverse_operator,
    standardisation_record)

LAM2 = 1.0 / 9.0


def _forward(seed=0, n_ch=24, n=150):
    """Dipole-like leadfield (gain falls with distance), average-referenced."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 3))
    el = rng.normal(size=(n_ch, 3))
    el *= 1.5 / np.linalg.norm(el, axis=1, keepdims=True)
    G = np.zeros((n_ch, 3 * n))
    for i, p in enumerate(pos):
        r = el - p
        G[:, 3 * i:3 * i + 3] = r / np.linalg.norm(r, axis=1, keepdims=True) ** 3
    G -= G.mean(axis=0)
    return {"sol": {"data": G, "row_names": [f"E{i}" for i in range(n_ch)]}, "source_ori": 1}, pos


def _op(fwd, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        W, nz, n_comp = compute_inverse_operator(fwd, "eLORETA", lambda2=LAM2, orientation="free", **kw)
    return W, nz, n_comp


def test_block_is_the_default_and_has_no_normaliser():
    fwd, _ = _forward()
    W, nz, n_comp = _op(fwd)
    Wb, _, _ = _op(fwd, eloreta_weights="block")
    assert nz is None and n_comp == 3
    assert np.array_equal(W, Wb)


def test_single_source_is_localised_exactly_at_any_orientation():
    fwd, pos = _forward(1)
    G = fwd["sol"]["data"]
    n = G.shape[1] // 3
    W, _, _ = _op(fwd)
    rng = np.random.default_rng(2)
    for _ in range(200):
        i = int(rng.integers(n))
        q = rng.normal(size=3)
        q /= np.linalg.norm(q)
        est = np.linalg.norm((W @ (G[:, 3 * i:3 * i + 3] @ q)).reshape(n, 3), axis=1)
        assert int(np.argmax(est)) == i


def test_legacy_scalar_is_not_exact():
    """What the change is for: the scalar form misplaces most single sources on the same leadfield."""
    fwd, _ = _forward(1)
    G = fwd["sol"]["data"]
    n = G.shape[1] // 3
    W, nz, _ = _op(fwd, eloreta_weights="legacy_scalar")
    W = W / nz[:, None]
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(200):
        i = int(rng.integers(n))
        q = rng.normal(size=3)
        q /= np.linalg.norm(q)
        hits += int(np.argmax(np.linalg.norm((W @ (G[:, 3 * i:3 * i + 3] @ q)).reshape(n, 3), axis=1))) == i
    assert hits < 100


def test_weights_are_the_fixed_point():
    fwd, _ = _forward(3, n=60)
    G = fwd["sol"]["data"]
    n_ch, n = G.shape[0], G.shape[1] // 3
    with contextlib.redirect_stdout(io.StringIO()):
        T = _eloreta_block(G, LAM2, max_iter=500, tol=1e-12)
    Gb = G.reshape(n_ch, n, 3).transpose(1, 0, 2)
    # T_i = W_i^-1 G_i' K, so T_i G_i = W_i^-1 (G_i' K G_i) = W_i^-1 W_i^2 = W_i, symmetric positive definite,
    # and W_i^2 = G_i' K G_i with K rebuilt from those W_i.
    Wi = np.stack([T[3 * i:3 * i + 3] @ Gb[i] for i in range(n)])
    np.testing.assert_allclose(Wi, Wi.transpose(0, 2, 1), atol=1e-10 * np.abs(Wi).max())
    assert (np.linalg.eigvalsh((Wi + Wi.transpose(0, 2, 1)) / 2) > 0).all()
    Winv = np.linalg.inv(Wi)
    C = np.einsum("nck,nkl,ndl->cd", Gb, Winv, Gb)
    K = np.linalg.inv(C + LAM2 * np.trace(C) / n_ch * np.eye(n_ch))
    M = Gb.transpose(0, 2, 1) @ K @ Gb
    np.testing.assert_allclose(Wi @ Wi, M, rtol=1e-6, atol=1e-9 * np.abs(M).max())


def test_head_frame_rotation_leaves_magnitude():
    fwd, _ = _forward(4)
    G = fwd["sol"]["data"]
    n_ch, n = G.shape[0], G.shape[1] // 3
    Q = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    fq = {"sol": {"data": (G.reshape(n_ch, n, 3) @ Q).reshape(n_ch, 3 * n),
                  "row_names": fwd["sol"]["row_names"]}, "source_ori": 1}
    W, _, _ = _op(fwd, tol=1e-12, max_iter=500)
    Wq, _, _ = _op(fq, tol=1e-12, max_iter=500)
    y = np.random.default_rng(6).normal(size=(n_ch, 20))
    a = np.linalg.norm((W @ y).reshape(n, 3, -1), axis=1)
    b = np.linalg.norm((Wq @ y).reshape(n, 3, -1), axis=1)
    np.testing.assert_allclose(a, b, rtol=1e-8)


def test_validation_function_matches_the_step_operator():
    fwd, _ = _forward(7)
    y = np.random.default_rng(8).normal(size=(fwd["sol"]["data"].shape[0], 30))
    W, _, _ = _op(fwd)
    with contextlib.redirect_stdout(io.StringIO()):
        mag, _ = apply_inverse_custom_eLORETA(fwd, y, lambda2=LAM2)
    n = W.shape[0] // 3
    np.testing.assert_allclose(mag, np.linalg.norm((W @ y).reshape(n, 3, -1), axis=1), rtol=1e-12)


def test_unknown_weights_are_refused():
    fwd, _ = _forward()
    with pytest.raises(ValueError, match="eloreta_weights must be one of"):
        _op(fwd, eloreta_weights="diagonal")
    assert ELORETA_WEIGHTS_CHOICES == ("block", "legacy_scalar")


def test_record_names_the_form():
    assert standardisation_record("eLORETA", 3, None)["form"].startswith("3x3 weight per source")
    assert standardisation_record("eLORETA", 3, None, eloreta_weights="legacy_scalar")["eloreta_weights"] \
        == "legacy_scalar"
    assert standardisation_record("eLORETA", 1, None)["form"] == "scalar (fixed orientation)"
    assert "eloreta_weights" not in standardisation_record("sLORETA", 3, None)


@pytest.mark.parametrize("orientation", ["fixed", "loose"])
def test_fixed_and_loose_are_unchanged(orientation, monkeypatch):
    from source_localization.steps import inverse_solution as inv
    fwd, _ = _forward(9, n=40)
    n = fwd["sol"]["data"].shape[1] // 3
    nn = np.random.default_rng(1).normal(size=(n, 3))
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)

    def constrain(f, orientation="free", loose=0.2, verbose=True):        # stand-in for MNE's conversion
        G = f["sol"]["data"]
        if orientation == "fixed":
            return {"sol": {"data": np.einsum("cnk,nk->cn", G.reshape(G.shape[0], n, 3), nn)}}, 1, None
        return f, 3, np.tile([1.0, np.sqrt(loose), np.sqrt(loose)], n)
    monkeypatch.setattr(inv, "apply_orientation_constraint", constrain)
    out = {}
    for form in ELORETA_WEIGHTS_CHOICES:
        with contextlib.redirect_stdout(io.StringIO()):
            out[form] = inv.compute_inverse_operator(fwd, "eLORETA", lambda2=LAM2, orientation=orientation,
                                                     eloreta_weights=form)
    assert np.array_equal(out["block"][0], out["legacy_scalar"][0])
    assert np.array_equal(out["block"][1], out["legacy_scalar"][1])
