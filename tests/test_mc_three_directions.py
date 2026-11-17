"""Monte Carlo pools with three directions per free source (0.9.2, ``monte_carlo.directions: three``).

What has to hold:

* the block path is the operator the 2026-11-17 re-measure scored as "B" (its loop, copied here);
* with one column per source it gives the one-column path's operator bit for bit (normal-fixed pools never
  take the block path at all, but the two must agree);
* ``directions: dominant`` reproduces the pre-0.9.2 step byte for byte (checked against main at 3e8de4c
  on a FORGE pool when this was built; here, against the collapse it is defined as);
* the parcel's 3-vector lives in the head frame: a rotation of the head frame rotates it, and the
  magnitude readout does not move;
* the record and study/run_status.py agree on what a run did.
"""
from __future__ import annotations

import json

import mne
import numpy as np
import pytest
import yaml

from source_localization.source_space import hybrid
from source_localization.source_space.realizations import (
    DIRECTIONS_FILE, DIRECTIONS_TAG, LEGACY_DIRECTIONS_TAG, build_roi_operator, dominant_columns,
    farthest_point_sample, parcel_leadfield_directions, parcel_readouts)
from source_localization.study.run_status import COLUMN_DOCS, run_status

N, K, SEED, LAM2 = 40, 10, 5, 1.0 / 9.0


def _pool(seed=0, n=300, n_ch=24):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3))
    G3 = rng.normal(size=(n_ch, 3 * n))
    G3 -= G3.mean(axis=0)                                  # average reference
    lab = np.clip((pos[:, 0] * 2 + 3).astype(int), 0, 6)
    labels = [f"P{x}" if x < 6 else None for x in lab]
    return G3, pos, labels


def _remeasure_B(G3, pos, labels):
    """The B loop of validation-tests mc_directions_2026-11/remeasure/remeasure.py `operators()`."""
    nch, n = G3.shape[0], G3.shape[1] // 3
    parcels = sorted({x for x in labels if x})
    acc = {p: np.zeros((3, nch)) for p in parcels}
    G3r = G3.reshape(nch, n, 3)
    for j in range(K):
        idx = farthest_point_sample(pos, N, SEED + j)
        Gs = G3r[:, idx, :].reshape(nch, -1)
        GGT = Gs @ Gs.T
        W = Gs.T @ np.linalg.inv(GGT + LAM2 * np.trace(GGT) / nch * np.eye(nch))
        for b in range(len(idx)):
            sl = slice(3 * b, 3 * b + 3)
            R = W[sl] @ Gs[:, sl]
            R = (R + R.T) / 2
            ev, V = np.linalg.eigh(R)
            W[sl] = (V / np.sqrt(np.clip(ev, 1e-12 * ev.max(), None))) @ V.T @ W[sl]
        W3 = W.reshape(len(idx), 3, nch)
        members = {}
        for b, i in enumerate(idx):
            if labels[i]:
                members.setdefault(labels[i], []).append(b)
        for p, m in members.items():
            acc[p] += W3[m].mean(0)
    return np.stack([acc[p] / K for p in parcels]), parcels


def _build(G, pos, labels, **kw):
    return build_roi_operator(G, pos, labels, n_sources=N, k=K, seed=SEED, lambda2=LAM2, **kw)


def test_block_operator_is_the_remeasured_B():
    G3, pos, labels = _pool()
    op, parcels, rep = _build(G3, pos, labels, n_comp=np.full(len(pos), 3))
    ref, ref_parcels = _remeasure_B(G3, pos, labels)
    assert parcels == ref_parcels
    assert op.shape == (len(parcels), 3, G3.shape[0])
    np.testing.assert_allclose(op, ref, rtol=1e-12, atol=1e-15)
    assert all(rep[p]["n_directions"] == 3 for p in parcels)
    assert all(not rep[p]["draws_aligned"] for p in parcels)


@pytest.mark.parametrize("combine, align", [("mean", False), ("mean_flip", True), ("pca_flip", True)])
def test_one_column_per_source_is_the_one_column_path_bit_for_bit(combine, align):
    G3, pos, labels = _pool(1)
    G1 = G3[:, ::3]
    a, pa, ra = _build(G1, pos, labels, combine=combine, align_draws=align)
    b, pb, rb = _build(G1, pos, labels, combine=combine, align_draws=align,
                       n_comp=np.ones(len(pos), int))
    assert pa == pb
    assert np.array_equal(a, b[:, 0]) and not b[:, 1:].any()
    for p in pa:
        # Gain and coherence are reduced in a different order on the block path: equal to the last bit or two.
        assert ra[p]["gain"] == pytest.approx(rb[p]["gain"], rel=1e-12)
        assert ra[p]["collinear_with"] == rb[p]["collinear_with"]
        assert ra[p]["draw_coherence"] == pytest.approx(rb[p]["draw_coherence"], rel=1e-12)


def test_collinearity_is_judged_on_the_collapse_whichever_directions():
    G3, pos, labels = _pool(2)
    _, parcels, r3 = _build(G3, pos, labels, n_comp=np.full(len(pos), 3))
    _, _, r1 = _build(dominant_columns(G3), pos, labels)
    for p in parcels:
        assert r3[p]["max_collinearity"] == pytest.approx(r1[p]["max_collinearity"], abs=1e-12)


def test_head_frame_rotation_rotates_the_vector_and_leaves_magnitude():
    G3, pos, labels = _pool(3)
    n, nch = len(pos), G3.shape[0]
    Q = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))[0]
    G3q = (G3.reshape(nch, n, 3) @ Q).reshape(nch, 3 * n)      # dipole basis rotated by Q
    op, parcels, _ = _build(G3, pos, labels, n_comp=np.full(n, 3))
    opq, _, _ = _build(G3q, pos, labels, n_comp=np.full(n, 3))
    np.testing.assert_allclose(opq, np.einsum("dk,pdc->pkc", Q, op), atol=1e-12)
    y = np.random.default_rng(4).normal(size=(nch, 50))
    np.testing.assert_allclose(np.linalg.norm(opq @ y, axis=1), np.linalg.norm(op @ y, axis=1),
                               rtol=1e-9)


def test_a_parcel_mixing_widths_is_refused():
    G3, pos, labels = _pool(4)
    n = len(pos)
    n_comp = np.full(n, 3)
    n_comp[: n // 2] = 1
    keep = np.concatenate([[3 * i] if n_comp[i] == 1 else [3 * i, 3 * i + 1, 3 * i + 2]
                           for i in range(n)])
    with pytest.raises(ValueError, match="mixes one- and three-direction"):
        _build(G3[:, keep], pos, labels, n_comp=n_comp)


def test_mixed_pool_keeps_one_row_parcels_in_slot_zero():
    G3, pos, labels = _pool(5)
    n = len(pos)
    one = np.array([lab in ("P0", "P1", None) for lab in labels])
    n_comp = np.where(one, 1, 3)
    keep = np.concatenate([[3 * i] if one[i] else [3 * i, 3 * i + 1, 3 * i + 2] for i in range(n)])
    op, parcels, rep = _build(G3[:, keep], pos, labels, n_comp=n_comp, align_draws=True)
    for i, p in enumerate(parcels):
        d = 1 if p in ("P0", "P1") else 3
        assert rep[p]["n_directions"] == d
        assert rep[p]["draws_aligned"] == (d == 1)
        if d == 1:
            assert not op[i, 1:].any()
    dirs = parcel_leadfield_directions(G3[:, keep], n_comp, labels, parcels)
    rows = parcel_readouts(op, dirs)
    for i, p in enumerate(parcels):
        if dirs[i] is None:
            assert np.array_equal(rows[i], op[i, 0])
        else:
            assert np.linalg.norm(dirs[i]) == pytest.approx(1.0)
            assert dirs[i][2] >= 0
            np.testing.assert_allclose(rows[i], dirs[i] @ op[i])


def test_leadfield_direction_is_the_most_visible_orientation():
    G3, pos, labels = _pool(6)
    n = len(pos)
    parcels = sorted({x for x in labels if x})
    dirs = parcel_leadfield_directions(G3, np.full(n, 3), labels, parcels)
    B = G3.reshape(G3.shape[0], n, 3)
    for p, d in zip(parcels, dirs):
        ix = [i for i, x in enumerate(labels) if x == p]
        power = lambda v: float(np.sum(np.einsum("cmd,d->cm", B[:, ix], v) ** 2))
        for v in np.random.default_rng(1).normal(size=(20, 3)):
            assert power(d) >= power(v / np.linalg.norm(v)) - 1e-9


# ---------------------------------------------------------------- pool side
def test_hybrid_pool_blocks():
    rng = np.random.default_rng(0)
    n_surf, n_vol, n_ch = 4, 3, 6
    G3 = rng.standard_normal((n_ch, 3 * (n_surf + n_vol)))
    nn = rng.standard_normal((n_surf, 3))
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    fwd = {"sol": {"data": G3}, "source_ori": mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI,
           "src": [{"type": "surf", "nuse": n_surf, "nn": nn, "vertno": np.arange(n_surf)},
                   {"type": "vol", "nuse": n_vol, "nn": np.zeros((n_vol, 3)), "vertno": np.arange(n_vol)}]}
    G, is_surf, n_comp = hybrid.pool_blocks(fwd, "fixed")
    G1, is_surf1 = hybrid.pool_columns(fwd, "fixed")
    np.testing.assert_array_equal(is_surf, is_surf1)
    np.testing.assert_array_equal(n_comp, [1] * n_surf + [3] * n_vol)
    np.testing.assert_allclose(G[:, :n_surf], G1[:, :n_surf])          # surface: the same normal column
    np.testing.assert_array_equal(G[:, n_surf:], G3[:, 3 * n_surf:])      # volume: all three columns
    G, _, n_comp = hybrid.pool_blocks(fwd, "free")
    assert (n_comp == 3).all() and np.array_equal(G, G3)


# ---------------------------------------------------------------- the step, end to end
def _step_inputs(tmp_path, directions, n=200, n_ch=16):
    from source_localization.steps import monte_carlo_roi  # noqa: F401  (import check)
    rng = np.random.default_rng(11)
    ch = [f"E{i + 1}" for i in range(n_ch)]
    G3 = rng.normal(size=(n_ch, 3 * n))
    G3 -= G3.mean(axis=0)
    fwd = {"sol": {"data": G3, "row_names": ch}, "source_ori": mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI,
           "src": [{"type": "vol", "nuse": n, "vertno": np.arange(n)}]}
    pos = rng.normal(size=(n, 3))
    ids = np.clip((pos[:, 0] * 2 + 3).astype(int), 0, 5) + 1          # allen26 ids 1..6
    src = [{"roi_assignments": ids}]
    info = mne.create_info(ch, 250.0, "eeg")
    epochs = mne.EpochsArray(rng.normal(size=(2, n_ch, 100)), info, verbose=False)
    mc = {"n_sources": 30, "n_draws": 6, "seed": 3}
    if directions:
        mc["directions"] = directions
    cfg = {"pipeline": {"source_type": "cartesian"}, "inverse": {"snr": 3.0},
           "inputs": {"roi_mapping": "data/atlas/allen/roi_mapping_allen26.json"},
           "source_space": {"source_sampling": "monte_carlo", "monte_carlo": mc},
           "outputs": {"dir": str(tmp_path), "save_intermediate": True, "output_variants": "both"}}
    (tmp_path / "data").mkdir()
    # as the forward step emits them: restricted to the kept sources (here all of them)
    return cfg, {"fwd": fwd, "src": src, "epochs": epochs, "source_coords_mm": pos,
                 "roi_assignments": ids}, G3


def test_step_default_is_three_directions(tmp_path):
    from source_localization.steps import monte_carlo_roi
    cfg, prev, _ = _step_inputs(tmp_path, None)
    out = monte_carlo_roi.run(cfg, prev)
    d = tmp_path / "data"
    rec = json.loads((d / DIRECTIONS_FILE).read_text())
    assert rec["mc_directions"] == DIRECTIONS_TAG and rec["n_free_sources"] == 200
    for f in ("roi_timeseries_signed.set", "roi_timeseries_magnitude.set",
              "step6_roi_timeseries_vector.pkl", "step6_roi_timeseries_magnitude.pkl"):
        assert (d / f).exists(), f
    p = out["roi_labels"][0]
    vec, mag = out["roi_stcs_vector"][p], out["roi_stcs_magnitude"][p]
    assert vec.shape == (3, 200)
    np.testing.assert_allclose(mag, np.linalg.norm(vec, axis=0))
    np.testing.assert_allclose(out["roi_stcs_signed"][p], np.asarray(rec["signed_direction"][p]) @ vec)
    assert run_status(d, ())["mc_directions"] == "three"


def test_step_dominant_is_the_collapse(tmp_path):
    from source_localization.steps import monte_carlo_roi
    cfg, prev, G3 = _step_inputs(tmp_path, "dominant")
    out = monte_carlo_roi.run(cfg, prev)
    d = tmp_path / "data"
    rec = json.loads((d / DIRECTIONS_FILE).read_text())
    assert rec["mc_directions"] == LEGACY_DIRECTIONS_TAG
    assert not (d / "step6_roi_timeseries_vector.pkl").exists()
    assert not (d / "roi_timeseries_magnitude.set").exists()     # signed only, as before 0.9.2
    assert out["monte_carlo_operator"].ndim == 2
    report = json.loads((d / "monte_carlo_report.json").read_text())
    assert all("n_directions" not in v for v in report["per_parcel"].values())
    assert run_status(d, ())["mc_directions"] == "dominant"


def test_unknown_directions_is_refused(tmp_path):
    from source_localization.steps import monte_carlo_roi
    cfg, prev, _ = _step_inputs(tmp_path, "two")
    with pytest.raises(ValueError, match="directions must be one of"):
        monte_carlo_roi.run(cfg, prev)


# ---------------------------------------------------------------- run status without a record
def _resolved(tmp_path, cfg):
    d = tmp_path / "pipeline" / "data"
    d.mkdir(parents=True)
    (d / "config_resolved.yaml").write_text(yaml.safe_dump({"config": cfg}))
    return d


@pytest.mark.parametrize("cfg, expected", [
    ({"pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "monte_carlo"}}, "dominant"),
    ({"pipeline": {"source_type": "hybrid"}, "source_space": {"source_sampling": "monte_carlo"}}, "dominant"),
    ({"pipeline": {"source_type": "surface"}, "source_space": {"source_sampling": "monte_carlo"}}, "none"),
    ({"pipeline": {"source_type": "shell"}}, None),
])
def test_mc_directions_without_a_record(tmp_path, cfg, expected):
    assert run_status(_resolved(tmp_path, cfg))["mc_directions"] == expected


def test_status_columns_are_described():
    assert {"mc_directions", "mc_directions_basis"} <= set(COLUMN_DOCS)


def test_pool_labels_follow_the_sources_the_forward_kept():
    """Before 0.9.2 the labels came from the source space's unrestricted list cut to length, so a
    dropped pool source shifted every later label by one."""
    from source_localization.steps.monte_carlo_roi import _labels_for_pool
    cfg = {"inputs": {"roi_mapping": "data/atlas/allen/roi_mapping.json"}}
    built = np.array([1, 2, 3, 4, 5, 6])                 # source space, as built
    kept = np.array([0, 2, 3, 4, 5])                     # MNE dropped source 1
    prev = {"src": [{"roi_assignments": built}], "roi_assignments": built[kept],
            "source_coords_mm": np.zeros((5, 3))}
    names = _labels_for_pool(cfg, prev, 5)
    import json
    from pathlib import Path as _P
    import source_localization
    m = json.loads((_P(source_localization.__file__).parent / cfg["inputs"]["roi_mapping"]).read_text())
    rois = m.get("rois", m)
    assert names == [rois[str(i)]["name"] for i in (1, 3, 4, 5, 6)]
    with pytest.raises(ValueError, match="roi_assignments has 6 entries"):
        _labels_for_pool(cfg, dict(prev, roi_assignments=built), 5)
