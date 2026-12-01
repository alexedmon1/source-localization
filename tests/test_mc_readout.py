"""Monte Carlo magnitude readout and debiased parcel power (decisions of 2026-11-19, Esprit cc57).

- ``source_space.monte_carlo.readout``: ``mean_of_norms`` (default) reads a three-direction parcel's magnitude as
  the mean over draws of the mean of each drawn member's own norm |W_m y|; ``vector_mean`` is the norm of the
  averaged parcel 3-vector, every release from 0.9.2 to 0.9.12, and reproduces them byte for byte. The vector mean
  cancels in spread-out parcels (reports/no_scalp_2026-11/diag/README.md, sections 2, 4 and 4b).
- ``source_space.monte_carlo.debiased_power``: optional, evoked data only. Member power minus its expected noise
  power from a pre-stimulus baseline covariance, averaged over epochs.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json

import mne
import numpy as np
import pytest
import yaml
from threadpoolctl import threadpool_limits

from source_localization.source_space.realizations import (
    DEFAULT_READOUT, DIRECTIONS_FILE, farthest_point_sample, parcel_member_readouts)
from source_localization.steps import monte_carlo_roi
from source_localization.study.run_status import COLUMN_DOCS, PRE_READOUT, run_status

import reference_values as refvals
from test_mc_three_directions import _step_inputs

# monte_carlo_roi.run on _step_inputs, computed on main 3d52846 (0.9.11) with BLAS limited to 2 threads.
# REF_ENV and each key's "values" (refvals.summary of the same result) were added 2026-12-01 by
# scripts/write_reference_values.py, run in that environment, where every hash here still reproduces bit
# for bit. tests/reference_values.py says why a hash is not portable and what is checked instead.
REF_ENV = {"numpy": "2.4.3", "scipy": "1.17.1", "mne": "1.11.0"}
REF_0911 = {
    "three": {
        "roi_stcs_signed": {
            "sha256": "4b6be252c4cdebb8f182d9fc27e65b4d565fb82fdc115017670f72cec8dd7106",
            "values": [6.0, 1200.0, 1.3655549329895258, 0.00030342323604730707, -0.15141489076553943,
            0.14147537471402935, 37.056069178151894, -0.28186837409129484, 29.36178257391366]},
        "roi_stcs_magnitude": {
            "sha256": "849bb6dc2c143964137638cc283c87ec16ec4a677a0b8c3efe73f533126ac16b",
            "values": [6.0, 1200.0, 2.293353485344887, 0.060387711068259464, 0.006068089721226999,
            0.1586087145309005, 72.46525328191136, -2.846044735018209, 57.222622816624586]},
        "roi_stcs_vector": {
            "sha256": "65f8c14c02d1e4214d5fd1f113c2a39b0a863de83ef65736976ef10a08455467",
            "values": [6.0, 3600.0, 2.2933534853448867, 0.0006692113219222547, -0.15352175691368714,
            0.141616410378379, 107.80287653963462, -0.4396081475376594, 86.42787372569299]},
    },
    "dominant": {
        "roi_stcs_signed": {
            "sha256": "c043c067fb4939f6091efcba137f3f46f3cb37b8fca1779ecb3005cb7ca2e948",
            "values": [6.0, 1200.0, 1.9092646117771155, -0.000603541478803243, -0.24108055638789005,
            0.19180517905617075, 52.562041895386976, 2.9426994859933284, 40.98742536911753]},
        "roi_stcs_magnitude": {
            "sha256": "c043c067fb4939f6091efcba137f3f46f3cb37b8fca1779ecb3005cb7ca2e948",
            "values": [6.0, 1200.0, 1.9092646117771155, -0.000603541478803243, -0.24108055638789005,
            0.19180517905617075, 52.562041895386976, 2.9426994859933284, 40.98742536911753]},
    },
}


def _hash(d):
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(d[k], float)).tobytes())
    return h.hexdigest()


def _run(tmp_path, directions="three", **mc):
    cfg, prev, G3 = _step_inputs(tmp_path, directions)
    cfg["source_space"]["monte_carlo"].update(mc)
    with contextlib.redirect_stdout(io.StringIO()):
        out = monte_carlo_roi.run(cfg, prev)
    return cfg, prev, G3, out


def _check_0911(out, directions, keys=None):
    """Assert `out` against the 0.9.11 references: the hash in the environment they were measured in,
    the same numbers to rtol 1e-6 anywhere else. The sums here move only in their last bits by BLAS
    kernel and CPU (~1e-12 relative), so 1e-6 is far below any change the code could make."""
    for key in keys or REF_0911[directions]:
        refvals.check_reference(dict(REF_0911[directions][key], env=REF_ENV),
                                digest=_hash(out[key]), values=refvals.summary(out[key]),
                                rtol=1e-6, label=f"0.9.11 {directions} {key}")


# ------------------------------------------------------------------ readout
@pytest.mark.parametrize("directions", ["three", "dominant"])
def test_vector_mean_reproduces_0911(tmp_path, directions):
    with threadpool_limits(limits=2):
        _, _, _, out = _run(tmp_path, directions, readout="vector_mean")
    _check_0911(out, directions)


def test_mean_of_norms_is_the_default_and_changes_only_the_magnitude(tmp_path):
    assert DEFAULT_READOUT == "mean_of_norms"
    (tmp_path / "vm").mkdir()
    with threadpool_limits(limits=2):
        _, _, _, out = _run(tmp_path)                       # no readout key
        _, _, _, vm = _run(tmp_path / "vm", readout="vector_mean")
    # Against the other readout in this same process, so it holds in any environment: the signed and
    # vector series are bit-identical and only the magnitude moves.
    for key in ("roi_stcs_signed", "roi_stcs_vector"):
        assert set(out[key]) == set(vm[key]), key
        for parcel in out[key]:
            assert np.array_equal(np.asarray(out[key][parcel]), np.asarray(vm[key][parcel])), (key, parcel)
    assert _hash(out["roi_stcs_magnitude"]) != _hash(vm["roi_stcs_magnitude"])
    _check_0911(out, "three", keys=("roi_stcs_signed", "roi_stcs_vector"))
    rec = json.loads((tmp_path / "data" / DIRECTIONS_FILE).read_text())
    assert rec["magnitude_readout"] == "mean_of_norms"
    assert json.loads((tmp_path / "data" / "monte_carlo_report.json").read_text())["readout"] == "mean_of_norms"


def _independent_member_norms(G3, pos, labels, data, n, k, seed, lam2):
    """Mean over draws (/k) of the mean over each parcel's drawn members of |W_m y|, written out from the
    definition (the 3x3 sLORETA block loop of test_mc_three_directions._remeasure_B), no package helpers."""
    nch, npool = G3.shape[0], G3.shape[1] // 3
    G3r = G3.reshape(nch, npool, 3)
    parcels = sorted({x for x in labels if x})
    acc = {p: np.zeros(data.shape[1]) for p in parcels}
    for j in range(k):
        idx = farthest_point_sample(pos, n, seed + j)
        Gs = G3r[:, idx, :].reshape(nch, -1)
        GGT = Gs @ Gs.T
        W = Gs.T @ np.linalg.inv(GGT + lam2 * np.trace(GGT) / nch * np.eye(nch))
        for b in range(len(idx)):
            sl = slice(3 * b, 3 * b + 3)
            R = W[sl] @ Gs[:, sl]
            R = (R + R.T) / 2
            ev, V = np.linalg.eigh(R)
            W[sl] = (V / np.sqrt(np.clip(ev, 1e-12 * ev.max(), None))) @ V.T @ W[sl]
        est = (W @ data).reshape(len(idx), 3, -1)
        members = {}
        for b, i in enumerate(idx):
            if labels[i]:
                members.setdefault(labels[i], []).append(b)
        for p, m in members.items():
            acc[p] += np.linalg.norm(est[m], axis=1).mean(0)
    return {p: v / k for p, v in acc.items()}


def test_mean_of_norms_is_the_mean_of_each_members_norm(tmp_path):
    cfg, prev, G3, out = _run(tmp_path)
    mc = cfg["source_space"]["monte_carlo"]
    labels = monte_carlo_roi._labels_for_pool(cfg, prev, G3.shape[1] // 3)
    ep = prev["epochs"].get_data()
    flat = ep.transpose(1, 0, 2).reshape(ep.shape[1], -1)
    ref = _independent_member_norms(G3, np.asarray(prev["source_coords_mm"]), labels, flat,
                                    mc["n_sources"], mc["n_draws"], mc["seed"], 1.0 / 9.0)
    assert set(ref) == set(out["roi_labels"])
    for p in out["roi_labels"]:
        np.testing.assert_allclose(out["roi_stcs_magnitude"][p], ref[p], rtol=1e-10, atol=1e-14)
        # It is not the vector mean's norm (which cancels), and it is never smaller than it.
        vm = np.linalg.norm(out["roi_stcs_vector"][p], axis=0)
        assert not np.allclose(out["roi_stcs_magnitude"][p], vm)
        assert (out["roi_stcs_magnitude"][p] >= vm - 1e-12).all()


def _plain_member_readouts(G, pos, labels, parcels, data, n_comp, n_sources, k, seed, lambda2, C):
    """Per draw, per parcel, per member, from _draw_solution's estimator: no chunks, no shortcuts."""
    from source_localization.source_space import realizations as R
    cols_of = R._column_index(n_comp)
    norm = np.zeros((len(parcels), data.shape[1]))
    power = np.zeros_like(norm)
    for j in range(k):
        idx = R._draw_indices(pos, n_sources, seed, j, None)
        W, local, _, members = R._draw_solution(G, cols_of, n_comp, idx, labels, lambda2)
        for i, p in enumerate(parcels):
            for b in members.get(p, []):
                est = W[local[b]] @ data
                norm[i] += np.linalg.norm(est, axis=0) / len(members[p])
                power[i] += ((est ** 2).sum(0) - np.trace(W[local[b]] @ C @ W[local[b]].T)) / len(members[p])
    return norm / k, power / k


@pytest.mark.parametrize("widths", ["three", "one", "mixed"])
def test_member_readouts_match_the_plain_definition_at_any_chunk_size(widths):
    rng = np.random.default_rng(4)
    n, nch = 120, 12
    n_comp = {"three": np.full(n, 3), "one": np.ones(n, int),
              "mixed": rng.choice([1, 3], size=n)}[widths]
    G = rng.normal(size=(nch, int(n_comp.sum())))
    pos = rng.normal(size=(n, 3))
    labels = [f"P{int(x)}" if x < 4 else None for x in np.clip(pos[:, 0] * 2 + 2, 0, 4)]
    parcels = sorted({x for x in labels if x})
    data = rng.normal(size=(nch, 333))
    C = np.cov(rng.normal(size=(nch, 500)))
    kw = dict(n_comp=n_comp, n_sources=20, k=4, seed=1, lambda2=0.2)
    ref_norm, ref_pow = _plain_member_readouts(G, pos, labels, parcels, data, C=C, **kw)
    for chunk in (7, 1000, 20000):
        both = parcel_member_readouts(G, pos, labels, parcels, data, chunk_samples=chunk, noise_cov=C, **kw)
        alone = parcel_member_readouts(G, pos, labels, parcels, data, chunk_samples=chunk, **kw)
        powr = parcel_member_readouts(G, pos, labels, parcels, data, chunk_samples=chunk, noise_cov=C,
                                      norms=False, **kw)
        for got, ref in ((both["mean_of_norms"], ref_norm), (alone["mean_of_norms"], ref_norm),
                         (both["debiased_power"], ref_pow), (powr["debiased_power"], ref_pow)):
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
        assert alone["debiased_power"] is None and powr["mean_of_norms"] is None


# ------------------------------------------------------------------ debiased power
def _evoked_inputs(tmp_path, n_epochs, signal_amp=0.0, n=200, n_ch=16, seed=2):
    cfg, prev, G3 = _step_inputs(tmp_path, "three", n=n, n_ch=n_ch)
    rng = np.random.default_rng(seed)
    sfreq, tmin, n_t = 250.0, -0.2, 100                     # 50 baseline samples, 50 after the stimulus
    times = tmin + np.arange(n_t) / sfreq
    A = rng.normal(size=(n_ch, n_ch)) / np.sqrt(n_ch)
    noise = np.einsum("cd,edt->ect", A, rng.normal(size=(n_epochs, n_ch, n_t)))
    q = rng.normal(size=3)
    topo = G3[:, 3 * 17:3 * 17 + 3] @ q                     # one pool source, fixed orientation
    course = np.where(times >= 0, np.sin(2 * np.pi * 10 * times), 0.0)
    sig = signal_amp * topo[:, None] * course[None, :]
    info = mne.create_info([f"E{i + 1}" for i in range(n_ch)], sfreq, "eeg")
    prev["epochs"] = mne.EpochsArray(noise + sig[None], info, tmin=tmin, verbose=False)
    prev["raw"] = None
    cfg["source_space"]["monte_carlo"]["debiased_power"] = {"enabled": True, "baseline": [-0.2, -0.004]}
    return cfg, prev, G3, A @ A.T, sig


def _member_power(G3, cfg, prev, data, C):
    mc = cfg["source_space"]["monte_carlo"]
    labels = monte_carlo_roi._labels_for_pool(cfg, prev, G3.shape[1] // 3)
    parcels = sorted({x for x in labels if x})
    r = parcel_member_readouts(G3, np.asarray(prev["source_coords_mm"]), labels, parcels, data, norms=False,
                               noise_cov=C, n_comp=np.full(G3.shape[1] // 3, 3), n_sources=mc["n_sources"],
                               k=mc["n_draws"], seed=mc["seed"], lambda2=1.0 / 9.0)
    return parcels, r["debiased_power"]


def test_debiased_power_of_noise_alone_averages_to_zero(tmp_path):
    cfg, prev, G3, C_true, _ = _evoked_inputs(tmp_path, n_epochs=300)
    with contextlib.redirect_stdout(io.StringIO()):
        out = monte_carlo_roi.run(cfg, prev)
    D = np.stack([out["roi_power_debiased"][p] for p in out["roi_labels"]])
    # The uncorrected member power of the same data: the floor the correction removes.
    ep = prev["epochs"].get_data()
    flat = ep.transpose(1, 0, 2).reshape(ep.shape[1], -1)
    _, P = _member_power(G3, cfg, prev, flat, np.zeros_like(C_true))
    P = P.reshape(P.shape[0], ep.shape[0], ep.shape[2]).mean(1)
    assert np.abs(D.mean(1)).max() < 0.05 * P.mean(1).min()
    rec = json.loads((tmp_path / "data" / monte_carlo_roi.DEBIASED_RECORD).read_text())
    assert rec["n_epochs"] == 300 and rec["n_baseline_samples_per_epoch"] == 50
    assert rec["is_a_time_series_of_activity"] is False
    saved = json.loads(json.dumps(rec))
    assert saved["baseline_s"] == [-0.2, -0.004]
    assert (tmp_path / "data" / monte_carlo_roi.DEBIASED_FILE).exists()


def test_debiased_power_recovers_a_planted_sources_power(tmp_path):
    cfg, prev, G3, C_true, sig = _evoked_inputs(tmp_path, n_epochs=400, signal_amp=0.6)
    with contextlib.redirect_stdout(io.StringIO()):
        out = monte_carlo_roi.run(cfg, prev)
    parcels = out["roi_labels"]
    D = np.stack([out["roi_power_debiased"][p] for p in parcels])
    post = prev["epochs"].times >= 0
    # Truth: the same member power of the noise-free signal (no noise, nothing to subtract).
    _, Psig = _member_power(G3, cfg, prev, sig, np.zeros_like(C_true))
    truth = Psig[:, post].mean(1)
    got = D[:, post].mean(1)
    np.testing.assert_allclose(got, truth, rtol=0.15, atol=0.05 * truth.max())
    # Uncorrected power carries the noise floor and misses by far more.
    ep = prev["epochs"].get_data()
    flat = ep.transpose(1, 0, 2).reshape(ep.shape[1], -1)
    _, P = _member_power(G3, cfg, prev, flat, np.zeros_like(C_true))
    P = P.reshape(P.shape[0], ep.shape[0], ep.shape[2]).mean(1)[:, post].mean(1)
    assert np.abs(P - truth).max() > 3 * np.abs(got - truth).max()


@pytest.mark.parametrize("change, match", [
    ({"baseline": [-0.2, 0.1]}, "pre-stimulus"),
    ({"baseline": [-0.5, -0.1]}, "not inside the epochs"),
    ({"baseline": [-0.1, -0.2]}, "pre-stimulus"),
    ({"baseline": None}, "pre-stimulus"),
    ({"enabled": "yes"}, "true or false"),
])
def test_debiased_power_refusals_in_the_step(tmp_path, change, match):
    cfg, prev, *_ = _evoked_inputs(tmp_path, n_epochs=10)
    cfg["source_space"]["monte_carlo"]["debiased_power"].update(change)
    with pytest.raises(ValueError, match=match):
        monte_carlo_roi.run(cfg, prev)


def test_debiased_power_refuses_too_short_a_baseline(tmp_path):
    cfg, prev, *_ = _evoked_inputs(tmp_path, n_epochs=2)          # 2 x 50 = 100 < 10 x 16
    with pytest.raises(ValueError, match="at least 10 per channel"):
        monte_carlo_roi.run(cfg, prev)


def test_debiased_power_refuses_continuous_data(tmp_path):
    cfg, prev, *_ = _evoked_inputs(tmp_path, n_epochs=10)
    prev["raw"] = object()                                          # eeg_data cut a continuous recording
    with pytest.raises(ValueError, match="continuous"):
        monte_carlo_roi.run(cfg, prev)


# ------------------------------------------------------------------ configuration
def test_configuration_refusals():
    from source_localization import Pipeline
    with pytest.raises(ValueError, match="readout must be one of"):
        Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "monte_carlo",
                                                    "source_space.monte_carlo.readout": "max"})
    with pytest.raises(ValueError, match="is a Monte Carlo output"):
        Pipeline.from_preset("shell_ellipsoid", **{"source_space.monte_carlo.debiased_power":
                                                    {"enabled": True, "baseline": [-0.1, 0.0]}})
    with pytest.raises(ValueError, match="pre-stimulus"):
        Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "monte_carlo",
                                                    "source_space.monte_carlo.debiased_power":
                                                        {"enabled": True, "baseline": [0.0, 0.1]}})
    # Accepted: the keys are known, and a disabled block needs no baseline.
    Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "monte_carlo",
                                                "source_space.monte_carlo.readout": "vector_mean",
                                                "source_space.monte_carlo.debiased_power": {"enabled": False}})


def test_the_run_record_writes_the_readout_for_monte_carlo_only():
    from source_localization.config import record_defaults
    mc = {"pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "monte_carlo"}}
    record_defaults(mc)
    assert mc["source_space"]["monte_carlo"]["readout"] == DEFAULT_READOUT
    fixed = {"pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "fixed"}}
    record_defaults(fixed)
    assert "monte_carlo" not in fixed["source_space"]
    explicit = {"pipeline": {"source_type": "shell"},
                "source_space": {"source_sampling": "monte_carlo", "monte_carlo": {"readout": "vector_mean"}}}
    record_defaults(explicit)
    assert explicit["source_space"]["monte_carlo"]["readout"] == "vector_mean"
    assert explicit["source_space"]["monte_carlo"]["debiased_power"] == {"enabled": False}
    assert mc["source_space"]["monte_carlo"]["debiased_power"] == {"enabled": False}
    # An explicit null is recorded like an absent section (setdefault would return the None).
    null = {"pipeline": {"source_type": "shell"},
            "source_space": {"source_sampling": "monte_carlo", "monte_carlo": None}}
    record_defaults(null)
    assert null["source_space"]["monte_carlo"] == {"readout": DEFAULT_READOUT, "debiased_power": {"enabled": False}}
    off = {"pipeline": {"source_type": "shell"},
           "source_space": {"source_sampling": "monte_carlo", "monte_carlo": {"debiased_power": None}}}
    record_defaults(off)
    assert off["source_space"]["monte_carlo"]["debiased_power"] == {"enabled": False}
    on = {"pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "monte_carlo", "monte_carlo":
          {"debiased_power": {"enabled": True, "baseline": [-0.1, 0.0]}}}}
    record_defaults(on)
    assert on["source_space"]["monte_carlo"]["debiased_power"] == {"enabled": True, "baseline": [-0.1, 0.0]}
    # The recorded defaults are accepted when the record is read back as a configuration.
    from source_localization import Pipeline
    Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "monte_carlo",
                                                "source_space.monte_carlo": null["source_space"]["monte_carlo"]})


# ------------------------------------------------------------------ study qc
def test_run_status_reads_the_readout(tmp_path):
    for readout in ("mean_of_norms", "vector_mean"):
        d = tmp_path / readout
        d.mkdir()
        _run(d, readout=readout)
        assert run_status(d / "data", ())["mc_readout"] == readout
    d = tmp_path / "dominant"
    d.mkdir()
    _run(d, "dominant")
    assert run_status(d / "data", ())["mc_readout"] == "none"


@pytest.mark.parametrize("record, expected", [
    ({"mc_directions": "three-direction-block-v1", "directions": "three"}, PRE_READOUT),
    ({"mc_directions": "dominant-direction-legacy", "directions": "dominant"}, "none"),
    ({"mc_directions": "three-direction-block-v1", "magnitude_readout": "vector_mean"}, "vector_mean"),
    ({"mc_directions": "none"}, "none"),
    ({"mc_directions": "some-later-tag"}, "unknown"),             # as mc_directions reads it
    ({}, "unknown"),
])
def test_run_status_on_records_made_before(tmp_path, record, expected):
    d = tmp_path / "data"
    d.mkdir()
    (d / DIRECTIONS_FILE).write_text(json.dumps(record))
    st = run_status(d, ())
    assert st["mc_readout"] == expected and st["mc_readout_basis"] == "directions record"


def test_run_status_without_a_record(tmp_path):
    d = tmp_path / "pipeline" / "data"
    d.mkdir(parents=True)
    (d / "config_resolved.yaml").write_text(yaml.safe_dump({"config": {
        "pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "monte_carlo"}}}))
    assert run_status(d, ())["mc_readout"] == "none"        # no record: before 0.9.2, one direction
    (d / "config_resolved.yaml").write_text(yaml.safe_dump({"config": {
        "pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "fixed"}}}))
    assert run_status(d, ())["mc_readout"] is None


def test_the_columns_are_described_and_a_mixed_study_shows():
    from source_localization.study.qc import SubjectMetrics
    from source_localization.study.results_spec import recipe
    assert {"mc_readout", "mc_readout_basis"} <= set(COLUMN_DOCS)
    fields = SubjectMetrics.__dataclass_fields__
    assert "mc_readout" in fields and "mc_readout_basis" in fields
    a = recipe({"config": {"source_space": {"source_sampling": "monte_carlo",
                                            "monte_carlo": {"readout": "mean_of_norms"}}}})
    b = recipe({"config": {"source_space": {"source_sampling": "monte_carlo",
                                            "monte_carlo": {"readout": "vector_mean"}}}})
    old = recipe({"config": {"source_space": {"source_sampling": "monte_carlo", "monte_carlo": {}}}})
    assert a != b and a != old


def _recorded_run(tmp_path, name, mc, record):
    d = tmp_path / name / "pipeline" / "data"
    d.mkdir(parents=True)
    cfg = {"pipeline": {"source_type": "shell"}, "source_space": {"source_sampling": "monte_carlo"}}
    if mc is not None:
        cfg["source_space"]["monte_carlo"] = mc
    (d / "config_resolved.yaml").write_text(yaml.safe_dump({"config": cfg}))
    if record is not None:
        (d / DIRECTIONS_FILE).write_text(json.dumps(record))
    return {"config": cfg}, d


def test_the_recipe_compares_the_effective_readout(tmp_path):
    from source_localization.study.results_spec import recipe
    three = "three-direction-block-v1"
    runs = {
        "0911": ({"n_draws": 100}, {"mc_directions": three}),                     # before the option
        "vm": ({"n_draws": 100, "readout": "vector_mean", "debiased_power": {"enabled": False}},
               {"mc_directions": three, "magnitude_readout": "vector_mean"}),
        "mon": ({"n_draws": 100, "readout": "mean_of_norms", "debiased_power": {"enabled": False}},
                {"mc_directions": three, "magnitude_readout": "mean_of_norms"}),
        "dom_old": ({"n_draws": 100, "directions": "dominant"}, {"mc_directions": "dominant-direction-legacy"}),
        "dom_new": ({"n_draws": 100, "directions": "dominant", "readout": "mean_of_norms",
                     "debiased_power": {"enabled": False}},
                    {"mc_directions": "dominant-direction-legacy", "magnitude_readout": "none"}),
    }
    r = {k: recipe(*_recorded_run(tmp_path, k, mc, rec)) for k, (mc, rec) in runs.items()}
    assert r["0911"] == r["vm"]
    assert r["vm"]["monte_carlo"]["readout"] == "vector_mean"
    assert r["mon"] != r["vm"]
    assert r["dom_old"] == r["dom_new"] and r["dom_new"]["monte_carlo"]["readout"] == "none"
    # Without the data directory the configuration is compared as written.
    assert recipe(_recorded_run(tmp_path, "bare", {"n_draws": 100}, None)[0]) != r["vm"]


def test_a_study_of_old_and_new_vector_mean_runs_is_not_mixed(tmp_path):
    from source_localization.study import results_spec as rs
    from source_localization.study.config import StudyConfig, SubjectInfo
    root = tmp_path / "localization"
    three = "three-direction-block-v1"
    for out_id, mc, rec in (
            ("sub-801", {"n_draws": 100}, {"mc_directions": three}),
            ("sub-802", {"n_draws": 100, "readout": "vector_mean", "debiased_power": {"enabled": False}},
             {"mc_directions": three, "magnitude_readout": "vector_mean"})):
        d = root / "derivatives" / out_id / "pipeline" / "data"
        d.mkdir(parents=True)
        (d / "config_resolved.yaml").write_text(yaml.safe_dump({"source_localization_version": "0.9.11", "config": {
            "pipeline": {"source_type": "shell"},
            "source_space": {"source_sampling": "monte_carlo", "monte_carlo": mc}}}))
        (d / DIRECTIONS_FILE).write_text(json.dumps(rec))
    study = StudyConfig(name="Demo", root_dir=root, subjects=[SubjectInfo("801", tmp_path / "a.set"),
                                                              SubjectInfo("802", tmp_path / "b.set")])
    recipes = rs.collect(study, root / "qc")["recipes"]
    assert len(recipes) == 2
    a, b = recipes.values()
    assert a == b and a["monte_carlo"]["readout"] == "vector_mean"
