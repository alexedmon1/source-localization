"""Interpolated channels are found from the EEGLAB record *and* the data, and dropped from both sides.

eeg-preprocess restores removed channels by spherical-spline interpolation. A
restored channel carries no information of its own, yet the inverse gave it a
leadfield row for its own position. 1.0.0 drops such channels from the data and
the leadfield by default (``forward.interpolated_channels: drop``).
"""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest
from scipy.io import savemat

from source_localization.config import Config
from source_localization.steps import eeg_data, forward_solution
from source_localization.steps.inverse_solution import _check_channel_alignment
from source_localization.utils import interpolated_channels as ic

N_CH = 12
NAMES = [f"E{i + 1}" for i in range(N_CH)]


def _signals(n=N_CH, n_times=4000, seed=0):
    return np.random.default_rng(seed).normal(size=(n, n_times))


def _interpolate(X, k, seed=1, removed=()):
    """Replace channel k by an affine combination of the good channels, as spherical splines do.

    EEGLAB's pop_interp builds every removed channel from the channels that were
    not removed, so ``removed`` (and k) are left out of the combination.
    """
    src = [j for j in range(len(X)) if j != k and j not in removed]
    w = np.random.default_rng(seed).random(len(src))
    w /= w.sum()
    X = X.copy()
    X[k] = w @ X[src]
    return X


# --- the residual test ------------------------------------------------------------------------

def test_interpolated_channel_fits_and_real_ones_do_not():
    X = _interpolate(_signals(), 2)
    r = ic.linear_residuals(X, NAMES, exclude=["E3"])
    assert r["E3"] < 1e-10
    assert min(v for k, v in r.items() if k != "E3") > 0.5


def test_average_reference_does_not_make_a_real_channel_look_interpolated():
    """Under an average reference every channel is minus the sum of the others.

    An unconstrained fit would therefore confirm any single listed channel. The
    weights of that identity sum to -(n-1), so the affine fit rejects it.
    """
    X = _signals()
    X -= X.mean(axis=0, keepdims=True)
    r = ic.linear_residuals(X, NAMES, exclude=["E5"])
    assert r["E5"] > 0.5

    y, A = X[4], np.delete(X, 4, axis=0).T     # what the unconstrained fit would say
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    assert np.linalg.norm(y - A @ coef) / np.linalg.norm(y) < 1e-10


def test_interpolated_then_average_referenced_is_still_found():
    X = _interpolate(_signals(), 4)
    X -= X.mean(axis=0, keepdims=True)
    assert ic.linear_residuals(X, NAMES, exclude=["E5"])["E5"] < 1e-10


def test_two_interpolated_channels_cannot_vouch_for_each_other():
    X = _interpolate(_interpolate(_signals(), 1, seed=2, removed=[6]), 6, seed=3, removed=[1])
    r = ic.linear_residuals(X, NAMES, exclude=["E2", "E7"])
    assert r["E2"] < 1e-10 and r["E7"] < 1e-10
    assert min(v for k, v in r.items() if k not in ("E2", "E7")) > 0.5


# --- reading the EEGLAB record ------------------------------------------------------------------

def _write_set(path, chan_labels, removed_labels):
    chanlocs = np.array([(lab,) for lab in chan_labels], dtype=[("labels", object)])
    removed = np.array([(lab,) for lab in removed_labels], dtype=[("labels", object)])
    chaninfo = {"removedchans": removed}
    savemat(str(path), {"chanlocs": chanlocs, "chaninfo": chaninfo, "nbchan": len(chan_labels),
                        "trials": 1, "pnts": 1}, appendmat=False)
    return path


def test_record_lists_removed_channels_that_are_back_in_the_file(tmp_path):
    p = _write_set(tmp_path / "x.set", NAMES, ["initialReference", "E2", "E15"])
    restored, removed = ic.read_restored_channels(p)
    assert removed == ["initialReference", "E2", "E15"]
    assert restored == ["E2"]                   # the reference and an absent channel are not restored


def test_single_removed_channel_reads_as_a_list(tmp_path):
    p = _write_set(tmp_path / "x.set", NAMES, ["E3"])
    assert ic.read_restored_channels(p)[0] == ["E3"]


# --- the EEG step -------------------------------------------------------------------------------

def _epochs(X):
    info = mne.create_info(NAMES, 250.0, "eeg")
    return mne.EpochsArray(X.reshape(N_CH, 4, -1).transpose(1, 0, 2), info, verbose=False)


def _config(tmp_path, **forward):
    return {"forward": {"average_reference": True, **forward},
            "outputs": {"dir": str(tmp_path), "save_intermediate": True}}


@pytest.fixture
def listed(monkeypatch):
    """Pretend the EEGLAB record lists the given channels as removed and restored."""
    def set_(labels):
        monkeypatch.setattr(ic, "read_restored_channels",
                            lambda path: (list(labels), ["initialReference", *labels]))
    return set_


def test_drop_removes_confirmed_channels_and_records_them(tmp_path, listed):
    listed(["E3", "E9"])                        # E9 is listed but real: kept
    ep = _epochs(_interpolate(_signals(), 2, removed=[8]))
    excluded, report = eeg_data.handle_interpolated_channels(ep, _config(tmp_path), "x.set")
    assert excluded == ["E3"]
    assert report["not_confirmed"] == ["E9"]
    assert "E3" not in ep.ch_names and "E9" in ep.ch_names and len(ep.ch_names) == N_CH - 1
    saved = json.loads((tmp_path / "data" / "step2_interpolated_channels.json").read_text())
    assert saved["mode"] == "drop" and saved["excluded_channels"] == ["E3"]


def test_keep_detects_but_leaves_the_data(tmp_path, listed):
    listed(["E3"])
    ep = _epochs(_interpolate(_signals(), 2))
    excluded, report = eeg_data.handle_interpolated_channels(
        ep, _config(tmp_path, interpolated_channels="keep"), "x.set")
    assert excluded == [] and report["confirmed"] == ["E3"] and len(ep.ch_names) == N_CH


def test_unlisted_dependent_channel_is_reported_not_dropped(tmp_path, listed):
    listed([])
    ep = _epochs(_interpolate(_signals(), 2))
    excluded, report = eeg_data.handle_interpolated_channels(ep, _config(tmp_path), "x.set")
    assert excluded == [] and "E3" in report["unlisted_dependent"]


def test_unreadable_record_drops_nothing(tmp_path):
    ep = _epochs(_interpolate(_signals(), 2))
    excluded, report = eeg_data.handle_interpolated_channels(
        ep, _config(tmp_path), tmp_path / "missing.set")
    assert excluded == [] and report["record"] == "unavailable"


def test_bad_mode_is_refused_before_loading(tmp_path):
    cfg = _config(tmp_path, interpolated_channels="ignore")
    cfg["inputs"] = {"eeg_file": __file__}
    with pytest.raises(ValueError, match="interpolated_channels"):
        eeg_data.run(cfg, {"info": mne.create_info(NAMES, 250.0, "eeg")})


def test_config_default_is_drop():
    assert Config.from_preset("roi_based_ellipsoid")["forward"]["interpolated_channels"] == "drop"


# --- the forward step ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def geometry():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(N_CH, 3))
    v[:, 2] = np.abs(v[:, 2]) + 0.5
    pos = 0.009 * v / np.linalg.norm(v, axis=1, keepdims=True)
    info = mne.create_info(NAMES, 250.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(NAMES, pos)), coord_frame="head"))
    sphere = mne.make_sphere_model(r0=(0, 0, 0), head_radius=0.01, verbose=False)
    src = mne.setup_volume_source_space(pos=2.0, sphere=(0, 0, 0, 0.007), exclude=1.0, verbose=False)
    coords = src[0]["rr"][src[0]["vertno"]] * 1000
    return info, sphere, src, coords


def _forward(geometry, excluded):
    import tempfile
    info, sphere, src, coords = geometry
    out_dir = tempfile.mkdtemp()
    (__import__("pathlib").Path(out_dir) / "data").mkdir()
    cfg = {"pipeline": {"bem_type": "sphere", "source_type": "cartesian"},
           "forward": {"eeg": True, "meg": False, "mindist": 0.0, "average_reference": True},
           "outputs": {"dir": out_dir, "save_intermediate": False}}
    out = forward_solution.run(cfg, {"info": info, "src": src, "bem": sphere,
                                     "source_coords_mm": coords, "excluded_channels": excluded})
    return out["fwd"]


def test_forward_drops_the_same_rows_and_references_over_the_rest(geometry):
    full = _forward(geometry, [])
    dropped = _forward(geometry, ["E3", "E9"])
    keep = [i for i, n in enumerate(NAMES) if n not in ("E3", "E9")]
    assert dropped["sol"]["row_names"] == [NAMES[i] for i in keep]
    assert dropped["info"]["ch_names"] == [NAMES[i] for i in keep]
    G, Gd = dropped["sol"]["data"], dropped["_orig_sol"]
    for M in (G, Gd):
        assert np.abs(M.mean(axis=0)).max() < 1e-12 * np.abs(M).max()

    # Same physics: the kept rows, re-referenced over the kept channels.
    Gf = full["sol"]["data"][keep]
    np.testing.assert_allclose(G, Gf - Gf.mean(axis=0, keepdims=True), atol=1e-12 * np.abs(G).max())


def test_forward_keeps_the_solver_tag_when_rows_are_dropped(geometry):
    from source_localization.bem.solution import TAG_KEY, check_forward
    fwd = _forward(geometry, ["E3"])
    assert TAG_KEY in fwd
    check_forward(fwd)


def test_dropped_data_and_forward_align(geometry, tmp_path, listed):
    listed(["E3"])
    ep = _epochs(_interpolate(_signals(), 2))
    excluded, _ = eeg_data.handle_interpolated_channels(ep, _config(tmp_path), "x.set")
    _check_channel_alignment(_forward(geometry, excluded), ep)
    with pytest.raises(ValueError, match="does not match"):
        _check_channel_alignment(_forward(geometry, []), ep)
