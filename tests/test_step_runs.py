"""The step ``run()`` functions, checked for their numbers (options inventory, section E).

Until 0.9.7 ``inverse_solution.run`` and ``roi_extraction.run`` were reached only by smoke tests
that check files exist (``test_outputs_postprocessing.py``), the spectral step had none, and the
``parcel_subspace_roi`` step was never run. Here:

* **inverse_solution.run** through ``Pipeline.run`` on a ``.set`` file whose channels are stored in
  reverse order, each epoch carrying one noise-free source from the run's own forward. sLORETA and
  eLORETA place a single noise-free source exactly, so the magnitude peak must be that source at
  every sample, and the signed series must follow its waveform. This covers file loading, channel
  reordering, the average reference of data and leadfield, the operator and the epoch loop at once.
  dSPM and MNE place no single source exactly; their run() is checked against the operator applied to the
  file read and referenced by hand, and for common-mode invariance and linearity (2026-11-18).
* **roi_extraction.run** against the label volume read independently, the per-ROI mean, the
  ``.set`` export, ``merge_bilateral`` (the real loop, not a copy) and ``include_categories``.
* **spectral_analysis**: band power is the integral of the Welch PSD over the band, so a sine of
  amplitude A gives A^2 / 2 in the band that holds it.
* **parcel_subspace_roi** end to end: the saved operator applied to the recording reproduces the
  written series, and its channel order is the registration's.

Small synthetic recordings on the sphere presets, a few seconds per run.
"""
import json
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.steps import roi_extraction, spectral_analysis
from source_localization.steps.spectral_analysis import compute_band_power
from source_localization.utils.atlas import get_true_affine

CH = [f"E{i}" for i in range(1, 31)]
SFREQ = 250.0
N_EP, N_T = 4, 250
PKG = Path(__import__("source_localization").__file__).parent


def _write_set(path, data, ch_names):
    ep = mne.EpochsArray(data, mne.create_info(list(ch_names), SFREQ, "eeg"), verbose=False)
    mne.export.export_epochs(str(path), ep, fmt="eeglab", overwrite=True, verbose=False)
    return path


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    """sphere_cartesian on random data: the forward, epochs and source outputs to build on."""
    root = tmp_path_factory.mktemp("base")
    rng = np.random.default_rng(0)
    eeg = _write_set(root / "noise.set", rng.normal(size=(N_EP, 30, N_T)) * 1e-5, CH)
    p = Pipeline.from_preset("sphere_cartesian", atlas="allen32")   # Antwerp labels too few of its 80 sources
    p.run(eeg_file=str(eeg), output_dir=str(root / "out"))
    return p


# ------------------------------------------------------------------ inverse_solution.run
@pytest.fixture(scope="module")
def single_source_file(base_run, tmp_path_factory):
    """One noise-free source per epoch, from the forward's own columns, channels stored reversed."""
    fwd = base_run.step_outputs["forward_solution"]["fwd"]
    G = fwd["sol"]["data"]
    rows = list(fwd["sol"]["row_names"])
    n_src = G.shape[1] // 3
    assert G.shape[1] == 3 * n_src                                     # free orientation
    rng = np.random.default_rng(1)
    truths = rng.choice(n_src, size=N_EP, replace=False)
    data = np.zeros((N_EP, len(rows), N_T))
    waves = rng.normal(size=(N_EP, N_T))
    for e, k in enumerate(truths):
        q = rng.normal(size=3)
        q /= np.linalg.norm(q)
        topo = G[:, 3 * k:3 * k + 3] @ q
        data[e] = np.outer(topo, waves[e])
    data *= 1e-5 / np.abs(data).max()
    rev = rows[::-1]
    path = _write_set(tmp_path_factory.mktemp("src") / "single.set", data[:, ::-1, :], rev)
    return path, truths, G


@pytest.mark.parametrize("method", ["sLORETA", "eLORETA"])
def test_inverse_run_places_a_noise_free_source_exactly(base_run, single_source_file, tmp_path, method):
    path, truths, G0 = single_source_file
    p = Pipeline.from_preset("sphere_cartesian", atlas="allen32", **{"inverse.method": method})
    p.run(eeg_file=str(path), output_dir=str(tmp_path))
    fwd = p.step_outputs["forward_solution"]["fwd"]
    np.testing.assert_allclose(fwd["sol"]["data"], G0)              # same forward as the one simulated
    assert p.step_outputs["eeg_data"]["epochs"].ch_names == list(fwd["sol"]["row_names"])

    inv = p.step_outputs["inverse_solution"]
    mag, signed = inv["stc_magnitude"].data, inv["stc_signed"].data
    n_t = mag.shape[1] // N_EP
    assert mag.shape[0] == len(p.step_outputs["forward_solution"]["source_coords_mm"])
    for e, k in enumerate(truths):
        sl = slice(e * n_t, (e + 1) * n_t)
        strong = mag[:, sl].max(axis=0) > 0.01 * mag[:, sl].max()
        assert (mag[:, sl].argmax(axis=0)[strong] == k).all(), f"epoch {e}: truth {k} not the peak"
        # The signed series of the true source follows the field's time course (sign is per epoch).
        field = p.step_outputs["eeg_data"]["epochs"].get_data()[e]
        wave = field[np.abs(field).sum(axis=1).argmax()]
        assert abs(np.corrcoef(signed[k, sl], wave)[0, 1]) > 0.999

    rec = json.loads((tmp_path / "data" / "step5_inverse_standardisation.json").read_text())
    assert rec["method"] == method


def _file_in_forward_order(path, rows):
    """The recording as stored, put in the forward's row order and average-referenced by hand,
    independently of the eeg_data step."""
    raw = mne.read_epochs_eeglab(str(path), verbose=False)
    data = raw.get_data()[:, [raw.ch_names.index(c) for c in rows], :]
    return data - data.mean(axis=1, keepdims=True)


@pytest.mark.parametrize("method", ["dSPM", "MNE"])
def test_inverse_run_matches_the_operator_applied_by_hand(base_run, single_source_file, tmp_path, method):
    """dSPM and MNE place no single source exactly, so their run() path is checked against its parts
    (audit 2026-11-18, item 14): the operator applied to the file read, reordered and referenced
    independently gives run()'s series, a common-mode signal added to every channel changes nothing,
    and doubling the data doubles both series."""
    from source_localization.steps.inverse_solution import apply_inverse_to_epoch, compute_inverse_operator
    path, truths, _ = single_source_file
    p = Pipeline.from_preset("sphere_cartesian", atlas="allen32", **{"inverse.method": method})
    p.run(eeg_file=str(path), output_dir=str(tmp_path / "a"))
    fwd = p.step_outputs["forward_solution"]["fwd"]
    rows = list(fwd["sol"]["row_names"])
    inv = p.step_outputs["inverse_solution"]
    mag, signed = inv["stc_magnitude"].data, inv["stc_signed"].data

    data = _file_in_forward_order(path, rows)
    np.testing.assert_allclose(p.step_outputs["eeg_data"]["epochs"].get_data(), data,
                               atol=1e-6 * np.abs(data).max())
    cfg = p.config["inverse"]
    W, normalizer, n_comp = compute_inverse_operator(
        fwd, method=method, snr=cfg["snr"], lambda2=cfg["lambda2"], depth=cfg.get("depth_weighting", 0.0),
        verbose=False)
    n_src = W.shape[0] // n_comp
    n_t = data.shape[2]
    # The default signed series (0.9.14, D6) projects every epoch on each source's leadfield direction, signs
    # aligned within its parcel; the directions come from the forward and the labels, as the step forms them.
    from source_localization.steps.inverse_solution import leadfield_directions
    from source_localization.steps.monte_carlo_roi import _labels_for_pool
    prev = {k: v for out in p.step_outputs.values() for k, v in out.items()}
    dirs = leadfield_directions(fwd, _labels_for_pool(p.config, prev, n_src))
    for e in range(data.shape[0]):
        m, s = apply_inverse_to_epoch(W, normalizer, data[e], n_src, n_comp=n_comp, fixed_dirs=dirs)
        sl = slice(e * n_t, (e + 1) * n_t)
        np.testing.assert_allclose(mag[:, sl], m, rtol=1e-4, atol=1e-6 * np.abs(m).max())
        np.testing.assert_allclose(signed[:, sl], s, rtol=1e-4, atol=1e-6 * np.abs(s).max())

    # A common-mode signal on every channel is removed by the average reference.
    raw = mne.read_epochs_eeglab(str(path), verbose=False)
    x = raw.get_data()
    common = 3 * np.abs(x).max() * np.sin(np.linspace(0, 20, x.shape[2]))
    f = _write_set(tmp_path / "double_common.set", 2 * x + common, raw.ch_names)   # both at once: 2x, plus common mode
    q = Pipeline.from_preset("sphere_cartesian", atlas="allen32", **{"inverse.method": method})
    q.run(eeg_file=str(f), output_dir=str(tmp_path / "b"))
    out = q.step_outputs["inverse_solution"]
    np.testing.assert_allclose(out["stc_magnitude"].data, 2 * mag, rtol=1e-3, atol=1e-4 * np.abs(mag).max())
    np.testing.assert_allclose(out["stc_signed"].data, 2 * signed, rtol=1e-3, atol=1e-4 * np.abs(signed).max())


# ------------------------------------------------------------------ roi_extraction.run
def _roi_inputs(base_run, rng):
    """The base run's per-source outputs, with source series we know."""
    prev = {}
    for name in ("forward_solution", "source_space", "inverse_solution"):
        prev.update(base_run.step_outputs[name])
    prev.update(base_run.step_outputs["forward_solution"])            # restricted arrays win
    n = len(prev["source_coords_mm"])
    mag = np.abs(rng.normal(size=(n, 20)))
    sig = rng.normal(size=(n, 20))
    prev["stc_magnitude"] = mne.VolSourceEstimate(mag, [np.arange(n)], 0, 1 / SFREQ, subject="mouse")
    prev["stc_signed"] = mne.VolSourceEstimate(sig, [np.arange(n)], 0, 1 / SFREQ, subject="mouse")
    prev["stc"] = prev["stc_magnitude"]
    return prev, mag, sig


def _cfg(base_run, out, **roi):
    cfg = base_run.config.to_dict()
    cfg["outputs"]["dir"] = out
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    cfg["roi"] = {**(cfg.get("roi") or {}), **roi}
    return cfg


def test_roi_extraction_assigns_by_label_and_averages(base_run, tmp_path):
    prev, mag, sig = _roi_inputs(base_run, np.random.default_rng(2))
    cfg = _cfg(base_run, tmp_path)
    out = roi_extraction.run(cfg, prev)

    # Every source lands in one parcel, and a source inside a labelled voxel lands in that label.
    nii = nib.load(PKG / cfg["inputs"]["brain_labels"])
    labels = nii.get_fdata()
    names = {int(k): v["name"] for k, v in
             json.loads((PKG / cfg["inputs"]["roi_mapping"]).read_text())["rois"].items()}
    vox = np.rint(nib.affines.apply_affine(np.linalg.inv(get_true_affine(nii)),
                                           prev["source_coords_mm"])).astype(int)
    owner = {}
    for roi, idx in out["roi_source_mapping"].items():
        for i in idx:
            assert i not in owner, f"source {i} in two parcels"
            owner[i] = roi
    inside = 0
    for i, v in enumerate(vox):
        if np.all(v >= 0) and np.all(v < labels.shape) and labels[tuple(v)] > 0:
            assert owner[i] == names[int(labels[tuple(v)])]
            inside += 1
    assert inside > 0.2 * len(vox)

    for roi, idx in out["roi_source_mapping"].items():
        np.testing.assert_allclose(out["roi_stcs_magnitude"][roi], mag[idx].mean(axis=0))
        np.testing.assert_allclose(out["roi_stcs_signed"][roi], sig[idx].mean(axis=0))

    # The .set holds the same series, in the same ROI order, up to its unit scaling.
    raw = mne.io.read_raw_eeglab(tmp_path / "data" / "roi_timeseries_signed.set", preload=True,
                                 verbose=False)
    want = np.array([out["roi_stcs_signed"][r] for r in raw.ch_names])
    got = raw.get_data()
    scale = (got * want).sum() / (want ** 2).sum()
    np.testing.assert_allclose(got, scale * want, atol=1e-6 * np.abs(got).max())
    assert set(raw.ch_names) == set(out["roi_labels"])


def test_roi_extraction_merge_bilateral_and_categories(base_run, tmp_path):
    prev, mag, sig = _roi_inputs(base_run, np.random.default_rng(3))
    plain = roi_extraction.run(_cfg(base_run, tmp_path / "a"), prev)
    m = plain["roi_source_mapping"]
    base = next(r[:-2] for r in sorted(m) if r.endswith("_L") and r[:-2] + "_R" in m)

    merged = roi_extraction.run(_cfg(base_run, tmp_path / "b", merge_bilateral=[base]), prev)
    union = sorted(m[base + "_L"] + m[base + "_R"])
    assert sorted(merged["roi_source_mapping"][base]) == union
    assert base + "_L" not in merged["roi_labels"] and base + "_R" not in merged["roi_labels"]
    np.testing.assert_allclose(merged["roi_stcs_signed"][base], sig[union].mean(axis=0))
    for r in plain["roi_labels"]:                                       # the rest is untouched
        if r not in (base + "_L", base + "_R"):
            assert merged["roi_source_mapping"][r] == m[r]

    cfg = _cfg(base_run, tmp_path / "c", include_categories=["cortical"])
    mapping = json.loads((PKG / cfg["inputs"]["roi_mapping"]).read_text())
    cortical = {mapping["rois"][str(i)]["name"] for i in mapping["categories"]["cortical"]}
    cort = roi_extraction.run(cfg, prev)
    assert cort["roi_labels"] and set(cort["roi_labels"]) <= cortical


def test_roi_extraction_refuses_misaligned_sources(base_run, tmp_path):
    prev, _, _ = _roi_inputs(base_run, np.random.default_rng(4))
    prev["source_coords_mm"] = prev["source_coords_mm"][1:]
    with pytest.raises(ValueError, match="Source count mismatch"):
        roi_extraction.run(_cfg(base_run, tmp_path), prev)


# ------------------------------------------------------------------ spectral
def test_band_power_is_the_integrated_psd():
    t = np.arange(int(60 * SFREQ)) / SFREQ
    for f, a in ((10.0, 2.0), (40.0, 0.5)):
        x = a * np.sin(2 * np.pi * f * t)
        assert compute_band_power(x, SFREQ, f - 3, f + 3) == pytest.approx(a ** 2 / 2, rel=0.02)
        assert compute_band_power(x, SFREQ, f + 10, f + 20) < 1e-3 * a ** 2


def test_spectral_run_puts_each_rhythm_in_its_band(base_run, tmp_path):
    cfg = base_run.config.to_dict()
    cfg["outputs"]["dir"] = tmp_path
    (tmp_path / "data").mkdir()
    (tmp_path / "figures").mkdir()
    bands = cfg["spectral"]["frequency_bands"]
    t = np.arange(int(20 * SFREQ)) / SFREQ
    roi = {}
    for name, (lo, hi) in bands.items():
        roi[name] = np.sin(2 * np.pi * (lo + hi) / 2 * t)
    out = spectral_analysis.run(cfg, {"roi_stcs": roi, "roi_labels": list(roi), "sfreq": SFREQ})
    for name in bands:
        powers = out["roi_band_power"][name]
        assert max(powers, key=powers.get) == name
        assert powers[name] == pytest.approx(0.5, rel=0.05)
    assert (tmp_path / "data" / "step7_band_power.pkl").exists()


# ------------------------------------------------------------------ parcel_subspace_roi
def test_parcel_subspace_step_end_to_end(tmp_path, monkeypatch):
    # Withdrawn in 0.9.12; the step stays (finished runs, direct tests), so the withdrawal is lifted here.
    from source_localization import methods
    monkeypatch.setattr(methods, "WITHDRAWN_SAMPLING", {})
    rng = np.random.default_rng(5)
    eeg = _write_set(tmp_path / "x.set", rng.normal(size=(N_EP, 30, N_T))[:, ::-1] * 1e-5, CH[::-1])
    p = Pipeline.from_preset("shell_sphere", **{
        "source_space.source_sampling": "parcel_subspace",
        "source_space.monte_carlo.pool_n_shells": 6,
        "source_space.monte_carlo.pool_points_per_shell": 200})
    p.run(eeg_file=str(eeg), output_dir=str(tmp_path / "out"))
    d = tmp_path / "out" / "data"
    out = p.step_outputs["parcel_subspace_roi"]
    assert "inverse_solution" not in p.step_outputs and "roi_extraction" not in p.step_outputs

    op = np.load(d / "parcel_subspace_operator.npz")
    assert list(op["channels"]) == CH                                 # the registration's order
    epochs = p.step_outputs["eeg_data"]["epochs"]
    X = epochs.get_data().transpose(1, 0, 2).reshape(30, -1)
    Y = op["operator"] @ X
    comp_parcel = list(op["component_parcel"])
    for parcel in out["roi_labels"]:
        rows = [i for i, c in enumerate(comp_parcel) if c == parcel]
        np.testing.assert_allclose(out["roi_stcs_signed"][parcel], Y[rows[0]])
        np.testing.assert_allclose(out["roi_stcs_magnitude"][parcel],
                                   np.sqrt((Y[rows] ** 2).sum(axis=0)))
    report = json.loads((d / "parcel_subspace_report.json").read_text())
    assert report["parcels"] == out["roi_labels"]
    raw = mne.io.read_raw_eeglab(d / "roi_timeseries_signed.set", verbose=False)
    assert raw.ch_names == out["roi_labels"]


# ------------------------------------------------------------------ 2026-11-18 audit, items 35 and 46
def test_roi_extraction_records_the_parcels_it_leaves_out(base_run, tmp_path):
    """Item 35: parcels without sources were dropped from the output with a printed line only."""
    prev, _, _ = _roi_inputs(base_run, np.random.default_rng(5))
    cfg = _cfg(base_run, tmp_path)
    out = roi_extraction.run(cfg, prev)
    rec = json.loads((tmp_path / "data" / "step6_roi_coverage.json").read_text())
    names = {v["name"] for v in json.loads((PKG / cfg["inputs"]["roi_mapping"]).read_text())["rois"].values()
             if v["name"] not in ("Background", "Exterior")}
    assert sorted(rec["parcels_without_sources"]) == sorted(names - set(out["roi_labels"]))
    assert rec["n_parcels"] == len(names)
    assert rec["sources_per_parcel"] == {r: len(i) for r, i in out["roi_source_mapping"].items()}
    assert rec["parcels_without_sources"] == out["rois_without_sources"]


@pytest.fixture(scope="module")
def one_source_file(base_run, tmp_path_factory):
    """One source, the same 40 Hz course in every epoch, plus 1% sensor noise (full-rank covariance)."""
    fwd = base_run.step_outputs["forward_solution"]["fwd"]
    G, rows = fwd["sol"]["data"], list(fwd["sol"]["row_names"])
    rng = np.random.default_rng(7)
    n_ep, k = 30, int(G.shape[1] // 3 // 2)
    q = np.array([0.0, 0.0, 1.0])
    topo = G[:, 3 * k:3 * k + 3] @ q
    t = np.arange(N_T) / SFREQ
    data = np.array([np.outer(topo, np.sin(2 * np.pi * 40 * t + rng.uniform(0, 0.3))) for _ in range(n_ep)])
    data += 0.01 * np.abs(data).max() * rng.normal(size=data.shape)
    data *= 1e-5 / np.abs(data).max()
    path = _write_set(tmp_path_factory.mktemp("bf") / "one.set", data, rows)
    return path, k


@pytest.mark.parametrize("method", ["LCMV", "DICS"])
def test_beamformers_run_through_the_step_and_find_one_source(one_source_file, tmp_path, method):
    """Item 46: neither beamformer was executed by any test. Through Pipeline.run on a recording with one
    source: LCMV gives one averaged epoch, DICS one power value per source written as CSV, and both put
    the peak on (or next to) the true source."""
    path, k = one_source_file
    p = Pipeline.from_preset("sphere_cartesian", atlas="allen32", **{"inverse.method": method})
    p.run(eeg_file=str(path), output_dir=str(tmp_path))
    inv = p.step_outputs["inverse_solution"]
    mag = inv["stc_magnitude"].data
    coords = p.step_outputs["forward_solution"]["source_coords_mm"]
    assert mag.shape[0] == len(coords) and np.isfinite(mag).all()
    assert mag.shape[1] == (N_T if method == "LCMV" else 1)
    peak = int(np.argmax(mag.mean(axis=1)))
    assert np.linalg.norm(coords[peak] - coords[k]) <= 1.5, (peak, k)   # within about a grid step
    if method == "DICS":
        assert (tmp_path / "data" / "roi_power_signed.csv").exists()
    else:
        assert (tmp_path / "data" / "roi_timeseries_signed.set").exists()
    assert not np.iscomplexobj(mag) and not np.iscomplexobj(inv["stc_signed"].data)


def test_a_beamformers_complex_dtype_is_taken_as_real_and_a_real_imaginary_part_refused():
    """MNE picks the max-power orientation with np.linalg.eig on a non-Hermitian 3x3 and does not cast
    back, and numpy 2.5 made eig always return complex128 (2.4 returned float64 when every eigenvalue was
    real). So from numpy 2.5 LCMV's source estimate is complex with a zero imaginary part, which numpy
    2.5 then refuses to take a percentile of -- it crashed the step while writing its figure. The dtype
    is dropped, a real imaginary part is not."""
    from source_localization.steps.inverse_solution import _real_beamformer_data
    real = np.array([[1.0, -2.0], [3.0, 4.0]])
    assert _real_beamformer_data(real, "LCMV") is real
    out = _real_beamformer_data(real + 0j, "LCMV")
    assert not np.iscomplexobj(out) and np.array_equal(out, real)
    with pytest.raises(ValueError, match="real imaginary part"):
        _real_beamformer_data(real + 1e-3j, "LCMV")
