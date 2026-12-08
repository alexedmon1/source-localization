"""D6 (decided 2026-11-19, shipped 0.9.14): the signed series along each source's leadfield direction by default,
and band power from the summed power of each parcel's x/y/z component series, not from one series.

docs/known-issues/SIGNED_ORIENTATION_BAND_POWER.md: under ``per_epoch_variance`` a band-limited source the
background does not favour is read through the background's axis, attenuated until it wins the variance, and then
jumps; and the ``--spectral`` step took band power of the magnitude (a norm, which mixes bands). Here:

* the defaults, their record, and the refusal of unknown values;
* ``roi_component_series`` is exactly the parcel mean of each source's three components (the operator is linear);
* summed component power rises linearly with a planted source's power wherever it points, where the per-epoch
  signed series stays flat and then jumps (the known issue's own verification);
* the spectral step and ``study analyze`` sum the components, fall back to the signed series where a parcel has
  one component, and reproduce the old behaviour exactly with the old option;
* ``study qc`` reads the rule and whether the component series was written;
* ``Pipeline.run`` end to end writes the component file and its record.
"""
import json
import pickle
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from source_localization import Pipeline, config as config_mod
from source_localization.steps import inverse_solution as inv
from source_localization.steps import spectral_analysis
from source_localization.steps.roi_extraction import VECTOR_FILE, roi_component_series
from source_localization.steps.spectral_analysis import compute_band_power, roi_series_for_band_power
from source_localization.study import analysis as study_analysis
from source_localization.study.run_status import PRE_D6_SIGNED, signed_orientation_status
from source_localization.utils.export_set import export_roi_to_set

SFREQ = 250.0


# ------------------------------------------------------------------ defaults and record
def test_defaults_and_their_record(tmp_path):
    assert config_mod.SIGNED_ORIENTATION_DEFAULT == "leadfield"
    assert config_mod.BAND_POWER_SERIES_DEFAULT == "component_sum"
    p = Pipeline.from_preset("shell_ellipsoid")
    assert "signed_orientation" not in p.config["inverse"]          # no preset overrides the default
    rec = p.config.to_dict()
    config_mod.record_defaults(rec)
    assert rec["inverse"]["signed_orientation"] == "leadfield"
    assert rec["spectral"]["band_power_series"] == "component_sum"


@pytest.mark.parametrize("key, value", [("inverse.signed_orientation", "svd"),
                                        ("spectral.band_power_series", "signed")])
def test_unknown_values_are_refused(key, value):
    with pytest.raises(ValueError, match=key.split(".")[1]):
        Pipeline.from_preset("shell_ellipsoid", **{key: value})


def test_old_rule_still_selectable():
    p = Pipeline.from_preset("shell_ellipsoid", **{"inverse.signed_orientation": "per_epoch_variance",
                                                   "spectral.band_power_series": "magnitude"})
    assert p.config["inverse"]["signed_orientation"] == "per_epoch_variance"


# ------------------------------------------------------------------ the component series
def _components(W, norm, epochs_data, n_src):
    """Each source's three components as apply_inverse_to_epoch forms them, epochs concatenated."""
    out = []
    for ep in epochs_data:
        a = W @ ep
        if norm is not None:
            a = a / (norm[:, None] + 1e-10)
        out.append(a.reshape(n_src, 3, -1))
    return np.concatenate(out, axis=2)


@pytest.mark.parametrize("with_norm", [True, False])
def test_component_series_is_the_parcel_mean_of_source_components(with_norm):
    rng = np.random.default_rng(0)
    n_src, n_ch, n_ep, n_t = 9, 12, 3, 50
    W = rng.normal(size=(3 * n_src, n_ch))
    norm = np.abs(rng.normal(size=3 * n_src)) + 0.5 if with_norm else None
    data = rng.normal(size=(n_ep, n_ch, n_t))
    mapping = {"A": [0, 3, 4], "B": [1], "C": [2, 5, 6, 7, 8]}
    vec = roi_component_series({"W": W, "normalizer": norm, "n_comp": 3}, data, mapping)
    comp = _components(W, norm, data, n_src)
    for r, idx in mapping.items():
        assert vec[r].shape == (3, n_ep * n_t) and vec[r].dtype == np.float32
        np.testing.assert_allclose(vec[r], comp[idx].mean(axis=0), rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ the known issue's verification
def test_summed_components_read_a_planted_source_linearly_where_per_epoch_jumps():
    """One source, identity operator (data = activity). Broadband background strongest along x; a 40 Hz source
    along y, swept in amplitude. Summed component power in 30-55 Hz minus the background's rises as the plant's
    power (A**2 / 2) at every amplitude. The per-epoch signed series keeps x while the background wins, so it
    hardly sees the plant (well under half of it at the weakest amplitudes), then flips to y and jumps."""
    rng = np.random.default_rng(1)
    n_ep, n_t = 40, 500
    t = np.arange(n_t) / SFREQ
    bg = rng.normal(size=(n_ep, 3, n_t)) * np.array([1.0, 0.3, 0.3])[None, :, None]
    W = np.eye(3)
    lo, hi = 30.0, 55.0

    def readouts(amp):
        ep = bg.copy()
        ep[:, 1, :] += amp * np.sin(2 * np.pi * 40 * t)[None]
        vec = roi_component_series({"W": W, "normalizer": None, "n_comp": 3}, ep, {"P": [0]})["P"]
        comp_sum = sum(compute_band_power(c, SFREQ, lo, hi) for c in vec)
        signed = np.concatenate([inv.apply_inverse_to_epoch(W, None, e, 1, n_comp=3)[1][0] for e in ep])
        return comp_sum, compute_band_power(signed, SFREQ, lo, hi)

    base_sum, base_signed = readouts(0.0)
    amps = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
    gains_sum, gains_signed = [], []
    for a in amps:
        s, g = readouts(a)
        gains_sum.append(s - base_sum)
        gains_signed.append(g - base_signed)
    for a, g in zip(amps, gains_sum):
        assert g == pytest.approx(a ** 2 / 2, rel=0.15, abs=2e-3)       # linear in the plant's power
    assert all(np.diff(gains_sum) > 0)
    # per-epoch: blind below the threshold (x kept), the whole plant once y wins
    assert gains_signed[0] < 0.5 * amps[0] ** 2 / 2 and gains_signed[1] < 0.5 * amps[1] ** 2 / 2
    assert gains_signed[-1] == pytest.approx(amps[-1] ** 2 / 2, rel=0.15)


# ------------------------------------------------------------------ the spectral step
def _spectral_cfg(tmp_path, series=None):
    cfg = Pipeline.from_preset("shell_ellipsoid").config.to_dict()
    cfg["outputs"]["dir"] = tmp_path
    cfg["outputs"]["save_intermediate"] = False
    if series:
        cfg["spectral"]["band_power_series"] = series
    return cfg


def test_spectral_step_sums_components_and_falls_back_to_signed(tmp_path):
    rng = np.random.default_rng(2)
    n = int(20 * SFREQ)
    vec = {"A": rng.normal(size=(3, n)).astype(np.float32)}
    signed = {"A": rng.normal(size=n), "B": rng.normal(size=n)}
    mag = {k: np.abs(v) for k, v in signed.items()}
    prev = {"roi_labels": ["A", "B"], "roi_stcs": mag, "roi_stcs_magnitude": mag, "roi_stcs_signed": signed,
            "roi_stcs_vector": vec, "sfreq": SFREQ}
    cfg = _spectral_cfg(tmp_path)
    out = spectral_analysis.run(cfg, prev)["roi_band_power"]
    for band, (lo, hi) in cfg["spectral"]["frequency_bands"].items():
        assert out["A"][band] == pytest.approx(sum(compute_band_power(c, SFREQ, lo, hi) for c in vec["A"]))
        assert out["B"][band] == pytest.approx(compute_band_power(signed["B"], SFREQ, lo, hi))
    rec = json.loads((tmp_path / "data" / spectral_analysis.BAND_POWER_SERIES_FILE).read_text())
    assert rec == {"band_power_series": "component_sum",
                   "parcels_by_series": {"components": ["A"], "signed": ["B"]}}


def test_spectral_magnitude_option_is_the_old_readout(tmp_path):
    """Before 0.9.14 the step took band power of previous_outputs['roi_stcs'], the magnitude on fixed sampling."""
    rng = np.random.default_rng(3)
    mag = {"A": np.abs(rng.normal(size=4000)), "B": np.abs(rng.normal(size=4000))}
    prev = {"roi_labels": ["A", "B"], "roi_stcs": mag, "roi_stcs_magnitude": mag,
            "roi_stcs_signed": {k: -v for k, v in mag.items()},
            "roi_stcs_vector": {k: np.vstack([v, v, v]) for k, v in mag.items()}, "sfreq": SFREQ}
    cfg = _spectral_cfg(tmp_path, "magnitude")
    out = spectral_analysis.run(cfg, prev)["roi_band_power"]
    for band, (lo, hi) in cfg["spectral"]["frequency_bands"].items():
        for r in mag:
            assert out[r][band] == compute_band_power(mag[r], SFREQ, lo, hi)        # exactly


def test_one_direction_parcels_read_their_signed_series():
    prev = {"roi_labels": ["A"], "roi_stcs": {"A": np.ones(5)}, "roi_stcs_signed": {"A": np.arange(5.0)},
            "roi_stcs_vector": {"A": np.arange(5.0)[None]}}                  # (1, n): one component
    kind, rows = roi_series_for_band_power(prev)["A"]
    assert kind == "signed" and np.array_equal(rows[0], np.arange(5.0))


# ------------------------------------------------------------------ study analyze
def _subject(tmp_path, vec=None):
    rng = np.random.default_rng(4)
    n = int(30 * SFREQ)
    signed = {f"P{i}": rng.normal(size=n) for i in range(3)}
    d = tmp_path / "sub"
    (d / "pipeline" / "data").mkdir(parents=True)
    (d / "roi_timeseries").mkdir()
    export_roi_to_set(signed, SFREQ, d / "roi_timeseries" / "roi_timeseries_signed.set")
    if vec is not None:
        with open(d / "pipeline" / "data" / VECTOR_FILE, "wb") as fh:
            pickle.dump(vec, fh)
    return d, signed


BANDS = {"theta": (4, 10), "Low Gamma": (30, 55)}


def test_study_analyze_sums_components(tmp_path):
    rng = np.random.default_rng(5)
    vec = {"P0": rng.normal(size=(3, int(30 * SFREQ))).astype(np.float32),
           "P1": rng.normal(size=(3, int(30 * SFREQ))).astype(np.float32)}          # P2 has none
    d, signed = _subject(tmp_path, vec)
    df = study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[])["band_power"]
    raw = mne.io.read_raw_eeglab(str(d / "roi_timeseries" / "roi_timeseries_signed.set"), verbose=False)
    by_hand = study_analysis._compute_band_power(raw.get_data(), SFREQ, raw.ch_names, BANDS, False,
                                                 components=vec)
    pd.testing.assert_frame_equal(df.reset_index(drop=True), by_hand)
    assert set(df[df.roi == "P2"].series) == {"signed"} and set(df[df.roi == "P0"].series) == {"components"}
    # a component parcel's power is the sum of its components' (the mean PSD in the band, as for one series)
    one = study_analysis._compute_band_power(np.asarray(vec["P0"], float), SFREQ, ["x", "y", "z"], BANDS, False)
    for band in BANDS:
        assert df[(df.roi == "P0") & (df.band == band)].power.item() == pytest.approx(
            one[one.band == band].power.sum())
    rec = json.loads((d / "analysis" / study_analysis.BANDS_RECORD).read_text())
    assert rec["band_power_series"] == "component_sum" and rec["band_power_from"] == "components where available"


def test_study_analyze_signed_option_is_the_old_readout_and_switching_recomputes(tmp_path):
    rng = np.random.default_rng(6)
    vec = {f"P{i}": rng.normal(size=(3, int(30 * SFREQ))).astype(np.float32) for i in range(3)}
    d, _ = _subject(tmp_path, vec)
    old = study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[],
                                         band_power_series="signed")["band_power"]
    raw = mne.io.read_raw_eeglab(str(d / "roi_timeseries" / "roi_timeseries_signed.set"), verbose=False)
    before = study_analysis._compute_band_power(raw.get_data(), SFREQ, raw.ch_names, BANDS, False)
    pd.testing.assert_frame_equal(old.drop(columns="series").reset_index(drop=True),
                                  before.drop(columns="series"))
    assert set(old.series) == {"signed"}
    new = study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[])["band_power"]
    assert set(new.series) == {"components"}                                  # recomputed, not reused
    assert not np.allclose(new.power, old.power)


def test_study_analyze_recomputes_a_record_from_before_0914(tmp_path):
    """A bands.json without the series key was made from the signed series; asked for components, it is redone."""
    rng = np.random.default_rng(7)
    vec = {f"P{i}": rng.normal(size=(3, int(30 * SFREQ))).astype(np.float32) for i in range(3)}
    d, _ = _subject(tmp_path, vec)
    study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[], band_power_series="signed")
    f = d / "analysis" / study_analysis.BANDS_RECORD
    rec = json.loads(f.read_text())
    rec.pop("band_power_series"), rec.pop("band_power_from")
    f.write_text(json.dumps(rec))
    df = study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[])["band_power"]
    assert set(df.series) == {"components"}
    # asked for signed again, the pre-0.9.14 record is current and is reused
    f.write_text(json.dumps(rec))
    pd.read_csv(d / "analysis" / "band_power.csv").assign(power=-1.0).to_csv(d / "analysis" / "band_power.csv",
                                                                            index=False)
    reused = study_analysis.analyze_subject(d, bands=BANDS, connectivity_methods=[], band_power_series="signed")
    assert (reused["band_power"].power == -1.0).all()


# ------------------------------------------------------------------ study qc
def test_run_status_reads_the_rule(tmp_path):
    from source_localization.steps.inverse_solution import STANDARDISATION_FILE
    free = {"inverse": {"method": "sLORETA"}, "pipeline": {"source_type": "cartesian"}}
    assert signed_orientation_status(tmp_path, free) == {"signed_orientation": PRE_D6_SIGNED,
                                                         "component_series": "none"}
    rec_cfg = {**free, "inverse": {"method": "sLORETA", "signed_orientation": "per_epoch_variance"}}
    assert signed_orientation_status(tmp_path, rec_cfg)["signed_orientation"] == "per_epoch_variance"
    (tmp_path / STANDARDISATION_FILE).write_text(json.dumps({"orientation": "free", "signed_orientation": "leadfield"}))
    (tmp_path / VECTOR_FILE).write_bytes(b"")
    assert signed_orientation_status(tmp_path, free) == {"signed_orientation": "leadfield",
                                                         "component_series": "written"}
    mc = {**free, "source_space": {"source_sampling": "monte_carlo"}}
    assert signed_orientation_status(tmp_path / "none", mc)["signed_orientation"] == "n/a"
    assert signed_orientation_status(tmp_path / "none", None)["signed_orientation"] == "unknown"


def test_recipe_compares_the_effective_rule():
    from source_localization.study.results_spec import recipe
    old = {"config": {"inverse": {"method": "sLORETA"}, "pipeline": {"source_type": "cartesian"}}}
    explicit = {"config": {"inverse": {"method": "sLORETA", "signed_orientation": "per_epoch_variance"},
                           "pipeline": {"source_type": "cartesian"}}}
    new = {"config": {"inverse": {"method": "sLORETA", "signed_orientation": "leadfield"},
                      "pipeline": {"source_type": "cartesian"}}}
    assert recipe(old)["signed_orientation"] == recipe(explicit)["signed_orientation"] == "per_epoch_variance"
    assert recipe(new)["signed_orientation"] == "leadfield"


# ------------------------------------------------------------------ end to end
def test_pipeline_writes_the_component_series_and_its_records(tmp_path):
    rng = np.random.default_rng(8)
    ch = [f"E{i}" for i in range(1, 31)]
    ep = mne.EpochsArray(rng.normal(size=(3, 30, 250)) * 1e-5, mne.create_info(ch, SFREQ, "eeg"), verbose=False)
    mne.export.export_epochs(str(tmp_path / "x.set"), ep, fmt="eeglab", overwrite=True, verbose=False)
    p = Pipeline.from_preset("sphere_cartesian", atlas="allen32")
    p.run(eeg_file=str(tmp_path / "x.set"), output_dir=str(tmp_path / "out"))
    data = tmp_path / "out" / "data"
    with open(data / VECTOR_FILE, "rb") as fh:
        vec = pickle.load(fh)
    roi = p.step_outputs["roi_extraction"]
    assert set(vec) == set(roi["roi_labels"])
    # the component series agrees with the per-source components the inverse step forms
    op = p.step_outputs["inverse_solution"]["inverse_operator"]
    comp = _components(op["W"], op["normalizer"], p.step_outputs["eeg_data"]["epochs"].get_data(),
                       op["W"].shape[0] // 3)
    for r, idx in roi["roi_source_mapping"].items():
        np.testing.assert_allclose(vec[r], comp[idx].mean(axis=0), rtol=1e-4, atol=1e-6 * np.abs(comp).max())
    rec = json.loads((data / "step5_inverse_standardisation.json").read_text())
    assert rec["signed_orientation"] == "leadfield"
    resolved = (data / "config_resolved.yaml").read_text()
    assert "signed_orientation: leadfield" in resolved and "band_power_series: component_sum" in resolved
    bp = p.run_spectral_analysis()["roi_band_power"]
    lo, hi = p.config["spectral"]["frequency_bands"]["theta"]
    r = roi["roi_labels"][0]
    assert bp[r]["theta"] == pytest.approx(sum(compute_band_power(c, SFREQ, lo, hi) for c in vec[r]), rel=1e-6)
    assert json.loads((data / spectral_analysis.BAND_POWER_SERIES_FILE).read_text())["parcels_by_series"] == {
        "components": roi["roi_labels"]}
