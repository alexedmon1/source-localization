"""Options that crashed or were unusable before 0.9.4 (options inventory, section B).

* ``outputs.save_intermediate: false`` also stopped the ROI series and the run's records.
* A preset with ``outputs.dir: null`` run without an output directory raised TypeError.
* ``--visualize`` without ``--spectral`` raised; both raised under Monte Carlo / parcel-subspace sampling
  (no ``stc``); ``run_spectral_analysis()`` said "run the core pipeline first" after it had run.
* A ``roi_based`` config without ``sources_per_roi`` raised KeyError; ``placement_strategy: random`` was
  unseeded.
* Surface head models with a layer count other than three failed mid-run.

The end-to-end runs use the sphere presets on a small synthetic recording (~5 s each).
"""
import mne
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.config import Config, check_bem_layers

CH = [f"E{i}" for i in range(1, 31)]


@pytest.fixture(scope="module")
def eeg_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("eeg") / "x.set"
    rng = np.random.default_rng(0)
    ep = mne.EpochsArray(rng.normal(size=(4, 30, 250)) * 1e-5, mne.create_info(CH, 250.0, "eeg"),
                         verbose=False)
    mne.export.export_epochs(str(path), ep, fmt="eeglab", overwrite=True, verbose=False)
    return path


# ------------------------------------------------------------------ end to end
@pytest.mark.parametrize("preset, overrides, has_snapshot", [
    ("sphere_cartesian", {}, True),
    ("shell_sphere", {"source_space.source_sampling": "monte_carlo",
                      "source_space.monte_carlo.pool_n_shells": 6,
                      "source_space.monte_carlo.pool_points_per_shell": 200,
                      "source_space.monte_carlo.n_draws": 10}, False),
])
def test_no_intermediates_still_writes_the_product_and_visualize_implies_spectral(
        tmp_path, eeg_file, preset, overrides, has_snapshot):
    p = Pipeline.from_preset(preset, **{"outputs.save_intermediate": False, **overrides})
    out = p.run(eeg_file=str(eeg_file), output_dir=str(tmp_path), include_visualization=True)
    d = tmp_path / "data"
    assert (d / "roi_timeseries_signed.set").exists() and (d / "step6_roi_timeseries_signed.pkl").exists()
    assert (d / "step2_interpolated_channels.json").exists()               # a record, not an intermediate
    assert not list(d.glob("step1_*")) and not (d / "step4_forward.pkl").exists()
    assert not list((tmp_path / "figures").glob("step6_*"))                 # QC figures stay gated
    assert "roi_band_power" in out["spectral_analysis"]                     # run because visualize needs it
    assert (tmp_path / "source_activity_snapshot.png").exists() == has_snapshot
    assert list(tmp_path.glob("roi_*_timecourse.png")) and list(tmp_path.glob("roi_*_power.png"))
    if "monte_carlo" in str(overrides):
        assert (d / "monte_carlo_report.json").exists() and (d / "step6_mc_directions.json").exists()
        # the API route after the run: no "run the core pipeline first"
        assert "roi_band_power" in p.run_spectral_analysis()


def test_missing_output_directory_is_a_clear_error(eeg_file):
    p = Pipeline.from_preset("shell_sphere")
    assert p.config["outputs"]["dir"] is None
    with pytest.raises(ValueError, match="No output directory"):
        p.run(eeg_file=str(eeg_file))


def test_spectral_needs_roi_series():
    p = Pipeline.from_preset("shell_sphere")
    with pytest.raises(RuntimeError, match="No ROI series"):
        p.run_spectral_analysis()


# ------------------------------------------------------------------ roi_based
def _roi_cfg(**rb):
    cfg = Config.from_preset("roi_based_ellipsoid").to_dict()
    cfg["source_space"]["roi_based"] = rb
    return cfg


def test_roi_based_without_a_count_says_what_it_needs():
    from source_localization.source_space import roi_based
    with pytest.raises(ValueError, match="sources_per_roi"):
        roi_based.create_source_space(_roi_cfg(), {})


def test_random_placement_is_seeded():
    from source_localization.source_space import roi_based
    cfg = dict(sources_per_roi=2, placement_strategy="random", enforce_lr_symmetry=False)
    a = roi_based.create_source_space(_roi_cfg(**cfg), {})[1]
    b = roi_based.create_source_space(_roi_cfg(**cfg), {})[1]
    c = roi_based.create_source_space(_roi_cfg(seed=1, **cfg), {})[1]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# ------------------------------------------------------------------ head-model layers
@pytest.mark.parametrize("bem, section, match", [
    ("ellipsoid", {"n_layers": 2, "conductivities": [0.3, 0.006]}, "three layers"),
    ("sphere", {"n_layers": 2, "conductivities": [0.3, 0.006]}, "numerical sphere"),
    ("sphere", {"n_layers": 3, "conductivities": [0.3, 0.006]}, "must agree"),
    ("sphere", {"numerical": False, "n_layers": 2, "conductivities": [0.3, 0.006],
                "radii_ratios": [0.5, 0.7, 0.9, 1.0]}, "radii_ratios"),
])
def test_layer_counts_the_builders_cannot_make_are_refused(bem, section, match):
    with pytest.raises(ValueError, match=match):
        check_bem_layers({"pipeline": {"bem_type": bem}, "bem": {bem: section}})


def test_analytic_sphere_takes_other_counts_and_presets_pass():
    check_bem_layers({"pipeline": {"bem_type": "sphere"},
                      "bem": {"sphere": {"numerical": False, "n_layers": 2, "conductivities": [0.3, 0.006],
                                         "radii_ratios": [0.9]}}})
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["bem"]["ellipsoid"]["conductivities"] = [0.3, 0.006]
    cfg["bem"]["ellipsoid"]["n_layers"] = 2
    cfg["bem"]["ellipsoid"].pop("layers")               # the presets are no-scalp (two layers) since 0.9.15
    with pytest.raises(ValueError, match="three layers"):
        Config(cfg)                                     # refused when the config is built, before any step


def test_figure_format_reaches_the_figures(tmp_path, eeg_file):
    """outputs.figure_format was read by the visualization step but in no test (audit item 49,
    found still missing 2026-11-19)."""
    p = Pipeline.from_preset("sphere_cartesian", **{"outputs.save_intermediate": False,
                                                    "outputs.figure_format": "svg", "outputs.figure_dpi": 50})
    p.run(eeg_file=str(eeg_file), output_dir=str(tmp_path), include_visualization=True)
    assert list(tmp_path.glob("roi_*_power.svg")) and list(tmp_path.glob("roi_*_timecourse.svg"))
    assert not list(tmp_path.glob("roi_*.png"))
