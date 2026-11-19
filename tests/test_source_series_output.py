"""The per-source series is written only on request (0.9.9).

``step5_stc_*.pkl`` and ``source_timeseries_*.set`` were ~80% of a fixed-sampling run's disk (FORGE 829:
251 of 312 MB; 1.09 TB across the E drive) and nothing downstream read them: source-analytics works from
the ROI series, and study qc only took five amplitude numbers from them. Now:

* by default neither file is written, and ``step5_source_summary.json`` carries qc's five numbers;
* ``outputs.save_source_series: true`` (CLI ``--save-source-series``) writes both, for debugging;
* ``skip_roi_extraction`` writes them, because the series is then the run's only output;
* study qc reads the summary, and falls back to the pickles for runs made before 0.9.9.
"""
import json
import pickle

import mne
import numpy as np
import pytest
import yaml

from source_localization import Pipeline
from source_localization import cli
from source_localization.study.qc import extract_subject_metrics

CH = [f"E{i}" for i in range(1, 31)]
SERIES_FILES = ("step5_stc_signed.pkl", "step5_stc_magnitude.pkl",
                "source_timeseries_signed.set", "source_timeseries_magnitude.set")


@pytest.fixture(scope="module")
def eeg_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("eeg") / "x.set"
    rng = np.random.default_rng(0)
    ep = mne.EpochsArray(rng.normal(size=(4, 30, 250)) * 1e-5, mne.create_info(CH, 250.0, "eeg"),
                         verbose=False)
    mne.export.export_epochs(str(path), ep, fmt="eeglab", overwrite=True, verbose=False)
    return path


def _run(eeg_file, out, skip_roi=False, **overrides):
    p = Pipeline.from_preset("sphere_cartesian", **{"outputs.output_variants": "both", **overrides})
    p.run(eeg_file=str(eeg_file), output_dir=str(out), skip_roi_extraction=skip_roi)
    return p


def _recorded(out):
    return yaml.safe_load((out / "data" / "config_resolved.yaml").read_text())["config"]["outputs"]


@pytest.fixture(scope="module")
def default_run(eeg_file, tmp_path_factory):
    out = tmp_path_factory.mktemp("default") / "pipeline"        # the layout study qc reads
    return out, _run(eeg_file, out)


def test_default_writes_no_per_source_series(default_run):
    out, p = default_run
    data = out / "data"
    for name in SERIES_FILES:
        assert not (data / name).exists(), name
    # The products are still there, and the series still exists in memory for the API.
    assert (data / "roi_timeseries_signed.set").exists()
    assert (data / "step6_roi_timeseries_signed.pkl").exists()
    assert p.step_outputs["inverse_solution"]["stc_signed"].data.shape[0] > 0
    assert _recorded(out)["save_source_series"] is False


def test_summary_holds_the_magnitude_series_statistics(default_run):
    out, p = default_run
    s = json.loads((out / "data" / "step5_source_summary.json").read_text())
    mag = p.step_outputs["inverse_solution"]["stc_magnitude"].data
    assert s["series"] == "magnitude"
    assert (s["n_sources"], s["n_times"]) == mag.shape
    for key, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std),
                    ("median", np.median)):
        assert s[f"amp_{key}"] == pytest.approx(float(fn(mag)), rel=1e-12, abs=0), key


def test_qc_reads_the_summary_and_matches_the_old_pickle_path(default_run, eeg_file, tmp_path):
    """Same five numbers from the summary (0.9.9) as from a magnitude pickle (runs before it)."""
    out, _ = default_run
    new = extract_subject_metrics("s1", out.parent)
    _run(eeg_file, tmp_path / "pipeline", **{"outputs.save_source_series": True})
    (tmp_path / "pipeline" / "data" / "step5_source_summary.json").unlink()  # a pre-0.9.9 run
    old = extract_subject_metrics("s1", tmp_path)
    for key in ("stc_n_sources", "stc_n_times", "stc_amp_min", "stc_amp_max", "stc_amp_mean",
                "stc_amp_std", "stc_amp_median"):
        a, b = getattr(new, key), getattr(old, key)
        assert a is not None and b is not None, key
        assert a == pytest.approx(b, rel=1e-6), key


def test_save_source_series_writes_both_files_with_the_run_series(eeg_file, tmp_path):
    p = _run(eeg_file, tmp_path, **{"outputs.save_source_series": True})
    data = tmp_path / "data"
    for name in SERIES_FILES:
        assert (data / name).exists(), name
    with open(data / "step5_stc_signed.pkl", "rb") as f:
        stored = pickle.load(f)
    np.testing.assert_array_equal(stored.data, p.step_outputs["inverse_solution"]["stc_signed"].data)
    assert _recorded(tmp_path)["save_source_series"] is True


def test_skip_roi_extraction_keeps_the_series(eeg_file, tmp_path):
    """Without ROI extraction the per-source series is the run's only output."""
    _run(eeg_file, tmp_path, skip_roi=True)
    assert (tmp_path / "data" / "step5_stc_signed.pkl").exists()
    assert not (tmp_path / "data" / "step6_roi_timeseries_signed.pkl").exists()
    assert _recorded(tmp_path)["save_source_series"] is True


def test_cli_flag_reaches_the_config(monkeypatch):
    seen = {}

    def capture(preset, atlas=None, **overrides):
        seen.update(overrides)
        raise RuntimeError("stop before running")

    monkeypatch.setattr(cli.Pipeline, "from_preset", staticmethod(capture))
    args = cli._create_run_parser().parse_args(["--preset", "sphere_cartesian", "--eeg", "x.set",
                                                "--output", "o", "--save-source-series"])
    cli._run_pipeline(args)
    assert seen.get("outputs.save_source_series") is True
    args = cli._create_run_parser().parse_args(["--preset", "sphere_cartesian", "--eeg", "x.set",
                                                "--output", "o"])
    seen.clear()
    cli._run_pipeline(args)
    assert "outputs.save_source_series" not in seen
