"""0.9.12: the supported-set decisions of 2026-11-19 that change no supported result.

Each test checks what a user sees: a refusal and its reason, a warning, the bands a real ``study analyze`` computed,
the file ``study init`` wrote, or a QC column's value.
"""
import argparse
import contextlib
import io
import json
import warnings

import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from source_localization import Pipeline, methods
from source_localization.cli import _get_available_presets, _run_list_command, _run_study_command
from source_localization.config import Config


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ------------------------------------------------------------------ roi_based_sphere withdrawn
def test_roi_based_sphere_is_refused_with_its_own_reason():
    for build in (lambda: Pipeline.from_preset("roi_based_sphere"), lambda: Config.from_preset("roi_based_sphere"),
                  lambda: Config.preset_for("sphere", "roi_based"), lambda: Config.from_bem_source("sphere", "roi_based")):
        with pytest.raises(ValueError, match=r"withdrawn in 0\.9\.12.*median 0\.76, p5-p95 0\.61-0\.91.*178 sources \(Antwerp\)"):
            build()
    assert "roi_based_sphere" not in _get_available_presets()


def test_cli_preset_flag_gives_the_reason(capsys):
    from source_localization.cli import _create_run_parser
    with pytest.raises(SystemExit):
        _create_run_parser().parse_args(["--preset", "roi_based_sphere", "--eeg", "x.set"])
    assert "withdrawn in 0.9.12" in capsys.readouterr().err


def test_the_other_sphere_and_roi_based_presets_still_build():
    Pipeline.from_preset("shell_sphere")
    Pipeline.from_preset("sphere_cartesian")
    assert Config.preset_for("ellipsoid", "roi_based") == "roi_based_ellipsoid"


# ------------------------------------------------------------------ parcel_subspace withdrawn
def test_parcel_subspace_is_refused_when_built():
    with pytest.raises(ValueError, match=r"parcel_subspace' was withdrawn in 0\.9\.12.*near chance"):
        Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "parcel_subspace"})
    cfg = Config.from_preset("ellipsoid_cartesian").to_dict()
    cfg["source_space"]["source_sampling"] = "parcel_subspace"
    with pytest.raises(ValueError, match="withdrawn in 0.9.12"):
        Config(cfg)


def test_pipeline_run_refuses_parcel_subspace_set_after_construction(tmp_path):
    p = Pipeline.from_preset("shell_ellipsoid")
    p.config._config["source_space"]["source_sampling"] = "parcel_subspace"
    with pytest.raises(ValueError, match="withdrawn in 0.9.12"):
        _quiet(p.run, eeg_file=str(tmp_path / "never_read.set"), output_dir=str(tmp_path / "o"))


def test_unknown_sampling_is_refused_with_the_valid_modes():
    with pytest.raises(ValueError, match=r"Unknown source_sampling: 'mc'. Valid: fixed, monte_carlo"):
        Pipeline.from_preset("shell_ellipsoid", **{"source_space.source_sampling": "mc"})


def test_cli_no_longer_offers_parcel_subspace(capsys):
    from source_localization.cli import _create_run_parser
    parser = _create_run_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--preset", "shell_ellipsoid", "--source-sampling", "parcel_subspace", "--eeg", "x"])
    assert "invalid choice: 'parcel_subspace'" in capsys.readouterr().err


# ------------------------------------------------------------------ bem_type checked
def test_tissue_head_model_is_refused_with_its_reason():
    with pytest.raises(ValueError, match="'tissue'.*never had a builder"):
        Pipeline.from_preset("shell_ellipsoid", **{"pipeline.bem_type": "tissue"})


def test_unknown_head_model_is_refused_with_the_valid_list():
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["pipeline"]["bem_type"] = "spheroid"
    with pytest.raises(ValueError, match=r"Unknown pipeline.bem_type: 'spheroid'. Valid: sphere, ellipsoid"):
        Config(cfg)


def test_an_old_records_tissue_section_still_only_warns():
    with pytest.warns(UserWarning, match="bem.tissue has no effect"):
        Pipeline.from_preset("shell_ellipsoid", **{"bem.tissue": {"conductivities": [0.33]}})


# ------------------------------------------------------------------ beamformers experimental
@pytest.mark.parametrize("method", ["LCMV", "DICS"])
def test_beamformers_warn_that_they_are_experimental(method):
    with pytest.warns(UserWarning, match=r"Experimental: outside the 1\.0\.0 supported set"):
        Pipeline.from_preset("shell_ellipsoid", **{"inverse.method": method})


def test_supported_methods_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Config.from_preset("shell_ellipsoid")
        Pipeline.from_preset("shell_ellipsoid", **{"inverse.method": "dSPM"})


def test_list_says_the_beamformers_are_experimental(capsys):
    args = type("A", (), {"presets": False, "methods": True, "atlases": False, "catalogue": False})()
    _run_list_command(args)
    out = capsys.readouterr().out
    block = out[out.index("Inverse methods"):]
    lcmv, dics = block.index("LCMV"), block.index("DICS")
    assert "Experimental" in block[lcmv:dics] and "Experimental" in block[dics:]
    assert "parcel_subspace" not in out[out.index("Source sampling"):out.index("Inverse methods")]


# ------------------------------------------------------------------ study keys
SFREQ = 250.0


def _roi_set(path, freq_hz):
    """A two-ROI signed series with a sine at ``freq_hz`` in ROI_A, written as the pipeline writes it."""
    t = np.arange(int(20 * SFREQ)) / SFREQ
    rng = np.random.default_rng(0)
    data = np.stack([np.sin(2 * np.pi * freq_hz * t), 0.01 * rng.normal(size=t.size)]) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(["ROI_A", "ROI_B"], SFREQ, "eeg"), verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(str(path), raw, fmt="eeglab", overwrite=True, verbose=False)


def _study(tmp_path, extra):
    eeg = tmp_path / "sourcedata" / "a.set"
    eeg.parent.mkdir(parents=True)
    eeg.touch()
    data = {"name": "Demo", "pipeline": {"preset": "roi_based_ellipsoid"},
            "subjects": [{"id": "801", "eeg_file": str(eeg)}],
            "paths": {"localization": str(tmp_path), "analytics": "./analytics", "results": "./results"}, **extra}
    f = tmp_path / "study.yaml"
    f.write_text(yaml.safe_dump(data, sort_keys=False))
    _roi_set(tmp_path / "derivatives" / "sub-801" / "roi_timeseries" / "roi_timeseries_signed.set", 7.0)
    return f


def test_study_analyze_computes_the_studys_own_bands(tmp_path):
    f = _study(tmp_path, {"bands": {"narrow_theta": [6, 8], "beta": [13, 30]}})
    ns = argparse.Namespace(verbose=False, study_command="analyze", config=str(f), bands=None,
                            connectivity=["coherence"], jobs=1, force=False, subjects=None, epoch_length=2.0,
                            band_power_series="component_sum")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _quiet(_run_study_command, ns) == 0
    bp = pd.read_csv(tmp_path / "derivatives" / "sub-801" / "analysis" / "band_power.csv")
    assert sorted(bp["band"].unique()) == ["beta", "narrow_theta"]
    a = bp[bp["roi"] == "ROI_A"].set_index("band")["power_db"]
    assert a["narrow_theta"] > a["beta"] + 20                    # the 7 Hz sine is in the study's own band


def test_analyze_study_api_defaults_to_the_studys_bands(tmp_path):
    from source_localization.study import analyze_study
    from source_localization.study.config import StudyConfig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = StudyConfig.from_yaml(_study(tmp_path, {"bands": {"narrow_theta": [6, 8]}}))
        df = analyze_study(cfg, connectivity_methods=["coherence"])
    assert sorted(df["band"].unique()) == ["narrow_theta"]


def test_study_analyze_bands_flag_selects_among_the_studys_bands(tmp_path, monkeypatch):
    import source_localization.study as study
    f = _study(tmp_path, {"bands": {"narrow_theta": [6, 8], "beta": [13, 30]}})
    seen = {}
    monkeypatch.setattr(study, "analyze_study", lambda **kw: seen.update(kw) or pd.DataFrame({"subject_id": ["801"]}))
    ns = dict(verbose=False, study_command="analyze", config=str(f), connectivity=["coherence"], jobs=1,
              force=False, subjects=None, epoch_length=2.0, band_power_series="component_sum")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert _quiet(_run_study_command, argparse.Namespace(bands=["theta"], **ns)) == 1
    assert "The study's bands: ['narrow_theta', 'beta']" in err.getvalue() and not seen
    assert _quiet(_run_study_command, argparse.Namespace(bands=["narrow_theta"], **ns)) == 0
    assert seen["bands"] == {"narrow_theta": (6.0, 8.0)}
    assert seen["band_power_series"] == "component_sum"           # 0.9.14 (D6): --band-power-series reaches it


def test_unread_study_sections_warn_and_source_analytics_paths_do_not(tmp_path):
    from source_localization.study.config import StudyConfig
    f = _study(tmp_path, {"output": {"save_figures": True}, "analysis": {"depth_weighting": True}})
    with pytest.warns(UserWarning) as rec:
        StudyConfig.from_yaml(f)
    msg = " ".join(str(w.message) for w in rec)
    assert "analysis.depth_weighting" in msg and "output.save_figures" in msg and "paths" not in msg
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        StudyConfig.from_yaml(_study(tmp_path / "b", {}))      # paths.analytics / results: no warning


def test_saved_study_keeps_its_bands_and_writes_no_unread_sections(tmp_path):
    from source_localization.study.config import StudyConfig, SubjectInfo
    eeg = tmp_path / "a.set"
    eeg.touch()
    cfg = StudyConfig(name="Demo", root_dir=tmp_path, subjects=[SubjectInfo("801", eeg)])
    cfg.analysis_config["frequency_bands"] = {"narrow_theta": (6, 8)}
    f = cfg.save_yaml(tmp_path / "study_config.yaml")
    raw = yaml.safe_load(f.read_text())
    assert "analysis" not in raw and "output" not in raw and raw["bands"] == {"narrow_theta": [6, 8]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert StudyConfig.from_yaml(f).bands == {"narrow_theta": (6.0, 8.0)}


def test_an_older_files_analysis_bands_are_used(tmp_path):
    from source_localization.study.config import StudyConfig
    f = tmp_path / "old.yaml"
    f.write_text(yaml.safe_dump({"name": "Old", "subjects": [],
                                 "analysis": {"frequency_bands": {"slow": [1, 3]}}}))
    assert StudyConfig.from_yaml(f).bands == {"slow": (1.0, 3.0)}


def test_study_init_writes_allen32_and_old_files_keep_antwerp(tmp_path):
    from source_localization.study.config import StudyConfig
    (tmp_path / "KO").mkdir()
    (tmp_path / "KO" / "sub-801_rest.set").touch()
    ns = argparse.Namespace(verbose=False, study_command="init", folder=str(tmp_path), name="Demo",
                            participants=None, preset="roi_based_ellipsoid")
    assert _quiet(_run_study_command, ns) == 0
    raw = yaml.safe_load((tmp_path / "study_config.yaml").read_text())
    assert raw["pipeline"]["atlas"] == "allen32"
    cfg = StudyConfig.from_yaml(tmp_path / "study_config.yaml")
    p = Pipeline.from_preset(cfg.pipeline_preset, atlas=cfg.pipeline_atlas)
    assert "allen_labels.nii" in p.config["inputs"]["brain_labels"]
    # A study file without an atlas still runs on the preset's (Antwerp) paths.
    old = tmp_path / "old.yaml"
    old.write_text(yaml.safe_dump({"name": "Old", "subjects": [], "pipeline": {"preset": "roi_based_ellipsoid"}}))
    cfg = StudyConfig.from_yaml(old)
    assert cfg.pipeline_atlas is None
    assert "Atlas_3DRoisLeftRight" in Pipeline.from_preset(cfg.pipeline_preset).config["inputs"]["brain_labels"]


# ------------------------------------------------------------------ study qc: placement, parcel_subspace
def _run_dir(tmp_path, config, version="0.9.11"):
    d = tmp_path / "sub-801" / "pipeline" / "data"
    d.mkdir(parents=True)
    rec = {"config": config}
    if version is not None:
        rec["source_localization_version"] = version
    (d / "config_resolved.yaml").write_text(yaml.safe_dump(rec))
    return tmp_path / "sub-801"


@pytest.mark.parametrize("source, rb, version, expected", [
    ("roi_based", {}, "0.5.1", "legacy"),                     # before 0.9.8 there was only the legacy rule
    ("roi_based", {}, "0.9.11", "contained"),                 # 0.9.8+ record whose block omits the key
    ("roi_based", {}, None, "unknown"),                       # neither a rule nor a version
    ("roi_based", {"placement_rule": "legacy"}, "0.9.9", "legacy"),
    ("roi_based", {"placement_rule": "contained"}, "0.9.9", "contained"),
    ("shell", {}, "0.5.1", "n/a"),
])
def test_qc_placement_column(tmp_path, source, rb, version, expected):
    from source_localization.study.qc import check_consistency, extract_subject_metrics
    cfg = {"pipeline": {"bem_type": "ellipsoid", "source_type": source}, "inverse": {"method": "sLORETA"},
           "source_space": {"roi_based": rb} if rb else {}}
    m = extract_subject_metrics("801", _run_dir(tmp_path, cfg, version))
    assert m.placement == expected
    w = check_consistency(pd.DataFrame([{"subject_id": "801", "placement": m.placement}]))
    assert any("information, not a fault" in x and ": 801" in x for x in w) == (expected == "legacy")


def test_qc_marks_parcel_subspace_runs_withdrawn(tmp_path):
    from source_localization.study.qc import extract_subject_metrics
    cfg = {"pipeline": {"bem_type": "ellipsoid", "source_type": "shell"}, "inverse": {"method": "MNE"},
           "source_space": {"source_sampling": "parcel_subspace"}}
    assert extract_subject_metrics("801", _run_dir(tmp_path, cfg)).source_space_status == "withdrawn"


def test_placement_column_is_described_in_the_results_spec():
    from source_localization.study.results_spec import METRIC_DOCS
    assert "legacy" in METRIC_DOCS["placement"]


def test_recorded_defaults_include_the_placement_rule():
    """record_defaults created the roi_based block without placement_rule, which read as legacy."""
    from source_localization.config import record_defaults
    from source_localization.study.run_status import placement_status
    cfg = Config.from_preset("roi_based_ellipsoid").to_dict()
    cfg["source_space"].pop("roi_based")
    record_defaults(cfg)
    assert cfg["source_space"]["roi_based"]["placement_rule"] == "contained"
    assert placement_status(None, cfg, None)["placement"] == "contained"


# ------------------------------------------------------------------ sphere + roi_based, any config
@pytest.mark.parametrize("build", [
    lambda: Pipeline.from_preset("shell_sphere", **{"pipeline.source_type": "roi_based"}),
    lambda: Pipeline.from_preset("roi_based_ellipsoid", **{"pipeline.bem_type": "sphere"}),
    lambda: Config({**Config.from_preset("roi_based_ellipsoid").to_dict(),
                    "pipeline": {**Config.from_preset("roi_based_ellipsoid").to_dict()["pipeline"],
                                 "bem_type": "sphere"}}),
])
def test_sphere_with_roi_based_is_refused_however_it_is_built(build):
    with pytest.raises(ValueError, match="withdrawn in 0.9.12"):
        build()


# ------------------------------------------------------------------ parcel_subspace runs in qc
def test_parcel_subspace_run_without_a_config_is_found_from_its_operator(tmp_path):
    from source_localization.study.run_status import run_status
    d = tmp_path / "pipeline" / "data"
    d.mkdir(parents=True)
    np.savez(d / "parcel_subspace_operator.npz", operator=np.zeros((2, 2)))
    s = run_status(d)
    assert (s["source_space_status"], s["source_space_basis"]) == ("withdrawn", "parcel-subspace operator file")


def test_qc_advice_for_parcel_subspace_is_about_the_sampling_mode():
    from source_localization.study.qc import check_consistency
    df = pd.DataFrame({"subject_id": ["a", "b"], "source_space_status": ["withdrawn", "withdrawn"],
                       "source_space_basis": ["configuration: parcel_subspace sampling", "configuration"]})
    w = check_consistency(df)
    ps = [x for x in w if "parcel_subspace sampling withdrawn" in x]
    sp = [x for x in w if "source space withdrawn (hybrid" in x]
    assert len(ps) == 1 and ": a" in ps[0] and "monte_carlo or fixed" in ps[0]
    assert len(sp) == 1 and sp[0].endswith(": b")


# ------------------------------------------------------------------ beamformer warning, once
def _experimental(rec):
    return [w for w in rec if "Experimental: outside the 1.0.0 supported set" in str(w.message)]


def test_beamformer_warns_once_per_config_build():
    # A config that already names LCMV (a --config file) and then gets overrides validated twice and warned twice.
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["inverse"]["method"] = "LCMV"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        c = Config(cfg)
        c.apply_overrides({"inverse.snr": 2.0})
        c.apply_overrides({"inverse.beamformer_reg": 0.1})
    assert len(_experimental(rec)) == 1
    with warnings.catch_warnings(record=True) as rec:           # switching method in a later override warns
        warnings.simplefilter("always")
        c.apply_overrides({"inverse.method": "DICS"})
    assert len(_experimental(rec)) == 1 and "DICS" in str(_experimental(rec)[0].message)


def test_validation_setup_warns_once(tmp_path):
    from source_localization.validation import ValidationRunner
    cfg = Config.from_preset("sphere_cartesian").to_dict()
    cfg["inverse"]["method"] = "LCMV"
    # forward-model mismatch: setup builds three Configs from this one (nominal, ground truth, test)
    cfg["validation"] = {"snr_levels": [10], "n_trials": 2, "grid_spacing_mm": 1.0, "regime": "legacy",
                         "forward_model_mismatch": True,
                         "ground_truth_conductivities": [0.33, 0.0084, 0.33]}
    (tmp_path / "v.yaml").write_text(yaml.safe_dump(cfg))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        runner = ValidationRunner(config_path=str(tmp_path / "v.yaml"), output_dir=str(tmp_path / "out"))
        _quiet(runner.setup)
    assert len(_experimental(rec)) == 1


def test_batch_validation_no_longer_offers_lcmv_or_the_withdrawn_preset(capsys):
    from source_localization.validation.batch_runner import BatchValidationRunner
    from source_localization.validation.cli import run_batch_mode
    assert "LCMV" not in BatchValidationRunner.AVAILABLE_METHODS
    assert "roi_based_sphere" not in BatchValidationRunner.AVAILABLE_PRESETS
    args = argparse.Namespace(eeg=__file__, all_presets=True, presets=None, methods=["LCMV"],
                              test_all_sources=False, n_test_sources=None)
    assert run_batch_mode(args, verbose=False) == 1
    assert "no beamformer path" in capsys.readouterr().out


# ------------------------------------------------------------------ bands: cache, stems, malformed
def _fake_connectivity(epochs, method, fmin, fmax):
    n = len(epochs.ch_names)
    return np.full((n, n), float(fmax))           # records the limits it was computed with


def test_changed_bands_are_recomputed_not_reused(tmp_path, monkeypatch, caplog):
    import logging
    from source_localization.study import analysis
    monkeypatch.setattr(analysis, "_compute_connectivity", _fake_connectivity)
    d = tmp_path / "sub"
    _roi_set(d / "roi_timeseries" / "roi_timeseries_signed.set", 70.0)
    analysis.analyze_subject(d, connectivity_methods=["coherence"])                 # defaults
    first = pd.read_csv(d / "analysis" / "band_power.csv")
    assert set(first["band"]) == set(analysis.DEFAULT_BANDS)
    with caplog.at_level(logging.WARNING):
        analysis.analyze_subject(d, bands={"theta": (4, 10), "high_gamma": (65, 80)},
                                 connectivity_methods=["coherence"])
    bp = pd.read_csv(d / "analysis" / "band_power.csv")
    assert set(bp["band"]) == {"theta", "high_gamma"}
    hg = bp[bp["band"] == "high_gamma"]
    assert (hg["fmin"] == 65).all() and (hg["fmax"] == 80).all()
    conn = pd.read_csv(d / "analysis" / "connectivity_coherence_high_gamma.csv", index_col=0)
    assert (conn.values == 80).all()                                              # recomputed at 65-80
    assert "recomputing" in caplog.text
    rec = json.loads((d / "analysis" / "bands.json").read_text())
    assert rec["band_power"]["high_gamma"] == [65.0, 80.0] and rec["connectivity"]["high_gamma"] == [65.0, 80.0]


def test_files_from_before_the_record_with_old_defaults_are_reused(tmp_path, monkeypatch):
    from source_localization.study import analysis
    d = tmp_path / "sub"
    _roi_set(d / "roi_timeseries" / "roi_timeseries_signed.set", 7.0)
    (d / "analysis").mkdir()
    pd.DataFrame([{"roi": "ROI_A", "band": "theta", "fmin": 4, "fmax": 10, "power": 1.0, "power_db": 0.0}]
                 ).to_csv(d / "analysis" / "band_power.csv", index=False)
    out = analysis.analyze_subject(d, connectivity_methods=[])            # defaults, no record: reused
    assert list(out["band_power"]["band"]) == ["theta"]
    out = analysis.analyze_subject(d, bands={"theta": (4, 8)}, connectivity_methods=[])   # not the defaults
    assert float(out["band_power"]["fmax"].iloc[0]) == 8


def test_band_names_with_spaces_get_safe_file_names_and_are_collected(tmp_path, monkeypatch):
    from source_localization.study import analysis
    from source_localization.study.config import StudyConfig
    monkeypatch.setattr(analysis, "_compute_connectivity", _fake_connectivity)
    assert analysis.band_file_stem("Low Gamma") == "low_gamma"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = StudyConfig.from_yaml(_study(tmp_path, {"bands": {"Low Gamma": [30, 55]}}))
        analysis.analyze_study(cfg, connectivity_methods=["coherence"])
    sub = tmp_path / "derivatives" / "sub-801" / "analysis"
    assert (sub / "connectivity_coherence_low_gamma.csv").exists()
    assert not list(sub.glob("* *"))
    assert set(pd.read_csv(sub / "band_power.csv")["band"]) == {"Low Gamma"}
    for name in ("low_gamma", "Low Gamma"):
        m = analysis.collect_connectivity_matrices(cfg, method="coherence", band=name)
        assert list(m) == ["801"] and (m["801"] == 55).all()


@pytest.mark.parametrize("bands", [{"x": [5, 2]}, {"x": "theta"}, {"x": [1, 2, 3]}])
def test_malformed_bands_stop_the_study_at_load(tmp_path, bands):
    from source_localization.study.config import StudyConfig
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump({"name": "S", "subjects": [], "bands": bands}))
    with pytest.raises(ValueError, match="band 'x'"):
        StudyConfig.from_yaml(f)


def test_atlas_none_leaves_it_to_the_preset_everywhere(tmp_path):
    from source_localization.study.batch import create_study_from_folder
    from source_localization.study.config import StudyConfig
    (tmp_path / "a.set").touch()
    assert create_study_from_folder(tmp_path, save_config=False).pipeline_atlas == "allen32"
    assert create_study_from_folder(tmp_path, save_config=False, atlas=None).pipeline_atlas is None
    assert StudyConfig.from_folder(tmp_path, atlas=None).pipeline_atlas is None
