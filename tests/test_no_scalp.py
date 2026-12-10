"""The no-scalp ellipsoid (``bem.ellipsoid.layers: brain_skull``), the preset head since 0.9.15.

Pilot Stage A2 (one mouse, simulation): with the thin-film array on the bone, a no-scalp head
localised thalamic sources far better than the preset brain/skull/scalp head, and the reverse when the
simulated head had a scalp. The ellipsoid presets use it since 0.9.15 (Alex 2026-12-10; the real-data
test on the Sentinel ASSR could not tell the heads apart). The code default for a configuration that
leaves ``layers`` out stays ``brain_skull_scalp``, so such a configuration reproduces earlier runs. MNE's
solver takes one or three surfaces, so the bone is built as two half-thickness shells at bone
conductivity; this pins that it is exactly the pilot's hand-made construction.
"""
import contextlib
import io
import json

import mne
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.bem.solution import bone_surfaces
from source_localization.config import Config, check_bem_layers
from source_localization.steps import bem_model, electrode_registration


def _ell(**section):
    return {"pipeline": {"bem_type": "ellipsoid"}, "bem": {"ellipsoid": section}}


# ------------------------------------------------------------------ configuration
ELLIPSOID_PRESETS = ("roi_based_ellipsoid", "shell_ellipsoid", "shell_ellipsoid_extended",
                     "ellipsoid_cartesian", "ellipsoid_cartesian_extended")
#: The 0.9.14 head, as overrides of a current ellipsoid preset (the scalp takes the 0.3 mm default).
SCALP_0914 = {"bem.ellipsoid.layers": "brain_skull_scalp", "bem.ellipsoid.n_layers": 3,
              "bem.ellipsoid.conductivities": [0.33, 0.0042, 0.33], "bem.ellipsoid.skull_thickness_mm": 0.5}


@pytest.mark.parametrize("preset", ELLIPSOID_PRESETS)
def test_ellipsoid_presets_have_no_scalp(preset):
    section = Config.from_preset(preset).to_dict()["bem"]["ellipsoid"]
    assert section["layers"] == "brain_skull" and section["n_layers"] == 2
    assert section["conductivities"] == [0.33, 0.0042] and section["skull_thickness_mm"] == 0.25
    assert "scalp_thickness_mm" not in section


def test_code_default_without_the_key_is_still_three_layers():
    from source_localization.bem.ellipsoid import LAYERS_DEFAULT
    from source_localization.config import _BEM_DEFAULTS
    assert LAYERS_DEFAULT == _BEM_DEFAULTS["ellipsoid"]["layers"] == "brain_skull_scalp"


def test_sphere_presets_keep_their_scalp():
    for preset in ("shell_sphere", "sphere_cartesian"):
        section = Config.from_preset(preset).to_dict()["bem"]["sphere"]
        assert "layers" not in section and section["conductivities"] == [0.33, 0.0042, 0.33]


@pytest.mark.parametrize("section, match", [
    (dict(layers="brain_skull", n_layers=3, conductivities=[0.33, 0.0042, 0.0042]), "two conductivities"),
    (dict(layers="brain_skull", n_layers=3, conductivities=[0.33, 0.0042]), "must agree"),
    (dict(layers="brain_skull", n_layers=2, conductivities=[0.33, 0.0042], scalp_thickness_mm=0.1),
     "no scalp"),
    (dict(layers="skull_only", n_layers=3, conductivities=[0.33, 0.0042, 0.33]), "must be one of"),
])
def test_bad_no_scalp_configs_are_refused(section, match):
    with pytest.raises(ValueError, match=match):
        check_bem_layers(_ell(**section))


def test_layers_is_ellipsoid_only():
    with pytest.raises(ValueError, match="only the ellipsoid"):
        check_bem_layers({"pipeline": {"bem_type": "sphere"},
                          "bem": {"sphere": {"layers": "brain_skull", "conductivities": [0.33, 0.0042]}}})


def test_no_scalp_config_is_accepted():
    check_bem_layers(_ell(layers="brain_skull", n_layers=2, conductivities=[0.33, 0.0042],
                          skull_thickness_mm=0.25))
    check_bem_layers(_ell(layers="brain_skull_scalp", n_layers=3, conductivities=[0.33, 0.0042, 0.33]))


# ------------------------------------------------------------------ bone layer for ensembles
@pytest.mark.parametrize("sigmas, bone", [
    ([0.33, 0.0042, 0.33], [1]),
    ([0.33, 0.0042, 0.0042], [1, 2]),          # no-scalp: both shells are bone
    ([0.33, 0.0042], [1]),
])
def test_bone_surfaces(sigmas, bone):
    assert bone_surfaces(sigmas) == bone


def test_truth_forward_scales_every_bone_shell(monkeypatch):
    from source_localization.validation import head_models
    seen = []
    monkeypatch.setattr(head_models, "_solve_bem", lambda surfs, verbose=False: seen.append(
        [s["sigma"] for s in surfs]) or object())
    bem = {"surfs": [{"sigma": 0.33}, {"sigma": 0.0042}, {"sigma": 0.0042}]}
    head_models.TruthForward(info={"ch_names": []}, bem=bem)._solution(2.0)
    assert seen == [[0.33, 0.0084, 0.0084]]


# ------------------------------------------------------------------ the head model itself
def _bem(tmp_path, **overrides):
    p = Pipeline.from_preset("shell_ellipsoid", **{"outputs.dir": str(tmp_path),
                                                  "outputs.save_intermediate": False, **overrides})
    prev = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for m in (electrode_registration, bem_model):
            prev.update(m.run(p.config, prev))
    return p.config, prev


def test_brain_skull_is_the_pilots_construction_and_cached_as_three_surfaces(tmp_path):
    cfg, a = _bem(tmp_path / "a")                       # the preset head since 0.9.15
    _, b = _bem(tmp_path / "b", **{"bem.ellipsoid.layers": "brain_skull_scalp", "bem.ellipsoid.n_layers": 3,
                                   "bem.ellipsoid.conductivities": [0.33, 0.0042, 0.0042],
                                   "bem.ellipsoid.skull_thickness_mm": 0.125,
                                   "bem.ellipsoid.scalp_thickness_mm": 0.125})
    sa, sb = a["bem"]["surfs"], b["bem"]["surfs"]
    assert [s["sigma"] for s in sa] == [s["sigma"] for s in sb] == [0.33, 0.0042, 0.0042]
    for x, y in zip(sa, sb):
        np.testing.assert_allclose(x["rr"], y["rr"], rtol=0, atol=1e-12)
    assert a["bem_params"]["layers"] == "brain_skull"
    assert (tmp_path / "a" / "bem_cache" / "ellipsoid_3layer.pkl").exists()
    meta = json.loads((tmp_path / "a" / "bem_cache" / "ellipsoid_3layer_params.json").read_text())
    assert meta["n_layers"] == 2 and meta["conductivities"] == [0.33, 0.0042]


def test_the_0914_head_is_reached_by_overrides_and_cached_apart(tmp_path):
    cfg_s, d = _bem(tmp_path / "s", **SCALP_0914)
    assert [s["sigma"] for s in d["bem"]["surfs"]] == [0.33, 0.0042, 0.33]
    assert d["bem_params"]["layers"] == "brain_skull_scalp"
    assert d["bem_params"]["skull_thickness_mm"] == 0.5 and d["bem_params"]["scalp_thickness_mm"] == 0.3
    cfg_n, n = _bem(tmp_path / "n")
    assert bem_model.geometry_signature(cfg_s, d) != bem_model.geometry_signature(cfg_n, n)
    assert not np.allclose(d["bem"]["surfs"][2]["rr"], n["bem"]["surfs"][2]["rr"])


@pytest.mark.slow
def test_a_no_scalp_run_completes(tmp_path):
    """Forward and inverse on the no-scalp head: MNE solves the two equal-conductivity shells, keeps
    every shell source, and the run writes its ROI series."""
    eeg = tmp_path / "x.set"
    ep = mne.EpochsArray(np.random.default_rng(0).normal(size=(2, 30, 250)) * 1e-5,
                         mne.create_info([f"E{i}" for i in range(1, 31)], 250.0, "eeg"), verbose=False)
    mne.export.export_epochs(str(eeg), ep, fmt="eeglab", overwrite=True, verbose=False)
    p = Pipeline.from_preset("shell_ellipsoid")        # no scalp since 0.9.15
    with contextlib.redirect_stdout(io.StringIO()):
        out = p.run(eeg_file=str(eeg), output_dir=str(tmp_path / "run"))
    fwd = out["forward_solution"]["fwd"]
    assert fwd["nsource"] == out["source_space"]["n_sources"]
    assert np.isfinite(fwd["sol"]["data"]).all()
    assert (tmp_path / "run" / "data" / "roi_timeseries_signed.set").exists()


# ------------------------------------------------------------------ study qc tells the heads apart
def _status(tmp_path, preset, **edits):
    import yaml
    from source_localization.study.run_status import run_status
    cfg = Config.from_preset(preset).to_dict()
    for key, value in edits.items():
        if value is None:
            cfg["bem"]["ellipsoid"].pop(key)
        else:
            cfg["bem"]["ellipsoid"][key] = value
    data = tmp_path / "data"
    data.mkdir(parents=True)
    (data / "config_resolved.yaml").write_text(yaml.safe_dump({"config": cfg}))
    return run_status(data), cfg


@pytest.mark.parametrize("preset, edits, layers, recipe_layers", [
    ("shell_ellipsoid", {}, "brain_skull", "brain_skull"),
    ("shell_ellipsoid", {"layers": "brain_skull_scalp"}, "brain_skull_scalp", "brain_skull_scalp"),
    ("shell_ellipsoid", {"layers": None}, "brain_skull_scalp (not recorded)", "brain_skull_scalp"),
    ("shell_sphere", {}, "n/a", None),
])
def test_run_status_and_the_recipe_read_the_layers(tmp_path, preset, edits, layers, recipe_layers):
    from source_localization.study import qc
    from source_localization.study.results_spec import METRIC_DOCS, recipe
    st, cfg = _status(tmp_path, preset, **edits)
    assert st["bem_layers"] == layers
    assert recipe({"config": cfg})["bem_layers"] == recipe_layers
    assert "bem_layers" in METRIC_DOCS and "bem_layers" in qc.SubjectMetrics.__dataclass_fields__


# ------------------------------------------------------------------ --head-model (0.9.15)
@pytest.mark.parametrize("preset", ELLIPSOID_PRESETS)
def test_head_model_scalp_restores_the_0914_section(preset):
    """Every key the 0.9.14 preset's head was built from, and nothing a scalp head refuses or ignores."""
    from source_localization.methods import HEAD_MODEL_KEYS
    section = Config.from_preset(preset)
    section.apply_head_model("scalp")
    ell = section.to_dict()["bem"]["ellipsoid"]
    assert {k: ell.get(k) for k in HEAD_MODEL_KEYS["scalp"]} == {
        "layers": "brain_skull_scalp", "n_layers": 3, "conductivities": [0.33, 0.0042, 0.33],
        "skull_thickness_mm": 0.5, "scalp_thickness_mm": 0.3}
    back = Pipeline.from_preset(preset, head_model="no-scalp").config.to_dict()["bem"]["ellipsoid"]
    assert back == Config.from_preset(preset).to_dict()["bem"]["ellipsoid"]


def test_head_model_is_applied_before_overrides_and_refused_on_spheres():
    p = Pipeline.from_preset("shell_ellipsoid", head_model="scalp", **{"bem.ellipsoid.scalp_thickness_mm": 0.4})
    assert p.config["bem"]["ellipsoid"]["scalp_thickness_mm"] == 0.4
    p = Pipeline.from_bem_source("ellipsoid", "shell", head_model="scalp")
    assert p.config["bem"]["ellipsoid"]["layers"] == "brain_skull_scalp"
    for name in ("scalp", "no-scalp"):
        with pytest.raises(ValueError, match="ellipsoid option"):
            Pipeline.from_preset("shell_sphere", head_model=name)
    with pytest.raises(ValueError, match="must be one of"):
        Pipeline.from_preset("shell_ellipsoid", head_model="no_scalp")


@pytest.mark.parametrize("route", ["preset", "bem_source", "config"])
def test_cli_head_model_reaches_the_config(tmp_path, monkeypatch, route):
    import sys
    import yaml
    from source_localization import cli
    seen = {}
    monkeypatch.setattr(Pipeline, "run", lambda self, **kw: seen.setdefault("config", self.config) and {})
    how = {"preset": ["--preset", "shell_ellipsoid"], "bem_source": ["--bem", "ellipsoid", "--source", "shell"]}
    if route == "config":
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump(Config.from_preset("shell_ellipsoid").to_dict()))
        how["config"] = ["--config", str(path)]
    monkeypatch.setattr(sys, "argv", ["source-localization", "run", *how[route], "--head-model", "scalp",
                                      "--eeg", "x.set", "--output", str(tmp_path / "out")])
    assert cli.main() == 0
    assert seen["config"]["bem"]["ellipsoid"]["layers"] == "brain_skull_scalp"
    assert seen["config"]["bem"]["ellipsoid"]["conductivities"] == [0.33, 0.0042, 0.33]


def test_a_study_file_can_ask_for_the_scalp_head(tmp_path):
    """pipeline.head_model in a study file reaches every subject's pipeline, round-trips, and is checked."""
    from pathlib import Path
    from source_localization.study.config import StudyConfig
    sc = StudyConfig.from_dict({"name": "s", "subjects": [],
                                "pipeline": {"preset": "shell_ellipsoid", "head_model": "scalp"}}, Path("."))
    assert sc.pipeline_head_model == "scalp"
    assert sc.to_dict()["pipeline"]["head_model"] == "scalp"
    assert not [e for e in sc.validate(require_root=False) if "pipeline section" in e]
    bad = StudyConfig.from_dict({"name": "s", "subjects": [],
                                 "pipeline": {"preset": "shell_sphere", "head_model": "scalp"}}, Path("."))
    assert any("ellipsoid option" in e for e in bad.validate(require_root=False))
