"""The no-scalp ellipsoid (``bem.ellipsoid.layers: brain_skull``) next to the three-layer default.

Pilot Stage A2 (one mouse, simulation): with the thin-film array on the bone, a no-scalp head
localised thalamic sources far better than the preset brain/skull/scalp head, and the reverse when the
simulated head had a scalp. The three-layer head stays the default (MS1's results); the no-scalp one
is an option. MNE's solver takes one or three surfaces, so the bone is built as two half-thickness
shells at bone conductivity; this pins that it is exactly the pilot's hand-made construction.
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
def test_default_is_three_layers_and_presets_do_not_name_layers():
    for preset in ("roi_based_ellipsoid", "shell_ellipsoid", "ellipsoid_cartesian"):
        assert "layers" not in Config.from_preset(preset).to_dict()["bem"]["ellipsoid"]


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
    cfg, a = _bem(tmp_path / "a", **{"bem.ellipsoid.layers": "brain_skull", "bem.ellipsoid.n_layers": 2,
                                     "bem.ellipsoid.conductivities": [0.33, 0.0042],
                                     "bem.ellipsoid.skull_thickness_mm": 0.25})
    _, b = _bem(tmp_path / "b", **{"bem.ellipsoid.conductivities": [0.33, 0.0042, 0.0042],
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


def test_default_head_is_unchanged(tmp_path):
    _, d = _bem(tmp_path)
    assert [s["sigma"] for s in d["bem"]["surfs"]] == [0.33, 0.0042, 0.33]
    assert d["bem_params"]["layers"] == "brain_skull_scalp"
    assert d["bem_params"]["skull_thickness_mm"] == 0.5 and d["bem_params"]["scalp_thickness_mm"] == 0.3


@pytest.mark.slow
def test_a_no_scalp_run_completes(tmp_path):
    """Forward and inverse on the no-scalp head: MNE solves the two equal-conductivity shells, keeps
    every shell source, and the run writes its ROI series."""
    eeg = tmp_path / "x.set"
    ep = mne.EpochsArray(np.random.default_rng(0).normal(size=(2, 30, 250)) * 1e-5,
                         mne.create_info([f"E{i}" for i in range(1, 31)], 250.0, "eeg"), verbose=False)
    mne.export.export_epochs(str(eeg), ep, fmt="eeglab", overwrite=True, verbose=False)
    p = Pipeline.from_preset("shell_ellipsoid", **{
        "bem.ellipsoid.layers": "brain_skull", "bem.ellipsoid.n_layers": 2,
        "bem.ellipsoid.conductivities": [0.33, 0.0042], "bem.ellipsoid.skull_thickness_mm": 0.25})
    with contextlib.redirect_stdout(io.StringIO()):
        out = p.run(eeg_file=str(eeg), output_dir=str(tmp_path / "run"))
    fwd = out["forward_solution"]["fwd"]
    assert fwd["nsource"] == out["source_space"]["n_sources"]
    assert np.isfinite(fwd["sol"]["data"]).all()
    assert (tmp_path / "run" / "data" / "roi_timeseries_signed.set").exists()
