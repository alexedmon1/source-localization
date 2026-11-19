"""The surface source spaces, their presets and fixed/loose orientation are withdrawn (0.9.10).

docs/known-issues/SURFACE_WITHDRAWN.md says why. Each test pins one place a surface run could start.
"""
import pytest

from source_localization import Pipeline
from source_localization.cli import _get_available_presets
from source_localization.config import Config
from source_localization.methods import (SOURCE_SPACES, WITHDRAWN_ORIENTATIONS, WITHDRAWN_PRESETS,
                                         WITHDRAWN_SOURCE_SPACES, default_of)
from source_localization.steps import source_space

SURFACE_PRESETS = ("ellipsoid_surface", "ellipsoid_surface_anatomical", "sphere_surface")


@pytest.mark.parametrize("preset", SURFACE_PRESETS)
def test_withdrawn_preset_names_the_reason(preset):
    assert WITHDRAWN_PRESETS[preset] == "surface"
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        Config.from_preset(preset)
    assert preset not in _get_available_presets()


@pytest.mark.parametrize("surface_method", [None, "anatomical", "icosphere"])
def test_a_surface_config_is_refused_when_built(surface_method):
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["pipeline"]["source_type"] = "surface"
    if surface_method:
        cfg["source_space"]["surface"] = {"method": surface_method}
    with pytest.raises(ValueError, match="SURFACE_WITHDRAWN"):
        Config(cfg)


def test_the_step_refuses_a_dict_config_that_skipped_validation():
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["pipeline"]["source_type"] = "surface"
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        source_space.run(cfg, {})


@pytest.mark.parametrize("orientation", ["fixed", "loose", "FIXED"])
def test_fixed_and_loose_orientation_are_refused(orientation):
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        Pipeline.from_preset("shell_ellipsoid", **{"inverse.orientation": orientation})


@pytest.mark.parametrize("orientation", [None, "free"])
def test_free_and_unset_orientation_still_build(orientation):
    Pipeline.from_preset("shell_ellipsoid", **{"inverse.orientation": orientation})


def test_vocabulary():
    assert "surface" not in SOURCE_SPACES and "surface" in WITHDRAWN_SOURCE_SPACES
    assert set(WITHDRAWN_ORIENTATIONS) == {"fixed", "loose"}
    assert default_of(SOURCE_SPACES) == "roi_based"
    # The reasons point at the alternatives, and none of them offers the surface back.
    for reason in WITHDRAWN_SOURCE_SPACES.values():
        assert "Available source spaces: cartesian, shell" in reason
    assert not any(p in _get_available_presets() for p in WITHDRAWN_PRESETS)


@pytest.mark.parametrize("override", [{"pipeline.source_type": "surface"}, {"pipeline.source_type": "hybrid"},
                                      {"inverse.orientation": "loose"}])
def test_an_override_cannot_bring_a_withdrawn_choice_back(override):
    # Overrides used to be applied after the config was validated.
    cfg = Config.from_preset("shell_ellipsoid")
    with pytest.raises(ValueError, match="withdrawn"):
        cfg.apply_overrides(override)


# Every other way in (found verifying 0.9.10, 2026-11-19: each refused, none was tested).
def _cli(monkeypatch, capsys, argv):
    import sys
    from source_localization import cli
    monkeypatch.setattr(Pipeline, "run", lambda self, **kw: pytest.fail("a withdrawn surface run started"))
    monkeypatch.setattr(sys, "argv", ["source-localization", "run", *argv, "--eeg", "x.set"])
    try:
        code = cli.main()
    except SystemExit as e:                     # argparse refuses before main returns
        code = e.code
    return code, capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--bem", "ellipsoid", "--source", "surface"],
                                  ["--preset", "sphere_surface"],
                                  ["--preset", "roi_based_ellipsoid", "--source", "surface"]])
def test_the_cli_refuses_with_the_reason(monkeypatch, capsys, argv):
    code, err = _cli(monkeypatch, capsys, argv)
    assert code != 0 and ("withdrawn" in err or "--source" in err)


def test_the_cli_refuses_a_surface_config_file(monkeypatch, capsys, tmp_path):
    import yaml
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    cfg["pipeline"]["source_type"] = "surface"
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        Config.from_file(str(tmp_path / "s.yaml"))
    code, err = _cli(monkeypatch, capsys, ["--config", str(tmp_path / "s.yaml")])
    assert code != 0 and "withdrawn in 0.9.10" in err


@pytest.mark.parametrize("bem", ["ellipsoid", "sphere"])
def test_the_bem_source_pair_is_refused(bem):
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        Config.from_bem_source(bem, "surface")


def test_a_study_override_naming_the_surface_is_refused():
    with pytest.raises(ValueError, match="withdrawn in 0.9.10"):
        Pipeline.from_preset("roi_based_ellipsoid", **{"pipeline.source_type": "surface"})


def test_the_validation_runners_offer_no_withdrawn_preset():
    from source_localization.validation.batch_runner import BatchValidationRunner
    assert set(BatchValidationRunner.AVAILABLE_PRESETS) <= set(_get_available_presets())
