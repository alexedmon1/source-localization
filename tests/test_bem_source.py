"""--bem X --source Y names a preset; it no longer reads a separate default config (0.9.2)."""
import pytest

from source_localization import Pipeline
from source_localization.config import Config


@pytest.mark.parametrize("bem, source, preset", [
    ("ellipsoid", "surface", "ellipsoid_surface"),
    ("ellipsoid", "cartesian", "ellipsoid_cartesian"),
    ("ellipsoid", "volumetric", "ellipsoid_cartesian"),
    ("ellipsoid", "shell", "shell_ellipsoid"),
    ("ellipsoid", "roi_based", "roi_based_ellipsoid"),
    ("ellipsoid", "hybrid", "ellipsoid_hybrid"),
    ("sphere", "surface", "sphere_surface"),
    ("sphere", "cartesian", "sphere_cartesian"),
    ("sphere", "shell", "shell_sphere"),
    ("sphere", "roi_based", "roi_based_sphere"),
])
def test_pair_resolves_to_its_base_preset(bem, source, preset):
    assert Config.preset_for(bem, source) == preset
    cfg = Config.from_bem_source(bem, source).to_dict()
    ref = Config.from_preset(preset).to_dict()
    cfg.pop("provenance"); ref.pop("provenance")
    assert cfg == ref


def test_anatomical_surface_gets_sloreta_fixed():
    # default_config.yaml gave dSPM with orientation forced to free here
    inv = Config.from_bem_source("ellipsoid", "surface").to_dict()["inverse"]
    assert inv["method"] == "sLORETA" and inv["orientation"] == "fixed"


def test_unknown_pair_raises_with_the_available_pairs():
    with pytest.raises(ValueError, match="Available pairs"):
        Config.preset_for("sphere", "hybrid")


def test_provenance_says_how_it_was_built():
    prov = Pipeline.from_bem_source("ellipsoid", "shell").config.to_dict()["provenance"]
    assert prov == {"config_source": "bem_source", "preset": "shell_ellipsoid"}


def test_overrides_create_missing_sections():
    p = Pipeline.from_preset("shell_ellipsoid", **{"source_space.monte_carlo.n_draws": 7,
                                                    "inverse.snr": 5.0})
    c = p.config.to_dict()
    assert c["source_space"]["monte_carlo"]["n_draws"] == 7 and c["inverse"]["snr"] == 5.0
