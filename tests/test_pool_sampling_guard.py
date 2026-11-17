"""Monte Carlo / parcel-subspace refuse settings they would silently ignore (0.9.2)."""
import pytest

from source_localization import Pipeline
from source_localization.steps.monte_carlo_roi import check_pool_sampling_config


def _cfg(preset, sampling, **ov):
    return Pipeline.from_preset(preset, **{"source_space.source_sampling": sampling, **ov}).config


@pytest.mark.parametrize("preset", ["shell_ellipsoid", "ellipsoid_cartesian", "ellipsoid_surface",
                                    "ellipsoid_hybrid"])
@pytest.mark.parametrize("sampling", ["monte_carlo", "parcel_subspace"])
def test_presets_pass_as_shipped(preset, sampling):
    check_pool_sampling_config(_cfg(preset, sampling), sampling)


@pytest.mark.parametrize("preset, sampling, ov, match", [
    ("roi_based_ellipsoid", "monte_carlo", {}, "no dense pool"),
    ("sphere_surface", "monte_carlo", {}, "icosphere surface is not built dense"),
    ("shell_ellipsoid", "monte_carlo", {"inverse.method": "dSPM"}, "Monte Carlo builds sLORETA"),
    ("shell_ellipsoid", "parcel_subspace", {"inverse.method": "dSPM"}, "parcel_subspace.method"),
    ("shell_ellipsoid", "monte_carlo", {"roi.use_proximity": True}, "use_proximity"),
    ("shell_ellipsoid", "monte_carlo", {"roi.merge_bilateral": ["Cerebellum"]}, "merge_bilateral"),
    ("shell_ellipsoid", "parcel_subspace", {"roi_extraction.combine": "pca_flip"}, "roi_extraction.combine"),
])
def test_ignored_settings_raise(preset, sampling, ov, match):
    with pytest.raises(ValueError, match=match):
        check_pool_sampling_config(_cfg(preset, sampling, **ov), sampling)


def test_parcel_subspace_accepts_its_own_method_as_the_inverse_method():
    cfg = _cfg("shell_ellipsoid", "parcel_subspace", **{"inverse.method": "MNE"})
    check_pool_sampling_config(cfg, "parcel_subspace")


def test_fixed_sampling_is_not_checked():
    check_pool_sampling_config(_cfg("roi_based_ellipsoid", "fixed", **{"inverse.method": "dSPM"}), "fixed")
