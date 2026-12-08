"""Every configuration key the pipeline knows, so that a key it does not know is refused.

Until 0.9.11 any key was accepted: a typo such as ``inverse.snrr: 5`` (or the override
``--snr`` misspelt in a study's ``pipeline.overrides``) left the default in force without a word.
:meth:`Config._validate` now refuses a key that is not listed here, naming the nearest known key.

How the list was built (2026-11-18, audit item 7): the key paths the code read while the whole
fast test suite ran (config wrapped in a read-recording dict), the keys of the shipped presets,
the keys of the 307 ``config_resolved.yaml`` files of finished runs on the lab's E drive, and the
keys the pool-sampling steps read on paths the tests do not reach. The first list counted every key
a loop walked over (the BEM cache signature hashes its whole section), which let ``bem.sphere.r0``
in as read; a second run recording direct reads only, and a grep for each key the tests do not
reach, corrected it (audit item 24). ``tests/test_config_schema.py``
checks that every preset and every test configuration passes, and that misspelt keys are refused.

Three kinds of entry:

* :data:`KNOWN` -- keys some step reads.
* :data:`UNREAD` -- keys older presets or ``default_config.yaml`` carried, which no step reads.
  They are accepted, with a warning that they have no effect, because refusing them would break
  configurations copied from those files. Whether they stay is part of the supported-set decision.
* :data:`FREE` -- sections whose keys are not checked here: ``provenance`` (written by the
  package), ``spectral.frequency_bands`` (the band names are the user's) and ``validation`` (a
  validation config is a pipeline config plus this block, which only the validation runners read;
  refused until 2026-11-19, so every documented validation config failed in ``ValidationRunner.setup``).
"""
from __future__ import annotations

import difflib
from typing import Iterator, List, Tuple

#: Sections whose own keys are not checked.
FREE = ("provenance", "spectral.frequency_bands", "validation")

_KNOWN = """
pipeline pipeline.name pipeline.bem_type pipeline.source_type pipeline.mode

inputs inputs.brain_volume inputs.brain_mask inputs.brain_labels inputs.roi_mapping inputs.roi_categories
inputs.electrodes_csv inputs.eeg_file inputs.source_brain_mask

electrode electrode.projection_method electrode.skull_offset_mm electrode.bregma_vox electrode.lambda_vox
electrode.create_visualization electrode.max_surface_above_brain_mask_mm

bem
bem.sphere bem.sphere.n_layers bem.sphere.layers bem.sphere.conductivities bem.sphere.radii_ratios
bem.sphere.brain_radius_mm bem.sphere.radius_percentile bem.sphere.scale_factor
bem.sphere.numerical bem.sphere.electrode_centered bem.sphere.ellipsoid_method bem.sphere.ellipsoid_margin
bem.sphere.use_cache bem.sphere.force_recreate bem.sphere.n_vertices bem.sphere.analytic_electrodes
bem.ellipsoid bem.ellipsoid.n_layers bem.ellipsoid.layers bem.ellipsoid.conductivities
bem.ellipsoid.skull_thickness_mm bem.ellipsoid.scalp_thickness_mm bem.ellipsoid.scale_factor
bem.ellipsoid.ellipsoid_method bem.ellipsoid.ellipsoid_margin bem.ellipsoid.center_offset_mm
bem.ellipsoid.axis_extensions_mm bem.ellipsoid.use_cache bem.ellipsoid.force_recreate
bem.ellipsoid.n_vertices

source_space source_space.source_sampling source_space.max_electrode_distance_mm
source_space.volumetric source_space.volumetric.spacing_mm source_space.volumetric.target_sources_per_channel
source_space.volumetric.max_sources_per_channel source_space.volumetric.use_brain_mask
source_space.volumetric.apply_bem_constraint source_space.volumetric.inset_factor
source_space.cartesian source_space.cartesian.spacing_mm source_space.cartesian.target_sources_per_channel
source_space.cartesian.max_sources_per_channel source_space.cartesian.use_brain_mask
source_space.cartesian.apply_bem_constraint source_space.cartesian.inset_factor
source_space.shell source_space.shell.n_shells source_space.shell.shell_scales source_space.shell.distribution
source_space.shell.scale_by_area source_space.shell.min_points_per_shell source_space.shell.max_points_per_shell
source_space.shell.filter_dorsal source_space.shell.filter_exterior
source_space.shell_based source_space.shell_based.n_shells source_space.shell_based.shell_scales
source_space.shell_based.distribution source_space.shell_based.scale_by_area
source_space.shell_based.min_points_per_shell source_space.shell_based.max_points_per_shell
source_space.shell_based.filter_dorsal source_space.shell_based.filter_exterior
source_space.roi_based source_space.roi_based.adaptive_sources source_space.roi_based.max_total_sources
source_space.roi_based.sources_per_roi source_space.roi_based.placement_strategy
source_space.roi_based.placement_rule source_space.roi_based.seed source_space.roi_based.enforce_lr_symmetry
source_space.roi_based.include_categories
source_space.monte_carlo source_space.monte_carlo.n_sources source_space.monte_carlo.n_draws
source_space.monte_carlo.seed source_space.monte_carlo.pool_spacing_mm source_space.monte_carlo.pool_n_shells
source_space.monte_carlo.pool_points_per_shell source_space.monte_carlo.align_draws
source_space.monte_carlo.directions source_space.monte_carlo.readout source_space.monte_carlo.debiased_power
source_space.monte_carlo.debiased_power.enabled source_space.monte_carlo.debiased_power.baseline
source_space.parcel_subspace source_space.parcel_subspace.n_patterns source_space.parcel_subspace.method

forward forward.eeg forward.meg forward.mindist forward.average_reference forward.interpolated_channels
forward.interpolation_residual_max

inverse inverse.method inverse.snr inverse.lambda2 inverse.depth_weighting inverse.orientation
inverse.standardisation inverse.eloreta_weights inverse.signed_orientation inverse.beamformer_reg
inverse.weight_norm inverse.freq_band

roi roi.use_proximity roi.proximity_radius_mm roi.merge_bilateral roi.include_categories
roi_extraction roi_extraction.combine

outputs outputs.dir outputs.save_intermediate outputs.save_source_series outputs.output_variants
outputs.figure_format outputs.figure_dpi

spectral spectral.frequency_bands spectral.primary_band spectral.band_power_series

field field.template field.template_sha256 field.maps field.method field.residual_of
"""

#: Keys of withdrawn source spaces. Known, so a configuration naming them gets the withdrawal
#: reason from the source-type check rather than "unknown key".
_WITHDRAWN = """
source_space.surface source_space.surface.method source_space.surface.spacing_mm source_space.surface.iso_mm
source_space.surface.ico_level source_space.surface.categories source_space.surface.inset_factor
source_space.surface.close_holes source_space.surface.filter_dorsal source_space.surface.smoothing_steps
source_space.hybrid source_space.hybrid.volume_categories source_space.hybrid.volume_spacing_mm
source_space.monte_carlo.hybrid_draw source_space.monte_carlo.n_sources_volume
inverse.loose
"""

#: Keys no step reads, accepted with a warning (path -> what it was).
UNREAD = {
    "bem.ellipsoid.radii_ratios": "the ellipsoid's layers are set by skull_thickness_mm and scalp_thickness_mm",
    "bem.ellipsoid.fitting_method": "old name of ellipsoid_method",
    "bem.ellipsoid.fitting_margin": "old name of ellipsoid_margin",
    "bem.sphere.compute_method": "the sphere is numerical unless numerical: false",
    "bem.sphere.r0": "the centre comes from the brain mask, or the electrodes if electrode_centered",
    "bem.tissue": "the tissue head model has no builder",
    "source_space.volumetric.pos_mm": "never read",
    "source_space.volumetric.auto_spacing_factor": "spacing 'auto' uses target_sources_per_channel",
    "source_space.cartesian.pos_mm": "never read",
    "source_space.shell.filter_above_electrodes": "never read; filter_dorsal does this",
    "source_space.shell.electrode_margin_mm": "never read",
}

KNOWN = frozenset(_KNOWN.split()) | frozenset(_WITHDRAWN.split())


def _walk(d, prefix=()) -> Iterator[Tuple[str, object]]:
    for k, v in d.items():
        path = ".".join(prefix + (str(k),))
        yield path, v
        if isinstance(v, dict) and not _is_free(path) and path not in UNREAD:
            yield from _walk(v, prefix + (str(k),))


def _is_free(path: str) -> bool:
    return any(path.startswith(f + ".") for f in FREE)


def check_keys(config: dict) -> Tuple[List[str], List[str]]:
    """(unknown, unread) key paths of a configuration dict."""
    unknown, unread = [], []
    for path, _ in _walk(config):
        if _is_free(path) or path in FREE:
            continue
        if path in UNREAD or any(path.startswith(u + ".") for u in UNREAD):
            unread.append(path)
        elif path not in KNOWN and not any(path.startswith(u + ".") for u in unknown):
            unknown.append(path)          # children of an unknown section are not listed again
    return unknown, unread


def describe_unknown(paths: List[str]) -> str:
    """The refusal message: each unknown key with the nearest known one, if any is close."""
    parts = []
    for p in paths:
        near = difflib.get_close_matches(p, sorted(KNOWN | set(UNREAD)), n=1, cutoff=0.75)
        parts.append(f"{p} (did you mean {near[0]}?)" if near else p)
    return ("Unknown configuration key(s): " + "; ".join(parts) + ". No step reads them, so they would have no "
            "effect. Correct or remove them (the known keys are listed in source_localization/config_schema.py).")
