"""The method vocabulary: what this package can actually be asked to do.

One declaration per choice, so the CLI's ``choices=``, its ``list`` output and
the documentation all read from the same place. ``tests/test_methods.py`` checks
each name against the dispatcher that has to accept it, so a method added to
``steps/inverse_solution.py`` and not here (or the reverse) fails the suite
rather than going unlisted -- ``--method`` offered three of the six inverse
methods for several releases because the list was written out by hand.

A *pipeline* is four independent choices: a head model (BEM), where the sources
go (source space), how densely they are placed (sampling), and how the inverse
is solved. The atlas is a fifth, and lives in ``data/atlas/registry.yaml``.
"""

from __future__ import annotations

from typing import Dict, NamedTuple


class Method(NamedTuple):
    """One selectable option, with what a user needs to choose between them."""

    name: str
    summary: str
    #: Longer note: when to prefer it, or what it is known not to do.
    detail: str = ""
    #: True for the value presets use unless they say otherwise.
    default: bool = False
    #: Set when the option carries a caveat that changes how results are read.
    caveat: str = ""


# --- What a run produces --------------------------------------------------

PIPELINE_MODES: Dict[str, Method] = {
    'source': Method(
        'source', 'source localization: head model, inverse, ROI series',
        'The pipeline\'s steps 1-7 (electrode registration, EEG, BEM, source space, forward, inverse, ROI '
        'extraction).', default=True),
    'field': Method(
        'field', 'projection onto a frozen field template: one virtual channel per field',
        'Step project only (pipeline.mode: field; field.template). No head model is involved in the measurement; '
        'where a field comes from is answered by locating it (source_localization.locate). Output in the layout '
        'source-analytics reads, with field_run.json marking it as a field run. See docs/methods/FIELD_TEMPLATES.md.',
        caveat='Not comparable with source runs: a field series is a different readout of the same recording.'),
}


# --- Head models -----------------------------------------------------------

BEM_TYPES: Dict[str, Method] = {
    'sphere': Method(
        'sphere', '3-layer sphere (numerical; analytic with numerical: false)',
        'Three tessellated shells solved as a BEM, or with bem.sphere.numerical: false MNE\'s '
        'analytic Berg-Scherg sphere; the two agree in scale since 0.9.0. The mouse head '
        'is not spherical: the roi_based source space on it was withdrawn in 0.9.12, and a cartesian '
        'grid on it is cut at 0.80 of its radius, which on the electrode-centred sphere '
        '(sphere_cartesian) leaves the dorsal cortex a median 1.5 mm from a source '
        '(study qc column source_coverage).'),
    'ellipsoid': Method(
        'ellipsoid', 'numerical ellipsoid BEM',
        'Fits the mouse head; localization error not re-measured since 0.9.0. '
        'Slower to build, and cached under bem_cache/.', default=True),
}


#: The ellipsoid's layers (``--head-model``; ``Config.apply_head_model``). The presets dropped the scalp in
#: 0.9.15 (Alex 2026-12-10): the arrays this package is used with (FORGE, Autifony, Sentinel) sit on the bone.
#: The spheres keep brain, skull and scalp and do not take the option.
HEAD_MODELS: Dict[str, Method] = {
    'no-scalp': Method(
        'no-scalp', 'ellipsoid: brain and 0.25 mm of bone, no scalp (bem.ellipsoid.layers: brain_skull)',
        'For an array on the bone (FORGE, Autifony, Sentinel). Rests on the physics and on simulation: on four '
        'FORGE subjects, with single sources simulated in a no-scalp head, it put 6-18 points more of them in '
        'their own allen32 parcel than the head with scalp without noise (4-9 at SNR 3), and 17-26 points '
        'fewer without noise when the simulated head had a scalp (reports/no_scalp_2026-11, git-ignored). The real-data test on the Sentinel '
        'ASSR could not tell the two heads apart (reports/no_scalp_assr_2026-12/CRITERION.md).', default=True),
    'scalp': Method(
        'scalp', 'ellipsoid: brain, 0.5 mm skull, 0.3 mm scalp (every release before 0.9.15)',
        'Reproduces runs made before 0.9.15, MS1 among them, byte for byte.'),
}
#: The ``bem.ellipsoid`` keys each head model sets; None removes the key (a no-scalp head refuses a scalp
#: thickness). ``tests/test_methods.py`` checks that the ellipsoid presets carry the default's values.
HEAD_MODEL_KEYS: Dict[str, dict] = {
    'no-scalp': {'layers': 'brain_skull', 'n_layers': 2, 'conductivities': [0.33, 0.0042],
                 'skull_thickness_mm': 0.25, 'scalp_thickness_mm': None},
    'scalp': {'layers': 'brain_skull_scalp', 'n_layers': 3, 'conductivities': [0.33, 0.0042, 0.33],
              'skull_thickness_mm': 0.5, 'scalp_thickness_mm': 0.3},
}


#: Head models that were documented and never built, with why. ``Config._validate`` refuses them.
WITHDRAWN_BEM_TYPES: Dict[str, str] = {
    'tissue': (
        "bem_type 'tissue' (a tissue-segmented head model) was documented but never had a builder; "
        "it is refused from 0.9.12 instead of failing inside the BEM step. Available head models: "
        "ellipsoid, sphere ('source-localization list --methods')."),
}


def check_bem_type(bem_type) -> None:
    """Raise ValueError for a head model this package cannot build (0.9.12).

    Before, any ``pipeline.bem_type`` was accepted when the config was built and the run failed in
    the BEM step with a KeyError."""
    if bem_type in WITHDRAWN_BEM_TYPES:
        raise ValueError(WITHDRAWN_BEM_TYPES[bem_type])
    if bem_type not in BEM_TYPES:
        raise ValueError(f"Unknown pipeline.bem_type: {bem_type!r}. Valid: {', '.join(BEM_TYPES)}")


# --- Where the sources go --------------------------------------------------

SOURCE_SPACES: Dict[str, Method] = {
    'roi_based': Method(
        'roi_based', 'sources inside each atlas parcel, by volume (200 in the presets), PCA-spread',
        'The conventional comparator, and the default preset\'s source space (roi_based_ellipsoid) '
        'since 0.9.10; that is a default, not a ranking, and the only roi_based preset since 0.9.12. It splits a 200-source budget by parcel '
        'volume, mirror left to right, and keep each source in its own parcel (placement_rule: contained, '
        '0.9.8); sources_per_roi gives a fixed count instead. Excluded from Monte Carlo sampling: its '
        'placement is the method, so there is no dense pool to draw from.', default=True),
    'cartesian': Method(
        'cartesian', 'regular 3D grid through the brain volume',
        'Grid phase is anchored to voxel 0 of the volume array, a bounding-box '
        'corner with no anatomical meaning.',
        caveat='Sweeping that offset across one cell moves parcel coverage '
               'between 29 and 32. Prefer monte_carlo sampling here. On a sphere head model the grid '
               'stops below the dorsal brain (sphere_cartesian; study qc column source_coverage).'),
    'shell': Method(
        'shell', 'concentric geometry-matched shells',
        'Depth-stratified sampling that follows the head shape.'),
}

#: Source spaces that were offered and taken out, with why. A config naming one is refused when it is
#: built (``Config._validate``), so a run never starts. Runs made before withdrawal stay readable by the
#: code that reads finished runs (``validation.networks.nodes``), which never builds a Config.
WITHDRAWN_SOURCE_SPACES: Dict[str, str] = {
    'hybrid': (
        "source_type 'hybrid' (anatomical surface plus a deep volume grid) was withdrawn in 0.9.3 and "
        "was never published. On the dorsal MEA30 array every deep source's scalp pattern has a cortical "
        "look-alike (median |cos| 0.993-0.996), and the reverse, so the data cannot split activity "
        "between the two parts; the model did, and in simulation it put every cortical, cerebellar "
        "and olfactory source in a deep parcel. Available source spaces: cartesian, shell, roi_based "
        "('source-localization list --methods'). Which of them suits deep generators has not been "
        "measured yet. Runs made with the hybrid can still be read; their parcels must not be compared "
        "with each other."),
    'surface': (
        "source_type 'surface' (the anatomical cortical mid-ribbon and the icosphere, presets "
        "ellipsoid_surface, ellipsoid_surface_anatomical and sphere_surface) was withdrawn in 0.9.10. "
        "A surface holds only cortical, olfactory and cerebellar parcels, and on the dorsal MEA30 array "
        "every deep source's scalp pattern has a cortical look-alike (median |cos| 0.993-0.996), so "
        "deep activity is reported as cortical: in simulation the anatomical surface put 56-76% of "
        "thalamic, subcortical, hypothalamic and hippocampal sources in a cortical parcel, at any noise "
        "level. See docs/known-issues/SURFACE_WITHDRAWN.md. Available source spaces: cartesian, shell, "
        "roi_based ('source-localization list --methods'); the default preset is roi_based_ellipsoid, "
        "which is a default, not a ranking. Runs made on a surface can still be read; their parcels "
        "carry deep activity as well as cortical."),
}

#: Presets removed with a withdrawn source space: naming one raises that source space's reason.
WITHDRAWN_PRESETS: Dict[str, str] = {
    'ellipsoid_hybrid': 'hybrid',
    'ellipsoid_surface': 'surface',
    'ellipsoid_surface_anatomical': 'surface',
    'sphere_surface': 'surface',
}

#: Presets withdrawn for a reason of their own (their source space stays available).
WITHDRAWN_PRESET_REASONS: Dict[str, str] = {
    'roi_based_sphere': (
        "preset 'roi_based_sphere' (and any sphere head model with the roi_based source space) was "
        "withdrawn in 0.9.12. Its sphere is centred on the brain, so the electrodes sit inside the brain "
        "layer (median 0.76, p5-p95 0.61-0.91, of the outer radius; options inventory section D, D1) and "
        "the numerical solver moves them outward onto the scalp; centred under the electrodes instead, "
        "it keeps only 129 of its 178 sources (Antwerp), and it already "
        "dropped sources outside its sphere (tests/test_preset_containment.py). Use "
        "roi_based_ellipsoid, the default preset (a default, not a ranking). Runs made with it can "
        "still be read."),
}


#: (bem_type, source_type) pairs whose only preset was withdrawn: ``--bem X --source Y`` gets its reason.
WITHDRAWN_PRESET_PAIRS: Dict[tuple, str] = {('sphere', 'roi_based'): 'roi_based_sphere'}


def check_bem_source_pair(bem_type, source_type) -> None:
    """Raise ValueError for a head model + source space pair withdrawn with its preset (sphere + roi_based,
    0.9.12), whatever the config came from: a preset, a ``--config`` file or overrides."""
    if (bem_type, source_type) in WITHDRAWN_PRESET_PAIRS:
        raise ValueError(preset_withdrawal_reason(WITHDRAWN_PRESET_PAIRS[(bem_type, source_type)]))


def preset_withdrawal_reason(name):
    """Why preset ``name`` was withdrawn, or None if it never was."""
    if name in WITHDRAWN_PRESET_REASONS:
        return WITHDRAWN_PRESET_REASONS[name]
    if name in WITHDRAWN_PRESETS:
        return f"Preset {name!r} was withdrawn. " + WITHDRAWN_SOURCE_SPACES[WITHDRAWN_PRESETS[name]]
    return None

#: Orientation constraints that were offered and taken out. Both need source normals, which only the
#: surface source space had; ``Config._validate`` refuses them with this reason.
WITHDRAWN_ORIENTATIONS: Dict[str, str] = {
    name: (f"inverse.orientation '{name}' was withdrawn in 0.9.10 with the surface source space: it "
           f"constrains each source to its cortical normal{' (loosely)' if name == 'loose' else ''}, and "
           f"no remaining source space has normals. Use 'free' (the default), or leave "
           f"inverse.orientation unset. See docs/known-issues/SURFACE_WITHDRAWN.md.")
    for name in ('fixed', 'loose')
}


def check_source_type(source_type) -> None:
    """Raise ValueError for a withdrawn source type, with the reason and the alternatives."""
    if source_type in WITHDRAWN_SOURCE_SPACES:
        raise ValueError(WITHDRAWN_SOURCE_SPACES[source_type])


def check_orientation(orientation) -> None:
    """Raise ValueError for a withdrawn orientation constraint (fixed, loose)."""
    if isinstance(orientation, str) and orientation.lower() in WITHDRAWN_ORIENTATIONS:
        raise ValueError(WITHDRAWN_ORIENTATIONS[orientation.lower()])


# --- How densely, and at which placement -----------------------------------

SAMPLING_MODES: Dict[str, Method] = {
    'fixed': Method(
        'fixed', 'solve one source grid',
        'Produces vertex-level output as well as parcel series. The grid is one '
        'arbitrary placement of a continuous current distribution.',
        default=True),
    'monte_carlo': Method(
        'monte_carlo', 'average the ROI operator over K sparse draws',
        'Integrates over source placement instead of committing to one grid. '
        'Nearly free: the parcel series is linear in the sensor data, so K '
        'operators are averaged and applied once. Works with '
        'cartesian and shell. Free-orientation sources keep three '
        'directions (3x3 sLORETA block) from 0.9.2.',
        caveat='ROI-only by construction — no single grid is solved, so the run '
               'has no vertex output and skip_roi_extraction raises.'),
}


#: Sampling modes that were offered and taken out, with why. ``Config._validate`` refuses them;
#: the code stays so finished runs can be read and the method can be tested directly.
WITHDRAWN_SAMPLING: Dict[str, str] = {
    'parcel_subspace': (
        "source_sampling 'parcel_subspace' was withdrawn in 0.9.12. It collapses each free-orientation "
        "pool source to its dominant leadfield direction, and on free pools it is near chance: 6-9% of "
        "simulated sources won their own parcel (Cartesian allen32 6.2% against 3.1% chance; options "
        "inventory section D, D9). Every remaining source space is free-orientation (on the surface, "
        "withdrawn in 0.9.10, it scored 13.7-15.1% overall against 16.3-21.4% for fixed sampling; only "
        "its cortical top-1, 45-50%, was higher), so it has no supported use until it has a "
        "three-direction mode. Use monte_carlo (three directions per source) or fixed. Runs made with "
        "it can still be read."),
}


#: Withdrawn modes whose code stays (finished runs, direct tests): known, so not "unknown".
_RETAINED_SAMPLING = ('parcel_subspace',)


def check_sampling(sampling) -> None:
    """Raise ValueError for a withdrawn (parcel_subspace, 0.9.12) or unknown sampling mode. Unset means fixed."""
    if sampling is None:
        return
    if sampling in WITHDRAWN_SAMPLING:
        raise ValueError(WITHDRAWN_SAMPLING[sampling])
    if sampling not in SAMPLING_MODES and sampling not in _RETAINED_SAMPLING:
        raise ValueError(f"Unknown source_sampling: {sampling!r}. Valid: {', '.join(SAMPLING_MODES)}")


# --- How the inverse is solved ---------------------------------------------

INVERSE_METHODS: Dict[str, Method] = {
    'sLORETA': Method(
        'sLORETA', 'standardized low-resolution tomography',
        'The default in every preset, and the most robust to mouse-scale '
        'leadfields.', default=True),
    'dSPM': Method(
        'dSPM', 'noise-normalized minimum norm'),
    'MNE': Method(
        'MNE', 'raw minimum norm'),
    'eLORETA': Method(
        'eLORETA', 'exact low-resolution tomography',
        'Custom iterative implementation. Free orientation uses a 3x3 weight '
        'per source and no normaliser (Pascual-Marqui 2007) from 0.9.2, and '
        'localises a single noise-free source exactly at any orientation.',
        caveat='Before 0.9.2 free orientation used one scalar weight per source '
               'and a resolution normaliser after it (inverse.eloreta_weights: '
               'legacy_scalar), which was not exact: 0 of 500 noise-free single '
               'sources on the FORGE shell forward, median 3.5 mm. Beyond that '
               'check, not validated.'),
    'LCMV': Method(
        'LCMV', 'linearly constrained minimum variance beamformer (stock MNE)',
        'Applied to the average of all epochs (epochs.average()), so it returns one evoked time course, '
        'not a series per epoch: for resting-state data that average is near noise.',
        caveat='Experimental: outside the 1.0.0 supported set; run through the step on single '
               'uncorrelated sources only (section D, D12); like-for-like comparison pending '
               '(audit 17c). Not covered by the mouse-scale regularization fix that the four '
               'minimum-norm methods get.'),
    'DICS': Method(
        'DICS', 'dynamic imaging of coherent sources (stock MNE)',
        'Frequency-domain beamformer. One power value per source, not a time course: written as '
        'CSV.',
        caveat='Experimental: outside the 1.0.0 supported set; run through the step on single '
               'uncorrelated sources only (section D, D12); like-for-like comparison pending '
               '(audit 17c). Not covered by the mouse-scale regularization fix that the four '
               'minimum-norm methods get.'),
}


#: Inverse methods that run but are outside the supported set (0.9.12). ``Config._validate`` warns.
EXPERIMENTAL_METHODS = frozenset({'LCMV', 'DICS'})


import contextlib as _contextlib
import contextvars as _contextvars

_EXPERIMENTAL_SEEN = _contextvars.ContextVar('experimental_warned', default=None)


@_contextlib.contextmanager
def experimental_warning_once():
    """Within this block, each experimental method is warned about once, however many configs are built
    (``ValidationRunner.setup`` builds up to four from one configuration)."""
    token = _EXPERIMENTAL_SEEN.set(set())
    try:
        yield
    finally:
        _EXPERIMENTAL_SEEN.reset(token)


def warn_if_experimental(method) -> bool:
    """UserWarning when ``method`` is experimental (LCMV, DICS); True if it warned."""
    if not (isinstance(method, str) and method.upper() in EXPERIMENTAL_METHODS):
        return False
    seen = _EXPERIMENTAL_SEEN.get()
    if seen is not None and method.upper() in seen:
        return False
    if seen is not None:
        seen.add(method.upper())
    import warnings
    warnings.warn(f"inverse.method {method}: " + INVERSE_METHODS[method.upper()].caveat,
                  UserWarning, stacklevel=5)
    return True


def default_of(options: Dict[str, Method]) -> str | None:
    """The name marked default, or None when the choice has no default."""
    return next((m.name for m in options.values() if m.default), None)


def choices(options: Dict[str, Method]) -> list:
    """Names in declaration order, for ``argparse(choices=...)``."""
    return list(options)


# === The model catalogue ====================================================
#
# Every probability model this package uses to say *where* something is: the
# location posteriors, each prior they rest on, the calibrations applied to
# their maps, and the noise whitening they assume. One entry per model, with a stable identifier and a version, so a
# result can name exactly what produced it and a reader can find its
# assumptions. The rules (bayes-sl reports/2026-11-09_field_method_library_plan.md,
# "Identification and documentation"):
#
# - ``id`` never changes once released; ``version`` goes up whenever what the
#   model computes changes (not for docs or refactors).
# - ``priors`` lists the ids of the priors a posterior rests on; each is its own
#   entry, with its values.
# - ``validity`` says where the model, or its calibration, has been checked. A
#   calibration is valid only inside that domain.
# - ``implementation`` is ``module:object`` importable from this package, or
#   ``external:<where>`` for code that has not moved here yet (with the phase
#   that moves it).
# - ``docs/methods/CATALOGUE.md`` is generated from these entries
#   (``python -m source_localization.methods > docs/methods/CATALOGUE.md``);
#   ``tests/test_catalogue.py`` fails when it is stale, when an id repeats, when
#   a prior id is not in the catalogue, or when an implementation does not import.


class ModelSpec(NamedTuple):
    """One catalogued model: what it computes, what it assumes, where it holds."""

    id: str
    version: int
    summary: str
    #: The model: likelihood, generative statement or procedure.
    model: str
    #: Ids of the priors it rests on (each a catalogue entry), or, for a prior,
    #: its values.
    priors: tuple = ()
    #: Where it has been checked; for a calibration, the only domain it holds in.
    validity: str = ""
    implementation: str = ""
    tests: str = ""
    reference: str = ""
    caveat: str = ""


_EP = 'source_localization.locate.ensemble_posterior'

LOCATION_POSTERIORS: Dict[str, ModelSpec] = {
    'locate.single_source_exact': ModelSpec(
        'locate.single_source_exact', 1,
        'one dipole, exact head model',
        'Single free-orientation dipole at grid position x, forward model taken as '
        'exact, white sensor noise of known SD sigma. Default: the moment is profiled '
        'out, log p(B | x) = -||B - Q_x Q_x^T B||^2 / (2 sigma^2). With a moment '
        'variance given, it is marginalized instead: B | x ~ N(0, sigma^2 I + tau^2 '
        'G_x G_x^T).',
        priors=('prior.position_uniform', 'prior.moment_given_sd'),
        validity='Coverage checked in simulation with the true head model '
                 '(DipolePosterior.coverage_test). The fundamental limit for one '
                 'dipole, not the pipeline estimator.',
        implementation='source_localization.validation.posterior:DipolePosterior',
        tests='tests/test_posterior.py',
        reference='docs/validation/methods/SOURCE_CERTAINTY.md',
        caveat='Assumes the head model is exact; for real data use '
               'locate.single_source. Profiling is overconfident once noise is '
               'comparable to the signal (at 0 dB its 68% region covered 53% of the '
               'time); the marginalized form stays calibrated.'),
    'locate.single_source': ModelSpec(
        'locate.single_source', 1,
        'one dipole, averaged over a head-model ensemble',
        'Per whitened data column j: y_j | x, k ~ N(0, I + tau^2 G_xk G_xk^T), the '
        'moment marginalized. The likelihood is averaged over the K head models '
        '(not the posteriors), so the head model is marginalized: p(x | y) is '
        'proportional to (1/K) sum_k p(y | x, k). The one-dipole case of '
        'locate.source_set.',
        priors=('prior.position_uniform', 'prior.moment_empirical_bayes',
                'prior.head_ensemble_pa_phase2'),
        validity='Inputs must be whitened (the caller fits the whitener). Raw maps '
                 'are overconfident; use a calibration from this catalogue inside its '
                 'domain. Calibrated for single-source truths only.',
        implementation=f'{_EP}:EnsemblePosterior',
        tests='tests/test_ensemble_posterior.py',
        reference=f'module docstring of {_EP}; bayes-sl reports/TB_map_calibration.md',
        caveat='A response with more than one source is read as one confident '
               'point between them; compare with locate.mirror_pair or '
               'locate.source_set through prior.model_odds_equal.'),
    'locate.mirror_pair': ModelSpec(
        'locate.mirror_pair', 1,
        'a dipole and its mirror image across the midline',
        'locate.source_set with configurations (x, x mirrored across the midline '
        'x = midline_x_mm), x on the right at least min_offset_mm (default 0.3 mm) '
        'from it, mirrors snapped to the grid. Each member has an independent '
        'free-orientation moment. position_map gives each member half the mass of '
        'its configuration (a map summing to 2 counts both members).',
        priors=('prior.position_uniform', 'prior.moment_empirical_bayes',
                'prior.head_ensemble_pa_phase2'),
        validity='As locate.single_source. The single-source calibration carries over '
                 'to pair maps on MEA30 (90% region: 92-93% coverage for auditory-cortex '
                 'pairs, 81-83% for random pairs; bayes-sl reports/TB_mirror_pair.md).',
        implementation=f'{_EP}:MirrorPairPosterior',
        tests='tests/test_ensemble_posterior.py',
        reference='bayes-sl reports/TB_mirror_pair.md',
        caveat='Pairs very close to the midline look like one central source; at '
               'high SNR a single deep source can pass for a near-midline pair '
               '(bayes-sl tb16 control). The pair coverage was measured with calibration '
               'version 1 in the inner-first BEM (before v0.9.0) and has not been re-measured.'),
    'locate.field_choice': ModelSpec(
        'locate.field_choice', 1,
        'where a field is: the pair if P(pair) reaches the rule, else the single peak',
        'For a whitened field column: P(pair) from locate.single_source and locate.mirror_pair (equal prior odds). '
        'If P(pair) >= pair_rule (default 0.5), the location is the mirror pair at the pair map\'s peak (both '
        'members); otherwise the single-source map\'s peak. Both maps are calibrated, and the space must lie in '
        'the calibration\'s domain.',
        priors=('prior.position_uniform', 'prior.moment_empirical_bayes', 'prior.head_ensemble_pa_phase2',
                'prior.model_odds_equal'),
        validity='The rule of surface-evoked method_crossover.FieldModel.locate (H039 arm C) and bayes-sl L2/L3; '
                 'with locate.mirror_pair\'s caveat that a single deep source at high SNR can pass for a '
                 'near-midline pair.',
        implementation='source_localization.locate.field_model:FieldLocator.locate',
        tests='tests/test_field_locate.py',
        reference='docs/methods/FIELD_LOCATION.md'),
    'locate.field_model_map': ModelSpec(
        'locate.field_model_map', 1,
        'located mass of a sample\'s field over resamples of its subjects',
        'Per draw (subjects resampled with replacement; record weights w_unit / records of unit): the field is '
        're-derived from the weighted records (evoked: first time course of the mean unit-normalised response; '
        'steady: field.phase_free; ongoing: field.csd_leading), the weighted grand-mean column and noise are formed '
        'along it, and the column is located by locate.field_choice; each draw puts mass 1/len(points) on its points. '
        'The whitener is fitted once per sample on one noise block per unit, through the whole sample\'s field.',
        priors=('prior.position_uniform', 'prior.moment_empirical_bayes', 'prior.head_ensemble_pa_phase2',
                'prior.model_odds_equal'),
        validity='Scored as the benchmark\'s arm FM (bayes-sl reports/2026-11-01_bm5_first_scores.md) and in the '
                 'location scorecard (reports/2026-11-05_l6_final_scorecard.md).',
        implementation='source_localization.locate.field_model:FieldModel.map',
        tests='tests/test_field_locate.py',
        reference='surface-evoked method_crossover.FieldModel (H039 arm C); docs/methods/FIELD_LOCATION.md'),
    'locate.source_set': ModelSpec(
        'locate.source_set', 1,
        'any fixed set of dipoles, with model evidence',
        'A configuration q places d/3 free-orientation dipoles with stacked whitened '
        'leadfield G_q. Per column: y_j | q, k ~ N(0, I + tau^2 G_qk G_qk^T), each '
        'moment ~ N(0, tau^2 I3) independently, averaged over head models. '
        'log_evidence averages the likelihood over the set\'s configurations, so '
        'different sets can be compared.',
        priors=('prior.position_uniform', 'prior.moment_empirical_bayes',
                'prior.head_ensemble_pa_phase2'),
        validity='As locate.single_source; calibration checked for one source and '
                 'for mirror pairs only.',
        implementation=f'{_EP}:SourceSetPosterior',
        tests='tests/test_ensemble_posterior.py',
        reference=f'module docstring of {_EP}'),
}

LOCATION_PRIORS: Dict[str, ModelSpec] = {
    'prior.position_uniform': ModelSpec(
        'prior.position_uniform', 1,
        'uniform over candidate positions or configurations',
        'p(x) constant over the grid points inside the brain (or over a source '
        'set\'s configurations).',
        priors=('uniform; the grid spacing sets its resolution (0.5 mm by default)',),
        implementation=f'{_EP}:SourceSetPosterior',
        caveat='Because gain falls with depth, deep sources get broad posteriors '
               'under it; that is a statement about the data, not the prior.'),
    'prior.moment_empirical_bayes': ModelSpec(
        'prior.moment_empirical_bayes', 1,
        'dipole moments Gaussian, scale estimated per pattern',
        'Each dipole moment ~ N(0, tau^2 I3). tau^2 is an empirical-Bayes estimate '
        'per data pattern: max(||y||^2 / c - s m, 1e-3 m) / median_x '
        '||G_x,nominal||_F^2 (c columns, m channels, noise variance s = 1 after '
        'whitening). With several dipoles it is a per-source variance.',
        priors=('tau^2 from the data, not a fixed prior; floor 1e-3 m',),
        implementation=f'{_EP}:SourceSetPosterior.moment_variance',
        reference='probability-atlas pa.posterior (the reference implementation)'),
    'prior.moment_given_sd': ModelSpec(
        'prior.moment_given_sd', 1,
        'dipole moment Gaussian with a given SD, or profiled out',
        'With moment_std given: the moment ~ N(0, moment_std^2 I3) and is '
        'marginalized. Without it: no prior; the moment is profiled out (its '
        'maximum-likelihood value is used).',
        priors=('moment_std set by the caller; None profiles the moment out',),
        implementation='source_localization.validation.posterior:DipolePosterior.posterior',
        tests='tests/test_posterior.py'),
    'prior.head_ensemble_pa_phase2': ModelSpec(
        'prior.head_ensemble_pa_phase2', 2,
        'head-model uncertainty: the 33-model ensemble',
        'The nominal head model plus 32 draws from HeadModelPrior: electrode-'
        'registration shift ~ N(0, 0.3 mm) per axis, skull-conductivity factor '
        'log-uniform on [0.5, 2.0]. Draws from numpy default_rng([20261005, 1, 0]); '
        'leadfields on the 0.5 mm volumetric grid, unreferenced as MNE returns them.',
        priors=('shift SD 0.3 mm (x, y, z)', 'skull factor log-uniform 0.5-2.0',
                'K = 1 nominal + 32 draws', 'seed [20261005, 1, 0]'),
        validity='MEA30 on the ellipsoid BEM. Every calibration in this catalogue '
                 'was measured with this ensemble.',
        caveat='Version 2 (v0.9.0, 2026-11-14): same draws, leadfields from the corrected (outer-first) BEM solve. '
               'Version 1 leadfields were solved inner first.',
        implementation='source_localization.locate.head_ensemble:ENSEMBLE_PA_PHASE2',
        tests='tests/test_locate.py',
        reference='Ported from probability-atlas Phase 2 (pa/ensemble.py, scripts/phase2_simulate.py '
                  'VARIANTS["primary"], K_ENS 32, rng_for(1, 0)); draws identical, leadfields equal to '
                  'a relative 2e-16 on the Sentinel grid (field-method plan, F1)'),
    'prior.model_odds_equal': ModelSpec(
        'prior.model_odds_equal', 1,
        'equal prior odds between source sets',
        'P(set | y) from the sets\' log evidences (locate.source_set.log_evidence) '
        'with equal prior probability for each set compared (for example one '
        'source vs a mirror pair).',
        priors=('equal prior probability per set',),
        validity='P(pair) roughly calibrated, slightly overconfident, on MEA30 '
                 '(patterns with P(pair) 0.95-1.0 were pairs 94.5% of the time; '
                 'bayes-sl reports/TB_mirror_pair.md).',
        caveat='Measured in the inner-first BEM (before v0.9.0); not re-measured.',
        implementation=f'{_EP}:model_probabilities'),
}

MAP_CALIBRATIONS: Dict[str, ModelSpec] = {
    'calibration.none': ModelSpec(
        'calibration.none', 1,
        'the raw averaged posterior',
        'Temperature 1, no blur.',
        priors=('temperature 1.0', 'blur 0 mm'),
        implementation=f'{_EP}:UNCALIBRATED',
        caveat='Overconfident under head-model error: the 90% region held the truth '
               'about 55-65% of the time on MEA30 (bayes-sl reports/TB_map_focality.md).'),
    'calibration.procedure': ModelSpec(
        'calibration.procedure', 1,
        'how a map calibration is measured and chosen for a location space',
        'Simulate single-source truths in the space (positions uniform over the candidates, random orientations, '
        'fresh head models from the ensemble\'s prior that are not in the ensemble, several SNRs, real held-out '
        'whitened noise), in two independent sets. Score each raw map on a grid of (temperature, blur) by the mass '
        'above the truth. Choose, on the calibration set, the setting with the smallest worst |coverage - level| over '
        'levels 0.5, 0.8, 0.9, 0.95 and over strata (SNR x depth class); check it on the validation set. The result '
        'carries its domain (this array, ensemble, spacing, positions).',
        priors=('levels 0.5, 0.8, 0.9, 0.95', 'strata: SNR x depth class', 'grid of temperature x blur'),
        validity='Applied to bayes-sl tb11\'s stored scores it chooses version 1 of calibration.volumetric (1.5, '
                 '0.25) and calibration.surface (2.5, 0) again (scripts/f4c_check_calibration.py). Version 2 was '
                 'measured with tb11\'s design on this package (scripts/recalibrate_maps.py); run in the old BEM '
                 'order, that script reproduces tb11\'s stored scores.',
        implementation='source_localization.locate.calibrate:calibrate', tests='tests/test_field_locate.py',
        reference='bayes-sl scripts/tb11_calibrate_maps.py, tb12_select_calibration.py; reports/TB_map_calibration.md'),
    'calibration.volumetric': ModelSpec(
        'calibration.volumetric', 2,
        'tempered and blurred, for volumetric maps',
        'Normalized log posterior divided by T = 1.5, then an isotropic Gaussian '
        'blur of 0.25 mm over the candidate positions (mass-conserving).',
        priors=('temperature 1.5', 'blur 0.25 mm'),
        validity='MEA30, prior.head_ensemble_pa_phase2, 0.5 mm volumetric grid, '
                 'single-source truths, whitened real noise. 90% region held the truth '
                 '87-88% of the time at half, primary and double SNR, cortical and deep (80%: 78-79%; '
                 '95%: 91-94%). Chosen on one simulated set, checked on another. Version 2 (2026-11-14): '
                 're-measured under the corrected BEM solve; same setting as version 1, which was measured '
                 'in the inner-first BEM.',
        implementation=f'{_EP}:VOLUMETRIC',
        caveat='Enforced: the field locator refuses a space outside this domain (array mea30_sentinel = '
               'data/calibration/mea30_sentinel.json, electrodes within 0.1 mm; ensemble; 0.5 mm; volumetric).',
        tests='tests/test_ensemble_posterior.py',
        reference='validation-tests map_calibration_bemfix/REPORT.md (version 2); bayes-sl '
                  'reports/TB_map_calibration.md (version 1)'),
    'calibration.surface': ModelSpec(
        'calibration.surface', 2,
        'tempered, for the cortical surface readout',
        'Normalized log posterior divided by T = 2.0; no blur (blurring made it worse).',
        priors=('temperature 2.0', 'blur 0 mm'),
        validity='MEA30, prior.head_ensemble_pa_phase2, cortical/cerebellar/olfactory '
                 'surface positions. 90% region held cortical truths 87-91% of the time and '
                 'cerebellar truths 85-86%, at half to double SNR. Version 2 (2026-11-14): '
                 're-measured under the corrected BEM solve; version 1 (T 2.5) was measured in the '
                 'inner-first BEM. Every truth was on a mid-ribbon vertex, so it holds only for a source known to '
                 'be cortical and near the mid-ribbon (2026-11-18, 40 Hz): cortical truths anywhere in the ribbon '
                 '89% at 90% (72% beyond 1 mm off it); deep truths 0%, placed in cortex (brainstem in cerebellum), '
                 'with 94-99% of maps at least half on one wrong parcel. calibration.volumetric held 94-95% on all.',
        implementation=f'{_EP}:SURFACE',
        caveat='Enforced: the field locator refuses a space outside this domain (array mea30_sentinel, electrodes '
               'within 0.1 mm; ensemble; 0.5 mm; surface positions), and refuses surface positions unless the '
               'caller states the source is cortical (LocationSpace(..., assume_cortical_source=True), recorded '
               'in the provenance; decided 2026-11-18). The surface map cannot detect a deep source.',
        tests='tests/test_ensemble_posterior.py, tests/test_field_locate.py',
        reference='validation-tests map_calibration_bemfix/REPORT.md (version 2); bayes-sl '
                  'reports/TB_map_calibration.md (version 1)'),
}

_WH = 'source_localization.locate.whitening:NoiseWhitener'
_WH_MODEL = ('Data and leadfields are projected onto the n-1 average-reference directions (the reference electrode '
             'drops out). Each recording\'s noise scale is the RMS of its referenced noise samples; the spatial '
             'covariance shape C is pooled over recordings from their scale-normalised samples, estimated by {est}. '
             'Whitener W = C^(-1/2) B\'; a recording\'s pattern y becomes W y / scale. Noise samples are, for '
             'trial averages, (odd-trial average - even-trial average) / 2, so their variance is the noise in the '
             'full average; complex steady-state noise enters as [Re, Im] columns.')
_WH_VALIDITY = ('Assumes every recording shares one noise shape and differs only in size. Which estimator to use '
                'is chosen per measure by held-out Gaussian log-likelihood among those whose held-out whitened '
                'power is within 1 +- 0.15 (choose_whitener; probability-atlas 2026-10-05 rule).')

WHITENERS: Dict[str, ModelSpec] = {
    'whiten.sample': ModelSpec(
        'whiten.sample', 1, 'pooled sample covariance shape, per-recording scale',
        _WH_MODEL.format(est='the plain sample covariance'),
        priors=('estimator "sample"',), validity=_WH_VALIDITY, implementation=_WH, tests='tests/test_locate.py',
        caveat='Amplifies noise it was not fitted on (held-out whitened power 2.2x for ASSR, 15-24x for chirp '
               'peaks in probability-atlas Phase 1); prefer a shrinkage estimator.'),
    'whiten.ledoit_wolf': ModelSpec(
        'whiten.ledoit_wolf', 1, 'Ledoit-Wolf shrinkage covariance shape, per-recording scale',
        _WH_MODEL.format(est="scikit-learn's Ledoit-Wolf shrinkage (zero-mean samples)"),
        priors=('estimator "ledoit_wolf"',), validity=_WH_VALIDITY, implementation=_WH,
        tests='tests/test_locate.py'),
    'whiten.oas': ModelSpec(
        'whiten.oas', 1, 'OAS shrinkage covariance shape, per-recording scale',
        _WH_MODEL.format(est="scikit-learn's oracle approximating shrinkage (OAS; zero-mean samples)"),
        priors=('estimator "oas"',),
        validity=_WH_VALIDITY + ' Used by the field method for the frozen Sentinel fields '
                                '(surface-evoked localize_fields_bayes.py).',
        implementation=_WH, tests='tests/test_locate.py'),
    'whiten.diagonal': ModelSpec(
        'whiten.diagonal', 1, 'independent electrode noise, then referenced',
        _WH_MODEL.format(est="C = B' diag(d) B, d the per-electrode mean square of the samples "
                             "(independent noise per electrode)"),
        priors=('estimator "diagonal"',), validity=_WH_VALIDITY, implementation=_WH,
        tests='tests/test_locate.py'),
}

_FD = 'source_localization.field.define'
_FD_VALIDITY = ('Electrode space only: no head model. A field is the data\'s pattern, not a generator; where it '
                'comes from is answered by locating it (locate.*). Its sign is fixed by the template\'s sign rule.')

FIELD_DEFINITIONS: Dict[str, ModelSpec] = {
    'field.response_svd': ModelSpec(
        'field.response_svd', 1, 'leading spatial singular vectors of a group-mean evoked response',
        'Per unit (for example a mouse-day): the mean of its recordings\' trial averages, scaled to unit Frobenius '
        'norm over the time span, so every unit weighs the same. The fields are the first k left singular vectors '
        'of the units\' mean over that span (orthogonal by construction).',
        priors=('time span (Sentinel chirp: 5-300 ms)', 'k fields (Sentinel chirp: 2)'),
        validity=_FD_VALIDITY + ' Reproduces Sentinel chirp_D and chirp_U2 (surface-evoked '
                                'sentinel_fields_v1.json) to 1e-16 from their defining data.',
        implementation=f'{_FD}:response_svd', tests='tests/test_field.py',
        reference='surface-evoked troubleshooting log 67; docs/methods/FIELD_TEMPLATES.md',
        caveat='Successive components are orthogonal; physiological fields may be mixtures of them.'),
    'field.phase_aligned': ModelSpec(
        'field.phase_aligned', 1, 'real pattern of a steady-state response, phase-aligned across recordings',
        'Complex coefficients at the driving rate per recording. Iterate: normalise the pattern D; rotate each '
        'recording onto D\'s phase and scale it to unit norm; average within units; D = real part of the units\' '
        'mean. The result depends on the starting pattern only through which phase it aligns to.',
        priors=('starting pattern', 'iterations (Sentinel ASSR: 3, from log 66\'s group pattern)'),
        validity=_FD_VALIDITY + ' Reproduces Sentinel assr40_D and assr80_D exactly from their defining data.',
        implementation=f'{_FD}:phase_aligned_pattern', tests='tests/test_field.py',
        reference='surface-evoked troubleshooting log 69; docs/methods/FIELD_TEMPLATES.md'),
    'field.phase_free': ModelSpec(
        'field.phase_free', 1, 'leading eigenvector of the phase-free steady-state cross-product',
        'The leading eigenvector of sum_r w_r Re(z_r z_r^H) / |z_r|^2 over recordings\' complex patterns z_r: no '
        'starting pattern and no iteration.',
        priors=('recording weights w (default equal)',),
        validity=_FD_VALIDITY,
        implementation=f'{_FD}:phase_free_pattern', tests='tests/test_field.py',
        reference='surface-evoked method_crossover.FieldModel.decompose (ASSR)'),
    'field.csd_leading': ModelSpec(
        'field.csd_leading', 1, 'leading eigenvector of the mean trace-normalised cross-spectral density',
        'For an ongoing band: each subject\'s band-integrated cross-spectral matrix (real part) divided by its trace, '
        'averaged with weights; the field is the leading eigenvector.',
        priors=('band (bayes-sl L2/L3: 30-55 Hz)', 'subject weights (default equal)'),
        validity=_FD_VALIDITY,
        implementation=f'{_FD}:csd_leading_pattern', tests='tests/test_field.py',
        reference='surface-evoked method_crossover.FieldModel.decompose (rest); bayes-sl reports/2026-11-04_l3_plan.md'),
}

_FP = 'source_localization.field.project'

FIELD_PROJECTIONS: Dict[str, ModelSpec] = {
    'field.region_field': ModelSpec(
        'field.region_field', 1, 'a located region\'s own electrode field',
        'For each located position p with located mass w_p: the field u projected on the span of p\'s free-'
        'orientation leadfield (mean over the ensemble\'s head models, average-referenced), normalised and signed to '
        'agree with u. A region\'s field is the w-weighted sum of its positions\' fields, normalised.',
        priors=('prior.head_ensemble_pa_phase2', 'located mass from locate.field_model_map',
                'region labels of the location space'),
        validity='bayes-sl L3 (reports/2026-11-05_l3.md) and the FORGE field column of the real-data 2 x 2.',
        implementation='source_localization.locate.field_model:region_fields', tests='tests/test_field_locate.py',
        reference='bayes-sl scripts/l3_fields.py; docs/methods/FIELD_LOCATION.md'),
    'field.region_power_db': ModelSpec(
        'field.region_power_db', 1, 'a subject\'s band power along a region\'s field',
        'y = 10 log10(g\' C g) for a region field g and the subject\'s band cross-spectral matrix C (average-'
        'referenced, not trace-normalised), in dB.',
        priors=('band of the cross-spectral matrix (bayes-sl L3: 30-55 Hz)',),
        validity='Reproduces bayes-sl L3\'s per-subject tables to 3e-14 dB (field-method plan, F5).',
        implementation='source_localization.locate.field_model:region_power_db', tests='tests/test_field_locate.py',
        reference='bayes-sl scripts/l3_fields.py; docs/methods/FIELD_LOCATION.md'),
    'field.model_filter_pair': ModelSpec(
        'field.model_filter_pair', 1, 'the electrode field of a located mirror pair, as a spatial filter',
        'Members at the grid positions nearest the located right member and its mirror image. Under each head model '
        '(average-referenced leadfields) one mirrored moment (left = right mirrored in x) is fitted to the target '
        'field by least squares; each model\'s pattern is normalised and signed to agree with the target; the filter '
        'is their mean, normalised. Projected like a template field.',
        priors=('prior.head_ensemble_pa_phase2', 'target field (e.g. chirp_D)', 'located right member (mm)'),
        validity='Built for Sentinel\'s chirp pair (surface-evoked H038): cos 0.990 with chirp_D, 0.912 with assr40_D.',
        implementation='source_localization.locate.field_model:model_filter_pair', tests='tests/test_field_locate.py',
        reference='surface-evoked readout_filters.py (templates/h038_model_filter.json); docs/methods/FIELD_LOCATION.md'),
    'field.project_inner': ModelSpec(
        'field.project_inner', 1, 'each field separately: the inner product with the recording',
        'Epochs average-referenced over the template\'s channels, picked by name in the template\'s order; virtual '
        'channel s_k(t) = u_k . x(t) for each field u_k. Residual: x - P x with P the orthogonal projector onto the '
        'span of the selected fields, stored as its trial average.',
        priors=('fields: all in the template by default', 'residual of: the projected fields by default'),
        validity='Reproduces surface-evoked\'s per-recording field series (rerun070_fields.py) for the Sentinel '
                 'held-out roster (field-method plan, F3).',
        implementation=f'{_FP}:project', tests='tests/test_field.py',
        reference='docs/methods/FIELD_TEMPLATES.md; surface-evoked troubleshooting log 70',
        caveat='Overlapping fields share signal: each series also carries what it shares with the others '
               '(Sentinel chirp_D and assr40_D are not orthogonal).'),
    'field.project_joint': ModelSpec(
        'field.project_joint', 1, 'all selected fields at once, by least squares',
        'As field.project_inner, but the series are the least-squares coefficients of the selected fields jointly: '
        's(t) = (M M^T)^-1 M x(t). Equal to the inner projection when the fields are orthogonal. Same residual.',
        priors=('fields: all in the template by default',),
        validity='Not yet used in a study.',
        implementation=f'{_FP}:project', tests='tests/test_field.py',
        reference='docs/methods/FIELD_TEMPLATES.md'),
}

#: The catalogue's sections, in the order the generated page lists them.
CATALOGUE: Dict[str, Dict[str, ModelSpec]] = {
    'Location posteriors': LOCATION_POSTERIORS,
    'Priors of the location posteriors': LOCATION_PRIORS,
    'Map calibrations': MAP_CALIBRATIONS,
    'Noise whitening': WHITENERS,
    'Field definitions': FIELD_DEFINITIONS,
    'Field projections': FIELD_PROJECTIONS,
}


def catalogue_entries() -> Dict[str, ModelSpec]:
    """Every catalogued model by id, across sections."""
    return {k: v for section in CATALOGUE.values() for k, v in section.items()}


def catalogue_markdown() -> str:
    """The catalogue as the Markdown page docs/methods/CATALOGUE.md."""
    out = ['# Model catalogue', '',
           'Every probability model this package uses to say where a signal comes from: the '
           'location posteriors, the priors they rest on, the calibrations applied to their '
           'maps, the noise whitening they assume, and the definitions of the electrode fields they locate. Each has a stable **id** and a **version**; results name the ids and versions '
           'that produced them.', '',
           '*Generated from `source_localization/methods.py` (`python -m '
           'source_localization.methods > docs/methods/CATALOGUE.md`); do not edit by hand. '
           '`tests/test_catalogue.py` checks it is current.*', '']
    for title, section in CATALOGUE.items():
        out += [f'## {title}', '', '| id | version | what it is |', '|---|---|---|']
        out += [f'| `{m.id}` | {m.version} | {m.summary} |' for m in section.values()]
        out.append('')
        for m in section.values():
            out += [f'### `{m.id}` (version {m.version})', '', f'{m.summary[0].upper()}{m.summary[1:]}.', '',
                    f'- **Model:** {m.model}']
            if m.priors:
                label = 'Rests on' if all(p in catalogue_entries() for p in m.priors) else 'Values'
                items = ', '.join(f'`{p}`' if p in catalogue_entries() else p for p in m.priors)
                out.append(f'- **{label}:** {items}')
            for field, name in (('validity', 'Validity'), ('caveat', 'Caveat'),
                                ('implementation', 'Implementation'), ('tests', 'Tests'),
                                ('reference', 'Reference')):
                text = getattr(m, field)
                if text:
                    out.append(f'- **{name}:** ' + (f'`{text}`' if field in ('implementation', 'tests')
                                                    else text))
            out.append('')
    return '\n'.join(out).rstrip('\n') + '\n'


if __name__ == '__main__':
    print(catalogue_markdown(), end='')
