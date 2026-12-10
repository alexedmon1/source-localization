"""Configuration management for source localization pipeline."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional


def _load_atlas_registry() -> Dict[str, Any]:
    registry_file = Path(__file__).parent / 'data' / 'atlas' / 'registry.yaml'
    with open(registry_file) as f:
        return yaml.safe_load(f)


# Atlas definitions: maps atlas name -> {'inputs': {...}, 'meta': {...}}
# All paths are relative to the package data directory
# To add a new atlas, edit data/atlas/registry.yaml
ATLAS_DEFINITIONS = _load_atlas_registry()

# Default atlas used by all presets
DEFAULT_ATLAS = 'antwerp'

#: inverse.snr when a configuration leaves it out (lambda2 = 1 / snr**2 when lambda2 is null). 1 since the D4
#: decision (2026-11-19; reports/measurements_2026-11-19, audit 17a), 3 before. Every preset sets it; the steps,
#: the validation runners and the record of defaults read this one value.
INVERSE_SNR_DEFAULT = 1.0

#: inverse.signed_orientation when a configuration leaves it out: how a free-orientation source's three components
#: become its signed series. ``leadfield`` (0.9.14, D6 of 2026-11-19) projects every epoch onto the source's fixed
#: dominant leadfield direction, signs aligned within each parcel; ``per_epoch_variance`` (before) keeps whichever
#: component has the largest variance in each epoch (docs/known-issues/SIGNED_ORIENTATION_BAND_POWER.md).
SIGNED_ORIENTATION_DEFAULT = 'leadfield'
SIGNED_ORIENTATIONS = ('leadfield', 'per_epoch_variance')

#: spectral.band_power_series: which ROI series the ``--spectral`` step takes band power of. ``component_sum``
#: (0.9.14, D6) sums the band powers of a parcel's x, y and z component series
#: (``step6_roi_timeseries_vector.pkl``), and uses the signed series where a parcel has one component;
#: ``magnitude`` (before) took band power of the magnitude series, a norm, which mixes bands.
BAND_POWER_SERIES_DEFAULT = 'component_sum'
BAND_POWER_SERIES = ('component_sum', 'magnitude')

# The validation CLI grew its own atlas vocabulary before the registry existed
# ('full', 'coarse_22roi'), and scripts/ still pass those names. They are mapped
# here rather than in either CLI so there is exactly one place where a name is
# resolved, and so both entry points accept both vocabularies.
LEGACY_ATLAS_ALIASES = {
    'full': 'antwerp',
    'coarse_22roi': 'coarse22',
}


def resolve_atlas_name(name: str) -> str:
    """Map an atlas name (possibly a legacy alias) to its registry key.

    Raises
    ------
    ValueError
        If the name is neither a registry key nor a known alias.
    """
    if name in ATLAS_DEFINITIONS:
        return name
    if name in LEGACY_ATLAS_ALIASES:
        return LEGACY_ATLAS_ALIASES[name]
    available = ', '.join(sorted(ATLAS_DEFINITIONS))
    aliases = ', '.join(sorted(LEGACY_ATLAS_ALIASES))
    raise ValueError(
        f"Unknown atlas: {name}. Available: {available} "
        f"(legacy aliases: {aliases})")


def atlas_input_paths(name: str) -> Dict[str, str]:
    """The ``inputs:`` path mapping for an atlas, resolving aliases."""
    entry = ATLAS_DEFINITIONS[resolve_atlas_name(name)]
    return dict(entry.get('inputs', entry))


def check_bem_layers(config: Dict[str, Any]) -> None:
    """Refuse a layer count the head-model builders cannot make (raised mid-run before 0.9.4).

    The ellipsoid always builds three surfaces, and the numerical sphere one surface per
    ``radii_ratios`` entry (three by default), so both need exactly three conductivities, except the
    ellipsoid with ``layers: brain_skull`` (no scalp), which takes two: brain and bone. For every
    type, ``n_layers`` (which names the BEM cache) must equal the number of conductivities. Only the
    analytic sphere (``numerical: false``) takes another count.
    """
    bem_type = (config.get('pipeline') or {}).get('bem_type')
    section = (config.get('bem') or {}).get(bem_type)
    if not isinstance(section, dict):
        return
    layers = section.get('layers')
    if layers is not None:
        from .bem.ellipsoid import LAYERS_CHOICES
        if bem_type != 'ellipsoid':
            raise ValueError(f"bem.{bem_type}.layers is not an option; only the ellipsoid has "
                             f"bem.ellipsoid.layers. A sphere without scalp is conductivities "
                             f"[brain, bone, bone]")
        if layers not in LAYERS_CHOICES:
            raise ValueError(f"bem.ellipsoid.layers must be one of {LAYERS_CHOICES}, got {layers!r}")
    if section.get('conductivities') is None:
        return
    n = len(section['conductivities'])
    if section.get('n_layers') is not None and int(section['n_layers']) != n:
        raise ValueError(f"bem.{bem_type}.n_layers is {section['n_layers']} but conductivities has {n} "
                         f"entries; they must agree")
    if layers == 'brain_skull':
        if n != 2:
            raise ValueError(f"bem.ellipsoid.layers: brain_skull takes two conductivities (brain, bone) "
                             f"and n_layers: 2; conductivities has {n}")
        if section.get('scalp_thickness_mm') is not None:
            raise ValueError("bem.ellipsoid.layers: brain_skull has no scalp; remove scalp_thickness_mm "
                             "(skull_thickness_mm is all of the bone)")
        return
    surface = bem_type == 'ellipsoid' or (bem_type == 'sphere' and section.get('numerical', True))
    if surface and n != 3:
        what = 'the ellipsoid' if bem_type == 'ellipsoid' else 'the numerical sphere'
        raise ValueError(f"{what} is built with three layers (brain, skull, scalp); bem.{bem_type}."
                         f"conductivities has {n}. Only the analytic sphere (bem.sphere.numerical: "
                         f"false) takes another count")
    if bem_type == 'sphere' and not section.get('numerical', True):
        ratios = section.get('radii_ratios')
        if ratios is not None and len(ratios) not in (n, n - 1):
            raise ValueError(f"bem.sphere.radii_ratios has {len(ratios)} entries for {n} layers")


#: Vertices per BEM surface (0.9.12). Default 2562 (icosphere level 4): at the 642 every release used
#: before, ellipsoid leadfields were 11-15% low at the median (up to 35% at p95) and |cos| fell to 0.985
#: against a 10,242-vertex reference (options inventory section D, D2). 642 reproduces 0.9.11.
BEM_MESH_VERTICES = (642, 2562, 10242)
BEM_MESH_DEFAULT = 2562
#: Where MNE's analytic sphere (bem.sphere.numerical: false) evaluates the potential (0.9.12).
#: ``projected``: each electrode moved radially onto the outer sphere, as MNE's BEM path does
#: (section D, D1). ``raw``: the registered position, which on the brain-centred spheres was inside
#: the head (0.9.11 and earlier).
ANALYTIC_ELECTRODES = ('projected', 'raw')
ANALYTIC_ELECTRODES_DEFAULT = 'projected'


def write_head_model_defaults(config: dict) -> None:
    """Write the head model's mesh and analytic-electrode settings into ``config``, in place (0.9.12).

    Written into the live configuration, not only the run record, because they must enter the BEM
    cache key (``steps.bem_model.geometry_signature`` hashes the section): a 642-vertex cache made
    before 0.9.12, whose section has no ``n_vertices``, is then never served to a 2562 run.
    """
    bem_type = (config.get('pipeline') or {}).get('bem_type')
    bem = config.get('bem')
    if bem_type not in ('ellipsoid', 'sphere') or not isinstance(bem, dict):
        return
    section = bem.get(bem_type)
    if section is None:
        return
    if isinstance(section, dict):
        section.setdefault('n_vertices', BEM_MESH_DEFAULT)
        if bem_type == 'sphere':
            section.setdefault('analytic_electrodes', ANALYTIC_ELECTRODES_DEFAULT)


def check_head_model_mesh(config: dict) -> None:
    """``bem.<type>.n_vertices`` must be an icosphere size; ``bem.sphere.analytic_electrodes`` a known mode."""
    bem_type = (config.get('pipeline') or {}).get('bem_type')
    section = (config.get('bem') or {}).get(bem_type)
    if not isinstance(section, dict):
        return
    nv = section.get('n_vertices')
    if nv is not None and (isinstance(nv, bool) or nv not in BEM_MESH_VERTICES):
        raise ValueError(f"bem.{bem_type}.n_vertices must be one of {list(BEM_MESH_VERTICES)} "
                         f"(icosphere levels 3-5), got {nv!r}")
    mode = section.get('analytic_electrodes')
    if mode is not None and mode not in ANALYTIC_ELECTRODES:
        raise ValueError(f"bem.sphere.analytic_electrodes must be one of {list(ANALYTIC_ELECTRODES)}, "
                         f"got {mode!r}")


def _check_regularisation(inv: dict) -> None:
    """inverse.snr and inverse.lambda2 must be positive numbers (lambda2 may be null: 1/snr**2).

    Until the 2026-11-18 audit ``lambda2: 0`` was used as 0 by the fixed path and replaced by
    1/snr**2 under Monte Carlo and parcel-subspace (``lambda2 or ...``), without a word.

    ``snr: null`` without a lambda2 is refused: ``.get('snr', default)`` returns the null, not the
    default, so every step crashed on ``1 / None**2``. Leave the key out to get the default. With
    lambda2 set no step regularises from snr, so that combination still runs, as it did before.
    """
    if 'snr' in inv and inv['snr'] is None and inv.get('lambda2') is None:
        raise ValueError("inverse.snr must be a number > 0, not None (leave it out for the default, "
                         f"{INVERSE_SNR_DEFAULT})")
    rule = inv.get('signed_orientation', SIGNED_ORIENTATION_DEFAULT)
    if rule not in SIGNED_ORIENTATIONS:
        raise ValueError(f"inverse.signed_orientation must be one of {', '.join(SIGNED_ORIENTATIONS)}, not {rule!r}")
    for key in ('snr', 'lambda2'):
        value = inv.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ValueError(f"inverse.{key} must be a number > 0, not {value!r}"
                             + (" (null for lambda2 means 1/snr**2)" if key == 'lambda2' else ""))


def _check_spectral(spec) -> None:
    """spectral.primary_band must name one of spectral.frequency_bands, each [fmin, fmax] with fmin < fmax.

    Until the 2026-11-18 audit a wrong name raised KeyError after the band power was computed.
    """
    if not isinstance(spec, dict):
        return
    bands = spec.get('frequency_bands') or {}
    for name, edges in bands.items():
        if (not isinstance(edges, (list, tuple)) or len(edges) != 2
                or not all(isinstance(e, (int, float)) for e in edges) or not edges[0] < edges[1]):
            raise ValueError(f"spectral.frequency_bands.{name} must be [fmin, fmax] with fmin < fmax, not {edges!r}")
    primary = spec.get('primary_band')
    if primary is not None and primary not in bands:
        raise ValueError(f"spectral.primary_band {primary!r} is not one of spectral.frequency_bands "
                         f"({', '.join(bands) or 'none defined'})")
    series = spec.get('band_power_series', BAND_POWER_SERIES_DEFAULT)
    if series not in BAND_POWER_SERIES:
        raise ValueError(f"spectral.band_power_series must be one of {', '.join(BAND_POWER_SERIES)}, not {series!r}")


#: Defaults the steps read with ``.get()``, written into ``config_resolved.yaml`` so that it
#: records them (2026-11-18 audit; before, a run's record omitted them).
#: Each value is the one the reading code uses when the key is absent.
_RECORDED_DEFAULTS = {
    'forward': {'interpolation_residual_max': 1e-3},          # utils/interpolated_channels.py
    'inverse': {'snr': INVERSE_SNR_DEFAULT, 'depth_weighting': 0.0,            # steps/inverse_solution.run
                'signed_orientation': SIGNED_ORIENTATION_DEFAULT,
                'standardisation': 'per_source', 'eloreta_weights': 'block',
                'beamformer_reg': 0.05, 'weight_norm': 'unit-noise-gain'},
    'source_space': {'source_sampling': 'fixed'},             # source_space/pool.py
    'electrode': {'max_surface_above_brain_mask_mm': 1.5},    # steps/electrode_registration.py
    'roi': {'proximity_radius_mm': 2.0},                       # steps/roi_extraction.py
    'spectral': {'band_power_series': BAND_POWER_SERIES_DEFAULT},  # steps/spectral_analysis.py
    'outputs': {'output_variants': 'both',                     # utils/io_utils.py
                'figure_format': 'png', 'figure_dpi': 100},    # steps/visualization.py
}
#: Per source type, in the section the source-space module reads (cartesian: 'volumetric' if present).
_SOURCE_SPACE_DEFAULTS = {
    'cartesian': {'use_brain_mask': True, 'apply_bem_constraint': True,       # source_space/cartesian_based.py
                  'inset_factor': 0.80},
    'roi_based': {'enforce_lr_symmetry': True, 'seed': 0,                      # source_space/roi_based.py
                  'placement_rule': 'contained'},   # 0.9.12: the record created the block without it
}
#: Monte Carlo runs only (steps/monte_carlo_roi.py; source_space/realizations.py).
_MONTE_CARLO_DEFAULTS = {'readout': 'mean_of_norms'}
#: ``monte_carlo.debiased_power`` is off unless enabled (steps/monte_carlo_roi.py reads ``.get('enabled')``).
_DEBIASED_POWER_DEFAULTS = {'enabled': False}
_BEM_DEFAULTS = {
    'sphere': {'numerical': True, 'electrode_centered': False, 'radius_percentile': 95.0,   # bem/sphere.py
               'scale_factor': 1.0, 'ellipsoid_method': 'axis_aligned', 'ellipsoid_margin': 1.23},
    'ellipsoid': {'layers': 'brain_skull_scalp', 'ellipsoid_method': 'axis_aligned',      # bem/ellipsoid.py
                  'ellipsoid_margin': 1.23, 'skull_thickness_mm': 0.5, 'scale_factor': 1.0},
}


def record_defaults(config: dict) -> None:
    """Fill in, in place, the defaults the steps use for keys a configuration leaves out.

    Applied to the copy written as ``config_resolved.yaml`` (``Pipeline._write_resolved_config``), never to
    the live configuration: filling them in early would make a later override conflict with a
    filled-in default (``layers: brain_skull`` with the scalp thickness) and change the head
    model's cache key.
    """
    for section, defaults in _RECORDED_DEFAULTS.items():
        if isinstance(config.get(section), dict):
            for key, value in defaults.items():
                config[section].setdefault(key, value)
    source_type = (config.get('pipeline') or {}).get('source_type')
    ss = config.get('source_space')
    if isinstance(ss, dict) and source_type in ('cartesian', 'volumetric', 'roi_based'):
        kind = 'roi_based' if source_type == 'roi_based' else 'cartesian'
        name = 'volumetric' if kind == 'cartesian' and isinstance(ss.get('volumetric'), dict) else kind
        section = ss.setdefault(name, {}) if ss.get(name) is None else ss[name]
        if isinstance(section, dict):
            for key, value in _SOURCE_SPACE_DEFAULTS[kind].items():
                section.setdefault(key, value)
    if isinstance(ss, dict) and ss.get('source_sampling') == 'monte_carlo':
        if ss.get('monte_carlo') is None:                     # absent, or an explicit null
            ss['monte_carlo'] = {}
        mc = ss['monte_carlo']
        if isinstance(mc, dict):
            for key, value in _MONTE_CARLO_DEFAULTS.items():
                mc.setdefault(key, value)
            if mc.get('debiased_power') is None:
                mc['debiased_power'] = {}
            if isinstance(mc['debiased_power'], dict):
                for key, value in _DEBIASED_POWER_DEFAULTS.items():
                    mc['debiased_power'].setdefault(key, value)
    bem_type = (config.get('pipeline') or {}).get('bem_type')
    bem = (config.get('bem') or {}).get(bem_type) if isinstance(config.get('bem'), dict) else None
    if isinstance(bem, dict) and bem_type in _BEM_DEFAULTS:
        for key, value in _BEM_DEFAULTS[bem_type].items():
            bem.setdefault(key, value)
        if bem_type == 'ellipsoid' and bem['layers'] != 'brain_skull':
            bem.setdefault('scalp_thickness_mm', 0.3)         # a no-scalp head refuses the key


class Config:
    """Pipeline configuration manager."""

    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        # Presets do not merge over default_config.yaml, so a default the steps
        # read with .get() would be absent from config_resolved.yaml. Written
        # explicitly here, a run records which reference it used (X57).
        if isinstance(self._config.get('forward'), dict):
            self._config['forward'].setdefault('average_reference', True)
            # 0.9.2: interpolated channels are dropped unless a config says keep.
            self._config['forward'].setdefault('interpolated_channels', 'drop')
        # 0.9.9: the per-source series is not written unless asked for (debugging).
        if isinstance(self._config.get('outputs'), dict):
            self._config['outputs'].setdefault('save_source_series', False)
        # 0.9.8: roi_based splits its budget exactly and keeps each source in its own parcel
        # unless a config says legacy (0.9.7 and earlier).
        if (self._config.get('pipeline') or {}).get('source_type') == 'roi_based':
            ss = self._config.get('source_space')
            if isinstance(ss, dict) and isinstance(ss.get('roi_based'), dict):
                ss['roi_based'].setdefault('placement_rule', 'contained')
        self._validate()

    @classmethod
    def from_preset(cls, preset_name: str) -> 'Config':
        """Load configuration from preset.

        Parameters
        ----------
        preset_name : str
            Name of preset (e.g., 'sphere_cartesian')

        Returns
        -------
        config : Config
            Loaded configuration
        """
        preset_file = Path(__file__).parent / 'config' / 'presets' / f'{preset_name}.yaml'

        if not preset_file.exists():
            from .methods import preset_withdrawal_reason
            reason = preset_withdrawal_reason(preset_name)
            if reason:
                raise ValueError(reason)
            raise ValueError(f"Preset not found: {preset_name}")

        with open(preset_file) as f:
            config = yaml.safe_load(f)

        config.setdefault('provenance', {}).update(
            {'config_source': 'preset', 'preset': preset_name}
        )

        return cls(config)

    @classmethod
    def from_file(cls, config_file: str) -> 'Config':
        """Load configuration from file.

        Parameters
        ----------
        config_file : str
            Path to configuration YAML file

        Returns
        -------
        config : Config
            Loaded configuration
        """
        with open(config_file) as f:
            config = yaml.safe_load(f)
        if isinstance(config, dict) and isinstance(config.get('config'), dict) \
                and 'source_localization_version' in config:
            raise ValueError(f"{config_file} is a run's record (config_resolved.yaml), not a configuration: "
                             "the configuration is its `config:` block. Save that block as its own file "
                             "to run it again.")

        config.setdefault('provenance', {}).update(
            {'config_source': 'file', 'config_file': str(config_file)}
        )

        return cls(config)

    @classmethod
    def preset_for(cls, bem_type: str, source_type: str) -> str:
        """The preset with this head model and source space: the base one when several match.

        Several presets can share a pair (``shell_ellipsoid`` and ``_extended``; ``ellipsoid_cartesian``
        and ``_extended``); the shortest name is the base. ``volumetric`` is the old name of
        ``cartesian``. Raises ValueError for a pair no preset covers.
        """
        source_type = {'volumetric': 'cartesian'}.get(source_type, source_type)
        from .methods import check_source_type
        check_source_type(source_type)
        preset_dir = Path(__file__).parent / 'config' / 'presets'
        matches, pairs = [], set()
        for f in sorted(preset_dir.glob('*.yaml')):
            pipe = (yaml.safe_load(f.read_text()) or {}).get('pipeline') or {}
            pair = (pipe.get('bem_type'), pipe.get('source_type'))
            pairs.add(pair)
            if pair == (bem_type, source_type):
                matches.append(f.stem)
        if not matches:
            from .methods import WITHDRAWN_PRESET_PAIRS, preset_withdrawal_reason
            if (bem_type, source_type) in WITHDRAWN_PRESET_PAIRS:
                raise ValueError(preset_withdrawal_reason(WITHDRAWN_PRESET_PAIRS[(bem_type, source_type)]))
            known = ', '.join(f'{b}/{s}' for b, s in sorted(pairs))
            raise ValueError(f"No preset has bem_type {bem_type!r} with source_type {source_type!r}. "
                             f"Available pairs: {known}. Use --preset for anything else.")
        return min(matches, key=lambda n: (len(n), n))

    @classmethod
    def from_bem_source(cls, bem_type: str, source_type: str, **overrides) -> 'Config':
        """The preset for this head model and source space (:meth:`preset_for`), with overrides.

        Until 0.9.2 this read ``config/default_config.yaml``, a separate set of defaults that had
        drifted from every preset: dSPM, free orientation forced onto the anatomical surface, and a
        1.5 mm surface spacing. ``--bem X --source Y`` is now a way of naming a preset.

        Parameters
        ----------
        bem_type : str
            'sphere' or 'ellipsoid'
        source_type : str
            'cartesian' (or 'volumetric'), 'shell' or 'roi_based' ('surface' was withdrawn in 0.9.10)
        **overrides : dict
            Additional configuration overrides (use dot notation for nested keys)
        """
        preset = cls.preset_for(bem_type, source_type)
        config = cls.from_preset(preset)
        config.apply_overrides(overrides)
        config._config['provenance']['config_source'] = 'bem_source'
        return config

    def apply_spacing(self, spacing_mm: float) -> str:
        """Set a fixed source grid's spacing on the key its source space reads; returns the key.

        ``--spacing`` wrote ``source_space.spacing_mm``, which nothing reads, until 0.9.2. Source
        spaces without a spacing raise rather than ignore it: shells and roi_based are set by counts,
        and Monte Carlo /
        parcel-subspace pools by ``source_space.monte_carlo.pool_spacing_mm``.
        """
        ss = self._config.setdefault('source_space', {})
        sampling = ss.get('source_sampling') or 'fixed'
        if sampling != 'fixed':
            raise ValueError(f"--spacing sets a fixed grid's spacing; under {sampling} sampling the pool "
                             f"density is source_space.monte_carlo.pool_spacing_mm")
        source_type = (self._config.get('pipeline') or {}).get('source_type')
        if source_type in ('cartesian', 'volumetric'):
            section = 'volumetric' if isinstance(ss.get('volumetric'), dict) else 'cartesian'
        else:
            raise ValueError(f"--spacing applies to the cartesian grid, not {source_type}; set that "
                             f"source space's own keys under source_space instead")
        key = f'source_space.{section}.spacing_mm'
        self.apply_overrides({key: float(spacing_mm)})
        return key

    def apply_overrides(self, overrides: Dict[str, Any]) -> None:
        """Set dotted keys (``'inverse.snr'``), creating sections the config does not have.

        Before 0.9.2 a section missing from the preset raised KeyError, so e.g.
        ``source_space.monte_carlo.n_draws`` could not be set on a preset without that section.
        The result is validated again (0.9.10): before, an override could name a withdrawn source
        space or orientation, or a refused head model, that the config itself would not have passed.
        """
        for key, value in (overrides or {}).items():
            keys = key.split('.')
            d = self._config
            for k in keys[:-1]:
                if not isinstance(d.get(k), dict):
                    d[k] = {}
                d = d[k]
            d[keys[-1]] = value
        if overrides:
            self._validate()

    def apply_head_model(self, name: str) -> None:
        """Set the ellipsoid's layers, conductivities and thicknesses together (``--head-model``, 0.9.15).

        ``no-scalp`` is what the ellipsoid presets carry since 0.9.15; ``scalp`` is the head every earlier
        release built (``methods.HEAD_MODELS``). Four keys have to change together, and a no-scalp head refuses
        a scalp thickness, so this replaces them as one. Overrides applied afterwards still win. Spheres are
        refused: they always have brain, skull and scalp, set by ``bem.sphere.conductivities``.
        """
        import copy
        from .methods import HEAD_MODEL_KEYS, HEAD_MODELS
        if name not in HEAD_MODELS:
            raise ValueError(f"head model must be one of {list(HEAD_MODELS)}, got {name!r}")
        bem_type = (self._config.get('pipeline') or {}).get('bem_type')
        if bem_type != 'ellipsoid':
            raise ValueError(f"the head model ({list(HEAD_MODELS)}) is an ellipsoid option; this configuration's "
                             f"head is bem_type {bem_type!r}, which always has brain, skull and scalp "
                             f"(bem.{bem_type}.conductivities)")
        bem = self._config.setdefault('bem', {})
        section = bem['ellipsoid'] if isinstance(bem.get('ellipsoid'), dict) else bem.setdefault('ellipsoid', {})
        for key, value in HEAD_MODEL_KEYS[name].items():
            if value is None:
                section.pop(key, None)
            else:
                section[key] = copy.deepcopy(value)
        self._validate()

    def apply_atlas(self, atlas_name: str) -> None:
        """Override atlas input paths for a named atlas.

        Only the registry entry's ``inputs:`` block reaches the config. Its
        ``meta:`` block is descriptive (parcel counts, coverage, tier scheme) and
        must not be copied — an earlier version copied every key, which put a
        ``full_brain_coverage`` boolean into ``inputs`` alongside the file paths.

        Parameters
        ----------
        atlas_name : str
            Atlas name; see :data:`ATLAS_DEFINITIONS` for available options.
            Currently 'antwerp', 'allen', 'allen32', 'allen64'.
        """
        # Registry entries are {'inputs': {...}, 'meta': {...}}; the older flat
        # form, where the entry was the path mapping itself, still works.
        atlas_paths = atlas_input_paths(atlas_name)

        if 'inputs' not in self._config:
            self._config['inputs'] = {}
        for key, path in atlas_paths.items():
            if key == 'meta':
                continue
            self._config['inputs'][key] = path

        # The atlas is applied over whatever the preset declared, so the
        # `inputs:` paths alone no longer say which atlas was asked for by name.
        self._config.setdefault('provenance', {})['atlas'] = atlas_name

    @staticmethod
    def atlas_meta(atlas_name: str) -> Dict[str, Any]:
        """Descriptive metadata for a registered atlas (parcel count, coverage).

        Returns an empty dict for an entry that declares no ``meta:`` block.
        """
        entry = ATLAS_DEFINITIONS[resolve_atlas_name(atlas_name)]
        return dict(entry.get('meta', {}))

    def _validate(self):
        """Validate configuration. The field mode (pipeline.mode: field) needs a field section, not a head model.

        Unknown keys are refused (0.9.11; :mod:`.config_schema`): before, a misspelt key was
        accepted and silently left the default in force. Keys no step reads (older presets'
        leftovers) are accepted with a warning.
        """
        import warnings
        from .config_schema import UNREAD, check_keys, describe_unknown
        from .methods import PIPELINE_MODES
        unknown, unread = check_keys(self._config)
        if unknown:
            raise ValueError(describe_unknown(unknown))
        for path in unread:
            reason = UNREAD.get(path) or next(v for k, v in UNREAD.items() if path.startswith(k + '.'))
            warnings.warn(f"configuration key {path} has no effect ({reason}); "
                          "remove it to silence this warning", UserWarning, stacklevel=3)
        mode = (self._config.get('pipeline') or {}).get('mode', 'source') or 'source'
        if mode not in PIPELINE_MODES:
            raise ValueError(f"Unknown pipeline.mode: {mode}. Valid: {', '.join(PIPELINE_MODES)}")
        if mode == 'field':
            if not isinstance(self._config.get('field'), dict) or not self._config['field'].get('template'):
                raise ValueError("pipeline.mode 'field' needs field.template (a frozen field template)")
            self._config.setdefault('inputs', {})
            self._config.setdefault('outputs', {})
            return
        # forward was not required until the 2026-11-18 audit, so a config without it got a
        # KeyError from the EEG step; nor were inputs and outputs until 0.9.11 (KeyError in the
        # first step). electrode has a default for every key, so it may be left out.
        required = ['pipeline', 'bem', 'source_space', 'inverse', 'forward', 'inputs', 'outputs']
        for key in required:
            if key not in self._config:
                raise ValueError(f"Missing required config section: {key}")
        missing = [k for k in ('eeg', 'meg', 'mindist') if k not in (self._config['forward'] or {})]
        if missing:
            raise ValueError(f"forward needs {', '.join('forward.' + k for k in missing)} "
                             "(every preset sets eeg: true, meg: false, mindist: 0.0)")
        self._config.setdefault('electrode', {})
        # 0.9.12: the mesh (default 2562) and the analytic sphere's electrode placement are written
        # here, after every override, so a run records them and the BEM cache key covers them.
        write_head_model_defaults(self._config)
        check_head_model_mesh(self._config)
        _check_regularisation(self._config['inverse'] or {})
        _check_spectral(self._config.get('spectral'))
        from .methods import (check_bem_source_pair, check_bem_type, check_orientation, check_sampling, check_source_type,
                              warn_if_experimental)
        check_source_type(self._config['pipeline'].get('source_type'))
        # The head model and sampling mode are checked here (0.9.12): an unknown or withdrawn value
        # used to pass and fail inside a step (bem_type: tissue), or run (parcel_subspace).
        check_bem_type(self._config['pipeline'].get('bem_type'))
        check_bem_source_pair(self._config['pipeline'].get('bem_type'), self._config['pipeline'].get('source_type'))
        check_sampling((self._config.get('source_space') or {}).get('source_sampling'))
        check_orientation((self._config.get('inverse') or {}).get('orientation'))
        # Once per config build: from_preset with overrides validates twice (0.9.12).
        method = (self._config.get('inverse') or {}).get('method')
        if getattr(self, '_experimental_warned', None) != method and warn_if_experimental(method):
            self._experimental_warned = method
        check_bem_layers(self._config)
        from .source_space.realizations import check_monte_carlo_readout
        check_monte_carlo_readout(self._config)

    def __getitem__(self, key):
        return self._config[key]

    def get(self, key, default=None):
        return self._config.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self._config.copy()
