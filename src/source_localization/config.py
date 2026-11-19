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
            from .methods import WITHDRAWN_PRESETS, WITHDRAWN_SOURCE_SPACES
            if preset_name in WITHDRAWN_PRESETS:
                raise ValueError(f"Preset {preset_name!r} was withdrawn. "
                                 + WITHDRAWN_SOURCE_SPACES[WITHDRAWN_PRESETS[preset_name]])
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
        """Validate configuration. The field mode (pipeline.mode: field) needs a field section, not a head model."""
        from .methods import PIPELINE_MODES
        mode = (self._config.get('pipeline') or {}).get('mode', 'source') or 'source'
        if mode not in PIPELINE_MODES:
            raise ValueError(f"Unknown pipeline.mode: {mode}. Valid: {', '.join(PIPELINE_MODES)}")
        if mode == 'field':
            if not isinstance(self._config.get('field'), dict) or not self._config['field'].get('template'):
                raise ValueError("pipeline.mode 'field' needs field.template (a frozen field template)")
            self._config.setdefault('inputs', {})
            self._config.setdefault('outputs', {})
            return
        required = ['pipeline', 'bem', 'source_space', 'inverse']
        for key in required:
            if key not in self._config:
                raise ValueError(f"Missing required config section: {key}")
        from .methods import check_orientation, check_source_type
        check_source_type(self._config['pipeline'].get('source_type'))
        check_orientation((self._config.get('inverse') or {}).get('orientation'))
        check_bem_layers(self._config)

    def __getitem__(self, key):
        return self._config[key]

    def get(self, key, default=None):
        return self._config.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self._config.copy()
