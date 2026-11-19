"""Step 3: BEM Model Construction.

Build boundary element model (sphere or ellipsoid) for forward modeling.
Implements caching to avoid recomputing BEM models for the same atlas.
"""

import mne
import pickle
import hashlib
import json
from pathlib import Path
from datetime import datetime


def get_brain_checksum(brain_file):
    """
    Compute SHA256 checksum of brain volume file for cache validation.

    Parameters
    ----------
    brain_file : Path
        Path to brain volume file

    Returns
    -------
    checksum : str
        SHA256 checksum as hex string
    """
    with open(brain_file, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_bem_cache_path(config):
    """
    Get path to BEM cache directory in the study output folder.

    Parameters
    ----------
    config : Config
        Pipeline configuration

    Returns
    -------
    cache_dir : Path
        Path to BEM cache directory
    """
    # Create cache directory in the study output directory
    output_dir = Path(config['outputs']['dir'])
    cache_dir = output_dir / 'bem_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)

    return cache_dir


def get_bem_cache_files(config):
    """
    Get paths to BEM cache files (model + params).

    Parameters
    ----------
    config : Config
        Pipeline configuration

    Returns
    -------
    model_file : Path
        Path to BEM model pickle file
    params_file : Path
        Path to BEM parameters JSON file
    """
    cache_dir = get_bem_cache_path(config)
    bem_type = config['pipeline']['bem_type']
    n_layers = config['bem'][bem_type]['n_layers']
    if bem_type == 'ellipsoid':
        # Named by the surfaces built, which is always three (no-scalp builds the bone as two
        # shells). Readers of finished runs (locate.geometry, validation) open ellipsoid_3layer.pkl,
        # and one name per output directory means a stale model of another kind is never read.
        n_layers = 3

    cache_name = f"{bem_type}_{n_layers}layer"
    model_file = cache_dir / f"{cache_name}.pkl"
    params_file = cache_dir / f"{cache_name}_params.json"

    return model_file, params_file


#: Settings that control caching itself, not the head model.
_CACHE_CONTROL_KEYS = frozenset({'use_cache', 'force_recreate'})


def geometry_signature(config, previous_outputs=None):
    """sha256 of everything the head model is built from, besides the mask and volume files.

    That is the whole ``bem.<type>`` section except the cache switches, and, for a sphere
    centred under the electrodes, the electrode positions it is centred on. Before 0.9.2 the
    cache compared only conductivities and the layer count, so a rerun into the same output
    directory with a different margin, offset, thickness, radius or ``numerical`` setting
    silently reused the old head model.
    """
    bem_type = config['pipeline']['bem_type']
    section = {k: v for k, v in (config['bem'].get(bem_type) or {}).items()
               if k not in _CACHE_CONTROL_KEYS}
    payload = {'bem_type': bem_type, 'bem': section}
    info = (previous_outputs or {}).get('info')
    if bem_type == 'sphere' and section.get('electrode_centered') and info is not None:
        payload['electrodes_mm'] = [[round(float(c) * 1000, 6) for c in ch['loc'][:3]]
                                    for ch in info['chs']]
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def validate_bem_cache(config, params_file, previous_outputs=None):
    """
    Check if cached BEM is valid for current config.

    Validates that:
    - Cache file exists
    - Atlas file hasn't changed (checksum)
    - BEM parameters match current config

    Parameters
    ----------
    config : Config
        Pipeline configuration
    params_file : Path
        Path to cached parameters JSON file

    Returns
    -------
    valid : bool
        True if cache is valid, False otherwise
    """
    if not params_file.exists():
        return False

    try:
        with open(params_file, 'r') as f:
            cached_params = json.load(f)
    except Exception as e:
        print(f"  ⚠️  Failed to load cache metadata: {e}")
        return False

    # Check brain volume hasn't changed
    package_dir = Path(__file__).parent.parent
    brain_file = package_dir / config['inputs']['brain_volume']
    current_checksum = get_brain_checksum(brain_file)

    if cached_params.get('brain_checksum') != current_checksum:
        print("  ⚠️  Brain volume file has changed, BEM cache invalid")
        return False

    # The head model is fitted to the brain mask, not the volume. Caches written
    # before 0.9.2 carry no mask checksum and are rebuilt once.
    from ..utils.atlas import resolve_bem_brain_mask
    if cached_params.get('brain_mask_checksum') != get_brain_checksum(resolve_bem_brain_mask(config)):
        print("  ⚠️  Brain mask has changed (or cache predates mask tracking), BEM cache invalid")
        return False

    # Check BEM type matches
    bem_type = config['pipeline']['bem_type']
    if cached_params.get('bem_type') != bem_type:
        return False

    # Check conductivities match
    if cached_params.get('conductivities') != config['bem'][bem_type]['conductivities']:
        print("  ⚠️  Conductivities changed, BEM cache invalid")
        return False

    # Check number of layers
    if cached_params.get('n_layers') != config['bem'][bem_type]['n_layers']:
        print("  ⚠️  Number of layers changed, BEM cache invalid")
        return False

    # Every other geometry setting (0.9.2). Caches written before carry no signature and
    # are rebuilt once.
    if cached_params.get('geometry_signature') != geometry_signature(config, previous_outputs):
        print("  ⚠️  Head-model settings changed (or cache predates the geometry signature), "
              "BEM cache invalid")
        return False

    print(f"  ✓ Valid BEM cache found (created: {cached_params.get('creation_date', 'unknown')})")
    return True


def surface_ids_are_stale(bem_model):
    """True if a cached BEM carries the pre-correction layer ids.

    Surfaces are stored inner to outer, so their ids must read BRAIN, SKULL,
    HEAD (1, 3, 4). Older caches hold [4, 3, 1], which makes
    `_bem_find_surface(bem, 'inner_skull')` return the scalp and the source
    containment check in `_prepare_for_forward` far too permissive.
    """
    surfs = bem_model.get('surfs') if isinstance(bem_model, dict) else None
    if not surfs:
        return False  # analytical sphere BEM has no surfaces to check
    expected = [
        mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN,
        mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL,
        mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD,
    ]
    return [s.get('id') for s in surfs] != expected[:len(surfs)]


def save_bem_cache(config, bem_model, bem_params, previous_outputs=None):
    """
    Save BEM model and parameters to cache.

    Parameters
    ----------
    config : Config
        Pipeline configuration
    bem_model : mne.bem.ConductorModel or dict
        BEM model to cache
    bem_params : dict
        BEM parameters
    """
    model_file, params_file = get_bem_cache_files(config)

    # Save model
    with open(model_file, 'wb') as f:
        pickle.dump(bem_model, f)

    # Save metadata
    bem_type = config['pipeline']['bem_type']
    package_dir = Path(__file__).parent.parent
    brain_file = package_dir / config['inputs']['brain_volume']
    from ..utils.atlas import resolve_bem_brain_mask

    from .. import __version__

    cache_metadata = {
        'bem_type': bem_type,
        'n_layers': config['bem'][bem_type]['n_layers'],
        'conductivities': config['bem'][bem_type]['conductivities'],
        'brain_file': brain_file.name,
        'brain_checksum': get_brain_checksum(brain_file),
        'brain_mask_file': str(resolve_bem_brain_mask(config)),
        'brain_mask_checksum': get_brain_checksum(resolve_bem_brain_mask(config)),
        'geometry_signature': geometry_signature(config, previous_outputs),
        'creation_date': datetime.now().isoformat(),
        'package_version': __version__,
        'parameters': bem_params
    }

    with open(params_file, 'w') as f:
        json.dump(cache_metadata, f, indent=2)

    print(f"  ✓ BEM model cached to {model_file.name}")


def run(config, previous_outputs):
    """
    Build BEM model with caching support.

    Workflow:
    1. Check if cached BEM exists and is valid
    2. If valid cache: load and return
    3. If no cache or invalid: create BEM, save to cache, return

    Parameters
    ----------
    config : Config
        Pipeline configuration
    previous_outputs : dict
        Outputs from step 1 (not used for BEM creation)

    Returns
    -------
    outputs : dict
        Dictionary containing:
        - 'bem': BEM model (mne.bem.ConductorModel or dict)
        - 'bem_type': str - Type of BEM ('sphere' or 'ellipsoid')
        - 'bem_params': dict - BEM parameters (center, radii, etc.)
    """
    bem_type = config['pipeline']['bem_type']
    print(f"BEM Type: {bem_type}")

    # Check if caching is enabled
    use_cache = config['bem'][bem_type].get('use_cache', True)
    force_recreate = config['bem'][bem_type].get('force_recreate', False)

    # Get cache file paths
    model_file, params_file = get_bem_cache_files(config)

    # Try to load from cache
    cached = None
    if use_cache and not force_recreate and model_file.exists() and validate_bem_cache(config, params_file, previous_outputs):
        print(f"Loading cached BEM model from {model_file.name}...")

        with open(model_file, 'rb') as f:
            candidate = pickle.load(f)

        if surface_ids_are_stale(candidate):
            # Caches written before the layer ids were corrected hold them in
            # the old [4, 3, 1] order, which sends `_bem_find_surface` to the
            # wrong surface. The metadata does not record ids, so the check has
            # to read the model itself. Rebuild: bem/solution.py orders the
            # surfaces by id for MNE's solver, so stale ids would solve the
            # wrong model (its nesting check refuses them).
            print("  ⚠️  Cached BEM has outdated layer ids, rebuilding")
        else:
            cached = candidate

    if cached is not None:
        bem_model = cached
        with open(params_file, 'r') as f:
            cached_metadata = json.load(f)
            bem_params = cached_metadata['parameters']

        n_layers = cached_metadata.get('n_layers', len(cached_metadata.get('conductivities', [])))
        print(f"✓ Loaded cached {bem_type} BEM ({n_layers} layers)")

    else:
        # Create new BEM
        if force_recreate:
            print(f"Force recreating {bem_type} BEM model (--recreate-bem flag)")
        elif not use_cache:
            print(f"Creating {bem_type} BEM model (caching disabled)")
        else:
            print(f"Creating new {bem_type} BEM model...")
            print("  (This will be cached for future runs)")

        # Call appropriate BEM creation function
        if bem_type == 'sphere':
            from ..bem import sphere
            bem_model, bem_params = sphere.create_bem(config, previous_outputs)
        elif bem_type == 'ellipsoid':
            from ..bem import ellipsoid
            bem_model, bem_params = ellipsoid.create_bem(config, previous_outputs)
        else:
            raise ValueError(f"Unknown BEM type: {bem_type}")

        print(f"✓ Created {bem_type} BEM model")

        # Save to cache (if caching enabled)
        if use_cache:
            save_bem_cache(config, bem_model, bem_params, previous_outputs)

    return {
        'bem': bem_model,
        'bem_type': bem_type,
        'bem_params': bem_params
    }
