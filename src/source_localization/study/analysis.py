"""
Analysis Module - MNE Wrappers for Batch Analysis

Provides simple functions that wrap MNE-Python and MNE-Connectivity
to compute spectral and connectivity analyses, saving results to
the study folder hierarchy.

This module uses MNE's optimized implementations internally while
providing a simple interface that integrates with our pipeline outputs.

Usage:
    from source_localization.study import analyze_subject, analyze_study

    # Analyze single subject
    analyze_subject(subject_dir, bands=['low_gamma', 'theta'], connectivity=['coherence'])

    # Analyze all subjects in study
    analyze_study(study_config, n_jobs=4)

Author: Claude Code
Date: 2026-01-26
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from concurrent.futures import as_completed

import numpy as np
import pandas as pd

from ..utils.parallel import process_pool

logger = logging.getLogger(__name__)

# Default frequency bands
DEFAULT_BANDS = {
    'delta': (1, 4),
    'theta': (4, 10),
    'alpha': (10, 13),
    'beta': (13, 30),
    'low_gamma': (30, 55),
    'high_gamma': (65, 100),
}

# Default connectivity methods
DEFAULT_CONNECTIVITY_METHODS = ['coherence']

#: Which band limits a subject's analysis files were computed with (0.9.12). Before, band_power.csv and
#: connectivity_*.csv were reused whenever they existed, keyed by band name only, so a study analysed once kept
#: its first bands even after its study file's bands changed.
BANDS_RECORD = "bands.json"

#: Which series study analyze takes band power of (0.9.14, D6). ``component_sum``: per parcel, the sum of the band
#: powers of its x, y and z component series (the run's ``step6_roi_timeseries_vector.pkl``), and the signed series
#: for a parcel the run has no components for (one-component sources, or a run made before 0.9.14: such a subject
#: is logged). ``signed``: the signed series for every parcel, as before 0.9.14. Connectivity always uses the
#: signed series. Recorded in bands.json as ``band_power_series`` (asked) and ``band_power_from`` (what the file
#: used); a change in what it used recomputes band_power.csv.
BAND_POWER_SERIES = ("component_sum", "signed")
VECTOR_FILE = "step6_roi_timeseries_vector.pkl"


def band_file_stem(name: str) -> str:
    """A file-name-safe stem for a band name: ``'Low Gamma'`` -> ``'low_gamma'`` (0.9.12; before, the display name
    went into the file name as written, so FORGE's ``connectivity_coherence_Low Gamma.csv`` was never found by
    ``collect_connectivity_matrices(band='low_gamma')``). The display name stays in band_power.csv."""
    import re
    stem = re.sub(r'[^0-9a-zA-Z]+', '_', str(name)).strip('_').lower()
    if not stem:
        raise ValueError(f"band name {name!r} has no letters or digits to name a file by")
    return stem


def _limits(bands: Dict[str, Tuple[float, float]]) -> Dict[str, List[float]]:
    return {str(k): [float(v[0]), float(v[1])] for k, v in bands.items()}


def _read_bands_record(analysis_dir: Path) -> Optional[Dict[str, Dict[str, List[float]]]]:
    """The recorded limits, or, for files written before 0.9.12 (no record), the old defaults they were computed
    with (study analyze always used DEFAULT_BANDS then). None when the subject has no analysis files at all."""
    f = analysis_dir / BANDS_RECORD
    if f.exists():
        rec = json.loads(f.read_text())
        # Records before 0.9.14 have no series: their band power was always the signed series.
        return {'band_power': rec.get('band_power') or {}, 'connectivity': rec.get('connectivity') or {},
                'band_power_series': rec.get('band_power_series', 'signed'),
                'band_power_from': rec.get('band_power_from', 'signed')}
    if any(analysis_dir.glob('band_power.csv')) or any(analysis_dir.glob('connectivity_*.csv')):
        old = _limits(DEFAULT_BANDS)
        return {'band_power': old, 'connectivity': old, 'band_power_series': 'signed', 'band_power_from': 'signed'}
    return None


def _read_components(subject_dir: Path) -> Dict[str, np.ndarray]:
    """The run's per-parcel component series ({parcel: (n_components, n_times)}), or {} if it wrote none."""
    import pickle
    for f in (subject_dir / "pipeline" / "data" / VECTOR_FILE, subject_dir / "roi_timeseries" / VECTOR_FILE):
        if f.exists():
            with open(f, 'rb') as fh:
                vec = pickle.load(fh)
            return {str(k): np.asarray(v) for k, v in vec.items()
                    if v is not None and np.ndim(v) == 2 and len(v) > 1}
    return {}


def analyze_subject(
    subject_dir: Union[str, Path],
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    connectivity_methods: Optional[List[str]] = None,
    connectivity_bands: Optional[List[str]] = None,
    overwrite: bool = False,
    epoch_length: float = 2.0,
    band_power_series: str = "component_sum",
) -> Dict[str, Any]:
    """
    Run spectral and connectivity analysis on a single subject.

    Uses MNE-Python for spectral analysis and MNE-Connectivity for
    connectivity measures. Results are saved to subject_dir/analysis/.

    Args:
        subject_dir: Path to subject output directory (contains roi_timeseries/)
        bands: Dict of band_name -> (fmin, fmax). Default: delta, theta, alpha, beta, low_gamma, high_gamma
        connectivity_methods: List of methods: 'coherence', 'plv', 'wpli', 'imcoh'
        connectivity_bands: Which bands to compute connectivity for (default: all)
        overwrite: Overwrite existing analysis files
        epoch_length: For continuous data, epoch into segments of this length (seconds)
                      for connectivity analysis. Default: 2.0s
        band_power_series: 'component_sum' (default, 0.9.14) or 'signed' (before); see BAND_POWER_SERIES.

    Returns:
        Dict with 'band_power' and 'connectivity' results

    Outputs saved:
        analysis/band_power.csv - Power per ROI per band
        analysis/connectivity_{method}_{band stem}.csv - Connectivity matrices (band_file_stem)
        analysis/bands.json - The band limits the files were computed with
    """
    import mne

    subject_dir = Path(subject_dir)
    roi_file = subject_dir / "roi_timeseries" / "roi_timeseries_signed.set"

    if not roi_file.exists():
        # Try pipeline subdirectory
        roi_file = subject_dir / "pipeline" / "data" / "roi_timeseries_signed.set"

    if not roi_file.exists():
        raise FileNotFoundError(f"ROI timeseries not found: {roi_file}")

    # Create analysis directory
    analysis_dir = subject_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)

    # Use defaults if not specified
    bands = bands or DEFAULT_BANDS
    connectivity_methods = connectivity_methods or DEFAULT_CONNECTIVITY_METHODS
    connectivity_bands = connectivity_bands or list(bands.keys())
    unknown = [b for b in connectivity_bands if b not in bands]
    if unknown:
        raise ValueError(
            f"connectivity_bands {unknown} are not in bands {list(bands)}. "
            f"Note DEFAULT_BANDS splits gamma into low_gamma and high_gamma."
        )
    stems = {b: band_file_stem(b) for b in bands}
    clash = sorted({s for s in stems.values() if list(stems.values()).count(s) > 1})
    if clash:
        raise ValueError(f"band names {[b for b in bands if stems[b] in clash]} share a file name ({clash})")

    if band_power_series not in BAND_POWER_SERIES:
        raise ValueError(f"band_power_series must be one of {BAND_POWER_SERIES}, not {band_power_series!r}")
    components = _read_components(subject_dir) if band_power_series == "component_sum" else {}

    # Files computed with other band limits, or from another series, are recomputed, not reused (0.9.12, 0.9.14).
    wanted = _limits(bands)
    recorded = _read_bands_record(analysis_dir) or {'band_power': {}, 'connectivity': {}}
    record = {'band_power': dict(recorded['band_power']), 'connectivity': dict(recorded['connectivity'])}
    for key in ('band_power_series', 'band_power_from'):
        if key in recorded:
            record[key] = recorded[key]

    results = {}

    # Load data with MNE
    logger.info(f"Loading {roi_file}")
    raw = None
    epochs = None
    try:
        # Try loading as epochs first
        epochs = mne.io.read_epochs_eeglab(str(roi_file), verbose=False)
        data = epochs.get_data()  # (n_epochs, n_channels, n_times)
        sfreq = epochs.info['sfreq']
        ch_names = epochs.ch_names
        is_epoched = True
    except Exception:
        # Fall back to raw
        raw = mne.io.read_raw_eeglab(str(roi_file), preload=True, verbose=False)
        data = raw.get_data()  # (n_channels, n_times)
        sfreq = raw.info['sfreq']
        ch_names = raw.ch_names
        is_epoched = False

    # What the band power will be taken from: each parcel's components where the run has them.
    from_components = [c for c in ch_names if c in components]
    if band_power_series == "signed" or not from_components:
        band_power_from = "signed"
    else:
        band_power_from = "components" if len(from_components) == len(ch_names) else "components where available"
    if band_power_series == "component_sum" and len(from_components) < len(ch_names):
        logger.warning(f"{subject_dir.name}: {len(ch_names) - len(from_components)} of {len(ch_names)} parcels have no "
                       f"component series ({VECTOR_FILE}: run made before 0.9.14, or one-component sources); their "
                       f"band power is from the signed series")
    # What the file was computed from decides, not what was asked: asking for components on a run without them
    # gives the signed series' band power, the same file as before.
    bp_stale = recorded['band_power'] != wanted or recorded.get('band_power_from') != band_power_from

    # Compute band power
    band_power_file = analysis_dir / "band_power.csv"
    if band_power_file.exists() and bp_stale and not overwrite:
        logger.warning(f"{band_power_file} was computed with bands {recorded['band_power']} from "
                       f"{recorded.get('band_power_from')}; recomputing with {wanted} from {band_power_from}")
    if overwrite or bp_stale or not band_power_file.exists():
        logger.info("Computing band power...")
        band_power_df = _compute_band_power(data, sfreq, ch_names, bands, is_epoched,
                                            components={c: components[c] for c in from_components})
        band_power_df.to_csv(band_power_file, index=False)
        logger.info(f"Saved: {band_power_file}")
        results['band_power'] = band_power_df
        record['band_power'] = wanted
        record['band_power_series'] = band_power_series
        record['band_power_from'] = band_power_from
        (analysis_dir / BANDS_RECORD).write_text(json.dumps(record, indent=1))
    else:
        logger.info(f"Band power exists, skipping (use overwrite=True to recompute)")
        results['band_power'] = pd.read_csv(band_power_file)

    # For connectivity, create epochs from continuous data if needed
    if connectivity_methods and not is_epoched and raw is not None:
        logger.info(f"Creating {epoch_length}s epochs from continuous data for connectivity...")
        epochs = mne.make_fixed_length_epochs(
            raw, duration=epoch_length, preload=True, verbose=False
        )
        logger.info(f"Created {len(epochs)} epochs")
        is_epoched = True

    # Compute connectivity
    if connectivity_methods and is_epoched:
        results['connectivity'] = {}

        for method in connectivity_methods:
            for band_name in connectivity_bands:
                conn_file = analysis_dir / f"connectivity_{method}_{stems[band_name]}.csv"
                stale = recorded['connectivity'].get(band_name) != wanted[band_name]
                if conn_file.exists() and stale and not overwrite:
                    logger.warning(f"{conn_file.name} was computed with {band_name} = "
                                   f"{recorded['connectivity'].get(band_name)}; recomputing with "
                                   f"{wanted[band_name]}")

                if overwrite or stale or not conn_file.exists():
                    logger.info(f"Computing {method} connectivity for {band_name}...")
                    fmin, fmax = bands[band_name]

                    try:
                        conn_matrix = _compute_connectivity(
                            epochs, method, fmin, fmax
                        )
                        conn_df = pd.DataFrame(
                            conn_matrix,
                            index=ch_names,
                            columns=ch_names
                        )
                        conn_df.to_csv(conn_file)
                        logger.info(f"Saved: {conn_file}")
                        results['connectivity'][f"{method}_{band_name}"] = conn_matrix
                        record['connectivity'][band_name] = wanted[band_name]
                        (analysis_dir / BANDS_RECORD).write_text(json.dumps(record, indent=1))
                    except Exception as e:
                        logger.warning(f"Failed to compute {method} for {band_name}: {e}")
                else:
                    logger.info(f"Connectivity {method}_{band_name} exists, skipping")

    elif connectivity_methods and not is_epoched:
        logger.warning("Connectivity requires epoched data. Skipping connectivity analysis.")

    return results


def _compute_band_power(
    data: np.ndarray,
    sfreq: float,
    ch_names: List[str],
    bands: Dict[str, Tuple[float, float]],
    is_epoched: bool,
    components: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """Compute band power using MNE's Welch method.

    A parcel in ``components`` ({name: (n_components, n_times)}) gets the sum of its components' band powers
    (0.9.14, D6); the others get their own series' band power. Components are continuous, as the pipeline's
    ROI series are.
    """
    from mne.time_frequency import psd_array_welch

    # Average across epochs if needed
    if is_epoched and data.ndim == 3:
        # (n_epochs, n_channels, n_times) -> (n_channels, n_times)
        data_2d = data.mean(axis=0)
    else:
        data_2d = data
    components = components or {}

    def welch(x):
        return psd_array_welch(x, sfreq=sfreq, fmin=0.5, fmax=min(100, sfreq / 2 - 1),
                               n_fft=min(256, x.shape[-1]), verbose=False)

    # Compute PSD
    psds, freqs = welch(data_2d)

    # Extract band power
    rows = []
    for ch_idx, ch_name in enumerate(ch_names):
        if ch_name in components:
            comp_psd, comp_freqs = welch(np.asarray(components[ch_name], float))
            psd, f, series = comp_psd.sum(axis=0), comp_freqs, 'components'
        else:
            psd, f, series = psds[ch_idx], freqs, 'signed'
        for band_name, (fmin, fmax) in bands.items():
            freq_mask = (f >= fmin) & (f <= fmax)
            if not np.any(freq_mask):
                continue

            power = np.mean(psd[freq_mask])
            power_db = 10 * np.log10(power + 1e-20)

            rows.append({
                'roi': ch_name,
                'band': band_name,
                'fmin': fmin,
                'fmax': fmax,
                'power': power,
                'power_db': power_db,
                'series': series,
            })

    return pd.DataFrame(rows)


def _compute_connectivity(
    epochs,
    method: str,
    fmin: float,
    fmax: float
) -> np.ndarray:
    """Compute connectivity using MNE-Connectivity."""
    try:
        from mne_connectivity import spectral_connectivity_epochs
    except ImportError:
        raise ImportError(
            "mne-connectivity is required for connectivity analysis. "
            "Install with: pip install mne-connectivity"
        )

    # Map method names to MNE-Connectivity names
    method_map = {
        'coherence': 'coh',
        'coh': 'coh',
        'plv': 'plv',
        'wpli': 'wpli',
        'imcoh': 'imcoh',
        'pli': 'pli',
    }

    mne_method = method_map.get(method.lower(), method)

    # Compute connectivity
    conn = spectral_connectivity_epochs(
        epochs,
        method=mne_method,
        mode='multitaper',
        fmin=fmin,
        fmax=fmax,
        faverage=True,  # Average over frequency band
        verbose=False
    )

    # Extract matrix
    # conn.get_data() returns (n_connections,) for faverage=True
    # We need to reshape to (n_channels, n_channels)
    n_channels = len(epochs.ch_names)
    data = conn.get_data(output='dense')

    # Handle different output shapes
    if data.ndim == 3:
        # (n_channels, n_channels, n_freqs)
        data = data.mean(axis=-1)
    elif data.ndim == 1:
        # Reshape from upper triangle to full matrix
        matrix = np.zeros((n_channels, n_channels))
        idx = np.triu_indices(n_channels, k=1)
        matrix[idx] = data
        matrix = matrix + matrix.T
        np.fill_diagonal(matrix, 1.0)
        data = matrix

    return data


def analyze_study(
    config: 'StudyConfig',
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    connectivity_methods: Optional[List[str]] = None,
    connectivity_bands: Optional[List[str]] = None,
    n_jobs: int = 1,
    overwrite: bool = False,
    subjects: Optional[List[str]] = None,
    epoch_length: float = 2.0,
    band_power_series: str = "component_sum",
) -> pd.DataFrame:
    """
    Run analysis on all subjects in a study.

    Args:
        config: StudyConfig object
        bands: Frequency bands to analyze
        connectivity_methods: Connectivity methods to compute
        connectivity_bands: Which bands to compute connectivity for
        n_jobs: Number of parallel jobs
        overwrite: Overwrite existing analysis
        subjects: Optional list of subject IDs (default: all)
        epoch_length: For continuous data, epoch into segments of this length (seconds)
        band_power_series: 'component_sum' (default, 0.9.14) or 'signed' (before); see BAND_POWER_SERIES

    Returns:
        Combined DataFrame with all subjects' band power

    Outputs:
        - Per-subject: analysis/band_power.csv, analysis/connectivity_*.csv
        - Group: group/group_band_power.csv
    """
    from .config import StudyConfig

    # The study's own bands (0.9.12); before, a study file's bands were ignored and DEFAULT_BANDS always used.
    bands = bands or config.bands
    connectivity_methods = connectivity_methods or DEFAULT_CONNECTIVITY_METHODS

    # Get subjects to analyze
    if subjects:
        subjects_to_analyze = [s for s in config.subjects if s.subject_id in subjects]
    else:
        subjects_to_analyze = config.subjects

    logger.info(f"Analyzing {len(subjects_to_analyze)} subjects...")

    # Analyze subjects
    all_results = []

    if n_jobs == 1:
        for subject in subjects_to_analyze:
            output_dir = config.get_subject_output_dir(subject)
            try:
                result = analyze_subject(
                    output_dir,
                    bands=bands,
                    connectivity_methods=connectivity_methods,
                    connectivity_bands=connectivity_bands,
                    overwrite=overwrite,
                    epoch_length=epoch_length,
                    band_power_series=band_power_series,
                )
                if 'band_power' in result:
                    df = result['band_power'].copy()
                    df['subject_id'] = subject.subject_id
                    df['group'] = subject.group
                    all_results.append(df)
                logger.info(f"Subject {subject.subject_id}: OK")
            except Exception as e:
                logger.error(f"Subject {subject.subject_id}: {e}")
    else:
        # Parallel processing
        with process_pool(n_jobs) as executor:
            futures = {}
            for subject in subjects_to_analyze:
                output_dir = config.get_subject_output_dir(subject)
                future = executor.submit(
                    analyze_subject,
                    output_dir,
                    bands=bands,
                    connectivity_methods=connectivity_methods,
                    connectivity_bands=connectivity_bands,
                    overwrite=overwrite,
                    epoch_length=epoch_length,
                    band_power_series=band_power_series,
                )
                futures[future] = subject

            for future in as_completed(futures):
                subject = futures[future]
                try:
                    result = future.result()
                    if 'band_power' in result:
                        df = result['band_power'].copy()
                        df['subject_id'] = subject.subject_id
                        df['group'] = subject.group
                        all_results.append(df)
                    logger.info(f"Subject {subject.subject_id}: OK")
                except Exception as e:
                    logger.error(f"Subject {subject.subject_id}: {e}")

    # Combine and save group results
    if all_results:
        group_df = pd.concat(all_results, ignore_index=True)

        # Reorder columns
        cols = ['subject_id', 'group', 'roi', 'band', 'fmin', 'fmax', 'power', 'power_db', 'series']
        group_df = group_df[[c for c in cols if c in group_df.columns]]

        # Save
        config.group_dir.mkdir(exist_ok=True)
        group_file = config.group_dir / "group_band_power.csv"
        group_df.to_csv(group_file, index=False)
        logger.info(f"Saved group results: {group_file}")

        return group_df

    return pd.DataFrame()


def collect_connectivity_matrices(
    config: 'StudyConfig',
    method: str = 'coherence',
    band: str = 'low_gamma',
    subjects: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Collect connectivity matrices from all subjects.

    Args:
        config: StudyConfig object
        method: Connectivity method
        band: Frequency band: a band name or its file stem ('low_gamma' finds 'Low Gamma'; band_file_stem)
        subjects: Optional list of subject IDs

    Returns:
        Dict mapping subject_id -> connectivity matrix
    """
    if subjects:
        subjects_to_collect = [s for s in config.subjects if s.subject_id in subjects]
    else:
        subjects_to_collect = config.subjects

    matrices = {}

    for subject in subjects_to_collect:
        output_dir = config.get_subject_output_dir(subject)
        conn_file = output_dir / "analysis" / f"connectivity_{method}_{band_file_stem(band)}.csv"

        if conn_file.exists():
            df = pd.read_csv(conn_file, index_col=0)
            matrices[subject.subject_id] = df.values
        else:
            logger.warning(f"Missing connectivity for {subject.subject_id}")

    return matrices


def compute_group_connectivity(
    config: 'StudyConfig',
    method: str = 'coherence',
    band: str = 'low_gamma',
    subjects: Optional[List[str]] = None,
    by_group: bool = True,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute average connectivity matrix across subjects.

    Args:
        config: StudyConfig object
        method: Connectivity method
        band: Frequency band
        subjects: Optional list of subject IDs
        by_group: If True, return dict of group -> average matrix

    Returns:
        Average connectivity matrix, or dict by group
    """
    matrices = collect_connectivity_matrices(config, method, band, subjects)

    if not matrices:
        raise ValueError("No connectivity matrices found")

    if by_group:
        # Group by experimental group
        group_matrices = {}
        for subject in config.subjects:
            if subject.subject_id in matrices:
                group = subject.group or 'unknown'
                if group not in group_matrices:
                    group_matrices[group] = []
                group_matrices[group].append(matrices[subject.subject_id])

        # Average within groups
        result = {}
        for group, mats in group_matrices.items():
            result[group] = np.mean(mats, axis=0)

        # Save
        config.group_dir.mkdir(exist_ok=True)
        for group, mat in result.items():
            # Get ROI names from first matrix
            sample_file = list(Path(config.derivatives_dir).glob(
                f"*/analysis/connectivity_{method}_{band_file_stem(band)}.csv"
            ))[0]
            roi_names = pd.read_csv(sample_file, index_col=0).index.tolist()

            df = pd.DataFrame(mat, index=roi_names, columns=roi_names)
            safe_group = group.replace('/', '_').replace(' ', '_')
            out_file = config.group_dir / f"connectivity_{method}_{band_file_stem(band)}_{safe_group}.csv"
            df.to_csv(out_file)
            logger.info(f"Saved: {out_file}")

        return result
    else:
        # Average across all subjects
        return np.mean(list(matrices.values()), axis=0)
