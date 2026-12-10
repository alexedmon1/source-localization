"""
Study Configuration Module

Defines the configuration structure for multi-subject EEG studies with source localization.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml


@dataclass
class SubjectInfo:
    """Information about a single subject in the study."""

    subject_id: str
    eeg_file: Path
    group: Optional[str] = None
    session: Optional[str] = None
    recording: Optional[int] = None
    date: Optional[str] = None
    notes: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure eeg_file is a Path object."""
        if isinstance(self.eeg_file, str):
            self.eeg_file = Path(self.eeg_file)

    @property
    def output_id(self) -> str:
        """Generate output folder name for this subject."""
        parts = [f"sub-{self.subject_id}"]
        if self.session:
            parts.append(f"ses-{self.session}")
        if self.recording:
            parts.append(f"rec-{self.recording}")
        return "_".join(parts)


#: The atlas a *new* study file names (``study init``, :meth:`StudyConfig.from_folder`), 0.9.12. A study file
#: without ``pipeline.atlas`` still runs on the preset's atlas (Antwerp), as before: only new files change.
NEW_STUDY_ATLAS = "allen32"

#: Default analysis bands, used when a study file defines none (``bands:``).
DEFAULT_STUDY_BANDS = {
    'delta': (1, 4),
    'theta': (4, 10),
    'alpha': (10, 13),
    'beta': (13, 30),
    'low_gamma': (30, 55),
    'high_gamma': (65, 100),
}


def _study_bands(data: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    """The study's analysis bands: top-level ``bands:`` (the key source-analytics reads too), else the older
    ``analysis.frequency_bands``, else the defaults. ``study analyze`` uses them from 0.9.12; before, it always
    used the defaults and a study's own bands were silently ignored."""
    raw = data.get('bands') or ((data.get('analysis') or {}).get('frequency_bands')) or DEFAULT_STUDY_BANDS
    if not isinstance(raw, dict):
        raise ValueError(f"the study's bands must be a mapping of name -> [low, high], got {type(raw).__name__}")
    out = {}
    for name, limits in raw.items():
        try:
            lo, hi = limits
            ok = 0 <= float(lo) < float(hi)
        except (TypeError, ValueError):
            raise ValueError(f"band {name!r} must be [low, high] in Hz, got {limits!r}") from None
        if not ok:
            raise ValueError(f"band {name!r} must have 0 <= low < high, got {limits!r}")
        out[str(name)] = (lo, hi)                    # as written: band_power.csv records them unchanged
    return out


def _warn_unread_study_keys(data: Dict[str, Any]) -> None:
    """Warn about study-file sections this package parses but does not act on (0.9.12): ``analysis:`` (apart
    from ``analysis.frequency_bands``, used as the bands when there is no top-level ``bands:``) and ``output:``.
    ``StudyConfig.to_yaml`` wrote both until 0.9.12, so they are warned about, not refused. ``paths.analytics``
    and ``paths.results`` are source-analytics keys, read there, so they are not warned about."""
    import warnings
    analysis = data.get('analysis') if isinstance(data.get('analysis'), dict) else {}
    output = data.get('output') if isinstance(data.get('output'), dict) else {}
    unread = [f'analysis.{k}' for k in sorted(analysis) if k != 'frequency_bands']
    if 'frequency_bands' in analysis and data.get('bands'):
        unread.append('analysis.frequency_bands (bands: is used instead)')
    unread += [f'output.{k}' for k in sorted(output)]
    if unread:
        warnings.warn("study file keys not read by source-localization: " + ', '.join(unread)
                      + "; remove them to silence this warning", UserWarning, stacklevel=4)


#: The keys of a study file's ``pipeline:`` section. Other sections are shared with source-analytics
#: (``discovery``, ``paths`` and the top level carry its keys too), so only this one is checked.
PIPELINE_SECTION_KEYS = ("preset", "atlas", "head_model", "overrides")


def _check_pipeline_section(section) -> None:
    """Refuse an unknown key in a study's ``pipeline:`` section (0.9.11). Before, ``presett: x`` ran the
    default preset without a word. The ``overrides`` themselves are checked by ``Config``."""
    if not isinstance(section, dict):
        raise ValueError(f"the study's pipeline section must be a mapping, got {type(section).__name__}")
    unknown = sorted(set(section) - set(PIPELINE_SECTION_KEYS))
    if unknown:
        import difflib
        hints = [f"{k} (did you mean {m[0]}?)" if (m := difflib.get_close_matches(k, PIPELINE_SECTION_KEYS, 1, 0.6))
                 else k for k in unknown]
        raise ValueError("Unknown key(s) in the study's pipeline section: " + "; ".join(hints)
                         + f". It takes {', '.join(PIPELINE_SECTION_KEYS)}.")


@dataclass
class StudyConfig:
    """
    Configuration for a multi-subject source localization study.

    Attributes:
        name: Study name/identifier
        root_dir: Root directory of the study
        pipeline_preset: Source localization preset to use
        pipeline_head_model: Ellipsoid presets only: 'no-scalp' or 'scalp' (0.9.15; None = the preset's)
        pipeline_overrides: Optional parameter overrides
        subjects: List of subjects to process
        discovery_config: Optional auto-discovery configuration
        analysis_config: Configuration for ROI analysis
        output_config: Configuration for output structure
    """

    name: str
    root_dir: Path
    pipeline_preset: str = "roi_based_ellipsoid"
    pipeline_atlas: Optional[str] = None
    pipeline_head_model: Optional[str] = None
    pipeline_overrides: Dict[str, Any] = field(default_factory=dict)
    subjects: List[SubjectInfo] = field(default_factory=list)
    discovery_config: Optional[Dict[str, Any]] = None

    # Analysis configuration
    analysis_config: Dict[str, Any] = field(default_factory=lambda: {
        'frequency_bands': {
            'delta': (1, 4),
            'theta': (4, 10),
            'alpha': (10, 13),
            'beta': (13, 30),
            'low_gamma': (30, 55),
            'high_gamma': (65, 100),
        },
        'connectivity_methods': ['correlation', 'coherence'],
        'depth_weighting': True,
        'max_depth_mm': 3.0,
    })

    # Output configuration
    output_config: Dict[str, Any] = field(default_factory=lambda: {
        'save_source_timeseries': True,
        'save_roi_timeseries': True,
        'save_band_power': True,
        'save_connectivity': True,
        'save_figures': True,
        'figure_formats': ['png'],
    })

    def __post_init__(self):
        """Ensure root_dir is a Path object."""
        if isinstance(self.root_dir, str):
            self.root_dir = Path(self.root_dir)

    @property
    def sourcedata_dir(self) -> Path:
        """Directory containing source EEG files."""
        return self.root_dir / "sourcedata"

    @property
    def derivatives_dir(self) -> Path:
        """Directory for processed outputs."""
        return self.root_dir / "derivatives"

    @property
    def group_dir(self) -> Path:
        """Directory for group-level results."""
        return self.derivatives_dir / "group"

    def get_subject_output_dir(self, subject: Union[str, SubjectInfo]) -> Path:
        """Get output directory for a specific subject."""
        if isinstance(subject, str):
            # Find subject by ID
            for s in self.subjects:
                if s.subject_id == subject:
                    subject = s
                    break
            else:
                # Not found, create a simple output path
                return self.derivatives_dir / f"sub-{subject}"
        return self.derivatives_dir / subject.output_id

    def get_subject_by_id(self, subject_id: str) -> Optional[SubjectInfo]:
        """Find a subject by their ID."""
        for subject in self.subjects:
            if subject.subject_id == subject_id:
                return subject
        return None

    def get_subjects_by_group(self, group: str) -> List[SubjectInfo]:
        """Get all subjects belonging to a specific group."""
        return [s for s in self.subjects if s.group == group]

    @property
    def groups(self) -> List[str]:
        """Get unique group names in the study."""
        groups = set(s.group for s in self.subjects if s.group)
        return sorted(groups)

    @property
    def bands(self) -> Dict[str, Tuple[float, float]]:
        """The study's analysis bands (``bands:`` in the study file, else the defaults)."""
        return dict(self.analysis_config.get('frequency_bands') or DEFAULT_STUDY_BANDS)

    def to_dict(self, include_resolved_subjects: bool = False) -> Dict[str, Any]:
        """
        Convert configuration to dictionary for serialization.

        Args:
            include_resolved_subjects: If True, include resolved subjects list
                even when discovery_config is set. If False (default), only
                include discovery config when available.
        """
        # Bands as top-level ``bands:`` (0.9.12), the key source-analytics reads too. ``analysis:`` and
        # ``output:`` are no longer written: nothing in this package acts on them.
        bands = {band: list(lim) for band, lim in self.bands.items()}

        pipeline_dict = {
            'preset': self.pipeline_preset,
            'overrides': self.pipeline_overrides,
        }
        if self.pipeline_atlas:
            pipeline_dict['atlas'] = self.pipeline_atlas
        if self.pipeline_head_model:
            pipeline_dict['head_model'] = self.pipeline_head_model

        result = {
            'name': self.name,
            'pipeline': pipeline_dict,
            'bands': bands,
        }

        # Include discovery config if set
        if self.discovery_config:
            result['discovery'] = self.discovery_config
            # Only include subjects if explicitly requested
            if include_resolved_subjects:
                result['subjects'] = [
                    {
                        'id': s.subject_id,
                        'eeg_file': str(s.eeg_file),
                        'group': s.group,
                        'session': s.session,
                        'recording': s.recording,
                        'date': s.date,
                        'notes': s.notes,
                        'metadata': s.metadata,
                    }
                    for s in self.subjects
                ]
        else:
            # No discovery config, include explicit subjects list
            result['subjects'] = [
                {
                    'id': s.subject_id,
                    'eeg_file': str(s.eeg_file),
                    'group': s.group,
                    'session': s.session,
                    'recording': s.recording,
                    'date': s.date,
                    'notes': s.notes,
                    'metadata': s.metadata,
                }
                for s in self.subjects
            ]

        return result

    def save_yaml(self, path: Optional[Path] = None) -> Path:
        """Save configuration to YAML file."""
        if path is None:
            path = self.root_dir / "study_config.yaml"
        path = Path(path)

        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

        return path

    @classmethod
    def from_dict(cls, data: Dict[str, Any], root_dir: Path) -> 'StudyConfig':
        """
        Create configuration from dictionary.

        Supports three modes:
        1. Explicit subjects list: subjects defined inline
        2. Discovery mode: auto-discover subjects from folder structure
        3. Unified format: ``subjects`` as list of dicts with ``eeg_file``,
           ``paths`` section, and ``pipeline`` section.

        Discovery config example:
            discovery:
              participants_csv: "participants.csv"  # Optional: CSV with metadata
              eeg_pattern: "**/*.set"               # Glob pattern for EEG files
              group_from_folder: true               # Use parent folder as group
        """
        # Detect unified format: subjects list with eeg_file keys
        subjects_raw = data.get('subjects', [])
        is_unified = (
            isinstance(subjects_raw, list)
            and len(subjects_raw) > 0
            and isinstance(subjects_raw[0], dict)
            and 'eeg_file' in subjects_raw[0]
        )

        if is_unified:
            return cls._from_unified_dict(data, root_dir)

        subjects = []

        # Check for discovery mode
        discovery_config = data.get('discovery')
        if discovery_config:
            # Auto-discover subjects from folder
            eeg_pattern = discovery_config.get('eeg_pattern', '**/*.set')
            participants_csv = discovery_config.get('participants_csv')
            group_from_folder = discovery_config.get('group_from_folder', True)

            # Find all EEG files
            eeg_files = sorted(root_dir.glob(eeg_pattern))

            # Load participants metadata if available
            participants_meta = {}
            recording_to_subject = {}
            if participants_csv:
                participants_path = root_dir / participants_csv if not Path(participants_csv).is_absolute() else Path(participants_csv)
                if participants_path.exists():
                    participants_meta, recording_to_subject = cls._load_participants_csv(participants_path)

            # Create subject entries from discovered files
            for eeg_file in eeg_files:
                filename = eeg_file.stem

                # Try to match file to participants CSV by recording filename
                subject_id = None
                meta = {}

                # Check recording_to_subject mapping (match by core filename)
                for recording_name, sid in recording_to_subject.items():
                    # The actual file may have 'D' prefix and '_data_postcomp' suffix
                    filename_core = filename[1:] if filename.startswith('D') else filename
                    filename_core = filename_core.replace('_data_postcomp', '')

                    recording_core = recording_name[1:] if recording_name.startswith('D') else recording_name

                    if recording_core in filename_core or filename_core in recording_core:
                        subject_id = sid
                        meta = participants_meta.get(sid, {})
                        break

                # Fall back to extracting from filename
                if subject_id is None:
                    subject_id = cls._extract_subject_id(filename)
                    meta = participants_meta.get(subject_id, {})

                # Determine group
                group = None
                if group_from_folder:
                    group = eeg_file.parent.name
                    if group == root_dir.name:
                        group = None

                subjects.append(SubjectInfo(
                    subject_id=subject_id,
                    eeg_file=eeg_file,
                    group=meta.get('group', group),
                    session=meta.get('session'),
                    recording=meta.get('recording'),
                    date=meta.get('date'),
                    notes=meta.get('notes'),
                    metadata={k: v for k, v in meta.items()
                              if k not in ['group', 'session', 'recording', 'date', 'notes']},
                ))

        # Also load explicitly listed subjects (can be used alongside or instead of discovery)
        for s in data.get('subjects', []):
            eeg_file = Path(s['eeg_file'])
            if not eeg_file.is_absolute():
                eeg_file = root_dir / eeg_file

            subjects.append(SubjectInfo(
                subject_id=str(s['id']),
                eeg_file=eeg_file,
                group=s.get('group'),
                session=s.get('session'),
                recording=s.get('recording'),
                date=s.get('date'),
                notes=s.get('notes'),
                metadata=s.get('metadata', {}),
            ))

        pipeline_config = data.get('pipeline', {})
        _check_pipeline_section(pipeline_config)

        _warn_unread_study_keys(data)
        analysis_config = dict(data.get('analysis') or {})
        analysis_config['frequency_bands'] = _study_bands(data)

        # Merge with defaults
        default_analysis = {
            'connectivity_methods': ['correlation', 'coherence'],
            'depth_weighting': True,
            'max_depth_mm': 3.0,
        }
        for key, val in default_analysis.items():
            if key not in analysis_config:
                analysis_config[key] = val

        return cls(
            name=data.get('name', 'unnamed_study'),
            root_dir=root_dir,
            pipeline_preset=pipeline_config.get('preset', 'roi_based_ellipsoid'),
            pipeline_atlas=pipeline_config.get('atlas'),
            pipeline_head_model=pipeline_config.get('head_model'),
            pipeline_overrides=pipeline_config.get('overrides', {}),
            subjects=subjects,
            discovery_config=discovery_config,
            analysis_config=analysis_config,
            output_config=data.get('output', {}),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'StudyConfig':
        """Load configuration from YAML file."""
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data, root_dir=path.parent)

    @classmethod
    def from_folder(
        cls,
        folder: Union[str, Path],
        name: Optional[str] = None,
        participants_file: Optional[str] = None,
        eeg_pattern: str = "**/*.set",
        group_from_folder: bool = True,
        atlas: Optional[str] = NEW_STUDY_ATLAS,
    ) -> 'StudyConfig':
        """
        Create study configuration by scanning a folder for EEG files.

        A new study names its atlas explicitly (``atlas``, default allen32 from 0.9.12; before, it named none
        and ran on the preset's Antwerp paths). ``atlas=None`` leaves it to the preset.

        Args:
            folder: Root folder containing EEG data
            name: Study name (defaults to folder name)
            participants_file: Path to CSV with subject metadata
            eeg_pattern: Glob pattern to find EEG files
            group_from_folder: If True, use parent folder name as group

        Returns:
            StudyConfig with discovered subjects
        """
        folder = Path(folder)
        name = name or folder.name

        # Find all EEG files
        eeg_files = sorted(folder.glob(eeg_pattern))

        # Load participants metadata if available
        participants_meta = {}
        recording_to_subject = {}  # Map recording filename to subject ID
        if participants_file:
            participants_path = folder / participants_file if not Path(participants_file).is_absolute() else Path(participants_file)
            if participants_path.exists():
                participants_meta, recording_to_subject = cls._load_participants_csv(participants_path)

        # Create subject entries
        subjects = []
        for eeg_file in eeg_files:
            filename = eeg_file.stem

            # Try to match file to participants CSV by recording filename
            subject_id = None
            meta = {}

            # Check recording_to_subject mapping (match by core filename)
            for recording_name, sid in recording_to_subject.items():
                # The actual file may have 'D' prefix and '_data_postcomp' suffix
                # Remove 'D' prefix from filename for matching
                filename_core = filename[1:] if filename.startswith('D') else filename
                filename_core = filename_core.replace('_data_postcomp', '')

                # Also try without 'D' prefix on the recording name
                recording_core = recording_name[1:] if recording_name.startswith('D') else recording_name

                if recording_core in filename_core or filename_core in recording_core:
                    subject_id = sid
                    meta = participants_meta.get(sid, {})
                    break

            # Fall back to extracting from filename
            if subject_id is None:
                subject_id = cls._extract_subject_id(filename)
                meta = participants_meta.get(subject_id, {})

            # Determine group
            group = None
            if group_from_folder:
                # Use immediate parent folder as group
                group = eeg_file.parent.name
                if group == folder.name:
                    group = None

            subjects.append(SubjectInfo(
                subject_id=subject_id,
                eeg_file=eeg_file,
                group=meta.get('group', group),
                session=meta.get('session'),
                recording=meta.get('recording'),
                date=meta.get('date'),
                notes=meta.get('notes'),
                metadata={k: v for k, v in meta.items()
                          if k not in ['group', 'session', 'recording', 'date', 'notes']},
            ))

        return cls(
            name=name,
            root_dir=folder,
            subjects=subjects,
            pipeline_atlas=atlas,
        )

    @classmethod
    def _from_unified_dict(cls, data: Dict[str, Any], root_dir: Path) -> 'StudyConfig':
        """Create configuration from unified study.yaml format.

        The unified format has:
        - ``subjects``: list of dicts with ``id``, ``eeg_file``, ``group``
        - ``paths``: ``localization``, ``analytics``, ``results``
        - ``pipeline``: ``preset``, ``atlas``, ``head_model``, ``overrides``
        - ``bands``: frequency band definitions (used for analysis)
        - Ignores analytics-only keys: groups, contrasts, roi_categories, analyses
        """
        paths = data.get('paths', {})

        # Resolve paths relative to root_dir
        def _resolve(p: str, default: str) -> Path:
            raw = p or default
            pp = Path(raw)
            return pp if pp.is_absolute() else (root_dir / pp).resolve()

        loc_dir = _resolve(paths.get('localization'), './localization')

        # Build subjects from unified list
        subjects = []
        for s in data.get('subjects', []):
            eeg_file = Path(s['eeg_file'])
            if not eeg_file.is_absolute():
                eeg_file = root_dir / eeg_file
            subjects.append(SubjectInfo(
                subject_id=str(s['id']),
                eeg_file=eeg_file,
                group=s.get('group'),
            ))

        pipeline_config = data.get('pipeline', {})
        _check_pipeline_section(pipeline_config)

        _warn_unread_study_keys(data)
        analysis_config: Dict[str, Any] = {'frequency_bands': _study_bands(data)}

        # Merge with defaults
        default_analysis = {
            'connectivity_methods': ['correlation', 'coherence'],
            'depth_weighting': True,
            'max_depth_mm': 3.0,
        }
        for key, val in default_analysis.items():
            if key not in analysis_config:
                analysis_config[key] = val

        return cls(
            name=data.get('name', 'unnamed_study'),
            root_dir=loc_dir,
            pipeline_preset=pipeline_config.get('preset', 'roi_based_ellipsoid'),
            pipeline_atlas=pipeline_config.get('atlas'),
            pipeline_head_model=pipeline_config.get('head_model'),
            pipeline_overrides=pipeline_config.get('overrides', {}),
            subjects=subjects,
            analysis_config=analysis_config,
            output_config=data.get('output', {}),
        )

    @staticmethod
    def _extract_subject_id(filename: str) -> str:
        """
        Extract subject ID from filename.

        Handles patterns like:
        - DFX9_947_0__uid0529-19-03-47_data_postcomp
        - Dsbpro_0__uid1219-16-17-24_data_postcomp
        - sub-001_eeg
        """
        import re

        # Try pattern: DFX9_XXX or DFS9_XXX (3-digit ID after prefix)
        match = re.search(r'[DF][SX]\d+_(\d{3})', filename)
        if match:
            return match.group(1)

        # Try pattern: sub-XXX
        match = re.search(r'sub-(\w+)', filename)
        if match:
            return match.group(1)

        # Try to find any 3-digit number
        match = re.search(r'(\d{3})', filename)
        if match:
            return match.group(1)

        # Fall back to using the filename stem (before first underscore)
        return filename.split('_')[0]

    @staticmethod
    def _load_participants_csv(path: Path) -> tuple:
        """
        Load participants metadata from CSV file.

        Returns:
            Tuple of (participants_dict, recording_to_subject_dict)
        """
        participants = {}
        recording_to_subject = {}

        with open(path, newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Get subject ID (try various column names)
                subject_id = (
                    row.get('subject_id') or
                    row.get('mouseid') or
                    row.get('id') or
                    row.get('participant_id')
                )
                if subject_id:
                    subject_id = str(subject_id)
                    participants[subject_id] = {
                        'group': row.get('group'),
                        'session': row.get('session'),
                        'recording': row.get('recording_number') or row.get('recording'),
                        'date': row.get('date'),
                        'notes': row.get('notes'),
                        **{k: v for k, v in row.items()
                           if k not in ['subject_id', 'mouseid', 'id', 'participant_id',
                                        'group', 'session', 'recording_number', 'recording',
                                        'date', 'notes']}
                    }

                    # Also map recording filename to subject ID
                    recording_file = row.get('recordingfile')
                    if recording_file:
                        recording_to_subject[recording_file] = subject_id

        return participants, recording_to_subject

    def validate(self, require_root: bool = True) -> List[str]:
        """
        Validate the study configuration.

        Args:
            require_root: report a missing root directory. ``study run --output-dir``
                passes False, because there the root is an output location it creates.

        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []

        # Check root directory exists
        if require_root and not self.root_dir.exists():
            errors.append(f"Root directory does not exist: {self.root_dir}")

        # Check all EEG files exist
        for subject in self.subjects:
            if not subject.eeg_file.exists():
                errors.append(f"EEG file not found for subject {subject.subject_id}: {subject.eeg_file}")

        # Check for duplicate subject IDs
        ids = [s.subject_id for s in self.subjects]
        duplicates = [id for id in set(ids) if ids.count(id) > 1]
        if duplicates:
            errors.append(f"Duplicate subject IDs: {duplicates}")

        # Build the configuration every subject will run, once, so that a bad preset, atlas or
        # override (an unknown key, a withdrawn option) is reported here and not by every subject
        # separately. Until the 2026-11-18 audit only the preset was checked.
        from ..pipeline import Pipeline
        try:
            Pipeline.from_preset(self.pipeline_preset, atlas=self.pipeline_atlas,
                                 head_model=self.pipeline_head_model, **self.pipeline_overrides)
        except Exception as e:
            errors.append(f"Invalid pipeline section (preset '{self.pipeline_preset}', atlas "
                          f"{self.pipeline_atlas!r}, head model {self.pipeline_head_model!r}, "
                          f"overrides {self.pipeline_overrides}): {e}")

        return errors

    def summary(self) -> str:
        """Generate a summary of the study configuration."""
        lines = [
            f"Study: {self.name}",
            f"Root directory: {self.root_dir}",
            f"Pipeline preset: {self.pipeline_preset}",
            f"Atlas: {self.pipeline_atlas or 'antwerp (default)'}",
            f"Number of subjects: {len(self.subjects)}",
        ]

        if self.groups:
            lines.append(f"Groups: {', '.join(self.groups)}")
            for group in self.groups:
                n = len(self.get_subjects_by_group(group))
                lines.append(f"  - {group}: {n} subjects")

        return "\n".join(lines)
