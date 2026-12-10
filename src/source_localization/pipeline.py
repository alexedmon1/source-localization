"""Main pipeline orchestration."""

from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

import yaml

from .config import Config

#: The package directory every relative ``inputs:`` path is resolved against
#: (the steps do ``package_dir / config['inputs'][key]``).
_PACKAGE_DIR = Path(__file__).resolve().parent

#: Inputs recorded by path only: the recording is large, has its own provenance
#: in eeg-preprocess, and an EEGLAB .set's data may sit in a separate .fdt.
_UNHASHED_INPUTS = frozenset({'eeg_file'})


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _input_file_records(inputs: dict) -> dict:
    """Absolute path, size and sha256 of every file named in ``inputs:``.

    Non-path values (booleans such as ``full_brain_coverage``, None) are skipped.
    A path that does not resolve to a file is recorded with ``exists: false``
    rather than dropped, so a reader can tell "not recorded" from "missing".
    """
    records = {}
    for key, value in inputs.items():
        if not isinstance(value, str) or not value:
            continue
        # The recording is read against the working directory (steps/eeg_data.py), every
        # bundled input against the package; until the 2026-11-18 audit a relative --eeg
        # was recorded against the package, i.e. as a file that does not exist.
        base = Path.cwd() if key == 'eeg_file' else _PACKAGE_DIR
        path = (base / value).resolve()               # absolute values pass through
        record = {'path': str(path), 'exists': path.is_file()}
        if record['exists']:
            record['bytes'] = path.stat().st_size
            if key not in _UNHASHED_INPUTS:
                record['sha256'] = _sha256(path)
        records[key] = record
    return records


def _source_tree_state() -> dict:
    """The git commit of the package's source tree and whether it was modified.

    For an editable install the bundled atlas files are read from this tree, so
    which commit it was checked out at decides what the run read. ``commit`` is
    None for an installed wheel or when git is unavailable. ``dirty`` counts
    tracked files only.
    """
    import subprocess
    state = {'package_dir': str(_PACKAGE_DIR), 'commit': None, 'dirty': None}
    try:
        def git(*args):
            return subprocess.run(['git', '-C', str(_PACKAGE_DIR), *args], capture_output=True,
                                  text=True, timeout=10, check=True).stdout.strip()
        state['commit'] = git('rev-parse', 'HEAD')
        state['dirty'] = bool(git('status', '--porcelain', '--untracked-files=no'))
    except (OSError, subprocess.SubprocessError):
        pass
    return state
from .steps import (
    electrode_registration,
    eeg_data,
    bem_model,
    source_space,
    forward_solution,
    inverse_solution,
    roi_extraction,
    monte_carlo_roi,
    parcel_subspace_roi,
    spectral_analysis,
    visualization
)


class Pipeline:
    """Source localization pipeline orchestrator.

    The core pipeline has 7 steps that produce MNE-compatible .set files:
    1. Electrode Registration
    2. EEG Data Loading
    3. BEM Model
    4. Source Space
    5. Forward Solution
    6. Inverse Solution
    7. ROI Extraction (exports roi_timeseries_magnitude.set and roi_timeseries_signed.set)

    Optional post-processing (call separately):
    - run_spectral_analysis(): Compute band power
    - run_visualization(): Generate plots
    """

    # Core pipeline steps (produce .set export)
    STEPS = [
        ('electrode_registration', electrode_registration),
        ('eeg_data', eeg_data),
        ('bem_model', bem_model),
        ('source_space', source_space),
        ('forward_solution', forward_solution),
        ('inverse_solution', inverse_solution),
        ('roi_extraction', roi_extraction),
    ]

    # Optional post-processing steps
    OPTIONAL_STEPS = [
        ('spectral_analysis', spectral_analysis),
        ('visualization', visualization),
    ]

    def __init__(self, config: Config):
        """Initialize pipeline with configuration.

        Parameters
        ----------
        config : Config
            Pipeline configuration
        """
        self.config = config
        self.outputs = {}
        self.step_outputs = {}

    @classmethod
    def from_preset(cls, preset_name: str, atlas: str = None, head_model: str = None,
                    **overrides) -> 'Pipeline':
        """Create pipeline from preset configuration.

        Parameters
        ----------
        preset_name : str
            Name of preset (e.g., 'sphere_cartesian')
        atlas : str, optional
            Atlas to use ('antwerp', 'allen'). If None, uses
            the preset's default atlas paths.
        head_model : str, optional
            Ellipsoid presets only: 'no-scalp' (the presets' own head since 0.9.15) or 'scalp' (every
            earlier release). Applied before ``overrides``. See :meth:`Config.apply_head_model`.
        **overrides : dict
            Configuration overrides (use dot notation for nested keys)

        Returns
        -------
        pipeline : Pipeline
            Configured pipeline instance
        """
        config = Config.from_preset(preset_name)

        # Apply atlas override
        if atlas is not None:
            config.apply_atlas(atlas)
        if head_model is not None:
            config.apply_head_model(head_model)

        config.apply_overrides(overrides)
        return cls(config)

    @classmethod
    def from_bem_source(cls, bem_type: str, source_type: str, head_model: str = None,
                        **kwargs) -> 'Pipeline':
        """Create pipeline from BEM and source type.

        Parameters
        ----------
        bem_type : str
            'sphere' or 'ellipsoid'
        source_type : str
            'cartesian', 'shell' or 'roi_based'. Resolves to the matching
            preset (:meth:`Config.preset_for`).
        head_model : str, optional
            Ellipsoid only: 'no-scalp' or 'scalp'; see :meth:`from_preset`.
        **kwargs : dict
            Additional configuration overrides

        Returns
        -------
        pipeline : Pipeline
            Configured pipeline instance
        """
        config = Config.from_bem_source(bem_type, source_type)
        if head_model is not None:
            config.apply_head_model(head_model)
        config.apply_overrides(kwargs)
        return cls(config)

    @classmethod
    def from_file(cls, config_file: str) -> 'Pipeline':
        """Create pipeline from configuration file.

        Parameters
        ----------
        config_file : str
            Path to configuration YAML file

        Returns
        -------
        pipeline : Pipeline
            Configured pipeline instance
        """
        config = Config.from_file(config_file)
        return cls(config)

    @staticmethod
    def _plain(value):
        """Make a config value YAML-safe: Paths and tuples become str and list."""
        if isinstance(value, dict):
            return {str(k): Pipeline._plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Pipeline._plain(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def _write_resolved_config(self, output_path: Path) -> Path:
        """Snapshot the fully resolved config next to the outputs it produced.

        The HTML report shows the settings that decide a run, but a report is
        rendered for people. This file is the machine-readable record: preset,
        atlas, source-space method and spacing, orientation, every override the
        CLI applied. Without it a finished output directory cannot say what
        built it, and reruns cannot be shown to be reruns.
        """
        # Imported here, not at module scope: `__init__` imports this module, so
        # a top-level `from . import __version__` is a circular import.
        from . import __version__

        config = self._plain(self.config.to_dict())
        # The defaults the steps used for keys the configuration left out (2026-11-18 audit).
        from .config import record_defaults
        record_defaults(config)
        snapshot = {
            'source_localization_version': __version__,
            'written': datetime.now().isoformat(timespec='seconds'),
            'source_tree': _source_tree_state(),
            'input_files': _input_file_records(config.get('inputs') or {}),
            'config': config,
        }
        # `inputs:` paths are relative to the package directory, so on an editable
        # install they name whatever the working tree holds now, not what this
        # run read. `input_files` pins each file by absolute path and sha256, and
        # `source_tree` says which commit that tree was at, so a reader (e.g.
        # source-analytics loading roi_categories) can use the run's own files
        # or refuse a mismatch instead of trusting the live tree.
        target = output_path / 'data' / 'config_resolved.yaml'
        with open(target, 'w') as f:
            yaml.safe_dump(snapshot, f, sort_keys=False, default_flow_style=False)
        return target

    def run(self, eeg_file: Optional[str] = None, output_dir: Optional[str] = None,
            include_spectral: bool = False, include_visualization: bool = False,
            skip_roi_extraction: bool = False) -> Dict[str, Any]:
        """
        Run the core source localization pipeline.

        The core pipeline produces MNE-compatible .set files with ROI time series.
        Spectral analysis and visualization are optional post-processing steps.

        Parameters
        ----------
        eeg_file : str, optional
            Path to EEG file (overrides config)
        output_dir : str, optional
            Output directory (overrides config)
        include_spectral : bool, default=False
            If True, also run spectral analysis after core pipeline
        include_visualization : bool, default=False
            If True, also run visualization after core pipeline
        skip_roi_extraction : bool, default=False
            If True, stop after step 6 (inverse solution) and skip ROI
            extraction.  ROI extraction can then be performed on-the-fly
            by source-analytics.

        Returns
        -------
        results : dict
            Pipeline results with outputs from all steps
        """
        # Override config if provided
        if eeg_file:
            self.config._config['inputs']['eeg_file'] = eeg_file
        if output_dir:
            self.config._config.setdefault('outputs', {})['dir'] = Path(output_dir)

        # Create output directory structure. Six presets leave outputs.dir unset on purpose (the
        # output belongs with the recording); before 0.9.4 that surfaced as a TypeError.
        if not (self.config.get('outputs') or {}).get('dir'):
            raise ValueError("No output directory: pass --output (CLI) or output_dir= (Pipeline.run), "
                             "or set outputs.dir in the config")
        output_path = Path(self.config['outputs']['dir'])
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / 'data').mkdir(exist_ok=True)
        (output_path / 'figures').mkdir(exist_ok=True)

        if skip_roi_extraction:
            # The per-source series is this run's only output (0.9.9 stops writing it by default).
            self.config['outputs']['save_source_series'] = True
        self._write_resolved_config(output_path)

        if (self.config['pipeline'].get('mode', 'source') or 'source') == 'field':
            return self._run_field(output_path)

        # The figures plot band power, so visualization needs the spectral step (before 0.9.4 it
        # raised KeyError without it); and both need ROI series.
        if include_visualization and not include_spectral:
            print("Visualization plots band power: running spectral analysis too")
            include_spectral = True
        if include_spectral and skip_roi_extraction:
            raise ValueError("Spectral analysis and visualization work on ROI series, which "
                             "skip_roi_extraction leaves out")

        print("="*80)
        print(f"SOURCE LOCALIZATION PIPELINE: {self.config['pipeline']['name']}")
        print("="*80)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"BEM Type: {self.config['pipeline']['bem_type']}")
        print(f"Source Type: {self.config['pipeline']['source_type']}")
        print(f"Inverse Method: {self.config['inverse']['method']}")
        print(f"Output: {output_path}")
        print("="*80)

        # Determine which steps to run
        steps_to_run = self.STEPS

        # Monte Carlo sampling integrates over source-grid placement instead of
        # solving one arbitrary grid, so it replaces the inverse and extraction
        # steps with a single operator build. It is ROI-only by construction --
        # no single grid is solved, so there is no vertex set for a vertex-level
        # analysis to refer to.
        sampling = (self.config['source_space'].get('source_sampling', 'fixed')
                    or 'fixed')
        from .methods import check_sampling
        check_sampling(sampling)            # also refused by Config (0.9.12); a later edit of the dict
        if sampling not in ('fixed', 'monte_carlo', 'parcel_subspace'):
            raise ValueError(
                f"Unknown source_sampling: {sampling}. Valid: fixed, monte_carlo")
        if sampling in ('monte_carlo', 'parcel_subspace'):
            monte_carlo_roi.check_pool_sampling_config(self.config, sampling)
            if skip_roi_extraction:
                raise ValueError(
                    f"source_sampling='{sampling}' produces ROI output only, so "
                    "skip_roi_extraction leaves it with nothing to produce. Use "
                    "source_sampling='fixed' for vertex-level work.")
            # The parcel-subspace operator is built from the same dense pool, but
            # represents each parcel by its leadfield patterns and solves once.
            step = (('monte_carlo_roi', monte_carlo_roi) if sampling == 'monte_carlo'
                    else ('parcel_subspace_roi', parcel_subspace_roi))
            steps_to_run = [
                (name, mod) for name, mod in self.STEPS
                if name not in ('inverse_solution', 'roi_extraction')
            ] + [step]

        if skip_roi_extraction:
            steps_to_run = [
                (name, mod) for name, mod in self.STEPS
                if name != 'roi_extraction'
            ]

        # Run core pipeline steps
        previous_outputs = {}

        for i, (step_name, step_module) in enumerate(steps_to_run, 1):
            print(f"\n{'='*80}")
            print(f"STEP {i}/{len(steps_to_run)}: {step_name.replace('_', ' ').title()}")
            print(f"{'='*80}")

            step_outputs = step_module.run(self.config, previous_outputs)

            self.step_outputs[step_name] = step_outputs
            previous_outputs.update(step_outputs)

            print(f"✓ Step {i} complete")

        print("\n" + "="*80)
        print("CORE PIPELINE COMPLETE")
        print("="*80)
        print(f"\nOutputs saved to: {output_path / 'data'}")
        for f in sorted((output_path / 'data').glob('roi_timeseries_*.set')):
            print(f"  - {f.name} (MNE/EEGLAB compatible)")

        # Run optional post-processing steps
        if include_spectral:
            print(f"\n{'='*80}")
            print("OPTIONAL: Spectral Analysis")
            print(f"{'='*80}")
            step_outputs = spectral_analysis.run(self.config, previous_outputs)
            self.step_outputs['spectral_analysis'] = step_outputs
            previous_outputs.update(step_outputs)
            print("✓ Spectral analysis complete")

        if include_visualization:
            print(f"\n{'='*80}")
            print("OPTIONAL: Visualization")
            print(f"{'='*80}")
            step_outputs = visualization.run(self.config, previous_outputs)
            self.step_outputs['visualization'] = step_outputs
            previous_outputs.update(step_outputs)
            print("✓ Visualization complete")

        # Generate HTML report (always)
        self._generate_html_report(output_path)

        return self.step_outputs

    def _run_field(self, output_path: Path) -> Dict[str, Any]:
        """Field mode: the project step only (steps/field_project.py); no head model, no report."""
        from .steps import field_project
        print("="*80)
        print(f"FIELD PROJECTION: {self.config['pipeline'].get('name', 'field')}")
        print("="*80)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output: {output_path}")
        self.step_outputs['field_project'] = field_project.run(self.config, {})
        print("FIELD PROJECTION COMPLETE")
        return self.step_outputs

    #: The steps that produce ROI series, one per source_sampling mode.
    ROI_STEPS = ('roi_extraction', 'monte_carlo_roi', 'parcel_subspace_roi')

    def _require_roi_output(self):
        # Checked only for roi_extraction before 0.9.4, so a Monte Carlo or parcel-subspace run was
        # told to "run the core pipeline first" after it had.
        if not any(s in self.step_outputs for s in self.ROI_STEPS):
            raise RuntimeError("No ROI series: run the core pipeline with run() first "
                               "(and without skip_roi_extraction)")

    def run_spectral_analysis(self) -> Dict[str, Any]:
        """Run spectral analysis on previously computed ROI time series.

        Must be called after run() completes.

        Returns
        -------
        results : dict
            Spectral analysis outputs (band power, etc.)
        """
        self._require_roi_output()

        previous_outputs = {}
        for step_outputs in self.step_outputs.values():
            previous_outputs.update(step_outputs)

        print(f"\n{'='*80}")
        print("Spectral Analysis")
        print(f"{'='*80}")

        step_outputs = spectral_analysis.run(self.config, previous_outputs)
        self.step_outputs['spectral_analysis'] = step_outputs

        print("✓ Spectral analysis complete")
        return step_outputs

    def run_visualization(self) -> Dict[str, Any]:
        """Run visualization on previously computed results.

        Must be called after run() completes.

        Returns
        -------
        results : dict
            Visualization outputs
        """
        self._require_roi_output()

        previous_outputs = {}
        for step_outputs in self.step_outputs.values():
            previous_outputs.update(step_outputs)

        print(f"\n{'='*80}")
        print("Visualization")
        print(f"{'='*80}")

        if 'roi_band_power' not in previous_outputs:      # the figures plot band power
            previous_outputs.update(self.run_spectral_analysis())
        step_outputs = visualization.run(self.config, previous_outputs)
        self.step_outputs['visualization'] = step_outputs

        print("✓ Visualization complete")
        return step_outputs

    def _generate_html_report(self, output_path):
        """Generate comprehensive HTML report of pipeline results."""
        from .utils.html_report import generate_pipeline_report

        html_path = output_path / 'pipeline_report.html'
        generate_pipeline_report(
            config=self.config,
            step_outputs=self.step_outputs,
            output_path=html_path
        )
        print(f"\n✓ HTML report saved: {html_path}")
