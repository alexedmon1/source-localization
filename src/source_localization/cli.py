"""Command-line interface for source localization."""

import argparse
import logging
import sys
from pathlib import Path

from .pipeline import Pipeline
from .config import Config, ATLAS_DEFINITIONS, LEGACY_ATLAS_ALIASES, resolve_atlas_name
from .methods import (
    BEM_TYPES,
    HEAD_MODELS,
    INVERSE_METHODS,
    PIPELINE_MODES,
    SAMPLING_MODES,
    SOURCE_SPACES,
    choices,
    default_of,
)

logger = logging.getLogger(__name__)


def _get_available_presets():
    """Dynamically discover available presets from config/presets directory."""
    presets_dir = Path(__file__).parent / 'config' / 'presets'
    if presets_dir.exists():
        return sorted([p.stem for p in presets_dir.glob('*.yaml')])
    return []


def _refuse_withdrawn_preset(name):
    """argparse type for --preset: a withdrawn preset's name gets its reason, not only 'invalid choice'
    (argparse converts the type before it checks the choices)."""
    from .methods import preset_withdrawal_reason
    reason = preset_withdrawal_reason(name)
    if reason:
        raise argparse.ArgumentTypeError(reason)
    return name


def _atlas_choices_help():
    """One-line summary per registered atlas, built from the registry itself.

    Written from the registry rather than by hand because the previous hardcoded
    help string claimed 'allen (49 ROIs)' when that atlas has 32.
    """
    parts = []
    for name in sorted(ATLAS_DEFINITIONS):
        meta = ATLAS_DEFINITIONS[name].get('meta', {})
        n = meta.get('parcels')
        if meta.get('alias_of'):
            parts.append(f"{name} (= {meta['alias_of']})")
        elif n is not None:
            parts.append(f"{name} ({n} parcels)")
        else:
            parts.append(name)
    parts += [f"{a} (= {c})" for a, c in sorted(LEGACY_ATLAS_ALIASES.items())]
    return ', '.join(parts)


def _create_run_parser(subparsers=None):
    """Create parser for the 'run' command (main pipeline execution)."""
    if subparsers is not None:
        parser = subparsers.add_parser(
            'run',
            help='Run the source localization pipeline',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog='''
Examples:
  source-localization run --preset roi_based_ellipsoid --eeg data.set
  source-localization run --bem sphere --source volumetric --eeg data.set
  source-localization run --config my_config.yaml --eeg data.set
'''
        )
    else:
        parser = argparse.ArgumentParser(
            description='Mouse EEG Source Localization Pipeline',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog='''
Examples:
  %(prog)s --preset roi_based_ellipsoid --eeg data.set
  %(prog)s --bem sphere --source volumetric --eeg data.set
  %(prog)s --config my_config.yaml --eeg data.set
  %(prog)s --preset roi_based_ellipsoid --eeg data.set --snr 5.0 --method dSPM
'''
        )

    # Configuration source (mutually exclusive)
    config_group = parser.add_mutually_exclusive_group(required=True)
    config_group.add_argument(
        '--preset', '-p',
        choices=_get_available_presets(), type=_refuse_withdrawn_preset,
        help='Use preset configuration'
    )
    config_group.add_argument(
        '--config', '-c',
        help='Path to custom config YAML file'
    )
    config_group.add_argument(
        '--bem',
        help='Head model, sphere or ellipsoid (use with --source): runs the preset with this head '
             'model and source space, e.g. --bem ellipsoid --source shell is shell_ellipsoid'
    )

    # Source type (used with --bem)
    parser.add_argument(
        '--source',
        help='Source space (use with --bem): cartesian, shell or roi_based (surface was withdrawn in 0.9.10)'
    )

    # Required inputs
    parser.add_argument(
        '--eeg',
        required=True,
        help='Path to EEG data file (.set format)'
    )

    # Optional overrides
    parser.add_argument('--output', '-o', help='Output directory')
    parser.add_argument('--snr', type=float, help='SNR for inverse solution')
    # Choices come from methods.py, which tests check against the dispatcher in
    # steps/inverse_solution.py. The hand-written list here offered three of the
    # six the pipeline accepts, so eLORETA, LCMV and DICS were unreachable.
    parser.add_argument('--method', choices=choices(INVERSE_METHODS),
                        help='Inverse method (default: %s). See `source-localization list`'
                             % default_of(INVERSE_METHODS))
    parser.add_argument('--spacing', type=float,
                        help='Grid spacing in mm for the cartesian grid '
                             '(fixed sampling only; other source spaces raise)')
    parser.add_argument('--source-sampling', choices=choices(SAMPLING_MODES),
                        help="How sources are placed (default: %s). 'monte_carlo' "
                             "averages the ROI operator over many sparse draws and "
                             "produces ROI output only"
                             % default_of(SAMPLING_MODES))

    # Optional post-processing flags
    parser.add_argument('--head-model', choices=choices(HEAD_MODELS),
                        help="Ellipsoid only: 'no-scalp' (brain and bone; the presets' head since "
                             "0.9.15) or 'scalp' (brain, skull, scalp; every earlier release). "
                             "Sets bem.ellipsoid layers, n_layers, conductivities and thicknesses together")
    parser.add_argument('--interpolated-channels', choices=['drop', 'keep'],
                        help="Channels the recording restored by interpolation: drop them from "
                             "the data and leadfield (default) or keep them (runs before 0.9.2)")
    parser.add_argument('--spectral', action='store_true',
                        help='Include spectral analysis (optional post-processing)')
    parser.add_argument('--visualize', action='store_true',
                        help='Include visualization (optional post-processing)')

    # Atlas selection. Choices come from the registry so a new atlas is
    # reachable from the CLI as soon as it is added to registry.yaml — the
    # hardcoded list previously here silently blocked allen32 and allen64.
    parser.add_argument('--atlas',
                        # The legacy names the API and the validation CLI accept, too
                        # (refused here until the 2026-11-18 audit); resolved before use.
                        choices=sorted(ATLAS_DEFINITIONS) + sorted(LEGACY_ATLAS_ALIASES),
                        default=None,
                        help='Atlas parcellation to use (default: the preset\'s '
                             'own paths, i.e. antwerp). Choices: '
                             + _atlas_choices_help())

    # Other flags
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    parser.add_argument('--save-source-series', action='store_true',
                        help='Also write the per-source series (step5_stc_*.pkl, '
                             'source_timeseries_*.set). Large; for debugging')

    # BEM caching control
    parser.add_argument('--recreate-bem', action='store_true',
                        help='Force BEM model recreation even if cached')
    parser.add_argument('--no-bem-cache', action='store_true',
                        help='Disable BEM caching (always create fresh)')

    return parser


def _run_pipeline(args):
    """Execute the source localization pipeline."""
    # Validate --bem and --source must be used together
    if args.bem and not args.source:
        print("Error: --bem requires --source", file=sys.stderr)
        return 1
    if args.source and not args.bem:
        print("Error: --source requires --bem", file=sys.stderr)
        return 1

    # Build overrides dict
    overrides = {}
    if args.snr is not None:              # --snr 0 is refused by Config, not ignored
        overrides['inverse.snr'] = args.snr
    if args.method:
        overrides['inverse.method'] = args.method
    if getattr(args, 'source_sampling', None):
        overrides['source_space.source_sampling'] = args.source_sampling
    if getattr(args, 'interpolated_channels', None):
        overrides['forward.interpolated_channels'] = args.interpolated_channels
    if getattr(args, 'save_source_series', False):
        overrides['outputs.save_source_series'] = True

    # BEM caching overrides
    if args.recreate_bem:
        overrides['bem.sphere.force_recreate'] = True
        overrides['bem.ellipsoid.force_recreate'] = True
    if args.no_bem_cache:
        overrides['bem.sphere.use_cache'] = False
        overrides['bem.ellipsoid.use_cache'] = False

    # Get optional flags
    head_model = getattr(args, 'head_model', None)
    include_spectral = getattr(args, 'spectral', False)
    include_visualization = getattr(args, 'visualize', False)

    # Get atlas selection
    atlas = getattr(args, 'atlas', None)
    if atlas:
        atlas = resolve_atlas_name(atlas)          # 'full' -> 'antwerp', recorded as the canonical name

    # Create and run pipeline
    try:
        if args.preset:
            pipeline = Pipeline.from_preset(args.preset, atlas=atlas, head_model=head_model, **overrides)
            if args.spacing:
                pipeline.config.apply_spacing(args.spacing)
            results = pipeline.run(eeg_file=args.eeg, output_dir=args.output,
                                   include_spectral=include_spectral,
                                   include_visualization=include_visualization)

        elif args.bem and args.source:
            pipeline = Pipeline.from_bem_source(args.bem, args.source, head_model=head_model, **overrides)
            if atlas:
                pipeline.config.apply_atlas(atlas)
            if args.spacing:
                pipeline.config.apply_spacing(args.spacing)
            results = pipeline.run(eeg_file=args.eeg, output_dir=args.output,
                                   include_spectral=include_spectral,
                                   include_visualization=include_visualization)

        elif args.config:
            pipeline = Pipeline.from_file(args.config)
            if atlas:
                pipeline.config.apply_atlas(atlas)
            # Until 0.9.11 a config file ignored every override flag (--snr, --method,
            # --source-sampling, --interpolated-channels, --save-source-series, --recreate-bem,
            # --no-bem-cache, --spacing) without a word; only --preset and --bem/--source applied them.
            if head_model:
                pipeline.config.apply_head_model(head_model)
            if overrides:
                pipeline.config.apply_overrides(overrides)
            if args.spacing:
                pipeline.config.apply_spacing(args.spacing)
            results = pipeline.run(eeg_file=args.eeg, output_dir=args.output,
                                   include_spectral=include_spectral,
                                   include_visualization=include_visualization)

        return 0

    except Exception as e:
        print(f"Pipeline failed: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def _create_validate_parser(subparsers):
    """Create parser for the 'validate' command."""
    try:
        from .validation.cli import create_parser as create_validation_parser
    except (ImportError, ModuleNotFoundError):
        return  # validation module not available

    # Get the validation parser
    val_parser = create_validation_parser()

    # Add it as a subcommand
    parser = subparsers.add_parser(
        'validate',
        help='Run source localization validation tests',
        parents=[val_parser],
        add_help=False,  # Parent already has help
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=val_parser.epilog
    )

    return parser


def _create_study_parser(subparsers):
    """Create parser for the 'study' command."""
    parser = subparsers.add_parser(
        'study',
        help='Process multi-subject studies',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Initialize study from folder (auto-discover .set files)
  source-localization study init /path/to/data --name "MyStudy"

  # Process all subjects in a study
  source-localization study run /path/to/study_config.yaml

  # Process specific subjects
  source-localization study run study_config.yaml --subjects 901 902 903

  # Process with parallel workers
  source-localization study run study_config.yaml --jobs 4

  # Collect group results
  source-localization study collect study_config.yaml
'''
    )

    study_subparsers = parser.add_subparsers(dest='study_command', title='study commands')

    # Init subcommand
    init_parser = study_subparsers.add_parser(
        'init',
        help='Initialize study configuration from a folder',
    )
    init_parser.add_argument('folder', help='Folder containing EEG data')
    init_parser.add_argument('--name', help='Study name (default: folder name)')
    init_parser.add_argument('--participants', help='CSV file with participant metadata')
    init_parser.add_argument('--preset', default='roi_based_ellipsoid',
                             choices=_get_available_presets(), type=_refuse_withdrawn_preset,
                             help='Pipeline preset (default: roi_based_ellipsoid)')
    init_parser.add_argument('--atlas', default='allen32', type=resolve_atlas_name,
                             help="Atlas the new study names (default: allen32, from 0.9.12; "
                                  + _atlas_choices_help() + ")")

    # Run subcommand
    run_parser = study_subparsers.add_parser(
        'run',
        help='Run source localization on all study subjects',
    )
    run_parser.add_argument('config', help='Path to study_config.yaml')
    run_parser.add_argument('--subjects', nargs='+', help='Specific subject IDs to process')
    run_parser.add_argument('--jobs', '-j', type=int, default=1,
                            help='Number of parallel jobs (default: 1)')
    run_parser.add_argument('--force', action='store_true',
                            help='Re-process subjects even if output exists')
    run_parser.add_argument('--strict-output', action='store_true',
                            help='Error (rather than silently skip) if any subject\'s '
                                 'output directory already exists; --force overrides')
    run_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    run_parser.add_argument('--no-qc', action='store_true',
                            help='Skip automatic QC after processing')
    run_parser.add_argument('--skip-roi-extraction', action='store_true',
                            help='Stop after inverse solution (step 6), skip ROI extraction')
    run_parser.add_argument('--preset', choices=_get_available_presets(), type=_refuse_withdrawn_preset,
                            help='Override pipeline preset from config')
    run_parser.add_argument('--output-dir',
                            help='Override output directory (localization root)')

    # Collect subcommand
    collect_parser = study_subparsers.add_parser(
        'collect',
        help='Collect group-level results',
    )
    collect_parser.add_argument('config', help='Path to study_config.yaml')

    # Status subcommand
    status_parser = study_subparsers.add_parser(
        'status',
        help='Show study processing status',
    )
    status_parser.add_argument('config', help='Path to study_config.yaml')

    # Analyze subcommand
    analyze_parser = study_subparsers.add_parser(
        'analyze',
        help='Run spectral and connectivity analysis (uses MNE)',
    )
    analyze_parser.add_argument('config', help='Path to study_config.yaml')
    analyze_parser.add_argument('--subjects', nargs='+', help='Specific subject IDs to analyze')
    analyze_parser.add_argument('--jobs', '-j', type=int, default=1,
                                help='Number of parallel jobs (default: 1)')
    analyze_parser.add_argument('--bands', nargs='+', default=None,
                                help="Which of the study's bands to analyze (default: all of them; the study "
                                     "file's bands:, else delta, theta, alpha, beta, low_gamma, high_gamma)")
    analyze_parser.add_argument('--connectivity', nargs='+', default=['coherence'],
                                help='Connectivity methods: coherence, plv, wpli, imcoh')
    analyze_parser.add_argument('--epoch-length', type=float, default=2.0,
                                help='Epoch length in seconds for connectivity (default: 2.0)')
    analyze_parser.add_argument('--band-power-series', choices=['component_sum', 'signed'], default='component_sum',
                                help="Band power from the sum of each parcel's x/y/z component powers (default, "
                                     "0.9.14) or from the signed series (before 0.9.14). Connectivity always uses "
                                     "the signed series")
    analyze_parser.add_argument('--force', action='store_true',
                                help='Overwrite existing analysis')
    analyze_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    # QC subcommand
    qc_parser = study_subparsers.add_parser(
        'qc',
        help='Run quality control on processed subjects',
    )
    qc_parser.add_argument('config', help='Path to study_config.yaml')
    qc_parser.add_argument('--threshold', type=float, default=2.0,
                           help='Z-score threshold for outlier detection (default: 2.0)')
    qc_parser.add_argument('--output-dir',
                           help='Override study output/derivatives directory (e.g. the '
                                '--output-dir used at run time); QC reads from <dir>/derivatives '
                                'and writes to <dir>/qc.')
    qc_parser.add_argument('--output', help='Override QC output directory')
    qc_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    return parser


def _run_study_command(args):
    """Execute study subcommands."""
    from .study import StudyConfig, process_study, create_study_from_folder, collect_group_results
    from .study.config import NEW_STUDY_ATLAS

    if args.study_command == 'init':
        # Initialize study from folder
        config = create_study_from_folder(
            folder=args.folder,
            name=args.name,
            participants_file=args.participants,
            preset=args.preset,
            save_config=True,
            atlas=getattr(args, 'atlas', NEW_STUDY_ATLAS),
        )
        print(config.summary())
        print(f"\nStudy configuration saved to: {config.root_dir / 'study_config.yaml'}")
        return 0

    elif args.study_command == 'run':
        # Load configuration
        config = StudyConfig.from_yaml(args.config)

        # Apply CLI overrides
        if getattr(args, 'preset', None):
            config.pipeline_preset = args.preset
        if getattr(args, 'output_dir', None):
            from pathlib import Path
            config.root_dir = Path(args.output_dir).resolve()

        # Validate. An explicit --output-dir is where outputs go, so it is
        # created rather than required, as the single-recording CLI does; only
        # once everything else checks out, so a bad config leaves no empty folder.
        output_dir_given = bool(getattr(args, 'output_dir', None))
        errors = config.validate(require_root=not output_dir_given)
        if errors:
            print("Configuration errors:", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        if output_dir_given and not config.root_dir.exists():
            config.root_dir.mkdir(parents=True)
            print(f"Created output directory: {config.root_dir}")

        print(config.summary())
        print()

        # Set up logging
        if args.verbose:
            logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        else:
            logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

        # Progress callback
        def progress_callback(completed, total, subject_id, success):
            status = "OK" if success else "FAILED"
            print(f"[{completed}/{total}] {subject_id}: {status}")

        # --strict-output: error if any subject's output dir already exists
        # (--force overrides; if --force is set, we re-process and ignore strict-output)
        if getattr(args, 'strict_output', False) and not args.force:
            from pathlib import Path
            subjects_to_check = args.subjects if args.subjects else [s.subject_id for s in config.subjects]
            existing = []
            for sid in subjects_to_check:
                sinfo = config.get_subject_by_id(sid)
                if sinfo is None:
                    continue
                out_dir = config.get_subject_output_dir(sinfo)
                if (out_dir / "roi_timeseries" / "roi_timeseries_signed.set").exists() or \
                   (out_dir / "pipeline" / "data" / "step6_roi_timeseries.pkl").exists():
                    existing.append(str(out_dir))
            if existing:
                print(f"Error: --strict-output set and {len(existing)} subject output director"
                      f"{'ies' if len(existing) > 1 else 'y'} already exist", file=sys.stderr)
                for p in existing[:5]:
                    print(f"  {p}", file=sys.stderr)
                if len(existing) > 5:
                    print(f"  ... and {len(existing) - 5} more", file=sys.stderr)
                print("Pass --force to re-process, or remove the directories first.", file=sys.stderr)
                return 1

        # Run processing
        result = process_study(
            config=config,
            n_jobs=args.jobs,
            skip_existing=not args.force,
            subjects=args.subjects,
            progress_callback=progress_callback,
            skip_roi_extraction=getattr(args, 'skip_roi_extraction', False),
        )

        print()
        print(result.summary())

        # Auto-run QC unless --no-qc
        if not args.no_qc:
            from .study import run_qc
            print("\nRunning QC...")
            try:
                qc_result = run_qc(config, study_result=result, verbose=args.verbose)
                if qc_result.report_path:
                    print(f"QC report: {qc_result.report_path}")
            except Exception as e:
                print(f"QC failed (non-fatal): {e}", file=sys.stderr)

        return 0 if result.n_failed == 0 else 1

    elif args.study_command == 'collect':
        # Collect group results
        config = StudyConfig.from_yaml(args.config)
        df = collect_group_results(config)
        print(f"Collected {len(df)} rows from {df['subject_id'].nunique()} subjects")
        print(f"Output saved to: {config.group_dir / 'subjects.csv'}")
        return 0

    elif args.study_command == 'status':
        # Show study status
        config = StudyConfig.from_yaml(args.config)
        print(config.summary())
        print()

        # Check processing status
        processed = 0
        analyzed = 0
        pending = 0
        for subject in config.subjects:
            output_dir = config.get_subject_output_dir(subject)
            if (output_dir / "roi_timeseries" / "roi_timeseries_signed.set").exists():
                processed += 1
                if (output_dir / "analysis" / "band_power.csv").exists():
                    analyzed += 1
            else:
                pending += 1

        print(f"Processing status:")
        print(f"  Processed: {processed}")
        print(f"  Analyzed: {analyzed}")
        print(f"  Pending: {pending}")
        return 0

    elif args.study_command == 'qc':
        # Run standalone QC
        from .study import run_qc

        config = StudyConfig.from_yaml(args.config)

        # Point QC at the derivatives produced by `study run --output-dir ...`.
        if getattr(args, 'output_dir', None):
            from pathlib import Path
            config.root_dir = Path(args.output_dir).resolve()

        if args.verbose:
            logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        else:
            logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

        print(f"Running QC on {len(config.subjects)} subjects...")
        qc_result = run_qc(
            config,
            outlier_threshold=args.threshold,
            output_dir=args.output,
            verbose=args.verbose,
        )
        if qc_result.report_path:
            print(f"\nQC report: {qc_result.report_path}")
        return 0

    elif args.study_command == 'analyze':
        # Run analysis on processed subjects
        from .study import analyze_study

        config = StudyConfig.from_yaml(args.config)

        # Set up logging
        if args.verbose:
            logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
        else:
            logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

        # Bands come from the study file (0.9.12; before, its bands: were ignored and the defaults
        # always used). --bands selects among them. An unknown name is an error, not a silent
        # omission: `--bands gamma` used to run happily on the other bands and never say that
        # gamma had been dropped.
        study_bands = config.bands
        selected = args.bands or list(study_bands)
        unknown = [b for b in selected if b not in study_bands]
        if unknown:
            print(f"Unknown band(s): {unknown}. The study's bands: {list(study_bands)}"
                  + (" (gamma is split into low_gamma and high_gamma)" if 'low_gamma' in study_bands else ""),
                  file=sys.stderr)
            return 1
        bands = {b: study_bands[b] for b in selected}

        print(f"Analyzing {len(config.subjects)} subjects...")
        print(f"Bands: {list(bands.keys())}")
        print(f"Connectivity: {args.connectivity}")
        print(f"Epoch length: {args.epoch_length}s")
        print()

        # Run analysis
        df = analyze_study(
            config=config,
            bands=bands,
            connectivity_methods=args.connectivity,
            connectivity_bands=list(bands.keys()),
            n_jobs=args.jobs,
            overwrite=args.force,
            subjects=args.subjects,
            epoch_length=args.epoch_length,
            band_power_series=args.band_power_series,
        )

        print(f"\nAnalysis complete!")
        print(f"Band power: {len(df)} rows, {df['subject_id'].nunique()} subjects")
        print(f"Results saved to: {config.group_dir}")
        return 0

    else:
        print("Use 'source-localization study --help' for usage", file=sys.stderr)
        return 1



def _create_list_parser(subparsers):
    """Create parser for the 'list' command."""
    parser = subparsers.add_parser(
        'list',
        help='List what this install can run: presets, methods, atlases',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
A pipeline is four independent choices plus an atlas:

  BEM  x  source space  x  sampling  x  inverse method     (+ --atlas)

A preset is one named bundle of them. Everything below is read from the package
itself -- presets from config/presets/, methods from methods.py, atlases from
data/atlas/registry.yaml -- so this listing cannot drift from what is selectable.

Examples:
  source-localization list
  source-localization list --presets
  source-localization list --atlases
"""
    )
    parser.add_argument('--presets', action='store_true',
                        help='Only the presets')
    parser.add_argument('--methods', action='store_true',
                        help='Only the BEM / source space / sampling / inverse choices')
    parser.add_argument('--atlases', action='store_true',
                        help='Only the atlas parcellations')
    parser.add_argument('--catalogue', action='store_true',
                        help='The model catalogue: location posteriors, their priors and calibrations')
    return parser


def _print_method_group(title, options, key_width=14, width=78):
    """One block of the methods listing, wrapped to a terminal."""
    import textwrap

    indent = ' ' * (key_width + 5)
    print(f"{title}:")
    for m in options.values():
        tag = '  [default]' if m.default else ''
        print(f"  {m.name:<{key_width}s} {m.summary}{tag}")
        for prefix, text in (('  ', m.detail), ('! ', m.caveat)):
            if not text:
                continue
            print(textwrap.fill(text, width=width, initial_indent=indent + prefix,
                                subsequent_indent=indent + '  '))
    print()


def _print_presets():
    """Presets, with the choices each one resolves to."""
    import yaml

    presets_dir = Path(__file__).parent / 'config' / 'presets'
    print("Presets (--preset):\n")
    print(f"  {'name':<32s} {'BEM':<10s} {'source space':<19s} {'inverse':<9s} atlas")
    for path in sorted(presets_dir.glob('*.yaml')):
        try:
            cfg = yaml.safe_load(path.read_text()) or {}
        except Exception:
            continue
        pipe = cfg.get('pipeline') or {}
        inv = cfg.get('inverse') or {}
        src = cfg.get('source_space') or {}
        labels = ((cfg.get('inputs') or {}).get('brain_labels') or '')
        atlas = 'allen32' if 'allen_labels.nii' in labels else (
            'allen64' if 'allen64' in labels else
            'allen26' if 'allen26' in labels else
            'antwerp' if 'Atlas_3DRois' in labels else '-')
        method = (src.get('surface') or {}).get('method')
        space = pipe.get('source_type', '?') + (f"/{method}" if method else '')
        print(f"  {path.stem:<32s} {pipe.get('bem_type', '?'):<10s} "
              f"{space:<19s} {inv.get('method', '?'):<9s} {atlas}")
    print("\n  Override any of them: --snr, --method, --spacing, --source-sampling,")
    print("  --atlas. The surface presets were withdrawn in 0.9.10")
    print("  (docs/known-issues/SURFACE_WITHDRAWN.md), roi_based_sphere and")
    print("  parcel_subspace sampling in 0.9.12.\n")


def _print_atlases():
    """Atlases, from the registry that also decides what --atlas accepts."""
    print("Atlas parcellations (--atlas):\n")
    print(f"  {'name':<10s} {'parcels':>7s} {'coverage':>9s}  notes")
    for name in sorted(ATLAS_DEFINITIONS):
        meta = ATLAS_DEFINITIONS[name].get('meta', {}) or {}
        parcels = meta.get('parcels')
        coverage = meta.get('brain_mask_coverage_pct')
        notes = []
        if meta.get('alias_of'):
            notes.append(f"same files as {meta['alias_of']}")
        if meta.get('derived_from'):
            notes.append(f"derived from {meta['derived_from']}")
        if meta.get('bilateral_parcels'):
            notes.append(f"{meta['bilateral_parcels']} bilateral pairs merged")
        print(f"  {name:<10s} {parcels if parcels is not None else '?':>7} "
              f"{(f'{coverage}%' if coverage is not None else '?'):>9s}  "
              f"{', '.join(notes)}")
    print("\n  Prefer allen32 for any per-ROI claim: it tiles grey matter, so")
    print("  nearest-label assignment is a sub-voxel nudge. Antwerp labels ~31% of")
    print("  the brain, and can move a source up to 2.6 mm to reach a label.\n")


def _run_list_command(args):
    """Print the method vocabulary."""
    want = {k for k in ('presets', 'methods', 'atlases', 'catalogue') if getattr(args, k, False)}
    if not want:
        want = {'presets', 'methods', 'atlases', 'catalogue'}

    if 'presets' in want:
        _print_presets()
    if 'methods' in want:
        _print_method_group('Head models (pipeline.bem_type)', BEM_TYPES)
        _print_method_group('Ellipsoid layers (--head-model)', HEAD_MODELS)
        _print_method_group('Source spaces (pipeline.source_type)', SOURCE_SPACES)
        _print_method_group('Source sampling (--source-sampling)', SAMPLING_MODES)
        _print_method_group('Inverse methods (--method)', INVERSE_METHODS)
        _print_method_group('Pipeline modes (pipeline.mode)', PIPELINE_MODES)
    if 'atlases' in want:
        _print_atlases()
    if 'catalogue' in want:
        _print_catalogue()
    return 0


def _print_catalogue(width=78):
    """The model catalogue (methods.CATALOGUE): id, version and summary, then validity."""
    import textwrap
    from .methods import CATALOGUE
    print("Model catalogue (docs/methods/CATALOGUE.md has every prior and value):\n")
    for title, section in CATALOGUE.items():
        print(f"{title}:")
        for m in section.values():
            print(f"  {m.id:<34s} v{m.version}  {m.summary}")
            if m.validity:
                print(textwrap.fill(m.validity, width=width, initial_indent=' ' * 6,
                                    subsequent_indent=' ' * 6))
        print()


def main():
    """Main CLI entry point."""
    # Check if called with old-style arguments (no subcommand)
    # For backwards compatibility, if --preset, --config, --bem, or --eeg are given,
    # treat as run command
    if len(sys.argv) > 1:
        first_arg = sys.argv[1]
        old_style_args = ['--preset', '-p', '--config', '-c', '--bem', '--eeg']
        if first_arg in old_style_args or first_arg.startswith('--preset='):
            # Old style: run without subcommand
            parser = _create_run_parser()
            args = parser.parse_args()
            return _run_pipeline(args)

    # New style with subcommands
    parser = argparse.ArgumentParser(
        prog='source-localization',
        description='Mouse EEG Source Localization Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Commands:
  run         Run the source localization pipeline on EEG data
  list        List the presets, methods and atlases this install offers
  validate    Run validation tests (dipole simulation)
  study       Process multi-subject studies

Examples:
  source-localization run --preset roi_based_ellipsoid --eeg data.set
  source-localization validate --test-dir ./my_validation --config configs/ --all --atlas allen32
  source-localization study init /path/to/data --name "MyStudy"
  source-localization study run study_config.yaml --jobs 4

For backwards compatibility, you can also run:
  source-localization --preset roi_based_ellipsoid --eeg data.set
'''
    )

    subparsers = parser.add_subparsers(dest='command', title='commands')

    # Add subcommands
    _create_run_parser(subparsers)
    _create_list_parser(subparsers)
    _create_validate_parser(subparsers)
    _create_study_parser(subparsers)
    from .field.cli import create_parser as _create_field_parser
    _create_field_parser(subparsers)

    # Parse and execute
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == 'run':
        return _run_pipeline(args)

    elif args.command == 'list':
        return _run_list_command(args)

    elif args.command == 'validate':
        from .validation.cli import run_validation_cli
        return run_validation_cli(args)

    elif args.command == 'study':
        return _run_study_command(args)

    elif args.command == 'field':
        from .field.cli import run as _run_field_command
        return _run_field_command(args)

    return 0


if __name__ == '__main__':
    sys.exit(main())
