"""Step 5: Forward Solution Computation.

Compute forward solution (leadfield matrix) mapping sources to sensors.
"""

import mne
import numpy as np
from ..bem.solution import make_bem_solution as _solve_bem
from ..bem.solution import ANALYTIC_TAG, SOLVER_TAG, tag_forward, write_forward_tag


def run(config, previous_outputs):
    """
    Compute forward solution.

    Parameters
    ----------
    config : Config
        Pipeline configuration
    previous_outputs : dict
        Outputs from previous steps containing:
        - 'info': mne.Info - EEG measurement info
        - 'src': mne.SourceSpaces - Source space
        - 'bem': BEM model (sphere or ellipsoid)
        - 'bem_params': dict - BEM parameters

    Returns
    -------
    outputs : dict
        Dictionary containing:
        - 'fwd': mne.Forward - Forward solution
    """
    bem_type = config['pipeline']['bem_type']
    source_type = config['pipeline']['source_type']

    print(f"  Computing forward solution:")
    print(f"    BEM type: {bem_type}")
    print(f"    Source type: {source_type}")

    # Extract required inputs
    info = previous_outputs['info']
    src = previous_outputs['src']
    bem = previous_outputs['bem']

    # Handle sphere vs. ellipsoid BEM differently
    # Sphere BEM can be analytical (is_sphere=True) or numerical (has surfaces)
    if bem_type == 'sphere':
        # Check if this is a numerical sphere BEM (has surfaces, is_sphere=False)
        is_numerical_sphere = isinstance(bem, dict) and 'surfs' in bem and not bem.get('is_sphere', True)

        if is_numerical_sphere:
            # Numerical sphere BEM - use same approach as ellipsoid
            print(f"    Using NUMERICAL sphere BEM solution (boundary integral)")

            # Create BEM solution from sphere surfaces
            bem_solution = _solve_bem(bem['surfs'], verbose=False)

            fwd = mne.make_forward_solution(
                info,
                trans=None,  # No coordinate transform needed
                src=src,
                bem=bem_solution,
                eeg=config['forward']['eeg'],
                meg=config['forward']['meg'],
                mindist=config['forward']['mindist'],
                n_jobs=1,
                verbose=False
            )
        else:
            # Analytical sphere BEM (Berg-Scherg approximation)
            print(f"    Using analytical sphere BEM solution")
            # 0.9.13: the potential is evaluated on the outer sphere, as the BEM path does (it projects
            # every electrode onto the outer surface); before, at the raw position, which on the
            # brain-centred spheres was inside the head. analytic_electrodes: raw reproduces that.
            from ..config import ANALYTIC_ELECTRODES_DEFAULT
            # The configuration's setting, else the model's (create_bem writes it), else the default.
            section = ((config.get('bem') if hasattr(config, 'get') else None) or {}).get('sphere') or {}
            mode = (section.get('analytic_electrodes')
                    or (bem.get('analytic_electrodes') if hasattr(bem, 'get') else None)
                    or ANALYTIC_ELECTRODES_DEFAULT)
            fwd_info = info
            if mode == 'projected':
                from ..bem.sphere import project_onto_analytic_sphere
                fwd_info = project_onto_analytic_sphere(info, bem)
                moved = np.linalg.norm(np.array([c['loc'][:3] for c in fwd_info['chs']])
                                       - np.array([c['loc'][:3] for c in info['chs']]), axis=1) * 1000
                print(f"    Electrodes projected onto the outer sphere (moved median {np.median(moved):.2f} mm, "
                      f"max {moved.max():.2f} mm)")

            fwd = mne.make_forward_solution(
                fwd_info,
                trans=None,  # No coordinate transform needed (already aligned)
                src=src,
                bem=bem,
                eeg=config['forward']['eeg'],
                meg=config['forward']['meg'],
                mindist=config['forward']['mindist'],
                n_jobs=1,
                verbose=False
            )
            if fwd_info is not info:
                # The projection is how the potential is evaluated, not where the electrodes are: the
                # forward's info keeps the registered positions, as on every other path. Readers that
                # perturb the montage (validation.robustness via TruthForward) then shift before projecting.
                registered = {c['ch_name']: c['loc'] for c in info['chs']}
                with fwd['info']._unlock():
                    for ch in fwd['info']['chs']:
                        ch['loc'][:] = registered[ch['ch_name']]

    elif bem_type == 'ellipsoid':
        # Ellipsoid BEM requires numerical solution
        print(f"    Computing numerical ellipsoid BEM solution")

        # Create BEM solution from ellipsoid surfaces
        bem_solution = _solve_bem(bem['surfs'], verbose=False)

        fwd = mne.make_forward_solution(
            info,
            trans=None,  # No coordinate transform needed
            src=src,
            bem=bem_solution,
            eeg=config['forward']['eeg'],
            meg=config['forward']['meg'],
            mindist=config['forward']['mindist'],
            n_jobs=1,
            verbose=False
        )

    else:
        raise ValueError(f"Unknown BEM type: {bem_type}")

    # Which solver made this forward, so a saved one can be told from one made before the order fix.
    solver_tag = ANALYTIC_TAG if (bem_type == 'sphere' and not is_numerical_sphere) else SOLVER_TAG
    tag_forward(fwd, solver_tag)
    from ..utils.io_utils import get_data_dir
    write_forward_tag(get_data_dir(config), solver_tag, bem_type)

    # Interpolated channels the eeg_data step dropped are dropped here too,
    # before referencing, so the leadfield is average-referenced over exactly the
    # channels the data were. The forward is computed for the whole array first,
    # because each electrode's row does not depend on the others; ``info`` keeps
    # every electrode for the head model and source space.
    excluded = list(previous_outputs.get('excluded_channels') or [])
    if excluded:
        missing = [c for c in excluded if c not in fwd['sol']['row_names']]
        if missing:
            raise ValueError(f"excluded channels {missing} are not in the forward solution")
        fwd = mne.pick_channels_forward(fwd, exclude=excluded, verbose=False)
        print(f"    Interpolated channel(s) {excluded} removed from the leadfield "
              f"({fwd['nchan']} rows remain)")

    # The data are average-referenced (eeg_data step), so the leadfield must be
    # too. MNE's EEG forward is not average-referenced: its channel mean is a
    # median 0.75-0.84 of each column's RMS. MNE's own inverse applies the
    # average-reference projector to both the gain and the data, but every
    # inverse here is hand-rolled on fwd['sol']['data'] and epochs.get_data(),
    # and until this existed the projector was added and never applied, so the
    # operator was built from an unreferenced G and applied to data in whatever
    # reference the file carried (X57). `forward.average_reference: false`
    # restores that behaviour, to reproduce runs that predate the fix.
    if config['forward'].get('average_reference', True):
        average_reference_leadfield(fwd)
        print(f"    Leadfield average-referenced (matches the data's average reference)")

    # Get forward solution statistics
    n_sources = fwd['nsource']
    n_channels = fwd['nchan']

    print(f"    ✓ Forward solution: {n_channels} channels × {n_sources} sources")

    # MNE silently discards sources that fall outside the inner-skull surface,
    # so a source space and the forward built from it can disagree with nothing
    # in the log to say so. That is how 868dea9's olfactory-bulb problem went
    # unnoticed — 30% of bulb sources outside the standard ellipsoid — and how
    # the sphere BEM was found to drop 25% of the anatomical surface (X40).
    #
    # Anything downstream that indexes source-space arrays by forward column
    # (parcel assignments, per-vertex normals) is silently misaligned when this
    # happens, so it is worth saying loudly.
    n_requested = int(sum(s['nuse'] for s in src))
    kept = kept_source_indices(src, fwd['src'])
    if len(kept) != n_sources:  # pragma: no cover - MNE invariant
        raise RuntimeError(
            f"forward has {n_sources} sources but its source space lists "
            f"{len(kept)} in-use vertices"
        )

    # Re-emit every per-source array restricted to the sources MNE kept, in
    # forward column order. Downstream steps (inverse export, ROI extraction)
    # index these by STC row, and until this existed they truncated from the
    # front instead, which assigns every row after the first dropped source to
    # the wrong coordinate and parcel.
    source_coords_mm = np.asarray(previous_outputs['source_coords_mm'])
    if len(source_coords_mm) != n_requested:
        raise ValueError(
            f"source_coords_mm has {len(source_coords_mm)} rows but the source "
            f"space has {n_requested} in-use vertices"
        )
    source_coords_kept = source_coords_mm[kept]

    roi_assignments = None
    if len(src) > 0 and src[0].get('roi_assignments') is not None:
        roi_assignments = np.asarray(src[0]['roi_assignments'])
        if len(roi_assignments) != n_requested:
            raise ValueError(
                f"roi_assignments has {len(roi_assignments)} entries but the "
                f"source space has {n_requested} in-use vertices"
            )
        roi_assignments = roi_assignments[kept]

    if n_sources < n_requested:
        dropped = n_requested - n_sources
        print(f"    ⚠️  BEM CONTAINMENT: {dropped:,} of {n_requested:,} sources "
              f"({dropped / n_requested:.1%}) fall outside the inner skull and "
              f"were dropped from the forward.")
        print(f"        Either the conductor is too small for this source space, "
              f"or the source space extends beyond the brain. Source "
              f"coordinates and parcel assignments have been restricted to the "
              f"{n_sources:,} sources the forward kept.")

    # Save intermediate data and create visualizations
    if config['outputs'].get('save_intermediate', True):
        from ..utils.io_utils import save_pickle, get_data_dir, get_figures_dir
        from ..utils.step_visualizations import visualize_step4_forward

        data_dir = get_data_dir(config)
        figures_dir = get_figures_dir(config)

        # Save forward solution
        save_pickle(fwd, data_dir / 'step4_forward.pkl')
        print(f"    Saved: {data_dir / 'step4_forward.pkl'}")

        # Create forward solution visualization
        fig = visualize_step4_forward(fwd, fwd['info'], figures_dir / 'step4_forward.png')
        print(f"    Saved: {figures_dir / 'step4_forward.png'}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    return {
        'fwd': fwd,
        # Per-source arrays aligned with the forward's columns. These override
        # the source-space step's versions in `previous_outputs`.
        'source_coords_mm': source_coords_kept,
        'n_sources': int(n_sources),
        'roi_assignments': roi_assignments,
        'kept_source_indices': kept,
    }


def average_reference_leadfield(fwd):
    """Subtract the across-channel mean from every EEG row of the leadfield, in place.

    Both ``fwd['sol']['data']`` and ``fwd['_orig_sol']`` (which
    ``mne.convert_forward_solution`` re-reads when an orientation constraint is
    applied) are referenced, so every path to the gain sees the same reference.
    This is ``P @ G`` with ``P = I - 11'/n``, the average-reference projector,
    and is idempotent.
    """
    picks = mne.pick_types(fwd['info'], meg=False, eeg=True)
    if len(picks) == 0:
        return fwd
    G = fwd['sol']['data']
    G[picks] -= G[picks].mean(axis=0, keepdims=True)
    orig = fwd.get('_orig_sol')
    if orig is not None:
        orig[picks] -= orig[picks].mean(axis=0, keepdims=True)
    return fwd


def kept_source_indices(src_before, src_after):
    """Row indices (into the pre-forward source arrays) of the sources a forward kept.

    ``mne.make_forward_solution`` discards sources outside the inner skull and
    records the survivors only in ``fwd['src'][i]['vertno']``. Per-source
    arrays built by the source-space step are ordered entry by entry, each in
    ``vertno`` order, so the position of each surviving vertex in the original
    entry's ``vertno`` (plus the entry offset) is its row in those arrays.
    """
    idx = []
    offset = 0
    for before, after in zip(src_before, src_after):
        before_v = np.asarray(before['vertno'])
        after_v = np.asarray(after['vertno'])
        pos = {int(v): i for i, v in enumerate(before_v)}
        try:
            rows = np.array([pos[int(v)] for v in after_v], dtype=int)
        except KeyError as e:
            raise ValueError(
                f"forward source space lists vertex {e} that the input source "
                f"space does not have"
            ) from None
        idx.append(offset + rows)
        offset += len(before_v)
    if len(src_before) != len(src_after):
        raise ValueError(
            f"source space has {len(src_before)} entries, forward's has "
            f"{len(src_after)}"
        )
    return np.concatenate(idx) if idx else np.zeros(0, dtype=int)
