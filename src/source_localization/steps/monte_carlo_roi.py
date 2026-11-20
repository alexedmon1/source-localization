"""Monte Carlo ROI extraction: many sparse grids instead of one arbitrary grid.

Replaces `inverse_solution` + `roi_extraction` when
``source_space.source_sampling: monte_carlo``.

A source space is a discrete approximation of a continuous current
distribution, and a deployed grid is one arbitrary placement of it. Its phase is
not anatomical -- the Cartesian grid is anchored to voxel 0 of the volume array,
the corner of a bounding box -- and which small parcels get sampled depends on
it. Sweeping the Cartesian offset across a single cell moves coverage between 29
and 32 parcels, with `Auditory_L` sampled in 9 of 10 offsets and `Auditory_R` in
9 of 10, but not the same nine.

This integrates over placement instead of picking one: draw K sparse
configurations from a dense pool, and average the ROI operators they induce.

It is nearly free, because the parcel time series is linear in the sensor data::

    y_p = mean_{i in p} (W_norm[i, :] . B) = (mean_{i in p} W_norm[i, :]) . B

so averaging ROI time series over K draws is algebraically identical to
averaging the K operators and applying the result once. Nothing per-draw is
materialised, no vertex-level estimate is built, and the operator depends only
on (montage, BEM, source pool) -- not on the recording -- so it is computed once
and reused for every subject.

Measured against a dense 0.20 mm pool standing in for continuous truth, at 160
sources and K=100: median SNR gain 1.14x, auditory ~1.20x. K converges by 100;
K=200 and K=400 are identical. 80 sources per draw is past a cliff where parcels
start dropping out of draws entirely.

**ROI-only by construction.** No single grid is ever solved, so there is no
vertex set for a vertex-level analysis to refer to. That is a feature rather
than a gap: a vertex-level result was always a statement about one arbitrary
discretisation, and this makes that impossible to ignore rather than impossible
to see. Requesting vertex output alongside `monte_carlo` raises.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..source_space.realizations import (DEBIASED_MIN_SAMPLES_PER_CHANNEL, DEFAULT_READOUT,
                                          DIRECTIONS_CHOICES, DIRECTIONS_FILE, DIRECTIONS_TAG,
                                          LEGACY_DIRECTIONS_TAG, build_roi_operator,
                                          check_monte_carlo_readout, dominant_columns,
                                          parcel_leadfield_directions, parcel_member_readouts,
                                          parcel_readouts)
from ..source_space.roi_combine import resolve_combine_mode

#: Written when ``source_space.monte_carlo.debiased_power.enabled`` (evoked data only).
DEBIASED_FILE = 'step6_roi_power_debiased.pkl'
DEBIASED_RECORD = 'step6_roi_power_debiased.json'


def _labels_for_pool(config, previous_outputs, n_pool):
    """Parcel name per pool source, by the same rule roi_extraction uses."""
    import json

    import nibabel as nib

    from ..utils.atlas import get_true_affine
    from .roi_extraction import map_sources_to_rois_nearest

    pkg = Path(__file__).resolve().parent.parent
    mapping = json.loads((pkg / config['inputs']['roi_mapping']).read_text())
    rois = mapping.get('rois', mapping)
    skip = {'Background', 'Exterior'}
    label_to_roi = {
        int(k): v.get('name', f'ROI_{k}')
        for k, v in rois.items()
        if v.get('name') not in skip
    }

    # The forward step re-emits roi_assignments and source_coords_mm restricted to the
    # sources MNE kept, in forward column order. Before 0.9.2 this read the source space's
    # unrestricted list and cut it to length, so one dropped pool source shifted every later
    # label by one.
    assign = previous_outputs.get('roi_assignments')
    if assign is not None:
        assign = np.asarray(assign)
        if len(assign) != n_pool:
            raise ValueError(f"roi_assignments has {len(assign)} entries but the pool has "
                             f"{n_pool} sources; the forward step should have restricted it")
        return [label_to_roi.get(int(a)) for a in assign]

    coords = np.asarray(previous_outputs['source_coords_mm'])
    if len(coords) != n_pool:
        raise ValueError(f"source_coords_mm has {len(coords)} rows but the pool has {n_pool} "
                         f"sources; the forward step should have restricted it")
    nii = nib.load(pkg / config['inputs']['brain_labels'])
    mapping_by_roi = map_sources_to_rois_nearest(
        coords, nii.get_fdata(), get_true_affine(nii), label_to_roi)
    labels = [None] * n_pool
    for roi_name, idxs in mapping_by_roi.items():
        for i in idxs:
            if i < n_pool:
                labels[i] = roi_name
    return labels


def check_pool_sampling_config(config, sampling):
    """Refuse settings that Monte Carlo or parcel-subspace sampling would silently ignore (0.9.2).

    Both replace the inverse and ROI-extraction steps with one operator built from a dense pool,
    so options read only by those steps never take effect, and two source spaces have no dense
    pool to draw from. Before 0.9.2 each of these ran without a word:

    * ``inverse.method``: Monte Carlo always builds sLORETA (3x3 block for free sources);
      parcel-subspace uses ``source_space.parcel_subspace.method`` (default MNE). Another method
      is refused rather than replaced. ``sLORETA``, what every preset says, is accepted under
      both.
    * ``roi.use_proximity``, ``roi.include_categories`` and ``roi.merge_bilateral``: read by
      fixed-sampling ROI extraction only. Parcel-subspace also ignores ``roi_extraction.combine``.
    * ``roi_based``: its sources sit at parcel centroids by construction; there is no pool.
    * The icosphere surface: it is never built dense (305 sources on ``sphere_surface``), so
      draws would resample nearly the whole set.
    """
    if sampling not in ('monte_carlo', 'parcel_subspace'):
        return
    problems = []
    pipe = config.get('pipeline') or {}
    ss = config.get('source_space') or {}
    source_type = pipe.get('source_type')
    if source_type == 'roi_based':
        problems.append("source_type roi_based places one set of sources at parcel centroids; "
                        "there is no dense pool to draw from (use fixed sampling)")
    surface_method = (ss.get('surface') or {}).get('method', 'anatomical')
    if source_type == 'surface' and surface_method != 'anatomical':
        problems.append(f"the {surface_method} surface is not built dense, so there is no pool "
                        "to draw from (use the anatomical surface, or fixed sampling)")
    method = str((config.get('inverse') or {}).get('method', 'sLORETA'))
    if sampling == 'monte_carlo':
        if method.upper() != 'SLORETA':
            problems.append(f"inverse.method {method} is not used: Monte Carlo builds sLORETA "
                            "operators (set inverse.method: sLORETA, or use fixed sampling)")
    else:
        from ..source_space.parcel_subspace import DEFAULT_METHOD
        own = str((ss.get('parcel_subspace') or {}).get('method', DEFAULT_METHOD))
        if method.upper() not in ('SLORETA', own.upper()):
            problems.append(f"inverse.method {method} is not used: parcel-subspace solves with "
                            f"source_space.parcel_subspace.method ({own})")
    roi = config.get('roi') or {}
    ignored = [k for k in ('use_proximity', 'include_categories', 'merge_bilateral') if roi.get(k)]
    if sampling == 'parcel_subspace' and (config.get('roi_extraction') or {}).get('combine'):
        ignored.append('roi_extraction.combine')
    if ignored:
        problems.append(f"{', '.join(ignored)} apply to fixed-sampling ROI extraction only and "
                        f"would be ignored under {sampling}")
    if problems:
        raise ValueError(f"source_sampling: {sampling} cannot honour this configuration:\n  - "
                         + "\n  - ".join(problems))


def pool_leadfield(config, previous_outputs, directions='dominant'):
    """The pool's leadfield, with each source's parcel.

    Shared by the Monte Carlo and parcel-subspace steps, which build different ROI operators
    from the same pool. Returns a dict with ``G``, ``n_comp``, ``orientation``, ``source_type``,
    ``coords`` and ``labels``.

    ``directions='dominant'`` (the default, and what the parcel-subspace step uses): one column
    per source, a free source collapsed to its dominant direction; ``n_comp`` is None.
    ``'three'``: free sources keep their three columns, normal-fixed ones their one; ``G`` is
    (n_channels, sum(n_comp)), columns in source order. When every source is normal-fixed the
    two are the same pool and ``n_comp`` is None.
    """
    if directions not in DIRECTIONS_CHOICES:
        raise ValueError(f"directions must be one of {DIRECTIONS_CHOICES}, got {directions!r}")
    fwd = previous_outputs['fwd']
    inv_cfg = config.get('inverse', {})
    if previous_outputs.get('epochs') is not None:
        # The operator is applied to epochs.get_data(); its columns follow the forward's rows.
        from .inverse_solution import _check_channel_alignment
        _check_channel_alignment(fwd, previous_outputs['epochs'])

    # Fixed orientation where the source space carries meaningful normals, so a
    # pool source is one leadfield column. Anything else stays free and is
    # collapsed to its dominant orientation, because the operator average is
    # defined over one column per source.
    from .inverse_solution import apply_orientation_constraint
    source_type = config.get('pipeline', {}).get('source_type')
    orientation = inv_cfg.get('orientation')
    if orientation is None:
        surf = (config.get('source_space') or {}).get('surface') or {}
        anatomical = (source_type == 'surface'
                      and surf.get('method', 'anatomical') == 'anatomical')
        orientation = 'fixed' if anatomical else 'free'

    fwd_c, n_comp_fwd, _ = apply_orientation_constraint(
        fwd, orientation=orientation, loose=float(inv_cfg.get('loose', 0.2)),
        verbose=True)
    G = fwd_c['sol']['data']
    n_comp = None
    n_free = G.shape[1] // 3 if n_comp_fwd == 3 else 0
    if n_comp_fwd == 3 and directions == 'three':
        n_comp = np.full(G.shape[1] // 3, 3)
        print(f"    Free orientation: three directions per source "
              f"({len(n_comp)} sources, 3x3 sLORETA block)")
    elif n_comp_fwd == 3:
        G = dominant_columns(G)
        print(f"    Free orientation collapsed to dominant direction "
              f"({G.shape[1]} sources)")
    n_pool = G.shape[1] if n_comp is None else len(n_comp)
    return {'G': G, 'n_comp': n_comp, 'n_free': n_free,
            'orientation': orientation, 'source_type': source_type,
            'coords': np.asarray(previous_outputs['source_coords_mm']),
            'labels': _labels_for_pool(config, previous_outputs, n_pool)}


def run(config, previous_outputs):
    """Build the Monte Carlo ROI operator and apply it to the recording."""
    print("Monte Carlo ROI Extraction")

    mc = (config['source_space'].get('monte_carlo') or {})
    n_sources = int(mc.get('n_sources', 160))
    n_draws = int(mc.get('n_draws', 100))
    seed = int(mc.get('seed', 20260821))
    align_draws = bool(mc.get('align_draws', False))
    directions = mc.get('directions', 'three')
    if directions not in DIRECTIONS_CHOICES:
        raise ValueError(f"source_space.monte_carlo.directions must be one of {DIRECTIONS_CHOICES}, "
                         f"got {directions!r}")
    check_monte_carlo_readout(config)
    readout = mc.get('readout', DEFAULT_READOUT)
    debiased = mc.get('debiased_power') or {}
    baseline_mask = None
    if debiased.get('enabled'):
        baseline_mask = _debiased_baseline(previous_outputs, debiased['baseline'])

    inv_cfg = config.get('inverse', {})
    lambda2 = inv_cfg.get('lambda2')
    if lambda2 is None:                        # as the fixed path; 0 is refused by Config
        from ..config import INVERSE_SNR_DEFAULT
        lambda2 = 1.0 / float(inv_cfg.get('snr', INVERSE_SNR_DEFAULT)) ** 2

    epochs = previous_outputs['epochs']
    pool = pool_leadfield(config, previous_outputs, directions=directions)
    G, orientation = pool['G'], pool['orientation']
    n_comp = pool['n_comp']
    n_pool = G.shape[1] if n_comp is None else len(n_comp)

    coords, labels = pool['coords'], pool['labels']
    n_labelled = sum(1 for x in labels if x)
    print(f"    Pool: {n_pool:,} sources, {n_labelled:,} labelled")
    print(f"    Drawing {n_draws} configurations of {n_sources} sources")

    combine = resolve_combine_mode(config)
    if combine != 'mean':
        print(f"    Within-ROI combination: {combine}")
    if align_draws:
        print("    Draw signs aligned per parcel before averaging")
    if n_comp is not None and (combine != 'mean' or align_draws):
        print("    Three-direction parcels are a vector mean in the head frame: "
              "combine and align_draws apply to one-direction parcels only")
    operator, parcels, report = build_roi_operator(
        G, coords, labels, n_sources=n_sources, k=n_draws, seed=seed,
        lambda2=lambda2, combine=combine, align_draws=align_draws,
        n_comp=n_comp)
    weak = sorted((report[p]['draw_coherence'], p) for p in parcels
                  if report[p]['draw_coherence'] < 0.5)
    if weak:
        print(f"    {'Aligned' if align_draws else '⚠️  Unaligned'}: {len(weak)} parcel(s) whose draws "
              f"cancel below half strength (draw_coherence):")
        for coh, p in weak:
            print(f"          {p} ({coh:.2f})")
    print(f"    Operator: {operator.shape[0]} parcels x {operator.shape[-1]} channels"
          + ("" if n_comp is None else
             f", {sum(report[p]['n_directions'] == 3 for p in parcels)} of them three-direction"))

    # Per-parcel gain, and the collinearity that makes some of it unreliable.
    gains = [report[p]['gain'] for p in parcels]
    print(f"    SNR gain vs a single draw: median {np.median(gains):.2f}x, "
          f"range {min(gains):.2f}-{max(gains):.2f}x")
    degenerate = [p for p in parcels if report[p]['collinear_with']]
    if degenerate:
        print(f"    ⚠️  {len(degenerate)} parcel(s) near-collinear with another; "
              f"their individual gain is not meaningful:")
        for p in degenerate:
            print(f"          {p} ~ {report[p]['collinear_with']} "
                  f"(|cos| {report[p]['max_collinearity']:.3f})")

    data = epochs.get_data()                       # (n_epochs, n_chan, n_times)
    flat = data.transpose(1, 0, 2).reshape(data.shape[1], -1)
    roi_stcs_vector = roi_stcs_magnitude = None
    signed_dirs = None
    draw_kw = dict(n_comp=n_comp, n_sources=n_sources, k=n_draws, seed=seed, lambda2=lambda2)
    three_dir = n_comp is not None and any(report[p]['n_directions'] == 3 for p in parcels)
    member = None
    if (three_dir and readout == 'mean_of_norms') or baseline_mask is not None:
        noise_cov = None
        if baseline_mask is not None:
            base = data[:, :, baseline_mask].transpose(1, 0, 2).reshape(data.shape[1], -1)
            noise_cov = base @ base.T / base.shape[1]     # second moment about zero, as |W y|^2 is
        print(f"    Applying each draw to the data ({n_draws} draws, {flat.shape[1]:,} samples): "
              + ", ".join(x for x, on in (("mean of members' norms", three_dir and readout == 'mean_of_norms'),
                                          ("debiased power", noise_cov is not None)) if on))
        member = parcel_member_readouts(G, coords, labels, parcels, flat,
                                        norms=three_dir and readout == 'mean_of_norms',
                                        noise_cov=noise_cov, **draw_kw)
    if n_comp is None:
        roi = operator @ flat
        roi = roi.reshape(len(parcels), data.shape[0], data.shape[2])
        roi_stcs_signed = {p: roi[i].reshape(-1) for i, p in enumerate(parcels)}
        roi_stcs_magnitude = roi_stcs_signed     # as before 0.9.2: one-direction runs write signed only
    else:
        # Vector first; magnitude is its norm per sample (taken last), signed one fixed
        # direction per parcel (parcel_readouts).
        vec = np.einsum('pkc,ct->pkt', operator, flat)
        dims = [report[p]['n_directions'] for p in parcels]
        signed_dirs = parcel_leadfield_directions(G, n_comp, labels, parcels)
        rows = parcel_readouts(operator, signed_dirs)
        sig = rows @ flat
        roi_stcs_signed = {p: sig[i] for i, p in enumerate(parcels)}
        roi_stcs_magnitude = {p: np.linalg.norm(vec[i, :d], axis=0)
                              for i, (p, d) in enumerate(zip(parcels, dims))}
        if member is not None and member['mean_of_norms'] is not None:
            # readout: mean_of_norms. Three-direction parcels only; a one-direction parcel (normal-fixed
            # members, merged by roi_extraction.combine) keeps |its combined row . y|, as before.
            for i, (p, d) in enumerate(zip(parcels, dims)):
                if d == 3:
                    roi_stcs_magnitude[p] = member['mean_of_norms'][i]
        roi_stcs_vector = {p: vec[i, :d] for i, (p, d) in enumerate(zip(parcels, dims))}

    # The ROI series and the run's records are its product, written whatever
    # outputs.save_intermediate says (before 0.9.4 it suppressed them too).
    import json

    from ..utils.export_set import export_roi_to_set
    from ..utils.io_utils import get_data_dir, get_output_variants, save_pickle

    data_dir = get_data_dir(config)
    variants = get_output_variants(config)
    save_pickle(roi_stcs_signed, data_dir / 'step6_roi_timeseries_signed.pkl')
    rec = directions_record(directions, n_comp, parcels, report, signed_dirs, pool['n_free'],
                            readout=readout)
    (data_dir / DIRECTIONS_FILE).write_text(json.dumps(rec, indent=2))
    debiased_out = None
    if member is not None and member['debiased_power'] is not None:
        Dp = member['debiased_power'].reshape(len(parcels), data.shape[0], data.shape[2]).mean(axis=1)
        debiased_out = {p: Dp[i] for i, p in enumerate(parcels)}
        save_pickle({'power': debiased_out, 'times': np.asarray(epochs.times)}, data_dir / DEBIASED_FILE)
        (data_dir / DEBIASED_RECORD).write_text(json.dumps(
            _debiased_record(debiased, epochs, baseline_mask, n_draws, n_sources), indent=2))
        print(f"    Saved: {data_dir / DEBIASED_FILE}")
    if roi_stcs_vector is not None:
        save_pickle(roi_stcs_magnitude, data_dir / 'step6_roi_timeseries_magnitude.pkl')
        save_pickle(roi_stcs_vector, data_dir / 'step6_roi_timeseries_vector.pkl')
    mc_report = {'n_sources': n_sources, 'n_draws': n_draws, 'seed': seed,
                 'combine': combine, 'align_draws': align_draws, 'readout': rec['magnitude_readout'],
                 'pool_sources': int(n_pool), 'orientation': orientation,
                 'parcels': parcels, 'per_parcel': report}
    (data_dir / 'monte_carlo_report.json').write_text(json.dumps(
        mc_report, indent=2, default=float))
    if 'signed' in variants:
        export_roi_to_set(roi_stcs_signed, sfreq=epochs.info['sfreq'],
                          output_path=data_dir / 'roi_timeseries_signed.set',
                          subject_id='source_localized_signed')
    print(f"    Saved: {data_dir / 'roi_timeseries_signed.set'}")
    if roi_stcs_vector is not None and 'magnitude' in variants:
        export_roi_to_set(roi_stcs_magnitude, sfreq=epochs.info['sfreq'],
                          output_path=data_dir / 'roi_timeseries_magnitude.set',
                          subject_id='source_localized_magnitude')
        print(f"    Saved: {data_dir / 'roi_timeseries_magnitude.set'}")

    return {
        'roi_stcs': roi_stcs_signed,
        'roi_stcs_magnitude': roi_stcs_magnitude,
        'roi_stcs_signed': roi_stcs_signed,
        'roi_stcs_vector': roi_stcs_vector,
        'roi_labels': parcels,
        'roi_source_mapping': {p: [] for p in parcels},
        'monte_carlo_report': report,
        'monte_carlo_operator': operator,
        'monte_carlo_directions': rec,
        'roi_power_debiased': debiased_out,
    }


def _debiased_baseline(previous_outputs, baseline):
    """Boolean mask of the epochs' baseline samples, or a refusal (debiased power, evoked data only)."""
    if previous_outputs.get('raw') is not None:
        raise ValueError("source_space.monte_carlo.debiased_power needs epoched evoked data with a pre-stimulus "
                         "baseline; this recording is continuous (cut into 1 s epochs from t = 0), so it has no "
                         "noise-only segment. Debiased power is not defined for resting-state data.")
    epochs = previous_outputs['epochs']
    times = np.asarray(epochs.times)
    tmin, tmax = float(baseline[0]), float(baseline[1])
    if tmin < times[0] - 1e-9 or tmax > times[-1] + 1e-9:
        raise ValueError(f"source_space.monte_carlo.debiased_power.baseline [{tmin}, {tmax}] s is not inside the "
                         f"epochs ([{times[0]:.3f}, {times[-1]:.3f}] s)")
    mask = (times >= tmin - 1e-9) & (times <= tmax + 1e-9)
    n_ch = len(epochs.ch_names)
    n = int(mask.sum()) * len(epochs)
    need = DEBIASED_MIN_SAMPLES_PER_CHANNEL * n_ch
    if n < need:
        raise ValueError(f"source_space.monte_carlo.debiased_power: the baseline holds {n} samples "
                         f"({int(mask.sum())} per epoch x {len(epochs)} epochs); the noise covariance needs at least "
                         f"{DEBIASED_MIN_SAMPLES_PER_CHANNEL} per channel ({need} for {n_ch} channels)")
    return mask


def _debiased_record(cfg, epochs, mask, n_draws, n_sources):
    return {
        'what': ("debiased parcel power per time sample: mean over epochs of [mean over draws of mean over the "
                 "parcel's drawn members of (|W_m y|^2 - tr(W_m C W_m'))], C the noise covariance of the baseline "
                 "samples (second moment about zero, all epochs, in the data the operators are applied to)"),
        'units': "squared units of the standardised (sLORETA) source estimate; comparable between parcels and "
                 "time points of one run, not an absolute power",
        'is_a_time_series_of_activity': False,
        'note': ("a power estimate: its noise term has expectation zero, so single epochs or samples can be "
                 "negative; averaging over epochs is what makes it converge. Not defined for resting state."),
        'baseline_s': [float(x) for x in cfg['baseline']],
        'n_epochs': int(len(epochs)),
        'n_baseline_samples_per_epoch': int(mask.sum()),
        'n_baseline_samples': int(mask.sum()) * int(len(epochs)),
        'n_channels': int(len(epochs.ch_names)),
        'n_draws': int(n_draws), 'n_sources_per_draw': int(n_sources),
        'times_s': [float(epochs.times[0]), float(epochs.times[-1])],
        'evidence': "reports/no_scalp_2026-11/diag/README.md section 4",
    }


def directions_record(directions, n_comp, parcels, report, signed_dirs=None, n_free_pool=None,
                      readout=DEFAULT_READOUT):
    """What the pool's free sources were given, for ``data/step6_mc_directions.json``.

    ``mc_directions`` is the tag study/run_status.py reads: three-direction-block-v1 when free
    sources kept three columns, dominant-direction-legacy when they were collapsed (every release
    before 0.9.2, or ``directions: dominant``), and ``none`` when the pool had no free source
    (anatomical surface), where the two settings build the same operator.
    """
    if n_comp is not None:
        n_free = int((np.asarray(n_comp) == 3).sum())
        tag = DIRECTIONS_TAG
    else:
        n_free = n_free_pool
        tag = LEGACY_DIRECTIONS_TAG if n_free else 'none'
    rec = {'mc_directions': tag, 'directions': directions, 'n_free_sources': n_free}
    # magnitude_readout: what the three-direction parcels' magnitude series is (study/run_status reads it).
    # A run without three-direction parcels writes no separate magnitude series: 'none'.
    three = n_comp is not None and any(report[p].get('n_directions') == 3 for p in parcels)
    rec['magnitude_readout'] = readout if three else 'none'
    rec['readout_setting'] = readout
    if tag == DIRECTIONS_TAG:
        rec.update({
            'form': 'three directions per free source, 3x3 sLORETA block; parcel = vector mean',
            'magnitude': ("per sample, the mean over draws of the mean over the parcel's drawn members of each "
                          "member's own |W_m y| (readout: mean_of_norms)" if readout == 'mean_of_norms' else
                          "norm of the parcel 3-vector per sample (readout: vector_mean)")
                         + "; one-direction parcels: |signed|",
            'signed': ("the parcel 3-vector read along its dominant leadfield direction "
                       "(top eigenvector of the members' summed G^T G), dorsal sign; "
                       "one-direction parcels as before"),
            'signed_direction': {p: (None if d is None else [float(x) for x in d])
                                 for p, d in zip(parcels, signed_dirs or [None] * len(parcels))},
            'n_directions': {p: report[p]['n_directions'] for p in parcels},
        })
    elif tag == LEGACY_DIRECTIONS_TAG:
        rec['form'] = 'free sources collapsed to their dominant leadfield direction (before 0.9.2)'
    else:
        rec['form'] = 'every pool source normal-fixed; one direction each'
    return rec
