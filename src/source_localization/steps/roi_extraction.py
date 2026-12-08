"""Step 7: ROI Extraction.

Extract source activity for each ROI defined in the atlas.

Produces both magnitude and signed ROI time series:
- Magnitude: Always positive, for power/spectral analysis
- Signed: Preserves sign (normal component under fixed orientation, max-variance
  component under free orientation), for connectivity/correlation analysis
"""

import numpy as np

from ..source_space.roi_combine import combine_sources, resolve_combine_mode
import nibabel as nib
import json
from pathlib import Path
from scipy.spatial import cKDTree

from ..utils.atlas import get_true_affine

#: Parcels with and without sources, written by every fixed-sampling run (2026-11-18 audit).
ROI_COVERAGE_FILE = 'step6_roi_coverage.json'


def run(config, previous_outputs):
    """
    Extract ROI-level source estimates using spatial proximity mapping.

    Processes both magnitude and signed source time courses.

    Parameters
    ----------
    config : Config
        Pipeline configuration
    previous_outputs : dict
        Outputs from previous steps containing:
        - 'stc': mne.SourceEstimate - Source time courses (magnitude, backward compat)
        - 'stc_magnitude': mne.SourceEstimate - Magnitude source time courses
        - 'stc_signed': mne.SourceEstimate - Signed source time courses
        - 'source_coords_mm': ndarray - Source coordinates in mm
        - 'n_sources': int - Number of sources

    Returns
    -------
    outputs : dict
        Dictionary containing:
        - 'roi_stcs': dict - Magnitude ROI time series (backward compat)
        - 'roi_stcs_magnitude': dict - Magnitude ROI time series
        - 'roi_stcs_signed': dict - Signed ROI time series
        - 'roi_labels': list - ROI names
        - 'roi_source_mapping': dict - Sources assigned to each ROI
    """
    # Default false: a source belongs to the parcel it lands in. Proximity
    # assignment spreads each source over every parcel within a radius, which
    # is a free parameter and acts in opposite directions on different source
    # spaces (it raised Cartesian concordance 0.387 -> 0.742 while dropping
    # shell 0.818 -> 0.292). It existed for sparse label volumes; Allen-32 with
    # the corrected placement mask does not need it. Scheduled for removal.
    use_proximity = config['roi'].get('use_proximity', False)
    proximity_radius_mm = config['roi'].get('proximity_radius_mm', 2.0)

    print(f"  Extracting ROI-level source activity:")

    # Extract inputs - support both old and new format
    # New format has separate magnitude and signed STCs
    stc_magnitude = previous_outputs.get('stc_magnitude', previous_outputs.get('stc'))
    stc_signed = previous_outputs.get('stc_signed', stc_magnitude)  # Fall back to magnitude
    source_coords_mm = previous_outputs['source_coords_mm']
    n_sources = previous_outputs['n_sources']
    src = previous_outputs.get('src')

    # For backward compatibility, use stc_magnitude as the primary
    stc = stc_magnitude

    # Check if we have roi_assignments from ROI-based source space
    has_roi_assignments = False
    roi_assignments = None

    # The forward step re-emits `roi_assignments` restricted to the sources
    # MNE kept, aligned with STC rows. Prefer that; fall back to the source
    # space's whole-space array when running from pickles that predate it.
    if previous_outputs.get('roi_assignments') is not None:
        roi_assignments = np.asarray(previous_outputs['roi_assignments'])
        has_roi_assignments = True
    elif src is not None and len(src) > 0 and src[0].get('roi_assignments') is not None:
        roi_assignments = np.asarray(src[0]['roi_assignments'])
        has_roi_assignments = True

    if has_roi_assignments:
        print(f"    Using direct ROI assignment (sources pre-assigned to ROIs)")
        use_proximity = False  # Override: use direct assignment
    else:
        # Atlas-based mapping: works with any source model as long as the
        # atlas label volume covers the source coordinate space.
        print(f"    Atlas-based mapping: method={'proximity' if use_proximity else 'nearest'}")
        if use_proximity:
            print(f"    Proximity radius: {proximity_radius_mm} mm")

    # Debug: Check for source count mismatch
    n_sources_stc = len(stc.data)
    n_sources_coords = len(source_coords_mm)
    print(f"    Source counts: stc.data={n_sources_stc}, coords={n_sources_coords}, n_sources={n_sources}")

    # These must agree exactly. They used to be reconciled by front-slicing
    # the coordinates and assignments to the STC's length, which pairs every
    # row after the first source MNE dropped with the wrong coordinate and
    # parcel. The forward step now emits arrays restricted to the kept sources,
    # so a mismatch here means a stale or hand-built `previous_outputs`.
    if n_sources_stc != n_sources_coords or (
        roi_assignments is not None and len(roi_assignments) != n_sources_stc
    ):
        raise ValueError(
            f"Source count mismatch: stc has {n_sources_stc:,} rows, "
            f"source_coords_mm has {n_sources_coords:,}"
            + (f", roi_assignments has {len(roi_assignments):,}"
               if roi_assignments is not None else "")
            + ". Re-run from the forward step so per-source arrays are "
              "restricted to the sources the forward kept."
        )
    n_sources = n_sources_stc

    # Load brain labels and ROI mapping
    package_dir = Path(__file__).parent.parent
    brain_labels_file = package_dir / config['inputs']['brain_labels']
    roi_mapping_file = package_dir / config['inputs']['roi_mapping']

    # Load brain label volume
    nii_labels = nib.load(brain_labels_file)
    label_data = nii_labels.get_fdata()

    # Resolve the affine by DETECTING the file's voxel-size convention rather
    # than assuming one. Label volumes do not agree:
    #   true units already : Atlas_3DRoisLeftRight.Labels.nii, allen_labels*.nii.gz
    #   10x-inflated header: coarse_parcellation/coarse_22roi_atlas.nii
    # get_true_affine() returns the affine unchanged for the first group, so this
    # is a no-op for Antwerp and both Allen atlases. It is not a no-op for the
    # coarse 22-ROI atlas, where the raw affine placed the labels at +/-49 mm
    # while sources sit at +/-5 mm — every source then fell outside the volume
    # and the nearest-labeled-voxel fallback silently collapsed all 215 shell
    # sources onto 2 of the 22 ROIs. Nothing raised, because the fallback always
    # finds *a* voxel.
    affine = get_true_affine(nii_labels)

    # Load ROI mapping JSON
    with open(roi_mapping_file, 'r') as f:
        roi_data = json.load(f)

    # Extract ROI definitions (JSON has top-level metadata + 'rois' dict)
    roi_mapping = roi_data.get('rois', roi_data)

    # Check for ROI category filtering (e.g., cortex-only)
    include_categories = config['roi'].get('include_categories', None)
    included_roi_ids = None
    if include_categories:
        categories = roi_data.get('categories', {})
        included_roi_ids = set()
        for category in include_categories:
            if category in categories:
                included_roi_ids.update(categories[category])
            else:
                print(f"    Warning: Unknown category '{category}', skipping")
        print(f"    ROI filtering: categories={include_categories}, {len(included_roi_ids)} ROIs included")

    # Create label -> ROI name mapping
    # In the UAnterwerpen atlas, the label ID in the NIfTI matches the ROI ID in JSON
    # Skip label 0 (Background) — it represents unlabeled tissue, not a brain ROI
    SKIP_LABEL_NAMES = {"Background", "Exterior"}
    label_to_roi = {}
    for roi_id_str, roi_info in roi_mapping.items():
        label_id = int(roi_id_str) if isinstance(roi_id_str, str) else roi_id_str
        roi_name = roi_info.get('name', roi_info.get('abbreviation', f'ROI_{label_id}'))
        # Skip non-brain labels
        if roi_name in SKIP_LABEL_NAMES:
            continue
        # Skip if filtering and this ROI is not in included categories
        if included_roi_ids is not None and label_id not in included_roi_ids:
            continue
        label_to_roi[label_id] = roi_name

    # Bilateral merging. `roi.merge_bilateral: [Cerebellum, Olfactory_Bulb, ...]`
    # maps <base>_L and <base>_R onto a single <base>, so their sources are
    # averaged together rather than split between two parcels.
    #
    # This is not tidying. A 30-channel dorsal array cannot separate these pairs:
    # the cosine between their dominant sensor topographies is 0.999 for the
    # olfactory bulbs and cerebellum and 0.992 for the thalamus, against 0.099
    # for auditory and 0.184 for somatosensory. When two parcels are that
    # collinear the inverse splits their shared signal on arbitrary grounds, so
    # reporting them separately invents a lateralisation the data cannot support
    # -- and the split is unstable, swinging with nothing more than the source
    # placement.
    #
    # Merging is deliberately opt-in and per-structure rather than derived from a
    # collinearity threshold, because "how collinear is too collinear" has no
    # montage-independent answer: a denser or more lateral array would separate
    # pairs this one cannot. The list belongs to a study's config, not to the
    # atlas.
    merge = list((config.get('roi') or {}).get('merge_bilateral') or [])
    if merge:
        merged_count = {}
        for label_id, roi_name in list(label_to_roi.items()):
            for base in merge:
                if roi_name in (f"{base}_L", f"{base}_R"):
                    label_to_roi[label_id] = base
                    merged_count[base] = merged_count.get(base, 0) + 1
        for base in merge:
            if base not in merged_count:
                print(f"    ⚠️  merge_bilateral: no {base}_L/{base}_R in this atlas")
            else:
                print(f"    Merged {base}_L + {base}_R -> {base}")

    # Get unique ROI names
    roi_labels = sorted(set(label_to_roi.values()))
    print(f"    Found {len(roi_labels)} unique ROIs")

    # Map each source to ROI(s)
    roi_source_mapping = {roi_name: [] for roi_name in roi_labels}

    if has_roi_assignments:
        # Direct mapping: use roi_assignments from ROI-based source space
        print(f"    Mapping sources using pre-assigned ROI labels")
        for source_idx, roi_id in enumerate(roi_assignments):
            roi_id_int = int(roi_id)
            if roi_id_int in label_to_roi:
                roi_name = label_to_roi[roi_id_int]
                roi_source_mapping[roi_name].append(source_idx)
    elif use_proximity:
        # Proximity-based mapping: sources can belong to multiple ROIs
        roi_source_mapping = map_sources_to_rois_proximity(
            source_coords_mm,
            label_data,
            affine,
            label_to_roi,
            proximity_radius_mm
        )
    else:
        # Nearest neighbor mapping: each source belongs to exactly one ROI
        roi_source_mapping = map_sources_to_rois_nearest(
            source_coords_mm,
            label_data,
            affine,
            label_to_roi
        )

    # Extract ROI time courses by averaging sources within each ROI
    # Do this for both magnitude and signed time series
    # ONLY include ROIs that have sources assigned - skip untested ROIs
    roi_stcs_magnitude = {}
    roi_stcs_signed = {}
    rois_with_sources = []
    rois_without_sources = []

    combine = resolve_combine_mode(config)
    if combine != 'mean':
        print(f"    Within-ROI combination: {combine}")

    for roi_name in roi_labels:
        source_indices = roi_source_mapping.get(roi_name, [])
        if len(source_indices) > 0:
            # Combine source activity within ROI. The magnitude variant is non-negative by
            # construction, so a sign flip is meaningless there and it always takes the mean.
            roi_stcs_magnitude[roi_name] = stc_magnitude.data[source_indices, :].mean(axis=0)
            roi_stcs_signed[roi_name] = combine_sources(
                stc_signed.data[source_indices, :], combine)
            rois_with_sources.append(roi_name)
        else:
            # Skip ROIs with no sources - don't include zeros for untested regions
            rois_without_sources.append(roi_name)

    # Update roi_labels to only include ROIs that were actually tested
    roi_labels = rois_with_sources

    if rois_without_sources:
        print(f"    Excluded {len(rois_without_sources)} ROIs with no sources: {rois_without_sources[:5]}{'...' if len(rois_without_sources) > 5 else ''}")

    # For backward compatibility
    roi_stcs = roi_stcs_magnitude

    # Each parcel's x/y/z component series (0.9.14, D6): band power is the sum of their powers.
    # Formed from the inverse operator, so nothing per source is kept; the mean is plain (head
    # frame), whatever roi_extraction.combine does to the signed series.
    roi_stcs_vector = None
    operator = previous_outputs.get('inverse_operator')
    if operator is not None and operator['n_comp'] == 3 and previous_outputs.get('epochs') is not None:
        roi_stcs_vector = roi_component_series(
            operator, previous_outputs['epochs'].get_data(),
            {r: roi_source_mapping[r] for r in rois_with_sources})
        print(f"    Component series (x/y/z per parcel) for band power: {len(roi_stcs_vector)} parcels")

    # Filter roi_source_mapping to only include tested ROIs
    roi_source_mapping_filtered = {roi: roi_source_mapping[roi] for roi in roi_labels if roi in roi_source_mapping}

    # Report statistics (only for tested ROIs)
    sources_per_roi = {roi: len(sources) for roi, sources in roi_source_mapping_filtered.items()}
    assigned_sources = sum(sources_per_roi.values())

    print(f"    Total sources assigned: {assigned_sources:,} / {n_sources:,}")
    print(f"    Tested ROIs: {len(roi_labels)}")
    print(f"    Sources per ROI: mean={np.mean(list(sources_per_roi.values())):.1f}, "
          f"median={np.median(list(sources_per_roi.values())):.0f}")

    # Report signed statistics
    signed_values = np.concatenate([v for v in roi_stcs_signed.values() if len(v) > 0])
    print(f"    Signed ROI time series - has negatives: {np.any(signed_values < 0)}")
    print(f"    Signed ROI time series - min: {signed_values.min():.2e}, max: {signed_values.max():.2e}")

    # The ROI series are the run's product, written whatever outputs.save_intermediate says;
    # before 0.9.4 it suppressed them too. Only the QC figures are intermediates.
    from ..utils.io_utils import save_pickle, get_data_dir, get_figures_dir, get_output_variants
    from ..utils.step_visualizations import visualize_step6_roi_extraction

    data_dir = get_data_dir(config)
    figures_dir = get_figures_dir(config)

    variants = get_output_variants(config)

    # Which parcels the output leaves out, as a record (the 2026-11-18 audit: they used to appear
    # only in the printed log, so a run's ROI channel set could not be explained from its files).
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / ROI_COVERAGE_FILE).write_text(json.dumps({
        'n_parcels': len(rois_with_sources) + len(rois_without_sources),
        'parcels_without_sources': list(rois_without_sources),
        'sources_per_parcel': {str(k): int(v) for k, v in sources_per_roi.items()},
    }, indent=2))

    if 'magnitude' in variants:
        save_pickle(roi_stcs_magnitude, data_dir / 'step6_roi_timeseries_magnitude.pkl')
        print(f"    Saved: {data_dir / 'step6_roi_timeseries_magnitude.pkl'}")
    if 'signed' in variants:
        save_pickle(roi_stcs_signed, data_dir / 'step6_roi_timeseries_signed.pkl')
        print(f"    Saved: {data_dir / 'step6_roi_timeseries_signed.pkl'}")
    if roi_stcs_vector is not None:
        save_pickle(roi_stcs_vector, data_dir / VECTOR_FILE)
        print(f"    Saved: {data_dir / VECTOR_FILE}")

    # Export to EEGLAB .set format (MNE-compatible)
    from ..utils.export_set import export_roi_to_set
    sfreq = stc.sfreq if hasattr(stc, 'sfreq') else previous_outputs.get('sfreq', 500.0)

    if stc.data.shape[1] == 1:
        # A single sample is a power map, not a time series (DICS). MNE
        # cannot read a one-sample .set as either raw or epochs, so write
        # a table instead and say so.
        print(f"    Source estimate has one sample (static power); writing "
              f"CSV rather than .set")
        for variant, rois in (('magnitude', roi_stcs_magnitude), ('signed', roi_stcs_signed)):
            if variant in variants:
                out = data_dir / f'roi_power_{variant}.csv'
                with open(out, 'w') as fh:
                    fh.write('roi,power\n')
                    for name in roi_labels:
                        fh.write(f'{name},{float(np.ravel(rois[name])[0]):.10g}\n')
                print(f"    Saved: {out}")
    else:
        if 'magnitude' in variants:
            export_roi_to_set(
                roi_stcs_magnitude,
                sfreq=sfreq,
                output_path=data_dir / 'roi_timeseries_magnitude.set',
                subject_id='source_localized_magnitude'
            )
        if 'signed' in variants:
            export_roi_to_set(
                roi_stcs_signed,
                sfreq=sfreq,
                output_path=data_dir / 'roi_timeseries_signed.set',
                subject_id='source_localized_signed'
            )

    if config['outputs'].get('save_intermediate', True):
        # ROI extraction QC visualizations
        import matplotlib.pyplot as plt

        if 'magnitude' in variants:
            fig = visualize_step6_roi_extraction(roi_stcs_magnitude, roi_labels, stc, roi_source_mapping_filtered,
                                                 figures_dir / 'step6_roi_extraction_magnitude.png',
                                                 title_suffix=' (Magnitude)')
            print(f"    Saved: {figures_dir / 'step6_roi_extraction_magnitude.png'}")
            plt.close(fig)

        if 'signed' in variants:
            fig = visualize_step6_roi_extraction(roi_stcs_signed, roi_labels, stc, roi_source_mapping_filtered,
                                                 figures_dir / 'step6_roi_extraction_signed.png',
                                                 title_suffix=' (Signed)')
            print(f"    Saved: {figures_dir / 'step6_roi_extraction_signed.png'}")
            plt.close(fig)

    return {
        'roi_stcs': roi_stcs_magnitude,  # Backward compatibility
        'roi_stcs_magnitude': roi_stcs_magnitude,
        'roi_stcs_signed': roi_stcs_signed,
        'roi_stcs_vector': roi_stcs_vector,
        'roi_labels': roi_labels,
        'roi_source_mapping': roi_source_mapping_filtered,  # Only includes tested ROIs
        'rois_without_sources': list(rois_without_sources),
    }


#: Each parcel's x/y/z component series, {parcel: (3, n_times)}; the Monte Carlo step writes the same file.
VECTOR_FILE = 'step6_roi_timeseries_vector.pkl'


def roi_component_series(operator, epochs_data, roi_source_mapping):
    """Each parcel's mean x, y and z component series, from the inverse operator.

    ``operator`` is the inverse step's ``inverse_operator`` ({'W', 'normalizer', 'n_comp': 3});
    ``epochs_data`` is (n_epochs, n_channels, n_times) in the operator's channel order;
    ``roi_source_mapping`` maps a parcel to its source indices (rows of the source estimate).
    Returns {parcel: float32 (3, n_epochs * n_times)}, epochs concatenated as the source
    estimate is. Equal, up to rounding, to the mean over the parcel's sources of each source's
    three components as :func:`inverse_solution.apply_inverse_to_epoch` forms them: the
    operator is linear, so the parcel's mean operator rows are applied once.
    """
    W = np.asarray(operator['W'], float)
    norm = operator.get('normalizer')
    if norm is not None:
        W = W / (np.asarray(norm, float)[:, None] + 1e-10)      # as apply_inverse_to_epoch
    n_ch = W.shape[1]
    W3 = W.reshape(-1, 3, n_ch)
    names = list(roi_source_mapping)
    R = np.concatenate([W3[np.asarray(roi_source_mapping[r], int)].mean(axis=0) for r in names])
    n_ep, _, n_t = epochs_data.shape
    out = np.empty((len(names) * 3, n_ep * n_t), dtype=np.float32)
    for e in range(n_ep):
        out[:, e * n_t:(e + 1) * n_t] = R @ epochs_data[e]
    return {r: out[3 * i:3 * i + 3] for i, r in enumerate(names)}


def map_sources_to_rois_nearest(source_coords_mm, label_data, affine, label_to_roi):
    """
    Map sources to ROIs using nearest labeled voxel assignment.

    Each source is assigned to exactly one ROI. First checks the voxel at the
    source coordinate; if that voxel is unlabeled (e.g., inter-parcel gap),
    finds the nearest labeled voxel using a KD-tree.
    """
    roi_source_mapping = {}

    # Convert source coordinates to voxel indices
    affine_inv = np.linalg.inv(affine)
    source_coords_homogeneous = np.column_stack([source_coords_mm, np.ones(len(source_coords_mm))])
    source_voxels = (affine_inv @ source_coords_homogeneous.T).T[:, :3]
    source_voxels = np.round(source_voxels).astype(int)

    # Clip to volume bounds
    for i in range(3):
        source_voxels[:, i] = np.clip(source_voxels[:, i], 0, label_data.shape[i] - 1)

    # Build KD-tree of labeled voxel coordinates for fallback lookup
    labeled_voxel_indices = np.argwhere(label_data > 0)
    labeled_voxel_coords = np.column_stack([
        labeled_voxel_indices, np.ones(len(labeled_voxel_indices))
    ])
    labeled_mm = (affine @ labeled_voxel_coords.T).T[:, :3]
    labeled_labels = label_data[
        labeled_voxel_indices[:, 0],
        labeled_voxel_indices[:, 1],
        labeled_voxel_indices[:, 2]
    ].astype(int)
    tree = cKDTree(labeled_mm)

    n_fallback = 0
    # Assign each source to ROI based on label at that voxel
    for source_idx in range(len(source_coords_mm)):
        voxel = source_voxels[source_idx]
        label_id = int(label_data[voxel[0], voxel[1], voxel[2]])

        # If unlabeled, find nearest labeled voxel
        if label_id not in label_to_roi:
            _, nearest_idx = tree.query(source_coords_mm[source_idx])
            label_id = int(labeled_labels[nearest_idx])
            n_fallback += 1

        if label_id in label_to_roi:
            roi_name = label_to_roi[label_id]
            if roi_name not in roi_source_mapping:
                roi_source_mapping[roi_name] = []
            roi_source_mapping[roi_name].append(source_idx)

    if n_fallback > 0:
        print(f"    Nearest-labeled fallback used for {n_fallback}/{len(source_coords_mm)} sources")

    return roi_source_mapping


def map_sources_to_rois_proximity(source_coords_mm, label_data, affine, label_to_roi, radius_mm):
    """
    Map sources to ROIs using proximity-based assignment.

    Sources are assigned to all ROIs within a specified radius.
    This allows sources near ROI boundaries to contribute to multiple ROIs.
    """
    roi_source_mapping = {}

    # Get all atlas voxels and their labels
    label_voxels = np.argwhere(label_data > 0)
    label_ids = label_data[label_voxels[:, 0], label_voxels[:, 1], label_voxels[:, 2]].astype(int)

    # Convert voxel coordinates to mm
    label_voxels_homogeneous = np.column_stack([label_voxels, np.ones(len(label_voxels))])
    label_coords_mm = (affine @ label_voxels_homogeneous.T).T[:, :3]

    # Build KD-tree for fast spatial queries
    tree = cKDTree(label_coords_mm)

    # For each source, find all atlas voxels within radius
    for source_idx, source_coord in enumerate(source_coords_mm):
        # Query tree for neighbors within radius
        indices = tree.query_ball_point(source_coord, r=radius_mm)

        # Get ROIs of nearby voxels
        nearby_rois = set()
        for idx in indices:
            label_id = label_ids[idx]
            if label_id in label_to_roi:
                nearby_rois.add(label_to_roi[label_id])

        # Assign source to all nearby ROIs
        for roi_name in nearby_rois:
            if roi_name not in roi_source_mapping:
                roi_source_mapping[roi_name] = []
            roi_source_mapping[roi_name].append(source_idx)

    return roi_source_mapping
