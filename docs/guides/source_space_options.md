# Source-space settings

Every key under `source_space:` that the pipeline reads, with the default a configuration gets when it leaves
the key out. The defaults are the code's (`source_space/*.py`, `steps/source_space.py`). Presets set some keys
explicitly; `source-localization list --presets` shows what each preset resolves to. A key not listed here is
refused (`config_schema.py`).

The source spaces are listed without a ranking: which one suits which question on this array has not been
measured.

## All source types

| Key | Default | What it does |
|---|---|---|
| `pipeline.source_type` | (required) | `roi_based`, `cartesian` (old name `volumetric`) or `shell` (old name `shell_based`). `surface` and `hybrid` are withdrawn |
| `source_space.source_sampling` | `fixed` | `fixed` or `monte_carlo`; see [Monte Carlo sampling](monte_carlo_sampling.md). `parcel_subspace` was withdrawn in 0.9.12 (near chance on free-orientation pools) and is refused |
| `source_space.max_electrode_distance_mm` | none | Drop sources farther than this from the nearest electrode. No preset sets it |
| `inputs.source_brain_mask` | the packaged `Atlas_3DRois_brain_srcmask.nii.gz` | The mask Cartesian and shell sources are placed in: the BEM's mask without its ~0.4 mm unlabelled rim. Relative to the package directory, or absolute; a named file that is missing raises |

## `roi_based`

Sources inside each atlas parcel. The one roi_based preset (`roi_based_ellipsoid`; `roi_based_sphere` was withdrawn in 0.9.12) uses the adaptive budget.

| Key | Default | What it does |
|---|---|---|
| `adaptive_sources` | `false` | Split `max_total_sources` across parcels by volume. When false, `sources_per_roi` is required |
| `max_total_sources` | 200 | The adaptive budget. Under `placement_rule: contained` it is split exactly |
| `sources_per_roi` | (required when not adaptive) | The same count in every parcel |
| `placement_strategy` | `pca` | `pca` (spread along the parcel's principal axes), `centroid` (one source at the centroid), `random`, `stratified` (k-means centres) |
| `placement_rule` | `contained` | `contained` (0.9.8): exact budget, and any source outside its own parcel's voxels is moved to the nearest one that is. `legacy` reproduces 0.9.7 |
| `enforce_lr_symmetry` | `true` | Place each left parcel's sources and mirror them to the right parcel about x = 0. Under `legacy`, `random` and `stratified` do not mirror |
| `seed` | 0 | Seed for `placement_strategy: random` |
| `include_categories` | none | Only parcels in these categories of the `categories` block of `inputs.roi_mapping` (cortical, subcortical, ...); not source-analytics' `roi_categories.yaml` |

## `cartesian` (section `volumetric` or `cartesian`)

A regular grid. Its phase is anchored to voxel 0 of the volume, a corner with no anatomical meaning.

| Key | Default | What it does |
|---|---|---|
| `spacing_mm` | 1.5 | Grid spacing; `auto` sets it from the brain volume (`inputs.brain_mask`) and `target_sources_per_channel`, clamped to 1.0-3.0 mm |
| `target_sources_per_channel` | 7 | For `auto`: 7 × 30 channels = 210 grid points before the source mask and the inset (the presets end with 141 on the ellipsoid, 80 on the sphere) |
| `max_sources_per_channel` | 15 | Prints a warning above this; does not cap |
| `use_brain_mask` | `true` | Keep only grid points inside `inputs.source_brain_mask` |
| `apply_bem_constraint` | `true` | Keep only grid points inside the head model, shrunk by `inset_factor` |
| `inset_factor` | 0.80 | Points must lie within this fraction of the head model's brain radius (sphere) or semi-axes (ellipsoid) |

**On a sphere the inset cuts away part of the brain.** The electrode-centred sphere (`sphere_cartesian`,
`bem.sphere.electrode_centered: true`) puts its top at the brain's top, and the grid keeps only points within 0.80 of
its radius from its centre, so the grid stops below the dorsal brain. Distance from each point of a 0.3 mm grid inside
the source-placement brain mask to the nearest source, median / 95th percentile in mm (allen32 tiers: 1 = dorsal
cortex, 2 = central subcortical, 3 = lateral/ventral):

| Source space | Sources | Highest source z (mm; brain 2.90) | Tier 1 | Tier 2 | Tier 3 | Whole brain, max |
|---|---|---|---|---|---|---|
| `sphere_cartesian` as shipped | 80 | 0.66 | 1.48 / 2.17 | 0.70 / 1.05 | 1.08 / 2.97 | 4.15 |
| `sphere_cartesian`, Monte Carlo pool | 29,235 | 1.70 | 0.79 / 1.53 | 0.14 / 0.30 | 0.28 / 2.32 | 3.33 |
| `sphere_cartesian`, brain-centred sphere | 139 | 2.05 | 0.73 / 1.14 | 0.69 / 0.97 | 0.81 / 2.11 | 3.62 |
| `sphere_cartesian`, `inset_factor: 1.0` | 143 | 2.05 | 0.74 / 1.14 | 0.69 / 0.97 | 0.79 / 1.54 | 2.33 |
| `ellipsoid_cartesian` as shipped | 141 | 2.05 | 0.77 / 1.30 | 0.69 / 0.97 | 0.76 / 1.43 | 2.55 |
| `ellipsoid_cartesian`, Monte Carlo pool | 48,294 | 2.70 | 0.14 / 0.32 | 0.10 / 0.17 | 0.14 / 0.73 | 1.93 |

So on `sphere_cartesian` the dorsal cortex parcels, the ones nearest the electrodes, are read from sources in deeper
tissue. What that does to their values has not been measured. The forward drops none of these sources (the grid is
cut before it), so `tests/test_preset_containment.py` cannot see the gap. `study qc` marks such runs in its
`source_coverage` column: `dorsal gap` (Cartesian grid or pool on the electrode-centred sphere), `lateral/ventral
gap` (on a brain-centred sphere), `no known gap` otherwise. `inset_factor: 1.0` closes the gap in coverage; whether
the forward keeps every source then, and what it does to accuracy, is not checked. Measured 2026-12-09 on 0.9.14
(`tests/test_source_space_options.py::test_sphere_cartesian_grid_stops_below_the_dorsal_brain` pins the cut).

## `shell` (section `shell` or `shell_based`)

Concentric shells shaped like the head model's inner surface.

| Key | Default | What it does |
|---|---|---|
| `n_shells` | 3 | Number of shells, when `shell_scales` is not given |
| `shell_scales` | 0.4 to 0.8, `n_shells` steps | Each shell's size as a fraction of the head model's brain layer |
| `min_points_per_shell` | 20 | With `scale_by_area`: a shell gets min + (max − min) × (scale / largest scale)² points |
| `max_points_per_shell` | 100 | The outermost shell's count; every shell's without `scale_by_area` |
| `scale_by_area` | `true` | Grow the count with each shell's area, by the rule above |
| `distribution` | `fibonacci` | `fibonacci` or `latlon` (latitude bands; exactly the requested count since the 2026-11-18 audit) |
| `filter_dorsal` | `false` | Keep only points above the centre |
| `filter_exterior` | `true` | Keep only points inside `inputs.source_brain_mask`. A failure raises (it used to print a warning and keep every point) |

## Pool sampling

`source_space.monte_carlo.*` is described in [Monte Carlo sampling](monte_carlo_sampling.md).
`source_space.parcel_subspace.*` belonged to parcel-subspace sampling, withdrawn in 0.9.12 (refused); the README's
"Parcel-Subspace Sampling" describes it for runs made before then.
