# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Package Overview

This is the **Mouse EEG Source Localization** package - a production-ready Python pipeline for solving the EEG inverse problem on mouse brain data. It estimates neural source activity from 30-channel scalp EEG recordings, and reports it over an atlas parcellation.

**The atlas is a choice, not a fixed property of the package.** Five parcellations
are registered (`antwerp`, `allen32` (alias `allen`), `allen26`, `allen64`, `coarse22`)
and the source geometry is identical across all of them — only the ROI label lookup changes. Antwerp is
the historical default; **`allen32` is the one to prefer for ROI-level work**.
See "Atlas Selection" below before assuming which atlas is in play.

## Development Commands

### Setup
```bash
cd source_localization
uv venv && source .venv/bin/activate
uv pip install -e .
```

### Run Pipeline
```bash
# Using the default preset (a default, not a ranking)
python -m source_localization.cli --preset roi_based_ellipsoid --atlas allen32 --eeg /path/to/data.set --output ./results
```

### Run Tests
```bash
# PSD sanity test (requires EEG file and prior pipeline run)
pytest tests/test_psd_sanity.py --eeg-file /path/to/file.set -v

# Direct execution
python tests/test_psd_sanity.py /path/to/file.set
```

**"Reproduces byte for byte" means on this machine, in the environment the reference was measured
in.** A sha256 of floating-point output moves with the dependency versions and with the BLAS kernel,
so with the CPU; CI resolves dependencies fresh and runs on other hardware, so there the same
references are checked to a tolerance instead, with the in-process form of the claim asserted
exactly. Each reference records what it was measured with. `tests/reference_values.py` holds the
mechanism and the tolerances with the drift they were taken from, and
`scripts/write_reference_values.py` regenerates the values (run it in the measured environment: it
says if a hash no longer reproduces there). CI's fresh resolution is deliberate — it is what caught
numpy 2.5 making `np.linalg.eig` always complex, which broke the pca ellipsoid and LCMV.

### Verify Installation
```bash
source-localization --help
python -c "import source_localization; print(source_localization.__version__)"
```

## Architecture

### Pipeline Flow (7 Core Steps)
```
Pipeline.run()
    ├── 1. electrode_registration  → MNE Info with channel positions
    ├── 2. eeg_data               → Load EEGLAB .set, reorder channels to the registration, create epochs
    ├── 3. bem_model              → Build head model (sphere or ellipsoid)
    ├── 4. source_space           → Create source grid (roi_based/cartesian/shell; surface withdrawn 0.9.10)
    ├── 5. forward_solution       → Compute leadfield matrix G; re-emit per-source arrays restricted to kept sources
    ├── 6. inverse_solution       → Apply MNE/dSPM/sLORETA/eLORETA (custom) or LCMV/DICS (stock MNE)
    └── 7. roi_extraction         → Map sources to ROIs, export .set files

Output: roi_timeseries_signed.set (MNE/EEGLAB compatible); roi_timeseries_magnitude.set too only when
outputs.output_variants is `both` or `magnitude`. Every preset sets `signed`.

Under `source_space.source_sampling: monte_carlo`, steps 6 and 7 are replaced by
one `monte_carlo_roi` step, which writes signed ROI output, plus magnitude (`.pkl`; the `.set` only
under `output_variants`) and the x/y/z vector series when the pool has free-orientation sources
(0.9.2). `source_sampling: parcel_subspace` (withdrawn in 0.9.12, refused) replaced them with one
`parcel_subspace_roi` step. See "Source sampling" below.

Optional post-processing (--spectral, --visualize flags; --visualize implies --spectral, and both work
under Monte Carlo / parcel-subspace sampling since 0.9.4, without the source snapshot):
    ├── spectral_analysis         → Compute band power (delta/theta/alpha/beta/low_gamma/high_gamma)
    └── visualization             → Generate plots and HTML report
```

### Key Module Organization
```
src/source_localization/
├── pipeline.py           # Main orchestrator (Pipeline class)
├── cli.py                # CLI entry point
├── config.py             # Configuration management
├── steps/                # Pipeline step implementations
│   ├── bem_model.py
│   ├── source_space.py
│   ├── forward_solution.py
│   ├── inverse_solution.py
│   └── ...
├── bem/                  # BEM model types
│   ├── sphere.py         # 3-layer sphere: numerical (default) or analytic
│   └── ellipsoid.py      # Numerical ellipsoid BEM
├── source_space/         # Source space types
│   ├── roi_based.py          # Sources per atlas ROI
│   ├── cartesian_based.py    # 3D grid sources
│   └── shell_based.py        # Concentric shells
└── config/presets/       # 7 YAML presets (the CLI globs this directory)
```

### Configuration System
- Presets in `src/source_localization/config/presets/*.yaml`
- Available presets (7): `roi_based_ellipsoid` (the default, not a ranking), `shell_ellipsoid`, `shell_ellipsoid_extended`, `shell_sphere`, `ellipsoid_cartesian`, `ellipsoid_cartesian_extended`, `sphere_cartesian`. `roi_based_sphere` was withdrawn in 0.9.12 (electrodes
  inside its brain-centred sphere's brain layer, D1; it dropped sources): `methods.WITHDRAWN_PRESET_REASONS`,
  refused by name, by `--preset`, and for any config pairing `bem_type: sphere` with `source_type: roi_based` (`methods.check_bem_source_pair` in `Config._validate`).
- `pipeline.bem_type` is checked in `Config._validate` (0.9.12): only `ellipsoid` / `sphere`; `tissue`
  (documented once, never built) gets its reason (`methods.WITHDRAWN_BEM_TYPES`).
- Override via CLI: `--snr 5.0 --method MNE --source-sampling monte_carlo --head-model scalp`
- **`source-localization list` prints all of it** — every preset and what it
  resolves to, the four method choices, and the atlases. Built from
  `config/presets/`, `methods.py` and `registry.yaml`; `tests/test_methods.py`
  asserts it against the dispatchers, so it cannot drift. `--presets`,
  `--methods`, `--atlases` narrow it.
- Or Python API: `Pipeline.from_preset('roi_based_ellipsoid', **{'inverse.snr': 5.0})`
- **Unknown keys are refused** (`config_schema.py`, audit 2026-11-18): every key a step reads is listed there;
  a new option needs its key added, or every config naming it raises. Keys no step reads that old presets
  carried (`UNREAD`) are accepted with a warning. The `validation:` block is passed through unchecked (only
  the validation runners read it; refusing it broke every validation config, caught 2026-11-19).
  `tests/test_config_schema.py`.
- `Config._validate` also requires `forward:` (with `eeg`, `meg`, `mindist`), checks `inverse.snr` / `lambda2` > 0
  and `spectral.primary_band`; `electrode:` may be absent. Defaults steps read with `.get()` are written into
  `config_resolved.yaml` only (`config.record_defaults`, applied to the written copy, never the live config: a
  filled-in default would clash with later overrides and change the BEM cache key). A new `.get()` default
  belongs in `_RECORDED_DEFAULTS` / `_BEM_DEFAULTS`.
- The validation runners (`validation/runner.py`, `batch_runner.py`) read the same inverse keys with the same
  defaults as `steps/inverse_solution.run` and call its beamformer functions (audit 2026-11-18); keep them in step.

### Atlas Selection

Atlases are declared in `src/source_localization/data/atlas/registry.yaml`, loaded
into `config.ATLAS_DEFINITIONS`, and applied by `Config.apply_atlas(name)`, which
overwrites the `inputs:` paths. **Most presets hardcode the Antwerp paths**, so an
atlas is only used if it is asked for explicitly. (The withdrawn anatomical-surface
presets carried Allen32.)

```bash
python -m source_localization.cli --preset shell_ellipsoid --atlas allen ...
```
```python
Pipeline.from_preset('shell_ellipsoid', atlas='allen32')   # API reaches all keys
```

| Registry key | Labels file | Parcels | Notes |
|---|---|---|---|
| `antwerp` | `Atlas_3DRoisLeftRight.Labels.nii` | 46 + background | Default. Named structures only |
| `allen` | `allen/allen_labels.nii.gz` | 32 + background | **Identical to `allen32`** — same files |
| `allen32` | `allen/allen_labels.nii.gz` | 32 + background | 16 per hemisphere, `1-16 = L`, `17-32 = R` |
| `allen26` | `allen/allen26_labels.nii.gz` | 26 + background | Allen32 with the 6 bilateral pairs the MEA30 montage cannot separate merged (\|cos\| ≥ 0.99); 10 separable pairs stay lateralized |
| `allen64` | `allen/allen_labels_allen64.nii.gz` | 64 + background | 32 per hemisphere |
| `coarse22` | `coarse_parcellation/coarse_22roi_atlas.nii` | 22 + background | Antwerp regrouping. **10×-inflated header** |

Each registry entry is `inputs:` (the file paths, copied into the pipeline
config) plus `meta:` (parcel count, coverage, tier scheme — descriptive only,
never copied). Read metadata with `Config.atlas_meta(name)`. `--atlas` choices
and help text are both generated from the registry, so **adding an atlas to
`registry.yaml` is the only step needed** to make it selectable.
`tests/test_atlas_registry.py` asserts the declared parcel counts and coverage
percentages against the shipped NIfTI files, so the registry cannot drift from
what it describes.

**Both CLIs share the registry.** `cli.py` and `validation/cli.py` used to have
disjoint atlas vocabularies overlapping on one name, with the validation side
hardcoding paths in `if/elif` chains. Names now resolve through
`config.resolve_atlas_name()`, and the validation CLI additionally accepts the
two legacy names its scripts pass:

| Legacy name | Canonical |
|---|---|
| `full` | `antwerp` |
| `coarse_22roi` | `coarse22` |

The validation CLI still **defaults to `full`** (i.e. Antwerp), and selecting
anything else suffixes the output directory with the atlas name.

### Label volumes have different affine conventions — always detect

`coarse_22roi_atlas.nii` is the one label volume with a **10×-inflated header**;
Antwerp's and both Allen files are already in true units. `roi_extraction.py`
used the raw affine, which is right for the latter and puts coarse22's labels at
**±49 mm while sources sit at ±5 mm**. Nothing raised — the nearest-labeled-voxel
fallback always finds *a* voxel — so all 215 shell sources silently collapsed
onto **2 of 22** ROIs. Fixed by routing through `get_true_affine()`, which
detects the convention and is a verified no-op for the true-unit files.

After the fix, ROIs receiving at least one of the 215 shell sources (the shell before v0.4.1):
`antwerp` 37/46, `allen32` 31/32, `allen64` 59/64, `coarse22` 22/22. Re-counted 2026-11-18 on
`shell_ellipsoid`'s current 187 sources: `antwerp` 35/46, `allen32` 31/32 and `allen26` 25/26 (Auditory_R
empty in both), `allen64` 56/64, `coarse22` 22/22 (reports/audit_2026-11-18/coverage/). Empty parcels are
left out of the output and listed in `data/step6_roi_coverage.json`.

**Any code reading a label volume must go through `utils/atlas.py`.** Do not use
`nii.affine` directly, and do not assume the file you were handed matches the one
you tested against.

**Coverage matters for anything that maps coordinates to ROIs.** Measured against
the 0.5 mm validation source grid (4251 positions inside the brain mask):

| | Antwerp | Allen32 |
|---|---|---|
| positions strictly inside a label | 31.4% | **69.3%** |
| within 0.5 mm of a label | 73.2% | **98.9%** |
| within 1.0 mm of a label | 90.0% | **100%** |
| worst-case nearest-label distance | 2.56 mm | **0.98 mm** |
| smallest parcel (grid positions) | **1** | **18** |

Antwerp leaves large unlabeled interior regions, so nearest-labeled-voxel
assignment (`steps/roi_extraction.py`) can move a source up to 2.6 mm to reach a
label, and ten of its parcels have ≤4 candidate positions. Allen32 is
grey-matter-tiling, so the same assignment is a sub-voxel nudge. Prefer Allen32
whenever the result is a per-ROI claim.

Allen32 also carries metadata the Antwerp mapping does not: a `tier` per parcel
(1 = dorsal cortex near the electrodes, 2 = central subcortical, 3 =
lateral/ventral far from them) and `category` (cortical, hippocampal, thalamic,
subcortical, hypothalamic, olfactory, cerebellum, brainstem). The tiers encode
how well EEG can reach each parcel and are the natural stratifier for
depth-dependent results.

**Hippocampus_Ant / Hippocampus_Post were swapped before 0.8.1** (allen32 IDs
7/23 vs 8/24, allen26 4/14 vs 5/15). The parcels were split on Y as if y grew
caudally; it grows rostrally (olfactory bulb y≈200, cerebellum y≈66). 0.8.1
swapped the names in the mappings and kept the IDs and voxels, so any output
written earlier names the opposite half. `test_hippocampus_ant_is_rostral_of_post`
pins it.

## Critical Implementation Details

### Atlas Voxel Size Scaling (CRITICAL)
Most atlas NIfTI files have voxel sizes 10× larger than reality, and need correcting:
```python
# Header: [2.03, 0.80, 2.0] mm → Actual: [0.203, 0.080, 0.2] mm
from source_localization.utils.atlas import get_true_affine
affine = get_true_affine(nifti_img)   # ALWAYS use this, never scale by hand
```

**The rule is file-specific, not universal.** Some bundled files are already
stored in true units, and correcting those scales them down a further 10× —
silently, because the affine stays well-formed and coordinates simply land
outside the volume:

| File | Header zooms | Needs 10× correction? |
|---|---|---|
| `Atlas_3DRois.nii` (+ `.pre_symm`, `.preregfix`) | 2.03, 0.80, 2.00 | **Yes** |
| `Atlas_3DRois_brain.nii.gz` (+ `.pre_symm`, `.preregfix`) | 2.03, 0.80, 2.00 | **Yes** |
| `Atlas_3DRoisLeftRight.Labels.ORIGINAL_SWAPPED.*` | 2.03, 0.80, 2.00 | **Yes** |
| `allen/allen_labels_v1_49roi.*` (superseded) | 2.03, 0.80, 2.00 | **Yes** |
| `coarse_parcellation/coarse_22roi_atlas.*` | 2.03, 0.80, 2.00 | **Yes** |
| `Atlas_3DRoisLeftRight.Labels.nii` (+ `.preregfix`) | 0.203, 0.080, 0.200 | **No — already true** |
| `allen/allen_labels.nii.gz` (+ `_allen64`, `.preregfix`) | 0.203, 0.080, 0.200 | **No — already true** |
| `allen/allen_annotation_in_antwerp.*` | 0.203, 0.080, 0.200 | **No — already true** |

**The filename suffix does not tell you the convention.** `.preregfix` appears on
both sides of this table — `Atlas_3DRois.preregfix.nii` is inflated while
`Atlas_3DRoisLeftRight.Labels.preregfix.nii` is not. Only the header zooms
decide. All current Allen label files are already in true units.

Both conventions describe the same geometry: `get_true_affine()` on the inflated
brain volume reproduces the Labels file's native affine to within 4e-5 mm.

`get_true_affine()` / `get_true_voxel_sizes()` **detect** which convention a file
uses (`header_is_inflated()`), so they are safe to call on any atlas file. This
is why `steps/roi_extraction.py` correctly uses the Labels file's affine as-is.

Two failure modes, both silent — always go through `utils/atlas.py`:
- Correcting an already-true file → coordinates 10× too small.
- Scaling only `affine[:3, :3]` and not the translation → origin 10× off, so the
  volume lands nowhere near the source coordinates.

### BEM Geometry
- **Mesh: 2562 vertices per surface by default since 0.9.12** (`bem.ellipsoid.n_vertices`, `bem.sphere.n_vertices`;
  642 / 2562 / 10242). Every earlier release hard-coded 642, which left leadfields 7-15% low at the median
  (section D, D2); 642 reproduces them byte for byte. `Config` writes the key into the live config, so it enters the
  BEM cache key (`geometry_signature`) and the run record. study qc's `bem_mesh_vertices` reads it; a record
  without it is `642 (pre-0.9.12)`.
- **The analytic sphere projects the electrodes onto its outer sphere since 0.9.12**
  (`bem.sphere.analytic_electrodes: projected`; `raw` = before). The numbers in the next item are for raw. Projected,
  brain-centred `shell_sphere` analytic/numerical(2562) is 1.017x (|cos| 0.9999); raw was 2.19x.
  Its Berg-Scherg fit is a scipy optimisation inside `mne.make_sphere_model`, so the analytic leadfield moves
  with the scipy version and the machine: 6.1e-4 relative between scipy 1.17.1 and 1.18.1 (measured
  2026-12-01). The numerical sphere and the ellipsoid do not depend on it.
- **`shell_sphere` is electrode-centred since 0.9.12**, so no remaining preset centres the sphere on the brain
  (`roi_based_sphere`, the other one, was withdrawn in 0.9.12).
- **The sphere is numerical by default** (`bem.sphere.numerical`, default true, and no preset sets it
  false): three tessellated shells solved like the ellipsoid. `numerical: false` gives MNE's analytic
  Berg-Scherg sphere. Since the 0.9.0 surface-order fix the two agree in scale: median analytic/numerical
  leadfield norm 1.11 on `sphere_surface` and `sphere_cartesian` (column |cos| 0.99). On a sphere centred
  on the brain rather than under the electrodes (`shell_sphere` before 0.9.12, the withdrawn `roi_based_sphere`),
  with raw electrode positions, they differ 2.4x; centred, 1.1x. Which is right there is not measured
  (reports/fix_0.9.5/, git-ignored). The "~35x" in older comments was the inner-first BEM fault.
- Ellipsoid BEM is numerical, fitted to the brain mask. Its localization error has not been re-measured
  since 0.9.0; older docs quoted ~1.5 mm.
- There is no `fit_to_electrodes` option; no version has read it.
- **No scalp: every ellipsoid preset since 0.9.15 (`bem.ellipsoid.layers: brain_skull`, 0.25 mm bone; option
  since 0.9.6).** Alex 2026-12-10, on physics (FORGE, Autifony, Sentinel arrays sit on the bone) and simulation;
  **the real-data test (Sentinel ASSR) was inconclusive by design and did not decide it** (misfit of the real
  size makes a head with scalp score like the real fields; reports/no_scalp_assr_2026-12/CRITERION.md). Every doc
  that mentions it must say so. `--head-model scalp` / `from_preset(..., head_model='scalp')` (`Config.apply_head_model`,
  keys in `methods.HEAD_MODEL_KEYS`) restores 0.9.14's head byte for byte (leadfields compared 2026-12-10); spheres
  refuse the flag. The code default without the key stays `brain_skull_scalp`, so old config files reproduce.
  Monte Carlo follows the presets (Alex), not separately tested. study qc column `bem_layers`. Takes `conductivities: [brain, bone]`,
  `n_layers: 2`, and `skull_thickness_mm` as all of the bone; `scalp_thickness_mm` is refused. Built as
  two half-thickness bone shells because MNE's solver takes one or three surfaces (identical to the pilot's
  hand-made [0.33, 0.0042, 0.0042] model). Cache file stays `ellipsoid_3layer.pkl`.
  `bem.solution.bone_surfaces` gives every bone shell; `locate.geometry`, `validation.head_ensemble` and
  `validation.head_models` scale all of them by `skull_factor` (they used to take `argmin(sigma)`, half
  the bone in a no-scalp head). Pilot Stage A2: array on bone, no-scalp truth, thalamic median error
  2.84 mm (head with scalp) vs 0.90 mm (no-scalp, 0.25 mm bone); reversed against heads with scalp. FORGE
  four-subject simulation (reports/no_scalp_2026-11): the matching head wins both ways (+6 to +18 top-1 points
  noise-free with no-scalp truths, -17 to -26 with scalp truths); bone thickness barely matters.
  `tests/test_no_scalp.py`.

### Inverse Methods
- `sLORETA`: Standardized low resolution (default in every preset; most robust to mouse-scale leadfields)
- `dSPM`: Noise-normalized
- `MNE`: Raw minimum norm
- `eLORETA`: Exact low resolution (custom, iterative). **Free orientation uses a 3x3 weight per source
  and no normaliser since 0.9.2** (`inverse.eloreta_weights: block`; `_eloreta_block`): every noise-free
  single source on the FORGE shell forward is placed exactly, against 0/500 (median 3.5 mm) for the old
  scalar weight + trace normaliser, kept as `legacy_scalar` (bit-identical). Fixed and loose unchanged.
  The validation runner's `apply_inverse_custom_eLORETA` follows it. `tests/test_eloreta_block.py`.
- `LCMV` / `DICS`: **experimental since 0.9.12, outside the 1.0.0 supported set** (`methods.EXPERIMENTAL_METHODS`;
  `Config._validate` warns; the like-for-like comparison is audit 17c). Stock MNE beamformers, **not covered by the mouse-scale regularization fix**, unvalidated (one smoke test each through `Pipeline.run`, single source, `test_step_runs.py`). LCMV is applied to `epochs.average()` (one evoked course, not a series per epoch). DICS yields one power value per source and is written as CSV. Section D (2026-11-18) ran both through the shipped step on single uncorrelated sources only, on epoch-averaged data, so not like-for-like with sLORETA
- Default SNR=1.0, λ²=1 (`config.INVERSE_SNR_DEFAULT`; 3.0 and 1/9 before the D4 decision of 2026-11-19, audit
  17a: +6 to +9 top-1 points at single-sample SNR 3, -0.7 to +1.1 noise-free). `inverse.snr: 3` reproduces
  earlier runs byte for byte. `validation.networks.nodes` keeps 3 as its fallback: it reads finished runs
  made when 3 was the default. `RobustnessTest(inverse_snr=3.0)` and `roi_certainty.sloreta_attributor(snr=3.0)`
  keep 3 too (Alex): their SNR is an argument of the analysis, not read from a run.
- **D6 (0.9.14): signed series along the leadfield, band power from summed component power.**
  `inverse.signed_orientation` defaults to `leadfield` (every epoch projected on each source's fixed dominant
  leadfield direction, signs aligned within each parcel; `config.SIGNED_ORIENTATION_DEFAULT`); `per_epoch_variance`
  (the max-variance component per epoch, the default before) reproduces earlier signed series. Free-orientation
  fixed-sampling runs write `step6_roi_timeseries_vector.pkl` (each parcel's mean x/y/z, formed from the operator
  the inverse step hands on as `inverse_operator`, in memory only; `roi_extraction.roi_component_series`). Band power
  is the sum of the three components' band powers in `--spectral` (`spectral.band_power_series: component_sum`;
  `magnitude` = before) and in `study analyze` (`--band-power-series`; `signed` = before), with the signed series
  for one-component parcels. Recorded in `step5_inverse_standardisation.json` (`signed_orientation`),
  `data/step7_band_power_series.json` and `analysis/bands.json`; study qc columns `signed_orientation`,
  `component_series`. source-analytics' `roi_psd` / `roi_aperiodic` still read the signed series: they must move
  to the component file. `tests/test_d6_band_power.py`; `docs/known-issues/SIGNED_ORIENTATION_BAND_POWER.md`.
- **Free orientation is standardised per source since 0.9.1** (`inverse.standardisation`, default
  `per_source`): sLORETA by each source's 3x3 resolution block (exact for a single noise-free
  source), dSPM by its pooled noise norm, MNE depth by the source's spectral norm. Earlier releases
  scaled x/y/z separately, which depends on the head model's axes; `legacy_per_component` reproduces
  that. Fixed orientation, loose, eLORETA and Monte Carlo are untouched by it. The form is written to
  `data/step5_inverse_standardisation.json`. `tests/test_inverse_standardisation.py` pins it.

**`methods.py` is the single source of truth** for the inverse methods, BEM
types, source spaces and sampling modes. `--method` offered three of the six the
pipeline accepts for several releases because the choices were written out by
hand; they now come from there, and `tests/test_methods.py` checks each name
against the dispatcher that has to accept it.

### Source sampling: one grid, or an average over many

`source_space.source_sampling` is `fixed` (default) or `monte_carlo`. Full treatment of Monte Carlo in
`docs/guides/monte_carlo_sampling.md`.

**`parcel_subspace` was withdrawn in 0.9.12** (`methods.WITHDRAWN_SAMPLING`, refused by `Config._validate` and
`Pipeline.run`, not offered by `--source-sampling`): on free-orientation pools it is near chance (6-9%, D9),
and with the surface gone every pool is free. Its code stays for finished runs and direct tests (tests lift
the withdrawal with `monkeypatch.setattr(methods, "WITHDRAWN_SAMPLING", {})`); `run_status` marks such runs
`source_space_status: withdrawn`. What it did: it builds the same dense pool but represents each parcel by the top `n_patterns`
left singular vectors of its pool leadfield and solves one inverse (`MNE` or `sLORETA`) over all of
them: deterministic, no draws or seed. ROI-only like Monte Carlo (no `stc`); Cartesian and shell
(`roi_based` is refused, as for Monte Carlo). A free
pool source (Cartesian, shell) is collapsed to its dominant leadfield direction first: parcel-subspace
has no three-direction mode (`monte_carlo.directions` does not reach it). Writes
signed (dominant pattern), magnitude (root-sum-square, provisional), `step6_roi_components.pkl` and
`parcel_subspace_operator.npz`. `source_space/parcel_subspace.py`, `steps/parcel_subspace_roi.py`,
`tests/test_parcel_subspace.py`; README "Parcel-Subspace Sampling".

A deployed source grid is **one arbitrary placement** of a continuous current
distribution, and its phase is not anatomical — the Cartesian grid is anchored to
voxel 0 of the volume array, a bounding-box corner. Sweeping that offset across
one cell moves coverage between 29 and 32 parcels. `monte_carlo` integrates over
placement instead: draw K sparse configurations from a dense pool and average the
ROI operators they induce.

```yaml
source_space:
  source_sampling: monte_carlo
  monte_carlo:
    n_sources: 160        # per draw
    n_draws: 100          # K; converged by 100
    seed: 20260821
    pool_spacing_mm: 0.20 # cartesian pool density
    pool_n_shells: 24     # shell pool density
    pool_points_per_shell: 1200
    align_draws: false    # sign-align each parcel's draws before averaging
    directions: three     # free sources: three (0.9.2) or dominant (legacy)
```

It is nearly free: the parcel series is linear in the sensor data, so averaging K
time series equals averaging K operators and applying once. Nothing per-draw is
materialised, and the operator depends only on (montage, BEM, source pool) — not
the recording — so it is computed once and reused.

Consequences that matter downstream:

- **ROI-only by construction.** `monte_carlo_roi` replaces both
  `inverse_solution` and `roi_extraction`. No single grid is solved, so there is
  no `step5_stc_*.pkl` and no vertex set; combining it with
  `skip_roi_extraction` raises. Each source-space module builds itself *dense*
  under this flag — the source space is the pool, and deployed density is a
  property of the draw.
- **`roi_based` is excluded.** Its sources are placed inside each parcel by
  volume (PCA-spread), which is the method; there is no dense pool to draw from. It stays
  the conventional comparator.
- **Outputs:** `roi_timeseries_signed.set`, `step6_roi_timeseries_signed.pkl`
  (plus magnitude and `step6_roi_timeseries_vector.pkl` when the pool has free sources, 0.9.2),
  `data/step6_mc_directions.json`, and `data/monte_carlo_report.json` — per parcel, the SNR `gain` over a single
  draw, `coverage` (fraction of draws that sampled it), and `collinear_with`.
- **Draws can cancel, and alignment is opt-in.** Each draw's parcel row carries
  its sources' normal sign, and a small parcel gets one or two sources per draw, so
  summed draws cancel. On the allen26 surface at 48 per draw, Auditory_L/R rows kept
  0.28 / 0.30 of a single draw's norm and simulated auditory sources won their own
  parcel 0.19 / 0.27 of the time; `align_draws: true` raised that to 0.44 / 0.57,
  at a cost to Retrosplenial and Motor. Off by default, so existing runs reproduce
  byte for byte. `draw_coherence` in the report measures the cancellation either
  way (1.0 = every draw agrees). The `combine` flip modes do not fix this: they
  align sources within one draw, not draws with each other.
- **Free sources keep three directions (0.9.2, `monte_carlo.directions: three`).** Before,
  every free pool source (shell, Cartesian, icosphere surface) was
  collapsed to its dominant leadfield direction. Now each draw solves its three columns with
  the 3x3 sLORETA block and a parcel is a 3 x n_ch block (vector mean in the head frame).
  Re-measured top-1 parcel 43% vs 9% noise-free, 21-26% vs 7-8% at SNR 3. Writes
  `step6_roi_timeseries_vector.pkl` (x/y/z), magnitude (norm per sample) and signed (along the
  parcel's dominant **leadfield** direction — not the operator's top singular vector, which
  is near-orthogonal to it and keeps 25% of a source's energy vs 42%). Normal-fixed sources
  are unchanged. Recorded in `data/step6_mc_directions.json`, read by `run_status` as `mc_directions`.
  `dominant` reproduces earlier runs byte for byte. `combine`/`align_draws` act on
  one-direction parcels only. Guide: `docs/guides/monte_carlo_sampling.md`.
- **Magnitude readout: mean of members' norms (0.9.13; Alex 2026-11-20, Esprit cc57/fe8a).**
  `source_space.monte_carlo.readout: mean_of_norms` (default) reads a three-direction parcel's
  magnitude as the mean over draws of the mean of each drawn member's own |W_m y|; `vector_mean`
  (0.9.2-0.9.12, byte for byte) is the norm of the averaged 3-vector, which cancels in spread-out
  parcels and so read cortex and cerebellum low (reports/no_scalp_2026-11/diag/README.md 2, 4, 4b, 4c).
  Changes every three-direction MC magnitude series; signed and vector series unchanged. **Benefit
  measured at inverse.snr 1** (subjects 801/829/962, both pools and heads: matches or beats shipped in 46/48 cells; R = 100
  noise repetitions, not MC draws: with scalp +3.2 to +4.9, no scalp +12.3 to +17.4); at inverse.snr 3
  only +0.3 to +1.5. Trades deep parcels for cortex (shell thalamus 66-70 -> 53-57%). **Its noise
  floor is cortical** (83-86% cortical wins on noise alone vs 40-72% shipped): matters for
  resting-state magnitude compared between parcels. One-direction runs have no separate magnitude
  (signed returned as magnitude, no file), whatever `readout` says. Recorded as `magnitude_readout`
  in `step6_mc_directions.json`; `run_status` column `mc_readout` (`vector_mean (pre-readout)` for
  older three-direction runs, `unknown` for an unrecognised record); the study recipe compares the
  effective readout. source-analytics and qc `roi_amp_*` read the magnitude pkl without checking it.
  ~35-45 s more per FORGE recording. **Within-parcel dB group differences: same as `vector_mean`** (g at
  most 0.05 lower with scalp, within 0.10 either way without; reports/readout_groupdiff_2026-11-20, git-ignored).
  That test also found, for every readout and both heads, that a difference in one parcel makes most others
  significant (target largest in 1-40%), and that the signed series loses up to half the effect for coherent
  sources (D6). All readout numbers are on the 642 mesh. Optional `debiased_power: {enabled, baseline: [tmin, tmax<=0]}`,
  evoked only: member power minus tr(W_m C W_m'), C from the baseline, averaged over epochs ->
  `step6_roi_power_debiased.pkl` (a power, not a time series; refused for continuous data, but an
  epoched resting-state file with tmin < 0 cannot be detected; measured only with an exact C).
  `tests/test_mc_readout.py`.
- **Two flags must reach whoever reads the numbers.** A parcel near-collinear
  with another has no meaningful *individual* value: the inverse splits their
  shared signal arbitrarily and the split moves with the draw. A parcel with
  `coverage < 0.5` has its amplitude scaled down, so a low value there means
  "rarely sampled", not "quiet source". source-analytics reads both out of the
  report and logs them before producing tables.

### roi_based placement rule (0.9.8)

`source_space.roi_based.placement_rule`: `contained` (default) or `legacy` (0.9.7, byte for byte;
`stratified` k-means differs at 1e-15 between any two runs). `contained` splits the adaptive budget
exactly (the presets get 200, not 206 Antwerp / 204 allen32) and moves any source whose voxel is not its
own parcel's to the nearest one that is, mirrored pairs together. pca had put 1/206 (Antwerp), 19/204
(allen32), 23/201 (allen26) sources in another parcel's voxel. Changes every roi_based run, MS1 included;
reproduce finished runs with `legacy`. `Config` writes the key, so `config_resolved.yaml` records it.

### Surface source spaces: withdrawn in 0.9.10

`source_type: surface` (anatomical mid-ribbon and icosphere), the presets `ellipsoid_surface`,
`ellipsoid_surface_anatomical`, `sphere_surface`, and `inverse.orientation: fixed` / `loose` are refused
(`methods.WITHDRAWN_SOURCE_SPACES`, `WITHDRAWN_ORIENTATIONS`, `WITHDRAWN_PRESETS`; checked in
`Config._validate`, `preset_for`, `from_preset` and the source-space step). Alex decided it 2026-11-18. A
surface has no deep parcels, and deep/cortical scalp patterns are look-alikes on this array, so it reported
56-76% of thalamic, subcortical, hypothalamic and hippocampal truths as cortical at every noise level (section
D, D13). **It does not mean volumetric spaces separate cortex from deep**: at single-sample SNR 3 they send
44-51% of deep truths to cortex. `docs/known-issues/SURFACE_WITHDRAWN.md` (+ .docx) answers "why no surface
method". **The surface code was deleted in 0.9.14** (Alex 2026-12-08: MS2 and everything else will not use it;
"archive" = git history, last at ed1f61e on main; reproduce surface runs on 0.9.9 bb7e3aa). run_status keeps its
surface/fixed reading so finished runs' QC is right; the inverse operator keeps fixed/loose for direct callers
(`tests/test_orientation_constraint.py`, on a discrete source space with normals). study qc marks surface runs
`withdrawn`. The **field locator's** surface positions are not withdrawn: `LocationSpace(labelling_kind="surface")`
needs `assume_cortical_source=True` (Alex 2026-11-18), because the surface map puts every deep truth in cortex with
confidence and cannot tell (reports/locator_surface_2026-11-18). The volumetric map stays calibrated for all truths. Reproduce a finished surface run on 0.9.9 (bb7e3aa). loose was faulty too (D-loose) and is not
being fixed.

### Hybrid source space: withdrawn in 0.9.3

`source_type: hybrid` (anatomical surface + Cartesian grid over the deep categories, pool sampling
only: Monte Carlo or parcel-subspace) was never published and is withdrawn. `methods.WITHDRAWN_SOURCE_SPACES` holds the reason;
`Config._validate`, `Config.preset_for` and the source-space step refuse it, and the
`ellipsoid_hybrid` preset is gone. `source_space/hybrid.py` keeps only `pool_columns`, which
`validation/networks/nodes.py` uses to read finished hybrid runs (the Phase 9 references are hybrid).
`realizations.build_roi_operator(strata=...)` is generic and stays, with no pipeline caller.

Why (reports/fix_0.9.3/README.md, git-ignored): on the dorsal MEA30 array deep sources arrive at
0.65-0.95x cortical strength, and every deep scalp pattern has a cortical look-alike (median |cos|
0.993-0.996 to one surface source), and the reverse (0.996). So the data cannot split cortex from
deep, and the model's structure did: every cortical, cerebellar and olfactory truth came out largest
in a deep parcel, even with truths along the surface normals. Per-parcel rescaling (noise, resolution,
crosstalk) lowers top-1 everywhere, the Cartesian included: **it was not a scale problem.** Do not
recommend any source space for deep generators until the 0.9.x source-space comparison is measured.

### Channel order and dropped sources (both used to be silent)
- `steps/eeg_data.py` reorders the recording's channels to the electrode registration and refuses a file missing a registered electrode. The eeg-preprocess output stores channels as E23, E22, E30, ...; before 0.5.1 that order was multiplied straight into a leadfield ordered E1..E30. `steps/inverse_solution.py` re-checks the names against `fwd['sol']['row_names']`.
- **Interpolated channels are dropped by default (0.9.2, `forward.interpolated_channels: drop`).** eeg-preprocess restores removed channels by spherical-spline interpolation. A restored channel carries no information of its own but still got its own leadfield row. `utils/interpolated_channels.py` drops a channel only when the record and the data agree: it is in `EEG.chaninfo.removedchans`, is back in `chanlocs`, *and* is an affine combination of the unlisted channels (relative residual < 1e-3; FORGE ~1e-7 against > 0.14 for real channels). The fit is affine, not plain least squares, because under an average reference every channel is minus the sum of the others. The channels are removed from the data before the average reference and from the forward's rows before the leadfield is referenced. `info` keeps all 30 electrodes, because the head model and source space are fitted to the whole array. Recorded in `data/step2_interpolated_channels.json` and in study qc's `recordings.csv`. `keep` (`--interpolated-channels keep`) reproduces earlier runs byte for byte. FORGE: 26/61 recordings, E3/E29 most often, unevenly by group (KO_HD_ICV 0/8, KO_VEH 12/18).
- `mne.make_forward_solution` drops sources outside the inner skull without warning. `steps/forward_solution.py` maps the surviving `vertno` back to source-space rows and re-emits `source_coords_mm`, `n_sources`, `roi_assignments`, `kept_source_indices`; downstream steps raise on a length mismatch instead of front-slicing. `tests/test_preset_containment.py` (slow) asserts zero drops per preset and atlas; it has no expected failures since `roi_based_sphere` (the only one) was withdrawn in 0.9.12.

## Validation

The package includes dipole simulation validation. There is no
`validate_pipeline()`; the entry points are `run_validation` (several configs)
and `ValidationRunner` (one config, more control):
```python
from source_localization.validation import ValidationRunner
runner = ValidationRunner(config_path='configs/ellipsoid_shell_sLORETA.yaml',
                          output_dir='results/ellipsoid_shell_sLORETA')
runner.setup()
metrics = runner.run(snr_levels=[10], n_trials=25)   # localization error, ROI accuracy, depth strata
```
Default runs use the same forward for simulation and inversion (inverse crime)
with white noise, so reported numbers are best-case.

## Python API Usage

```python
from source_localization import Pipeline

# From preset
pipeline = Pipeline.from_preset('roi_based_ellipsoid')
results = pipeline.run(eeg_file='data.set', output_dir='./results')

# Access outputs
stc = results['inverse_solution']['stc']  # Source time courses
roi_stcs = results['roi_extraction']['roi_stcs_signed']  # Signed ROI time series

# Optional: run spectral analysis
pipeline.run_spectral_analysis()
roi_power = pipeline.step_outputs['spectral_analysis']['roi_band_power']['gamma']
```

## Data Files

Bundled with package in `src/source_localization/data/`.

**Do not confuse the template with the labels.** `Atlas_3DRois.nii` is the MRI
*intensity* template — it holds ~808,000 distinct grey values, not ROI IDs.
Every parcellation is a separate integer label volume. All files below share one
voxel grid (64 × 256 × 50) and one coordinate space, so they are interchangeable
as label sources.

| File | Role | Contents |
|---|---|---|
| `atlas/Atlas_3DRois.nii` | `brain_volume` | **Intensity template.** Continuous MRI values. **Not labels** |
| `atlas/Atlas_3DRois_brain.nii.gz` | `brain_mask` | Skull-stripped binary mask, 563.7 mm³. Defines the source volume |
| `atlas/Atlas_3DRoisLeftRight.Labels.nii` | `brain_labels` (antwerp) | Integer IDs 0–46; 46 named structures + background |
| `atlas/roi_mapping.json` | `roi_mapping` (antwerp) | Names, abbreviations, colors, categories for the above |
| `atlas/allen/allen_labels.nii.gz` | `brain_labels` (allen/allen32) | Integer IDs 0–32; 16 parcels per hemisphere |
| `atlas/allen/roi_mapping.json` | `roi_mapping` (allen/allen32) | Names, `tier`, `category`, `hemisphere`, source Allen structure IDs |
| `atlas/allen/allen_labels_allen64.nii.gz` | `brain_labels` (allen64) | Integer IDs 0–64; 32 parcels per hemisphere |
| `atlas/registry.yaml` | — | Maps atlas name → the file set above |
| `electrodes/mouse_array_coords.csv` | — | 30-channel NeuroNexus array positions (E1–E30, plus a Bregma fiducial) |

Also present but **not registered, do not use as label sources**:
`allen/allen_labels_v1_49roi.*` (superseded by allen32/allen64),
`allen/allen_annotation_in_antwerp.*` (raw warped Allen CCFv3 annotation, 553
distinct structures, before parcel grouping — note `allen/METHODS.md` says "661
Allen structures preserved", which does not match the shipped file),
`coarse_parcellation/coarse_22roi_atlas.*`
(a separate 22-ROI Antwerp regrouping), and every `.pre_symm` / `.preregfix` /
`.ORIGINAL_SWAPPED` variant (earlier registration states, kept for provenance).

`atlas/allen/METHODS.md` documents the ANTs registration of Allen CCFv3 into
Antwerp space and how the parcels were built.

## Output Structure

Each pipeline run creates:
```
output_dir/
├── data/
│   ├── roi_timeseries_signed.set     # MNE/EEGLAB compatible (signed, for connectivity)
│   ├── step6_roi_timeseries_vector.pkl # x/y/z per parcel, free orientation (band power sums them; 0.9.14)
│   ├── roi_timeseries_magnitude.set  # only if outputs.output_variants includes magnitude (no preset does)
│   ├── step6_roi_timeseries_*.pkl    # the ROI series; written whatever save_intermediate says
│   ├── step5_source_summary.json     # source amplitude summary; study qc reads it (0.9.9)
│   ├── step6_roi_coverage.json       # parcels with and without sources (fixed sampling; audit 2026-11-18)
│   └── step[1-4]_*.pkl               # intermediates (outputs.save_intermediate)
├── figures/              # PNG visualizations per step
├── bem_cache/            # Cached BEM models for reuse
└── pipeline_report.html  # Interactive summary report
```

**Primary outputs** are the `.set` files - load in MNE or EEGLAB for downstream analysis.

**The per-source series is not written by default (0.9.9).** `step5_stc_*.pkl` and
`source_timeseries_*.set` were ~80% of a run's disk (1.09 TB on the E drive). Only the `source-analytics-vertex`
plugin (all eight vertex analyses) and source-analytics' fallback for runs without step6 files read them; the 0.9.9
note first said nothing did. `outputs.save_source_series: true` / `--save-source-series` writes them;
`skip_roi_extraction` forces it. Suggest it when someone needs to see what the inverse did per source.

`data/config_resolved.yaml` is the machine-readable record of the run. Its
`config:` block keeps `inputs:` as package-relative paths. On an editable
install those paths point into the live working tree, so their content depends
on the checked-out commit. Since 0.9.2 the record also carries `input_files:`
(absolute path, bytes and sha256 for each input; the EEG file is recorded by
path only) and `source_tree:` (the commit, and whether tracked files had
uncommitted changes). Downstream readers such as source-analytics loading
`roi_categories` should read the files the run itself read, or refuse when the
hashes don't match, never the live tree. `tests/test_input_file_provenance.py`.

### Study-level summary (results specification)

`study qc` (`study/qc.py: run_qc`) also writes the study's localization as a
`role: diagnostic` analysis in `qc/` when the optional `results` extra
(Lumière, Python 3.10+) is installed: `analysis.json`, `recordings.csv`,
`parcel_coverage.csv` (Monte Carlo only) and `provenance.json`
(`study/results_spec.py`). It must never fail the QC; a new column needs a
description there. The collinearity (0.99) and coverage (0.5) thresholds mirror
`source_space/realizations.py`. QC plots skip metrics a run does not produce
(every `stc_*` is None under Monte Carlo sampling), which used to crash them.

`study qc` also decides, per recording, whether the run carries the two silent faults
(`study/run_status.py`; columns `head_model_status`, `inverse_status` and what each was decided from),
and lists faulty or uncheckable subjects in the QC warnings. **The version cannot decide either**:
the head model goes by the forward's solver tag, and without one by head-model type (analytic sphere
correct; ellipsoid or numerical sphere faulty); the inverse by `step5_inverse_standardisation.json`,
and without it by configuration (free-orientation sLORETA/dSPM/MNE/eLORETA faulty; fixed, loose, Monte
Carlo and beamformers not affected). Free-orientation eLORETA is judged by the record's `eloreta_weights`:
`block` is correct; `legacy_scalar` and 0.9.1 records without the key are faulty (0.9.2).
`source_space_status` (0.9.3) marks runs on a withdrawn source space (the hybrid) as `withdrawn`, from
the configuration or else the Monte Carlo report's `hybrid_draw`; qc lists those subjects too. Since 0.9.12 it
also marks `source_sampling: parcel_subspace` runs `withdrawn`, and a `placement` column says how a roi_based run
placed its sources: an explicit `placement_rule` decides; without one, `source_localization_version` < 0.9.8 is
`legacy` and >= 0.9.8 `contained` (some 0.9.8-0.9.11 records omit the key; the recorded defaults now include it);
neither is `unknown`; `n/a` for other spaces. Information, not a fault: audit 15 measures it. `bem_layers` (0.9.15) says
whether an ellipsoid run had a scalp (`brain_skull_scalp (not recorded)` for records before 0.9.11; `n/a` for spheres);
the study recipe reads an unrecorded one as `brain_skull_scalp`. A `source_coverage`
column (0.9.15) marks Cartesian runs on a sphere: `dorsal gap` on the electrode-centred sphere
(`sphere_cartesian`: the 0.80 inset stops the grid at z 0.66 mm, brain 2.9; dorsal cortex a median 1.48 mm from a
source against 0.77 on `ellipsoid_cartesian`; Monte Carlo pool 0.79 against 0.14), `lateral/ventral gap` on a
brain-centred one, decided from the configuration; QC lists those subjects. Information: the effect on values is not
measured. The containment test cannot see it (cut before the forward). Table in `docs/guides/source_space_options.md`. Parcel-subspace runs
are recognised from the configuration or `parcel_subspace_operator.npz`, with their own QC advice.
`study analyze` records each subject's band limits in `analysis/bands.json` and recomputes files made with
other limits; band file names use `band_file_stem` ("Low Gamma" -> `low_gamma`).
source-analytics should use the same module.

**Study files are shared with source-analytics.** `study analyze` uses the file's `bands:` since 0.9.12 (they were
parsed and ignored); `--bands` selects among them. `paths.analytics` / `paths.results` are source-analytics keys.
`StudyConfig.to_yaml` writes `bands:` and no longer `analysis:` / `output:`; reading those warns (an older file's
`analysis.frequency_bands` still serves as its bands). `study init` / `StudyConfig.from_folder` write
`atlas: allen32` (`--atlas`); a study file without an atlas still runs on the preset's Antwerp paths.

## Troubleshooting

- **"Intensity projection puts N electrode(s) more than X mm above the brain mask"**: the intensity
  threshold did not find the skull. Use `electrode.projection_method: brain_mask` with `skull_offset_mm`,
  or `none` with measured positions (`utils/electrode_registration.py`).
- **"MNE's Berg-Scherg fit for this sphere failed"**: analytic sphere only; use the numerical sphere or
  change the radii slightly.
- **"BEM CONTAINMENT: N sources fall outside the inner skull"**: the conductor is smaller than the source
  space; use an "extended" preset.
- **ImportError**: Activate venv and reinstall with `uv pip install -e .`
