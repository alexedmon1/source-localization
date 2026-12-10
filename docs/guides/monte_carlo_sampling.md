# Monte Carlo source sampling

A source space is a discrete approximation of a continuous current distribution,
and the grid you deploy is one arbitrary placement of it. Monte Carlo sampling
integrates over placement instead of picking one: it draws *K* sparse source
configurations from a dense pool and averages the ROI operators they induce.

**Off by default.** `source_sampling: fixed` is the shipped behaviour and this
page explains both what the alternative does and — importantly — what it was
measured to be good for, which is narrower than it first appears.

**Surface pools were withdrawn in 0.9.10** with the surface source spaces
([Surface source spaces withdrawn](../known-issues/SURFACE_WITHDRAWN.md)). Monte Carlo now
draws from Cartesian and shell pools. The surface measurements below are kept as the record
of what was measured; they describe finished runs, not something a new run can do.

## Why placement is arbitrary

The Cartesian grid is built as `np.arange(0, shape[i], spacing_voxels[i])`. Its
phase is anchored to voxel 0 of the volume array — the corner of a bounding box,
with no anatomical meaning. Change the array padding and every source moves.

That matters because which small parcels get sampled depends on it. Sweeping the
offset across a single grid cell on the MEA30 montage:

| | |
|---|---|
| parcels covered, per offset | **29–32** |
| `Auditory_L` sampled | 9 of 10 offsets |
| `Auditory_R` sampled | 9 of 10 offsets — **not the same nine** |
| union over offsets | all 32 |

So a parcel missing from a Cartesian run can be a coin flip that the code always
flips the same way.

## Configuration

```yaml
source_space:
  source_sampling: monte_carlo     # default: fixed
  monte_carlo:
    n_sources: 160                 # sources per draw
    n_draws: 100                   # K
    seed: 20260821
    pool_spacing_mm: 0.20          # cartesian pool density
    pool_n_shells: 24              # shell pool density
    pool_points_per_shell: 1200
    align_draws: false             # sign-align each parcel's draws before averaging
    directions: three              # free sources: three (0.9.2) or dominant (before 0.9.2)
```

**Head model.** Monte Carlo runs use the head model of the preset they are run on, so since 0.9.15
the ellipsoid presets give them brain and bone with no scalp, as for fixed sampling (README,
"Head-model layers"); `--head-model scalp` gives the earlier head. The readout measurements below
were made on both heads, but the no-scalp default itself was decided for fixed sampling (Alex,
2026-12-10) and was not tested separately for Monte Carlo. The real-data test (Sentinel ASSR) was
inconclusive for either.

### Free sources keep three directions: `directions` (0.9.2)

A free-orientation pool (shell, Cartesian, an icosphere surface) used to be collapsed to one column per source, its dominant leadfield direction,
so a dipole at any other orientation was read only through its projection on it. From
0.9.2 each draw solves all three columns of every free source, standardises each by its
3x3 sLORETA resolution block (the fixed-grid form since 0.9.1), and a parcel becomes a
3 x n_channels block: the mean of its members' blocks in the head's x/y/z frame. Sources
fixed along a normal (the anatomical surface) keep their one
column, so a surface-only run is unchanged.

Re-measured on four FORGE subjects with head-model error drawn from the package prior and
the recordings' own noise (staging `validation-tests/mc_directions_2026-11/REPORT.md`,
2026-11-17; chance 3.8%):

| top-1 correct parcel | dominant (before) | three |
|---|---|---|
| no noise | 9% | **43%** |
| SNR 3 | 7-8% | **21-26%** |
| SNR 1 | ~chance | ~chance |

One template head, single-sample snapshots at evoked-style SNR: comparative, not a
resting-state accuracy claim.

What a three-direction parcel writes:

- `step6_roi_timeseries_vector.pkl`: the parcel's x/y/z series, `(3, n_samples)`: the vector
  mean over draws and members. Its members' differently oriented estimates partly cancel in
  spread-out parcels (cortex, cerebellum), so band power from it (summing the three
  components' spectra) inherits that cancellation; a band power from each member's own power
  is not implemented yet (`reports/no_scalp_2026-11/diag/README.md`, sections 2 and 4).
- **magnitude** (`roi_timeseries_magnitude.set`, `step6_roi_timeseries_magnitude.pkl`):
  `source_space.monte_carlo.readout`. `mean_of_norms` (default from
  0.9.13): per sample, the mean over draws of the mean over the parcel's drawn members of
  each member's own norm |W_m y|. `vector_mean` (0.9.2 to 0.9.12, byte for byte): the norm of
  the 3-vector above, which cancels. Divided by the number of draws either way, so a parcel
  sampled in few draws is scaled down by its coverage. Nonlinear, so each draw is applied to
  the data (in chunks of 1,000 samples) instead of the averaged operator: about 35-45 s more
  per recording than `vector_mean` (FORGE, 420,000 samples, 100 draws, 2 BLAS threads, the CPU
  shared with two other jobs: 38 s vs 4 s shell, 61 s vs 16 s Cartesian).
  What it buys (diag README sections 4b, 4c; single dipoles, SNR 3 per sample; R = the number of
  recorded-noise repetitions a truth's readout is averaged over, not Monte Carlo draws): at
  inverse.snr 1 it matches or beats `vector_mean` in 46 of 48 subject x pool x head x R cells,
  at R = 100 by +3.2 to +4.9 top-1 points on the head with scalp and +12.3 to +17.4 without one;
  at inverse.snr 3 by only +0.3 to +1.5 on the head with scalp. It trades deep parcels for cortex
  (inverse.snr 1, head with scalp, R = 100: cortex 34-36 -> 46-49%, cerebellum up; shell thalamus
  66-70 -> 53-57%, hypothalamic and brainstem down; Cartesian brainstem down, thalamus up
  slightly). **Its noise floor is more cortical**: on noise alone it names a cortical parcel
  83-86% of the time (`vector_mean` 40-72%; cortical parcels are 43.8% of allen32), so where a
  parcel's magnitude is mostly noise, as in resting-state magnitude compared between parcels,
  it leans further toward cortex.
- **debiased power** (optional, evoked data only; `source_space.monte_carlo.debiased_power:
  {enabled: true, baseline: [tmin, tmax]}` with `tmin < tmax <= 0`): per parcel and time
  sample, the mean over epochs of [mean over draws of mean over members of
  `|W_m y|^2 - tr(W_m C W_m')`], C the second moment of the baseline samples of all epochs.
  The noise term has expectation zero, so averaged over epochs it converges to the sources'
  own power with neither the cancellation nor a noise floor. Measured with C the whole
  simulated recording's covariance, exact there, not a baseline estimate (diag sections 4,
  4b; R = 100: inverse.snr 1 shell 52.3% vs 47.5%, Cartesian 51.4% vs 47.8% top-1). It is a
  power, not a time series of activity, and single samples can be negative. Written to
  `step6_roi_power_debiased.pkl` (`{'power': {parcel: (n_times,)}, 'times': ...}`) and
  described in `step6_roi_power_debiased.json`. Refused for continuous recordings (resting
  state has no noise-only segment), a baseline outside the epochs or after the stimulus, and
  fewer than 10 baseline samples per channel in total. It cannot tell an epoched resting-state
  `.set` with `tmin < 0` from evoked data: enable it only for stimulus-locked epochs.
- **signed** (`roi_timeseries_signed.set`): the 3-vector read along one fixed direction
  per parcel, the parcel's dominant leadfield direction (top eigenvector of its members'
  summed `G_i^T G_i`, dorsal sign). It depends on the head model only, like
  `inverse.signed_orientation: leadfield`. The operator's own top singular vector was the
  first candidate and is the wrong one: it is near-orthogonal to the leadfield direction
  (median |cos| 0.14 on the FORGE shell pool), because the inverse amplifies most what the
  array sees least, and read along it a source of random orientation keeps 25% of its
  energy (median over parcels; a random direction keeps 33%), against 42% along the
  leadfield direction and 45% for the best fixed direction.
- One-direction parcels write as before: signed only, under the same names. A one-direction run
  (`directions: dominant`, or no free source) has no separate magnitude: the step returns the
  signed series as its magnitude and writes no magnitude file, whatever `readout` says.

`combine` and `align_draws` act on one-direction parcels only. A three-direction parcel is
a vector mean in a common frame, so there is no sign to align. `monte_carlo_report.json`
adds `n_directions` per parcel; its gain and `draw_coherence` use Frobenius norms over the
parcel's rows, and the collinearity flag is computed on the one-column collapse either way,
so it does not move with this setting.

The form is recorded in `data/step6_mc_directions.json` (`mc_directions`:
`three-direction-block-v1`, `dominant-direction-legacy`, or `none` when the pool has no
free source), together with each parcel's signed direction. `study qc` reports it as the
`mc_directions` column (`study/run_status.py`); a Monte Carlo run without the file predates
0.9.2. `directions: dominant` reproduces earlier runs byte for byte (checked against
3e8de4c on FORGE `rest_shell_mc` and surface-evoked `sentinel_40hz_hybrid_mc48`; the
`.set` files differ only in their creation timestamp).

The build costs about 12 s instead of
4 s on the FORGE shell pool (8,536 sources, 160 x 100).

### Draws can cancel: `align_draws`

A fixed-orientation source's operator row points along its normal, so each draw's
parcel row inherits the sign of the sources it happened to sample. A small parcel
gets one or two sources per draw, neighbouring normals on the anatomical mesh differ
by tens of degrees, and summed draws cancel. Measured on the allen26 surface at 48
sources per draw:

| parcel | draws sampling it | `draw_coherence` | own-parcel win rate, unaligned -> aligned |
|---|---|---|---|
| Auditory_L | 73 | 0.28 | 0.19 -> 0.44 |
| Auditory_R | 74 | 0.30 | 0.27 -> 0.57 |
| Cerebellum | 100 | 0.68 | 0.91 -> 0.92 |
| Retrosplenial_L | 79 | 0.46 | 0.72 -> 0.59 |

`draw_coherence` is the norm of the averaged row over the mean single-draw norm (1.0 =
every draw agrees), written to `monte_carlo_report.json` whether or not alignment is
on. `align_draws: true` flips each parcel's draws to their first principal direction,
anchored to the plain sum's sign, before averaging. It is a trade, not a free gain:
parcels whose cancellation had been absorbing activity (Retrosplenial, Motor) lose
accuracy, and the mean over parcels moves only 0.39 -> 0.43. Off by default so
existing runs reproduce exactly. The `roi_extraction.combine` flip modes do not
address this -- they align sources within one draw, not draws with each other.

When enabled, `monte_carlo_roi` replaces `inverse_solution` and `roi_extraction`.
The source space becomes the **pool** draws are taken from rather than the
deployed grid, so each source-space module builds itself dense under this flag;
deployed density becomes a property of the draw.

Every source-space type needs its own pool parameter. Wiring only one leaves the
others drawing from a pool barely larger than a draw — `shell` drew 160 from a
pool of 161 (no gain at all) and `cartesian` failed outright drawing 160 from
150 until their pool settings existed.

`roi_based` is deliberately unsupported. Its sources are placed inside each parcel
(by volume, PCA-spread, each in its own parcel since 0.9.8), which is the point of that source space; there is no dense pool to
draw from without making it a different method.

## Why it costs almost nothing

The parcel time series is **linear** in the sensor data:

```
y_p = mean_{i in p} (W_norm[i, :] · B) = (mean_{i in p} W_norm[i, :]) · B
```

So averaging ROI time series over K draws is algebraically identical to
averaging the K operators and applying the result once. A draw contributes an
`(n_parcels × n_channels)` matrix; K of them collapse into one operator of a few
kilobytes. Nothing per-draw is materialised, **no vertex-level estimate is ever
built**, and the operator depends only on `(montage, BEM, source pool)` — not on
the recording — so it is computed once and reused for every subject.

| | fixed | monte_carlo |
|---|---|---|
| per-subject output | ~7 MB ROI + 0.5–0.9 GB vertex STC | **~8 MB, ROI only** |
| peak RAM | full vertex estimate | one `30 × 160` matrix |
| 476-run four-arm study | ~278 GB | **~8 GB** |

`tests/test_realizations.py` locks the linearity equivalence. If that test ever
fails, per-draw outputs would have to be materialised and this design collapses.

## ROI-only, by construction

No single grid is ever solved, so there is no vertex set for a vertex-level
analysis to refer to. Combining `monte_carlo` with `skip_roi_extraction` raises
rather than producing something meaningless.

This is worth stating plainly rather than treating as a gap: a vertex-level
result was always a statement about **one arbitrary discretisation**. The
supporting evidence was already there — density buys parcel occupancy rather
than resolution (excess error flat at 0.52–0.67 mm across a 20× range of source
counts), effective rank is ~16 with 1,310 sources, and parcel leakage is flat at
29–30% whether you use 356 sources or 3,480. Monte Carlo does not create that
problem; it makes it impossible to ignore.

## What it was measured to do

Parameters were chosen by sweep, scored against a dense 0.20 mm pool standing in
for continuous truth. At 160 sources and K=100: **median SNR gain 1.14×**,
auditory ~1.20×. K converges by 100 — K=200 and K=400 are identical — and 80
sources per draw is past a cliff where parcels start dropping out of draws.

The mechanism is the triangle inequality: sparse draws steer the operator row in
different directions, so their average shrinks in noise norm while the signal
term, which integrates the same anatomy, does not.

## What it was measured **not** to do

**It does not improve region identification, and slightly degrades it.** Tested
on 119 recordings × 3 paradigms, against a fixed-grid baseline at constant
chance level:

| | separation from chance | top-1 | top-3 | d_z |
|---|---:|---:|---:|---:|
| fixed | **3.7 ranks** | 42% | 73% | +1.10 |
| monte_carlo | 2.9 ranks | 31% | **77%** | +0.96 |

The SNR gain is real, but **SNR against sensor noise is the wrong currency for a
discrimination task**. What a region-identification statistic depends on is the
*contrast between parcels*, and averaging compresses it:

| parcel | fixed self-fraction | monte carlo | change |
|---|---:|---:|---:|
| Somatosensory_L | 62.4% | 55.9% | **−6.5%** |
| Visual_Parietal_L | 63.0% | 56.8% | −6.2% |
| Motor_L | 27.3% | 34.7% | **+7.4%** |
| Auditory_L | 4.0% | 6.5% | +2.5% |

Regression toward the mean: well-resolved parcels lose, poorly-resolved parcels
gain. That also explains a dissociation seen in every measure — top-1 falls
while top-3 rises. The target lands *near* the top more often and *at* the top
less often, because the spread between parcels is squeezed.

## When to reach for it

Compression that lifts poorly-resolved parcels and trims well-resolved ones is
plausibly what a **network or whole-brain analysis** wants, where stability
across many parcels matters more than contrast between two of them. That use is
untested and nothing measured so far argues against it.

For "which region does this response come from", use `fixed`. The measurements
above are why.
