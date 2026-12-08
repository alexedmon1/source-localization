# Surface source spaces withdrawn (0.9.10)

**Decided:** 2026-11-18. **Applies to:** every run from 0.9.10 on.

## What changed

- `source_type: surface` is refused when a configuration is built, in both of its forms: the
  anatomical cortical mid-ribbon cut from Allen32, and the icosphere.
- The presets `ellipsoid_surface`, `ellipsoid_surface_anatomical` and `sphere_surface` are removed.
  Naming one raises an error that gives the reason.
- `inverse.orientation: fixed` and `loose` are withdrawn with them. Both constrain each source to its
  cortical normal, and only the surface had normals. `free` (the default) is unchanged.
- The default preset in the documentation and CLI examples is now `roi_based_ellipsoid`. This is a
  default, not a ranking: which source space suits which question on this array has not been
  measured (see "What this does not claim").

The code is in `methods.WITHDRAWN_SOURCE_SPACES` and `methods.WITHDRAWN_ORIENTATIONS`. The checks are
in `Config._validate`, `Config.preset_for`, `Config.from_preset` and the source-space step. The hybrid
source space, which had half its sources on the anatomical surface, was withdrawn the same way in 0.9.3.

## Why there is no surface method

In a human head the cortex is a few centimetres from the scalp and the deep structures are several
centimetres further in. A deep source's scalp pattern is weak and broad, a cortical source's is strong
and focal, and the two are easy to tell apart. That is why cortex-only source models are standard
for human EEG.

The mouse brain is about 10 mm long, and the MEA30 array sits on its dorsal surface. Measured on this
array (0.9.3, `reports/fix_0.9.3/`):

- **Deep sources are nearly as strong as cortical ones.** The median source strength at the array,
  relative to the median cortical source: thalamus 0.84x, hippocampus 0.95x, hypothalamus 0.65x.
- **Every deep scalp pattern has a cortical look-alike.** The best match between a deep source's
  pattern and one surface source's has a median |cos| of 0.993-0.996, and is above 0.95 for nearly
  every deep source. The reverse holds too: median 0.996 from a cortical source to one deep source.
  Two cortical sources 2 mm apart are less alike than that (0.987).

So the recording cannot tell a deep generator from a cortical one. A model that contains only cortex
does not resolve that ambiguity. It decides it by construction: everything is reported as cortical.

## What the surface did with deep activity

Section D of the options inventory measured this through the shipped pipeline steps (2026-11-18,
`reports/section_D_2026-11-18/`, D13). The test used 4,000 simulated single sources inside the
brain, each projected through one of 12 heads with head-model error (array shifted by
N(0, 0.3 mm) per axis, skull conductivity ×0.5 to ×2). Each source was then localized with
sLORETA and the allen32 atlas. For each true category, the table gives where the largest parcel
output landed.

The anatomical surface reaches 18 of allen32's 32 parcels, all of them cortical, olfactory or
cerebellar. It has no hippocampal, thalamic, subcortical, hypothalamic or brainstem parcel.

| True location (n) | Noise-free: reported cortical | Reported olfactory or cerebellar | Reported deep |
|---|---|---|---|
| Cortical (1,223) | 75.9% | 24.1% | 0% |
| Hippocampal (405) | **62.0%** | 38.0% | 0% |
| Thalamic (204) | **65.7%** | 34.3% | 0% |
| Subcortical (689) | **75.8%** | 24.2% | 0% |
| Hypothalamic (171) | **56.1%** | 43.9% | 0% |
| Brainstem (677) | 23.8% | 76.2% | 0% |

At single-sample SNR 3 with recorded noise the shares are similar (thalamic 65.2% cortical,
subcortical 73.1%), and the deep column is still zero. The figure is a property of the source space,
not of the noise: a surface parcel's series carries the activity of whatever deep structures project
like it.

Other section D numbers for the anatomical surface, given for completeness (allen32, sLORETA, the
preset's fixed orientation):

- Median distance from the true source to the strongest source: 2.01 mm noise-free and 3.07 mm at
  SNR 3. On the same truths the volumetric presets give 0.87-0.97 mm and 2.35-2.53 mm. The surface
  cannot place a deep source near its true position, so part of this gap is structural.
- On cortical truths alone, top-1 parcel accuracy was 29.2% noise-free and 23.3% at SNR 3 (chance
  5.6% over 18 parcels).
- The 642-vertex ellipsoid BEM leaves surface leadfields 15% low at the median (35% at p95). This
  error is larger than for any volumetric preset, because the surface sources sit nearest the inner
  skull.
- `inverse.orientation: loose` had two faults (penalty on the wrong components, and a pooled scalar
  normaliser in place of the 3x3 block). It is withdrawn with the surface rather than fixed.

## What this does not claim

- **It does not claim that the volumetric source spaces separate cortex from deep.** Noise-free, they
  send 61-71% of deep truths to a deep parcel (Monte Carlo 77-87%). At single-sample SNR 3, 44-51% of
  deep truths still go to a cortical parcel (fixed sampling), and only 23-28% stay deep. What
  changes is that the volumetric spaces *can* report deep activity, and that their errors run in
  both directions instead of in one.
- It does not rank the remaining source spaces. `roi_based_ellipsoid` is the default because one
  preset has to be the default. The 0.9.x source-space comparison has not been run.
- It says nothing about cortical generators that are known to be cortical by design. Even then, a
  surface parcel could not be read as that cortex alone, because deep activity reaches it too.

## Finished runs

- Runs made on a surface still load. Nothing that reads finished runs builds a configuration, so
  `study qc` and source-analytics are unaffected.
- The field locator keeps its surface positions, but only when the caller states that the source is
  known to be cortical (`LocationSpace(..., assume_cortical_source=True)`, recorded in its provenance).
  Measured with truths anywhere in the brain, the surface map put every deep truth in cortex or
  cerebellum, almost always with most of its mass on one wrong parcel. The volumetric map stayed
  calibrated and could tell deep from cortical truths. See `docs/methods/FIELD_LOCATION.md`.
- `study qc` marks them `source_space_status: withdrawn` (decided from `config_resolved.yaml`) and lists
  the subjects in its warnings. Compare a surface parcel only with itself across recordings. Never
  read it as that cortical region alone.
- To reproduce a finished surface run exactly, check out 0.9.9 (commit `bb7e3aa`), the last release
  that builds surface source spaces.
- `source_space/surface.py` and `surface_anatomical.py` stayed in the package until 0.9.14, unreached by
  the pipeline. They were then deleted (Alex, 2026-12-08: nothing will use the surface source space, and
  finished runs carry their own geometry). The code is kept in git history: the last commit with it is
  `ed1f61e` on main (after 0.9.13).

Affected studies: surface-evoked and bayes-sl are essentially finished, and their work fed the 0.9.x
fixes, so they will not be rerun. SL_Batterink is to be redone on a non-surface source space for its
next grant submission.

## Sources

- `reports/section_D_2026-11-18/README.md`, D13 (cortex or deep), D2 (mesh), D4 and D6 (methods and
  orientation on the surface), D-loose. Data in `results_cortex_deep_nv2562.json`. Git-ignored and
  local.
- `reports/fix_0.9.3/README.md` (look-alike patterns, source strength). Git-ignored and local.
- README History, 0.9.3 (hybrid) and 0.9.10 (this change).
