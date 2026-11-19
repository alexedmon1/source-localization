# Spec: storing per-source series as an operator, not as samples

**Status:** shelved (2026-11-17). Alex chose the simpler route for 0.9.9: the per-source series is not
written by default (`outputs.save_source_series` keeps it, for debugging), since only the source-analytics-vertex plugin and source-analytics' no-step6 fallback read it (corrected 2026-11-18).
This operator design stays here in case exact per-source rebuilds are ever needed without re-running.
**Measurements:** `reports/disk_usage_2026-11-17/` (git-ignored), FORGE subject 829.

## 1. Problem

A fixed-sampling run writes its per-source series twice and in full. On FORGE subject 829 (153 epochs
of 2 s at 500 Hz, about 5 min; `roi_based_ellipsoid`, 204 sources), that is 251 of the run's 312 MB:

| File | MB | Read by |
|---|---|---|
| `step5_stc_signed.pkl` | 126.1 | source-analytics `loader.py` (optional), `study/qc.py` |
| `source_timeseries_signed.set` | 125.0 | nothing in either package |
| `step6_roi_timeseries_signed.pkl` | 39.2 | source-analytics (first choice) |
| `roi_timeseries_signed.set` | 19.6 | users (EEGLAB/MNE); source-analytics fallback |
| everything else | ~2.4 | |

With `output_variants: both` the per-source files double. Surface presets have more sources and scale
the same way. Monte Carlo and parcel-subspace runs already store an operator and no per-source series.

Compression does not help much here. gzip gives 1.08x on the per-source series, and NIfTI-style int16
gives 2.1x but is lossy. The series is dense floating-point data with no background to compress.

## 2. The observation the design rests on

The free-orientation inverse used by MNE, dSPM, sLORETA and eLORETA works one epoch at a time
(`apply_inverse_to_epoch`):

```
A_e      = W X_e            W: (3·n_src, n_ch) operator, X_e: (n_ch, n_t) the epoch the inverse saw
A_e      = A_e / normaliser (when the method has one)
signed_e = for each source, the component with the largest variance in epoch e   (per_epoch_variance)
         | the projection onto a fixed direction per source                        (signed_orientation: leadfield)
         | the single component                                                    (fixed orientation)
magnitude_e = the norm of the three components
```

So every per-source series can be rebuilt from three things:

- **W** and the normaliser;
- **the choice**: one int8 per source per epoch (which component was kept), or nothing under the
  `leadfield` rule or fixed orientation;
- **X**, the sensor data the inverse consumed.

Measured on 829: W, the normaliser and the choice, compressed, take **0.13 MB**, against 126 MB for the
series.
- Through the pipeline's own function, starting from the recording and the stored forward, the rebuilt
  series is **bit-identical** to the stored one, all 31,212,000 samples.
- From the stored arrays alone, without the pipeline's inverse code: 1 sample differs, by 4.5e-11 of its
  row's standard deviation. That is float32 rounding.
- Rebuilding takes 0.1 s; reading the recording takes 5 s.

## 3. Should this be our own file type?

**Recommendation: no new binary format and no new extension.** What is new is a *schema*, a fixed and
versioned set of named arrays plus a JSON manifest, stored in containers every tool can already open.

| Option | Pros | Cons |
|---|---|---|
| **A. Own format / extension** (e.g. `.slop`) | One file per run; can be registered with tools | Nothing else reads it; we maintain a reader forever; reviewers and collaborators cannot inspect it; the archive depends on this package existing |
| **B. Schema in standard containers** (recommended): `.npz` arrays + `.json` manifest | NumPy reads it anywhere; the JSON is human-readable; no new dependency; already the convention (`parcel_subspace_operator.npz`) | Not MATLAB-native, so it needs the export command (section 6) |
| B'. The same schema in MAT v5 (`.mat`) | MATLAB, SciPy and R all read it natively | int8/bool typing and nested metadata are awkward; the second container convention in the package |
| C. MNE inverse operator (`-inv.fif`) | MNE-native | Cannot express our per-source standardisation, the eLORETA block weights or the per-epoch component choice; MNE's `apply_inverse` would give different numbers |

B keeps the archive readable without this package: the manifest documents the equation in section 2,
so the series can be rebuilt with ten lines of NumPy (or MATLAB, after export) if this package is ever
gone. Users never need to read the schema themselves; they use `export` (section 6).

## 4. What a run stores

New files in `data/`, replacing `step5_stc_*.pkl` and `source_timeseries_*.set`:

```
data/step5_source_operator.npz     the arrays: W, normaliser, choice, fixed_dirs, the rows' positions and parcels,
                                   and the per-row check sums (Appendix A lists them)
data/step5_source_series.json      the manifest (Appendix A shows run 829's in full)
data/step5_sensor_data.npz         only when sensor_data: embedded. X exactly as consumed (float64)
```

Two storage modes, `outputs.source_series.sensor_data`:

| Mode | 829 size | Needs the recording? | Notes |
|---|---|---|---|
| `reference` | 0.13 MB | Yes, found by path or by `--eeg`, checked by sha256 | Smallest. The run's per-source series is lost if the recording is deleted or edited |
| `embedded` | ~34 MB (float64 X) | No | Self-contained. Immune to changes in the recording and in the EEG step |

A third value of `outputs.source_series`, `full`, writes today's pickle, with `legacy` behaviour unchanged.

The ROI series (`step6_*`, `roi_timeseries_*.set`) stays materialised: it is the primary output, small,
and what other tools consume.

## 5. Making sure it is right

The run itself writes two content hashes, so correctness is checked on every load, not only in tests.

**At write time** (in the inverse step, once the series exist in memory, as today):
- `series_sha256` of each float32 series;
- `sensor_sha256` of X;
- the recording's sha256.

Hashing about 250 MB costs about 0.5 s.

**At load time** (`load_source_series(run_dir, eeg=None)`):
1. **Find X.** With `embedded`, read it. With `reference`, run the run's own EEG step on the recording.
   First check the recording's sha256; a mismatch is refused, naming the file. Then check `sensor_sha256`
   on the result. A mismatch is refused with "the EEG step has changed since this run", naming both
   versions.
2. **Rebuild** with the stored W, normaliser and choice, using one code path that has no alternatives.
3. **Compare with `series_sha256`.** A match is *exact*. A mismatch then gets an element-wise comparison
   against a second stored check: per-row sums and sums of squares in float64, a few kB. Up to 1e-6 of
   each row's standard deviation is *within float32 rounding*: accept it and report it in the returned
   object. Anything larger is refused. The two levels are needed because BLAS thread counts and CPUs
   change the summation order of `W @ X`, so bit-identity can be lost on another machine without
   anything being wrong.
4. Return an `mne.VolSourceEstimate`, the same object the pickle held, plus `.provenance` saying `exact`
   or `within float32 rounding`.

**Tests** (in `tests/test_source_series_storage.py`):
- **Round trip, every combination:**
  - methods: MNE, dSPM, sLORETA, eLORETA (block and legacy_scalar);
  - orientations: free, loose, fixed;
  - signed rules: per_epoch_variance, leadfield;
  - standardisation: per_source, legacy_per_component;
  - interpolated channels: drop, keep;
  - storage modes: reference, embedded;
  - source spaces: sphere surface, Cartesian, shell, roi_based.

  Each must be exact, or within float32 rounding with the reason stated.
- **Refusals:**
  - one sample of the recording changed: refused (recording hash);
  - the EEG step altered, e.g. `average_reference` flipped: refused (sensor hash);
  - the recording moved: found through `--eeg` with a matching hash;
  - a different recording with the same name: refused;
  - W changed by one ulp: caught (series hash plus row check).
- **Mutation checks**, as in 0.9.7: disable each check and confirm a test fails.
- **Downstream:** source-analytics tables built from the rebuilt series equal the tables built from the
  stored pickle (`study qc`, band power, connectivity).

**Real data, before anything becomes a default** (section 9, stage 2):
- Run FORGE 801/829/914/962 on every production preset with the operator form and the full form written
  side by side.
- The loader must reproduce every stored pickle exactly.
- Then the same on a sample of Autifony and Sentinel recordings.

**Out of scope, always materialised:**
- LCMV: its filters depend on the data covariance. It could be stored the same way, but it is untested
  and unvalidated.
- DICS: one power value per source, already a small CSV.

## 6. Export and conversion for other tools

A user never has to know about the operator. Everything goes through one command and one function:

```
source-localization export RUN_DIR --series signed|magnitude|vector --format set|stc|npy|mat|csv
                           [--sources IDX|--roi NAME] [--epochs RANGE] [--eeg PATH] --out PATH
source-localization study export STUDY --series ... --format ...    (every subject)
```

```python
from source_localization.io import load_source_series, export_source_series
stc = load_source_series("results/sub829")            # verified rebuild (section 5)
export_source_series("results/sub829", fmt="set", out="sub829_sources.set")
```

| Format | For | Notes |
|---|---|---|
| `set` | EEGLAB, MNE | Today's `source_timeseries_*.set`, byte-for-byte the same layout |
| `stc` | MNE (`mne.read_source_estimate`) | Volume STC (`-vl.stc`), with source positions |
| `npy` | NumPy, any language with an npy reader | Plus a sidecar with positions and sfreq |
| `mat` | MATLAB without EEGLAB | MAT v5, compressed |
| `csv` | small subsets only | Refused above a size limit unless `--force` |

The exported file is written from the verified rebuild, and the manifest's `series_sha256` is copied
into the file's metadata where the format allows, so an export can be traced to its run.

`--materialise` on `run`, or `outputs.source_series: full`, restores today's files for anyone who wants
them on disk.

## 7. Converting existing runs (reclaiming disk)

```
source-localization compact RUN_DIR|STUDY [--sensor-data reference|embedded] [--dry-run (default)] [--apply]
```

For each run that has `step5_stc_*.pkl`:
1. Read the run's config and its stored forward.
2. Rebuild through the current code.
3. Require bit-identity with the stored pickle.
4. Only then write the operator files and delete `step5_stc_*.pkl` and `source_timeseries_*.set`.

A run that does not reproduce is left untouched and listed with the reason. Likely reasons are a run
from before a fixed fault (the inverse standardisation, the eLORETA weights, the channel-order bug), or
a recording that has since changed. `--dry-run` is the default. It prints the reclaimable space and
which runs would and would not convert. Nothing is ever deleted without a verified rebuild.

Old runs need a forward that matches the run. `step4_forward.pkl` is written after channel dropping and
referencing (`forward_solution.py:205`), which is the operator's input. Runs saved with
`save_intermediate: false` have no stored forward and cannot be compacted; they are listed as such.

## 8. What changes for readers

- **source-analytics:** `loader.py` reads `step5_stc_*.pkl`. It gains a branch that calls
  `load_source_series` when the manifest exists, and keeps the pickle path for old runs. Its
  `provenance.json` records `exact` or `within float32 rounding`.
- **`study/qc.py`:** the same change (line 182).
- **`study/run_status.py`:** reports `source_series: full | operator-reference | operator-embedded`.
- **source-lightbox:** nothing; it shows source-analytics output.
- **The Python API** (`results['inverse_solution']['stc']`): unchanged. The series still exists in
  memory during the run.

## 9. Stages

| Stage | Change | Result change? | Saves on 829 |
|---|---|---|---|
| 1 | Stop writing `source_timeseries_*.set` by default (`outputs.source_set: true` restores it); add `export --format set` | No | 125 MB (312 → 187) |
| 2 | Write the operator files **alongside** the full pickle; add the loader, the hashes, the tests and `export`; validate on FORGE/Autifony/Sentinel (section 5) | No | 0 (shadow mode) |
| 3 | Operator form becomes the default (mode per decision D2); pickle on request; source-analytics and qc read through the loader | No (verified) | 126 MB more (187 → 61 reference, → 95 embedded) |
| 4 | `compact` for existing runs | No (verified per run) | Measured by `--dry-run` |
| opt. | ROI pickle as float32 (it duplicates the float32 `.set`) | Yes, at about 6e-8 relative; measure on source-analytics tables first | 20 MB (61 → 41 reference) |

Each stage ships as its own 0.9.x, with the same discipline as the earlier ones: tests that fail when the
feature is broken, and the full suite.

## 10. Decisions for Alex

- **D1. Container:** B (`.npz` + JSON, recommended) or B' (`.mat`).
- **D2. Default storage mode:** `reference` (smallest; the series depends on the recordings being kept
  unchanged) or `embedded` (self-contained, ~3.7x smaller than today instead of ~1000x). The E drive
  cleanup going on now is the argument for `embedded` as the default and `reference` as an option.
- **D3. Stage 1 alone first?** It needs no loader and saves 40% of every fixed-sampling run.
- **D4. ROI pickle float32:** worth a measured change, or leave it?
- **D5. Old runs:** compact them in place (stage 4) or leave them as they are?

## 11. Risks

- **A deleted or edited recording breaks a `reference` run.** Mitigations: `embedded` mode, the hash
  refusal, and `compact` defaulting to a dry run.
- **The EEG step changes.** It is caught by `sensor_sha256`, so a run never silently rebuilds from
  differently processed data. But it means future EEG-step changes need the same legacy keys the
  inverse has, or `reference` runs stop loading. `embedded` runs are not affected.
- **Floating-point drift across machines.** Handled by the two-level check (section 5.3). A difference
  beyond float32 rounding is refused, not accepted quietly.
- **More code on the read path.** It is one function with no alternatives, covered by the round-trip
  matrix and by checks on every load.

## Appendix A. The manifest, field by field (run 829, real values where they exist)

The JSON holds no data. It says what the arrays are, how to combine them, what they must be applied to,
and what the result must hash to. Arrays, including the per-row check sums, live in the `.npz`.

```json
{
  "schema": "source-series-operator/1",
  "written": "2026-11-16T11:52:13",
  "written_by": {"package": "source-localization", "version": "0.9.x", "commit": "<40 hex>", "dirty": false},
  "run_config": "config_resolved.yaml",

  "inverse": {
    "method": "sLORETA", "orientation": "free", "n_comp": 3,
    "standardisation": "per_source", "eloreta_weights": null,
    "snr": 3.0, "lambda2": 0.1111111111111111, "depth": 0.0,
    "signed_rule": "per_epoch_variance",
    "record": "step5_inverse_standardisation.json"
  },

  "equation": {
    "A_e": "W @ X[e] / normaliser[:, None]          (no division when normaliser is empty)",
    "signed": "signed[s, e*n_times:(e+1)*n_times] = A_e[n_comp*s + choice[e, s]]",
    "magnitude": "magnitude[s, ...] = norm(A_e[n_comp*s : n_comp*s + n_comp], axis=0)",
    "vector": "the n_comp rows of A_e for source s, in the head frame",
    "dtype": "computed in float64, stored as float32"
  },

  "operator": {
    "file": "step5_source_operator.npz",
    "sha256": "<of the .npz>",
    "arrays": {
      "W":               {"shape": [612, 28],  "dtype": "float64"},
      "normaliser":      {"shape": [0],        "dtype": "float64"},
      "choice":          {"shape": [153, 204], "dtype": "int8"},
      "fixed_dirs":      {"shape": [0],        "dtype": "float64"},
      "source_coords_mm":{"shape": [204, 3],   "dtype": "float64"},
      "roi_assignments": {"shape": [204],      "dtype": "int32"},
      "check_signed":    {"shape": [204, 2],   "dtype": "float64", "columns": ["sum", "sum_of_squares"]}
    }
  },

  "sensor_data": {
    "mode": "reference",
    "recording": [
      {"path": "/mnt/e/research/EEG/FORGE/KO ICV/DFS8-825_0__uid1128-18-37-37_data_postcomp.set",
       "bytes": 32828, "sha256": "1d4a06c511ab083bb53ce56a04874951d8ba9234c7da264716f332dca57d15d5"},
      {"path": "/mnt/e/research/EEG/FORGE/KO ICV/DFS8-825_0__uid1128-18-37-37_data_postcomp.fdt",
       "bytes": 18360000, "sha256": "<of the .fdt>"}
    ],
    "processing": {
      "step": "eeg_data, as configured in run_config",
      "channels": ["E1", "E3", "...", "E30"],
      "dropped_interpolated": ["E2", "E15"],
      "reference": "average",
      "record": "step2_interpolated_channels.json"
    },
    "X": {"shape": [153, 28, 1000], "dtype": "float64", "layout": "epoch, channel, time",
          "sha256": "<of X as the inverse consumed it>"}
  },

  "series": {
    "variants": ["signed"],
    "shape": [204, 153000],
    "sfreq": 500.0,
    "tmin": 0.0,
    "layout": "epochs concatenated: 153 x 1000 samples",
    "rows": "forward-kept sources, in operator order (source_coords_mm, roi_assignments)",
    "sha256": {"signed": "0e92e79b4a2314778c9805489c7a22e594e040bbcd0491f07ef65b2ebb4ec702"},
    "tolerance": "exact, or max |diff| <= 1e-6 of each row's SD against check_signed; otherwise refuse"
  }
}
```

| Block | What it is for |
|---|---|
| `schema` | Which version of this layout. A reader refuses a schema it does not know |
| `written_by` | The code that wrote it, for tracing. Not used to rebuild |
| `inverse` | What W is. Copied from the inverse record, so qc and `run_status` can judge the run without loading arrays |
| `equation` | The rebuild, written out, so the archive can be used without this package |
| `operator` | Where the arrays are, their shapes, and the file's hash. A changed `.npz` is refused before use |
| `sensor_data` | What W is applied to: the recording, every file of it with its hash, how it was processed, and the hash of the processed X. In `embedded` mode `recording` stays for provenance and X is read from `step5_sensor_data.npz` |
| `series` | What comes out: shape, rate, layout, which row is which source, and the hashes the rebuild must match |
