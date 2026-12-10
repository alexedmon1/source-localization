"""Whether a localization run carries the known faults, read from what the run left behind.

Two faults change results and cannot be seen in the outputs themselves:

* **Head model** (fixed in b5de19f, 2026-11-13; released in 0.9.0). Surface BEMs were solved with their
  surfaces inner first. The ellipsoid and the numerical sphere are affected; the analytic sphere is not.
* **Inverse standardisation** (fixed in 0.9.1, 2026-11-16). Free-orientation sLORETA, dSPM and MNE treated
  x, y and z separately, which depends on the head model's axes. Free-orientation eLORETA used a scalar
  weight and a trace normaliser per source, which misplaces even a noise-free single source (fixed in 0.9.2:
  a 3x3 weight per source, ``inverse.eloreta_weights``). Both count as the inverse fault.

The package version alone cannot tell either: FORGE's post-fix reruns of 2026-11-13 report 0.8.1 and carry
the head-model fix. So each is decided from the most direct record available:

head model
    1. the solver sidecar ``step4_forward_solver.json``, else the tag on the pickled forward;
    2. without a tag, the head-model type, from ``config_resolved.yaml`` or else the run's BEM cache
       parameters: analytic sphere (``numerical: false``) correct; ellipsoid or numerical sphere (the
       default since the first release) faulty;
    3. otherwise unknown.

inverse
    1. ``step5_inverse_standardisation.json``: ``per-source-v1`` current, the legacy tag faulty. For
       free-orientation eLORETA, ``eloreta_weights``: ``block`` current, ``legacy_scalar`` faulty, and a
       record without the key (written by 0.9.1) faulty;
    2. without it, from ``config_resolved.yaml``: Monte Carlo sampling, fixed or loose orientation, and
       LCMV / DICS were never affected; free-orientation sLORETA, dSPM, MNE or eLORETA is faulty;
    3. otherwise unknown.

Statuses are ``correct``, ``faulty``, ``unknown`` and (inverse only) ``not affected``. Pure reading.

A third column is not a fault but a change of form: from 0.9.2 a Monte Carlo pool's free sources keep three
directions instead of being collapsed to one (``source_space.monte_carlo.directions``). ``mc_directions`` reads it
from ``step6_mc_directions.json``; a Monte Carlo run without that file predates 0.9.2, so its free sources were
collapsed (``dominant``), unless its pool was the normal-fixed anatomical surface, where there is nothing to
collapse (``none``).

Two more record the head model's form (0.9.12), not a fault: ``bem_mesh_vertices`` (2562 from 0.9.12, 642 before)
and, for the analytic sphere, ``analytic_electrodes`` (projected onto the outer sphere from 0.9.12, raw before). A
record without the setting predates it and is read as the only value earlier releases had. ``bem_layers``
(ellipsoid only) says whether the head had a scalp: the ellipsoid presets dropped it in 0.9.15
(``brain_skull``); every earlier preset, and any configuration without the key, built ``brain_skull_scalp``.

A fourth says whether the run's source space is still offered (``source_space_status``). The hybrid (surface plus
deep volume) was withdrawn in 0.9.3: on the dorsal array its deep and cortical parts have look-alike scalp
patterns, so which part got the activity was the model's choice, and its parcels must not be compared with each
other (``methods.WITHDRAWN_SOURCE_SPACES``). The surface (anatomical mid-ribbon and icosphere) was withdrawn in
0.9.10 for the same look-alikes: it has no deep parcels, so deep activity is reported in cortical (and olfactory,
cerebellar) parcels. Decided from ``config_resolved.yaml``, else from the Monte Carlo report, where hybrid runs
recorded ``hybrid_draw``. A run made with ``source_sampling: parcel_subspace`` is ``withdrawn`` too (0.9.12: on
free-orientation pools it is near chance, ``methods.WITHDRAWN_SAMPLING``).

A fifth is information, not a fault (0.9.12): ``placement``, how a roi_based run placed its sources. 0.9.8 made
``source_space.roi_based.placement_rule: contained`` the default (each source moved into its own parcel's voxels);
a roi_based run made before 0.9.8 (by the record's ``source_localization_version``) placed them by the older rule
(``legacy``), as does one that set ``legacy``; from 0.9.8 a record without the key ran contained. What the difference does to accuracy is being measured (audit item
15), so it is listed, not marked faulty.

Another is information, not a fault (0.9.15): ``source_coverage``, whether the source grid leaves part of the brain
far from every source. A Cartesian grid (or Monte Carlo pool) on a sphere is cut at 0.80 of the sphere's brain
radius; on the electrode-centred sphere (``sphere_cartesian``) that removes the dorsal brain (``dorsal gap``), on a
brain-centred one the lateral/ventral edge (``lateral/ventral gap``). See ``source_coverage_status``.

Two more are information (0.9.14, D6): ``signed_orientation``, how a free-orientation source's signed series was
formed (``leadfield``, the default from 0.9.14, or ``per_epoch_variance``, before), and ``component_series``,
whether the run wrote each parcel's x/y/z component series (``step6_roi_timeseries_vector.pkl``), from which band
power is the sum of the components' powers.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CORRECT, FAULTY, UNKNOWN, NOT_AFFECTED = "correct", "faulty", "unknown", "not affected"

#: Column descriptions, for the QC table and the results specification.
COLUMN_DOCS = {
    "head_model_status": ("whether the forward model was solved correctly: correct, faulty (surface BEM solved "
                          "inner surface first, before b5de19f / 0.9.0) or unknown"),
    "head_model_basis": ("what head_model_status was decided from: solver tag, or head-model type when the run "
                         "predates the tag (analytic sphere correct; ellipsoid or numerical sphere faulty)"),
    "bem_solver": "the BEM solver tag the run's forward model records (empty before 0.9.0)",
    "bem_type": "head-model type: ellipsoid, numerical sphere or analytic sphere",
    "inverse_status": ("whether free-orientation sources were standardised per source: correct, faulty (per "
                       "component, before 0.9.1, or the legacy option; for eLORETA, a scalar weight per source, "
                       "before 0.9.2, or legacy_scalar), not affected (fixed or loose orientation, "
                       "Monte Carlo sampling or a beamformer) or unknown"),
    "inverse_basis": "what inverse_status was decided from: standardisation record, or the run's configuration",
    "mc_directions": ("Monte Carlo runs only: how the pool's free-orientation sources entered the ROI operator: "
                      "three (three directions per source, 0.9.2), dominant (collapsed to the dominant "
                      "direction, before 0.9.2 or the legacy option), none (no free sources: anatomical surface) "
                      "or unknown; empty for fixed sampling"),
    "mc_directions_basis": "what mc_directions was decided from: directions record, or the run's configuration",
    "mc_readout": ("Monte Carlo runs only: how the three-direction parcels' magnitude series was read out: "
                   "mean_of_norms (mean over draws of the mean of each drawn member's own norm; the default from "
                   "0.9.13), vector_mean (norm of the averaged parcel 3-vector, which cancels in spread-out parcels; "
                   "0.9.2-0.9.12), vector_mean (pre-readout) for a three-direction run made before "
                   "the option existed, none (no three-direction parcel, so no separate magnitude series) or "
                   "unknown; empty for fixed sampling"),
    "mc_readout_basis": "what mc_readout was decided from: directions record, or the run's configuration",
    "source_space_status": ("whether the run's source space and sampling are still offered: current, withdrawn "
                            "(the hybrid, 0.9.3, or the surface, 0.9.10: on this array their parcels also carry "
                            "activity from elsewhere, deep from cortical or the reverse; compare a parcel only with "
                            "itself across recordings, never read it as that region alone; or parcel_subspace "
                            "sampling, 0.9.12, near chance on free-orientation pools) or unknown"),
    "source_space_basis": ("what source_space_status was decided from: the run's configuration, its Monte Carlo "
                           "report, or its parcel-subspace operator file"),
    "placement": ("roi_based runs only: how sources were placed in their parcels: contained (each source in its "
                  "own parcel's voxels, the default from 0.9.8), legacy (the older rule: before 0.9.8, or the "
                  "legacy option; information, not a fault) or unknown; n/a for other source spaces"),
    "source_coverage": ("whether the source grid leaves part of the brain far from every source: dorsal gap (a "
                        "Cartesian grid or Monte Carlo pool on the electrode-centred sphere, sphere_cartesian: the "
                        "0.80 inset cuts the dorsal brain, dorsal cortex a median 1.5 mm from a source on the "
                        "preset grid, 0.8 mm on the pool), lateral/ventral gap (the same on a brain-centred "
                        "sphere), no known gap (every other source space and head model, or inset_factor 1) or "
                        "unknown. Information, not a fault: what it does to the parcels' values is not measured"),
    "signed_orientation": ("free-orientation fixed-sampling runs: how each source's signed series was formed: "
                           "leadfield (projected on the source's fixed dominant leadfield direction, signs aligned "
                           "within each parcel; the default from 0.9.14), per_epoch_variance (the component with the "
                           "largest variance in each epoch, which reads band power through whichever axis the "
                           "background favours; before 0.9.14, or the option), 'per_epoch_variance (pre-0.9.14)' "
                           "when the record predates the setting, unknown, or n/a (one component, Monte Carlo, "
                           "beamformers)"),
    "component_series": ("written when the run wrote each parcel's x/y/z component series (0.9.14 fixed sampling, "
                         "0.9.2 Monte Carlo with free sources), from which band power is the sum of the components' "
                         "powers; none otherwise, and band power then comes from the signed series"),
    "bem_mesh_vertices": ("numerical head models only: vertices per BEM surface, 2562 (default from 0.9.12), 642 "
                          "(every release before; leadfields 7-15% low at the median), '642 (pre-0.9.12)' when "
                          "the record predates the setting, unknown, or n/a for the analytic sphere. "
                          "Information, not a fault: runs with different meshes differ in amplitude"),
    "analytic_electrodes": ("analytic sphere only: where the potential was evaluated, projected (onto the outer "
                            "sphere, default from 0.9.12), raw (the registered positions), 'raw (pre-0.9.12)' "
                            "when the record predates the setting, unknown, or n/a for numerical head models"),
    "bem_layers": ("ellipsoid only: the head's layers, brain_skull (no scalp, the ellipsoid presets from 0.9.15) "
                   "or brain_skull_scalp (every release before, and any configuration without the key), "
                   "'brain_skull_scalp (not recorded)' when the record predates the key (before 0.9.11), unknown, "
                   "or n/a for the spheres (always brain, skull, scalp). Information, not a fault: runs with "
                   "different heads differ in amplitude and in how deep sources are placed"),
    "head_model_form_basis": ("what bem_mesh_vertices, analytic_electrodes and bem_layers were decided from: the run's "
                              "configuration, or its BEM cache parameters"),
}

CURRENT, WITHDRAWN = "current", "withdrawn"


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _read_version(data_dir: Path) -> Optional[str]:
    """``source_localization_version`` from the run's config_resolved.yaml, or None."""
    path = Path(data_dir) / "config_resolved.yaml"
    try:
        import yaml
        with open(path) as fh:
            return (yaml.safe_load(fh) or {}).get("source_localization_version")
    except Exception:                              # noqa: BLE001 - no record means no version
        return None


def _read_resolved(data_dir: Path) -> Optional[dict]:
    path = Path(data_dir) / "config_resolved.yaml"
    if not path.exists():
        return None
    try:
        import yaml
        with open(path) as fh:
            resolved = yaml.safe_load(fh) or {}
        return resolved.get("config") or None
    except Exception as exc:                       # noqa: BLE001 - an unreadable record means unknown
        logger.debug("Could not read %s: %s", path, exc)
        return None


def _bem_type(cfg: Optional[dict], cache_dirs) -> Optional[str]:
    """'ellipsoid', 'numerical sphere', 'analytic sphere', another type's name, or None."""
    kind = numerical = None
    if cfg:
        kind = (cfg.get("pipeline") or {}).get("bem_type")
        if kind == "sphere":
            numerical = ((cfg.get("bem") or {}).get("sphere") or {}).get("numerical", True)
    if kind is None:
        for d in cache_dirs:
            for params in sorted(Path(d).glob("*_params.json")) if Path(d).is_dir() else []:
                p = _read_json(params) or {}
                kind = params.name.split("_")[0]
                if kind == "sphere":
                    # save_bem_cache nests create_bem's parameters under "parameters"
                    numerical = (p.get("parameters") or {}).get("numerical", p.get("numerical", True))
                break
            if kind:
                break
    if kind == "sphere":
        return "numerical sphere" if numerical is not False else "analytic sphere"
    return kind


def _forward_tag(data_dir: Path) -> Optional[str]:
    from ..bem.solution import TAG_FILE, TAG_KEY
    side = _read_json(Path(data_dir) / TAG_FILE)
    if side is not None:
        return side.get("bem_solver")
    pkl = Path(data_dir) / "step4_forward.pkl"
    if pkl.exists():
        import pickle
        try:
            with open(pkl, "rb") as fh:
                fwd = pickle.load(fh)
            return fwd.get(TAG_KEY) if hasattr(fwd, "get") else None
        except Exception as exc:                   # noqa: BLE001
            logger.debug("Could not read %s: %s", pkl, exc)
    return None


def head_model_status(data_dir, cfg: Optional[dict] = None, cache_dirs=()) -> Dict[str, Any]:
    from ..bem.solution import CURRENT_TAGS
    tag = _forward_tag(Path(data_dir))
    kind = _bem_type(cfg, cache_dirs)
    if tag is not None:
        status = CORRECT if tag in CURRENT_TAGS else FAULTY
        return {"head_model_status": status, "head_model_basis": "solver tag", "bem_solver": tag,
                "bem_type": kind}
    if kind in ("ellipsoid", "numerical sphere"):
        status = FAULTY
    elif kind == "analytic sphere":
        status = CORRECT
    else:
        status = UNKNOWN
    return {"head_model_status": status,
            "head_model_basis": "head-model type (no solver tag)" if kind else "none",
            "bem_solver": None, "bem_type": kind}


def _orientation(cfg: dict) -> str:
    """The orientation the inverse step resolves for this config (see steps/inverse_solution.run)."""
    inv = cfg.get("inverse") or {}
    if inv.get("orientation"):
        return str(inv["orientation"]).lower()
    surf = (cfg.get("source_space") or {}).get("surface") or {}
    anatomical = ((cfg.get("pipeline") or {}).get("source_type") == "surface"
                  and surf.get("method", "anatomical") == "anatomical")
    return "fixed" if anatomical else "free"


def inverse_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    from ..steps.inverse_solution import (LEGACY_STANDARDISATION_TAG, STANDARDISATION_FILE,
                                          STANDARDISATION_TAG)
    rec = _read_json(Path(data_dir) / STANDARDISATION_FILE)
    if rec is not None:
        tag = rec.get("inverse_standardisation")
        if rec.get("orientation") in ("fixed", "loose"):
            status = NOT_AFFECTED
        elif str(rec.get("method", "")).upper() == "ELORETA":
            # Records before 0.9.2 carry no eloreta_weights: those runs used the scalar weight.
            weights = rec.get("eloreta_weights", "legacy_scalar")
            status = {"block": CORRECT, "legacy_scalar": FAULTY}.get(weights, UNKNOWN)
        elif tag == STANDARDISATION_TAG:
            status = CORRECT
        elif tag == LEGACY_STANDARDISATION_TAG:
            status = FAULTY
        else:
            status = UNKNOWN
        return {"inverse_status": status, "inverse_basis": "standardisation record"}
    if not cfg:
        return {"inverse_status": UNKNOWN, "inverse_basis": "none"}
    basis = "configuration (no standardisation record)"
    sampling = (cfg.get("source_space") or {}).get("source_sampling") or "fixed"
    method = str((cfg.get("inverse") or {}).get("method", "sLORETA")).upper()
    if sampling == "monte_carlo" or method in ("LCMV", "DICS"):
        return {"inverse_status": NOT_AFFECTED, "inverse_basis": basis}
    if _orientation(cfg) in ("fixed", "loose"):
        return {"inverse_status": NOT_AFFECTED, "inverse_basis": basis}
    if method in ("SLORETA", "DSPM", "MNE", "ELORETA"):
        return {"inverse_status": FAULTY, "inverse_basis": basis}
    return {"inverse_status": UNKNOWN, "inverse_basis": basis}


def mc_directions_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    from ..source_space.realizations import DIRECTIONS_FILE, DIRECTIONS_TAG, LEGACY_DIRECTIONS_TAG
    rec = _read_json(Path(data_dir) / DIRECTIONS_FILE)
    if rec is not None:
        value = {DIRECTIONS_TAG: "three", LEGACY_DIRECTIONS_TAG: "dominant",
                 "none": "none"}.get(rec.get("mc_directions"), UNKNOWN)
        return {"mc_directions": value, "mc_directions_basis": "directions record"}
    if not cfg:
        return {"mc_directions": UNKNOWN if (Path(data_dir) / "monte_carlo_report.json").exists() else None,
                "mc_directions_basis": "none"}
    if ((cfg.get("source_space") or {}).get("source_sampling") or "fixed") != "monte_carlo":
        return {"mc_directions": None, "mc_directions_basis": None}
    basis = "configuration (no directions record)"
    source_type = (cfg.get("pipeline") or {}).get("source_type")
    if source_type == "surface" and _orientation(cfg) == "fixed":
        return {"mc_directions": "none", "mc_directions_basis": basis}
    return {"mc_directions": "dominant", "mc_directions_basis": basis}


#: A three-direction Monte Carlo run whose record has no magnitude_readout predates the option.
PRE_READOUT = "vector_mean (pre-readout)"


def mc_readout_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    """How a Monte Carlo run's magnitude series was read out (``source_space.monte_carlo.readout``)."""
    from ..source_space.realizations import DIRECTIONS_FILE, DIRECTIONS_TAG, LEGACY_DIRECTIONS_TAG
    rec = _read_json(Path(data_dir) / DIRECTIONS_FILE)
    if rec is not None:
        if "magnitude_readout" in rec:
            return {"mc_readout": rec["magnitude_readout"], "mc_readout_basis": "directions record"}
        # A record from before the option: decided by its directions tag, as mc_directions is.
        value = {DIRECTIONS_TAG: PRE_READOUT, LEGACY_DIRECTIONS_TAG: "none",
                 "none": "none"}.get(rec.get("mc_directions"), UNKNOWN)
        return {"mc_readout": value, "mc_readout_basis": "directions record"}
    directions = mc_directions_status(data_dir, cfg)
    if directions["mc_directions"] is None:
        return {"mc_readout": None, "mc_readout_basis": None}
    if directions["mc_directions"] == UNKNOWN:
        return {"mc_readout": UNKNOWN, "mc_readout_basis": directions["mc_directions_basis"]}
    # No directions record: before 0.9.2, every free source collapsed to one direction.
    return {"mc_readout": "none", "mc_readout_basis": "configuration (no directions record)"}


def source_space_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    from ..methods import WITHDRAWN_SAMPLING, WITHDRAWN_SOURCE_SPACES
    source_type = ((cfg or {}).get("pipeline") or {}).get("source_type")
    sampling = ((cfg or {}).get("source_space") or {}).get("source_sampling")
    if source_type:
        if source_type not in WITHDRAWN_SOURCE_SPACES and sampling in WITHDRAWN_SAMPLING:
            return {"source_space_status": WITHDRAWN, "source_space_basis": f"configuration: {sampling} sampling"}
        return {"source_space_status": WITHDRAWN if source_type in WITHDRAWN_SOURCE_SPACES else CURRENT,
                "source_space_basis": "configuration"}
    if (Path(data_dir) / "parcel_subspace_operator.npz").exists():       # parcel_subspace's own artefact
        return {"source_space_status": WITHDRAWN, "source_space_basis": "parcel-subspace operator file"}
    report = _read_json(Path(data_dir) / "monte_carlo_report.json")
    if report is not None and "hybrid_draw" in report:
        return {"source_space_status": WITHDRAWN,
                "source_space_basis": "Monte Carlo report"}
    return {"source_space_status": UNKNOWN, "source_space_basis": "none"}


def _version_tuple(version) -> Optional[tuple]:
    import re
    m = re.match(r"\s*(\d+)\.(\d+)(?:\.(\d+))?", str(version or ""))
    return tuple(int(x or 0) for x in m.groups()) if m else None


def placement_status(data_dir, cfg: Optional[dict] = None, version=None) -> Dict[str, Any]:
    """``placement`` for a roi_based run: contained, legacy or unknown; n/a for other source spaces.

    An explicit ``placement_rule`` decides. Without one, the version that made the run does: before 0.9.8 there
    was only the legacy rule; from 0.9.8 the default is contained, and some records omit the key (a record whose
    ``roi_based`` block was created by the recorded defaults, before 0.9.12). No key and no version: unknown.
    """
    if not cfg:
        return {"placement": UNKNOWN}
    if (cfg.get("pipeline") or {}).get("source_type") != "roi_based":
        return {"placement": "n/a"}
    rule = ((cfg.get("source_space") or {}).get("roi_based") or {}).get("placement_rule")
    if rule is not None:
        return {"placement": rule if rule in ("contained", "legacy") else UNKNOWN}
    v = _version_tuple(version)
    if v is None:
        return {"placement": UNKNOWN}
    return {"placement": "legacy" if v < (0, 9, 8) else "contained"}


#: ``source_coverage`` values for a Cartesian grid (or Monte Carlo pool) on a sphere cut by the BEM inset.
DORSAL_GAP, EDGE_GAP, NO_KNOWN_GAP = "dorsal gap", "lateral/ventral gap", "no known gap"


def source_coverage_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    """``source_coverage``: whether the source grid leaves part of the brain far from any source (0.9.15).

    A Cartesian grid on a sphere keeps only the points within ``inset_factor`` (0.80) of the sphere's brain
    radius (``source_space/cartesian_based.py``). The electrode-centred sphere (``sphere_cartesian``) has its top
    at the brain's top, so the cut removes the dorsal brain: the shipped grid stops at z = 0.66 mm where the brain
    reaches 2.9 mm, and dorsal cortex (allen32 tier 1) is a median 1.48 mm (p95 2.17) from a source, against 0.77
    (1.30) on ellipsoid_cartesian; the Monte Carlo pool stops at 1.70 mm (tier 1 median 0.79 mm, against 0.14 on
    the ellipsoid pool). The brain-centred sphere reaches the dorsal cortex but not the lateral/ventral edge
    (tier 3 p95 2.11 mm, against 1.43). ``inset_factor`` 1 closes the gap (tier 1 0.74 / 1.14 mm). Measured
    2026-12-09, reports/sphere_cartesian_coverage_2026-12. The containment test cannot see it: the grid is cut
    before the forward, so the forward drops nothing. Decided from the configuration only, mirroring the step's
    reading of it (``volumetric`` before ``cartesian``, defaults inset 0.80, constraint on, brain-centred).
    """
    if not cfg:
        return {"source_coverage": UNKNOWN}
    if ((cfg.get("pipeline") or {}).get("bem_type") != "sphere"
            or (cfg.get("pipeline") or {}).get("source_type") != "cartesian"):
        return {"source_coverage": NO_KNOWN_GAP}
    space = cfg.get("source_space") or {}
    section = space.get("volumetric") or space.get("cartesian") or {}
    if not section.get("apply_bem_constraint", True) or float(section.get("inset_factor", 0.80)) >= 1.0:
        return {"source_coverage": NO_KNOWN_GAP}
    centred = ((cfg.get("bem") or {}).get("sphere") or {}).get("electrode_centered", False)
    return {"source_coverage": DORSAL_GAP if centred else EDGE_GAP}


def _cache_parameters(cache_dirs) -> Optional[dict]:
    for d in cache_dirs:
        for params in sorted(Path(d).glob("*_params.json")) if Path(d).is_dir() else []:
            p = _read_json(params) or {}
            return p.get("parameters") or p
    return None


PRE_0912_MESH = "642 (pre-0.9.12)"
PRE_0912_ANALYTIC = "raw (pre-0.9.12)"
#: An ellipsoid record without ``layers`` (before 0.9.11 the record did not carry it): the code default, which
#: every release has had.
UNRECORDED_LAYERS = "brain_skull_scalp (not recorded)"


def head_model_form(data_dir, cfg: Optional[dict] = None, cache_dirs=()) -> Dict[str, Any]:
    """The head model's mesh and the analytic sphere's electrode placement (0.9.12), and the ellipsoid's layers
    (0.9.15: the presets dropped the scalp). Not faults: a change of form that moves amplitudes, so runs that
    differ in it are told apart. A record that predates the setting was made with the only value earlier
    releases had (642 vertices; raw electrode positions; brain, skull and scalp)."""
    kind = _bem_type(cfg, cache_dirs)
    section, basis = None, "none"
    if cfg:
        bem_type = (cfg.get("pipeline") or {}).get("bem_type")
        section = ((cfg.get("bem") or {}).get(bem_type) or {}) if bem_type else None
        basis = "configuration"
    if section is None:
        section = _cache_parameters(cache_dirs)
        basis = "BEM cache" if section is not None else "none"
    mesh = analytic = layers = "n/a"
    if kind == "ellipsoid":
        named = (section or {}).get("layers")
        layers = str(named) if named else (UNRECORDED_LAYERS if section is not None else UNKNOWN)
    if kind in ("ellipsoid", "numerical sphere"):
        nv = (section or {}).get("n_vertices")
        mesh = str(int(nv)) if nv is not None else (PRE_0912_MESH if section is not None else UNKNOWN)
    elif kind == "analytic sphere":
        mode = (section or {}).get("analytic_electrodes")
        analytic = str(mode) if mode else (PRE_0912_ANALYTIC if section is not None else UNKNOWN)
    else:
        mesh = analytic = layers = UNKNOWN
    return {"bem_mesh_vertices": mesh, "analytic_electrodes": analytic, "bem_layers": layers,
            "head_model_form_basis": basis}


PRE_D6_SIGNED = "per_epoch_variance (pre-0.9.14)"


def signed_orientation_status(data_dir, cfg: Optional[dict] = None) -> Dict[str, Any]:
    """``signed_orientation`` and ``component_series`` (0.9.14, D6); information, not faults."""
    from ..steps.inverse_solution import STANDARDISATION_FILE
    from ..steps.roi_extraction import VECTOR_FILE
    if data_dir is None:                   # configuration only (results_spec.recipe without a run folder)
        series, rec = UNKNOWN, None
    else:
        data_dir = Path(data_dir)
        series = "written" if (data_dir / VECTOR_FILE).exists() else "none"
        rec = _read_json(data_dir / STANDARDISATION_FILE)
    if rec is not None and rec.get("signed_orientation"):
        return {"signed_orientation": str(rec["signed_orientation"]), "component_series": series}
    if not cfg:
        return {"signed_orientation": UNKNOWN, "component_series": series}
    sampling = (cfg.get("source_space") or {}).get("source_sampling") or "fixed"
    inv = cfg.get("inverse") or {}
    if sampling != "fixed" or str(inv.get("method", "sLORETA")).upper() in ("LCMV", "DICS"):
        return {"signed_orientation": "n/a", "component_series": series}
    if _orientation(cfg) == "fixed" or (rec is not None and rec.get("orientation") == "fixed"):
        return {"signed_orientation": "n/a (one component)", "component_series": series}
    rule = inv.get("signed_orientation")
    return {"signed_orientation": str(rule) if rule else PRE_D6_SIGNED, "component_series": series}


def run_status(data_dir, cache_dirs=()) -> Dict[str, Any]:
    """Every status for one run's data directory (``.../pipeline/data`` or a bare run's ``data/``).

    ``cache_dirs``: where to look for BEM cache parameters when the run has no resolved config, typically
    the run folder's and the study folder's ``bem_cache``.
    """
    cfg = _read_resolved(Path(data_dir))
    out = head_model_status(data_dir, cfg, cache_dirs)
    out.update(inverse_status(data_dir, cfg))
    out.update(mc_directions_status(data_dir, cfg))
    out.update(mc_readout_status(data_dir, cfg))
    out.update(source_space_status(data_dir, cfg))
    out.update(placement_status(data_dir, cfg, _read_version(Path(data_dir))))
    out.update(source_coverage_status(data_dir, cfg))
    out.update(signed_orientation_status(data_dir, cfg))
    out.update(head_model_form(data_dir, cfg, cache_dirs))
    return out
