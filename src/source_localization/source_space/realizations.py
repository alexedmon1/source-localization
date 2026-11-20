"""Realization-averaged ROI operators: many sparse grids instead of one dense one.

A source space is a discrete approximation of a continuous current distribution,
and the deployed grid is one arbitrary placement of it. This builds many sparse
placements instead, and averages the ROI operators they induce.

Why it is nearly free
---------------------
The parcel time series is *linear* in the sensor data::

    y_p = mean_{i in p} (W_norm[i, :] . B) = (mean_{i in p} W_norm[i, :]) . B

so averaging ROI time series over K realizations is algebraically identical to
averaging the K operators and applying the result once. A realization contributes
an ``(n_parcels, n_channels)`` matrix; K of them collapse into one. Nothing
per-realization is materialised, no vertex-level estimate is ever built, and the
operator is subject-invariant -- the forward depends only on (montage, BEM,
source space), verified byte-identical across recordings -- so it is computed
once per configuration and reused.

What it buys, measured
----------------------
Sparse realizations steer the operator row in different directions, so their
average shrinks in noise norm (triangle inequality) while the signal term, which
integrates over the same anatomy, does not. Measured against a dense 0.20 mm
grid standing in for continuous truth, at 160 sources and K=100: median SNR gain
**1.14x**, auditory ~1.20x. K converges by 100 -- K=200 and K=400 are identical
-- and 80 sources per realization is past the cliff, where parcels start dropping
out of realizations entirely.

Density is not what leaks
-------------------------
Parcel leakage is flat at 29-30% across a 10x range of source counts, so the
deployed density buys parcel *occupancy*, not resolution. That is why sparse
realizations cost nothing to trade away: many sparse grids give the coverage of a
dense one with the conditioning of a sparse one.

Degenerate parcels get worse, and the report says so
----------------------------------------------------
Parcels that are near-collinear with another parcel are *harmed*. The olfactory
bulbs correlate at r = 0.9955 in sensor space, so the inverse splits their shared
signal arbitrarily and sparse placements tip that split at random: individual
gains swing 0.73-1.14x with the seed and which side suffers flips, while the pair
taken together is stable at 1.03-1.28x. That is a property of the degenerate
*pair*, not of either parcel, so :func:`build_roi_operator` reports per-parcel
gain alongside a collinearity flag rather than implying a uniform benefit.

Draws can cancel each other, and alignment is opt-in
---------------------------------------------------
Each draw's parcel row carries an arbitrary sign: a fixed-orientation source's
row points along its normal, and a draw that happens to sample a parcel with one
or two sources inherits their sign. Summing the draws with no alignment then
cancels. Measured on the deployed allen26 surface at 48 sources per draw (surface-
evoked X54): Auditory_L/R get about one source per draw, 37% / 34% of their draws
point opposite to the final row, and the summed row keeps only 0.28 / 0.30 of the
mean single-draw norm (Cerebellum 0.68). Aligning each parcel's draws to their
first principal direction before summing raised how often a simulated auditory
source wins its own parcel from 0.19 to 0.44 (L) and 0.27 to 0.57 (R), at a cost
to Retrosplenial (0.72 to 0.59-0.63) and Motor.

``align_draws=True`` does that alignment; it is off by default so every existing
result reproduces. ``draw_coherence`` in the report -- the norm of the averaged
row over the mean single-draw norm, 1.0 when every draw agrees -- is written
either way, so the cancellation is visible whether or not it is corrected.

Three directions per free source (0.9.2)
---------------------------------------
Before 0.9.2 a free-orientation pool (shell, Cartesian)
was collapsed to one column per source, its dominant leadfield direction, so a
dipole at any other orientation was read only through its projection on that
one. ``n_comp`` keeps all three: each draw solves the three columns of every
free source, standardises each source by its 3x3 sLORETA resolution block (the
form the fixed-grid inverse uses since 0.9.1), and a parcel's row becomes a
3 x n_channels block, the mean of its members' standardised blocks in the head's
x/y/z frame. Because the three components are a vector in a common frame, the
mean needs no sign alignment and draws do not cancel through sign; ``combine``
and ``align_draws`` act only on one-column parcels.

Re-measured on four FORGE subjects with head-model error and recorded noise
(validation-tests ``mc_directions_2026-11/REPORT.md``, 2026-11-17): top-1
correct parcel 43% against 9% for the collapse with no noise, 21-26% against
7-8% at SNR 3, both near chance at SNR 1. Sources at a normal-fixed orientation
(the anatomical surface) keep their one column and
are computed exactly as before.

This path is ROI-only by construction. There is no vertex-level output to give,
because no single grid is ever solved.
"""
from __future__ import annotations

import numpy as np

from .roi_combine import DEFAULT_COMBINE_MODE, combine_sources

__all__ = ["farthest_point_sample", "build_roi_operator", "align_draw_signs",
           "dominant_columns", "parcel_readouts", "parcel_leadfield_directions",
           "parcel_member_readouts", "check_monte_carlo_readout",
           "DIRECTIONS_CHOICES", "READOUT_CHOICES"]

#: ``source_space.monte_carlo.directions``: 'three' keeps every free source's three
#: leadfield columns (0.9.2 default); 'dominant' collapses each to its dominant
#: direction, as every release before 0.9.2 did, and reproduces those runs.
DIRECTIONS_CHOICES = ("three", "dominant")
DIRECTIONS_TAG = "three-direction-block-v1"
LEGACY_DIRECTIONS_TAG = "dominant-direction-legacy"
DIRECTIONS_FILE = "step6_mc_directions.json"

#: ``source_space.monte_carlo.readout``: how a three-direction parcel's magnitude series is read out.
#: 'mean_of_norms' (default from 0.9.13; decided 2026-11-20): per draw, the mean over the
#: parcel's drawn members of each member's own |W_m y|; mean over draws. 'vector_mean' (every release
#: from 0.9.2 to 0.9.12): the norm of the averaged parcel 3-vector, |mean_draws mean_members W_m y|,
#: whose members' differently oriented estimates partly cancel in spread-out parcels
#: (reports/no_scalp_2026-11/diag/README.md, sections 2 and 4).
READOUT_CHOICES = ("mean_of_norms", "vector_mean")
DEFAULT_READOUT = "mean_of_norms"
#: Debiased power's baseline must hold at least this many samples (epochs x baseline samples) per
#: channel, so each entry of the noise covariance is an average over at least that many products.
DEBIASED_MIN_SAMPLES_PER_CHANNEL = 10

DEFAULT_N_SOURCES = 160
DEFAULT_K = 100
DEFAULT_SEED = 20260821


def farthest_point_sample(positions_mm, n_take, seed):
    """A well-spaced realization of ``n_take`` sources, different per seed.

    Farthest-point rather than uniform-random: a random subset is clumpy, which
    is not a fair stand-in for "a different grid at the same density". Starting
    vertex is seeded, everything after it is deterministic.
    """
    positions_mm = np.asarray(positions_mm, dtype=float)
    m = len(positions_mm)
    if n_take > m:
        raise ValueError(f"cannot take {n_take} sources from a pool of {m}")
    rng = np.random.default_rng(seed)
    first = int(rng.integers(m))
    chosen = [first]
    d = np.linalg.norm(positions_mm - positions_mm[first], axis=1)
    for _ in range(n_take - 1):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        np.minimum(d, np.linalg.norm(positions_mm - positions_mm[nxt], axis=1), out=d)
    return np.sort(np.asarray(chosen))


def dominant_columns(G3):
    """Collapse a free-orientation leadfield (n_ch, 3n) to one column per source.

    The largest left singular vector of each source's three columns, scaled by
    its singular value: the collapse every Monte Carlo pool used before 0.9.2,
    kept for ``directions: dominant`` and for the collinearity check.
    """
    G3 = np.asarray(G3)
    n_pool = G3.shape[1] // 3
    cols = []
    for i in range(n_pool):
        blk = G3[:, 3 * i:3 * i + 3]
        u, s, _ = np.linalg.svd(blk, full_matrices=False)
        cols.append(u[:, 0] * s[0])
    return np.column_stack(cols)


def _column_index(n_comp):
    """Leadfield columns of each pool source, for per-source widths ``n_comp``."""
    n_comp = np.asarray(n_comp, dtype=int)
    if not np.isin(n_comp, (1, 3)).all():
        raise ValueError("n_comp must be 1 or 3 per source")
    start = np.concatenate([[0], np.cumsum(n_comp)[:-1]])
    return [np.arange(a, a + d) for a, d in zip(start, n_comp)]


def _draw_solution(G_pool, cols_of, n_comp, idx, labels, lambda2):
    """One draw's standardised estimator and its parcels' members.

    Returns ``(W, local, width, members)``: ``W`` (sum of widths, n_channels), the drawn sources'
    rows, each source standardised (a one-column source by its scalar resolution, a three-column
    source by the inverse square root of its 3x3 resolution block); ``local[b]`` the rows of drawn
    source ``b``; ``width`` its column count; ``members`` {parcel -> drawn-source positions}.
    """
    from ..steps.inverse_solution import _sloreta_block

    cols = np.concatenate([cols_of[i] for i in idx])
    Gs = G_pool[:, cols]
    GGT = Gs @ Gs.T
    reg = lambda2 * np.trace(GGT) / Gs.shape[0]
    W = Gs.T @ np.linalg.inv(GGT + reg * np.eye(Gs.shape[0]))
    width = np.asarray(n_comp)[idx]
    local = np.split(np.arange(len(cols)), np.cumsum(width)[:-1])
    one = np.concatenate([c for c, d in zip(local, width) if d == 1] or [np.zeros(0, int)])
    three = np.concatenate([c for c, d in zip(local, width) if d == 3] or [np.zeros(0, int)])
    if len(one):
        W[one] = W[one] / np.sqrt(np.sum(W[one] * Gs[:, one].T, axis=1))[:, None]
    if len(three):
        W[three] = _sloreta_block(W[three], Gs[:, three], len(three) // 3)
    members: dict[str, list[int]] = {}
    for b, pool_idx in enumerate(idx):
        name = labels[pool_idx]
        if name:
            members.setdefault(name, []).append(b)
    return W, local, width, members


def _parcel_blocks(G_pool, cols_of, n_comp, idx, labels, lambda2, combine=DEFAULT_COMBINE_MODE):
    """One draw's ROI operator with per-source widths: {parcel -> (d, n_channels)}.

    Solves every column of the drawn sources together, then standardises each
    source: a one-column source by its scalar resolution (as :func:`_parcel_rows`),
    a three-column source by the inverse square root of its 3x3 resolution block
    (``steps.inverse_solution._sloreta_block``). A three-direction parcel is the
    plain mean of its members' blocks; a one-direction parcel is merged by
    ``combine``. A parcel mixing the two widths is refused.
    """
    W, local, width, members = _draw_solution(G_pool, cols_of, n_comp, idx, labels, lambda2)
    out = {}
    for p, m in members.items():
        widths = set(width[m].tolist())
        if len(widths) > 1:
            raise ValueError(f"parcel {p} mixes one- and three-direction sources")
        if widths == {3}:
            out[p] = np.mean([W[local[b]] for b in m], axis=0)
        else:
            out[p] = combine_sources(W[np.concatenate([local[b] for b in m])], combine)[None, :]
    return out


def _parcel_rows(G_pool, idx, labels, lambda2, combine=DEFAULT_COMBINE_MODE):
    """One realization's ROI operator: {parcel -> row of length n_channels}.

    ``combine`` selects how a parcel's member rows are merged; see
    :mod:`source_localization.source_space.roi_combine`.
    """
    Gs = G_pool[:, idx]
    GGT = Gs @ Gs.T
    reg = lambda2 * np.trace(GGT) / Gs.shape[0]
    W = Gs.T @ np.linalg.inv(GGT + reg * np.eye(Gs.shape[0]))
    # sLORETA normalisation, per source, before parcel averaging
    W = W / np.sqrt(np.sum(W * Gs.T, axis=1))[:, None]
    members: dict[str, list[int]] = {}
    for local, pool_idx in enumerate(idx):
        name = labels[pool_idx]
        if name:
            members.setdefault(name, []).append(local)
    return {p: combine_sources(W[m, :], combine) for p, m in members.items()}


def align_draw_signs(rows):
    """Flip each draw's row to agree with the draws' first principal direction.

    ``rows`` is ``(n_draws, n_channels)``, one parcel's row from each draw that
    sampled it. Returns the rows with signs flipped so they no longer cancel when
    summed. The result is anchored to the plain sum, so the aligned row never
    comes out globally negated relative to the unaligned one -- the same
    convention :mod:`source_localization.source_space.roi_combine` uses.
    """
    rows = np.asarray(rows, dtype=float)
    if len(rows) < 2:
        return rows
    u = np.linalg.svd(rows, full_matrices=False)[2][0]
    s = np.sign(rows @ u)
    s[s == 0] = 1.0
    aligned = rows * s[:, None]
    if aligned.sum(axis=0) @ rows.sum(axis=0) < 0:
        aligned = -aligned
    return aligned


def build_roi_operator(G_pool, positions_mm, labels, *, n_sources=DEFAULT_N_SOURCES,
                       k=DEFAULT_K, seed=DEFAULT_SEED, lambda2=1.0,
                       collinear_threshold=0.99,
                       combine=DEFAULT_COMBINE_MODE,
                       align_draws=False, strata=None, n_comp=None):
    """Average the ROI operators of ``k`` sparse realizations.

    Parameters
    ----------
    G_pool : ndarray, (n_channels, n_pool)
        Fixed-orientation leadfield of a dense pool the realizations draw from.
    positions_mm : ndarray, (n_pool, 3)
    labels : sequence of str or None, length n_pool
        Parcel of each pool source; None for unlabelled, which never enters.
    n_sources, k, seed : realization size, count, and RNG seed.
    lambda2 : regularisation, matching the deployed inverse.
    collinear_threshold : |r| above which two parcel topographies are called
        degenerate, and their individual gains flagged as unreliable.
    combine : how each realization's member rows are merged into a parcel row
        ('mean', 'mean_flip', 'pca_flip'); see
        :mod:`source_localization.source_space.roi_combine`.
    align_draws : flip each parcel's per-draw rows to a common sign before
        summing (:func:`align_draw_signs`). Off by default; see the module
        docstring for why draws cancel without it.
    strata : sequence of (pool_indices, n_take), optional
        Draw each stratum separately -- ``n_take`` farthest-point sources from
        ``pool_indices``, with the same seed per draw -- and solve them together.
        ``n_sources`` is then ignored. Written for the hybrid source space
        (withdrawn in 0.9.3), so its surface part drew exactly what a
        surface-only pool would draw; no pipeline path passes it now. None
        (default) draws from the whole pool at once.
    n_comp : sequence of int (1 or 3), length n_pool, optional
        Leadfield columns per pool source, ``G_pool``'s columns concatenated in
        source order. None (default): one column each, the path every release
        before 0.9.2 took, bit for bit. Given, three-column sources are solved
        and standardised as 3x3 blocks (module docstring), and the operator is
        returned as ``(n_parcels, 3, n_channels)``: a one-direction parcel's row
        in slot 0 with zeros below it. Read it with :func:`parcel_readouts`.

    Returns
    -------
    operator : ndarray, (n_parcels, n_channels)   -- apply to sensor data
    parcels : list of str                          -- row order of `operator`
    report : dict with per-parcel `gain`, `n_realizations`, `coverage`,
        `collinear_with`, `draw_coherence` and `draws_aligned`
    """
    G_pool = np.asarray(G_pool, dtype=float)
    labels = list(labels)
    if n_comp is not None:
        return _build_block_operator(
            G_pool, positions_mm, labels, n_comp, n_sources=n_sources, k=k, seed=seed,
            lambda2=lambda2, collinear_threshold=collinear_threshold, combine=combine,
            align_draws=align_draws, strata=strata)
    if len(labels) != G_pool.shape[1]:
        raise ValueError("labels must have one entry per pool source")

    own: dict[str, list[int]] = {}
    for i, name in enumerate(labels):
        if name:
            own.setdefault(name, []).append(i)

    draws: dict[str, list[np.ndarray]] = {}
    single_snr: dict[str, list[float]] = {}
    positions_mm = np.asarray(positions_mm, dtype=float)
    if strata is not None:
        strata = [(np.asarray(ix, dtype=int), int(n)) for ix, n in strata]
        flat = np.concatenate([ix for ix, _ in strata])
        if len(np.unique(flat)) != len(flat):
            raise ValueError("strata overlap: a pool source is in more than one")
    for j in range(k):
        if strata is None:
            idx = farthest_point_sample(positions_mm, n_sources, seed + j)
        else:
            idx = np.sort(np.concatenate([
                ix[farthest_point_sample(positions_mm[ix], n, seed + j)] for ix, n in strata]))
        for p, row in _parcel_rows(G_pool, idx, labels, lambda2, combine).items():
            draws.setdefault(p, []).append(row)
            c = row @ G_pool
            single_snr.setdefault(p, []).append(
                float(np.linalg.norm(c[own[p]]) / np.linalg.norm(row)))

    counts = {p: len(r) for p, r in draws.items()}
    # How much the draws cancel: norm of the averaged row over the mean single-draw
    # norm, before any alignment. 1.0 when every draw agrees.
    coherence = {p: float(np.linalg.norm(np.sum(r, axis=0) / len(r))
                          / np.mean(np.linalg.norm(r, axis=1)))
                 for p, r in draws.items()}
    total = {p: (align_draw_signs(r) if align_draws else np.asarray(r)).sum(axis=0)
             for p, r in draws.items()}

    parcels = sorted(total)
    # Divide by k, not by counts[p].
    #
    # counts[p] is the number of draws *that parcel* was sampled in, and it is
    # not the same for every parcel: a small parcel can enter only a handful of
    # draws. Normalising each parcel by its own count leaves a parcel drawn once
    # as an unaveraged single-draw row, while a parcel drawn k times becomes an
    # average whose norm is reduced by cancellation across draws. Row scales are
    # then not comparable between parcels, and the rarest parcel carries the
    # largest row.
    #
    # Measured on the deployed allen32 chirp surface run (n=160, k=100):
    # Hippocampus_Post_R (id 23; Hippocampus_Ant_R before 0.8.1) appeared in
    # 1 of 100 draws against 83-100 for every other parcel, and its row norm
    # was 2.6x the next largest -- enough to win the argmax for nearly every
    # simulated source.
    #
    # Dividing by k is the estimator the docstring describes: a mean over
    # placements, in which a placement that never sampled the parcel contributes
    # nothing to it. Parcels present in every draw are unchanged; rare parcels
    # shrink toward zero, so row scale now reflects how reliably the parcel was
    # sampled at all. `coverage` in the report makes that explicit.
    operator = np.vstack([total[p] / k for p in parcels])

    # Degeneracy: a parcel whose topography is near-collinear with another's has
    # no stable individual solution, so its per-parcel gain is not meaningful.
    topo = {p: (lambda v: v / np.linalg.norm(v))(G_pool[:, own[p]].mean(axis=1))
            for p in parcels}
    report: dict[str, dict] = {}
    for i, p in enumerate(parcels):
        c = operator[i] @ G_pool
        avg = float(np.linalg.norm(c[own[p]]) / np.linalg.norm(operator[i]))
        partner, best = None, 0.0
        for q in parcels:
            if q == p:
                continue
            r = abs(float(topo[p] @ topo[q]))
            if r > best:
                best, partner = r, q
        report[p] = {
            "gain": avg / float(np.mean(single_snr[p])),
            "n_realizations": counts[p],
            # Fraction of draws that sampled this parcel at all. Below ~1.0 the
            # parcel's row is an average over fewer placements than the others,
            # and its amplitude is scaled down to match; a parcel at 0.01 has
            # essentially no estimate and should not be read as a quiet source.
            "coverage": counts[p] / k,
            "max_collinearity": best,
            "collinear_with": partner if best >= collinear_threshold else None,
            # Below ~0.5 the draws largely cancel (surface-evoked X54); the
            # operator row is then much weaker than any one draw's.
            "draw_coherence": coherence[p],
            "draws_aligned": bool(align_draws),
        }

    sparse = [(p, report[p]["coverage"]) for p in parcels
              if report[p]["coverage"] < 0.5]
    if sparse:
        print(f"    ⚠️  {len(sparse)} parcel(s) sampled in under half the "
              f"draws; their rows are scaled down accordingly and should not "
              f"be compared as amplitudes:")
        for p, cov in sorted(sparse, key=lambda t: t[1]):
            print(f"          {p} ({cov:.0%} of draws)")

    return operator, parcels, report


def _draw_indices(positions_mm, n_sources, seed, j, strata):
    if strata is None:
        return farthest_point_sample(positions_mm, n_sources, seed + j)
    return np.sort(np.concatenate([
        ix[farthest_point_sample(positions_mm[ix], n, seed + j)] for ix, n in strata]))


def _build_block_operator(G_pool, positions_mm, labels, n_comp, *, n_sources, k, seed, lambda2,
                          collinear_threshold, combine, align_draws, strata):
    """:func:`build_roi_operator` with per-source widths. Same estimator, same report keys.

    Gains and coherence use Frobenius norms over a parcel's rows, which for a
    one-direction parcel are the vector norms the one-column path uses.
    """
    n_comp = np.asarray(n_comp, dtype=int)
    if len(labels) != len(n_comp):
        raise ValueError("labels must have one entry per pool source")
    if G_pool.shape[1] != int(n_comp.sum()):
        raise ValueError(f"G_pool has {G_pool.shape[1]} columns, n_comp sums to {int(n_comp.sum())}")
    cols_of = _column_index(n_comp)
    positions_mm = np.asarray(positions_mm, dtype=float)
    if strata is not None:
        strata = [(np.asarray(ix, dtype=int), int(n)) for ix, n in strata]
        flat = np.concatenate([ix for ix, _ in strata])
        if len(np.unique(flat)) != len(flat):
            raise ValueError("strata overlap: a pool source is in more than one")

    own: dict[str, np.ndarray] = {}
    for i, name in enumerate(labels):
        if name:
            own.setdefault(name, []).append(i)
    own_cols = {p: np.concatenate([cols_of[i] for i in ix]) for p, ix in own.items()}
    G_own = {p: G_pool[:, c] for p, c in own_cols.items()}      # only these enter the gains

    draws: dict[str, list[np.ndarray]] = {}
    single_snr: dict[str, list[float]] = {}
    for j in range(k):
        idx = _draw_indices(positions_mm, n_sources, seed, j, strata)
        for p, blk in _parcel_blocks(G_pool, cols_of, n_comp, idx, labels, lambda2, combine).items():
            draws.setdefault(p, []).append(blk)
            single_snr.setdefault(p, []).append(
                float(np.linalg.norm(blk @ G_own[p]) / np.linalg.norm(blk)))

    counts = {p: len(r) for p, r in draws.items()}
    coherence = {p: float(np.linalg.norm(np.sum(r, axis=0) / len(r))
                          / np.mean([np.linalg.norm(b) for b in r]))
                 for p, r in draws.items()}
    dims = {p: r[0].shape[0] for p, r in draws.items()}
    total = {}
    for p, r in draws.items():
        if dims[p] == 1 and align_draws:
            total[p] = align_draw_signs(np.vstack(r)).sum(axis=0)[None, :]
        else:
            total[p] = np.sum(r, axis=0)

    parcels = sorted(total)
    n_ch = G_pool.shape[0]
    operator = np.zeros((len(parcels), 3, n_ch))
    for i, p in enumerate(parcels):
        operator[i, :dims[p]] = total[p] / k              # divide by k: see build_roi_operator

    # Collinearity from the one-column collapse, so a parcel's flag is the same
    # whichever directions setting built the operator.
    G1 = np.empty((n_ch, len(n_comp)))
    for i, c in enumerate(cols_of):
        G1[:, i] = G_pool[:, c[0]] if len(c) == 1 else dominant_columns(G_pool[:, c])[:, 0]
    topo = {p: (lambda v: v / np.linalg.norm(v))(G1[:, own[p]].mean(axis=1)) for p in parcels}
    report: dict[str, dict] = {}
    for i, p in enumerate(parcels):
        M = operator[i, :dims[p]]
        avg = float(np.linalg.norm(M @ G_own[p]) / np.linalg.norm(M))
        partner, best = None, 0.0
        for q in parcels:
            if q == p:
                continue
            r = abs(float(topo[p] @ topo[q]))
            if r > best:
                best, partner = r, q
        report[p] = {
            "gain": avg / float(np.mean(single_snr[p])),
            "n_realizations": counts[p],
            "coverage": counts[p] / k,
            "max_collinearity": best,
            "collinear_with": partner if best >= collinear_threshold else None,
            "draw_coherence": coherence[p],
            "draws_aligned": bool(align_draws and dims[p] == 1),
            "n_directions": int(dims[p]),
        }

    sparse = [(p, report[p]["coverage"]) for p in parcels if report[p]["coverage"] < 0.5]
    if sparse:
        print(f"    ⚠️  {len(sparse)} parcel(s) sampled in under half the "
              f"draws; their rows are scaled down accordingly and should not "
              f"be compared as amplitudes:")
        for p, cov in sorted(sparse, key=lambda t: t[1]):
            print(f"          {p} ({cov:.0%} of draws)")
    return operator, parcels, report


def parcel_leadfield_directions(G_pool, n_comp, labels, parcels):
    """Each three-direction parcel's dominant leadfield direction, a unit 3-vector in the head frame.

    The top eigenvector of ``sum_i G_i^T G_i`` over the parcel's pool sources: the
    orientation along which a dipole there, at any member position, is most visible
    to the array. Dorsal sign (positive z; positive component sum when z is ~0).
    It depends on montage and head model only, like ``inverse.signed_orientation:
    leadfield`` on the fixed grid. None for a one-direction parcel.
    """
    n_comp = np.asarray(n_comp, dtype=int)
    cols_of = _column_index(n_comp)
    labels = list(labels)
    out = []
    for p in parcels:
        ix = [i for i, x in enumerate(labels) if x == p]
        if not ix or n_comp[ix[0]] != 3:
            out.append(None)
            continue
        A = sum(G_pool[:, cols_of[i]].T @ G_pool[:, cols_of[i]] for i in ix)
        d = np.linalg.eigh(A)[1][:, -1]
        anchor = d[2] if abs(d[2]) > 1e-6 else d.sum()
        out.append(-d if anchor < 0 else d)
    return out


def parcel_readouts(operator, directions):
    """Signed rows for a block operator: one fixed head-frame direction per parcel.

    ``operator`` is ``(n_parcels, 3, n_channels)`` from :func:`build_roi_operator`
    with ``n_comp``; ``directions`` one unit 3-vector per parcel, or None for a
    one-direction parcel, whose row is returned unchanged
    (:func:`parcel_leadfield_directions` gives them).

    The signed row is ``d @ M``: the parcel's 3-vector estimate read along ``d``.
    The magnitude readout needs nothing from here: it is the norm over axis 1 of
    ``operator @ data``, taken per sample, after the operator is applied.

    Why the leadfield direction and not the operator's own top singular vector:
    measured on the FORGE shell pool (allen26, 160 x 100), the operator's top
    direction is near-orthogonal to the leadfield's (median |cos| 0.14), because
    the inverse amplifies most what the array sees least. Read along it, a
    noise-free source of random orientation keeps 25% of its 3-vector energy
    (median over parcels; below the 33% of a random direction), against 42% along
    the leadfield direction and 45% for the best fixed direction per parcel.

    Returns ``rows (n_parcels, n_channels)``.
    """
    operator = np.asarray(operator, dtype=float)
    return np.vstack([M[0] if d is None else np.asarray(d) @ M for M, d in zip(operator, directions)])


def parcel_member_readouts(G_pool, positions_mm, labels, parcels, data, *, n_comp=None,
                           n_sources=DEFAULT_N_SOURCES, k=DEFAULT_K, seed=DEFAULT_SEED,
                           lambda2=1.0 / 9.0, strata=None, norms=True, noise_cov=None,
                           chunk_samples=1000):
    """Readouts that need each drawn member's own estimate, not the averaged operator.

    The same draws as :func:`build_roi_operator` (``farthest_point_sample(seed + j)``, the same
    per-source standardisation), applied to ``data`` (n_channels, n_samples) draw by draw, in chunks
    of ``chunk_samples`` samples so memory stays at (drawn rows x chunk). Nonlinear in the data, so
    unlike the operator it cannot be averaged first and applied once. The 1000-sample default keeps a
    chunk's estimate (480 x 1000 doubles at 160 three-direction sources) in cache: on sub-914 it ran
    3.4x faster than 20000 with the other changes, which are a parcel-membership matrix instead of a
    loop over parcels and, when every drawn source has the same width, a reshape instead of
    ``np.add.reduceat`` (2026-11-19; results equal to 4e-16 relative).

    norms : per sample, ``(1/k) sum_draws mean_{m in parcel, drawn} |W_m y|`` -- the
        ``readout: mean_of_norms`` magnitude. ``|.|`` is the norm of a three-column member's
        3-vector, the absolute value of a one-column member's estimate.
    noise_cov : (n_channels, n_channels), optional. Then also the debiased member power per
        sample, ``(1/k) sum_draws mean_m (|W_m y|^2 - tr(W_m C W_m'))``: the noise term has
        expectation zero, so averaged over samples (epochs) it converges to the sources' own power.

    Divided by ``k``, not by the draws that sampled the parcel, as the operator is: a parcel
    sampled in few draws is scaled down by its coverage.

    Returns ``{'mean_of_norms': (n_parcels, n_samples) or None, 'debiased_power': ... or None}``.
    """
    G_pool = np.asarray(G_pool, dtype=float)
    labels = list(labels)
    data = np.asarray(data, dtype=float)
    n_pool = len(labels)
    n_comp = np.ones(n_pool, dtype=int) if n_comp is None else np.asarray(n_comp, dtype=int)
    if G_pool.shape[1] != int(n_comp.sum()):
        raise ValueError(f"G_pool has {G_pool.shape[1]} columns, n_comp sums to {int(n_comp.sum())}")
    if data.shape[0] != G_pool.shape[0]:
        raise ValueError(f"data has {data.shape[0]} channels, the leadfield {G_pool.shape[0]}")
    cols_of = _column_index(n_comp)
    positions_mm = np.asarray(positions_mm, dtype=float)
    if strata is not None:
        strata = [(np.asarray(ix, dtype=int), int(n)) for ix, n in strata]
    pidx = {p: i for i, p in enumerate(parcels)}
    T = data.shape[1]
    out_norm = np.zeros((len(parcels), T)) if norms else None
    out_pow = np.zeros((len(parcels), T)) if noise_cov is not None else None
    C = None if noise_cov is None else np.asarray(noise_cov, dtype=float)
    chunk_samples = max(1, int(chunk_samples))
    for j in range(k):
        idx = _draw_indices(positions_mm, n_sources, seed, j, strata)
        W, local, width, members = _draw_solution(G_pool, cols_of, n_comp, idx, labels, lambda2)
        nb = len(idx)
        # A[i, b] = 1/|members of parcel i| for each drawn member b: the parcel mean is one product.
        A = np.zeros((len(parcels), nb))
        for p, m in members.items():
            if p in pidx:
                A[pidx[p], m] = 1.0 / len(m)
        if C is not None:
            npow = np.array([float(np.trace(W[local[b]] @ C @ W[local[b]].T)) for b in range(nb)])
            noise_term = (A @ npow)[:, None]
        w0 = int(width[0])
        same = bool((width == w0).all())
        starts = np.cumsum(np.concatenate([[0], width[:-1]]))
        for t0 in range(0, T, chunk_samples):
            sl = slice(t0, min(T, t0 + chunk_samples))
            S = W @ data[:, sl]
            # Power per drawn source: summed squares over its rows.
            if same and w0 == 1:
                pw = np.square(S, out=S)
            elif same:
                S3 = S.reshape(nb, w0, -1)
                pw = np.einsum('nwt,nwt->nt', S3, S3)
            else:
                pw = np.add.reduceat(np.square(S, out=S), starts, axis=0)
            if out_pow is not None:
                out_pow[:, sl] += A @ pw
                out_pow[:, sl] -= noise_term
            if out_norm is not None:                      # last use of pw: the root can overwrite it
                out_norm[:, sl] += A @ np.sqrt(pw, out=pw)
    return {'mean_of_norms': None if out_norm is None else out_norm / k,
            'debiased_power': None if out_pow is None else out_pow / k}


def check_monte_carlo_readout(config) -> None:
    """``source_space.monte_carlo.readout`` and ``.debiased_power``, checked when the configuration is read.

    Debiased power is refused unless Monte Carlo sampling is on and it has a pre-stimulus baseline
    window ``[tmin, tmax]`` with ``tmin < tmax <= 0`` (seconds): it subtracts the noise power estimated
    there, so it needs a noise-only segment before each epoch's stimulus. Resting-state data have none.
    """
    ss = (config.get('source_space') or {}) if hasattr(config, 'get') else {}
    mc = ss.get('monte_carlo') or {}
    readout = mc.get('readout', DEFAULT_READOUT)
    if readout not in READOUT_CHOICES:
        raise ValueError(f"source_space.monte_carlo.readout must be one of {READOUT_CHOICES}, got {readout!r}")
    dp = mc.get('debiased_power')
    if dp is None:
        return
    if not isinstance(dp, dict):
        raise ValueError("source_space.monte_carlo.debiased_power must be a mapping "
                         "{enabled: true/false, baseline: [tmin, tmax]}")
    enabled = dp.get('enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError(f"source_space.monte_carlo.debiased_power.enabled must be true or false, not {enabled!r}")
    if not enabled:
        return
    sampling = ss.get('source_sampling') or 'fixed'
    if sampling != 'monte_carlo':
        raise ValueError(f"source_space.monte_carlo.debiased_power is a Monte Carlo output; source_sampling is "
                         f"{sampling} (set source_sampling: monte_carlo, or disable it)")
    base = dp.get('baseline')
    ok = (isinstance(base, (list, tuple)) and len(base) == 2
          and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in base))
    if not ok or not base[0] < base[1] <= 0:
        raise ValueError("source_space.monte_carlo.debiased_power.baseline must be a pre-stimulus window "
                         f"[tmin, tmax] in seconds with tmin < tmax <= 0, got {base!r}: the noise covariance "
                         "is estimated there, so it must hold no stimulus-locked signal (debiased power is "
                         "not defined for resting-state data, which have no noise-only segment)")
