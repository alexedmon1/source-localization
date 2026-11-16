"""Find the channels a recording carries only as interpolations of its neighbours.

eeg-preprocess removes bad channels and restores them by spherical-spline
interpolation, so every file again holds all 30 electrodes. A restored channel
is a fixed linear combination of the channels it was made from. It carries no
information of its own, but the inverse still gives it a leadfield row computed
for its own position, which pulls the estimate toward a location the signal
never came from. In FORGE, 26 of 61 recordings carry one to three such
channels, and how many differs by group (KO_HD_ICV 0/8, KO_VEH 12/18).

Two pieces of evidence are combined, and a channel is dropped only when both agree:

- **The record.** EEGLAB lists removed channels in ``EEG.chaninfo.removedchans``.
  A label there that is *also* back in ``EEG.chanlocs`` was removed and then
  restored. The record alone is not enough: a later step can change the data
  without updating it, and ``removedchans`` also lists the initial reference.
- **The data.** A channel restored by interpolation is reproduced to numerical
  precision by least squares on the other channels (relative residual ~1e-7 on
  FORGE sub-829, against >=0.19 for every real channel). That is the check.
  The rank of the ICA decomposition is *not* used: it is unrelated to
  interpolation in these files.

Each listed channel is fitted from the *unlisted* channels only, as EEGLAB's
pop_interp builds it. Otherwise a real listed channel would pass through an
interpolated one that was made partly from it. The cost is that if the record
lists a channel that is in fact real, and another listed channel was
interpolated partly from it, neither is confirmed. That case is ambiguous from
the data alone, and both channels are kept.

A listed channel that fails the residual check is kept, with a warning. An
unlisted channel that passes it is reported but kept, because the record is the
only thing that says it was interpolated rather than, for example, bridged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: Relative least-squares residual below which a channel counts as a linear
#: combination of the others. Interpolated channels sit near 1e-7, real ones above 0.19.
DEFAULT_RESIDUAL_MAX = 1e-3

MODES = ('drop', 'keep')


def _as_list(value):
    """EEGLAB struct fields arrive as a list, or as a scalar when there is one entry."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        return list(value.ravel()) if value.dtype == object or value.ndim else [value.item()]
    return [value]


def _labels(struct):
    """Channel labels from an EEGLAB chanlocs-like struct (dict of fields, or list of dicts)."""
    if struct is None:
        return []
    if isinstance(struct, dict):
        return [str(x) for x in _as_list(struct.get('labels')) if isinstance(x, str)]
    out = []
    for entry in _as_list(struct):
        lab = entry.get('labels') if isinstance(entry, dict) else None
        if isinstance(lab, str):
            out.append(lab)
    return out


def read_restored_channels(set_path):
    """Labels removed during preprocessing and restored, from an EEGLAB ``.set``.

    Returns ``(restored, removed)``: ``removed`` is everything in
    ``EEG.chaninfo.removedchans``; ``restored`` is the part of it that is back
    in ``EEG.chanlocs``. Raises if the file cannot be read as EEGLAB.
    """
    from mne.io.eeglab.eeglab import _check_load_mat

    eeg = _check_load_mat(str(set_path), None)
    chaninfo = eeg.get('chaninfo')
    removed = _labels(chaninfo.get('removedchans')) if isinstance(chaninfo, dict) else []
    present = set(_labels(eeg.get('chanlocs')))
    restored = [c for c in removed if c in present]
    return restored, removed


def linear_residuals(data, ch_names, exclude=()):
    """Relative residual of each channel as an *affine* combination of the others.

    Each channel is fitted by the other channels (less those in ``exclude``, so
    two channels interpolated from the same neighbours cannot vouch for each
    other) with weights constrained to sum to 1. Spherical-spline weights do sum
    to 1, since the spline reproduces a constant exactly, so an interpolated
    channel fits to numerical precision.

    The constraint is what makes the test work on average-referenced data.
    There every channel is exactly minus the sum of the others, so an
    unconstrained fit would pass every channel whenever a single one is listed.
    The weights of that identity sum to -(n-1), not 1, so the constraint rules
    it out. The fit is done by re-referencing to one of the regressors and
    dropping it, which turns the affine fit into an ordinary least-squares
    fit. ``data`` is (n_channels, n_samples) or (n_epochs, n_channels, n_samples).
    """
    X = np.asarray(data, dtype=float)
    if X.ndim == 3:
        X = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
    names = list(ch_names)
    excluded = set(exclude)
    out = {}
    for i, name in enumerate(names):
        others = [j for j, n in enumerate(names) if j != i and n not in excluded]
        if len(others) < 2:
            out[name] = 1.0
            continue
        ref, rest = others[0], others[1:]
        y = X[i] - X[ref]
        norm = np.linalg.norm(y)
        if norm == 0:
            out[name] = 0.0
            continue
        A = (X[rest] - X[ref]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        out[name] = float(np.linalg.norm(y - A @ coef) / norm)
    return out


def detect(inst, set_path, residual_max=DEFAULT_RESIDUAL_MAX):
    """Decide which of ``inst``'s channels are interpolated.

    Returns a JSON-serialisable report:

    - ``record``: ``'read'`` or ``'unavailable'`` (with ``record_error``)
    - ``removed``: every label in ``EEG.chaninfo.removedchans``
    - ``listed``: the removed labels that are channels of ``inst``
    - ``confirmed``: listed channels whose residual is below ``residual_max``
    - ``not_confirmed``: listed channels that carry independent signal (kept)
    - ``unlisted_dependent``: unlisted channels below ``residual_max`` (kept)
    - ``residuals``: per-channel relative residual
    """
    report = {'record': 'read', 'residual_max': float(residual_max),
              'removed': [], 'listed': [], 'confirmed': [], 'not_confirmed': [],
              'unlisted_dependent': [], 'residuals': {}}
    try:
        restored, removed = read_restored_channels(set_path)
    except Exception as e:  # not EEGLAB, or unreadable header
        report['record'] = 'unavailable'
        report['record_error'] = f"{type(e).__name__}: {e}"
        restored, removed = [], []
    names = list(inst.ch_names)
    listed = [c for c in restored if c in names]
    report['removed'] = removed
    report['listed'] = listed

    residuals = linear_residuals(inst.get_data(), names, exclude=listed)
    report['residuals'] = {k: residuals[k] for k in names}
    report['confirmed'] = [c for c in listed if residuals[c] < residual_max]
    report['not_confirmed'] = [c for c in listed if residuals[c] >= residual_max]
    report['unlisted_dependent'] = [c for c in names
                                    if c not in listed and residuals[c] < residual_max]
    return report


def write_report(path, mode, report, excluded):
    """Record what was found and what was done, next to the run's other data."""
    payload = {'mode': mode, 'excluded_channels': list(excluded), **report}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))
    return path
