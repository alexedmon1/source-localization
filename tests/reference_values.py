"""Checking a result against numbers measured on an earlier release.

Three test modules asserted that an option reproduces a named release *byte for byte*: 0.9.11's head
model (``bem.*.n_vertices: 642``, ``bem.sphere.analytic_electrodes: raw``), ``inverse.snr: 3`` and the
Monte Carlo ``readout: vector_mean``. The references were produced by running that release's code
once, so they cannot be recomputed here; they are stored as a sha256 of the result.

A sha256 of floating-point output only holds in the environment *and on the machine* it was measured
on. Measured 2026-12-01, against the environment the references were taken in (numpy 2.4.3, scipy
1.17.1, mne 1.11.0):

- numpy 2.5 made ``np.linalg.eig`` always return complex128 (2.4 returned float64 when every
  eigenvalue was real).
- scipy 1.18 moves ``mne.make_sphere_model``'s Berg-Scherg fit, and so the analytic sphere's
  leadfield: 9.2e-5 relative on this machine, 6.1e-4 on a GitHub runner, against the rtol 1e-12 the
  test asked for.
- OpenBLAS chooses summation kernels per CPU, so the sums differ in their last bits by machine: of
  the seven hash assertions that fail on GitHub's runners, three reproduce exactly on this machine
  under the runner's own numpy 2.5.5, and one fails here that passes there.

So each reference records the environment it was measured in. ``check_reference`` asserts the hash
where that environment is the one running, and the same numbers to a stated tolerance anywhere else;
each tolerance is set from the drift measured above, orders below the change a code change makes (the
raw against projected analytic sphere, the decision these references pin, is a factor of 2.19).
Nothing is skipped: every environment checks the numbers, and one of them checks them exactly.
"""
from __future__ import annotations

import numpy as np


def packages() -> dict:
    """The versions that decide whether a stored hash can be expected to match."""
    import mne
    import scipy
    return {"numpy": np.__version__, "scipy": scipy.__version__, "mne": mne.__version__}


def summary(obj) -> np.ndarray:
    """Nine numbers that stand for an array, or for a dict of arrays keyed by name.

    Sensitive to any change a code change would make -- a different number of sources or samples, a
    different scale, a changed sign or orientation rule, a parcel's series landing on another parcel --
    and not to the last bits of a sum, which move with the BLAS kernel and the CPU. The last two are
    projections on a fixed pseudo-random vector (numpy's PCG64 stream is the same on every platform),
    which is what catches a sign flip or a reordering that leaves the norms alone.

    A dict is flattened in sorted key order, so everything passed in one call has to be the same kind
    of quantity: mixing scales (vertex coordinates with triangle indices) would leave the small one
    unchecked. Pass those as separate calls and concatenate.
    """
    arrays = ([np.asarray(obj[k], float) for k in sorted(obj)] if isinstance(obj, dict)
              else [np.asarray(obj, float)])
    flat = np.concatenate([a.ravel() for a in arrays])
    w = np.random.default_rng(0).standard_normal(flat.size)
    return np.asarray([float(len(arrays)), float(flat.size), float(np.linalg.norm(flat)),
                       float(flat.mean()), float(flat.min()), float(flat.max()),
                       float(np.abs(flat).sum()), float(flat @ w), float(np.abs(flat) @ np.abs(w))],
                      float)


def check_reference(ref: dict, *, digest: str, values: np.ndarray, rtol: float, label: str = "") -> bool:
    """Assert a result against ``ref`` as tightly as the running environment allows.

    Returns True when the exact (hash) form was checked, so a caller can say which it did.

    ``ref`` carries ``env`` (the packages it was measured with), ``sha256`` and ``values``
    (``summary()`` of the same result).
    """
    here, there = packages(), ref["env"]
    exact = here == there
    np.testing.assert_allclose(
        values, ref["values"], rtol=rtol,
        err_msg=(f"{label}: the numbers differ from the measured reference by more than rtol={rtol:g}. "
                 f"This is a real change, not environment drift ({there} measured, {here} running)."))
    if exact:
        assert digest == ref["sha256"], (
            f"{label}: the numbers match the reference to rtol={rtol:g} but not bit for bit, in the "
            f"environment the reference was measured in ({there}). A sha256 is also bound to the CPU's "
            f"BLAS kernels, so on a different machine with these versions the tolerance check above is "
            f"the one that means anything.")
    return exact
