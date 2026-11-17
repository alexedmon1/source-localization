"""Reading runs made with the withdrawn hybrid source space.

``source_type: hybrid`` (the anatomical surface plus a Cartesian grid over the deep
categories, Monte Carlo only) was withdrawn in 0.9.3, before it was ever published;
``methods.WITHDRAWN_SOURCE_SPACES`` says why, and a config naming it is refused when
it is built. What is left reads the forward of a finished hybrid run, which the
planted-network validation (``validation.networks.nodes``) still does: its Phase 9
reference runs are hybrid. Nothing here builds a source space.
"""

from __future__ import annotations

import mne
import numpy as np


def pool_columns(fwd, orientation="fixed"):
    """One leadfield column per source of a hybrid forward, and which part it is in.

    Surface sources take the normal component when ``orientation`` is ``fixed``;
    otherwise, and always for volume sources, the dominant direction of the
    source's three columns (largest singular vector, scaled by its singular
    value) -- the collapse the Cartesian Monte Carlo pool uses.

    Returns ``G (n_channels, n_sources)`` and a bool array, True for surface.
    """
    G3 = fwd["sol"]["data"]
    n = G3.shape[1] // 3
    if fwd["source_ori"] != mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI or G3.shape[1] != 3 * n:
        raise ValueError("pool_columns needs the free-orientation forward")
    is_surf = np.concatenate([np.full(int(s["nuse"]), s["type"] == "surf") for s in fwd["src"]])
    if len(is_surf) != n:
        raise ValueError(f"forward has {n} sources, its source space {len(is_surf)}")
    blocks = G3.reshape(G3.shape[0], n, 3)
    out = np.empty((G3.shape[0], n))
    if orientation == "fixed":
        # The normals live on the source space. A free-orientation forward's own
        # `source_nn` is the x/y/z axes repeated, not the anatomy.
        nn = np.vstack([np.asarray(s["nn"])[np.asarray(s["vertno"])] for s in fwd["src"]])
        out[:, is_surf] = np.einsum("cnk,nk->cn", blocks[:, is_surf], nn[is_surf])
        rest = ~is_surf
    elif orientation == "free":
        rest = np.ones(n, bool)
    else:
        raise ValueError(f"hybrid orientation must be fixed or free, got {orientation}")
    for i in np.flatnonzero(rest):
        u, s, _ = np.linalg.svd(blocks[:, i, :], full_matrices=False)
        out[:, i] = u[:, 0] * s[0]
    return out, is_surf
