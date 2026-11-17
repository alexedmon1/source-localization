"""The hybrid source space, withdrawn in 0.9.3, and what is left of it.

* A config naming ``source_type: hybrid`` is refused when it is built, by every route
  (preset file, ``--bem/--source``, the step itself), with the reason and the
  alternatives, so a run never starts.
* Finished hybrid runs stay readable: ``pool_columns`` reads their forward for the
  planted-network validation, whose Phase 9 reference runs are hybrid.
* ``build_roi_operator(strata=...)``, written for the hybrid, is generic and kept.
"""

from __future__ import annotations

import mne
import numpy as np
import pytest

from source_localization import Pipeline
from source_localization.config import Config
from source_localization.methods import SOURCE_SPACES, WITHDRAWN_SOURCE_SPACES
from source_localization.source_space import hybrid, realizations
from source_localization.source_space.realizations import (
    build_roi_operator, farthest_point_sample)


class TestWithdrawn:
    def _cfg(self):
        cfg = Config.from_preset("ellipsoid_cartesian").to_dict()
        cfg["pipeline"]["source_type"] = "hybrid"
        return cfg

    def test_a_config_naming_it_is_refused_when_built(self):
        with pytest.raises(ValueError, match="withdrawn in 0.9.3") as e:
            Config(self._cfg())
        # the alternatives, unranked, and the reason
        for name in ("surface", "cartesian", "shell", "roi_based", "look-alike", "not been measured"):
            assert name in str(e.value)

    def test_bem_source_route_is_refused(self):
        with pytest.raises(ValueError, match="withdrawn in 0.9.3"):
            Config.preset_for("ellipsoid", "hybrid")
        with pytest.raises(ValueError, match="withdrawn in 0.9.3"):
            Pipeline.from_bem_source("ellipsoid", "hybrid")

    def test_the_step_refuses_it_too(self):
        from source_localization.steps import source_space
        cfg = Config.from_preset("ellipsoid_cartesian").to_dict()
        cfg["pipeline"]["source_type"] = "hybrid"          # bypassing Config, as a hand-built dict would
        with pytest.raises(ValueError, match="withdrawn in 0.9.3"):
            source_space.run(cfg, {})

    def test_no_preset_and_not_offered(self):
        from pathlib import Path
        import source_localization
        presets = Path(source_localization.__file__).parent / "config" / "presets"
        assert not list(presets.glob("*hybrid*"))
        assert "hybrid" not in SOURCE_SPACES and "hybrid" in WITHDRAWN_SOURCE_SPACES


def _fake_forward(rng, n_surf=4, n_vol=3, n_ch=6):
    G3 = rng.standard_normal((n_ch, 3 * (n_surf + n_vol)))
    nn = rng.standard_normal((n_surf, 3))
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    src = [
        {"type": "surf", "nuse": n_surf, "nn": np.vstack([nn, np.ones((2, 3))]),
         "vertno": np.arange(n_surf)},            # two unused vertices, never read
        {"type": "vol", "nuse": n_vol, "nn": np.zeros((n_vol, 3)), "vertno": np.arange(n_vol)},
    ]
    fwd = {"sol": {"data": G3}, "src": src,
           "source_ori": mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI,
           "source_nn": np.tile(np.eye(3), (n_surf + n_vol, 1))}
    return fwd, G3, nn


class TestPoolColumns:
    def test_surface_takes_the_normal_and_volume_the_dominant_direction(self):
        rng = np.random.default_rng(0)
        fwd, G3, nn = _fake_forward(rng)
        G, is_surf = hybrid.pool_columns(fwd, "fixed")
        np.testing.assert_array_equal(is_surf, [True] * 4 + [False] * 3)
        for i in range(4):
            np.testing.assert_allclose(G[:, i], G3[:, 3 * i:3 * i + 3] @ nn[i])
        for i in range(4, 7):
            u, s, _ = np.linalg.svd(G3[:, 3 * i:3 * i + 3], full_matrices=False)
            np.testing.assert_allclose(G[:, i], u[:, 0] * s[0])

    def test_free_collapses_everything(self):
        rng = np.random.default_rng(1)
        fwd, G3, _ = _fake_forward(rng)
        G, _ = hybrid.pool_columns(fwd, "free")
        for i in range(7):
            u, s, _ = np.linalg.svd(G3[:, 3 * i:3 * i + 3], full_matrices=False)
            np.testing.assert_allclose(G[:, i], u[:, 0] * s[0])

    def test_normals_come_from_the_source_space_not_source_nn(self):
        """A free forward's source_nn is the x/y/z axes; using it would be wrong."""
        rng = np.random.default_rng(2)
        fwd, G3, nn = _fake_forward(rng)
        G, _ = hybrid.pool_columns(fwd, "fixed")
        assert not np.allclose(G[:, 0], G3[:, 0])

    def test_fixed_forward_is_refused(self):
        rng = np.random.default_rng(3)
        fwd, _, _ = _fake_forward(rng)
        fwd["source_ori"] = mne.io.constants.FIFF.FIFFV_MNE_FIXED_ORI
        with pytest.raises(ValueError, match="free-orientation"):
            hybrid.pool_columns(fwd, "fixed")


def _pool(rng, n_a=300, n_b=200):
    pos = np.vstack([rng.uniform(-5, 5, (n_a, 3)), rng.uniform(-2, 2, (n_b, 3)) + [0, 0, -6]])
    G = rng.standard_normal((12, n_a + n_b))
    labels = (["A1", "A2"] * n_a)[:n_a] + (["B"] * n_b)
    return pos, G, labels


class TestStratifiedDraws:
    def _record(self, monkeypatch):
        seen = []
        orig = realizations._parcel_rows

        def spy(G_pool, idx, labels, lambda2, combine=realizations.DEFAULT_COMBINE_MODE):
            seen.append(np.array(idx))
            return orig(G_pool, idx, labels, lambda2, combine)
        monkeypatch.setattr(realizations, "_parcel_rows", spy)
        return seen

    def test_each_stratum_draws_what_it_would_draw_alone(self, monkeypatch):
        rng = np.random.default_rng(4)
        pos, G, labels = _pool(rng)
        a, b = np.arange(300), np.arange(300, 500)
        seen = self._record(monkeypatch)
        build_roi_operator(G, pos, labels, k=5, seed=11, strata=[(a, 20), (b, 7)])
        for j, idx in enumerate(seen):
            np.testing.assert_array_equal(idx[idx < 300], farthest_point_sample(pos[a], 20, 11 + j))
            np.testing.assert_array_equal(idx[idx >= 300] - 300, farthest_point_sample(pos[b], 7, 11 + j))

    def test_one_stratum_over_the_whole_pool_is_the_old_behaviour(self):
        rng = np.random.default_rng(5)
        pos, G, labels = _pool(rng)
        op0, p0, _ = build_roi_operator(G, pos, labels, n_sources=30, k=6, seed=3)
        op1, p1, _ = build_roi_operator(G, pos, labels, k=6, seed=3,
                                        strata=[(np.arange(500), 30)])
        assert p0 == p1
        np.testing.assert_array_equal(op0, op1)

    def test_overlapping_strata_raise(self):
        rng = np.random.default_rng(6)
        pos, G, labels = _pool(rng)
        with pytest.raises(ValueError, match="overlap"):
            build_roi_operator(G, pos, labels, k=2, strata=[(np.arange(300), 5), (np.arange(250, 500), 5)])
