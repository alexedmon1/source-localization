"""inverse.snr default 1 (from 3): decision D4, 2026-11-19 (reports/measurements_2026-11-19, audit 17a).

- Every preset sets ``inverse.snr: 1``; every reader of the key falls back to ``config.INVERSE_SNR_DEFAULT`` (1):
  the fixed inverse step, Monte Carlo, parcel-subspace, both validation runners and the run record.
- ``inverse.snr: 3`` (with the 0.9.11 head model, ``HEAD_0911``, and on fixed sampling 0.9.11's signed rule,
  ``inverse.signed_orientation: per_epoch_variance``) reproduces 0.9.11 byte for byte on all three samplings.
- The low-level functions (``apply_inverse_custom_*``, ``compute_inverse_operator``) and the pool operators
  (``build_roi_operator``, ``build_subspace_operator``) default to snr 1 / lambda2 1 too; every pipeline caller
  passes the value explicitly, so this changes only direct API calls.
- A study mixing 3 and 1 shows as mixed (``snr`` is in the study recipe).
"""
import contextlib
import copy
import hashlib
import inspect
import io
from pathlib import Path

import mne
import numpy as np
import pytest
import yaml

import reference_values as refvals
import source_localization
from source_localization import Pipeline
from source_localization.config import INVERSE_SNR_DEFAULT, Config, record_defaults

PKG = Path(source_localization.__file__).parent
REPO = PKG.parents[1]
CH = [f"E{i}" for i in range(1, 31)]

# Computed on main 3d52846 (0.9.11) by the same runs at inverse.snr 3 (digest() below), with BLAS limited to 2
# threads: the Monte Carlo and parcel-subspace sums are not bit-stable across thread counts, so the test pins 2.
# They are not bit-stable across CPUs either, whatever the thread count: REF_ENV and each mode's "values"
# (refvals.summary of the same series) were added 2026-12-01 by scripts/write_reference_values.py, run in the
# environment the hashes were measured in. tests/reference_values.py says what is checked where they cannot match.
REF_ENV = {"numpy": "2.4.3", "scipy": "1.17.1", "mne": "1.11.0"}
REF_0911 = {
    "fixed": {"sha256": "2bf0a9e792171dff49371cd7b9b86968be7238521ad0e82ededfa67f50d872e5", "values": [18.0, 13500.0, 2.569853240786551e-08, 2.57497910040894e-12, -1.2104198754414597e-09,
            1.0370059255748743e-09, 2.2879652183375153e-06, -3.2360969913752926e-08,
            1.8114467985665395e-06]},
    "parcel_subspace": {"sha256": "b5b768656ccc4e26015e54f22e83c84a8958ba7842f9b4eef911d43dc9860ede",
                        "values": [30.0, 22500.0, 2.8597838747306385e-08, 1.203527065261512e-12, -1.0109024530472031e-09,
            8.583312729777527e-10, 3.263755236953167e-06, 3.3466795580204e-08, 2.6097679934818307e-06]},
    "monte_carlo": {"sha256": "c60de318a83effdc192818d4c08b9f4088c77e1ee3e40acb79b576950f8ec900",
                    "values": [26.0, 19500.0, 2.9454486571525055e-08, -1.0118735521751244e-12, -1.1437764339991835e-09,
            1.035668648228666e-09, 3.0830001264397844e-06, 2.9001508854244327e-08, 2.45797703487377e-06]},
}
POOL = {"source_space.monte_carlo.pool_n_shells": 6, "source_space.monte_carlo.pool_points_per_shell": 200}
# 0.9.12 also changed the head model (642 -> 2562 mesh; shell_sphere electrode-centred), so reproducing 0.9.11
# takes those settings back as well as inverse.snr 3.
HEAD_0911 = {
    "sphere_cartesian": {"bem.sphere.n_vertices": 642},
    "shell_sphere": {"bem.sphere.n_vertices": 642, "bem.sphere.electrode_centered": False},
}
MODES = {
    # 0.9.14 (D6) changed the fixed-sampling signed series' default; per_epoch_variance is 0.9.11's rule.
    "fixed": ("sphere_cartesian", {"inverse.signed_orientation": "per_epoch_variance"}, "roi_extraction"),
    "parcel_subspace": ("shell_sphere", {"source_space.source_sampling": "parcel_subspace", **POOL},
                        "parcel_subspace_roi"),
    "monte_carlo": ("shell_sphere", {"source_space.source_sampling": "monte_carlo", **POOL,
                                     "source_space.monte_carlo.n_draws": 5,
                                     "source_space.monte_carlo.n_sources": 40}, "monte_carlo_roi"),
}


def digest(series):
    h = hashlib.sha256()
    for name in sorted(series):
        h.update(name.encode())
        h.update(np.ascontiguousarray(np.asarray(series[name], float)).tobytes())
    return h.hexdigest()


def check_0911(series, mode):
    """The 0.9.11 series at inverse.snr 3: the hash in the environment it was measured in, the same numbers
    to rtol 1e-6 anywhere else. A different BLAS kernel moves these sums in their last bits (~1e-12
    relative), far below the change dropping snr from 3 to 1 makes (the test below asserts it differs)."""
    refvals.check_reference(dict(REF_0911[mode], env=REF_ENV), digest=digest(series),
                            values=refvals.summary(series), rtol=1e-6, label=f"0.9.11 snr 3 {mode}")


def test_the_default_is_1():
    assert INVERSE_SNR_DEFAULT == 1.0


@pytest.mark.parametrize("path", sorted((PKG / "config" / "presets").glob("*.yaml"))
                         + sorted((REPO / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_every_preset_sets_1(path):
    assert yaml.safe_load(path.read_text())["inverse"]["snr"] == 1.0


def test_the_record_writes_the_default():
    cfg = Config.from_preset("shell_ellipsoid").to_dict()
    del cfg["inverse"]["snr"]
    record_defaults(cfg)
    assert cfg["inverse"]["snr"] == 1.0


def test_no_reader_keeps_a_literal_default():
    """Each reader goes through the constant (the behaviour is checked below); networks/nodes.py keeps 3 on purpose:
    it reads finished runs made when 3 was the default."""
    from source_localization.steps import inverse_solution, monte_carlo_roi, parcel_subspace_roi
    from source_localization.validation import batch_runner, runner
    for mod in (inverse_solution, monte_carlo_roi, parcel_subspace_roi, batch_runner, runner):
        src = inspect.getsource(mod)
        assert "'snr', 3" not in src and '"snr", 3' not in src, mod.__name__
        assert "INVERSE_SNR_DEFAULT" in src, mod.__name__


def test_the_low_level_defaults_are_1():
    from source_localization.source_space.parcel_subspace import build_subspace_operator
    from source_localization.source_space.realizations import build_roi_operator
    from source_localization.steps import inverse_solution as inv
    for f in (inv.compute_inverse_operator, inv.apply_inverse_custom_dSPM, inv.apply_inverse_custom_MNE,
              inv.apply_inverse_custom_sLORETA, inv.apply_inverse_custom_eLORETA):
        assert inspect.signature(f).parameters["snr"].default == 1.0, f.__name__
    for f in (build_roi_operator, build_subspace_operator):
        assert inspect.signature(f).parameters["lambda2"].default == 1.0, f.__name__


def test_the_validation_runners_fall_back_to_1(monkeypatch):
    from source_localization.steps import inverse_solution as inv
    from source_localization.validation.batch_runner import _min_norm_inverse
    from source_localization.validation.runner import ValidationRunner
    seen = {}
    monkeypatch.setattr(inv, "apply_inverse_custom_sLORETA",
                        lambda *a, **k: seen.update(a=a) or (np.zeros((2, 5)), np.zeros((2, 5))))
    _min_norm_inverse("sLORETA", {})("fwd", "data")
    assert seen["a"][2] == 1.0 and seen["a"][3] in (None, 1.0)           # snr; lambda2 null = 1/snr**2
    r = ValidationRunner.__new__(ValidationRunner)
    r.config = {}
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(3, 50)) * 1e-6,
                          mne.create_info(["E1", "E2", "E3"], 250.0, "eeg"), verbose=False)
    r._apply_inverse(raw, {"sol": {"row_names": ["E1", "E2", "E3"]}}, raw.info, {"method": "sLORETA"})
    assert seen["a"][2] == 1.0 and seen["a"][3] in (None, 1.0)


@pytest.fixture(scope="module")
def eeg(tmp_path_factory):
    rng = np.random.default_rng(11)
    ep = mne.EpochsArray(rng.normal(size=(3, 30, 250)) * 1e-5, mne.create_info(CH, 250.0, "eeg"), verbose=False)
    path = tmp_path_factory.mktemp("snr") / "x.set"
    mne.export.export_epochs(str(path), ep, fmt="eeglab", overwrite=True, verbose=False)
    return path


def _final_step(mode):
    from source_localization.steps import inverse_solution, monte_carlo_roi, parcel_subspace_roi, roi_extraction
    return {"fixed": (inverse_solution, roi_extraction), "parcel_subspace": (parcel_subspace_roi,),
            "monte_carlo": (monte_carlo_roi,)}[mode]


@pytest.fixture
def two_blas_threads():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        yield


@pytest.mark.parametrize("mode", list(MODES))
def test_snr_3_reproduces_0911_and_the_fallback_is_1(mode, eeg, tmp_path, two_blas_threads, monkeypatch):
    preset, ov, last = MODES[mode]
    if mode == "parcel_subspace":                    # withdrawn in 0.9.12; the code stays for finished runs
        from source_localization import methods
        monkeypatch.setattr(methods, "WITHDRAWN_SAMPLING", {})
    p = Pipeline.from_preset(preset, atlas="allen32", **{**ov, **HEAD_0911[preset], "inverse.snr": 3.0})
    with contextlib.redirect_stdout(io.StringIO()):
        p.run(eeg_file=str(eeg), output_dir=str(tmp_path / "run"))
    check_0911(p.step_outputs[last]["roi_stcs_signed"], mode)

    # Rerun the inverse (and ROI) steps on the same forward and epochs: without the key, with 1, with 3.
    steps = _final_step(mode)
    names = [m.__name__.rsplit(".", 1)[1] for m in steps]
    prev = {}
    for name, out in p.step_outputs.items():
        if name not in names:
            prev.update(out)

    def rerun(snr):
        cfg = copy.deepcopy(p.config)
        cfg["outputs"]["dir"] = str(tmp_path / f"re_{snr}")
        for sub in ("data", "figures"):
            (tmp_path / f"re_{snr}" / sub).mkdir(parents=True, exist_ok=True)
        if snr is None:
            del cfg["inverse"]["snr"]
        else:
            cfg["inverse"]["snr"] = snr
        acc = dict(prev)
        with contextlib.redirect_stdout(io.StringIO()):
            for m in steps:
                acc.update(m.run(cfg, acc))
        return acc["roi_stcs_signed"]

    three, one, no_key = rerun(3.0), rerun(1.0), rerun(None)
    check_0911(three, mode)
    # The fallback, in this same process so it holds in any environment: no key is snr 1, and 1 is a
    # different answer from 3.
    assert digest(no_key) == digest(one) != digest(three)


def test_a_study_mixing_3_and_1_is_mixed():
    from source_localization.study.results_spec import recipe
    a = {"config": {"inverse": {"method": "sLORETA", "snr": 3.0}}}
    b = {"config": {"inverse": {"method": "sLORETA", "snr": 1.0}}}
    assert recipe(a)["snr"] == 3.0 and recipe(b)["snr"] == 1.0


def test_a_null_snr_is_refused_at_configuration():
    """``inverse.snr: null`` with no lambda2 passed validation and then crashed every step on ``1 / None**2``
    (``.get`` returns the null, not the default). It is refused up front; leaving the key out gives the default."""
    with pytest.raises(ValueError, match="inverse.snr"):
        Pipeline.from_preset('roi_based_ellipsoid', **{'inverse.snr': None, 'inverse.lambda2': None})
    # With lambda2 set, snr is not used for regularisation, and this ran before: still accepted.
    Pipeline.from_preset('roi_based_ellipsoid', **{'inverse.snr': None, 'inverse.lambda2': 0.5})
