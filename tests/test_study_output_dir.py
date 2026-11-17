"""`study run --output-dir` creates the directory instead of refusing it.

The study config's own root still has to exist (a missing one is more likely a
typo than a request), and nothing is created when the config has other errors.
"""
from __future__ import annotations

import argparse

import pytest

import source_localization.study as study
from source_localization.cli import _run_study_command
from source_localization.study.config import StudyConfig, SubjectInfo


class _Stop(Exception):
    pass


def _config(tmp_path, eeg_exists=True):
    root = tmp_path / "root"
    root.mkdir()
    eeg = tmp_path / "a.set"
    if eeg_exists:
        eeg.touch()
    cfg = StudyConfig(name="Demo", root_dir=root, subjects=[SubjectInfo("801", eeg, group="KO")])
    return cfg.save_yaml(tmp_path / "study_config.yaml")


def _args(config_path, output_dir):
    return argparse.Namespace(study_command="run", config=str(config_path), preset=None,
                              output_dir=output_dir, verbose=False, strict_output=False,
                              force=False, jobs=1, subjects=None, skip_roi_extraction=False,
                              no_qc=True)


@pytest.fixture
def stop_before_processing(monkeypatch):
    def fake(**kwargs):
        raise _Stop(kwargs["config"].root_dir)
    monkeypatch.setattr(study, "process_study", fake)


def test_missing_output_dir_is_created(tmp_path, stop_before_processing):
    out = tmp_path / "new" / "localization"
    with pytest.raises(_Stop):
        _run_study_command(_args(_config(tmp_path), str(out)))
    assert out.is_dir()


def test_nothing_is_created_when_the_config_has_other_errors(tmp_path, stop_before_processing):
    out = tmp_path / "new"
    assert _run_study_command(_args(_config(tmp_path, eeg_exists=False), str(out))) == 1
    assert not out.exists()


def test_the_config_root_must_still_exist_without_output_dir(tmp_path):
    cfg = StudyConfig(name="Demo", root_dir=tmp_path / "absent", subjects=[])
    assert any("Root directory does not exist" in e for e in cfg.validate())
    assert not any("Root directory" in e for e in cfg.validate(require_root=False))
