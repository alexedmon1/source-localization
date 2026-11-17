"""config_resolved.yaml pins the files a run read, not just their package-relative names.

Relative ``inputs:`` paths resolve against the package directory, which on an
editable install is the live working tree: the same path names different
content depending on the checked-out commit (source-analytics' roi_categories
read was the case that surfaced this). The record must carry absolute paths,
hashes and the tree's commit.
"""
import hashlib
from pathlib import Path

import yaml

from source_localization import Pipeline
from source_localization.pipeline import _PACKAGE_DIR, _input_file_records


def _write(tmp_path, preset, **kw):
    pipe = Pipeline.from_preset(preset, **kw)
    (tmp_path / "data").mkdir()
    pipe._write_resolved_config(tmp_path)
    return yaml.safe_load((tmp_path / "data" / "config_resolved.yaml").read_text())


def test_every_atlas_input_is_pinned_by_absolute_path_and_sha256(tmp_path):
    rec = _write(tmp_path, "shell_ellipsoid", atlas="allen32")
    inputs = rec["config"]["inputs"]
    files = rec["input_files"]
    for key in ("brain_labels", "roi_mapping", "roi_categories", "brain_mask",
                "brain_volume", "electrodes_csv"):
        assert key in files, key
        path = Path(files[key]["path"])
        assert path.is_absolute() and files[key]["exists"]
        assert path == (_PACKAGE_DIR / inputs[key]).resolve()
        assert files[key]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert files[key]["bytes"] == path.stat().st_size
    # the config block itself is unchanged: readers keep using rec["config"]
    assert inputs["roi_categories"] == "data/atlas/allen/roi_categories.yaml"


def test_source_tree_state_is_recorded(tmp_path):
    tree = _write(tmp_path, "shell_ellipsoid")["source_tree"]
    assert Path(tree["package_dir"]) == _PACKAGE_DIR
    # in this repository the tree is a git checkout; elsewhere commit is None
    if tree["commit"] is not None:
        assert len(tree["commit"]) == 40 and isinstance(tree["dirty"], bool)


def test_eeg_file_is_recorded_without_hash_and_missing_files_are_marked(tmp_path):
    eeg = tmp_path / "rec.set"
    eeg.write_bytes(b"x" * 10)
    recs = _input_file_records({"eeg_file": str(eeg), "brain_labels": "data/atlas/nope.nii",
                                "full_brain_coverage": True, "roi_categories": None})
    assert recs["eeg_file"] == {"path": str(eeg.resolve()), "exists": True, "bytes": 10}
    assert recs["brain_labels"]["exists"] is False and "sha256" not in recs["brain_labels"]
    assert set(recs) == {"eeg_file", "brain_labels"}
