"""An error after an epoched file is read must surface as itself (0.9.2).

The epoched path used to sit in one try whose except retried the file as raw, so a
missing registered electrode surfaced as the raw reader's complaint about an epoched file.
"""
import mne
import numpy as np
import pytest

from source_localization.steps import eeg_data


def _cfg(path):
    return {"inputs": {"eeg_file": str(path)}, "forward": {"interpolated_channels": "keep"}}


def _info(names):
    return mne.create_info(names, 250.0, "eeg")


def test_missing_electrode_in_an_epoched_file_is_reported_as_such(tmp_path, monkeypatch):
    f = tmp_path / "rec.set"
    f.write_bytes(b"")
    epochs = mne.EpochsArray(np.zeros((2, 2, 10)), _info(["E1", "E2"]), verbose=False)
    monkeypatch.setattr(mne.io, "read_epochs_eeglab", lambda *a, **k: epochs)

    def raw_reader(*a, **k):
        raise AssertionError("must not fall back to the raw reader after a successful epoch read")
    monkeypatch.setattr(mne.io, "read_raw_eeglab", raw_reader)
    with pytest.raises(Exception) as exc:
        eeg_data.run(_cfg(f), {"info": _info(["E1", "E2", "E3"])})
    assert "E3" in str(exc.value) and "Could not load" not in str(exc.value)


def test_only_a_read_failure_falls_back_and_both_errors_are_reported(tmp_path, monkeypatch):
    f = tmp_path / "rec.set"
    f.write_bytes(b"")

    def no_epochs(*a, **k):
        raise ValueError("not an epoched file")

    def no_raw(*a, **k):
        raise ValueError("not a raw file either")
    monkeypatch.setattr(mne.io, "read_epochs_eeglab", no_epochs)
    monkeypatch.setattr(mne.io, "read_raw_eeglab", no_raw)
    with pytest.raises(RuntimeError, match="not an epoched file.*not a raw file either"):
        eeg_data.run(_cfg(f), {"info": _info(["E1"])})
