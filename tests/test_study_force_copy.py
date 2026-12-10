"""study run --force must replace the ROI series it copies, not keep the old ones.

Before 0.9.2 the copy into roi_timeseries/ was skipped when the file existed, and
`study analyze/collect/status` read that copy first, so a forced rerun (what the
stale-forward message asks for) left the pre-fix series in place.
"""
from types import SimpleNamespace

import pytest

from source_localization.study import batch


class _FakePipeline:
    writes = ("roi_timeseries_signed.set",)

    def __init__(self, out_dir):
        self.out_dir = out_dir

    @classmethod
    def from_preset(cls, *a, **k):
        return cls(None)

    def run(self, eeg_file, output_dir, **kw):
        from pathlib import Path
        data = Path(output_dir) / "data"
        data.mkdir(parents=True, exist_ok=True)
        for name in self.writes:
            (data / name).write_text("new")


@pytest.fixture
def subject_dir(tmp_path, monkeypatch):
    import source_localization.pipeline as pl
    monkeypatch.setattr(pl, "Pipeline", _FakePipeline)
    out = tmp_path / "sub-01"
    roi = out / "roi_timeseries"
    roi.mkdir(parents=True)
    (roi / "roi_timeseries_signed.set").write_text("old")
    (roi / "roi_timeseries_magnitude.set").write_text("old")       # an earlier run wrote both
    data = out / "pipeline" / "data"
    data.mkdir(parents=True)
    (data / "roi_timeseries_magnitude.set").write_text("old")
    import os, time
    past = time.time() - 3600
    os.utime(data / "roi_timeseries_magnitude.set", (past, past))
    cfg = SimpleNamespace(get_subject_output_dir=lambda s: out, pipeline_preset="x",
                          pipeline_atlas=None, pipeline_head_model=None, pipeline_overrides={})
    return out, cfg


def test_forced_rerun_replaces_and_prunes_the_copies(subject_dir):
    out, cfg = subject_dir
    r = batch.process_subject(cfg, SimpleNamespace(subject_id="01", eeg_file="x.set", group="g", metadata={}),
                              skip_existing=False)
    assert r.success, r.error_message
    roi = out / "roi_timeseries"
    assert (roi / "roi_timeseries_signed.set").read_text() == "new"
    # written by an earlier run, not this one: not copied, and the old copy is gone
    assert not (roi / "roi_timeseries_magnitude.set").exists()
