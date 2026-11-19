"""Command-line options for the test suite.

``--eeg-file`` was declared inside tests/test_psd_sanity.py, where pytest never reads a
``pytest_addoption`` hook, so the documented command failed with "unrecognized arguments" and the
test errored without it (2026-11-18 audit, item 50). Declared here, the option works and the test
skips when it is not given.
"""


def pytest_addoption(parser):
    parser.addoption("--eeg-file", action="store", default=None,
                     help="EEG .set file for tests/test_psd_sanity.py (skipped without it)")
