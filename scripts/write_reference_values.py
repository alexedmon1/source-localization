"""Print the portable reference values the 0.9.11 byte-for-byte tests fall back to.

The tests in ``tests/test_head_model_0912.py``, ``tests/test_inverse_snr_default.py`` and
``tests/test_mc_readout.py`` hold a sha256 of a result produced by 0.9.11's code. A hash only matches
in the environment and on the machine it was measured on, so each reference also carries
``refvals.summary()`` of the same result, which any environment can check to a tolerance
(``tests/reference_values.py`` explains why, and what the tolerances are).

This script regenerates those ``values``. Run it **in the environment the hashes were measured in**
(the ``REF_ENV`` in each test module), from the repository root:

    PYTHONPATH=src .venv/bin/python scripts/write_reference_values.py

It runs the reference-carrying tests with ``reference_values.check_reference`` replaced by a capture,
so nothing is asserted, and prints each result's label, hash and values. Any line whose ``hash``
column reads ``DIFFERS`` means the hash no longer reproduces here, so the values printed are *not*
0.9.11's and must not be pasted in: fix that first, or regenerate on the machine where it does.

It writes nothing. Paste the values into the ``REF_0911`` block of the module they belong to.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests")]

import pytest  # noqa: E402

import reference_values as refvals  # noqa: E402

CASES = [
    "tests/test_head_model_0912.py::test_642_reproduces_0911",
    "tests/test_inverse_snr_default.py::test_snr_3_reproduces_0911_and_the_fallback_is_1",
    "tests/test_mc_readout.py::test_vector_mean_reproduces_0911",
    "tests/test_mc_readout.py::test_mean_of_norms_is_the_default_and_changes_only_the_magnitude",
]

captured: list[dict] = []


def capture(ref, *, digest, values, rtol, label=""):
    captured.append({"label": label, "rtol": rtol, "sha256": digest,
                     "hash": "same" if digest == ref.get("sha256") else "DIFFERS",
                     "values": [float(v) for v in values]})
    return True


def main() -> int:
    refvals.check_reference = capture
    print(f"environment: {json.dumps(refvals.packages())}\n")
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--no-header",
                        *[str(REPO / c) for c in CASES]])
    print()
    for row in captured:
        print(f'# {row["label"]}  (hash {row["hash"]}, checked at rtol {row["rtol"]:g})')
        print(f'"values": {row["values"]!r},')
    if any(row["hash"] == "DIFFERS" for row in captured):
        print("\nAt least one hash no longer reproduces here: do not paste these values.")
        return 1
    return int(code) if captured else 1


if __name__ == "__main__":
    raise SystemExit(main())
