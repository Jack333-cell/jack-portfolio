"""Verifier for tight-binding-inhibition.

Expected values are the generating parameters of the synthetic dataset (truth by
construction), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/inhibition_constants.json")
KEYS = ["km_uM", "kcat_per_s", "ki_nM", "alpha", "active_enzyme_nM", "mechanism"]
NUMERIC = KEYS[:5]
MECHANISMS = {"competitive", "uncompetitive", "noncompetitive", "mixed"}

TRUTH = {"km_uM": 20.0, "kcat_per_s": 12.0, "ki_nM": 2.0, "alpha": 5.0,
         "active_enzyme_nM": 8.0, "mechanism": "mixed"}
REL_TOL = {"km_uM": 0.10, "kcat_per_s": 0.10, "active_enzyme_nM": 0.10,
           "ki_nM": 0.25, "alpha": 0.30}


MAX_BYTES = 1 << 20  # the expected file is a few hundred bytes


def _read_regular_file(path):
    """Read path without blocking: refuse symlinks, FIFOs, devices and oversized files.

    The file is opened non-blocking and without following symlinks, and its type is
    checked on the open descriptor (fstat), so a swap after the check cannot hang the
    verifier or redirect the read.
    """
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        pytest.fail(f"missing output file {path}")
    except OSError as exc:
        pytest.fail(f"cannot open {path} as a regular file: {exc}")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            pytest.fail(f"{path} is not a regular file")
        if st.st_size > MAX_BYTES:
            pytest.fail(f"{path} is larger than {MAX_BYTES} bytes")
        chunks, total = [], 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            if total > MAX_BYTES:
                pytest.fail(f"{path} is larger than {MAX_BYTES} bytes")
            chunks.append(buf)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8", errors="strict")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    """object_pairs_hook: reject any JSON object with a repeated member name."""
    seen = {}
    for k, v in pairs:
        if k in seen:
            raise _DuplicateKey(f"duplicate key {k!r}")
        seen[k] = v
    return seen


def _load():
    try:
        data = json.loads(_read_regular_file(RESULT), object_pairs_hook=_no_duplicates)
    except _DuplicateKey as exc:
        pytest.fail(f"{RESULT} must have exactly six distinct keys: {exc}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        pytest.fail(f"{RESULT} is not valid UTF-8 JSON: {exc}")
    assert isinstance(data, dict), "top-level JSON value must be an object"
    return data


# ---------------- contract checks ----------------

def test_file_is_json_object():
    """Output file exists and holds a JSON object."""
    _load()


def test_exact_keys():
    """Object has exactly the six required keys."""
    data = _load()
    assert set(data) == set(KEYS), f"keys {sorted(data)} != required {sorted(KEYS)}"


@pytest.mark.parametrize("key", NUMERIC)
def test_numeric_finite_positive(key):
    """Each numeric constant is a finite, positive JSON number."""
    v = _load().get(key)
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{key} is not a number: {v!r}"
    assert math.isfinite(v) and v > 0, f"{key} must be finite and positive, got {v!r}"


def test_mechanism_vocabulary():
    """mechanism is one of the four allowed labels."""
    m = _load().get("mechanism")
    assert m in MECHANISMS, f"mechanism {m!r} not in {sorted(MECHANISMS)}"


# ---------------- correctness checks ----------------

def _rel(key):
    v = _load()[key]
    assert isinstance(v, (int, float)) and math.isfinite(v), f"{key} not a finite number"
    return abs(v / TRUTH[key] - 1.0), v


@pytest.mark.parametrize("key", ["km_uM", "kcat_per_s", "active_enzyme_nM", "ki_nM", "alpha"])
def test_constant_within_tolerance(key):
    """Reported constant is within the stated relative tolerance of the true value."""
    err, v = _rel(key)
    assert err <= REL_TOL[key], (
        f"{key}={v:g}: relative error {err:.3f} exceeds {REL_TOL[key]} (true value withheld)")


def test_mechanism_correct():
    """mechanism label matches the true inhibition mechanism."""
    m = _load()["mechanism"]
    assert m == TRUTH["mechanism"], f"mechanism {m!r} is incorrect"
