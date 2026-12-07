"""Verifier for microdisk-sheath-voltammetry.

Expected values are the generating parameters of the synthetic dataset (truth by
construction), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/microdisk_results.json")
KEYS = ['E0_V', 'k0_cm_s', 'alpha', 'D_O_cm2_s', 'D_R_cm2_s', 'conc_mM']
TRUTH = {
    "E0_V": 0.2,
    "k0_cm_s": 0.02,
    "alpha": 0.45,
    "D_O_cm2_s": 1.2e-05,
    "D_R_cm2_s": 9.5e-06,
    "conc_mM": 0.82
}

def _read_regular_file(path):
    """Read path without blocking: refuse symlinks, FIFOs and devices.

    The file is opened non-blocking and without following symlinks, and its type is
    checked on the open descriptor (fstat), so a swap after the check cannot hang the
    verifier or redirect the read. Reads from a regular file always terminate.
    """
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        pytest.fail(f"missing output file {path}")
    except OSError as exc:
        pytest.fail(f"cannot open {path} as a regular file: {exc}")
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            pytest.fail(f"{path} is not a regular file")
        chunks = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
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


def _number(data, key):
    v = data.get(key)
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{key} is not a number: {v!r}"
    assert math.isfinite(v), f"{key} must be finite, got {v!r}"
    return float(v)


# ---------------- contract checks ----------------

def test_file_is_json_object():
    """Output file exists and holds a JSON object."""
    _load()


def test_exact_keys():
    """Object has exactly the 6 required keys."""
    data = _load()
    assert set(data) == set(KEYS), f"keys {sorted(data)} != required {sorted(KEYS)}"


@pytest.mark.parametrize("key", KEYS)
def test_values_are_finite_numbers(key):
    """Each value is a finite JSON number (not a boolean or string)."""
    _number(_load(), key)

@pytest.mark.parametrize("key", ["k0_cm_s", "alpha", "D_O_cm2_s", "D_R_cm2_s", "conc_mM"])
def test_positive(key):
    """Rate constant, transfer coefficient, diffusion coefficients and concentration are positive."""
    v = _number(_load(), key)
    assert v > 0, f"{key} must be positive, got {v}"


def test_alpha_below_one():
    """alpha lies between 0 and 1."""
    v = _number(_load(), "alpha")
    assert v < 1.0, f"alpha must be below 1, got {v}"


# ---------------- correctness checks ----------------

def test_formal_potential():
    """E0_V is within 0.001 V of the true formal potential."""
    v = _number(_load(), "E0_V")
    err = abs(v - TRUTH["E0_V"])
    assert err <= 0.001, f"E0_V={v:g}: error {err:.5f} V exceeds 0.001 V (true value withheld)"


def test_alpha():
    """alpha is within 0.005 of the true transfer coefficient."""
    v = _number(_load(), "alpha")
    err = abs(v - TRUTH["alpha"])
    assert err <= 0.005, f"alpha={v:g}: error {err:.5f} exceeds 0.005 (true value withheld)"


REL_TOL = {"k0_cm_s": 0.02, "D_O_cm2_s": 0.01, "conc_mM": 0.01, "D_R_cm2_s": 0.02}


@pytest.mark.parametrize("key", sorted(REL_TOL))
def test_relative_within_tolerance(key):
    """Quantity is within its stated relative tolerance of the true value."""
    v = _number(_load(), key)
    err = abs(v / TRUTH[key] - 1.0)
    assert err <= REL_TOL[key], f"{key}={v:g}: relative error {err:.4f} exceeds {REL_TOL[key]} (true value withheld)"
