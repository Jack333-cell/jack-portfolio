"""Verifier for frumkin-corrected-kinetics.

Expected values are the generating parameters of the synthetic dataset (truth by
construction), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/kinetics.json")
KEYS = ['E0_V_vs_SCE', 'k0_cm_s', 'alpha', 'D_O_cm2_s', 'D_R_cm2_s']
TRUTH = {
    "E0_V_vs_SCE": -0.95,
    "k0_cm_s": 0.0002,
    "alpha": 0.42,
    "D_O_cm2_s": 6e-06,
    "D_R_cm2_s": 7.5e-06
}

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
        pytest.fail(f"{RESULT} must have exactly five distinct keys: {exc}")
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
    """Object has exactly the 5 required keys."""
    data = _load()
    assert set(data) == set(KEYS), f"keys {sorted(data)} != required {sorted(KEYS)}"


@pytest.mark.parametrize("key", KEYS)
def test_values_are_finite_numbers(key):
    """Each value is a finite JSON number (not a boolean or string)."""
    _number(_load(), key)

@pytest.mark.parametrize("key", ["k0_cm_s", "alpha", "D_O_cm2_s", "D_R_cm2_s"])
def test_positive(key):
    """Rate constant, transfer coefficient and diffusion coefficients are positive."""
    v = _number(_load(), key)
    assert v > 0, f"{key} must be positive, got {v}"


def test_alpha_below_one():
    """alpha lies between 0 and 1."""
    v = _number(_load(), "alpha")
    assert v < 1.0, f"alpha must be below 1, got {v}"


# ---------------- correctness checks ----------------

def test_formal_potential():
    """E0_V_vs_SCE is within 0.005 V of the true formal potential."""
    v = _number(_load(), "E0_V_vs_SCE")
    err = abs(v - TRUTH["E0_V_vs_SCE"])
    assert err <= 0.005, f"E0_V_vs_SCE={v:g}: error {err:.4f} V exceeds 0.005 V (true value withheld)"


def test_alpha():
    """alpha is within 0.04 of the true double-layer-corrected transfer coefficient."""
    v = _number(_load(), "alpha")
    err = abs(v - TRUTH["alpha"])
    assert err <= 0.04, f"alpha={v:g}: error {err:.4f} exceeds 0.04 (true value withheld)"


REL_TOL = {"k0_cm_s": 0.25, "D_O_cm2_s": 0.06, "D_R_cm2_s": 0.10}


@pytest.mark.parametrize("key", sorted(REL_TOL))
def test_relative_within_tolerance(key):
    """Quantity is within its stated relative tolerance of the true value."""
    v = _number(_load(), key)
    err = abs(v / TRUTH[key] - 1.0)
    assert err <= REL_TOL[key], f"{key}={v:g}: relative error {err:.3f} exceeds {REL_TOL[key]} (true value withheld)"
