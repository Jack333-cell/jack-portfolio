"""Verifier for mossbauer-electron-hopping.

Expected values are the generating parameters of the synthetic dataset (truth by
construction), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/hopping_results.json")
KEYS = ['fe3_fraction', 'hopping_fraction', 'pool_fe3_fraction', 'activation_energy_eV', 'hop_rate_295K_per_s', 'fe_areal_density_mg_cm2']
TRUTH = {
    "fe3_fraction": 0.4,
    "hopping_fraction": 0.6,
    "pool_fe3_fraction": 0.666667,
    "activation_energy_eV": 0.2,
    "hop_rate_295K_per_s": 766004000.0,
    "fe_areal_density_mg_cm2": 12.0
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
        pytest.fail(f"{RESULT} must have exactly 6 distinct keys: {exc}")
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

@pytest.mark.parametrize("key", KEYS)
def test_positive(key):
    """Every value is positive."""
    v = _number(_load(), key)
    assert v > 0, f"{key} must be positive, got {v}"


@pytest.mark.parametrize("key", ["fe3_fraction", "hopping_fraction", "pool_fe3_fraction"])
def test_fraction_at_most_one(key):
    """The three fractions do not exceed 1."""
    v = _number(_load(), key)
    assert v <= 1.0, f"{key} must not exceed 1, got {v}"


# ---------------- correctness checks ----------------

ABS_TOL = {"fe3_fraction": 0.02, "hopping_fraction": 0.04, "pool_fe3_fraction": 0.04}
REL_TOL = {"activation_energy_eV": 0.10, "hop_rate_295K_per_s": 0.25, "fe_areal_density_mg_cm2": 0.08}


@pytest.mark.parametrize("key", sorted(ABS_TOL))
def test_fraction_within_tolerance(key):
    """Fraction is within its stated absolute tolerance of the true value."""
    v = _number(_load(), key)
    err = abs(v - TRUTH[key])
    assert err <= ABS_TOL[key], f"{key}={v:g}: absolute error {err:.4f} exceeds {ABS_TOL[key]} (true value withheld)"


@pytest.mark.parametrize("key", sorted(REL_TOL))
def test_relative_within_tolerance(key):
    """Quantity is within its stated relative tolerance of the true value."""
    v = _number(_load(), key)
    err = abs(v / TRUTH[key] - 1.0)
    assert err <= REL_TOL[key], f"{key}={v:g}: relative error {err:.3f} exceeds {REL_TOL[key]} (true value withheld)"
