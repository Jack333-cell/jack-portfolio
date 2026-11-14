"""Verifier for the H-Y rovibrational analysis task (pytest).

Compares /app/results.json with the hidden reference /tests/expected.json.
Every test must pass for reward 1.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULTS = Path("/app/results.json")
EXPECTED = Path(__file__).resolve().parent / "expected.json"

# Every tolerance is relative: a value passes when
# |reported - true| <= tol * |true|.  Per-quantity rationale: README.md,
# section "Verification".
ISO_TOL = {
    "nu0_fundamental": 2.0e-7,
    "nu0_overtone": 1.2e-7,
    "nu0_hot": 2.0e-7,
    "B0": 5.0e-6,
    "B1": 5.0e-6,
    "B2": 5.0e-6,
    "B3": 5.0e-6,
    "B_e": 5.0e-6,
    "D0": 1.0e-3,
    "alpha_e": 2.7e-5,
    "gamma_e": 2.0e-3,
    "omega_e": 2.0e-6,
    "omega_e_x_e": 8.0e-5,
    "omega_e_y_e": 0.3,
}
TOP_TOL = {"r_e_angstrom": 1.7e-6, "fraction_A": 1.6e-3, "T_rot_K": 2.7e-3}

ISO_CASES = [(iso, k, t) for iso in ("isotopologue_A", "isotopologue_B")
             for k, t in ISO_TOL.items()]
TOP_CASES = list(TOP_TOL.items())


def _reject_constant(name):
    """json.loads hook: NaN, Infinity and -Infinity are not finite JSON numbers."""
    raise ValueError(f"non-finite number {name} in results.json")


def _read_results_safely():
    """Read /app/results.json only if it is a regular file, never via a link.

    The path is opened with O_NOFOLLOW (a symbolic link fails to open), the
    opened descriptor must be a regular file, and it must not be the private
    answer key itself (same device and inode).
    """
    assert not RESULTS.is_symlink(), f"{RESULTS} must be a regular file, not a symbolic link"
    try:
        fd = os.open(RESULTS, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        pytest.fail(f"{RESULTS} was not produced")
    except OSError as exc:
        pytest.fail(f"{RESULTS} could not be opened as a regular file: {exc}")
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{RESULTS} must be a regular file"
        key = os.stat(EXPECTED)
        assert (st.st_dev, st.st_ino) != (key.st_dev, key.st_ino), \
            f"{RESULTS} must not be the reference file"
        with os.fdopen(fd, "r") as fh:
            fd = None
            return fh.read()
    finally:
        if fd is not None:
            os.close(fd)


@pytest.fixture(scope="module")
def results():
    """Agent output parsed strictly from /app/results.json (non-finite numbers rejected)."""
    text = _read_results_safely()
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        pytest.fail(f"results.json is not valid finite JSON: {exc}")
    assert isinstance(data, dict), "results.json must hold a JSON object"
    return data


@pytest.fixture(scope="module")
def expected():
    """Hidden reference values: the exact model constants behind the spectra."""
    return json.loads(EXPECTED.read_text())


def _within(got, want, rel, label):
    """Assert |got - want| <= rel * |want| (relative tolerance)."""
    diff = abs(got - want)
    lim = rel * abs(want)
    assert diff <= lim, (f"{label}: |diff| = {diff:.3e} exceeds relative tolerance "
                         f"{rel:.1e} (= {lim:.3e} absolute)")


def _number(value, label):
    """Return value as a finite float, failing the test for non-numeric input."""
    assert isinstance(value, (int, float)) and not isinstance(value, bool), \
        f"{label} is not a number: {value!r}"
    value = float(value)
    assert math.isfinite(value), f"{label} is not finite"
    return value


def _walk_numbers(obj, path="results"):
    """Yield (path, value) for every int/float anywhere in a parsed JSON value."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_numbers(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, obj


def test_results_file_structure(results):
    """results.json has both isotopologue objects."""
    for block in ("isotopologue_A", "isotopologue_B"):
        assert isinstance(results.get(block), dict), f"missing object '{block}'"


def test_every_number_in_file_is_finite(results):
    """Every number anywhere in results.json, including extra keys, is finite."""
    bad = [p for p, v in _walk_numbers(results) if not math.isfinite(float(v))]
    assert not bad, f"non-finite numbers at: {bad}"


@pytest.mark.parametrize("block,key,tol", ISO_CASES,
                         ids=[f"{b}.{k}" for b, k, _ in ISO_CASES])
def test_isotopologue_constant(results, expected, block, key, tol):
    """Each molecular constant of each isotopologue is within its relative tolerance."""
    got_src = results.get(block, {})
    label = f"{block}.{key}"
    assert isinstance(got_src, dict) and key in got_src, f"{label} missing"
    _within(_number(got_src[key], label), expected[block][key], tol, label)


@pytest.mark.parametrize("key,tol", TOP_CASES, ids=[k for k, _ in TOP_CASES])
def test_top_level_quantity(results, expected, key, tol):
    """r_e, the isotopic fraction and the temperature are within relative tolerance."""
    assert key in results, f"{key} missing"
    _within(_number(results[key], key), expected[key], tol, key)
