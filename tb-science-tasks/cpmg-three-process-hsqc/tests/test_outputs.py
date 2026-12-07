"""Verifier for cpmg-three-process-hsqc.

Expected values are the generating parameters of the synthetic dataset (truth by
construction, tests/generate_data.py), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/exchange_processes.json")
ALL_SITES = [f"N{i}" for i in range(1, 13)]
TRUE_PROCESSES = {
    "P1": {"kex_per_s": 1500.0, "pB": 0.045, "dw_ppm": {"N1": 2.6, "N3": 3.4, "N5": 4.1, "N7": 0.32}},
    "P2": {"kex_per_s": 420.0, "pB": 0.07, "dw_ppm": {"N2": 1.8, "N6": 2.2, "N9": 0.26}},
    "P3": {"kex_per_s": 150.0, "pB": 0.04, "dw_ppm": {"N11": 1.2, "N12": 0.9}},
}
TRUE_DW = {s: v for p in TRUE_PROCESSES.values() for s, v in p["dw_ppm"].items()}
REL_TOL = {"kex_per_s": 0.40, "pB": 0.32}
DW_REL, DW_ABS = 0.05, 0.09          # |dw - dw_true| <= 0.05 |dw_true| + 0.09 ppm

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
        pytest.fail(f"{RESULT} contains a repeated key: {exc}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        pytest.fail(f"{RESULT} is not valid UTF-8 JSON: {exc}")
    assert isinstance(data, dict), "top-level JSON value must be an object"
    return data


def _number(data, key):
    v = data.get(key)
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{key} is not a number: {v!r}"
    assert math.isfinite(v), f"{key} must be finite, got {v!r}"
    return float(v)


def _processes():
    """Validated list of (kex, pB, {site: dw}) from the output file."""
    data = _load()
    assert set(data) == {"processes"}, f"top-level keys {sorted(data)} != ['processes']"
    procs = data["processes"]
    assert isinstance(procs, list) and procs, "'processes' must be a non-empty list"
    out = []
    for i, p in enumerate(procs):
        assert isinstance(p, dict), f"processes[{i}] must be an object"
        assert set(p) == {"kex_per_s", "pB", "dw_ppm"}, f"processes[{i}] keys {sorted(p)}"
        kex = _number(p, "kex_per_s")
        pb = _number(p, "pB")
        assert kex > 0, f"processes[{i}].kex_per_s must be positive"
        assert 0 < pb < 0.5, f"processes[{i}].pB must lie in (0, 0.5)"
        dw = p["dw_ppm"]
        assert isinstance(dw, dict) and dw, f"processes[{i}].dw_ppm must be a non-empty object"
        for s in dw:
            assert s in ALL_SITES, f"processes[{i}].dw_ppm has unknown site {s!r}"
            v = _number(dw, s)
            assert v > 0, f"processes[{i}].dw_ppm.{s} must be positive"
        out.append((kex, pb, {s: float(v) for s, v in dw.items()}))
    listed = [s for _, _, dw in out for s in dw]
    assert len(listed) == len(set(listed)), "a site is listed in more than one process"
    return out


def _match(name):
    """The reported process whose site set equals the true process's site set."""
    want = set(TRUE_PROCESSES[name]["dw_ppm"])
    for kex, pb, dw in _processes():
        if set(dw) == want:
            return kex, pb, dw
    pytest.fail(f"no reported process has exactly the sites of the process containing {sorted(want)}")


# ---------------- contract checks ----------------

def test_output_structure():
    """File holds {"processes": [...]} with valid process objects and no site listed twice."""
    _processes()


# ---------------- correctness checks ----------------

def test_exchanging_sites():
    """The sites listed across all processes are exactly the exchanging sites."""
    got = sorted({s for _, _, dw in _processes() for s in dw}, key=ALL_SITES.index)
    assert set(got) == set(TRUE_DW), f"exchanging sites reported {got} are not the exchanging sites"


def test_process_partition():
    """Exchanging sites are grouped into processes exactly as in the true system."""
    got = sorted(sorted(dw, key=ALL_SITES.index) for _, _, dw in _processes())
    want = sorted(sorted(p["dw_ppm"], key=ALL_SITES.index) for p in TRUE_PROCESSES.values())
    assert got == want, f"process grouping {got} is not the true grouping"


@pytest.mark.parametrize("name", list(TRUE_PROCESSES))
@pytest.mark.parametrize("key", ["kex_per_s", "pB"])
def test_process_parameter(name, key):
    """kex and pB of each process are within their relative tolerances."""
    kex, pb, _ = _match(name)
    v = kex if key == "kex_per_s" else pb
    err = abs(v / TRUE_PROCESSES[name][key] - 1)
    assert err <= REL_TOL[key], f"{key} of a process: relative error {err:.4f} exceeds {REL_TOL[key]}"


@pytest.mark.parametrize("site", list(TRUE_DW))
def test_shift_difference(site):
    """|delta-delta| of each exchanging site is within 0.05 |delta-delta| + 0.09 ppm."""
    dws = {s: v for _, _, dw in _processes() for s, v in dw.items()}
    assert site in dws, f"{site} is not reported as exchanging"
    err = abs(dws[site] - TRUE_DW[site])
    tol = DW_REL * TRUE_DW[site] + DW_ABS
    assert err <= tol, f"dw_ppm of {site}: error {err:.4f} ppm exceeds the tolerance"
