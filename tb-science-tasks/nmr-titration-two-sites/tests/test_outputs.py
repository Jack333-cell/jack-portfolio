"""Verifier for nmr-titration-two-sites.

Expected values are the generating parameters of the dataset (truth by construction,
tests/generate_data.py), not outputs of the reference solution.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULT = Path("/root/results/binding_sites.json")
ALL_RES = [f"R{i}" for i in range(1, 21)]
TRUE_SITES = {
    "S1": {"Kd_uM": 45.0, "koff_per_s": 700.0,
           "shifts": {"R2": (0.120, 1.10), "R5": (-0.180, 0.60), "R8": (0.080, -1.60), "R11": (0.022, 0.13),
                      "R14": (-0.100, 0.90), "R17": (0.220, -0.40)}},
    "S2": {"Kd_uM": 420.0, "koff_per_s": 220.0,
           "shifts": {"R3": (0.150, -1.80), "R7": (-0.090, 1.30), "R12": (0.050, 2.10), "R16": (-0.018, -0.16),
                      "R19": (0.110, 0.70)}},
}
TRUE_SHIFTS = {r: v for s in TRUE_SITES.values() for r, v in s["shifts"].items()}
REL_TOL = {"Kd_uM": 0.05, "koff_per_s": 0.05}
DH_REL, DH_ABS = 0.03, 0.006       # |dH - dH_true| <= 0.03 |dH_true| + 0.006 ppm
DN_REL, DN_ABS = 0.03, 0.04        # |dN - dN_true| <= 0.03 |dN_true| + 0.04 ppm


def _read_regular_file(path):
    """Read path without blocking: refuse symlinks, FIFOs and devices; the type is checked on the
    open descriptor, so a swap after the check cannot hang the verifier or redirect the read."""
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
        pytest.fail(f"{RESULT} contains a repeated key: {exc}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        pytest.fail(f"{RESULT} is not valid UTF-8 JSON: {exc}")
    assert isinstance(data, dict), "top-level JSON value must be an object"
    return data


def _number(obj, key, where):
    v = obj.get(key)
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{where}.{key} is not a number: {v!r}"
    assert math.isfinite(v), f"{where}.{key} must be finite, got {v!r}"
    return float(v)


def _sites():
    """Validated list of (Kd, koff, {residue: (dH, dN)}) from the output file."""
    data = _load()
    assert set(data) == {"binding_sites"}, f"top-level keys {sorted(data)} != ['binding_sites']"
    sites = data["binding_sites"]
    assert isinstance(sites, list) and sites, "'binding_sites' must be a non-empty list"
    out = []
    for i, s in enumerate(sites):
        w = f"binding_sites[{i}]"
        assert isinstance(s, dict), f"{w} must be an object"
        assert set(s) == {"Kd_uM", "koff_per_s", "shift_changes_ppm"}, f"{w} keys {sorted(s)}"
        kd = _number(s, "Kd_uM", w); koff = _number(s, "koff_per_s", w)
        assert kd > 0 and koff > 0, f"{w}: Kd_uM and koff_per_s must be positive"
        sc = s["shift_changes_ppm"]
        assert isinstance(sc, dict) and sc, f"{w}.shift_changes_ppm must be a non-empty object"
        shifts = {}
        for r, v in sc.items():
            assert r in ALL_RES, f"{w}.shift_changes_ppm has unknown residue {r!r}"
            assert isinstance(v, dict) and set(v) == {"dH", "dN"}, f"{w}.shift_changes_ppm.{r} must have exactly dH and dN"
            shifts[r] = (_number(v, "dH", f"{w}.{r}"), _number(v, "dN", f"{w}.{r}"))
        out.append((kd, koff, shifts))
    listed = [r for _, _, sh in out for r in sh]
    assert len(listed) == len(set(listed)), "a residue is listed in more than one site"
    return out


def _match(name):
    """The reported site whose residue set equals the true site's residue set."""
    want = set(TRUE_SITES[name]["shifts"])
    for kd, koff, sh in _sites():
        if set(sh) == want:
            return kd, koff, sh
    pytest.fail(f"no reported site has exactly the residues {sorted(want, key=ALL_RES.index)}")


# ---------------- contract checks ----------------

def test_output_structure():
    """File holds {"binding_sites": [...]} with valid site objects and no residue listed twice."""
    _sites()


# ---------------- correctness checks ----------------

def test_reporting_residues():
    """The residues listed across all sites are exactly the reporting residues."""
    got = {r for _, _, sh in _sites() for r in sh}
    assert got == set(TRUE_SHIFTS), (f"reported {sorted(got, key=ALL_RES.index)}, "
                                     f"expected {sorted(TRUE_SHIFTS, key=ALL_RES.index)}")


def test_number_of_sites():
    """There are exactly as many reported sites as true sites."""
    assert len(_sites()) == len(TRUE_SITES), f"reported {len(_sites())} sites"


@pytest.mark.parametrize("name", sorted(TRUE_SITES))
def test_grouping(name):
    """One reported site contains exactly the residues of this true site."""
    _match(name)


@pytest.mark.parametrize("name,key", [(n, k) for n in sorted(TRUE_SITES) for k in ("Kd_uM", "koff_per_s")])
def test_site_constants(name, key):
    """Kd and koff of each site are within their relative tolerance."""
    kd, koff, _ = _match(name)
    got = {"Kd_uM": kd, "koff_per_s": koff}[key]
    true = TRUE_SITES[name][key]
    assert abs(got / true - 1) <= REL_TOL[key], f"{name} {key} = {got:.4g}, true {true:.4g}"


@pytest.mark.parametrize("res", sorted(TRUE_SHIFTS, key=ALL_RES.index))
def test_shift_changes(res):
    """dH and dN of each reporting residue are within their tolerance."""
    site = next(n for n, s in TRUE_SITES.items() if res in s["shifts"])
    _, _, sh = _match(site)
    dH, dN = sh[res]
    tH, tN = TRUE_SHIFTS[res]
    assert abs(dH - tH) <= DH_REL * abs(tH) + DH_ABS, f"{res} dH = {dH:+.4f}, true {tH:+.4f}"
    assert abs(dN - tN) <= DN_REL * abs(tN) + DN_ABS, f"{res} dN = {dN:+.4f}, true {tN:+.4f}"
