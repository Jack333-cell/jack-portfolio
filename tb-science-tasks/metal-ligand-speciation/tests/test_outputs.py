"""Verifier for metal-ligand-speciation.

Reads the agent's results file and checks it against the hidden answer key
(expected.json, next to this file). Every test must pass for reward 1.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

RESULTS = Path(os.environ.get("MLS_RESULTS", "/app/output/results.json"))
KEY = json.loads((Path(__file__).parent / "expected.json").read_text())


def _read_results():
    fd = os.open(str(RESULTS), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), "results.json is not a regular file"
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            fd = None
            return json.load(f)
    finally:
        if fd is not None:
            os.close(fd)


@pytest.fixture(scope="module")
def res():
    """Results file exists, is a regular file and holds a JSON object."""
    assert RESULTS.exists(), f"{RESULTS} not found"
    data = _read_results()
    assert isinstance(data, dict), "top level must be a JSON object"
    return data


def _num(x, what):
    assert isinstance(x, (int, float)) and not isinstance(x, bool), f"{what} must be a number"
    assert math.isfinite(x), f"{what} must be finite"
    return float(x)


def _species(res):
    sp = res.get("copper_species")
    assert isinstance(sp, list) and sp, "copper_species must be a non-empty list"
    out = {}
    for e in sp:
        assert isinstance(e, dict), "each copper_species entry must be an object"
        key = []
        for c in ("p", "q", "r"):
            v = e.get(c)
            assert isinstance(v, int) and not isinstance(v, bool), f"{c} must be an integer"
            key.append(v)
        key = tuple(key)
        assert key not in out, f"species {key} listed twice"
        out[key] = _num(e.get("log_beta"), f"log_beta of {key}")
    return out


def test_species_set(res):
    """copper_species lists exactly the copper-ligand species present (no missing, no extra)."""
    got = set(_species(res))
    want = {tuple(s["pqr"]) for s in KEY["copper_species"]}
    assert got == want, f"species set {sorted(got)} differs from the species present"


@pytest.mark.parametrize("idx", range(5))
def test_copper_constant(res, idx):
    """Each true copper species is listed and its log10 beta is within the stated tolerance."""
    s = KEY["copper_species"][idx]
    sp = _species(res)
    key = tuple(s["pqr"])
    assert key in sp, f"species {key} missing"
    err = sp[key] - s["log_beta"]
    assert abs(err) <= s["tol"], f"log beta {key}: {sp[key]:.4f}, off by more than {s['tol']}"


@pytest.mark.parametrize("name", ["HL", "H2L", "H3L"])
def test_ligand_constant(res, name):
    """Each cumulative ligand protonation log10 beta is within +-0.005."""
    lb = res.get("ligand_log_beta")
    assert isinstance(lb, dict), "ligand_log_beta must be an object"
    v = _num(lb.get(name), f"ligand_log_beta.{name}")
    want, tol = KEY["ligand_log_beta"][name], KEY["ligand_tol"][name]
    assert abs(v - want) <= tol, f"ligand log beta {name}: {v:.4f}, off by more than {tol}"


def test_ligand_stock(res):
    """ligand_stock_mM is within +-0.10 % of the true stock concentration."""
    v = _num(res.get("ligand_stock_mM"), "ligand_stock_mM")
    want, tol = KEY["ligand_stock_mM"], KEY["ligand_stock_rel_tol"]
    assert abs(v / want - 1.0) <= tol, f"ligand stock {v:.4f} mM off by more than {100 * tol:.2f} %"


def test_pKw(res):
    """pKw of the medium is within +-0.004."""
    v = _num(res.get("pKw"), "pKw")
    assert abs(v - KEY["pKw"]) <= KEY["pKw_tol"], f"pKw {v:.4f} off by more than {KEY['pKw_tol']}"
