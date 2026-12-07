"""Verifier for auc-reacting-boundary.

Tolerances were set at about 1.5x the worst error over 10 independent noise
realisations fitted by the reference pipeline and by a correct but simpler one
(the standard omega^2 t time transform), and by the structurally independent
solver on the shipped data; see README "Verification".
"""
import json
import math
import os
import stat

import pytest

RESULTS = os.environ.get("AUC_RESULTS", "/app/output/results.json")
EXPECTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected.json")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
CELLS = ("1", "2", "3")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _all_finite(obj):
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_all_finite(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


def _read_submission(path):
    """Read the submitted file only if it is a regular file reached without symlinks
    and located outside the verifier's private directory."""
    st = os.lstat(path)                                   # does not follow links
    assert not stat.S_ISLNK(st.st_mode), "results.json must not be a symbolic link"
    assert stat.S_ISREG(st.st_mode), "results.json must be a regular file"
    d = os.path.dirname(os.path.abspath(path))
    while d and d != os.path.dirname(d):                  # no linked parent directory either
        assert not os.path.islink(d), "results.json must not be reached through a linked directory"
        d = os.path.dirname(d)
    real = os.path.realpath(path)
    assert not real.startswith(TESTS_DIR + os.sep), "results.json must not point into the verifier files"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st2 = os.fstat(fd)
        assert stat.S_ISREG(st2.st_mode) and (st2.st_dev, st2.st_ino) == (st.st_dev, st.st_ino)
        with os.fdopen(fd, "r") as fh:
            fd = None
            return fh.read()
    finally:
        if fd is not None:
            os.close(fd)


@pytest.fixture(scope="module")
def res():
    assert os.path.lexists(RESULTS), f"{RESULTS} not found"
    data = json.loads(_read_submission(RESULTS), parse_constant=lambda c: float(c))
    assert isinstance(data, dict)
    return data


@pytest.fixture(scope="module")
def exp():
    with open(EXPECTED) as fh:
        return json.load(fh)


def _rel_ok(v, t, tol):
    return _finite(v) and abs(v / t - 1.0) <= tol


def test_structure(res):
    """The output is one JSON object with every required key; stoichiometry is an integer, present a
    boolean, every other value a finite number (nonparticipating.s20w may be null), and the loading and
    meniscus objects have a finite number for each of the three cells."""
    for k in ("stoichiometry", "s20w_monomer", "s20w_oligomer", "Kd_uM", "koff_per_s",
              "nonparticipating", "loading_mg_per_ml", "meniscus_cm"):
        assert k in res, f"missing key {k}"
    assert _all_finite(res), "non-finite number in output"
    assert isinstance(res["stoichiometry"], int) and not isinstance(res["stoichiometry"], bool)
    for k in ("s20w_monomer", "s20w_oligomer", "Kd_uM", "koff_per_s"):
        assert _finite(res[k]), f"{k} must be a finite number"
    np_ = res["nonparticipating"]
    assert isinstance(np_, dict) and isinstance(np_.get("present"), bool)
    assert "s20w" in np_ and "weight_fraction" in np_
    assert np_["s20w"] is None or _finite(np_["s20w"]), "nonparticipating.s20w must be a finite number or null"
    assert _finite(np_["weight_fraction"]), "nonparticipating.weight_fraction must be a finite number"
    for k in ("loading_mg_per_ml", "meniscus_cm"):
        assert isinstance(res[k], dict) and all(c in res[k] for c in CELLS)
        assert all(_finite(res[k][c]) for c in CELLS)


def test_stoichiometry(res, exp):
    """The oligomer stoichiometry n is exactly right (alternatives are rejected by large chi^2 margins)."""
    assert res["stoichiometry"] == exp["stoichiometry"]


def test_nonparticipating_present(res, exp):
    """Presence of non-participating material is reported correctly."""
    assert res["nonparticipating"]["present"] is exp["nonparticipating"]["present"]


def test_s20w_monomer(res, exp):
    """Monomer s20,w within 1.5 % (worst calibration error 1.01 %)."""
    assert _rel_ok(res["s20w_monomer"], exp["s20w_monomer"], 0.015)


def test_s20w_oligomer(res, exp):
    """Oligomer s20,w within 0.15 % (worst calibration error 0.09 %)."""
    assert _rel_ok(res["s20w_oligomer"], exp["s20w_oligomer"], 0.0015)


def test_kd(res, exp):
    """K_d within 1.3 % (worst calibration error 0.84 %)."""
    assert _rel_ok(res["Kd_uM"], exp["Kd_uM"], 0.013)


def test_koff(res, exp):
    """k_off positive and within a factor 1.25 (worst calibration ratios 0.864 and 1.060)."""
    v = res["koff_per_s"]
    assert _finite(v) and v > 0
    assert 1 / 1.25 <= v / exp["koff_per_s"] <= 1.25


def test_nonparticipating_s20w(res, exp):
    """s20,w of the non-participating material within 0.5 % (worst calibration error 0.32 %)."""
    assert _rel_ok(res["nonparticipating"]["s20w"], exp["nonparticipating"]["s20w"], 0.005)


def test_nonparticipating_fraction(res, exp):
    """Weight fraction of the non-participating material within 0.0012 absolute (worst calibration error 0.0008)."""
    v = res["nonparticipating"]["weight_fraction"]
    assert _finite(v) and abs(v - exp["nonparticipating"]["weight_fraction"]) <= 0.0012


@pytest.mark.parametrize("cell", CELLS)
def test_loading(res, exp, cell):
    """Total loading of each cell within 0.8 % (worst calibration error 0.52 %)."""
    assert _rel_ok(res["loading_mg_per_ml"][cell], exp["loading_mg_per_ml"][cell], 0.008)


@pytest.mark.parametrize("cell", CELLS)
def test_meniscus(res, exp, cell):
    """Meniscus of each cell within 0.0005 cm (worst calibration error 1.8 um)."""
    v = res["meniscus_cm"][cell]
    assert _finite(v) and abs(v - exp["meniscus_cm"][cell]) <= 0.0005
