"""Self-tests of the grading functions in test_outputs.py.

Author-side check of the grader, not part of the graded run (tests/test.sh runs
only test_outputs.py); run with `pytest tests/test_checker.py`.  They use fixed
constructed results only (no agent output, no /grading access).  Each published
tolerance is checked at the boundary (accepted) and just outside it
(rejected), at the shipped composition and at the corners of the published
concentration ranges, including the smallest present environment II (30 uM)
and an absent environment II.
"""
import pytest

from test_outputs import (TOL_CU_I_REL, TOL_CU_II_ABS, TOL_TEMPO_REL, REPRO_REL,
                          check_result, same_result)

OUTSIDE = 1e-6  # relative step beyond a tolerance boundary

TRUTHS = {
    "shipped": dict(cu_I_uM=517.4, cu_II_uM=61.3, tempo_uM=108.6),
    "corner_low_minor": dict(cu_I_uM=650.0, cu_II_uM=30.0, tempo_uM=60.0),
    "corner_high_minor": dict(cu_I_uM=400.0, cu_II_uM=100.0, tempo_uM=160.0),
    "absent_II": dict(cu_I_uM=455.5, cu_II_uM=0.0, tempo_uM=142.7),
}


def exact(truth):
    return dict(cu_I_uM=truth["cu_I_uM"], cu_II_uM=truth["cu_II_uM"], tempo_uM=truth["tempo_uM"],
                cu_II_present=truth["cu_II_uM"] > 0)


@pytest.mark.parametrize("name", list(TRUTHS))
def test_exact_answer_accepted(name):
    """The true concentrations themselves are accepted."""
    t = TRUTHS[name]
    assert check_result(exact(t), t) == []


@pytest.mark.parametrize("name", list(TRUTHS))
@pytest.mark.parametrize("key,tol", [("cu_I_uM", TOL_CU_I_REL), ("tempo_uM", TOL_TEMPO_REL)])
@pytest.mark.parametrize("sign", [+1, -1])
def test_relative_tolerance_boundary(name, key, tol, sign):
    """Environment I and TEMPO: exactly +-0.5 % is accepted, just beyond it is rejected."""
    t = TRUTHS[name]
    at = exact(t)
    at[key] = t[key] * (1 + sign * tol)
    assert check_result(at, t) == [], f"{key} at the boundary must be accepted"
    out = exact(t)
    out[key] = t[key] * (1 + sign * tol * (1 + OUTSIDE))
    fails = check_result(out, t)
    assert len(fails) == 1 and fails[0].startswith(key), f"{key} just outside must be rejected: {fails}"


@pytest.mark.parametrize("name", ["shipped", "corner_low_minor", "corner_high_minor"])
@pytest.mark.parametrize("sign", [+1, -1])
def test_cu_II_tolerance_boundary(name, sign):
    """Environment II present (incl. 30 uM): exactly +-1.5 uM is accepted, just beyond it is rejected."""
    t = TRUTHS[name]
    at = exact(t)
    at["cu_II_uM"] = t["cu_II_uM"] + sign * TOL_CU_II_ABS
    assert check_result(at, t) == []
    out = exact(t)
    out["cu_II_uM"] = t["cu_II_uM"] + sign * TOL_CU_II_ABS * (1 + OUTSIDE)
    fails = check_result(out, t)
    assert len(fails) == 1 and fails[0].startswith("cu_II_uM"), fails


def test_cu_II_30uM_values():
    """At 30 uM environment II, 28.5 and 31.5 uM pass; 28.49 and 31.51 uM fail."""
    t = TRUTHS["corner_low_minor"]
    for v, ok in ((28.5, True), (31.5, True), (28.49, False), (31.51, False)):
        r = exact(t)
        r["cu_II_uM"] = v
        assert (check_result(r, t) == []) is ok, v


def test_presence_must_match():
    """A wrong cu_II_present is rejected whether environment II is present or absent."""
    for name in ("corner_low_minor", "absent_II"):
        t = TRUTHS[name]
        r = exact(t)
        r["cu_II_present"] = not r["cu_II_present"]
        assert any("cu_II_present" in f for f in check_result(r, t)), name


def test_absent_II_requires_zero():
    """When environment II is absent, cu_II_uM must be exactly 0."""
    t = TRUTHS["absent_II"]
    for v, ok in ((0.0, True), (0, True), (1e-9, False), (-1e-9, False), (0.5, False)):
        r = exact(t)
        r["cu_II_uM"] = v
        assert (check_result(r, t) == []) is ok, v


def test_schema_rejections():
    """Missing or extra keys, non-finite numbers, booleans as numbers and non-boolean flags are rejected."""
    t = TRUTHS["shipped"]
    good = exact(t)
    bad = [
        {k: v for k, v in good.items() if k != "tempo_uM"},
        dict(good, extra=1),
        dict(good, cu_I_uM=float("nan")),
        dict(good, tempo_uM=float("inf")),
        dict(good, cu_I_uM=True),
        dict(good, cu_II_uM="61.3"),
        dict(good, cu_II_present=1),
        [good],
    ]
    for r in bad:
        assert check_result(r, t) != [], r


def test_reproducibility_comparison():
    """Repeated-run comparison: agreement within 1 part in 10^6 passes; larger differences or a flipped flag fail."""
    a = exact(TRUTHS["shipped"])
    assert same_result(a, dict(a)) == []
    assert same_result(a, dict(a, cu_I_uM=a["cu_I_uM"] * (1 + 0.5 * REPRO_REL))) == []
    assert same_result(a, dict(a, cu_I_uM=a["cu_I_uM"] * (1 + 2 * REPRO_REL))) != []
    assert same_result(a, dict(a, tempo_uM=a["tempo_uM"] + 0.01)) != []
    assert same_result(a, dict(a, cu_II_present=False)) != []
    z = exact(TRUTHS["absent_II"])
    assert same_result(z, dict(z)) == []
    assert same_result(z, dict(z, cu_II_uM=1e-6)) != []
