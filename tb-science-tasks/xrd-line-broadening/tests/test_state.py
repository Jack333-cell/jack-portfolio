"""Verifier for xrd-line-broadening.

Truth values are known by construction (tests/generate_data.py) and stored in
/tests/expected.json; they are never derived from the reference solution.
Contract checks run first, then one correctness check per scored quantity.
"""
import json
import math
import os
import stat
from pathlib import Path

import pytest

OUT = Path("/root/results/ceo2_microstructure.json")
TRUTH = json.loads(Path("/tests/expected.json").read_text())["truth"]
KEYS = ("lattice_parameter_angstrom", "mean_diameter_nm", "lognormal_sigma",
        "dislocation_density_m2", "outer_cutoff_radius_nm", "contrast_q")
RTOL = {"lattice_parameter_angstrom": 3e-5, "mean_diameter_nm": 0.05,
        "lognormal_sigma": 0.05, "dislocation_density_m2": 0.18,
        "outer_cutoff_radius_nm": 0.40}
ATOL_Q = 0.20


def _read_regular_file(path):
    """Read the artifact without ever blocking.

    The path is opened non-blocking and without following symlinks (O_NOFOLLOW), and the
    opened descriptor must be a regular file (fstat). A symlink, FIFO, device or directory
    at the output path therefore fails instead of being followed or hanging the verifier.
    Reads from a regular file always terminate.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path} is not a regular file")
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def _no_duplicate_names(pairs):
    """object_pairs_hook: reject JSON objects that repeat a member name."""
    names = [k for k, _ in pairs]
    dupes = sorted({k for k in names if names.count(k) > 1})
    if dupes:
        raise ValueError(f"duplicate JSON member names: {dupes}")
    return dict(pairs)


def _load():
    try:
        text = _read_regular_file(OUT)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        pytest.fail(f"cannot read {OUT} as a regular UTF-8 file: {exc}")
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_names)
    except ValueError as exc:            # includes json.JSONDecodeError
        pytest.fail(f"{OUT} is not a valid JSON document with unique member names: {exc}")


def _rel(key):
    return abs(_load()[key] - TRUTH[key]) / TRUTH[key]


def test_output_file_exists():
    """The result path /root/results/ceo2_microstructure.json exists and is itself a regular file (not a symlink)."""
    try:
        mode = os.lstat(OUT).st_mode
    except FileNotFoundError:
        pytest.fail(f"missing output file {OUT}")
    assert stat.S_ISREG(mode), f"{OUT} must be a regular file (not a symlink, FIFO, device or directory)"


def test_output_is_json_object_with_exact_keys():
    """The file parses as a JSON object with exactly the six required keys, none repeated."""
    data = _load()
    assert isinstance(data, dict), "top-level JSON value must be an object"
    assert set(data) == set(KEYS), f"keys must be exactly {sorted(KEYS)}, got {sorted(data)}"


@pytest.mark.parametrize("key", KEYS)
def test_value_is_finite_number(key):
    """Each reported value is a finite JSON number (not a string or bool); all but q are positive."""
    v = _load()[key]
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{key} must be a number, got {type(v).__name__}"
    assert math.isfinite(v), f"{key} must be finite, got {v}"
    if key != "contrast_q":
        assert v > 0, f"{key} must be positive, got {v}"


def test_lattice_parameter_within_tolerance():
    """CeO2 lattice parameter a within relative tolerance 3e-5 of the true value."""
    r = _rel("lattice_parameter_angstrom")
    assert r <= RTOL["lattice_parameter_angstrom"], f"lattice_parameter_angstrom relative error {r:.2e} > 3e-5"


def test_mean_diameter_within_tolerance():
    """Arithmetic mean crystallite diameter exp(mu + sigma^2/2) within relative tolerance 0.05."""
    r = _rel("mean_diameter_nm")
    assert r <= RTOL["mean_diameter_nm"], f"mean_diameter_nm relative error {r:.3f} > 0.05"


def test_lognormal_sigma_within_tolerance():
    """Lognormal shape parameter sigma within relative tolerance 0.05."""
    r = _rel("lognormal_sigma")
    assert r <= RTOL["lognormal_sigma"], f"lognormal_sigma relative error {r:.3f} > 0.05"


def test_dislocation_density_within_tolerance():
    """Dislocation density rho within relative tolerance 0.18."""
    r = _rel("dislocation_density_m2")
    assert r <= RTOL["dislocation_density_m2"], f"dislocation_density_m2 relative error {r:.3f} > 0.18"


def test_outer_cutoff_radius_within_tolerance():
    """Wilkens effective outer cut-off radius R_e within relative tolerance 0.40."""
    r = _rel("outer_cutoff_radius_nm")
    assert r <= RTOL["outer_cutoff_radius_nm"], f"outer_cutoff_radius_nm relative error {r:.3f} > 0.40"


def test_contrast_q_within_tolerance():
    """Contrast-factor anisotropy parameter q within absolute tolerance 0.20."""
    err = abs(_load()["contrast_q"] - TRUTH["contrast_q"])
    assert err <= ATOL_Q, f"contrast_q absolute error {err:.3f} > 0.20"
