"""Verifier for hpge-effluent-assay.

Grades /app/output/results.json (the shipped lot in /app/data) and runs /app/output/analyze.py on three
held-out lots built into /grading when the verifier image was built. Tolerances are about 1.5x the worst
error of the reference solution and of a structurally independent solver over 32 independent noise
realisations of the four lot compositions (8 each; see README "Verification").
"""
import json
import math
import os
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import time

import pytest

OUT_DIR = os.environ.get("HPGE_OUT_DIR", "/app/output")
RESULTS = os.path.join(OUT_DIR, "results.json")
PROGRAM = os.path.join(OUT_DIR, "analyze.py")
TESTS = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(TESTS, "expected.json")
HELDOUT_EXPECTED = os.path.join(TESTS, "heldout_expected.json")
GRADING = os.environ.get("HPGE_GRADING", "/grading")
RUNS = os.environ.get("HPGE_RUNS", "/runs")
PYTHON = os.environ.get("HPGE_PYTHON", "/opt/analysis-env/bin/python")
RUNNER = os.environ.get("HPGE_RUNNER", "runner")
TIME_LIMIT_S = 900
HELDOUT = ("H1", "H2", "H3")
LOTS = ("shipped",) + HELDOUT
NUCLIDES = ("Mn54", "Co60", "Cs134", "Cs137")
TRUTH_KEY = {"Mn54": "Mn-54", "Co60": "Co-60", "Cs134": "Cs-134", "Cs137": "Cs-137"}
# relative tolerances (fraction of the true activity concentration)
TOL = {"Mn54": 0.055, "Co60": 0.12, "Cs134": 0.022, "Cs137": 0.026}
KEYS = ("Mn54_Bq_per_L", "Co60_present", "Co60_Bq_per_L", "Cs134_Bq_per_L", "Cs137_Bq_per_L")


# ----------------------------------------------------------------------------- safe reading
def _read_regular(path, root):
    """Read a file only if it is a regular file reached without symbolic links, located under root, and not
    one of the verifier's answer files."""
    st = os.lstat(path)
    assert not stat.S_ISLNK(st.st_mode), f"{path} must not be a symbolic link"
    assert stat.S_ISREG(st.st_mode), f"{path} must be a regular file"
    real = os.path.realpath(path)
    assert real.startswith(os.path.realpath(root) + os.sep), f"{path} must be inside {root}"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st2 = os.fstat(fd)
        assert stat.S_ISREG(st2.st_mode) and (st2.st_dev, st2.st_ino) == (st.st_dev, st.st_ino)
        for answer in (EXPECTED, HELDOUT_EXPECTED):
            if os.path.exists(answer):
                sa = os.stat(answer)
                assert (sa.st_dev, sa.st_ino) != (st2.st_dev, st2.st_ino), "output must not be an answer file"
        with os.fdopen(fd, "rb") as fh:
            fd = None
            return fh.read()
    finally:
        if fd is not None:
            os.close(fd)


def _parse(raw):
    data = json.loads(raw.decode("utf-8"), parse_constant=lambda c: float(c))
    assert isinstance(data, dict), "the output must be one JSON object"
    return data


# ----------------------------------------------------------------------------- program runs
def _kill_runner_processes(uid):
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid == uid:
                os.kill(int(pid), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass


def _run_program(lot):
    """Run the submitted program on one held-out lot as the unprivileged user; return (result or None, log)."""
    pw = pwd.getpwnam(RUNNER)
    os.makedirs(RUNS, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"{lot}-", dir=RUNS)
    os.chown(work, pw.pw_uid, pw.pw_gid)
    os.chmod(work, 0o700)
    prog = os.path.join(work, "analyze.py")
    with open(prog, "wb") as fh:
        fh.write(_read_regular(PROGRAM, OUT_DIR))
    os.chown(prog, pw.pw_uid, pw.pw_gid)
    out = os.path.join(work, "out.json")
    logdir = tempfile.mkdtemp(prefix=f"log-{lot}-")             # verifier-owned, not writable by the runner
    so, se = open(os.path.join(logdir, "stdout"), "wb"), open(os.path.join(logdir, "stderr"), "wb")
    env = {"HOME": work, "TMPDIR": work, "MPLCONFIGDIR": work, "PATH": "/usr/bin:/bin",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LANG": "C.UTF-8"}
    t0 = time.time()
    proc = subprocess.Popen([PYTHON, prog, os.path.join(GRADING, lot), out], cwd=work, env=env,
                            stdin=subprocess.DEVNULL, stdout=so, stderr=se, user=pw.pw_uid, group=pw.pw_gid,
                            extra_groups=[], start_new_session=True)
    timed_out = False
    try:
        proc.wait(timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        _kill_runner_processes(pw.pw_uid)
        so.close()
        se.close()
    err = open(os.path.join(logdir, "stderr"), "rb").read()[-2000:].decode("utf-8", "replace")
    log = f"lot {lot}: exit {proc.returncode}, {time.time() - t0:.0f} s, timed out {timed_out}\n{err}"
    shutil.rmtree(logdir, ignore_errors=True)
    if timed_out or proc.returncode != 0 or not os.path.lexists(out):
        return None, log
    try:
        return _parse(_read_regular(out, work)), log
    except (AssertionError, ValueError, OSError) as e:
        return None, log + f"\nunreadable output: {e}"


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def expected():
    with open(EXPECTED) as fh:
        shipped = json.load(fh)
    with open(HELDOUT_EXPECTED) as fh:
        held = json.load(fh)
    return {"shipped": shipped, **held}


@pytest.fixture(scope="module")
def outputs():
    """The shipped-lot results file and the program's results on every held-out lot."""
    assert os.path.lexists(RESULTS), f"{RESULTS} not found"
    res = {"shipped": _parse(_read_regular(RESULTS, OUT_DIR))}
    logs = {}
    assert os.path.lexists(PROGRAM), f"{PROGRAM} not found"
    for lot in HELDOUT:
        res[lot], logs[lot] = _run_program(lot)
    return res, logs


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _get(outputs, lot):
    res, logs = outputs
    assert res[lot] is not None, f"analyze.py produced no readable result: {logs.get(lot, '')}"
    return res[lot]


# ----------------------------------------------------------------------------- tests
def test_analysis_interpreter():
    """The program runs under an interpreter that provides exactly the stated scientific packages
    (numpy, scipy, pandas, matplotlib) and not the verifier's own test tooling."""
    code = ("import importlib.util as u, sys;"
            "need=['numpy','scipy','pandas','matplotlib'];"
            "bad=['pytest','pytest_jsonctrf'];"
            "sys.exit(0 if all(u.find_spec(n) for n in need) and not any(u.find_spec(n) for n in bad) else 1)")
    assert subprocess.run([PYTHON, "-c", code]).returncode == 0


@pytest.mark.parametrize("lot", LOTS)
def test_structure(outputs, lot):
    """Each result is one JSON object with every required key: Co60_present a boolean and every activity
    concentration a finite number that is not negative."""
    r = _get(outputs, lot)
    for k in KEYS:
        assert k in r, f"missing key {k}"
    assert isinstance(r["Co60_present"], bool)
    for k in KEYS:
        if k != "Co60_present":
            assert _finite(r[k]) and r[k] >= 0, f"{k} must be a finite non-negative number"


@pytest.mark.parametrize("lot", LOTS)
def test_co60_presence(outputs, expected, lot):
    """Co60_present matches the truth; when Co-60 is absent its activity concentration is reported as 0."""
    r = _get(outputs, lot)
    truth_present = expected[lot]["Co-60"] > 0
    assert r["Co60_present"] is truth_present
    if not truth_present:
        assert r["Co60_Bq_per_L"] == 0


def _present_cases():
    """(lot, nuclide) pairs whose true activity is above zero; absent Co-60 is checked by test_co60_presence."""
    try:
        with open(EXPECTED) as fh:
            exp = {"shipped": json.load(fh)}
        with open(HELDOUT_EXPECTED) as fh:
            exp.update(json.load(fh))
    except OSError:
        return [(lot, n) for lot in LOTS for n in NUCLIDES]
    return [(lot, n) for lot in LOTS for n in NUCLIDES if exp[lot][TRUTH_KEY[n]] > 0]


@pytest.mark.parametrize("lot,nuclide", _present_cases())
def test_activity(outputs, expected, lot, nuclide):
    """Activity concentration at the sampling time within the stated relative tolerance: Mn-54 5.5 %, Co-60
    12 %, Cs-134 2.2 %, Cs-137 2.6 %, each about 1.5x the worst error of the reference and independent solvers
    over 32 noise realisations (worst 3.7 %, 8.0 %, 1.4 %, 1.8 %; see README)."""
    r = _get(outputs, lot)
    t = expected[lot][TRUTH_KEY[nuclide]]
    v = r[f"{nuclide}_Bq_per_L"]
    assert _finite(v) and abs(v / t - 1.0) <= TOL[nuclide], f"{nuclide}: {v} vs {t}"
