"""Verifier for tga-char-lifetime.

Grades /app/output/results.json (the lot in /app/data) and runs /app/output/analyze.py on three further lots
built into /grading when the verifier image was built. Tolerances are relative and rest on the scatter of
the reference solution and of a structurally independent solver over replicate data sets (README
"Verification").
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

OUT_DIR = os.environ.get("TGA_OUT_DIR", "/app/output")
RESULTS = os.path.join(OUT_DIR, "results.json")
PROGRAM = os.path.join(OUT_DIR, "analyze.py")
TESTS = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(TESTS, "expected.json")
HELDOUT_EXPECTED = os.path.join(TESTS, "heldout_expected.json")
GRADING = os.environ.get("TGA_GRADING", "/grading")
RUNS = os.environ.get("TGA_RUNS", "/runs")
PYTHON = os.environ.get("TGA_PYTHON", "/opt/analysis-env/bin/python")
RUNNER = os.environ.get("TGA_RUNNER", "runner")
TIME_LIMIT_S = 900
HELDOUT = ("H1", "H2", "H3")
LOTS = ("shipped",) + HELDOUT
# relative tolerances (fraction of the true value)
TOL = {"t95_250C_h": 0.03, "mass_24h_250C_percent": 0.025, "residue_limit_250C_percent": 0.08,
       "residue_50Kmin_percent": 0.06}
KEYS = tuple(TOL)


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
    """Run the submitted program on one further lot as the unprivileged user; return (result or None, log)."""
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
    """The shipped-lot results file and the program's results on every further lot."""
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
    """Each result is one JSON object with exactly the four required keys, each a finite positive number."""
    r = _get(outputs, lot)
    assert set(r) == set(KEYS), f"keys must be exactly {sorted(KEYS)}, got {sorted(r)}"
    for k in KEYS:
        assert k in r, f"missing key {k}"
        assert _finite(r[k]) and r[k] > 0, f"{k} must be a finite positive number"


@pytest.mark.parametrize("lot,key", [(lot, k) for lot in LOTS for k in KEYS])
def test_prediction(outputs, expected, lot, key):
    """Each prediction within its relative tolerance of the true value: t95_250C_h 3 %,
    mass_24h_250C_percent 2.5 %, residue_limit_250C_percent 8 %, residue_50Kmin_percent 6 %, each about 2.2-2.4x the
    worst error of the reference and independent solvers over 56 replicate and random lots (README)."""
    r = _get(outputs, lot)
    t = expected[lot][key]
    v = r[key]
    assert _finite(v) and abs(v / t - 1.0) <= TOL[key], f"{lot} {key}: {v} vs {t} (tolerance {TOL[key]:.1%})"
