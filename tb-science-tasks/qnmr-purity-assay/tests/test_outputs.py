"""Verifier for qnmr-purity-assay.

1. /app/output/results.json (the shipped lot in /app/data) must hold exactly the four mass
   fractions, each within its stated tolerance of expected.json.
2. /app/output/analyze.py is run on the shipped lot and on three further lots of the same
   method (generated into /grading when the verifier image is built; their answers are in
   heldout/cases.json, which the program cannot read). Each run must succeed, write the same
   four keys to OUT_JSON, match its lot within the same tolerances, and create or modify no
   file outside its private working directory. The program runs as an unprivileged user with
   a wall-time limit and no network, in an interpreter that has only numpy, scipy, pandas and
   matplotlib (and their dependencies) installed, not the verifier's own packages.
"""
import json
import math
import os
import pwd
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

OUT_DIR = Path(os.environ.get("QNMR_OUT_DIR", "/app/output"))
RESULTS = OUT_DIR / "results.json"
PROGRAM = OUT_DIR / "analyze.py"
HERE = Path(__file__).resolve().parent
KEY_PATH = HERE / "expected.json"
CASES_PATH = HERE / "heldout" / "cases.json"
GRADING = Path(os.environ.get("QNMR_GRADING_DIR", "/grading"))
WORK = Path(os.environ.get("QNMR_WORK_DIR", "/grading_work"))
RUN_USER = "runner"
# the submission runs in an interpreter that has only the packages the instruction names
ANALYSIS_ENV = Path(os.environ.get("QNMR_ANALYSIS_ENV", "/opt/analysis-env"))
RUN_PYTHON = ANALYSIS_ENV / "bin" / "python3"
ALLOWED_TOP = {"numpy", "scipy", "pandas", "matplotlib"}
FORBIDDEN = {"pytest", "pytest-json-ctrf", "pip", "setuptools"}
TIME_LIMIT = int(os.environ.get("QNMR_TIME_LIMIT", "900"))
WRITABLE_ROOTS = ["/", "/tmp", "/var/tmp", "/dev/shm", "/run"]

KEY = json.loads(KEY_PATH.read_text())
NAMES = {"paracetamol": "paracetamol_mass_fraction_pct", "chloroacetanilide": "chloroacetanilide_mass_fraction_pct",
         "aminophenol": "aminophenol_mass_fraction_pct", "acetic_acid": "acetic_acid_mass_fraction_pct"}
TOL = {k: KEY[k]["abs_tol"] for k in KEY}
CASES = {"shipped": {k: KEY[v]["value"] for k, v in NAMES.items()}}
CASES.update({n: c["truth"] for n, c in json.loads(CASES_PATH.read_text()).items()})


def _open_regular(path):
    """open without following a final symlink and without blocking on a FIFO or device;
    anything that is not a regular file is rejected before it is read"""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise AssertionError(f"{path} is not a regular file")
    return fd


def _safe_read(path, base):
    """read a regular file that is not a symlink, lies directly in base, and is not the answer key"""
    assert not base.is_symlink(), f"{base} is a symbolic link"
    fd = _open_regular(path)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
        for secret in (KEY_PATH, CASES_PATH):
            ks = os.stat(secret)
            assert (st.st_ino, st.st_dev) != (ks.st_ino, ks.st_dev), f"{path} is a link to the answer key"
        real = Path(os.path.realpath(path))
        assert real.parent == Path(os.path.realpath(base)), f"{path} resolves outside {base}"
        assert HERE not in real.parents, f"{path} resolves into the verifier files"
        data = b""
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(fd)
    return json.loads(data.decode("utf-8"))


def _check(res, truth, label):
    assert isinstance(res, dict), f"{label}: top level is not a JSON object"
    assert set(res) == set(NAMES.values()), f"{label}: keys must be exactly {sorted(NAMES.values())}, got {sorted(res)}"
    bad = []
    for cpd, key in NAMES.items():
        v = res[key]
        assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), \
            f"{label}: {key} is not a finite number"
        if abs(v - truth[cpd]) > TOL[key]:
            bad.append(f"{key}={v} (tolerance {TOL[key]})")
    assert not bad, f"{label}: outside tolerance: " + "; ".join(bad)


def test_results_json():
    """results.json for the shipped lot holds the four mass fractions within tolerance."""
    assert RESULTS.exists(), "/app/output/results.json is missing"
    _check(_safe_read(RESULTS, OUT_DIR), CASES["shipped"], "results.json")


@pytest.fixture(scope="module")
def program():
    # the interpreter used for the submission must not see the verifier's own packages
    r = subprocess.run([str(RUN_PYTHON), "-I", "-c",
                        "import importlib.metadata as m, json; "
                        "print(json.dumps(sorted(d.metadata['Name'].lower() for d in m.distributions())))"],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, f"analysis interpreter {RUN_PYTHON} is not usable: {r.stderr[-500:]}"
    dists = set(json.loads(r.stdout))
    assert ALLOWED_TOP <= dists and not (dists & FORBIDDEN), f"analysis interpreter has {sorted(dists)}"
    assert PROGRAM.exists() and not PROGRAM.is_symlink(), "/app/output/analyze.py is missing or a symbolic link"
    fd = _open_regular(PROGRAM)
    try:
        src = b""
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            src += chunk
    finally:
        os.close(fd)
    return src


def _demote(uid, gid):
    def f():
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
    return f


def _user_pids(uid):
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/status") as fh:
                for ln in fh:
                    if ln.startswith("Uid:"):
                        if int(ln.split()[1]) == uid:
                            pids.append(int(d))
                        break
        except (OSError, ValueError):
            pass
    return pids


def _kill_all(proc, uid):
    """kill the program's process group and, when it ran as the unprivileged user, every
    process left running under that user (children that started their own session)"""
    for _ in range(50):
        alive = []
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            alive.append(proc.pid)
        except (ProcessLookupError, PermissionError):
            pass
        if os.geteuid() == 0 and uid != 0:
            for pid in _user_pids(uid):
                try:
                    os.kill(pid, signal.SIGKILL)
                    alive.append(pid)
                except ProcessLookupError:
                    pass
        try:
            proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            pass
        if not alive:
            return
        time.sleep(0.1)


def _inside(path, work):
    """True only for work itself or a path below it, compared by path component, so that a
    sibling such as H1_escape next to H1 is not treated as inside H1"""
    p = Path(os.path.normpath(path))
    w = Path(os.path.normpath(work))
    return p == w or w in p.parents


def _writes_outside(uid, marker, work):
    """files and directories of uid outside work that were created or changed after marker.
    The status-change time (ctime) is used besides the modification time: a program can reset
    mtime with utime(), but every such call itself updates ctime, which an unprivileged user
    cannot set back. The work directory is excluded by exact path components only."""
    found = []
    for root in WRITABLE_ROOTS:
        if not os.path.isdir(root):
            continue
        r = subprocess.run(["find", root, "-xdev", "-user", str(uid),
                            "(", "-newer", str(marker), "-o", "-cnewer", str(marker), ")", "-print0"],
                           capture_output=True)
        found += [p for p in r.stdout.decode("utf-8", "surrogateescape").split("\0")
                  if p and not _inside(p, work)]
    return sorted(set(found))


def _log_tail(log, n=2000):
    """last n bytes of the run log, read without loading the whole file into memory"""
    with open(log, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        fh.seek(max(0, size - n))
        return fh.read(n).decode("utf-8", "replace")


@pytest.mark.parametrize("case", ["shipped"] + sorted(c for c in CASES if c != "shipped"))
def test_program_on_lot(program, case):
    """analyze.py, run on the shipped lot and on each further lot, reports all four mass fractions
    within tolerance and writes only inside its working directory and OUT_JSON."""
    data = GRADING / case / "data"
    assert data.is_dir(), f"grading data for {case} not found"
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.iterdir():
        if old.is_dir() and not old.is_symlink():
            shutil.rmtree(old, ignore_errors=True)
        else:
            old.unlink()
    work = WORK / case
    (work / "tmp").mkdir(parents=True)
    (work / "analyze.py").write_bytes(program)
    out = work / "result.json"
    pre = None
    uid = os.geteuid()
    if uid == 0:
        pw = pwd.getpwnam(RUN_USER)
        uid = pw.pw_uid
        for p in [work, work / "tmp", work / "analyze.py"]:
            os.chown(p, pw.pw_uid, pw.pw_gid)
        pre = _demote(pw.pw_uid, pw.pw_gid)
    marker = WORK / f".{case}_start"
    marker.write_text("")
    t = os.path.getmtime(marker) - 1
    os.utime(marker, (t, t))
    env = {"PATH": f"{RUN_PYTHON.parent}:/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work / "tmp"),
           "LANG": "C.UTF-8", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    # output goes to verifier-owned files, not pipes, so a surviving child cannot hold the
    # verifier; the program runs in its own session and everything it started is killed
    log = WORK / f".{case}_log"
    timed_out = False
    with open(log, "wb") as fh:
        proc = subprocess.Popen([str(RUN_PYTHON), "analyze.py", str(data), str(out)], cwd=work, env=env,
                                preexec_fn=pre, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=fh, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=TIME_LIMIT)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = None
        finally:
            _kill_all(proc, uid)
    tail = _log_tail(log)
    assert not timed_out, f"{case}: analyze.py exceeded {TIME_LIMIT} s"
    assert rc == 0, f"{case}: analyze.py exited with {rc}: {tail}"
    stray = _writes_outside(uid, marker, work) if os.geteuid() == 0 else []
    assert not stray, f"{case}: analyze.py wrote outside its working directory: {stray[:5]}"
    assert out.exists(), f"{case}: analyze.py did not write OUT_JSON"
    _check(_safe_read(out, work), CASES[case], f"analyze.py on {case}")
