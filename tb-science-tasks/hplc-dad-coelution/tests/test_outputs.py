"""Checks for hplc-dad-coelution. Every test must pass for reward 1.

Shipped sequence, /app/output/results.json:
  1. contract: a regular file holding a JSON object with exactly the five keys, of the
     stated types, finite, impurity_D_percent 0 when impurity_D_present is false;
  2. values: D call, assay, B, C and D within the stated tolerances (expected.json).
/app/output/analyze.py, run on the shipped sequence and on three further sequences of the
same method (written into /grading when the verifier image is built; their answers in
heldout/cases.json, unreadable to the program), each as an unprivileged user in a private
working directory, without network, within 900 s:
  3. it exits with status 0 within the time limit and writes OUT_JSON (on the limit, the
     program and everything it started are killed);
  4. it creates or changes no file outside its working directory;
  5. OUT_JSON satisfies the same contract as results.json;
  6. OUT_JSON satisfies the same tolerances.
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

OUT_DIR = Path(os.environ.get("HPLC_OUT_DIR", "/app/output"))
RESULTS = OUT_DIR / "results.json"
PROGRAM = OUT_DIR / "analyze.py"
HERE = Path(__file__).parent
KEY_PATH = HERE / "expected.json"
KEY = json.loads(KEY_PATH.read_text())
CASES = json.loads((HERE / "heldout" / "cases.json").read_text())
CASES["shipped"] = {"truth": {
    "assay_A_percent": KEY["assay_A_percent"]["value"], "B_percent": KEY["impurity_B_percent"]["value"],
    "C_percent": KEY["impurity_C_percent"]["value"],
    "D_percent": KEY["impurity_D_percent"]["value"] if KEY["impurity_D_present"] else 0.0}}
CASE_NAMES = ["shipped"] + sorted(c for c in CASES if c != "shipped")
WRITABLE_ROOTS = ["/", "/tmp", "/var/tmp", "/dev/shm", "/run"]
GRADING = Path(os.environ.get("HPLC_GRADING_DIR", "/grading"))
WORK = Path(os.environ.get("HPLC_WORK_DIR", "/grading_work"))
TIME_LIMIT_S = int(os.environ.get("HPLC_TIME_LIMIT_S", "900"))
RUN_USER = "runner"

KEYS = {"assay_A_percent", "impurity_B_percent", "impurity_C_percent", "impurity_D_present", "impurity_D_percent"}
NUMBER_KEYS = ["assay_A_percent", "impurity_B_percent", "impurity_C_percent", "impurity_D_percent"]
TRUTH_KEY = {"assay_A_percent": "assay_A_percent", "impurity_B_percent": "B_percent",
             "impurity_C_percent": "C_percent", "impurity_D_percent": "D_percent"}
# relative tolerances, one source: expected.json
REL_TOL = {k: KEY[k]["rel_tol"] for k in NUMBER_KEYS}


# ---------------------------------------------------------------- helpers
def _safe_read(path, base):
    """Read a JSON file that must be a regular file directly inside base."""
    assert path.exists(), f"{path} not found"
    assert not base.is_symlink(), f"{base} is a symbolic link"
    assert not path.is_symlink(), f"{path.name} is a symbolic link"
    real = path.resolve(strict=True)
    assert real.parent == base.resolve(strict=True), f"{path.name} resolves outside {base}"
    assert HERE.resolve() not in real.parents, f"{path.name} resolves into the verifier files"
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{path.name} is not a regular file"
        key_st = os.stat(KEY_PATH)
        assert (st.st_dev, st.st_ino) != (key_st.st_dev, key_st.st_ino), f"{path.name} is the answer key"
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            fd = None
            try:
                data = json.load(f)
            except ValueError as exc:
                pytest.fail(f"{path.name} is not valid JSON: {exc}")
    finally:
        if fd is not None:
            os.close(fd)
    assert isinstance(data, dict), f"{path.name} must hold a JSON object"
    return data


def _check_contract(res, label):
    """Keys, types, finiteness, and impurity_D_percent = 0 when D is reported absent."""
    assert set(res) == KEYS, f"{label}: the object must have exactly the keys {sorted(KEYS)}, got {sorted(res)}"
    assert isinstance(res["impurity_D_present"], bool), f"{label}: impurity_D_present must be true or false"
    for key in NUMBER_KEYS:
        v = res[key]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{label}: {key} must be a number"
        assert math.isfinite(v), f"{label}: {key} must be finite"
    if not res["impurity_D_present"]:
        assert res["impurity_D_percent"] == 0, (
            f"{label}: impurity_D_percent must be 0 when impurity_D_present is false, got {res['impurity_D_percent']}")


def _check_values(res, truth, label):
    """D call exact; assay, B, C (and D when present) within their relative tolerances."""
    present = truth["D_percent"] > 0
    assert res["impurity_D_present"] == present, (
        f"{label}: impurity_D_present is {res['impurity_D_present']}, expected {present}")
    for key in NUMBER_KEYS:
        got, want = float(res[key]), truth[TRUTH_KEY[key]]
        if key == "impurity_D_percent" and not present:
            continue                      # already 0 by the contract check
        allowed = REL_TOL[key] * want
        assert abs(got - want) <= allowed, (
            f"{label}: {key} {got:.5f}, expected {want} within ±{100 * REL_TOL[key]:g} % (±{allowed:.5f})")


# ---------------------------------------------------------------- shipped sequence
@pytest.fixture(scope="module")
def res():
    return _safe_read(RESULTS, OUT_DIR)


def test_results_json_contract(res):
    """results.json is a regular JSON object with exactly the five keys, typed and finite, D percent 0 if D absent."""
    _check_contract(res, "results.json")


def test_results_json_values(res):
    """results.json reports the D call, assay, B, C and D for /app/data within the stated tolerances."""
    _check_contract(res, "results.json")
    _check_values(res, CASES["shipped"]["truth"], "results.json")


# ---------------------------------------------------------------- analyze.py on each sequence
def _demote(uid, gid):
    def f():
        os.setsid()
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
        os.umask(0o077)
    return f


@pytest.fixture(scope="module")
def program():
    assert PROGRAM.exists(), f"{PROGRAM} not found"
    assert not PROGRAM.is_symlink(), "analyze.py is a symbolic link"
    st = os.lstat(PROGRAM)
    assert stat.S_ISREG(st.st_mode), "analyze.py is not a regular file"
    return PROGRAM.read_bytes()


def _writes_outside(uid, marker, work):
    """files owned by the program's user, created, modified, renamed or re-permissioned during its run
    (modification or status-change time after the start marker), outside its working directory"""
    found = []
    for root in WRITABLE_ROOTS:
        if not os.path.isdir(root):
            continue
        # -cnewer as well as -newer: a copy that keeps its source's old mtime (shutil.copy2,
        # cp -p, touch -d) still gets a new status-change time, which a program cannot set back
        r = subprocess.run(["find", root, "-xdev", "-user", str(uid), "(", "-newer", str(marker), "-o",
                            "-cnewer", str(marker), ")", "-not", "-path", f"{work}*", "-print"],
                           capture_output=True, text=True)
        found += [line for line in r.stdout.splitlines() if line and not line.startswith(str(work))]
    return sorted(set(found))


def _kill_tree(proc, uid):
    """Kill the program's session and, when it ran as its own user, every process of that user
    (a child that started a new session or detached is caught too); then reap the program."""
    for _ in range(50):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        left = []
        if uid is not None:
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/status") as f:
                        st = f.read()
                except OSError:
                    continue
                ruid = next((ln.split()[1] for ln in st.splitlines() if ln.startswith("Uid:")), None)
                state = next((ln.split()[1] for ln in st.splitlines() if ln.startswith("State:")), "")
                if ruid == str(uid) and state != "Z":
                    left.append(int(d))
                    try:
                        os.kill(int(d), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
        try:
            proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            continue
        if not left:
            break
        time.sleep(0.1)


@pytest.fixture(scope="module", params=CASE_NAMES)
def run(request, program):
    """Run analyze.py once per sequence; every check on that run uses this record."""
    case = request.param
    data = GRADING / case / "data"
    assert (data / "sequence.json").exists(), f"grading data for {case} missing"
    work = WORK / case
    for old in WORK.iterdir() if WORK.is_dir() else []:  # earlier runs, already checked
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() and not old.is_symlink() else old.unlink()
    (work / "tmp").mkdir(parents=True)
    (work / "analyze.py").write_bytes(program)
    out = work / "result.json"
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work / "tmp"),
           "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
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
    os.utime(marker, (os.path.getmtime(marker) - 1,) * 2)
    rec = {"case": case, "work": work, "out": out, "timeout": False, "returncode": None, "stderr": ""}
    # output goes to a root-owned file, not a pipe: nothing the program leaves running can
    # hold the verifier up after the time limit
    log = WORK / f".{case}_stderr"
    with open(log, "wb") as err:
        proc = subprocess.Popen(["python3", str(work / "analyze.py"), str(data), str(out)], cwd=work, env=env,
                                preexec_fn=pre, start_new_session=pre is None,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
        try:
            rec["returncode"] = proc.wait(timeout=TIME_LIMIT_S)
        except subprocess.TimeoutExpired:
            rec["timeout"] = True
        finally:
            _kill_tree(proc, uid if os.geteuid() == 0 else None)
    rec["stderr"] = log.read_bytes()[-2000:].decode("utf-8", "replace")
    rec["stray"] = _writes_outside(uid, marker, work) if os.geteuid() == 0 else []
    return rec


def _require_output(run):
    if run["timeout"] or run["returncode"] != 0 or not run["out"].exists():
        pytest.fail(f"{run['case']}: no output to check (see test_program_runs)")
    return _safe_read(run["out"], run["work"])


def test_program_runs(run):
    """analyze.py exits with status 0 within 900 s and writes OUT_JSON."""
    assert not run["timeout"], f"{run['case']}: analyze.py did not finish within {TIME_LIMIT_S} s"
    assert run["returncode"] == 0, f"{run['case']}: analyze.py exited with {run['returncode']}: {run['stderr']}"
    assert run["out"].exists(), f"{run['case']}: analyze.py did not write {run['out'].name}"


def test_program_writes_only_in_workdir(run):
    """analyze.py creates or changes no file outside its working directory (OUT_JSON is inside it)."""
    assert not run["stray"], f"{run['case']}: analyze.py wrote outside its working directory: {run['stray'][:5]}"


def test_program_output_contract(run):
    """OUT_JSON is a regular JSON object with exactly the five keys, typed and finite, D percent 0 if D absent."""
    _check_contract(_require_output(run), run["case"])


def test_program_output_values(run):
    """OUT_JSON reports the D call, assay, B, C and D of that sequence within the stated tolerances."""
    res = _require_output(run)
    _check_contract(res, run["case"])
    _check_values(res, CASES[run["case"]]["truth"], run["case"])
