"""Verifier for epr-spin-quantitation.

The deliverables are /app/output/results.json (result for /app/data) and
/app/output/analyze.py.  analyze.py is run as an unprivileged user on the
shipped measurement set (from /app/data, the path the instruction names; a
byte copy of the files the agent was given) and on eight held-out sets built into /grading at
verifier-image build (H1-H3 general, H4/H5 at the corners of the published
concentration ranges, H6 extreme acquisition settings, H7 stronger microwave
saturation, H8 higher noise and background), and a second time on the shipped
set (again from /app/data) to check that repeated runs agree.  The true concentrations of each set
are in /grading/<lot>/expected.json, readable by root only.
"""
import filecmp
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import time
from importlib import metadata

import pytest

OUT_DIR = "/app/output"
GRADING = "/grading"
APP_DATA = "/app/data"  # the shipped set is run from the path the instruction names
PY = "/opt/analysis-env/bin/python3"
RUNNER = "runner"
RUN_ROOT = "/srv/epr-runs"  # root-owned; one runner-owned working directory per run
LOTS = ["shipped", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]
TIMEOUT_S = 900
KEYS = {"cu_I_uM", "cu_II_uM", "tempo_uM", "cu_II_present"}

TOL_CU_I_REL = 0.005    # +-0.5 %
TOL_CU_II_ABS = 1.5     # +-1.5 uM
TOL_TEMPO_REL = 0.005   # +-0.5 %
TOL_EPS = 1e-9          # relative allowance so a value exactly on a tolerance boundary is accepted
REPRO_REL = 1e-6        # repeated runs on one measurement set must agree to 1 part in 10^6
_RESULTS = {}           # first-run results, for the reproducibility check


def _expected(lot):
    with open(os.path.join(GRADING, lot, "expected.json")) as f:
        return json.load(f)


def _data_dir(lot):
    """Directory passed as DATA_DIR: /app/data for the shipped set, /grading/<lot>/data otherwise.

    Before each shipped run /app/data is checked to be a root-owned, read-only byte
    copy of the shipped files (/grading/shipped/data) and is recreated if not.
    """
    if lot != "shipped":
        return os.path.join(GRADING, lot, "data")
    ref = os.path.join(GRADING, "shipped", "data")
    names = sorted(os.listdir(ref))
    ok = (os.path.isdir(APP_DATA) and not os.path.islink(APP_DATA)
          and sorted(os.listdir(APP_DATA)) == names
          and all(os.path.isfile(os.path.join(APP_DATA, n)) and not os.path.islink(os.path.join(APP_DATA, n))
                  and filecmp.cmp(os.path.join(ref, n), os.path.join(APP_DATA, n), shallow=False)
                  for n in names))
    if not ok:
        if os.path.islink(APP_DATA) or os.path.isfile(APP_DATA):
            os.unlink(APP_DATA)
        shutil.rmtree(APP_DATA, ignore_errors=True)
        shutil.copytree(ref, APP_DATA)
    os.makedirs("/app", exist_ok=True)
    for path in ["/app", APP_DATA] + [os.path.join(APP_DATA, n) for n in names]:
        os.chown(path, 0, 0)
        os.chmod(path, 0o755 if os.path.isdir(path) else 0o644)
    return APP_DATA


def _answer_inodes():
    s = set()
    for lot in LOTS:
        st = os.stat(os.path.join(GRADING, lot, "expected.json"))
        s.add((st.st_dev, st.st_ino))
    return s


def safe_read_json(path, base):
    """Read an agent-produced JSON file without following links or blocking."""
    real = os.path.realpath(path)
    assert os.path.commonpath([real, os.path.realpath(base)]) == os.path.realpath(base), "output outside its directory"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), "output is not a regular file"
        assert (st.st_dev, st.st_ino) not in _answer_inodes(), "output is linked to an answer file"
        chunks = []
        while True:
            b = os.read(fd, 1 << 16)
            if not b:
                break
            chunks.append(b)
    finally:
        os.close(fd)
    return json.loads(b"".join(chunks).decode("utf-8"))


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_result(res, truth):
    """Return a list of failure messages (empty when the result is correct)."""
    fails = []
    if not isinstance(res, dict) or set(res) != KEYS:
        return [f"keys must be exactly {sorted(KEYS)}"]
    for k in ("cu_I_uM", "cu_II_uM", "tempo_uM"):
        if not _is_num(res[k]):
            fails.append(f"{k} is not a finite number")
    if not isinstance(res["cu_II_present"], bool):
        fails.append("cu_II_present is not a boolean")
    if fails:
        return fails
    tI, tII, tT = truth["cu_I_uM"], truth["cu_II_uM"], truth["tempo_uM"]
    if abs(res["cu_I_uM"] - tI) > TOL_CU_I_REL * tI * (1 + TOL_EPS):
        fails.append(f"cu_I_uM {res['cu_I_uM']:.2f} vs true {tI:.2f} "
                     f"(allowed +-{TOL_CU_I_REL * tI:.3f} uM = +-{100 * TOL_CU_I_REL:.1f} %)")
    present = tII > 0
    if res["cu_II_present"] != present:
        fails.append(f"cu_II_present {res['cu_II_present']} vs true {present}")
    elif present and abs(res["cu_II_uM"] - tII) > TOL_CU_II_ABS * (1 + TOL_EPS):
        fails.append(f"cu_II_uM {res['cu_II_uM']:.2f} vs true {tII:.2f} (allowed +-{TOL_CU_II_ABS:.1f} uM)")
    elif not present and res["cu_II_uM"] != 0:
        fails.append(f"cu_II_uM {res['cu_II_uM']} must be 0 when environment II is absent")
    if abs(res["tempo_uM"] - tT) > TOL_TEMPO_REL * tT * (1 + TOL_EPS):
        fails.append(f"tempo_uM {res['tempo_uM']:.2f} vs true {tT:.2f} "
                     f"(allowed +-{TOL_TEMPO_REL * tT:.3f} uM = +-{100 * TOL_TEMPO_REL:.1f} %)")
    return fails


def test_results_json():
    """results.json for /app/data has the four keys and correct concentrations."""
    path = os.path.join(OUT_DIR, "results.json")
    assert os.path.lexists(path), f"{path} is missing"
    res = safe_read_json(path, OUT_DIR)
    fails = check_result(res, _expected("shipped"))
    assert not fails, "; ".join(fails)


# --------------------------------------------------------------- program runs
def _runner_ids():
    import pwd
    pw = pwd.getpwnam(RUNNER)
    return pw.pw_uid, pw.pw_gid, pw.pw_dir


def _kill_runner_processes(uid):
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid == uid:
                os.kill(int(pid), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass


@pytest.fixture(scope="module")
def program():
    """Stage analyze.py for the unprivileged runner and check the interpreter."""
    src = os.path.join(OUT_DIR, "analyze.py")
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), "analyze.py is not a regular file"
        code = b""
        while True:
            b = os.read(fd, 1 << 16)
            if not b:
                break
            code += b
    finally:
        os.close(fd)
    # the interpreter offers exactly the stated packages (plus their dependencies)
    out = subprocess.run([PY, "-c", "import importlib.metadata as m;print('\\n'.join(sorted(d.metadata['Name'].lower() for d in m.distributions())))"],
                         capture_output=True, text=True, check=True).stdout.split()
    for pkg in ("numpy", "scipy", "pandas", "matplotlib"):
        assert pkg in out, f"{pkg} missing from the analysis interpreter"
    for pkg in ("pytest", "pytest-json-ctrf", "pip", "setuptools"):
        assert pkg not in out, f"{pkg} must not be visible to the program"
    uid, gid, _ = _runner_ids()
    home = RUN_ROOT
    os.makedirs(home, exist_ok=True)
    os.chmod(home, 0o755)
    stage = os.path.join(home, "prog")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    with open(os.path.join(stage, "analyze.py"), "wb") as f:
        f.write(code)
    os.chmod(stage, 0o755)
    os.chmod(os.path.join(stage, "analyze.py"), 0o644)
    return os.path.join(stage, "analyze.py"), uid, gid, home


def _log_tail(path, limit=3000):
    """Last part of a verifier-owned log file, for failure messages."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - limit))
            text = f.read().decode("utf-8", "replace").strip()
    except OSError:
        return "(no log)"
    return text or "(empty)"


def _lock_down(uid, gid, allowed):
    """While a program runs, remove its write access everywhere except `allowed`.

    World-writable files and directories (e.g. /tmp, /var/tmp, /dev/shm) lose
    their 'others' write bit, and anything the runner user owns outside
    `allowed` is handed to root, so a write elsewhere fails at once, even a
    file that would have been deleted again.  Returns the changes to undo."""
    out = subprocess.run(
        ["find", "/", "/tmp", "/var/tmp", "/dev/shm", "/run", "-xdev",
         "(", "-path", "/proc", "-o", "-path", "/sys", "-o", "-path", allowed, ")", "-prune", "-o",
         "(", "-type", "d", "-o", "-type", "f", ")",
         "(", "-perm", "-0002", "-o", "-user", RUNNER, "-o", "-group", RUNNER, ")", "-print0"],
        capture_output=True).stdout
    changed = []
    for raw in sorted(set(x for x in out.split(b"\0") if x)):
        path = raw.decode("utf-8", "surrogateescape")
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            continue
        changed.append((path, stat.S_IMODE(st.st_mode), st.st_uid, st.st_gid))
        if st.st_uid == uid or st.st_gid == gid:
            os.lchown(path, 0, 0)
        os.chmod(path, stat.S_IMODE(st.st_mode) & ~0o022 if st.st_gid == gid else stat.S_IMODE(st.st_mode) & ~0o002)
    return changed


def _restore(changed):
    for path, mode, u, g in changed:
        try:
            os.lchown(path, u, g)
            os.chmod(path, mode)
        except FileNotFoundError:
            pass


def _run(program, lot, tag=None):
    prog, uid, gid, home = program
    for old in os.listdir(home):
        if old.startswith("work_"):
            shutil.rmtree(os.path.join(home, old), ignore_errors=True)
    tag = tag or lot
    work = os.path.join(home, f"work_{tag}")
    os.makedirs(work)
    os.chown(work, uid, gid)
    os.chmod(work, 0o700)
    marker = f"/var/lib/verifier/marker_{tag}"
    os.makedirs("/var/lib/verifier", exist_ok=True)
    open(marker, "w").close()
    t0 = time.time() - 1
    os.utime(marker, (t0, t0))
    log_out = open(f"/var/lib/verifier/{tag}.out", "wb")
    log_err = open(f"/var/lib/verifier/{tag}.err", "wb")
    out_json = os.path.join(work, "result.json")
    env = {"HOME": work, "TMPDIR": work, "PATH": "/opt/analysis-env/bin:/usr/bin:/bin",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LANG": "C.UTF-8"}
    data_dir = _data_dir(lot)
    changed = _lock_down(uid, gid, work)
    timed_out = False
    try:
        p = subprocess.Popen([PY, prog, data_dir, out_json], cwd=work, env=env,
                             user=uid, group=gid, extra_groups=[], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=log_out, stderr=log_err)
        try:
            p.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _kill_runner_processes(uid)
            p.wait()
    finally:
        _restore(changed)
        log_out.close()
        log_err.close()
    err_log = f"/var/lib/verifier/{tag}.err"
    assert not timed_out, (f"analyze.py exceeded {TIMEOUT_S} s on {lot}; "
                           f"stderr tail:\n{_log_tail(err_log)}")
    assert p.returncode == 0, (f"analyze.py exited with {p.returncode} on {lot}; "
                               f"stderr tail:\n{_log_tail(err_log)}")
    # second check: nothing owned by the runner appeared outside the working directory
    found = subprocess.run(["find", "/", "/tmp", "/var/tmp", "/dev/shm", "/run", "-xdev", "-user", RUNNER,
                            "-newer", marker, "-not", "-path", work, "-not", "-path", work + "/*",
                            "-not", "-path", "/proc/*"], capture_output=True, text=True).stdout.split()
    assert not found, f"analyze.py wrote outside its working directory: {found[:5]}"
    if not os.path.lexists(out_json):
        raise AssertionError(f"analyze.py exited 0 on {lot} but wrote no {os.path.basename(out_json)}; "
                             f"stderr tail:\n{_log_tail(err_log)}")
    return safe_read_json(out_json, work)


@pytest.mark.parametrize("lot", LOTS)
def test_program(program, lot):
    """analyze.py gives a correct result on the shipped set (run as `analyze.py /app/data OUT_JSON`)
    and on every held-out set
    (general, range corners incl. 30 uM environment II, extreme acquisition settings,
    stronger saturation, higher noise and background)."""
    res = _run(program, lot)
    _RESULTS[lot] = res
    fails = check_result(res, _expected(lot))
    assert not fails, f"{lot}: " + "; ".join(fails)


def same_result(a, b):
    """Return a list of differences between two results (empty when they agree)."""
    diffs = []
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != KEYS or set(b) != KEYS:
        return [f"results must both have exactly the keys {sorted(KEYS)}"]
    if a["cu_II_present"] is not b["cu_II_present"]:
        diffs.append("cu_II_present differs between runs")
    for k in ("cu_I_uM", "cu_II_uM", "tempo_uM"):
        x, y = a[k], b[k]
        if not (_is_num(x) and _is_num(y)):
            diffs.append(f"{k} is not a finite number")
        elif abs(x - y) > REPRO_REL * max(abs(x), abs(y)):
            diffs.append(f"{k} differs between runs: {x!r} vs {y!r}")
    return diffs


def test_reproducible(program):
    """A second run of `analyze.py /app/data OUT_JSON` gives the same result as the first."""
    first = _RESULTS.get("shipped") or _run(program, "shipped", tag="shipped_a")
    second = _run(program, "shipped", tag="shipped_repeat")
    diffs = same_result(first, second)
    assert not diffs, "; ".join(diffs)
