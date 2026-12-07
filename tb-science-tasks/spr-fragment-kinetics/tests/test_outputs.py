"""Checks for the spr-fragment-kinetics task.

The deliverables are /app/output/results.json (values for /app/data) and /app/output/analyze.py.
The program is run on the shipped data set and on three further data sets (staged into /grading at
verifier-image build), as an unprivileged user whose write access everywhere outside its working
directory is removed for the duration of each run; every output must give the association rate constant, the dissociation rate
constant and the equilibrium dissociation constant within the stated relative tolerances.
"""
import json, os, pwd, shutil, signal, stat, subprocess, time
import pytest

OUT_DIR = "/app/output"
GRADING = "/grading"
PY = "/opt/analysis-env/bin/python3"
KEYS = ("ka_per_M_per_s", "kd_per_s", "KD_nM")
KD_CONSISTENCY = 0.002   # stated in instruction.md: KD_nM = 1e9 * kd / ka within 0.2 %.
# Rounding each of the three reported values to 4 significant figures changes KD / (1e9 kd / ka) by at
# most 3 x 0.05 % = 0.15 %, so 0.2 % accepts any such rounding; it is 30 times smaller than the 6 %
# accuracy band, so it cannot hide an inconsistent KD (see README, Verification).
RUN_TIMEOUT = 900
RUNNER = "runner"
SETS = ("shipped", "H1", "H2", "H3")

with open("/tests/expected.json") as _fh:
    _EXP = json.load(_fh)
TRUTH, TOL = _EXP["truth"], _EXP["tolerance"]


def safe_read(path, base):
    """Read a regular file without following links; it must resolve inside base."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
        real = os.path.realpath(path)
        assert os.path.commonpath([real, os.path.realpath(base)]) == os.path.realpath(base), \
            f"{path} resolves outside {base}"
        t = os.stat("/tests/expected.json")
        assert (st.st_dev, st.st_ino) != (t.st_dev, t.st_ino), "output is a link to the answer file"
        assert st.st_size < 1 << 20, f"{path} is unexpectedly large"
        data = b""
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            data += chunk
        return data.decode("utf-8")
    finally:
        os.close(fd)


def check_values(obj, name):
    """Contract first (keys, finite positive numbers), then KD = 1e9 * kd / ka within 0.2 %, then the
    three relative tolerances against the true values."""
    assert isinstance(obj, dict), "output must be a JSON object"
    assert set(obj) == set(KEYS), f"output keys must be exactly {sorted(KEYS)}, got {sorted(obj)}"
    for k in KEYS:
        v = obj[k]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{k} must be a number"
        assert v == v and abs(v) != float("inf"), f"{k} must be finite"
    for k in KEYS:
        assert obj[k] > 0, f"{k} must be positive"
    kd_ka = 1e9 * obj["kd_per_s"] / obj["ka_per_M_per_s"]
    assert abs(obj["KD_nM"] / kd_ka - 1) <= KD_CONSISTENCY, (
        f"{name}: KD_nM {obj['KD_nM']:.6g} is not 1e9 * kd_per_s / ka_per_M_per_s = {kd_ka:.6g} "
        f"(limit {KD_CONSISTENCY:.1%})")
    t = TRUTH[name]
    bad = []
    for k in KEYS:
        rel = obj[k] / t[k] - 1
        if abs(rel) > TOL[k]:
            bad.append(f"{k}: {obj[k]:.5g} vs true {t[k]:.5g} ({rel:+.2%}, limit {TOL[k]:.0%})")
    assert not bad, f"{name}: " + "; ".join(bad)


@pytest.fixture(scope="session")
def interpreter_ok():
    """The submitted program runs in an interpreter that has the four stated packages and nothing
    from the verifier's own tooling."""
    code = ("import importlib.metadata as m, json; "
            "print(json.dumps(sorted(d.metadata['Name'].lower() for d in m.distributions())))")
    names = json.loads(subprocess.run([PY, "-c", code], capture_output=True, text=True, check=True).stdout)
    for need in ("numpy", "scipy", "pandas", "matplotlib"):
        assert need in names, f"{need} missing from the analysis interpreter"
    for absent in ("pytest", "pytest-json-ctrf", "pip", "setuptools"):
        assert absent not in names, f"{absent} must not be visible to the submitted program"
    return True


def test_results_json():
    """/app/output/results.json holds the three constants for /app/data within the tolerances."""
    text = safe_read(os.path.join(OUT_DIR, "results.json"), OUT_DIR)
    check_values(json.loads(text), "shipped")


def _kill_runner_processes():
    uid = pwd.getpwnam(RUNNER).pw_uid
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid == uid:
                os.kill(int(pid), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass


FIND = ["find", "/", "/tmp", "/var/tmp", "/dev/shm", "/run", "-xdev", "-user", RUNNER, "-not", "-path", "/proc/*"]


def runner_paths(extra=()):
    """Paths owned by the runner on the container's filesystem, the temporary directories and the
    writable directories on separate mounts (extra)."""
    cmd = FIND[:1] + list(extra) + FIND[1:]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.split()


# Every path the runner user could write to, outside its working directory: found by running find as
# that user (access(2) with its own uid). Character devices such as /dev/null and symbolic links are
# not storage and are left alone; /proc and /sys are per-process kernel interfaces.
SCAN = ["find", "/", "(", "-path", "/proc", "-o", "-path", "/sys", ")", "-prune", "-o",
        "-writable", "-not", "-type", "c", "-not", "-type", "l", "-print"]


def runner_writable(work, demote):
    out = subprocess.run(SCAN, capture_output=True, text=True, preexec_fn=demote,
                         env={"PATH": "/usr/bin:/bin"}).stdout.split("\n")
    return [p for p in out if p and p != work and not p.startswith(work + "/")]


# Standard temporary locations: always made unwritable for the runner during a run.
TEMP_DIRS = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock", "/dev/mqueue")


def _root_dev():
    return os.stat("/").st_dev


def _own_dir(p, root_dev):
    """True for paths on the container's own root filesystem or in a standard temporary directory.
    Anything else lives on a separate mount (the harness's log and artifact mounts among them), which
    the harness may write to while a program runs; those are never modified and only checked for
    entries the runner leaves behind."""
    if p in TEMP_DIRS or p.startswith(tuple(d + "/" for d in TEMP_DIRS)):
        return True
    try:
        return os.lstat(p).st_dev == root_dev
    except OSError:
        return False


def _snap(p, full):
    st = os.lstat(p)
    entries = tuple(sorted(os.listdir(p))) if stat.S_ISDIR(st.st_mode) else None
    if not full:
        return (None, None, None, entries)
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, entries)


def lock_down(work, pw, demote):
    """Stop the runner from writing outside work during the run.

    1. On the container's own filesystem and in the standard temporary directories, every path the
       runner can write to outside work loses that write access for the run (ownership and mode are
       saved for restore()); a path whose permissions cannot be changed is skipped.
    2. Whatever is still writable there is snapshotted (modification and change times, size, and for
       directories the list of entries): creating, changing or deleting anything in a directory changes
       its times, so even a file that is written and removed again shows up in check_unchanged().
    3. Writable directories on separate mounts (the harness's own log and artifact mounts, which the
       harness may write to during the run) are neither modified nor snapshotted; they are added to the
       ownership check after the run, which finds any file the runner leaves there. The verifier's own
       stdout and stderr files are never snapshotted.
    """
    root_dev = _root_dev()
    saved = []
    for p in runner_writable(work, demote):
        if not _own_dir(p, root_dev):
            continue
        try:
            st = os.lstat(p)
            saved.append((p, st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)))
            if st.st_uid == pw.pw_uid:
                os.chown(p, 0, 0)
            os.chmod(p, stat.S_IMODE(st.st_mode) & ~0o222)
        except OSError:
            continue
    own = set()
    for fd in (1, 2):
        try:
            st = os.fstat(fd)
            own.add((st.st_dev, st.st_ino))
        except OSError:
            pass
    watch, mounts = {}, []
    for p in runner_writable(work, demote):
        try:
            st = os.lstat(p)
            if (st.st_dev, st.st_ino) in own:
                continue
            if not _own_dir(p, root_dev):
                if stat.S_ISDIR(st.st_mode):
                    mounts.append(p)
                continue
            watch[p] = (True, _snap(p, True))
        except OSError:
            continue
    print(f"write check: {len(saved)} path(s) locked; still writable: {sorted(watch)[:8]} (watched), "
          f"{sorted(mounts)[:8]} (separate mounts, ownership check only)")
    return saved, watch, mounts


def check_unchanged(watch):
    changed = []
    for p, (full, before) in watch.items():
        try:
            now = _snap(p, full)
        except OSError:
            now = None
        if now != before:
            changed.append(p)
    return changed


def restore(saved):
    for p, uid, gid, mode in reversed(saved):
        try:
            os.chown(p, uid, gid)
            os.chmod(p, mode)
        except OSError:
            pass


def run_program(name, tmp_root="/var/lib/grading-runs"):
    pw = pwd.getpwnam(RUNNER)
    code = safe_read(os.path.join(OUT_DIR, "analyze.py"), OUT_DIR)
    shutil.rmtree(tmp_root, ignore_errors=True)
    work = os.path.join(tmp_root, name)
    os.makedirs(work)
    os.chmod(tmp_root, 0o755)
    # analyze.py and any other regular .py files the agent placed next to it (helper modules)
    for f in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, f)
        if f.endswith(".py") and stat.S_ISREG(os.lstat(p).st_mode):
            with open(os.path.join(work, f), "w") as fh:
                fh.write(code if f == "analyze.py" else safe_read(p, OUT_DIR))
    out_json = os.path.join(work, "result.json")
    for dirpath, dirs, files in os.walk(work):
        os.chown(dirpath, pw.pw_uid, pw.pw_gid)
        for f in files:
            os.chown(os.path.join(dirpath, f), pw.pw_uid, pw.pw_gid)
    marker = os.path.join(tmp_root, ".marker")
    open(marker, "w").close()
    past = time.time() - 1
    os.utime(marker, (past, past))
    env = {"PATH": "/opt/analysis-env/bin:/usr/bin:/bin", "HOME": work, "TMPDIR": work,
           "MPLCONFIGDIR": work, "LANG": "C.UTF-8",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def demote():
        os.setgid(pw.pw_gid)
        os.setgroups([])
        os.setuid(pw.pw_uid)

    saved, watch, mounts = lock_down(work, pw, demote)
    before = set(runner_paths(mounts))
    data = os.path.join(GRADING, name, "data")
    so_p, se_p = os.path.join(tmp_root, "stdout.log"), os.path.join(tmp_root, "stderr.log")
    with open(so_p, "wb") as so, open(se_p, "wb") as se:
        proc = subprocess.Popen([PY, os.path.join(work, "analyze.py"), data, out_json], cwd=work, env=env,
                                stdin=subprocess.DEVNULL, stdout=so, stderr=se, preexec_fn=demote,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _kill_runner_processes()
            touched = check_unchanged(watch)
            restore(saved)
    err = open(se_p, errors="replace").read()[-2000:]
    assert rc is not None, f"{name}: analyze.py did not finish within {RUN_TIMEOUT} s"
    assert rc == 0, f"{name}: analyze.py exited with status {rc}\n{err}"
    # second line of defence after the run: nothing outside work may be new or changed by the runner
    changed = set(subprocess.run(FIND[:1] + mounts + FIND[1:] + ["-cnewer", marker, "-not", "-path", f"{work}*"],
                                 capture_output=True, text=True).stdout.split())
    after = set(runner_paths(mounts))
    new_paths = after - before - {p for p in after if p.startswith(work)}
    # paths whose ownership or mode the verifier itself changed and restored (their ctime moved); they
    # were not writable by the runner during the run
    changed -= {p for p, *_ in saved}
    found = sorted(changed | new_paths | set(touched))
    assert not found, f"{name}: analyze.py wrote outside its working directory: {found[:5]}"
    return json.loads(safe_read(out_json, work))


@pytest.mark.parametrize("name", SETS)
def test_program(name, interpreter_ok):
    """analyze.py, run in isolation on a graded data set (the shipped one or one of three further
    sets), writes the three constants within the tolerances."""
    check_values(run_program(name), name)
