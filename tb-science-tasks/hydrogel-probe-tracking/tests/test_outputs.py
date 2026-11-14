"""Verifier for the single-molecule tracking task.

Checks /app/output/results.json against the true values of the shipped recording and runs
/app/output/analyze.py, as an unprivileged user under the stated limits, on the shipped
recording and on three further recordings built into /grading when the verifier image was made.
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

OUT_DIR = Path("/app/output")
RESULTS = OUT_DIR / "results.json"
PROGRAM = OUT_DIR / "analyze.py"
GRADING = Path("/grading")
CASES = GRADING / "cases"
TRUTH = GRADING / "truth.json"
EXPECTED = Path("/tests/expected.json")
RUNS = Path("/grading_runs")
PYTHON = "/opt/analysis-env/bin/python3"
RUNNER = "runner"
TIME_LIMIT_S = 900
KEYS = {"D_fast_um2_per_s", "D_slow_um2_per_s", "f_fast"}

# Tolerances (see README, Verification): every error of the
# reference and of the standard measured-slab route on 26 calibration recordings within the
# stated ranges lies inside them, while dropping the defocalization correction or using a
# generic 0.7 um slab does not pass all four graded recordings.
TOL_D_FAST_REL = 0.10
TOL_D_SLOW_REL = 0.14
TOL_F_ABS = 0.05

HELD_OUT = ["H1", "H2", "H3"]


# --------------------------------------------------------------------------- helpers
def read_json_safely(path: Path, allowed_dir: Path) -> dict:
    """Open without following symlinks, require a regular file inside allowed_dir that is not
    a hard link to a grading file, then parse JSON."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        pytest.fail(f"cannot open {path} as a regular file: {exc}")
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
        real = Path(os.path.realpath(path))
        assert str(real).startswith(str(allowed_dir.resolve()) + os.sep), f"{path} resolves outside {allowed_dir}"
        for secret in (TRUTH, EXPECTED):
            if secret.exists():
                sst = os.stat(secret)
                assert (st.st_ino, st.st_dev) != (sst.st_ino, sst.st_dev), f"{path} is linked to a grading file"
        assert st.st_size < 1_000_000, f"{path} is unexpectedly large"
        data = b""
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(fd)
    try:
        obj = json.loads(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"{path} is not valid JSON: {exc}")
    assert isinstance(obj, dict), f"{path} must contain a JSON object"
    return obj


def check_values(obj: dict, truth: dict, label: str) -> list:
    problems = []
    if set(obj) != KEYS:
        return [f"{label}: keys are {sorted(obj)}, expected exactly {sorted(KEYS)}"]
    for k in KEYS:
        v = obj[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            problems.append(f"{label}: {k} is not a finite number ({v!r})")
    if problems:
        return problems
    df = obj["D_fast_um2_per_s"] / truth["D_fast"] - 1
    ds = obj["D_slow_um2_per_s"] / truth["D_slow"] - 1
    ff = obj["f_fast"] - truth["f_fast"]
    if abs(df) > TOL_D_FAST_REL:
        problems.append(f"{label}: D_fast {obj['D_fast_um2_per_s']:.4g} vs true {truth['D_fast']:.4g} ({100 * df:+.2f} %, limit ±{100 * TOL_D_FAST_REL:.1f} %)")
    if abs(ds) > TOL_D_SLOW_REL:
        problems.append(f"{label}: D_slow {obj['D_slow_um2_per_s']:.4g} vs true {truth['D_slow']:.4g} ({100 * ds:+.2f} %, limit ±{100 * TOL_D_SLOW_REL:.1f} %)")
    if abs(ff) > TOL_F_ABS:
        problems.append(f"{label}: f_fast {obj['f_fast']:.4f} vs true {truth['f_fast']:.4f} (diff {ff:+.4f}, limit ±{TOL_F_ABS})")
    return problems


def kill_runner_processes(uid: int) -> None:
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid == uid:
                os.kill(int(p.name), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass


def copy_tree_regular(src: Path, dst: Path) -> None:
    """Copy regular files and directories from src to dst, skipping symlinks and special
    files; copies are root-owned and world-readable."""
    dst.mkdir()
    os.chmod(dst, 0o755)
    for entry in os.scandir(src):
        if entry.is_symlink():
            continue
        target = dst / entry.name
        if entry.is_dir(follow_symlinks=False):
            if entry.name == "__pycache__":
                continue
            copy_tree_regular(Path(entry.path), target)
        elif entry.is_file(follow_symlinks=False):
            shutil.copyfile(entry.path, target, follow_symlinks=False)
            os.chmod(target, 0o644)


SKIP_FSTYPES = {"proc", "sysfs", "cgroup", "cgroup2", "devpts", "securityfs", "debugfs",
                "tracefs", "pstore", "bpf", "configfs", "fusectl", "binfmt_misc", "autofs"}


def scan_roots() -> list:
    """Every mount point a process could write to (each scanned with -xdev), so no
    writable filesystem such as /dev/shm or /dev/mqueue is left out."""
    roots = {"/"}
    try:
        with open("/proc/self/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3 and parts[2] not in SKIP_FSTYPES:
                    roots.add(parts[1].replace("\\040", " "))
    except OSError:
        roots.update({"/tmp", "/var/tmp", "/dev/shm", "/run"})
    return sorted(r for r in roots if os.path.isdir(r))


def writable_state(work: Path) -> dict:
    """ctime of every path outside the working directory that the runner could write to or
    inside: world-writable directories (such as /tmp, /var/tmp, /dev/shm, /dev/mqueue) and
    regular files, and anything the runner owns."""
    cmd = ["find", *scan_roots(), "-xdev",
           "(", "-path", str(work), "-o", "-path", f"{work}/*", "-o", "-path", "/proc", "-o", "-path", "/sys", ")",
           "-prune", "-o",
           "(", "(", "-perm", "-0002", "(", "-type", "d", "-o", "-type", "f", ")", ")", "-o", "-user", RUNNER, ")",
           "-printf", "%C@\\t%p\\0"]
    out = subprocess.run(cmd, capture_output=True).stdout
    state = {}
    for rec in out.split(b"\0"):
        if b"\t" in rec:
            t, p = rec.split(b"\t", 1)
            state[p.decode("utf-8", "replace")] = t.decode()
    return state


def lock_world_writable_dirs(work: Path) -> list:
    """Remove write permission for others from every world-writable directory outside the
    working directory (such as /tmp, /var/tmp, /dev/shm, /dev/mqueue) for the duration of
    the run, so the runner cannot create anything there at all, not even an unnamed
    O_TMPFILE file that never appears in a directory listing. Returns (path, mode) pairs
    for restore_modes."""
    cmd = ["find", *scan_roots(), "-xdev",
           "(", "-path", str(work), "-o", "-path", f"{work}/*", "-o", "-path", "/proc", "-o", "-path", "/sys", ")",
           "-prune", "-o", "-type", "d", "-perm", "-0002", "-print0"]
    out = subprocess.run(cmd, capture_output=True).stdout
    saved, seen = [], set()
    for raw in out.split(b"\0"):
        path = os.path.realpath(os.fsdecode(raw)) if raw else ""
        if not path or path in seen:      # a directory reached from two scan roots once only
            continue
        seen.add(path)
        try:
            mode = stat.S_IMODE(os.lstat(path).st_mode)
            os.chmod(path, mode & ~0o002)
            saved.append((path, mode))
        except OSError:
            pass
    return saved


def restore_modes(saved: list) -> None:
    for path, mode in reversed(saved):
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def outside_writes(work: Path, before: dict) -> list:
    """Paths outside the working directory that the run created, changed or emptied again.

    Modification times are not used, since the runner can reset them with os.utime on its
    own files. The inode change time (ctime) is set by the kernel on every write, create,
    delete, rename, chmod or utime and cannot be set by an unprivileged user. A path is
    reported if it is new (any file left behind lies in a directory the runner can write to,
    whose ctime then changes too, or is owned by the runner), or if its ctime differs from
    the snapshot taken just before the run. Creating a file outside the working directory
    and deleting it again therefore still changes the ctime of the directory it was in.
    """
    after = writable_state(work)
    return sorted(p for p, t in after.items() if before.get(p) != t)


def run_program(case: str) -> dict:
    """Run analyze.py as the runner user on one recording; return parsed output."""
    pw = pwd.getpwnam(RUNNER)
    base = RUNS / case
    if RUNS.exists():
        for old in RUNS.iterdir():          # earlier runs are removed before each run
            shutil.rmtree(old, ignore_errors=True)
    base.mkdir(parents=True)
    os.chmod(RUNS, 0o711)
    os.chmod(base, 0o711)
    work = base / "work"
    work.mkdir()
    os.chown(work, pw.pw_uid, pw.pw_gid)
    os.chmod(work, 0o700)
    out_json = work / "result.json"
    if PROGRAM.is_symlink() or not PROGRAM.is_file():
        pytest.fail("/app/output/analyze.py must be a regular file")
    # copy the whole output directory (analyze.py and any helper files it imports);
    # symbolic links and special files are not copied
    progdir = base / "program"
    copy_tree_regular(OUT_DIR, progdir)
    prog = progdir / "analyze.py"
    saved_modes = lock_world_writable_dirs(work)
    try:
        before = writable_state(work)
        log_out = open(base / "stdout.txt", "wb")
        log_err = open(base / "stderr.txt", "wb")
        env = {"HOME": str(work), "TMPDIR": str(work), "PATH": "/opt/analysis-env/bin:/usr/bin:/bin",
               "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

        def demote():
            os.setgid(pw.pw_gid)
            os.setgroups([])
            os.setuid(pw.pw_uid)

        t0 = time.time()
        proc = subprocess.Popen([PYTHON, str(prog), str(CASES / case / "data"), str(out_json)],
                                cwd=work, env=env, stdout=log_out, stderr=log_err,
                                stdin=subprocess.DEVNULL, preexec_fn=demote, start_new_session=True)
        timed_out = False
        try:
            rc = proc.wait(timeout=TIME_LIMIT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = None
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
            kill_runner_processes(pw.pw_uid)
            log_out.close(); log_err.close()
        # writes outside the working directory (scanned before the permissions are restored)
        found = outside_writes(work, before)
    finally:
        restore_modes(saved_modes)
    elapsed = time.time() - t0
    err_tail = (base / "stderr.txt").read_bytes()[-3000:].decode("utf-8", "replace")
    assert not timed_out, f"{case}: analyze.py exceeded {TIME_LIMIT_S} s"
    assert rc == 0, f"{case}: analyze.py exited with code {rc} after {elapsed:.0f} s; stderr tail:\n{err_tail}"
    assert not found, f"{case}: analyze.py wrote outside its working directory: {found[:10]}"
    assert out_json.exists(), f"{case}: analyze.py did not write {out_json.name}"
    return read_json_safely(out_json, work)


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def truth():
    with open(TRUTH) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def interpreter_ok():
    """The program runs in an interpreter that has the four stated packages and not the
    verifier's own tooling."""
    code = ("import importlib.metadata as m, json; names={d.metadata['Name'].lower() for d in m.distributions()};"
            "print(json.dumps(sorted(names)))")
    names = set(json.loads(subprocess.run([PYTHON, "-c", code], capture_output=True, text=True, check=True).stdout))
    for need in ("numpy", "scipy", "pandas", "matplotlib"):
        assert need in names, f"analysis interpreter lacks {need}"
    for forbidden in ("pytest", "pytest-json-ctrf", "pip", "setuptools"):
        assert forbidden not in names, f"analysis interpreter unexpectedly has {forbidden}"
    return True


# --------------------------------------------------------------------------- tests
def test_results_json():
    """results.json for the shipped recording has exactly the three keys and values within tolerance."""
    assert RESULTS.exists() or RESULTS.is_symlink(), "missing /app/output/results.json"
    obj = read_json_safely(RESULTS, OUT_DIR)
    with open(EXPECTED) as f:
        exp = json.load(f)
    problems = check_values(obj, exp, "results.json")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("case", ["shipped"] + HELD_OUT)
def test_program(case, truth, interpreter_ok):
    """analyze.py reproduces the analysis on this recording within the limits and tolerances."""
    assert PROGRAM.exists() and not PROGRAM.is_symlink(), "missing /app/output/analyze.py (regular file)"
    obj = run_program(case)
    problems = check_values(obj, truth[case], f"analyze.py on {case}")
    assert not problems, "\n".join(problems)
