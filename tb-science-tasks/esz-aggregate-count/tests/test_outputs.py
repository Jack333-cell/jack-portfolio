"""Checks for the electrical-sensing-zone aggregate-count task.

The deliverables are /app/output/results.json (values for /app/data) and /app/output/analyze.py.
The program is run on the shipped measurement and on three further measurements (built into
/grading at verifier-image build); each run must reproduce the object concentration, the doublet
fraction and the median diameter of the primary spheres.
"""
import json, os, shutil, signal, stat, subprocess, time
import pytest

OUT_DIR = "/app/output"
GRADING = "/grading"
PY = "/opt/analysis-env/bin/python3"
KEYS = ("concentration_per_mL", "doublet_fraction", "median_diameter_um")
# about 1.5x the worst error of two independent correct reductions over the calibration measurements
CONC_REL = 0.024
FRAC_ABS = 0.0068
DIAM_REL = 0.0012
RUN_TIMEOUT = 300
SAME_REL = 1e-6          # results.json must be the program's own output for /app/data
RUNNER = "runner"


def truth(lot):
    with open(os.path.join(GRADING, "truth", f"{lot}.json")) as fh:
        return json.load(fh)


def safe_read(path, base):
    """Read a regular file without following links; it must resolve inside base."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), f"{path} is not a regular file"
        real = os.path.realpath(path)
        assert os.path.commonpath([real, os.path.realpath(base)]) == os.path.realpath(base), \
            f"{path} resolves outside {base}"
        for lot in ("shipped", "H1", "H2", "H3"):
            t = os.stat(os.path.join(GRADING, "truth", f"{lot}.json"))
            assert (st.st_dev, st.st_ino) != (t.st_dev, t.st_ino), "output is a link to an answer file"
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


def check_values(obj, lot):
    assert isinstance(obj, dict), "output must be a JSON object"
    assert set(obj) == set(KEYS), f"output keys must be exactly {sorted(KEYS)}, got {sorted(obj)}"
    for k in KEYS:
        v = obj[k]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{k} must be a number"
        assert v == v and abs(v) != float("inf"), f"{k} must be finite"
    t = truth(lot)
    bad = []
    c, ct = obj["concentration_per_mL"], t["concentration_per_mL"]
    if abs(c / ct - 1) > CONC_REL:
        bad.append(f"concentration_per_mL: {c:.5g} vs {ct:.5g} ({abs(c / ct - 1):.2%} > {CONC_REL:.1%})")
    f, ft = obj["doublet_fraction"], t["doublet_fraction"]
    if abs(f - ft) > FRAC_ABS:
        bad.append(f"doublet_fraction: {f:.5f} vs {ft:.5f} (|diff| > {FRAC_ABS})")
    dd, dt = obj["median_diameter_um"], t["median_diameter_um"]
    if abs(dd / dt - 1) > DIAM_REL:
        bad.append(f"median_diameter_um: {dd:.4f} vs {dt:.4f} ({abs(dd / dt - 1):.2%} > {DIAM_REL:.2%})")
    assert not bad, f"{lot}: " + "; ".join(bad)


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
    """/app/output/results.json holds the three values for /app/data."""
    text = safe_read(os.path.join(OUT_DIR, "results.json"), OUT_DIR)
    check_values(json.loads(text), "shipped")


def _kill_runner_processes():
    import pwd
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


def runner_paths():
    return subprocess.run(FIND, capture_output=True, text=True).stdout.split()


def run_program(lot, tmp_root="/var/lib/grading-runs"):
    import pwd
    pw = pwd.getpwnam(RUNNER)
    src = os.path.join(OUT_DIR, "analyze.py")
    code = safe_read(src, OUT_DIR)
    shutil.rmtree(tmp_root, ignore_errors=True)
    work = os.path.join(tmp_root, lot)
    os.makedirs(os.path.join(work, "tmp"))
    os.chmod(tmp_root, 0o755)
    with open(os.path.join(work, "analyze.py"), "w") as fh:
        fh.write(code)
    out_json = os.path.join(work, "result.json")
    for dirpath, dirs, files in os.walk(work):
        os.chown(dirpath, pw.pw_uid, pw.pw_gid)
        for f in files:
            os.chown(os.path.join(dirpath, f), pw.pw_uid, pw.pw_gid)
    before = set(runner_paths())
    marker = os.path.join(tmp_root, ".marker")
    open(marker, "w").close()
    past = time.time() - 1
    os.utime(marker, (past, past))
    env = {"PATH": "/opt/analysis-env/bin:/usr/bin:/bin", "HOME": work, "TMPDIR": os.path.join(work, "tmp"),
           "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def demote():
        os.setgid(pw.pw_gid)
        os.setgroups([])
        os.setuid(pw.pw_uid)

    # the shipped measurement is read from /app/data, the path the instruction names
    data = "/app/data" if lot == "shipped" else os.path.join(GRADING, lot, "data")
    with open(os.path.join(tmp_root, "stdout.log"), "wb") as so, open(os.path.join(tmp_root, "stderr.log"), "wb") as se:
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
    err = open(os.path.join(tmp_root, "stderr.log"), errors="replace").read()[-2000:]
    assert rc is not None, f"{lot}: analyze.py did not finish within {RUN_TIMEOUT} s"
    assert rc == 0, f"{lot}: analyze.py exited with status {rc}\n{err}"
    # the program may write only inside its own working directory
    # (status-change time cannot be set back by the program, so copied files with old mtimes are caught,
    # and any runner-owned path that did not exist before the run is caught as well)
    changed = set(subprocess.run(FIND + ["-cnewer", marker, "-not", "-path", f"{work}*"],
                                 capture_output=True, text=True).stdout.split())
    new_paths = set(runner_paths()) - before - {p for p in runner_paths() if p.startswith(work)}
    found = sorted(changed | new_paths)
    assert not found, f"{lot}: analyze.py wrote outside its working directory: {found[:5]}"
    return json.loads(safe_read(out_json, work))


@pytest.mark.parametrize("lot", ["shipped", "H1", "H2", "H3"])
def test_program(lot, interpreter_ok):
    """analyze.py reproduces the three values on /app/data (the shipped measurement) and on three further
    measurements; on /app/data it is run twice, and both runs and results.json must agree."""
    got = run_program(lot)
    check_values(got, lot)
    if lot == "shipped":
        # the program must give the same result on every run: run it a second time on /app/data and
        # require both runs and results.json to agree
        again = run_program(lot)
        check_values(again, lot)
        rep = json.loads(safe_read(os.path.join(OUT_DIR, "results.json"), OUT_DIR))
        for name, other in (("a second run of the program", again), ("results.json", rep)):
            diff = [k for k in KEYS if not (isinstance(other.get(k), (int, float)) and
                                            abs(other[k] - got[k]) <= SAME_REL * max(abs(got[k]), 1e-12))]
            assert not diff, (f"{name} differs from the program's output for /app/data in {diff}: "
                              f"{ {k: other.get(k) for k in diff} } vs { {k: got[k] for k in diff} }")
