"""Checks for the N2 physisorption reduction task.

The deliverables are /app/output/results.json (values for /app/data) and /app/output/analyze.py.
The program is run on the shipped data and on three further runs of other samples (built into
/grading at verifier-image build); each run must reproduce the three convention-defined values.
"""
import json, os, shutil, signal, stat, subprocess, time
import pytest

OUT_DIR = "/app/output"
GRADING = "/grading"
PY = "/opt/analysis-env/bin/python3"
KEYS = ("bet_area_m2_per_g", "total_pore_volume_cm3_per_g", "dr_micropore_volume_cm3_per_g")
# relative tolerances: about 1.5x the worst error of two independent correct reductions over 46 runs
TOL = {"bet_area_m2_per_g": 0.0020, "total_pore_volume_cm3_per_g": 0.011,
       "dr_micropore_volume_cm3_per_g": 0.0012}
RUN_TIMEOUT = 300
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
    t = truth(lot)
    bad = []
    for k in KEYS:
        v = obj[k]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{k} must be a number"
        assert v == v and abs(v) != float("inf"), f"{k} must be finite"
        rel = abs(v / t[k] - 1)
        if rel > TOL[k]:
            bad.append(f"{k}: {v:.6g} vs {t[k]:.6g} ({rel:.3%} > {TOL[k]:.2%})")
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

    data = os.path.join(GRADING, lot, "data")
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
    found = subprocess.run(["find", "/", "/tmp", "/var/tmp", "/dev/shm", "/run", "-xdev", "-user", RUNNER,
                            "-newer", marker, "-not", "-path", f"{work}*", "-not", "-path", "/proc/*"],
                           capture_output=True, text=True).stdout.split()
    assert not found, f"{lot}: analyze.py wrote outside its working directory: {found[:5]}"
    return json.loads(safe_read(out_json, work))


@pytest.mark.parametrize("lot", ["shipped", "H1", "H2", "H3"])
def test_program(lot, interpreter_ok):
    """analyze.py reproduces the three values for the shipped run and for runs of other samples."""
    check_values(run_program(lot), lot)
