"""Checks for the itc-proton-linkage task.

The deliverables are /app/output/results.json (values for /app/data) and /app/output/analyze.py.
The program is run on the shipped data set and on three further data sets (staged into /grading at
verifier-image build); every output must give Kd, the intrinsic binding enthalpy and the number of
protons taken up within the stated tolerances.
"""
import json, os, pwd, shutil, signal, stat, subprocess, time
import pytest

OUT_DIR = "/app/output"
GRADING = "/grading"
PY = "/opt/analysis-env/bin/python3"
KEYS = ("Kd_uM", "dH_bind_kcal_per_mol", "n_protons")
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
    """Contract first (keys, finite numbers), then the three tolerances."""
    assert isinstance(obj, dict), "output must be a JSON object"
    assert set(obj) == set(KEYS), f"output keys must be exactly {sorted(KEYS)}, got {sorted(obj)}"
    for k in KEYS:
        v = obj[k]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{k} must be a number"
        assert v == v and abs(v) != float("inf"), f"{k} must be finite"
    assert obj["Kd_uM"] > 0, "Kd_uM must be positive"
    t = TRUTH[name]
    bad = []
    rel = obj["Kd_uM"] / t["Kd_uM"] - 1
    if abs(rel) > TOL["Kd_rel"]:
        bad.append(f"Kd_uM: {obj['Kd_uM']:.4g} vs true {t['Kd_uM']:.4g} ({rel:+.2%}, limit {TOL['Kd_rel']:.0%})")
    d = obj["dH_bind_kcal_per_mol"] - t["dH_bind_kcal_per_mol"]
    if abs(d) > TOL["dH_abs_kcal_per_mol"]:
        bad.append(f"dH_bind_kcal_per_mol: {obj['dH_bind_kcal_per_mol']:.3f} vs true "
                   f"{t['dH_bind_kcal_per_mol']:.3f} (diff {d:+.3f}, limit {TOL['dH_abs_kcal_per_mol']})")
    d = obj["n_protons"] - t["n_protons"]
    if abs(d) > TOL["nH_abs"]:
        bad.append(f"n_protons: {obj['n_protons']:.4f} vs true {t['n_protons']:.4f} "
                   f"(diff {d:+.4f}, limit {TOL['nH_abs']})")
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
    """/app/output/results.json holds the three values for /app/data within the tolerances."""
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


def runner_paths():
    return subprocess.run(FIND, capture_output=True, text=True).stdout.split()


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
    before = set(runner_paths())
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
    err = open(se_p, errors="replace").read()[-2000:]
    assert rc is not None, f"{name}: analyze.py did not finish within {RUN_TIMEOUT} s"
    assert rc == 0, f"{name}: analyze.py exited with status {rc}\n{err}"
    changed = set(subprocess.run(FIND + ["-cnewer", marker, "-not", "-path", f"{work}*"],
                                 capture_output=True, text=True).stdout.split())
    new_paths = set(runner_paths()) - before - {p for p in runner_paths() if p.startswith(work)}
    found = sorted(changed | new_paths)
    assert not found, f"{name}: analyze.py wrote outside its working directory: {found[:5]}"
    return json.loads(safe_read(out_json, work))


@pytest.mark.parametrize("name", SETS)
def test_program(name, interpreter_ok):
    """analyze.py, run in isolation on a graded data set (the shipped one or one of three further
    sets), writes the three values within the tolerances."""
    check_values(run_program(name), name)
