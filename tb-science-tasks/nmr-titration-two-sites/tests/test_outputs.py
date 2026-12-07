"""Verifier for nmr-titration-two-sites.

1. /root/results/binding_sites.json (the shipped titration) is checked against the generating
   parameters of the shipped data.
2. /root/results/analyze.py is run on the shipped titration and on three further titrations of
   the same protein with other ligands (generated into /grading when the verifier image is built;
   their generating parameters are in heldout/cases.json, unreadable to the program). Each output
   is checked with the same requirements. The program runs as an unprivileged user in a private
   working directory, in its own session, with a wall-time limit and no network; files it owns,
   created or modified elsewhere during the run and still present when it exits, fail the test,
   and every process it leaves is killed.
Expected values are generating parameters (truth by construction, tests/generate_data.py), not
outputs of the reference solution. Every test must pass.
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

OUT_DIR = Path(os.environ.get("NMR_OUT_DIR", "/root/results"))
RESULT = OUT_DIR / "binding_sites.json"
PROGRAM = OUT_DIR / "analyze.py"
HERE = Path(__file__).parent
GRADING = Path(os.environ.get("NMR_GRADING_DIR", "/grading"))
WORK = Path(os.environ.get("NMR_WORK_DIR", "/grading_work"))
TIME_LIMIT_S = 3600
RUN_USER = "runner"
WRITABLE_ROOTS = ["/", "/tmp", "/var/tmp", "/dev/shm", "/run"]
ALL_RES = [f"R{i}" for i in range(1, 21)]

SHIPPED = {
    "sites": {"S1": {"Kd_uM": 45.0, "koff_per_s": 700.0}, "S2": {"Kd_uM": 420.0, "koff_per_s": 220.0}},
    "reporters": {"R2": ["S1", 0.120, 1.10], "R5": ["S1", -0.180, 0.60], "R8": ["S1", 0.080, -1.60],
                  "R11": ["S1", 0.022, 0.13], "R14": ["S1", -0.100, 0.90], "R17": ["S1", 0.220, -0.40],
                  "R3": ["S2", 0.150, -1.80], "R7": ["S2", -0.090, 1.30], "R12": ["S2", 0.050, 2.10],
                  "R16": ["S2", -0.018, -0.16], "R19": ["S2", 0.110, 0.70]},
}
CASES = {"shipped": SHIPPED, **json.loads((HERE / "heldout" / "cases.json").read_text())}

REL_TOL = {"Kd_uM": 0.01, "koff_per_s": 0.02}
DH_ABS = 0.002                     # |dH - dH_true| <= 0.002 ppm
DN_ABS = 0.015                     # |dN - dN_true| <= 0.015 ppm


# ---------------------------------------------------------------- reading outputs
def _read_regular_file(path, base):
    """Read a file that must be a regular file directly inside base, without following links or
    blocking on a FIFO; the type is checked on the open descriptor."""
    assert not base.is_symlink(), f"{base} is a symbolic link"
    assert not path.is_symlink(), f"{path.name} is a symbolic link"
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        pytest.fail(f"missing output file {path}")
    except OSError as exc:
        pytest.fail(f"cannot open {path} as a regular file: {exc}")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            pytest.fail(f"{path} is not a regular file")
        real = Path(os.path.realpath(path))
        assert real.parent == Path(os.path.realpath(base)), f"{path.name} resolves outside {base}"
        assert Path(os.path.realpath(HERE)) not in real.parents, f"{path.name} resolves into the verifier files"
        chunks = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8", errors="strict")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    seen = {}
    for k, v in pairs:
        if k in seen:
            raise _DuplicateKey(f"duplicate key {k!r}")
        seen[k] = v
    return seen


def _number(obj, key, where):
    v = obj.get(key)
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"{where}.{key} is not a number: {v!r}"
    assert math.isfinite(v), f"{where}.{key} must be finite, got {v!r}"
    return float(v)


def _sites(text, label):
    """Validated list of (Kd, koff, {residue: (dH, dN)}) from an output file's text."""
    try:
        data = json.loads(text, object_pairs_hook=_no_duplicates)
    except _DuplicateKey as exc:
        pytest.fail(f"{label}: repeated key: {exc}")
    except json.JSONDecodeError as exc:
        pytest.fail(f"{label}: not valid JSON: {exc}")
    assert isinstance(data, dict) and set(data) == {"binding_sites"}, f"{label}: top level must be {{'binding_sites': [...]}}"
    sites = data["binding_sites"]
    assert isinstance(sites, list) and sites, f"{label}: 'binding_sites' must be a non-empty list"
    out = []
    for i, s in enumerate(sites):
        w = f"{label}: binding_sites[{i}]"
        assert isinstance(s, dict), f"{w} must be an object"
        assert set(s) == {"Kd_uM", "koff_per_s", "shift_changes_ppm"}, f"{w} keys {sorted(s)}"
        kd = _number(s, "Kd_uM", w); koff = _number(s, "koff_per_s", w)
        assert kd > 0 and koff > 0, f"{w}: Kd_uM and koff_per_s must be positive"
        sc = s["shift_changes_ppm"]
        assert isinstance(sc, dict) and sc, f"{w}.shift_changes_ppm must be a non-empty object"
        shifts = {}
        for r, v in sc.items():
            assert r in ALL_RES, f"{w}: unknown residue {r!r}"
            assert isinstance(v, dict) and set(v) == {"dH", "dN"}, f"{w}.{r} must have exactly dH and dN"
            shifts[r] = (_number(v, "dH", f"{w}.{r}"), _number(v, "dN", f"{w}.{r}"))
        out.append((kd, koff, shifts))
    listed = [r for _, _, sh in out for r in sh]
    assert len(listed) == len(set(listed)), f"{label}: a residue is listed in more than one site"
    return out


def _check(text, case, label):
    """All accuracy requirements for one titration."""
    got = _sites(text, label)
    truth = CASES[case]
    rep = truth["reporters"]
    listed = {r for _, _, sh in got for r in sh}
    order = ALL_RES.index
    assert listed == set(rep), (f"{label}: reported residues {sorted(listed, key=order)}, "
                                f"expected {sorted(rep, key=order)}")
    assert len(got) == len(truth["sites"]), f"{label}: {len(got)} sites reported, expected {len(truth['sites'])}"
    for name, par in truth["sites"].items():
        members = {r for r, v in rep.items() if v[0] == name}
        match = [g for g in got if set(g[2]) == members]
        assert match, f"{label}: no reported site has exactly the residues {sorted(members, key=order)}"
        kd, koff, sh = match[0]
        for key, val in (("Kd_uM", kd), ("koff_per_s", koff)):
            assert abs(val / par[key] - 1) <= REL_TOL[key], f"{label}: site {sorted(members, key=order)} {key} = {val:.4g}, true {par[key]:.4g}"
        for r in members:
            dH, dN = sh[r]
            tH, tN = rep[r][1], rep[r][2]
            assert abs(dH - tH) <= DH_ABS, f"{label}: {r} dH = {dH:+.4f}, true {tH:+.4f}"
            assert abs(dN - tN) <= DN_ABS, f"{label}: {r} dN = {dN:+.4f}, true {tN:+.4f}"


# ---------------------------------------------------------------- shipped results file
def test_shipped_results():
    """binding_sites.json meets every requirement for the shipped titration."""
    _check(_read_regular_file(RESULT, OUT_DIR), "shipped", "binding_sites.json")


# ---------------------------------------------------------------- program on every titration
@pytest.fixture(scope="module")
def program():
    """analyze.py exists as a regular file in the output directory."""
    assert PROGRAM.exists(), f"{PROGRAM} not found"
    assert not PROGRAM.is_symlink(), "analyze.py is a symbolic link"
    assert stat.S_ISREG(os.lstat(PROGRAM).st_mode), "analyze.py is not a regular file"
    return PROGRAM.read_bytes()


def _demote(uid, gid):
    def f():
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
        os.umask(0o077)
    return f


def _kill_user(uid):
    """SIGKILL every process left running under uid."""
    for _ in range(3):
        left = False
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                if os.stat(f"/proc/{d}").st_uid == uid:
                    os.kill(int(d), signal.SIGKILL)
                    left = True
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        if not left:
            return
        time.sleep(0.2)


def _writes_outside(uid, marker, work):
    """Files owned by the program's user, created or modified during its run outside its working directory, that
    still exist after it exits (found by modification time against a marker written before the run)."""
    found = []
    for root in WRITABLE_ROOTS:
        if not os.path.isdir(root):
            continue
        r = subprocess.run(["find", root, "-xdev", "-user", str(uid), "-newer", str(marker),
                            "-not", "-path", f"{work}*", "-print"], capture_output=True, text=True)
        found += [line for line in r.stdout.splitlines() if line and not line.startswith(str(work))]
    return sorted(set(found))


@pytest.mark.parametrize("case", list(CASES))
def test_program(program, case):
    """analyze.py, run on this titration, meets every requirement and leaves no file it created or modified outside its working directory."""
    data = GRADING / case / "data"
    assert (data / "hsqc_titration_planes.npy").exists(), f"grading data for {case} missing"
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.iterdir():                       # earlier runs, already checked
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() and not old.is_symlink() else old.unlink()
    work = WORK / case
    (work / "tmp").mkdir(parents=True)
    (work / "analyze.py").write_bytes(program)
    out = work / "result.json"
    logs = WORK / f".{case}_log"                    # verifier-owned, outside the working directory
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work / "tmp"),
           "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    pre, uid = None, os.geteuid()
    if uid == 0:
        pw = pwd.getpwnam(RUN_USER)
        uid = pw.pw_uid
        for p in [work, work / "tmp", work / "analyze.py"]:
            os.chown(p, pw.pw_uid, pw.pw_gid)
        pre = _demote(pw.pw_uid, pw.pw_gid)
    marker = WORK / f".{case}_start"
    marker.write_text("")
    os.utime(marker, (os.path.getmtime(marker) - 1,) * 2)
    with open(logs, "wb") as lf:
        proc = subprocess.Popen(["python3", str(work / "analyze.py"), str(data), str(out)], cwd=work, env=env,
                                preexec_fn=pre, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=lf, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=TIME_LIMIT_S)
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
            if os.geteuid() == 0:
                _kill_user(uid)
    tail = logs.read_bytes()[-2000:].decode("utf-8", "replace")
    assert not timed_out, f"{case}: analyze.py did not finish within {TIME_LIMIT_S} s"
    assert rc == 0, f"{case}: analyze.py exited with {rc}: {tail}"
    stray = _writes_outside(uid, marker, work) if os.geteuid() == 0 else []
    assert not stray, f"{case}: analyze.py left files outside its working directory: {stray[:5]}"
    _check(_read_regular_file(out, work), case, case)
