"""Verifier for edxrf-trace-metals.

1. /app/output/results.json must hold the V, Co, As and Pb areal densities of
   every filter in the shipped sequence, within the stated accuracy.
2. /app/output/analyze.py must reproduce that accuracy when run on the shipped
   sequence and on three further sequences that the agent never saw.  The
   program runs as an unprivileged user in the stated interpreter, with a
   private working directory, no network and a per-sequence time limit, and
   must not write anywhere else.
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

import pytest

OUT_DIR = '/app/output'
RESULTS = os.path.join(OUT_DIR, 'results.json')
PROGRAM = os.path.join(OUT_DIR, 'analyze.py')
EXPECTED = '/tests/expected.json'
CASES_ROOT = '/tests'
RUN_ROOT = '/srv/xrf-runs'
PYTHON = '/opt/analysis-env/bin/python3'
RUNNER = 'runner'
TIME_LIMIT = 900
ELEMENTS = ('V', 'Co', 'As', 'Pb')
REQUIRED_DISTS = ('numpy', 'scipy', 'pandas', 'matplotlib')
FORBIDDEN_DISTS = ('pytest', 'pytest-json-ctrf', 'pip', 'setuptools')


def _expected():
    with open(EXPECTED) as f:
        return json.load(f)


def _read_regular(path, root, max_bytes=None):
    """Read a file only if it is a regular file (no symlink, FIFO or device)
    whose real path lies under root and which is not the answer key."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        assert stat.S_ISREG(st.st_mode), '%s is not a regular file' % path
        key = os.stat(EXPECTED)
        assert (st.st_dev, st.st_ino) != (key.st_dev, key.st_ino), 'output aliases the answer key'
        real = os.path.realpath(path)
        assert real == os.path.join(os.path.realpath(root), os.path.basename(path)), \
            'output resolves outside its directory'
        chunks = []
        while True:
            b = os.read(fd, 1 << 16)
            if not b:
                break
            chunks.append(b)
        return b''.join(chunks)
    finally:
        os.close(fd)


def _check_result_doc(doc, truth, tol, label):
    assert isinstance(doc, dict) and set(doc) == {'filters'}, \
        '%s: top level must be an object with exactly the key "filters"' % label
    filt = doc['filters']
    assert isinstance(filt, dict), '%s: "filters" must be an object' % label
    assert set(filt) == set(truth), '%s: filter IDs %s, expected %s' % (label, sorted(filt), sorted(truth))
    fails = []
    for fid, ref in truth.items():
        rec = filt[fid]
        assert isinstance(rec, dict) and set(rec) == set(ELEMENTS), \
            '%s/%s: must have exactly the keys %s' % (label, fid, list(ELEMENTS))
        for el in ELEMENTS:
            v = rec[el]
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), \
                '%s/%s/%s: not a finite number' % (label, fid, el)
            t = ref[el]
            lim = tol[el]['abs'] + tol[el]['rel'] * t
            if abs(v - t) > lim:
                fails.append('%s %s: %.4g (allowed %.4g +/- %.3g)' % (fid, el, v, t, lim))
    assert not fails, '%s outside the required accuracy: %s' % (label, '; '.join(fails))


def test_results_json():
    """results.json for /app/data meets the accuracy requirements."""
    exp = _expected()
    raw = _read_regular(RESULTS, OUT_DIR)
    doc = json.loads(raw.decode('utf-8'))
    _check_result_doc(doc, exp['cases']['shipped']['truth'], exp['tolerances'], 'results.json')


# ---------------- running the submitted program ----------------

def _runner_ids():
    pw = pwd.getpwnam(RUNNER)
    return pw.pw_uid, pw.pw_gid, pw.pw_dir


def _kill_runner_processes(uid):
    for _ in range(3):
        found = False
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                if os.stat('/proc/' + pid).st_uid == uid:
                    os.kill(int(pid), signal.SIGKILL)
                    found = True
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        if not found:
            return
        time.sleep(0.2)


def _foreign_writes(uid, marker, workdir):
    """Files created or changed by the runner after marker, outside workdir."""
    cmd = ['find', '/', '-xdev', '-user', str(uid), '-newer', marker,
           '-not', '-path', workdir, '-not', '-path', workdir + '/*',
           '-not', '-path', '/proc/*']
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
    for d in ('/tmp', '/var/tmp', '/dev/shm', '/run'):
        if os.path.isdir(d):
            out += subprocess.run(['find', d, '-user', str(uid), '-newer', marker],
                                  capture_output=True, text=True).stdout.split()
    return sorted(set(p for p in out if not (p == workdir or p.startswith(workdir + '/'))))


_SKIP_TREES = ('/proc', '/sys')
AGENT_ROOT = '/app'   # everything the agent left behind (its data copy and outputs)
_PROBE = (
    'import os, sys\n'
    'mode = int(sys.argv[1])\n'
    'for line in sys.stdin:\n'
    '    p = line.rstrip("\\n")\n'
    '    if p and os.access(p, mode):\n'
    '        print(p)\n')


def _all_paths(top='/'):
    """Every directory and regular file under top, except kernel trees."""
    for root, dirs, files in os.walk(top, topdown=True, onerror=lambda e: None):
        if root == '/':
            dirs[:] = [d for d in dirs if '/' + d not in _SKIP_TREES]
        yield root
        for name in files:
            p = os.path.join(root, name)
            try:
                if stat.S_ISREG(os.lstat(p).st_mode):
                    yield p
            except OSError:
                pass


def _runner_can(uid, gid, paths, mode):
    """The paths the runner can access with mode, judged by the kernel
    (access(2) as the runner, which also accounts for search permission on
    every parent, ACLs and read-only mounts)."""
    def demote():
        os.setgid(gid)
        os.setgroups([])
        os.setuid(uid)
    listing = ''.join(p + '\n' for p in paths)
    res = subprocess.run(['/usr/local/bin/python3', '-I', '-c', _PROBE, str(mode)], input=listing,
                         capture_output=True, text=True, cwd='/', env={'PATH': '/usr/bin:/bin'},
                         preexec_fn=demote, check=True)
    return [p for p in res.stdout.split('\n') if p]


def _writable_by_runner(uid, gid):
    return _runner_can(uid, gid, _all_paths(), os.W_OK)


def _lock_down(uid, gid):
    """Remove every write permission the runner has on the file system, so that
    a write outside its private working directory is impossible rather than
    merely detected afterwards (a file written and deleted before exit would
    leave no trace), and close the agent's tree /app (its results.json, its
    copy of the shipped data and anything else it left) so the program can
    take its inputs only from DATA_DIR.  Returns the changes so they can be
    undone."""
    changes = []
    if os.path.isdir(AGENT_ROOT) and not os.path.islink(AGENT_ROOT):
        st = os.lstat(AGENT_ROOT)
        changes.append((AGENT_ROOT, st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)))
        os.lchown(AGENT_ROOT, 0, 0)
        os.chmod(AGENT_ROOT, 0o700)
        shown = _runner_can(uid, gid, [AGENT_ROOT] + list(_all_paths(AGENT_ROOT)), os.R_OK)
        assert not shown, 'verifier could not hide %s from the runner: %s' % (AGENT_ROOT, shown[:10])
    for p in _writable_by_runner(uid, gid):
        try:
            st = os.lstat(p)
        except OSError:
            continue
        changes.append((p, st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)))
        if st.st_uid == uid or st.st_gid == gid:
            os.lchown(p, 0, 0)
        os.chmod(p, stat.S_IMODE(st.st_mode) & ~0o022)
    left = _writable_by_runner(uid, gid)
    assert not left, 'verifier could not revoke write access for the runner: %s' % left[:10]
    return changes


def _restore(changes):
    for p, u, g, mode in reversed(changes):
        try:
            os.lchown(p, u, g)
            os.chmod(p, mode)
        except OSError:
            pass


@pytest.fixture(scope='module')
def program():
    """Copy the submitted program to a verifier-owned location, check the
    interpreter offers exactly the stated packages, and make everything
    outside the per-run working directory read-only to the runner."""
    raw = _read_regular(PROGRAM, OUT_DIR)
    os.makedirs(RUN_ROOT, mode=0o755, exist_ok=True)
    prog = os.path.join(RUN_ROOT, 'analyze.py')
    with open(prog, 'wb') as f:
        f.write(raw)
    os.chmod(prog, 0o644)
    probe = ('import importlib.metadata as m, json; d={x.metadata["Name"].lower() for x in m.distributions()}; '
             'print(json.dumps(sorted(d)))')
    dists = set(json.loads(subprocess.run([PYTHON, '-I', '-c', probe], capture_output=True,
                                          text=True, check=True).stdout))
    for d in REQUIRED_DISTS:
        assert d in dists, 'analysis interpreter lacks %s' % d
    for d in FORBIDDEN_DISTS:
        assert d not in dists, 'analysis interpreter must not provide %s' % d
    uid, gid, _ = _runner_ids()
    changes = _lock_down(uid, gid)
    try:
        yield prog
    finally:
        _restore(changes)


def _materialise(packed, dest):
    """Write the sequence files stored in a case JSON (relative path -> text)."""
    with open(packed) as f:
        doc = json.load(f)
    for rel, text in doc['files'].items():
        assert not os.path.isabs(rel) and '..' not in rel.split('/')
        p = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', newline='') as f:
            f.write(text)


def _run_case(prog, case):
    exp = _expected()
    uid, gid, home = _runner_ids()
    data = os.path.join(RUN_ROOT, 'data_' + case)
    work = os.path.join(RUN_ROOT, 'work_' + case)
    for d in os.listdir(RUN_ROOT):
        p = os.path.join(RUN_ROOT, d)
        if d.startswith(('data_', 'work_', 'marker_')):
            shutil.rmtree(p, ignore_errors=True)
    _materialise(os.path.join(CASES_ROOT, 'case_%s.json' % case), data)
    for root, dirs, files in os.walk(data):
        os.chmod(root, 0o755)
        for f in files:
            os.chmod(os.path.join(root, f), 0o644)
    os.makedirs(work, mode=0o700)
    os.chown(work, uid, gid)
    out_json = os.path.join(work, 'result.json')
    marker = os.path.join(RUN_ROOT, 'marker_' + case)
    with open(marker, 'w') as f:
        f.write('')
    past = time.time() - 1
    os.utime(marker, (past, past))
    env = {'HOME': work, 'TMPDIR': work, 'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8',
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'MPLCONFIGDIR': work}
    so = open(os.path.join(RUN_ROOT, 'stdout_' + case), 'wb')
    se = open(os.path.join(RUN_ROOT, 'stderr_' + case), 'wb')

    def demote():
        os.setgid(gid)
        os.setgroups([])
        os.setuid(uid)

    proc = subprocess.Popen([PYTHON, prog, data, out_json],
                            cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                            preexec_fn=demote, start_new_session=True)
    timed_out = False
    try:
        proc.wait(timeout=TIME_LIMIT)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        _kill_runner_processes(uid)
        so.close(); se.close()
    assert not timed_out, '%s: program exceeded %d s' % (case, TIME_LIMIT)
    foreign = _foreign_writes(uid, marker, work)
    assert not foreign, '%s: program wrote outside its working directory: %s' % (case, foreign[:10])
    assert proc.returncode == 0, '%s: program exited with %d: %s' % (
        case, proc.returncode, open(os.path.join(RUN_ROOT, 'stderr_' + case), errors='replace').read()[-1500:])
    raw = _read_regular(out_json, work)
    doc = json.loads(raw.decode('utf-8'))
    _check_result_doc(doc, exp['cases'][case]['truth'], exp['tolerances'], case)


def test_program_shipped_sequence(program):
    """analyze.py on /app/data's sequence meets the accuracy requirements."""
    _run_case(program, 'shipped')


@pytest.mark.parametrize('case', ['H1', 'H2', 'H3'])
def test_program_other_sequences(program, case):
    """analyze.py on unseen sequences meets the accuracy requirements."""
    _run_case(program, case)
