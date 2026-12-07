"""Negative controls: the verifier must reject known-wrong analyses.

Author-side check of the grader, not part of the graded run (tests/test.sh runs
only test_outputs.py); run inside the verifier image with
`pytest /tests/test_controls.py`.

Each program in tests/controls/ is the reference analysis with one deliberate
method error.  It is run exactly as a submitted analyze.py is run (same user,
interpreter, limits and write check), and the grading function must reject
its result for the quantities that error is expected to bias.

  acquisition normalisation:
    gain_linear        RCAG (dB) used as a linear receiver gain   (shipped set)
    fixed_acquisition  /app/data acquisition settings hard-coded by file name
                       instead of read from each .DSC header       (H6, extreme
                       acquisition settings)
  microwave saturation:
    no_saturation          1/sqrt(P) scaling of the main spectra, power
                           series ignored                         (shipped set)
    standard_unsaturated   copper standard assumed unsaturated    (shipped set)
  write restriction:
    tmp_write          correct analysis that creates and deletes a scratch
                       file in /tmp                               (shipped set)
"""
import os
import shutil

import pytest

from test_outputs import RUN_ROOT, _expected, _run, _runner_ids, check_result

HERE = os.path.dirname(os.path.abspath(__file__))

CONTROLS = [
    # (control, graded set, keys whose check must fail)
    ("gain_linear", "shipped", ("cu_I_uM", "cu_II_uM", "tempo_uM")),
    ("fixed_acquisition", "H6", ("cu_I_uM",)),
    ("no_saturation", "shipped", ("tempo_uM",)),
    ("standard_unsaturated", "shipped", ("cu_I_uM", "tempo_uM")),
]


def _stage(name):
    uid, gid, _ = _runner_ids()
    os.makedirs(RUN_ROOT, exist_ok=True)
    os.chmod(RUN_ROOT, 0o755)
    stage = os.path.join(RUN_ROOT, f"control_{name}")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    dst = os.path.join(stage, "analyze.py")
    shutil.copyfile(os.path.join(HERE, "controls", f"{name}.py"), dst)
    os.chmod(stage, 0o755)
    os.chmod(dst, 0o644)
    return dst, uid, gid, RUN_ROOT


@pytest.mark.parametrize("name,lot,keys", CONTROLS)
def test_negative_control_rejected(name, lot, keys):
    """A known-wrong analysis (normalisation or saturation error) is rejected for the quantities it biases."""
    res = _run(_stage(name), lot, tag=f"control_{name}")
    fails = check_result(res, _expected(lot))
    assert fails, f"control {name} was accepted on {lot}: {res}"
    missing = [k for k in keys if not any(f.startswith(k) for f in fails)]
    assert not missing, f"control {name} on {lot}: expected failures on {missing}, got {fails}"


def test_write_outside_workdir_rejected():
    """A program that creates and deletes a file in /tmp is rejected: the write fails while it runs."""
    with pytest.raises(AssertionError) as err:
        _run(_stage("tmp_write"), "shipped", tag="control_tmp_write")
    msg = str(err.value)
    assert "PermissionError" in msg or "wrote outside" in msg, msg
    assert not os.path.exists("/tmp/epr_scratch.txt"), "the forbidden file was created"
