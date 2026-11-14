"""Scores a result object exactly like tests/test_outputs.py (truth and tolerances imported
from it), returning the number of failed checks and the errors. Used by calibrate.py and
rejected_routes.py; not run by the verifier."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_outputs as V  # noqa: E402


def score(res):
    procs = [(p["kex_per_s"], p["pB"], p["dw_ppm"]) for p in res["processes"]]
    failed, errors, notes = 0, {}, []
    listed = {s for _, _, dw in procs for s in dw}
    if listed != set(V.TRUE_DW):
        failed += 1
        notes.append(f"exchanging set wrong (extra {sorted(listed - set(V.TRUE_DW))}, missing {sorted(set(V.TRUE_DW) - listed)})")
    got = sorted(sorted(dw) for _, _, dw in procs)
    want = sorted(sorted(p["dw_ppm"]) for p in V.TRUE_PROCESSES.values())
    if got != want:
        failed += 1
        notes.append("grouping wrong")
    for name, tp in V.TRUE_PROCESSES.items():
        m = [p for p in procs if set(p[2]) == set(tp["dw_ppm"])]
        for key, idx in (("kex_per_s", 0), ("pB", 1)):
            if not m:
                failed += 1
                continue
            e = m[0][idx] / tp[key] - 1
            errors[f"{name}.{key}"] = 100 * e
            if abs(e) > V.REL_TOL[key]:
                failed += 1
                notes.append(f"{name} {key} {100 * e:+.1f}%")
    dws = {s: v for _, _, dw in procs for s, v in dw.items()}
    for s, t in V.TRUE_DW.items():
        if s not in dws:
            failed += 1
            continue
        e = dws[s] - t
        errors[f"dw.{s}"] = e
        if abs(e) > V.DW_REL * t + V.DW_ABS:
            failed += 1
            notes.append(f"{s} dw {e:+.3f} ppm")
    return dict(failed=failed, errors=errors, summary="; ".join(notes) or "all checks pass")
