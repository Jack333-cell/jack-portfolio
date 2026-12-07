"""Reference reduction of an AMS radiocarbon wheel from raw cycle data.

python3 analyze.py DATA_DIR OUT_JSON
F14C after Reimer et al. (2004); conventional radiocarbon age after Stuiver & Polach (1977).
"""
import csv, json, os, re, sys
import numpy as np
from scipy.optimize import least_squares

E = 1.602176634e-19

def load(d):
    wheel = {int(r["position"]): r for r in csv.DictReader(open(os.path.join(d, "wheel.csv")))}
    txt = open(os.path.join(d, "standards.txt")).read()
    m = re.search(r"F14C = ([\d.]+), delta13C = ([-\d.]+)", txt)
    f_std, d_std = float(m.group(1)), float(m.group(2))
    cyc = list(csv.DictReader(open(os.path.join(d, "cycles.csv"))))
    return wheel, f_std, d_std, cyc

def pass_values(cyc):
    """Per (pass, position): 14C/12C, 13C/12C (ratio of sums) and mean time."""
    acc = {}
    for r in cyc:
        k = (int(r["pass"]), int(r["position"]))
        I, dt = float(r["I12_uA"]), float(r["duration_s"])
        a = acc.setdefault(k, [0.0, 0.0, 0.0, 0.0, 0.0])
        a[0] += float(r["counts14"]); a[1] += I * 1e-6 * dt / E
        a[2] += float(r["I13_nA"]) * 1e-3 * dt; a[3] += I * dt
        a[4] += (float(r["start_time_s"]) + dt / 2) * dt
    out = {}
    for k, (c, n12, q13, q12, tw) in acc.items():
        out[k] = dict(r14=c / n12, r13=q13 / q12, counts=c, n12=n12)
    times = {}
    for r in cyc:
        k = (int(r["pass"]), int(r["position"]))
        times.setdefault(k, []).append(float(r["start_time_s"]) + float(r["duration_s"]) / 2)
    for k in out:
        out[k]["t"] = float(np.mean(times[k]))
    return out

def main(d, out):
    wheel, f_std, d_std, cyc = load(d)
    pv = pass_values(cyc)
    std_pos = [p for p, w in wheel.items() if w["material"].startswith("OxII")]
    passes = sorted({k[0] for k in pv})
    st = sorted((pv[(p, s)]["t"], pv[(p, s)]) for p in passes for s in std_pos)
    tt = np.array([x[0] for x in st])
    r13s = np.array([x[1]["r13"] for x in st])
    # standards: normalise their 14/12 to -25 per mil with their own (known) delta13C
    r14s_n = np.array([x[1]["r14"] for x in st]) * (0.975 / (1 + d_std / 1000)) ** 2
    def std_at(t):
        return np.interp(t, tt, r13s), np.interp(t, tt, r14s_n)
    # F14C of every target per pass, normalised with its AMS-measured delta13C
    Fm = {}
    for (p, pos), v in pv.items():
        r13_ref, r14_ref = std_at(v["t"])
        d13 = (v["r13"] / r13_ref) * (1 + d_std / 1000) - 1          # AMS delta13C (VPDB scale via OxII)
        r14n = v["r14"] * (0.975 / (1 + d13)) ** 2
        Fm.setdefault(pos, []).append((r14n / r14_ref * f_std, v["n12"]))
    F = {pos: float(np.average([a for a, _ in l], weights=[c for _, c in l])) for pos, l in Fm.items()}
    # constant-contamination blank model: F_meas = F_mach + (m F + m_c)/(m + m_c) for F = 0 blanks
    bpos = [p for p, w in wheel.items() if w["material"] == "blank"]
    mb = np.array([float(wheel[p]["mass_mg_C"]) for p in bpos]); Fb = np.array([F[p] for p in bpos])
    def res(q):
        fm, mc = q[0] * 1e-4, q[1] * 1e-3
        return (fm + mc / (mb + mc) - Fb) / (0.02 * Fb + 1e-4)
    q = least_squares(res, [3.0, 1.0], bounds=([0, 0], [50, 20])).x
    fm, mc = q[0] * 1e-4, q[1] * 1e-3
    # the standards carry the same contamination: rescale so that a corrected OxII returns its certified value
    std_meas = [F[p] for p in std_pos]
    m_std = np.array([float(wheel[p]["mass_mg_C"]) for p in std_pos])
    std_exp = np.mean(fm + (m_std * f_std + mc) / (m_std + mc))
    scale = std_exp / f_std
    res_out = {}
    for p, w in wheel.items():
        if w["target_id"].startswith("U"):
            m = float(w["mass_mg_C"])
            Fs = F[p] * scale - fm
            Ft = (Fs * (m + mc) - mc) / m
            res_out[w["target_id"]] = dict(F14C=Ft, age_BP=float(-8033.0 * np.log(Ft)))
    json.dump(res_out, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
