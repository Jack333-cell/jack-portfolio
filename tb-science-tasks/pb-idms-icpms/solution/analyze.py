"""Reference reduction of a Pb isotope-dilution ICP-MS sequence from raw dual-mode detector data.

python3 analyze.py DATA_DIR OUT_JSON
"""
import csv, json, os, re, sys
import numpy as np
from scipy.optimize import least_squares

ISOS = [202, 204, 206, 207, 208]

def read_cert(d):
    txt = open(os.path.join(d, "certificates.txt")).read()
    num = lambda pat: float(re.search(pat, txt).group(1))
    srm = {204: num(r"204Pb/206Pb = ([0-9.]+)"), 206: 1.0, 207: num(r"207Pb/206Pb = ([0-9.]+)"),
           208: num(r"208Pb/206Pb = ([0-9.]+)")}
    am = re.search(r"atomic masses.*", txt).group(0)
    m = lambda pat: float(re.search(pat + r" = ([0-9.]+)", am).group(1))
    mass = {202: m("202Hg"), "Hg204": m("204Hg"), 204: m("204Pb"), 206: m("206Pb"), 207: m("207Pb"), 208: m("208Pb")}
    sp = re.search(r"atom fractions 204 = ([0-9.]+), 206 = ([0-9.]+), 207 = ([0-9.]+), 208 = ([0-9.]+)", txt)
    spike = dict(zip((204, 206, 207, 208), map(float, sp.groups())))
    hgl = re.search(r"natural Hg atom fractions.*", txt).group(0)
    hg = (float(re.search(r"202Hg = ([0-9.]+)", hgl).group(1)), float(re.search(r"204Hg = ([0-9.]+)", hgl).group(1)))
    assay_w = num(r"gravimetric Pb mass fraction = ([0-9.]+)")
    return srm, mass, spike, hg, assay_w

def load_runs(d):
    seq = list(csv.DictReader(open(os.path.join(d, "sequence.csv"))))
    runs = []
    for s in seq:
        rows = list(csv.DictReader(open(os.path.join(d, "runs", f"{s['run_id']}.csv"))))
        runs.append((s["run_id"], s["solution"], rows))
    return runs

def detector_cal(runs, nt):
    """Pulse dead time (shared) and analog-to-pulse factor per isotope, from every reading where the
    pulse stage was on and the analog signal is well above its noise."""
    rm, A, iso = [], [], []
    for _, _, rows in runs:
        for r in rows:
            for k, i in enumerate(ISOS):
                c = r[f"m{i}_pulse_counts"]; a = float(r[f"m{i}_analog"])
                if c != "" and a > 0.5:
                    rm.append(float(c) / nt); A.append(a); iso.append(k)
    rm, A, iso = np.array(rm), np.array(A), np.array(iso)
    used = sorted(set(iso))
    def res(p):
        tau = p[0] * 1e-9; g = np.ones(len(ISOS)); g[used] = p[1:] * 1e-4
        R = A / g[iso]
        return (R / (1 + R * tau) - rm) / np.sqrt(rm / nt + (4e-4 * rm) ** 2)
    p = least_squares(res, [22.0] + [1.08] * len(used)).x
    g = {ISOS[k]: p[1 + j] * 1e-4 for j, k in enumerate(used)}
    return g, p[0] * 1e-9

def rates(rows, g, tau, nread_time):
    out = {i: [] for i in ISOS}; ph = []
    for r in rows:
        ph.append(r["phase"])
        for i in ISOS:
            c = r[f"m{i}_pulse_counts"]
            if c != "":
                x = float(c) / nread_time; out[i].append(x / (1 - x * tau))
            else:
                out[i].append(float(r[f"m{i}_analog"]) / g[i])
    ph = np.array(ph); t = np.array([float(r["time_s"]) for r in rows])
    return {i: np.array(v) for i, v in out.items()}, ph, t

def net_signals(rows, g, tau, nread_time):
    R, ph, t = rates(rows, g, tau, nread_time)
    net = {i: R[i][ph == "sample"].mean() - R[i][ph == "blank"].mean() for i in ISOS}
    return net, t[ph == "sample"].mean()

def main(d, out):
    srm, mass, spike, hg, assay_w = read_cert(d)
    runs = load_runs(d)
    meth = {}
    for line in open(os.path.join(d, "method.txt")):
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); meth[k.strip()] = v.strip()
    nread_time = float(meth["dwell_per_isotope_s"]) * float(meth["sweeps_per_reading"])
    g, tau = detector_cal(runs, nread_time)
    meas = {}
    for rid, sol, rows in runs:
        net, tm = net_signals(rows, g, tau, nread_time)
        meas[sol] = meas.get(sol, []) + [(tm, net)]
    # mass bias from every SRM981 run (208/206), linear interpolation in time
    lm = np.log(mass[208] / mass[206])
    fb = []
    for sol, lst in meas.items():
        if sol.startswith("SRM981"):
            for tm, net in lst:
                fb.append((tm, np.log(net[208] / net[206] / srm[208]) / lm))
    fb.sort(); ft, fv = np.array(fb).T
    fof = lambda tm: float(np.interp(tm, ft, fv))
    def corrected(tm, net):
        f = fof(tm)
        hg204 = net[202] * hg[1] / hg[0] * (mass["Hg204"] / mass[202]) ** f
        n = dict(net); n[204] = net[204] - hg204
        return {i: n[i] / n[206] * (mass[i] / mass[206]) ** (-f) for i in (204, 207, 208)}
    ratios = {sol: corrected(*lst[0]) for sol, lst in meas.items() if not sol.startswith("SRM981")}
    sols = {r["solution"]: r for r in csv.DictReader(open(os.path.join(d, "preparations.csv")))}
    def ab_from(R):
        s = 1 + R[204] + R[207] + R[208]
        return {204: R[204] / s, 206: 1 / s, 207: R[207] / s, 208: R[208] / s}
    aw = lambda ab: sum(ab[i] * mass[i] for i in (204, 206, 207, 208))
    ab_z = ab_from(srm); Rz = srm[208]
    Ry = spike[208] / spike[206]
    wy = []
    for k in ("RID1", "RID2"):
        mz = float(sols[k]["mass_assay_standard_g"]); my = float(sols[k]["mass_spike_g"])
        Rb = ratios[k][208]
        n206z = mz * assay_w / aw(ab_z) * ab_z[206]
        n206y = n206z * (Rz - Rb) / (Rb - Ry)
        wy.append(n206y / spike[206] * aw(spike) / my)
    wy = float(np.mean(wy))
    res = {}
    for s in ("S1", "S2", "S3"):
        Rx = ratios[f"{s}_nat"]; ab_x = ab_from(Rx)
        mx = float(sols[f"{s}_blend"]["mass_sample_g"]); my = float(sols[f"{s}_blend"]["mass_spike_g"])
        Rb = ratios[f"{s}_blend"][208]
        n206y = my * wy / aw(spike) * spike[206]
        n206x = n206y * (Ry - Rb) / (Rb - Rx[208])
        w = n206x / ab_x[206] * aw(ab_x) / mx * 1e3
        res[s] = dict(pb_ng_per_g=w, r208_206=Rx[208], r207_206=Rx[207], r206_204=1 / Rx[204])
    json.dump(res, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
