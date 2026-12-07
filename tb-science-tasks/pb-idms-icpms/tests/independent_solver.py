"""Independent reduction of the Pb IDMS sequence (written separately from solution/analyze.py).

python3 independent_solver.py DATA_DIR OUT_JSON
Detector: dead time from the pulse/analog ratio versus count rate (1-D search), then a per-mass
analog factor by a weighted mean of pulse/analog in each mass. Mass bias: exponential law, quadratic
in time through all SRM 981 runs. Blends: amounts of each isotope from a two-component mixing solve.
"""
import csv, json, os, re, sys
import numpy as np

MS = [202, 204, 206, 207, 208]

def parse(d):
    t = open(os.path.join(d, "certificates.txt")).read()
    srm = dict(zip((204, 207, 208), map(float, re.search(
        r"204Pb/206Pb = ([\d.]+), 207Pb/206Pb = ([\d.]+), 208Pb/206Pb = ([\d.]+)", t).groups())))
    srm[206] = 1.0
    am = re.search(r"atomic masses.*", t).group(0)
    mass = {k: float(re.search(k + r" = ([\d.]+)", am).group(1)) for k in ("202Hg", "204Hg", "204Pb", "206Pb", "207Pb", "208Pb")}
    spf = dict(zip((204, 206, 207, 208), map(float, re.search(
        r"204 = ([\d.]+), 206 = ([\d.]+), 207 = ([\d.]+), 208 = ([\d.]+)", t).groups())))
    hgl = re.search(r"natural Hg atom fractions.*", t).group(0)
    hg = [float(x) for x in re.findall(r"= ([\d.]+)", hgl)]
    w_assay = float(re.search(r"mass fraction = ([\d.]+) ug/g", t).group(1))
    meth = dict(l.split("=", 1) for l in open(os.path.join(d, "method.txt")) if "=" in l and not l.startswith("#"))
    tread = float(meth["dwell_per_isotope_s "]) * float(meth["sweeps_per_reading "])
    return srm, mass, spf, hg, w_assay, tread

def main(d, out):
    srm, mass, spf, hg, w_assay, tread = parse(d)
    M = {204: mass["204Pb"], 206: mass["206Pb"], 207: mass["207Pb"], 208: mass["208Pb"]}
    seq = list(csv.DictReader(open(os.path.join(d, "sequence.csv"))))
    data = [(s["solution"], list(csv.DictReader(open(os.path.join(d, "runs", s["run_id"] + ".csv"))))) for s in seq]
    pr, an, mm = [], [], []
    for _, rows in data:
        for r in rows:
            for m in MS:
                c = r[f"m{m}_pulse_counts"]; a = float(r[f"m{m}_analog"])
                if c != "" and a > 0.5:
                    pr.append(float(c) / tread); an.append(a); mm.append(m)
    pr, an, mm = map(np.array, (pr, an, mm))
    def spread(tau):
        tot = 0.0
        for m in set(mm):
            k = mm == m
            q = (pr[k] / (1 - pr[k] * tau)) / an[k]
            w = an[k]
            tot += np.sum(w * (q - np.average(q, weights=w)) ** 2)
        return tot
    taus = np.linspace(10e-9, 40e-9, 301)
    for _ in range(3):
        v = [spread(x) for x in taus]; b = taus[int(np.argmin(v))]
        taus = np.linspace(b - (taus[1] - taus[0]) * 2, b + (taus[1] - taus[0]) * 2, 201)
    tau = b
    pa = {}
    for m in set(mm):
        k = mm == m
        q = (pr[k] / (1 - pr[k] * tau)) / an[k]
        pa[m] = np.average(q, weights=an[k])        # cps per analog unit
    def counts(rows):
        out = {m: [] for m in MS}
        for r in rows:
            for m in MS:
                c = r[f"m{m}_pulse_counts"]
                out[m].append(float(c) / tread / (1 - float(c) / tread * tau) if c != "" else float(r[f"m{m}_analog"]) * pa[m])
        return {m: np.array(v) for m, v in out.items()}
    runs = []
    for sol, rows in data:
        c = counts(rows); ph = np.array([r["phase"] for r in rows]); tt = np.array([float(r["time_s"]) for r in rows])
        net = {m: c[m][ph == "sample"].mean() - c[m][ph == "blank"].mean() for m in MS}
        runs.append((sol, tt[ph == "sample"].mean(), net))
    # mass bias, exponential law, quadratic drift in time
    T, F = [], []
    for sol, tm, net in runs:
        if sol.startswith("SRM981"):
            T.append(tm); F.append(np.log(net[208] / net[206] / srm[208]) / np.log(M[208] / M[206]))
    cf = np.polyfit(T, F, 2 if len(T) > 4 else 1)
    def corr(tm, net):
        f = np.polyval(cf, tm)
        x = dict(net)
        x[204] = net[204] - net[202] * hg[1] / hg[0] * (mass["204Hg"] / mass["202Hg"]) ** f
        return {m: x[m] / x[206] * (M[206] / M[m]) ** f for m in (204, 207, 208)}
    R = {sol: corr(tm, net) for sol, tm, net in runs if not sol.startswith("SRM981")}
    sols = {r["solution"]: r for r in csv.DictReader(open(os.path.join(d, "preparations.csv")))}
    def comp(Rd):
        v = np.array([Rd[204], 1.0, Rd[207], Rd[208]]); return v / v.sum()
    iso = [204, 206, 207, 208]
    Mv = np.array([M[i] for i in iso])
    a_srm = comp(srm); a_sp = np.array([spf[i] for i in iso])
    def mix(a1, a2, Rb):
        """moles of component 2 per mole of component 1 so that the blend has 208/206 = Rb."""
        return (a1[3] - Rb * a1[1]) / (Rb * a2[1] - a2[3])
    wsp = []
    for k in ("RID1", "RID2"):
        mz, my = float(sols[k]["mass_assay_standard_g"]), float(sols[k]["mass_spike_g"])
        nz = mz * w_assay / (a_srm @ Mv)
        wsp.append(mix(a_srm, a_sp, R[k][208]) * nz * (a_sp @ Mv) / my)
    wsp = np.mean(wsp)
    res = {}
    for s in ("S1", "S2", "S3"):
        ax = comp(R[f"{s}_nat"])
        mx, my = float(sols[f"{s}_blend"]["mass_sample_g"]), float(sols[f"{s}_blend"]["mass_spike_g"])
        ny = my * wsp / (a_sp @ Mv)
        nx = ny / mix(ax, a_sp, R[f"{s}_blend"][208])
        res[s] = dict(pb_ng_per_g=float(nx * (ax @ Mv) / mx * 1e3), r208_206=float(R[f"{s}_nat"][208]),
                      r207_206=float(R[f"{s}_nat"][207]), r206_204=float(1 / R[f"{s}_nat"][204]))
    json.dump(res, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
