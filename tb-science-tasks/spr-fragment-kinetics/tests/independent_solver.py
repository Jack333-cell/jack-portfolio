"""Independent solver for spr-fragment-kinetics (used to check the true values and tolerances).

python3 independent_solver.py DATA_DIR OUT_JSON

Structurally different from the reference solution:
  * no parametric shape for the sample plug: for each flow rate the concentration profile is the
    least-squares average of the drift-corrected, bulk-normalised Fc1 traces of all cycles at that flow;
    the profile at Fc2 is that template shifted by the inter-cell delay (fitted on the solvent-correction
    cycles, scaled by 1/flow);
  * solvent correction with a cubic calibration curve applied to the shifted template;
  * double referencing with the nearest blank cycle at the same flow rate (not a mean blank);
  * surface capacity interpolated linearly in run order between control-compound plateaus;
  * post-regeneration settling: time constant by grid search on the quiet parts of the Fc1 traces
    (before the injection and after the bulk plug), amplitude per cycle from Fc1; the larger settling
    on Fc2 is a free global factor in the kinetic fit (started from blank pairs);
  * kinetic model integrated with scipy's adaptive Runge-Kutta per cycle; a separate transport
    coefficient for each flow rate (no flow^(1/3) law).
"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


def read(path):
    rows = [l for l in open(path) if not l.startswith("#")][1:]
    a = np.array([[float(x) for x in l.split(",")] for l in rows])
    return a[:, 0], a[:, 1], a[:, 2]


def main(data_dir, out_json):
    lines = open(os.path.join(data_dir, "cycles.csv")).read().split("\n")[1:]
    cyc = []
    for ln in filter(None, lines):
        n, f, kind, flow, conc = ln.split(",")
        t, a, b = read(os.path.join(data_dir, f))
        cyc.append(dict(n=int(n), kind=kind, flow=float(flow), conc=float(conc), t=t, a=a, b=b))
    t = cyc[0]["t"]
    quiet = (t < 29.5) | (t > 110)          # Fc1 carries no sample there (bulk plug over by ~95 s)
    pre = t < 29.5

    def quiet_cost(ts):
        A = np.column_stack([np.ones(quiet.sum()), t[quiet], np.exp(-t[quiet] / ts)])
        P = A @ np.linalg.pinv(A)
        return sum(float(np.sum((c["a"][quiet] - P @ c["a"][quiet]) ** 2)) for c in cyc)
    # settling time of the chip after regeneration: grid search on the quiet parts of the Fc1 traces
    grid = np.arange(15.0, 200.0, 2.5)
    ts = grid[int(np.argmin([quiet_cost(g) for g in grid]))]
    fine_g = np.arange(ts - 2.5, ts + 2.51, 0.1)
    ts = fine_g[int(np.argmin([quiet_cost(g) for g in fine_g]))]
    E = np.exp(-t / ts)
    for c in cyc:
        # Fc1: offset, drift and settling from the regions without sample
        A = np.column_stack([np.ones(quiet.sum()), t[quiet], E[quiet]])
        co, *_ = np.linalg.lstsq(A, c["a"][quiet], rcond=None)
        c["drift"] = co[0] + co[1] * t + co[2] * E
        c["s1"] = co[2]
        c["a1"] = c["a"] - c["drift"]
        c["b1"] = c["b"] - c["drift"] - (c["b"][pre] - c["drift"][pre]).mean()
        c["B"] = c["a1"][(t > 70) & (t < 89)].mean()
    # Fc2 settles more than Fc1: (k - 1) * s1 * E remains in b1. Estimated from all pairs of blanks at
    # the same flow rate, on the parts of the traces without sample at Fc2 (before the injection and
    # after 110 s), where their bulk is absent and their matrix responses cancel; each pair detrended.
    # Removed before the solvent correction; refined in the kinetic fit.
    bl_all = [c for c in cyc if c["kind"] == "blank"]
    D = np.column_stack([np.ones(quiet.sum()), t[quiet]])
    proj = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
    num = den = 0.0
    for i, bi in enumerate(bl_all):
        for bj in bl_all[i + 1:]:
            if bi["flow"] == bj["flow"]:
                x = proj((bi["s1"] - bj["s1"]) * E[quiet])
                y = proj((bi["b1"] - bj["b1"])[quiet])
                num += x @ y
                den += x @ x
    kx = num / den
    for c in cyc:
        c["b1"] = c["b1"] - kx * c["s1"] * E
        c["b1"] = c["b1"] - c["b1"][pre].mean()
    flows = sorted({c["flow"] for c in cyc})
    tmpl = {}
    for fl in flows:
        g = [c for c in cyc if c["flow"] == fl]
        Bs = np.array([c["B"] for c in g])
        tmpl[fl] = sum(c["B"] * c["a1"] for c in g) / (Bs ** 2).sum()
    fine = np.arange(0, 240.0001, 0.01)

    def shifted(fl, d):
        return np.interp(t - d, t, tmpl[fl], left=0.0, right=0.0)

    sol = [c for c in cyc if c["kind"] == "solvent"]
    fl0 = sol[0]["flow"]
    xs = np.array([c["B"] for c in sol])
    ys = np.array([(c["b1"] - c["a1"])[(t > 75) & (t < 89)].mean() for c in sol])
    q = np.polyfit(xs, ys, 3)
    qq = lambda x: x + np.polyval(q, x) - q[-1]       # Fc2 bulk as a function of Fc1 bulk
    zero = min(sol, key=lambda c: abs(c["B"]))

    def rd(p):
        P = shifted(fl0, p[0])
        r = []
        for c in sol:
            if c is zero:
                continue
            m = (c["b1"] - zero["b1"]) - (qq(c["B"] * P) - qq(zero["B"] * P))
            r.append(m - m[pre].mean())
        return np.concatenate(r)
    d0 = least_squares(rd, [0.5]).x[0]
    vol = d0 * fl0
    for c in cyc:
        P2 = shifted(c["flow"], vol / c["flow"])
        c["P2"] = P2
        c["z"] = c["b1"] - qq(c["B"] * P2)
    # nearest blank (run order, same flow)
    for c in cyc:
        if c["kind"] in ("analyte", "control"):
            bl = [b for b in cyc if b["kind"] == "blank" and b["flow"] == c["flow"]]
            nb = min(bl, key=lambda b: abs(b["n"] - c["n"]))
            c["w"] = c["z"] - nb["z"]
            c["sx"] = (c["s1"] - nb["s1"]) * E
    ctl = [c for c in cyc if c["kind"] == "control"]
    cn = np.array([c["n"] for c in ctl])
    cp = np.array([c["w"][(t > 82) & (t < 89.5)].mean() for c in ctl])
    ana = [c for c in cyc if c["kind"] == "analyte"]
    for c in ana:
        c["cap"] = np.interp(c["n"], cn, cp) / cp[0]
    fl_index = {fl: i for i, fl in enumerate(flows)}

    def curve(c, ka, kd, kt, Rm):
        Rk = Rm * c["cap"]
        Cfun = lambda s: c["conc"] * 1e-6 * np.interp(s, t, c["P2"])

        def f(s, R):
            C = Cfun(s)
            cs = (kt * C + kd * R[0]) / (kt + ka * (Rk - R[0]))
            return [ka * cs * (Rk - R[0]) - kd * R[0]]
        out = solve_ivp(f, (0, 240), [0.0], t_eval=t, method="RK45", rtol=1e-7, atol=1e-6, max_step=0.2)
        return out.y[0]

    sel = t >= 25

    def res(p):
        ka, kd, Rm = np.exp(p[0]), np.exp(p[1]), np.exp(p[2])
        kts = np.exp(p[3:-1])
        r = []
        for c in ana:
            R = curve(c, ka, kd, kts[fl_index[c["flow"]]], Rm)
            e = (c["w"] - R - p[-1] * c["sx"])[sel]
            A = np.column_stack([np.ones(sel.sum()), t[sel] - 30])
            co, *_ = np.linalg.lstsq(A, e, rcond=None)
            r.append(e - A @ co)
        return np.concatenate(r)

    best = None
    for ka0, kd0 in ((2e5, 0.03), (6e5, 0.08)):
        p0 = np.r_[np.log([ka0, kd0, 40.0] + [ka0 * 30] * len(flows)), 0.0]
        r = least_squares(res, p0, diff_step=1e-4, max_nfev=150)
        if best is None or r.cost < best.cost:
            best = r
    ka, kd = np.exp(best.x[0]), np.exp(best.x[1])
    out = {"ka_per_M_per_s": float(ka), "kd_per_s": float(kd), "KD_nM": float(kd / ka * 1e9)}
    json.dump(out, open(out_json, "w"))
    print(json.dumps(out), "kt", np.exp(best.x[3:-1]), "Rmax %.2f delay %.3f settle %.1f s Fc2/Fc1 %.2f"
          % (np.exp(best.x[2]), d0, ts, 1 + kx + best.x[-1]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
