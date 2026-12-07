"""Reference analysis for spr-fragment-kinetics.

python3 analyze.py DATA_DIR OUT_JSON

1. Injection timing: for each flow rate, the Fc1 trace of every cycle is fitted as a dispersed sample
   plug (front arrival d1, rise/fall time tau) times a per-cycle bulk amplitude, plus offset and linear
   drift (the drift is common to both cells and is removed from Fc2 as well). The inter-cell delay to Fc2 is fitted on the solvent-correction cycles (30 uL/min) and scaled
   by 1/flow for other flow rates (fixed volume between the cells).
2. Solvent correction: plateau of (Fc2 - Fc1) against plateau of Fc1 in the solvent-correction cycles,
   quadratic; applied in the time domain to the aligned Fc1 bulk of each cycle.
3. Double referencing: the mean corrected blank trace per flow rate is subtracted.
4. Surface capacity: control-compound plateaus against cycle number, log-linear (constant fractional
   loss of activity per cycle).
5. Global fit of the analyte cycles: 1:1 binding with two-compartment mass transport,
   kt proportional to flow^(1/3), driven by the measured concentration profile; capacity per cycle
   from step 4; per-cycle offset and drift solved linearly (variable projection).
"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares

T_ON, T_OFF = 30.0, 90.0


def read_cycle(path):
    head, rows = {}, []
    for line in open(path):
        if line.startswith("#"):
            k, v = line[1:].split("=", 1)
            head[k.strip()] = v.strip()
        elif line[0].isdigit() or line[0] == "-":
            rows.append([float(x) for x in line.split(",")])
    a = np.array(rows)
    return head, a[:, 0], a[:, 1], a[:, 2]


def load(data_dir):
    cyc = []
    lines = open(os.path.join(data_dir, "cycles.csv")).read().strip().splitlines()[1:]
    for ln in lines:
        c, f, kind, flow, conc = ln.split(",")
        h, t, f1, f2 = read_cycle(os.path.join(data_dir, f))
        pre = (t >= 18) & (t < 29.5)
        d = dict(cycle=int(c), kind=kind, flow=float(flow), conc=float(conc), t=t,
                 y1=f1 - f1[pre].mean(), y2=f2 - f2[pre].mean(), nreg=int(c) - 1,
                 lv=float(h.get("solvent_dmso_percent", "nan")))
        cyc.append(d)
    return cyc


def plug(t, front, tau, dur=T_OFF - T_ON):
    a = 1 - np.exp(-np.clip(t - front, 0, None) / tau)
    b = 1 - np.exp(-np.clip(t - front - dur, 0, None) / tau)
    return a - b


def linfit(cols, y):
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef, y - A @ coef


def settle(t, ts):
    return np.exp(-t / ts)


def fit_timing(cs, which="y1", front0=32.0, ts0=60.0):
    """Shared front, plug rise time and settling time for a group of cycles; per-cycle bulk amplitude,
    settling amplitude, offset and drift solved linearly."""
    def res(p):
        fr, lt, lts = p
        out = []
        for c in cs:
            t = c["t"]
            cols = [plug(t, fr, np.exp(lt)), settle(t, np.exp(lts)), np.ones_like(t), t - 30]
            out.append(linfit(cols, c[which])[1])
        return np.concatenate(out)
    r = least_squares(res, [front0, np.log(1.0), np.log(ts0)], x_scale=[0.1, 0.1, 0.1])
    return r.x[0], np.exp(r.x[1]), np.exp(r.x[2])


def main(data_dir, out_json):
    cyc = load(data_dir)
    flows = sorted({c["flow"] for c in cyc})
    timing, tss = {}, []
    for fl in flows:
        g = [c for c in cyc if c["flow"] == fl]
        fr, tau, ts = fit_timing(g, "y1", T_ON + 1.0 * 60 / fl)
        timing[fl] = [fr, tau]
        tss.append((ts, len(g)))
    ts = sum(a * n for a, n in tss) / sum(n for _, n in tss)   # settling time, a property of the chip
    # per cycle: Fc1 bulk amplitude, settling amplitude and drift (Fc1 carries no binding)
    for c in cyc:
        fr, tau = timing[c["flow"]]
        t = c["t"]
        coef, _ = linfit([plug(t, fr, tau), settle(t, ts), np.ones_like(t), t - 30], c["y1"])
        c["B"], c["a1"] = coef[0], coef[1]
        c["S"] = settle(t, ts)
        # the part of the Fc1 baseline that Fc2 shares one-to-one; Fc2 settles more (see below)
        c["drift"] = coef[1] * c["S"] + coef[2] + coef[3] * (t - 30)
    # inter-cell delay and solvent-correction curve from the solvent cycles
    sol = [c for c in cyc if c["kind"] == "solvent"]
    x = np.array([c["B"] for c in sol])
    pl = lambda c, k: c[k][(c["t"] > 75) & (c["t"] < 89)].mean()
    y = np.array([pl(c, "y2") - pl(c, "y1") for c in sol])
    sc = np.polyfit(x, y, 2)            # y2 - y1 = sc0 x^2 + sc1 x + sc2 (sc2: matrix plateau)
    h = lambda b: b + sc[0] * b * b + sc[1] * b
    fl0 = sol[0]["flow"]
    fr1, tau0 = timing[fl0]

    # the matrix response is the same in every injection: take differences to the solvent cycle whose
    # bulk is closest to zero so that only the bulk terms remain
    ref = min(sol, key=lambda c: abs(c["B"]))

    def res_delay(p):
        out = []
        pr = plug(ref["t"], fr1 + p[0], tau0)
        for c in sol:
            if c is ref:
                continue
            t = c["t"]
            model = h(c["B"] * pr) - h(ref["B"] * pr)
            out.append(linfit([np.ones_like(t), t - 30], c["y2"] - ref["y2"] - model)[1])
        return np.concatenate(out)
    dl = least_squares(res_delay, [0.5], x_scale=[0.05]).x[0]
    vol_cell = dl * fl0                    # delay * flow is a fixed volume
    for c in cyc:
        fr, tau = timing[c["flow"]]
        c["p2"] = plug(c["t"], fr + vol_cell / c["flow"], tau)
        c["z"] = c["y2"] - h(c["B"] * c["p2"]) - c["drift"]
    # extra settling on Fc2: (k - 1) * a1 * S(t). Blank cycles carry no binding and share the same
    # matrix response at a given flow rate, so differences between them leave only the extra settling
    # (plus offset and drift per pair); k - 1 is the least-squares slope. It is refined in the global fit.
    ref_cyc = [c for c in cyc if c["kind"] == "blank"]
    num = den = 0.0
    for i, ci in enumerate(ref_cyc):
        for cj in ref_cyc[i + 1:]:
            if ci["flow"] != cj["flow"]:
                continue
            t = ci["t"]
            x = ci["a1"] * ci["S"] - cj["a1"] * cj["S"]
            d = ci["z"] - cj["z"]
            A = np.column_stack([np.ones_like(t), t - 30])
            P = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
            xp, dp = P(x), P(d)
            num += xp @ dp
            den += xp @ xp
    kx = num / den
    for c in cyc:
        c["z"] = c["z"] - kx * c["a1"] * c["S"]
        c["z"] = c["z"] - c["z"][(c["t"] >= 18) & (c["t"] < 29.5)].mean()   # re-zero before the injection
    # double referencing: mean corrected blank per flow rate
    blank = {}
    for fl in flows:
        bl = [c["z"] for c in cyc if c["kind"] == "blank" and c["flow"] == fl]
        blank[fl] = np.mean(bl, axis=0)
    for c in cyc:
        c["w"] = c["z"] - blank[c["flow"]]
    # surface capacity from control plateaus
    ctl = [c for c in cyc if c["kind"] == "control"]
    lp = []
    for c in ctl:
        lp.append(np.log(c["w"][(c["t"] > 80) & (c["t"] < 89.5)].mean()))
    nr = np.array([c["nreg"] for c in ctl])
    slope = np.polyfit(nr, lp, 1)[0]
    ana = [c for c in cyc if c["kind"] == "analyte"]
    for c in ana:
        c["cap"] = np.exp(slope * c["nreg"])
        abl = np.mean([b["a1"] for b in cyc if b["kind"] == "blank" and b["flow"] == c["flow"]])
        c["Sx"] = (c["a1"] - abl) * c["S"]
    # global kinetic fit
    dt = 0.1
    tg = np.arange(0.0, 240.0 + 1e-9, dt)
    C = np.array([c["conc"] * 1e-6 * np.interp(tg, c["t"], c["p2"]) for c in ana])
    cap = np.array([c["cap"] for c in ana])
    ktf = np.array([(c["flow"] / 30.0) ** (1 / 3) for c in ana])
    sel = [(c["t"] >= 25) for c in ana]
    step = int(round(0.2 / dt))

    def integrate(ka, kd, kt30, Rm):
        Rmk = Rm * cap
        kt = kt30 * ktf
        R = np.zeros(len(ana))
        out = np.zeros((len(ana), len(tg)))

        def f(R, Cc):
            cs = (kt * Cc + kd * R) / (kt + ka * (Rmk - R))
            return ka * cs * (Rmk - R) - kd * R
        for i in range(len(tg) - 1):
            c0, c1 = C[:, i], C[:, i + 1]
            cm = 0.5 * (c0 + c1)
            k1 = f(R, c0); k2 = f(R + 0.5 * dt * k1, cm)
            k3 = f(R + 0.5 * dt * k2, cm); k4 = f(R + dt * k3, c1)
            R = R + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            out[:, i + 1] = R
        return out[:, ::step]

    def res(p):
        R = integrate(*np.exp(p[:4]))
        out = []
        for k, c in enumerate(ana):
            t = c["t"][sel[k]]
            r = c["w"][sel[k]] - R[k][: len(c["t"])][sel[k]] - p[4] * c["Sx"][sel[k]]
            out.append(linfit([np.ones_like(t), t - 30], r)[1])
        return np.concatenate(out)

    best = None
    top = max(c["conc"] for c in ana) * 1e-6
    for ka0 in (1e5, 1e6):
        for kd0 in (0.02, 0.1):
            p0 = np.r_[np.log([ka0, kd0, ka0 * 40, 40.0]), 0.0]
            r = least_squares(res, p0, x_scale=np.r_[1.0, 1.0, 1.0, 1.0, 0.05], max_nfev=200)
            if best is None or r.cost < best.cost:
                best = r
    ka, kd, kt30, Rm = np.exp(best.x[:4])
    kx += best.x[4]
    out = {"ka_per_M_per_s": float(ka), "kd_per_s": float(kd), "KD_nM": float(kd / ka * 1e9)}
    with open(out_json, "w") as fh:
        json.dump(out, fh)
    print(json.dumps(out), "kt30 %.3g Rmax %.2f decay/cycle %.4f delay %.3f settle %.1f s, Fc2/Fc1 %.2f"
          % (kt30, Rm, -slope, dl, ts, 1 + kx))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
