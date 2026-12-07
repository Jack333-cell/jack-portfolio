"""Independent reduction used to check the truth-by-construction values and calibrate tolerances.

Differs from solution/analyze.py in every stage:
- intercepts from a straight line fitted to the first 10 cycles only;
- furnace blank as a fitted model c0 + c1*exp(T/s) for 40Ar, with 36Ar and 38Ar from the mean
  blank isotope ratios, instead of interpolating the per-temperature means;
- the pressure coefficient of the mass bias from the median slope of back-to-back 1/4/16-shot
  pipette trios, and the size-normalised bias interpolated point to point in time, instead of one
  joint least-squares model with a linear time drift per session;
- decay factors by numerical integration of production and decay on a 1-minute grid;
- interference factors as ratios of summed salt signals;
- J from a least-absolute-deviation quadratic in height, grains more than 1 % off it rejected,
  then a least-squares quadratic through the remaining grains;
- R and the trapped ratio from a weighted fit of 40Ar = R*39Ar(K) + T*36Ar(trapped) without
  intercept (no isochron normalisation).

python3 independent_solver.py DATA_DIR  -> prints JSON
"""
import csv, json, math, os, sys
from datetime import datetime, timedelta

import numpy as np

ISOS = ("Ar40", "Ar39", "Ar38", "Ar37", "Ar36")


def pt(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def load(path):
    rows = [l.strip().split(",") for l in open(path) if l.strip() and not l.startswith("#") and not l.startswith("cycle")]
    base = np.mean([float(r[3]) for r in rows if r[1] == "baseline"])
    out, err = {}, {}
    for m in ISOS:
        d = [(float(r[2]), float(r[3]) - base) for r in rows if r[1] == m and int(r[0]) <= 10]
        t, y = np.array(d).T
        p, cov = np.polyfit(t, y, 1, cov=True)
        out[m], err[m] = p[1], math.sqrt(cov[1, 1])
    return out, err


def decay_numeric(half_h, segs, t):
    lam = math.log(2) / half_h
    n = 0.0
    tot = 0.0
    for s, e, p in segs:
        k = int(round((e - s).total_seconds() / 60))
        for i in range(k):
            tm = s + timedelta(minutes=i + 0.5)
            n += p * math.exp(-lam * (t - tm).total_seconds() / 3600)
            tot += p
    return n / tot


def solve(d):
    C = json.load(open(os.path.join(d, "constants.json")))
    I = json.load(open(os.path.join(d, "irradiation.json")))
    M = C["isotope_mass_u"]; ATM = C["atmospheric_40Ar_36Ar"]; lam = C["lambda_40K_total_per_yr"]
    segs = [(pt(s["start"]), pt(s["end"]), s["relative_power"]) for s in I["irradiation_segments"]]
    rows = list(csv.DictReader(open(os.path.join(d, "run_log.csv"))))
    for r in rows:
        r["t"] = pt(r["inlet_time"])
        r["v"], r["e"] = load(os.path.join(d, r["file"]))
    t0 = rows[0]["t"]
    for r in rows:
        r["ts"] = (r["t"] - t0).total_seconds() / 86400
    # sessions
    sess, k = [], 0
    for i, r in enumerate(rows):
        if i and r["ts"] - rows[i - 1]["ts"] > 2:
            k += 1
        r["sess"] = k
    # blanks
    lb = {}
    for s in set(r["sess"] for r in rows):
        b = [r["v"] for r in rows if r["sess"] == s and r["kind"] == "blank" and r["extraction"] == "laser"]
        lb[s] = {m: np.mean([x[m] for x in b]) for m in ISOS} if b else None
    fb = [r for r in rows if r["kind"] == "blank" and r["extraction"] == "furnace"]
    from scipy.optimize import curve_fit
    T = np.array([float(r["temperature_C"]) for r in fb]); y40 = np.array([r["v"]["Ar40"] for r in fb])
    f = lambda T, c0, c1, s: c0 + c1 * np.exp((T - 1450) / s)
    pf, _ = curve_fit(f, T, y40, p0=(5, 300, 150), maxfev=20000)
    r36 = np.sum([r["v"]["Ar36"] for r in fb]) / y40.sum()
    r38 = np.sum([r["v"]["Ar38"] for r in fb]) / y40.sum()
    cold = fb[int(np.argmin(T))]["v"]

    def blank(r):
        if r["extraction"] == "furnace":
            b40 = f(float(r["temperature_C"]), *pf)
            return {"Ar40": b40, "Ar36": b40 * r36, "Ar38": b40 * r38, "Ar39": 0.0, "Ar37": 0.0}
        return lb[r["sess"]] if lb[r["sess"]] else cold
    for r in rows:
        if r["kind"] != "blank":
            b = blank(r)
            r["n"] = {m: r["v"][m] - b[m] for m in ISOS}
    # mass bias: pressure coefficient from the 1/4/16-shot pipette trios measured back to back,
    # then the size-normalised beta interpolated point to point in time
    lnm = math.log(M["Ar40"] / M["Ar36"])
    gas = lambda r: math.log(sum(r["v"].values()))
    airs = [r for r in rows if r["kind"] == "air"]
    for r in airs:
        r["beta"] = math.log(r["n"]["Ar40"] / r["n"]["Ar36"] / ATM) / lnm
    slopes = []
    for i in range(len(airs) - 2):
        tri = airs[i:i + 3]
        if tri[-1]["ts"] - tri[0]["ts"] < 0.15 and len(set(round(gas(r), 1) for r in tri)) == 3:
            slopes.append(np.polyfit([gas(r) for r in tri], [r["beta"] for r in tri], 1)[0])
    sp = float(np.median(slopes))
    ta = np.array([r["ts"] for r in airs]); b0 = np.array([r["beta"] - sp * gas(r) for r in airs])
    for r in rows:
        if r["kind"] in ("blank", "air"):
            continue
        be = float(np.interp(r["ts"], ta, b0)) + sp * gas(r)
        c = {m: r["n"][m] * (M["Ar40"] / M[m]) ** be for m in ISOS}
        c["Ar37"] /= decay_numeric(C["half_life_37Ar_days"] * 24, segs, r["t"])
        c["Ar39"] /= decay_numeric(C["half_life_39Ar_years"] * 365.25 * 24, segs, r["t"])
        r["c"] = c
    caf = [r["c"] for r in rows if r["kind"] == "caf2"]
    kg = [r["c"] for r in rows if r["kind"] == "kglass"]
    s37 = sum(c["Ar37"] for c in caf)
    f36 = sum(c["Ar36"] - c["Ar40"] / ATM for c in caf) / s37
    f39 = sum(c["Ar39"] for c in caf) / s37
    f40k = sum(c["Ar40"] - ATM * c["Ar36"] for c in kg) / sum(c["Ar39"] for c in kg)
    # J
    lt = math.exp(lam * C["monitor_age_Ma"] * 1e6) - 1
    byh = {}
    for r in rows:
        if r["kind"] == "monitor":
            c = r["c"]; k39 = c["Ar39"] - f39 * c["Ar37"]
            a36 = c["Ar36"] - f36 * c["Ar37"]
            R = (c["Ar40"] - f40k * k39 - ATM * a36) / k39
            byh.setdefault(float(r["height_mm"]), []).append(lt / R)
    h = np.array([k for k in byh for _ in byh[k]]); j = np.array([v for k in byh for v in byh[k]])
    w = np.ones_like(j)
    for _ in range(100):   # least-absolute-deviation quadratic by iteratively reweighted LS
        p = np.polyfit(h, j, 2, w=np.sqrt(w))
        w = 1.0 / np.maximum(np.abs(j - np.polyval(p, h)), 1e-9 * j.mean())
    keep = np.abs(j / np.polyval(p, h) - 1) < 0.01
    unk = [r for r in rows if r["kind"] == "unknown"]
    hu = float(unk[0]["height_mm"])
    J = float(np.polyval(np.polyfit(h[keep], j[keep], 2), hu))
    # 40 = R*39K + T*36t, weighted
    A, b, w = [], [], []
    for r in unk:
        c = r["c"]; e = r["e"]
        k39 = c["Ar39"] - f39 * c["Ar37"]
        t36 = c["Ar36"] - f36 * c["Ar37"]
        A.append([k39, t36]); b.append(c["Ar40"] - f40k * k39)
        w.append(1.0 / (e["Ar36"] ** 2 + (f36 * e["Ar37"]) ** 2 + (0.03 * (r["v"]["Ar36"] - r["n"]["Ar36"])) ** 2))
    A, b, w = np.array(A), np.array(b), np.array(w)
    sw = np.sqrt(w)   # residual of 40Ar is dominated by T * sigma(36Ar(trapped))
    R, Tr = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
    return {"J": J, "age_Ma": math.log(1 + J * R) / lam / 1e6, "trapped_40Ar_36Ar": Tr}


if __name__ == "__main__":
    print(json.dumps(solve(sys.argv[1])))
