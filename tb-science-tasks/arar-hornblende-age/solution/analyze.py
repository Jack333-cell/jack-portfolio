"""Reference reduction of a 40Ar/39Ar sequence (salts, flux monitors, furnace step heating).

python3 analyze.py DATA_DIR OUT_JSON
"""
import csv, json, math, os, sys
from datetime import datetime

import numpy as np

ISOS = ("Ar40", "Ar39", "Ar38", "Ar37", "Ar36")
OPT = {  # switches used only for the ablation study in the README; all True = reference
    "baseline": True, "decay37": True, "salts": True, "caf2_atm": True, "mass_bias": True,
    "bias_interp": True, "furnace_T": True, "monitor_reject": True, "j_quadratic": True,
    "isochron": True, "k40": True,
    # alternatives that are also correct practice (must pass) or common slips (must fail)
    "intercept_linear": True, "intercept_regress": True, "furnace_loginterp": True,
    "furnace_bytemp": True, "york": True, "beta_size": True,
}


def parse_time(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def read_analysis(path):
    hdr, rows = {}, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                k, v = line[1:].split("=", 1)
                hdr[k.strip()] = v.strip()
            elif line.startswith("cycle"):
                continue
            elif line.strip():
                c, iso, t, s = line.strip().split(",")
                rows.append((iso, float(t), float(s)))
    return hdr, rows


def intercepts(rows):
    """Baseline-corrected time-zero intercept and its standard error for each isotope."""
    base = np.array([s for iso, t, s in rows if iso == "baseline"])
    b = base.mean() if OPT["baseline"] else 0.0
    out = {}
    for m in ISOS:
        t = np.array([tt for iso, tt, s in rows if iso == m])
        y = np.array([s for iso, tt, s in rows if iso == m]) - b
        if not OPT["intercept_regress"]:
            out[m] = (float(y.mean()), float(y.std(ddof=1) / math.sqrt(len(y))))
            continue
        X = np.vstack([np.ones_like(t), t]).T if OPT["intercept_linear"] else np.vstack([np.ones_like(t), t, t * t]).T
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        s2 = (r @ r) / max(len(y) - X.shape[1], 1)
        cov = s2 * np.linalg.inv(X.T @ X)
        se = math.sqrt(cov[0, 0] + base.var(ddof=1) / len(base))
        out[m] = (coef[0], se)
    return out


def decay_factor(lam, segs, t):
    num = den = 0.0
    for s, e, p in segs:
        d = (e - s).total_seconds() / 3600.0
        num += p * (1 - math.exp(-lam * d)) / lam * math.exp(-lam * (t - e).total_seconds() / 3600.0)
        den += p * d
    return num / den


def york(x, sx, y, sy, r=None):
    """York et al. (2004) straight-line fit with errors in both coordinates."""
    if r is None:
        r = np.zeros_like(x)
    wx, wy = 1 / sx ** 2, 1 / sy ** 2
    b = np.polyfit(x, y, 1)[0]
    for _ in range(200):
        W = wx * wy / (wx + b * b * wy - 2 * b * r * np.sqrt(wx * wy))
        xb, yb = (W * x).sum() / W.sum(), (W * y).sum() / W.sum()
        U, V = x - xb, y - yb
        beta = W * (U / wy + b * V / wx - (b * U + V) * r / np.sqrt(wx * wy))
        bn = (W * beta * V).sum() / (W * beta * U).sum()
        if abs(bn - b) < 1e-15 * max(1.0, abs(b)):
            b = bn
            break
        b = bn
    a = yb - b * xb
    return a, b


def main(data_dir, out_json):
    C = json.load(open(os.path.join(data_dir, "constants.json")))
    IRR = json.load(open(os.path.join(data_dir, "irradiation.json")))
    mass = C["isotope_mass_u"]
    atm = C["atmospheric_40Ar_36Ar"]
    lam = C["lambda_40K_total_per_yr"]
    L37 = math.log(2) / (C["half_life_37Ar_days"] * 24.0)
    L39 = math.log(2) / (C["half_life_39Ar_years"] * 365.25 * 24.0)
    segs = [(parse_time(s["start"]), parse_time(s["end"]), s["relative_power"]) for s in IRR["irradiation_segments"]]

    log = list(csv.DictReader(open(os.path.join(data_dir, "run_log.csv"))))
    A = []
    for row in log:
        hdr, rows = read_analysis(os.path.join(data_dir, row["file"]))
        ic = intercepts(rows)
        A.append({"kind": row["kind"], "t": parse_time(row["inlet_time"]),
                  "h": float(row["height_mm"]) if row["height_mm"] else None,
                  "ext": row["extraction"],
                  "T": float(row["temperature_C"]) if row["temperature_C"] else None,
                  "v": {m: ic[m][0] for m in ISOS}, "s": {m: ic[m][1] for m in ISOS}})
    tsec = lambda a: (a["t"] - A[0]["t"]).total_seconds()

    # ---------------- blanks
    laser = [a for a in A if a["kind"] == "blank" and a["ext"] == "laser"]
    furn = [a for a in A if a["kind"] == "blank" and a["ext"] == "furnace"]

    def laser_blank(a):
        # mean of line blanks measured within 2 days of the analysis
        near = [b for b in laser if abs(tsec(b) - tsec(a)) < 2 * 86400]
        if not near:   # pipettes in a furnace session: the coldest furnace blank
            near = [b for b in furn if b["T"] == min(f["T"] for f in furn)] if furn else laser
        return {m: float(np.mean([b["v"][m] for b in near])) for m in ISOS}

    Ts = sorted(set(b["T"] for b in furn))
    fmean = {T: {m: float(np.mean([b["v"][m] for b in furn if b["T"] == T])) for m in ISOS} for T in Ts}

    def furnace_blank(T):
        if not OPT["furnace_T"]:
            return {m: float(np.mean([fmean[t][m] for t in Ts])) for m in ISOS}
        out = {}
        for m in ISOS:
            y = np.array([fmean[t][m] for t in Ts])
            if OPT["furnace_loginterp"] and m in ("Ar40", "Ar36", "Ar38") and np.all(y > 0):
                out[m] = float(np.exp(np.interp(T, Ts, np.log(y))))
            else:
                out[m] = float(np.interp(T, Ts, y))
        return out

    for a in A:
        if a["kind"] == "blank":
            continue
        if a["ext"] == "furnace" and not OPT["furnace_bytemp"]:   # blank nearest in time
            nb = min(furn, key=lambda b: abs(tsec(b) - tsec(a)))
            bl = nb["v"]
        else:
            bl = furnace_blank(a["T"]) if a["ext"] == "furnace" else laser_blank(a)
        a["b"] = {m: a["v"][m] - bl[m] for m in ISOS}

    # ---------------- mass bias from the air pipettes (1, 3 and 9 shots).
    # beta drifts in time within a measurement session, jumps between sessions, and depends on the
    # amount of argon in the source: beta = a_session + b_session * t + s * ln(total Ar signal),
    # with s common to the whole sequence, fitted by least squares to all pipettes.
    airs = sorted([a for a in A if a["kind"] == "air"], key=tsec)
    ta = np.array([tsec(a) for a in airs]) / 86400.0
    ba = np.array([math.log(a["b"]["Ar40"] / a["b"]["Ar36"] / atm) / math.log(mass["Ar40"] / mass["Ar36"])
                   for a in airs])
    gas = lambda a: math.log(sum(a["v"][m] for m in ISOS))   # total argon admitted
    la = np.array([gas(a) for a in airs])
    all_t = sorted(tsec(a) / 86400.0 for a in A)
    cuts = [x for x, y in zip(all_t[:-1], all_t[1:]) if y - x > 2.0]
    sess_of = lambda d: sum(d > c for c in cuts)
    sa = np.array([sess_of(d) for d in ta])
    ns = int(sa.max()) + 1
    X = np.zeros((len(airs), 2 * ns + 1))
    for i, (d, k) in enumerate(zip(ta, sa)):
        X[i, 2 * k] = 1.0
        X[i, 2 * k + 1] = d - ta[sa == k].mean()
        X[i, -1] = la[i] if OPT["beta_size"] else 0.0
    coef = np.linalg.lstsq(X, ba, rcond=None)[0]

    def beta_at(a):
        if not OPT["mass_bias"]:
            return 0.0
        if not OPT["bias_interp"]:
            return float(ba.mean())
        d = tsec(a) / 86400.0
        k = sess_of(d)
        return float(coef[2 * k] + coef[2 * k + 1] * (d - ta[sa == k].mean()) + coef[-1] * gas(a))

    for a in A:
        if a["kind"] in ("blank", "air"):
            continue
        be = beta_at(a)
        c = {m: a["b"][m] / (mass[m] / mass["Ar40"]) ** be for m in ISOS}
        f37 = decay_factor(L37, segs, a["t"]) if OPT["decay37"] else 1.0
        f39 = decay_factor(L39, segs, a["t"])
        c["Ar37"] /= f37
        c["Ar39"] /= f39
        a["c"] = c

    # ---------------- interference factors from the salts
    caf2 = [a["c"] for a in A if a["kind"] == "caf2"]
    kgl = [a["c"] for a in A if a["kind"] == "kglass"]
    if OPT["salts"]:
        f36 = float(np.mean([(c["Ar36"] - (c["Ar40"] / atm if OPT["caf2_atm"] else 0.0)) / c["Ar37"] for c in caf2]))
        f39 = float(np.mean([c["Ar39"] / c["Ar37"] for c in caf2]))
        f40k = float(np.mean([(c["Ar40"] - atm * c["Ar36"]) / c["Ar39"] for c in kgl]))
    else:   # textbook values
        f36, f39, f40k = 2.64e-4, 7.04e-4, 7.3e-4
    if not OPT["k40"]:
        f40k = 0.0

    def resolve(c):
        k39 = c["Ar39"] - f39 * c["Ar37"]
        t36 = c["Ar36"] - f36 * c["Ar37"]
        a40 = c["Ar40"] - f40k * k39
        return k39, t36, a40

    # ---------------- J from the monitors
    lt = math.exp(lam * C["monitor_age_Ma"] * 1e6) - 1
    hs, Js = [], []
    for a in A:
        if a["kind"] != "monitor":
            continue
        k39, t36, a40 = resolve(a["c"])
        R = (a40 - atm * t36) / k39
        hs.append(a["h"]); Js.append(lt / R)
    hs, Js = np.array(hs), np.array(Js)
    deg = 2 if OPT["j_quadratic"] else 1
    keep = np.ones(len(Js), bool)
    for _ in range(10):
        p = np.polyfit(hs[keep], Js[keep], deg)
        r = Js - np.polyval(p, hs)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r) < 3.5 * s if OPT["monitor_reject"] else np.ones(len(Js), bool)
        if (new == keep).all():
            break
        keep = new
    unk = [a for a in A if a["kind"] == "unknown"]
    hu = unk[0]["h"]
    J = float(np.polyval(np.polyfit(hs[keep], Js[keep], deg), hu))

    # ---------------- inverse isochron of the step-heating analyses
    x, y, sx, sy = [], [], [], []
    for a in unk:
        k39, t36, a40 = resolve(a["c"])
        s = a["s"]
        x.append(k39 / a40); y.append(t36 / a40)
        sx.append(math.hypot(s["Ar39"], f39 * s["Ar37"]) / a40)
        bl36 = 0.03 * abs(a["v"]["Ar36"] - a["b"]["Ar36"])
        sy.append(math.sqrt(s["Ar36"] ** 2 + (f36 * s["Ar37"]) ** 2 + bl36 ** 2) / a40)
    x, y, sx, sy = map(np.array, (x, y, sx, sy))
    if OPT["isochron"]:
        ai, bi = york(x, sx, y, sy) if OPT["york"] else np.polyfit(x, y, 1)[::-1]
        R = -bi / ai
        trapped = 1.0 / ai
    else:   # weighted mean of atmosphere-corrected step ratios (plateau-style)
        Rs = (1 - atm * y) / x
        w = x * np.array([a["c"]["Ar39"] for a in unk])
        R = float((Rs * w).sum() / w.sum())
        trapped = atm
    age = math.log(1 + J * R) / lam / 1e6
    res = {"J": J, "age_Ma": age, "trapped_40Ar_36Ar": trapped}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
