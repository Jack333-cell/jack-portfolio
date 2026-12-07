#!/usr/bin/env python3
"""Reference analysis for tga-char-lifetime.

usage: analyze.py DATA_DIR OUT_JSON

1. Sample temperature: midpoints of the Curie-alloy steps give the lag of the sample behind the
   thermocouple at three temperatures and five heating rates; lag = a + b x + beta (c + d x), x = (T-300)/300,
   read as a first-order sample response (time constant c + d x, offset -(a + b x)), which is then
   integrated along every measured thermocouple trace, including the approach to the isothermal holds.
2. Mass: the blank run with the same programme is subtracted (buoyancy); the dry mass is the mass after
   the moisture has gone (175-190 degC on ramps, end of the 110 degC hold on the isothermal runs).
3. Kinetics: one global fit of all seven sample runs with a native -> active step followed by competing
   volatile and char-forming steps (first order, Arrhenius, ln k at 573.15 K), ash fixed from lot_info.
   Multistart least squares.
4. Predictions from the fitted model at exactly 250 degC and for an ideal 50 K/min ramp.
"""
import csv
import json
import math
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares

R = 8.314462618
TREF = 573.15


# ----------------------------------------------------------------------------- reading
def read_run(path):
    head, rows = {}, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                head[k.strip()] = v.strip()
            elif line[0].isdigit() or line[0] == "-":
                rows.append([float(x) for x in line.split(",")])
    a = np.array(rows)
    return head, a[:, 0], a[:, 1], a[:, 2]


def parse_program(text):
    segs = []
    for part in text.split(";"):
        part = part.strip()
        m = re.match(r"([\d.]+) to ([\d.]+) degC at ([\d.]+) K/min", part)
        if m:
            segs.append(("ramp", float(m.group(1)), float(m.group(2)), float(m.group(3))))
            continue
        m = re.match(r"([\d.]+) degC ([\d.]+) min", part)
        segs.append(("hold", float(m.group(1)), float(m.group(1)), float(m.group(2))))
    return segs


def load(data_dir):
    runs = []
    with open(os.path.join(data_dir, "runs.csv")) as fh:
        for r in csv.DictReader(fh):
            head, t, T, m = read_run(os.path.join(data_dir, "runs", r["file"]))
            runs.append(dict(file=r["file"], kind=r["kind"], program=r["program"], segs=parse_program(r["program"]),
                             t=t, T=T, m=m, head=head))
    cert = {}
    for line in open(os.path.join(data_dir, "curie_certificate.txt")):
        mm = re.match(r"\s*(alloy \w+)\s*:\s*([\d.]+)", line)
        if mm:
            cert[mm.group(1)] = float(mm.group(2))
    ash = None
    for line in open(os.path.join(data_dir, "lot_info.txt")):
        if line.lower().startswith("ash"):
            ash = float(line.split(":")[-1]) / 100.0
    return runs, cert, ash


# ----------------------------------------------------------------------------- temperature
def curie_midpoints(run, cert):
    """Thermocouple temperature at the midpoint of each alloy's apparent mass step."""
    out = []
    t, T, m = run["t"], run["T"], run["m"]
    beta = [s[3] for s in run["segs"] if s[0] == "ramp"][0]
    ramp = (T > 40) & (T < 648) & (np.gradient(T, t) > 0.5 * beta)
    for name, Tc in cert.items():
        win = ramp & (T > Tc - 25 + 0) & (T < Tc + 30)
        x, y = T[win], m[win]
        if len(x) < 20:
            continue

        def f(p):
            return p[0] + p[1] * (x - Tc) + p[2] / (1 + np.exp(-(x - p[3]) / p[4])) - y
        best = None
        for c0 in np.arange(Tc - 15, Tc + 20, 2.5):
            r = least_squares(f, [y[0], 0.0, y[-1] - y[0], c0, 1.0],
                              bounds=([-np.inf, -np.inf, -np.inf, Tc - 25, 0.05], [np.inf, np.inf, np.inf, Tc + 30, 6]))
            if best is None or r.cost < best.cost:
                best = r
        out.append((Tc, beta, best.x[3]))
    return out


def lag_model(points):
    """lag = Ttc_mid - Tc = a + b x + beta (c + d x); x = (Tc - 300)/300."""
    A = np.array([[1, (Tc - 300) / 300, b, b * (Tc - 300) / 300] for Tc, b, _ in points])
    y = np.array([Tm - Tc for Tc, b, Tm in points])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def sample_temperature(t, Ttc, coef):
    """Integrate dTs/dt = (Ttc - offset(T) - Ts)/tau(T) on a fine grid along the measured trace."""
    a, b, c, d = coef
    tf = np.arange(t[0], t[-1] + 1e-9, 0.01)
    Tf = np.interp(tf, t, Ttc)
    Ts = np.empty_like(Tf)
    x0 = (Tf[0] - 300) / 300
    Ts[0] = Tf[0] - (a + b * x0)
    for j in range(1, len(tf)):
        Tm = 0.5 * (Tf[j] + Tf[j - 1])
        x = (Ts[j - 1] - 300) / 300
        tau = max(c + d * x, 1e-3)
        xt = (Tm - 300) / 300
        target = Tm - (a + b * xt)
        Ts[j] = target + (Ts[j - 1] - target) * math.exp(-(tf[j] - tf[j - 1]) / tau)
    return np.interp(t, tf, Ts)


# ----------------------------------------------------------------------------- mass
def smooth(y, n=15):
    if len(y) < 3 * n:
        return y
    k = np.ones(n) / n
    yp = np.concatenate([np.full(n, y[0]), y, np.full(n, y[-1])])
    return np.convolve(yp, k, mode="same")[n:-n]


def corrected_mass(sample, blank):
    b = np.interp(sample["t"], blank["t"], smooth(blank["m"] - blank["m"][0]))
    return sample["m"] - b


def segment_times(segs):
    out, t0 = [], 0.0
    for k, a, b, r in segs:
        dur = r if k == "hold" else (b - a) / r
        out.append((k, a, b, r, t0, t0 + dur))
        t0 += dur
    return out


# ----------------------------------------------------------------------------- kinetics
def unpack(p):
    return dict(lnki=p[0], Ei=p[1], lnkv=p[2], Ev=p[3], lnkc=p[4], Ec=p[5], nu=p[6])


def organic(P, t, TsC):
    TK = TsC + 273.15
    inv = 1.0 / TK - 1.0 / TREF
    ki = np.exp(P["lnki"] - P["Ei"] * 1e3 / R * inv)
    kv = np.exp(P["lnkv"] - P["Ev"] * 1e3 / R * inv)
    kc = np.exp(P["lnkc"] - P["Ec"] * 1e3 / R * inv)
    S, A, C = 1.0, 0.0, 0.0
    out = np.empty(len(t))
    out[0] = 1.0
    nu = P["nu"]
    for j in range(1, len(t)):
        dt = t[j] - t[j - 1]
        a = 0.5 * (ki[j] + ki[j - 1])
        b = 0.5 * (kv[j] + kv[j - 1] + kc[j] + kc[j - 1])
        c = 0.5 * (kc[j] + kc[j - 1])
        ea, eb = math.exp(-a * dt), math.exp(-b * dt)
        ia = (1 - ea) / a if a * dt > 1e-12 else dt
        ib = (1 - eb) / b if b * dt > 1e-12 else dt
        if abs(b - a) > 1e-9 * b:
            g = a / (b - a)
            A1 = A * eb + S * g * (ea - eb)
            C += c * (A * ib + S * g * (ia - ib))
        else:
            A1 = A * eb + S * a * dt * eb
            C += c * (A * ib + S * a * dt * ib * 0.5)
        S *= ea
        A = A1
        out[j] = S + A + nu * C
    return out


def fit_grid(t, Ts, y, start, max_step_K=0.5, max_step_min=1.0, nobs=300):
    """Model grid from the start point: steps of at most 0.5 K or 1 min; data indices on it."""
    t, Ts, y = t[start:], Ts[start:], y[start:]
    grid = [0]
    for j in range(1, len(t)):
        if abs(Ts[j] - Ts[grid[-1]]) >= max_step_K or t[j] - t[grid[-1]] >= max_step_min:
            grid.append(j)
    if grid[-1] != len(t) - 1:
        grid.append(len(t) - 1)
    grid = np.array(grid)
    # 300 observation points per run, evenly spread in time over the grid
    obs = np.unique(np.linspace(0, len(grid) - 1, nobs).round().astype(int))
    return t[grid], Ts[grid], y[grid], obs


def predictions(P, ash):
    dt = 0.5
    t = np.arange(0, 24 * 60 * 60 + dt, dt)
    o = organic(P, t, np.full(len(t), 250.0))
    m = 100 * (ash + (1 - ash) * o)
    j = np.nonzero(m <= 95.0)[0]
    t95 = (t[j[0] - 1] + (m[j[0] - 1] - 95) / (m[j[0] - 1] - m[j[0]]) * dt) / 60 if len(j) else float(t[-1] / 60)
    i24 = int(round(24 * 60 / dt))
    TK = 523.15
    inv = 1 / TK - 1 / TREF
    kv = math.exp(P["lnkv"] - P["Ev"] * 1e3 / R * inv)
    kc = math.exp(P["lnkc"] - P["Ec"] * 1e3 / R * inv)
    lim = 100 * (ash + (1 - ash) * P["nu"] * kc / (kc + kv))
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.002)
    o2 = organic(P, t2, 30 + 50 * t2)
    return {"t95_250C_h": float(t95), "mass_24h_250C_percent": float(m[i24]),
            "residue_limit_250C_percent": float(lim), "residue_50Kmin_percent": float(100 * (ash + (1 - ash) * o2[-1]))}


def main(data_dir, out_json):
    runs, cert, ash = load(data_dir)
    pts = []
    for r in runs:
        if r["kind"] == "curie":
            pts += curie_midpoints(r, cert)
    coef = lag_model(pts)
    blanks = {r["program"]: r for r in runs if r["kind"] == "blank"}
    series = []
    for r in runs:
        if r["kind"] != "sample":
            continue
        mc = corrected_mass(r, blanks[r["program"]])
        Ts = sample_temperature(r["t"], r["T"], coef)
        st = segment_times(r["segs"])
        ramps = [s for s in st if s[0] == "ramp"]
        if len(ramps) == 1:                                       # ramp to 600
            dry = (Ts > 175) & (Ts < 190)
            start = int(np.nonzero(Ts > 190)[0][0])
        else:                                                     # drying hold at 110 then isothermal
            hold = [s for s in st if s[0] == "hold" and abs(s[1] - 110) < 1][0]
            dry = (r["t"] > hold[5] - 5) & (r["t"] <= hold[5])
            start = int(np.nonzero(r["t"] > hold[5])[0][0])
        mdry = float(np.mean(mc[dry]))
        y = mc / mdry
        series.append(fit_grid(r["t"], Ts, y, start))

    def resid(p):
        P = unpack(p)
        out = []
        for t, Ts, y, obs in series:
            yy = ash + (1 - ash) * organic(P, t, Ts)
            out.append((yy - y)[obs])
        return np.concatenate(out)

    lo = [-12, 60, -12, 60, -12, 40, 0.0]
    hi = [4, 400, 4, 400, 4, 400, 1.0]
    starts = [[-2.0, 230, -4.0, 200, -4.8, 150, 0.35], [-1.0, 180, -4.0, 180, -5.0, 120, 0.3],
              [-3.0, 280, -4.2, 220, -4.5, 170, 0.45], [-2.5, 200, -3.8, 230, -5.5, 140, 0.25],
              [-1.5, 260, -4.5, 190, -4.2, 180, 0.4], [-4.0, 300, -3.6, 200, -5.0, 100, 0.5]]
    best = None
    for s in starts:
        try:
            r = least_squares(resid, s, bounds=(lo, hi), x_scale=[1, 20, 1, 20, 1, 20, 0.1], max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    P = unpack(best.x)
    pred = predictions(P, ash)
    with open(out_json, "w") as fh:
        json.dump(pred, fh, indent=2)
    if os.environ.get("TGA_DEBUG"):
        print(json.dumps({"lag": list(coef), "params": P, "rms": float(np.sqrt(2 * best.cost / len(best.fun))), **pred}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
