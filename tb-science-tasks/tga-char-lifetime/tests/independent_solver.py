#!/usr/bin/env python3
"""Structurally independent solver (fairness check; not run by the verifier).
usage: independent_solver.py DATA_DIR OUT_JSON

Differences from the reference solution:
- own reader (pandas);
- Curie midpoints from the extremum of the smoothed derivative dm/dT (Gaussian fit of the derivative
  peak), not from a logistic step fit;
- lag per alloy as a straight line in heating rate, the two coefficients interpolated piecewise-linearly
  in temperature between the alloys; the sample temperature is the thermocouple temperature minus that
  lag evaluated at the locally measured heating rate (smoothed dT/dt), with no lag dynamics;
- blank as a fitted function of temperature and time (buoyancy form plus linear drift), not a smoothed
  time trace;
- dry mass from a local straight-line fit at 185-200 degC (ramps) or the median of the last 10 min of the
  110 degC hold;
- the same reaction scheme integrated with the A-stable implicit trapezoidal rule on a common
  temperature/time grid, all runs at once; Arrhenius parameters as ln A at 550 K and E; residuals on
  uniform 2 K (ramps) and 2 min (isothermal) grids; starts from a coarse scan of the three activation
  energies.
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

RG = 8.314462618
T0K = 550.0


def read(path):
    meta = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            k, _, v = line[1:].partition(":")
            meta[k.strip()] = v.strip()
    df = pd.read_csv(path, comment="#")
    return meta, df["time_min"].to_numpy(), df["temperature_C"].to_numpy(), df["mass_mg"].to_numpy()


def segments(prog):
    segs, t0 = [], 0.0
    for part in prog.split(";"):
        part = part.strip()
        m = re.match(r"([\d.]+) to ([\d.]+) degC at ([\d.]+) K/min", part)
        if m:
            a, b, r = map(float, m.groups())
            segs.append(("ramp", a, b, r, t0, t0 + (b - a) / r))
            t0 += (b - a) / r
        else:
            m = re.match(r"([\d.]+) degC ([\d.]+) min", part)
            a, d = map(float, m.groups())
            segs.append(("hold", a, a, 0.0, t0, t0 + d))
            t0 += d
    return segs


def savgol_deriv(x, y, half):
    """Local quadratic least-squares derivative dy/dx."""
    d = np.full(len(y), np.nan)
    for i in range(half, len(y) - half):
        xs = x[i - half:i + half + 1] - x[i]
        c = np.polyfit(xs, y[i - half:i + half + 1], 2)
        d[i] = c[1]
    return d


def curie_points(path, cert, beta):
    _, t, T, m = read(path)
    sel = (T > 40) & (T < 648)
    t, T, m = t[sel], T[sel], m[sel]
    pts = []
    for Tc in cert:
        w = (T > Tc - 25) & (T < Tc + 30)
        x, y = T[w], m[w]
        half = max(3, int(round(1.2 / np.median(np.diff(x)))))
        d = savgol_deriv(x, y, half)
        ok = np.isfinite(d)
        x2, d2 = x[ok], d[ok]
        base = np.median(d2)
        k = int(np.argmax(np.abs(d2 - base)))
        s = np.sign(d2[k] - base)
        g = lambda p: p[0] + p[1] * np.exp(-0.5 * ((x2 - p[2]) / p[3]) ** 2) - d2
        r = least_squares(g, [base, d2[k] - base, x2[k], 1.0], bounds=([-np.inf, -np.inf, x2[k] - 5, 0.2],
                                                                        [np.inf, np.inf, x2[k] + 5, 5]))
        pts.append((Tc, beta, r.x[2]))
    return pts


def lag_function(pts):
    alloys = sorted(set(p[0] for p in pts))
    P, Q = [], []
    for Tc in alloys:
        b = np.array([p[1] for p in pts if p[0] == Tc])
        L = np.array([p[2] - Tc for p in pts if p[0] == Tc])
        q, p_ = np.polyfit(b, L, 1)
        P.append(p_)
        Q.append(q)
    alloys, P, Q = np.array(alloys), np.array(P), np.array(Q)

    def lag(T, rate):
        # linear extrapolation outside the alloy range
        p = np.interp(T, alloys, P, left=np.nan, right=np.nan)
        q = np.interp(T, alloys, Q, left=np.nan, right=np.nan)
        lo, hi = T < alloys[0], T > alloys[-1]
        sp = (P[1] - P[0]) / (alloys[1] - alloys[0]); sq = (Q[1] - Q[0]) / (alloys[1] - alloys[0])
        p = np.where(lo, P[0] + sp * (T - alloys[0]), p); q = np.where(lo, Q[0] + sq * (T - alloys[0]), q)
        sp = (P[-1] - P[-2]) / (alloys[-1] - alloys[-2]); sq = (Q[-1] - Q[-2]) / (alloys[-1] - alloys[-2])
        p = np.where(hi, P[-1] + sp * (T - alloys[-1]), p); q = np.where(hi, Q[-1] + sq * (T - alloys[-1]), q)
        return p + q * rate
    return lag


def local_rate(t, T, win=1.0):
    """Smoothed dT/dt: least-squares slope over a window of +-win/2 ... with min 5 points."""
    n = len(t)
    out = np.empty(n)
    cs_t, cs_T = np.concatenate([[0], np.cumsum(t)]), np.concatenate([[0], np.cumsum(T)])
    cs_tt, cs_tT = np.concatenate([[0], np.cumsum(t * t)]), np.concatenate([[0], np.cumsum(t * T)])
    lo = np.searchsorted(t, t - win / 2)
    hi = np.searchsorted(t, t + win / 2, side="right")
    lo = np.minimum(lo, np.maximum(hi - 5, 0))
    hi = np.maximum(hi, np.minimum(lo + 5, n))
    k = hi - lo
    st, sT = cs_t[hi] - cs_t[lo], cs_T[hi] - cs_T[lo]
    stt, stT = cs_tt[hi] - cs_tt[lo], cs_tT[hi] - cs_tT[lo]
    den = k * stt - st * st
    out = np.where(den > 0, (k * stT - st * sT) / np.where(den > 0, den, 1), 0.0)
    return out


def blank_model(t, T, m):
    X = np.column_stack([np.ones_like(t), 1 - 303.15 / (T + 273.15), t])
    c, *_ = np.linalg.lstsq(X, m, rcond=None)
    return lambda tt, TT: c[0] + c[1] * (1 - 303.15 / (TT + 273.15)) + c[2] * tt


# ----------------------------------------------------------------------------- model
def rate_consts(p, TK):
    inv = 1 / TK - 1 / T0K
    ki = np.exp(p[0] - p[1] * 1e3 / RG * inv)
    kv = np.exp(p[2] - p[3] * 1e3 / RG * inv)
    kc = np.exp(p[4] - p[5] * 1e3 / RG * inv)
    return ki, kv, kc


def integrate(p, tg, Tg):
    """All runs at once: tg, Tg arrays (runs x steps); implicit trapezoidal rule; returns S + A + nu C."""
    ki, kv, kc = rate_consts(p, Tg + 273.15)
    nr, ns = tg.shape
    S, A, C = np.ones(nr), np.zeros(nr), np.zeros(nr)
    out = np.empty((nr, ns))
    out[:, 0] = 1.0
    nu = p[6]
    for j in range(1, ns):
        h = tg[:, j] - tg[:, j - 1]
        a0, a1 = ki[:, j - 1], ki[:, j]
        b0, b1 = kv[:, j - 1] + kc[:, j - 1], kv[:, j] + kc[:, j]
        c0, c1 = kc[:, j - 1], kc[:, j]
        S1 = S * (1 - 0.5 * h * a0) / (1 + 0.5 * h * a1)
        A1 = (A * (1 - 0.5 * h * b0) + 0.5 * h * (a0 * S + a1 * S1)) / (1 + 0.5 * h * b1)
        C = C + 0.5 * h * (c0 * A + c1 * A1)
        S, A = S1, A1
        out[:, j] = S + A + nu * C
    return out


def fine_grid(t, Ts, dT=0.25, dtmax=0.5):
    """Grid of the measured times refined so that steps are below dT kelvin and dtmax minutes."""
    keep = [0]
    for j in range(1, len(t)):
        if abs(Ts[j] - Ts[keep[-1]]) >= 1.0 or t[j] - t[keep[-1]] >= 2.0:
            keep.append(j)
    if keep[-1] != len(t) - 1:
        keep.append(len(t) - 1)
    t, Ts = t[keep], Ts[keep]
    tt = [t[0]]
    for j in range(1, len(t)):
        n = int(max(1, np.ceil(max(abs(Ts[j] - Ts[j - 1]) / dT, (t[j] - t[j - 1]) / dtmax))))
        tt.extend(list(np.linspace(t[j - 1], t[j], n + 1)[1:]))
    tt = np.array(tt)
    return tt, np.interp(tt, t, Ts)


def main(data_dir, out_json):
    idx = pd.read_csv(f"{data_dir}/runs.csv")
    cert = [float(x) for x in re.findall(r":\s*([\d.]+)\s*$", open(f"{data_dir}/curie_certificate.txt").read(), re.M)]
    ash = float(re.search(r"Ash[^:]*:\s*([\d.]+)", open(f"{data_dir}/lot_info.txt").read()).group(1)) / 100
    pts = []
    for _, r in idx[idx.kind == "curie"].iterrows():
        beta = [s[3] for s in segments(r.program) if s[0] == "ramp"][0]
        pts += curie_points(f"{data_dir}/runs/{r.file}", cert, beta)
    lag = lag_function(pts)
    blanks = {r.program: read(f"{data_dir}/runs/{r.file}") for _, r in idx[idx.kind == "blank"].iterrows()}
    runs = []
    for _, r in idx[idx.kind == "sample"].iterrows():
        _, t, T, m = read(f"{data_dir}/runs/{r.file}")
        _, bt, bT, bm = blanks[r.program]
        mc = m - (blank_model(bt, bT, bm - bm[0])(t, T))
        Ts = T - lag(T, local_rate(t, T))
        segs = segments(r.program)
        iso = sum(s[0] == "ramp" for s in segs) > 1
        if not iso:
            w = (Ts > 185) & (Ts < 200)
            c = np.polyfit(Ts[w], mc[w], 1)
            mdry = np.polyval(c, 200.0)
            k0 = int(np.nonzero(Ts >= 200)[0][0])
            y = mc / mdry
            obs_T = np.arange(205, 640, 2.0)
            obs_t = np.interp(obs_T, Ts[k0:], t[k0:])
        else:
            hold = [s for s in segs if s[0] == "hold" and abs(s[1] - 110) < 1][0]
            w = (t > hold[5] - 10) & (t <= hold[5])
            mdry = np.median(mc[w])
            k0 = int(np.nonzero(t > hold[5])[0][0])
            y = mc / mdry
            obs_t = np.arange(t[k0] + 1, t[-1], 2.0)
        tt, TT = fine_grid(t[k0:], Ts[k0:])
        runs.append(dict(tt=tt, TT=TT, obs_t=obs_t, obs_y=np.interp(obs_t, t, y)))
    ns = max(len(r["tt"]) for r in runs)
    tg = np.array([np.concatenate([r["tt"], r["tt"][-1] + np.arange(1, ns - len(r["tt"]) + 1)]) for r in runs])
    Tg = np.array([np.concatenate([r["TT"], np.full(ns - len(r["TT"]), r["TT"][-1])]) for r in runs])
    for k, r in enumerate(runs):
        r["oi"] = np.searchsorted(tg[k], r["obs_t"])
        r["w"] = 1 / np.sqrt(len(r["obs_t"]))

    def resid(p):
        o = integrate(p, tg, Tg)
        res = []
        for k, r in enumerate(runs):
            j = r["oi"]
            # linear interpolation between grid points
            t0, t1 = tg[k, j - 1], tg[k, j]
            f = (r["obs_t"] - t0) / (t1 - t0)
            v = o[k, j - 1] * (1 - f) + o[k, j] * f
            res.append(r["w"] * (ash + (1 - ash) * v - r["obs_y"]))
        return np.concatenate(res)

    # coarse scan of the activation energies at fixed rate constants at 550 K
    best = None
    for Ei in (200, 240, 280):
        for Ev in (170, 200, 230):
            for Ec in (110, 150, 190):
                p0 = np.array([-4.5, Ei, -5.5, Ev, -6.0, Ec, 0.35])
                c = float(np.sum(resid(p0) ** 2))
                if best is None or c < best[0]:
                    best = (c, p0)
    starts = [best[1], np.array([-4.0, 250, -5.6, 205, -6.4, 155, 0.35]), np.array([-5.0, 220, -5.2, 190, -6.0, 140, 0.3])]
    fit = None
    for s in starts:
        r = least_squares(resid, s, bounds=([-20, 50, -20, 50, -20, 30, 0], [5, 400, 5, 400, 5, 400, 1]),
                          x_scale=[1, 20, 1, 20, 1, 20, 0.1], max_nfev=300)
        if fit is None or r.cost < fit.cost:
            fit = r
    p = fit.x

    # predictions
    t = np.arange(0, 24 * 60 * 60 + 0.25, 0.25)
    o = integrate(p, t[None, :], np.full((1, len(t)), 250.0))[0]
    m = 100 * (ash + (1 - ash) * o)
    j = int(np.nonzero(m <= 95)[0][0])
    t95 = (t[j - 1] + (m[j - 1] - 95) / (m[j - 1] - m[j]) * 0.25) / 60
    m24 = float(np.interp(24 * 60, t, m))
    _, kv, kc = rate_consts(p, np.array([523.15]))
    lim = 100 * (ash + (1 - ash) * p[6] * kc[0] / (kc[0] + kv[0]))
    T2 = np.arange(30, 600 + 1e-9, 0.1)
    o2 = integrate(p, (T2 - 30)[None, :] / 50, T2[None, :])[0]
    res = {"t95_250C_h": float(t95), "mass_24h_250C_percent": m24, "residue_limit_250C_percent": float(lim),
           "residue_50Kmin_percent": float(100 * (ash + (1 - ash) * o2[-1]))}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
