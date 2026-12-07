#!/usr/bin/env python3
"""Negative and positive controls for tga-char-lifetime (not run by the verifier).

usage: controls.py VARIANT DATA_DIR OUT_JSON

Each variant changes one or more steps of the reference analysis (solution/analyze.py):
  reference      the reference analysis itself
  static_lag     sample temperature = thermocouple - lag(nominal heating rate of the segment), no dynamics
  no_lag         sample temperature = thermocouple temperature
  no_blank       buoyancy not subtracted
  iso_t0         isothermal runs taken as starting at the hold temperature at the start of the hold,
                 with unreacted material (heat-up ignored)
  no_init        competing volatile and char steps acting directly on the native material
  branch_native  S -> gas and S -> active (no mass change) compete; active -> char + gas
  lossy_inter    S -> intermediate + gas; the intermediate gives gas or char + gas
  char_native    S -> active (no mass change) competes with S -> char + gas; active -> gas
                 (three other three-step first-order networks allowed by the instruction)
  parallel       three independent first-order pseudo-components and a constant residue
  sb_single      one reaction, Sestak-Berggren f(a) = a^m (1-a)^n (autocatalytic), residue fixed per
                 run's own end value; residue at 250 degC from the slowest ramp
  friedman       ICTAC isoconversional (Friedman) on the ramps, conversion normalised by each run's own
                 final mass, predictions with the slowest ramp's residue
  cs_auto        competing volatile/char steps with a shared autocatalytic (Prout-Tompkins type) factor
                 instead of the native -> active step
  fine_steps     reference with integration steps halved (0.25 K / 0.5 min)    [numerical convergence]
  obs150, obs600 reference with 150 or 600 fitted points per run instead of 300  [weighting choice]
  dry_alt        dry mass at 160-180 degC / last 15 min of the 110 degC hold     [defensible alternative]
  raw_blank      blank subtracted point by point without smoothing              [defensible alternative]
  ramps_only     reference model, isothermal runs not used
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "solution"))
import analyze as A  # noqa: E402

LAST = {}
R = A.R
TREF = A.TREF


def reduce_runs(data_dir, lag="dynamic", blank=True, iso_t0=False, use_iso=True, grid_kw=None, dry_alt=False,
                raw_blank=False):
    runs, cert, ash = A.load(data_dir)
    pts = []
    for r in runs:
        if r["kind"] == "curie":
            pts += A.curie_midpoints(r, cert)
    coef = A.lag_model(pts)
    blanks = {r["program"]: r for r in runs if r["kind"] == "blank"}
    out = []
    for r in runs:
        if r["kind"] != "sample":
            continue
        st = A.segment_times(r["segs"])
        ramps = [s for s in st if s[0] == "ramp"]
        iso = len(ramps) > 1
        if iso and not use_iso:
            continue
        if not blank:
            mc = r["m"].copy()
        elif raw_blank:
            bl = blanks[r["program"]]
            mc = r["m"] - np.interp(r["t"], bl["t"], bl["m"] - bl["m"][0])
        else:
            mc = A.corrected_mass(r, blanks[r["program"]])
        t, T = r["t"], r["T"]
        if lag == "dynamic":
            Ts = A.sample_temperature(t, T, coef)
        elif lag == "none":
            Ts = T.copy()
        else:                                             # static: nominal rate of the current segment
            beta = np.zeros_like(t)
            for k, a, b, rr, t0, t1 in st:
                if k == "ramp":
                    beta[(t >= t0) & (t < t1)] = rr
            x = (T - 300) / 300
            Ts = T - (coef[0] + coef[1] * x + beta * (coef[2] + coef[3] * x))
        if not iso:
            dry = ((Ts > 160) & (Ts < 180)) if dry_alt else ((Ts > 175) & (Ts < 190))
            start = int(np.nonzero(Ts > 190)[0][0])
        else:
            hold = [s for s in st if s[0] == "hold" and abs(s[1] - 110) < 1][0]
            dry = (t > hold[5] - (15 if dry_alt else 5)) & (t <= hold[5])
            start = int(np.nonzero(t > hold[5])[0][0])
            if iso_t0:
                last = st[-1]
                start = int(np.nonzero(t >= last[4])[0][0])
                Ts = np.where(t >= last[4], last[1], Ts)
        y = mc / np.mean(mc[dry])
        out.append(dict(file=r["file"], iso=iso, beta=ramps[0][3] if not iso else None, t=t, Ts=Ts, y=y,
                        grid=A.fit_grid(t, Ts, y, start, **(grid_kw or {}))))
    return out, ash


def fit(series, ash, model_fn, p0s, lo, hi, scale):
    def resid(p):
        res = []
        for s in series:
            t, Ts, y, obs = s["grid"]
            res.append((model_fn(p, t, Ts) - y)[obs])
        return np.concatenate(res)
    best = None
    for p0 in p0s:
        try:
            r = least_squares(resid, p0, bounds=(lo, hi), x_scale=scale, max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    LAST["rms"] = float(np.sqrt(2 * best.cost / len(best.fun)))
    return best.x


def iso_curve(fun, T=250.0, hours=60, dt=0.5):
    t = np.arange(0, hours * 60 + dt, dt)
    return t, fun(t, np.full(len(t), T))


def preds_from_curve(t, m, lim, res50):
    j = np.nonzero(m <= 95.0)[0]
    t95 = (t[j[0] - 1] + (m[j[0] - 1] - 95) / (m[j[0] - 1] - m[j[0]]) * (t[1] - t[0])) / 60 if len(j) else t[-1] / 60
    i24 = int(round(24 * 60 / (t[1] - t[0])))
    return {"t95_250C_h": float(t95), "mass_24h_250C_percent": float(m[i24]),
            "residue_limit_250C_percent": float(lim), "residue_50Kmin_percent": float(res50)}


# ----------------------------------------------------------------------------- model families
def ref_family(series, ash):
    lo = [-12, 60, -12, 60, -12, 40, 0.0]
    hi = [4, 400, 4, 400, 4, 400, 1.0]
    p0s = [[-2.0, 230, -4.0, 200, -4.8, 150, 0.35], [-1.0, 180, -4.0, 180, -5.0, 120, 0.3],
           [-3.0, 280, -4.2, 220, -4.5, 170, 0.45], [-2.5, 200, -3.8, 230, -5.5, 140, 0.25],
           [-1.5, 260, -4.5, 190, -4.2, 180, 0.4], [-4.0, 300, -3.6, 200, -5.0, 100, 0.5]]
    p = fit(series, ash, lambda p, t, Ts: ash + (1 - ash) * A.organic(A.unpack(p), t, Ts), p0s, lo, hi,
            [1, 20, 1, 20, 1, 20, 0.1])
    return A.predictions(A.unpack(p), ash)


def cs_organic(p, t, TsC):
    """Competing steps on the native material: S' = -(kv + kc) S, char C' = kc S."""
    TK = TsC + 273.15
    inv = 1 / TK - 1 / TREF
    kv = np.exp(p[0] - p[1] * 1e3 / R * inv)
    kc = np.exp(p[2] - p[3] * 1e3 / R * inv)
    b = 0.5 * (kv[1:] + kv[:-1] + kc[1:] + kc[:-1])
    c = 0.5 * (kc[1:] + kc[:-1])
    dt = np.diff(t)
    I = np.concatenate([[0.0], np.cumsum(b * dt)])
    S = np.exp(-I)
    frac = np.where(b > 0, c / b, 0.0)
    C = np.concatenate([[0.0], np.cumsum(frac * (S[:-1] - S[1:]))])
    return S + p[4] * C


def cs_family(series, ash):
    p0s = [[-4.0, 200, -4.8, 150, 0.35], [-3.5, 180, -5.0, 120, 0.3], [-4.2, 230, -4.5, 170, 0.45],
           [-3.0, 160, -5.5, 140, 0.25]]
    p = fit(series, ash, lambda p, t, Ts: ash + (1 - ash) * cs_organic(p, t, Ts), p0s,
            [-12, 40, -12, 20, 0], [4, 400, 4, 400, 1], [1, 20, 1, 20, 0.1])
    fun = lambda t, Ts: 100 * (ash + (1 - ash) * cs_organic(p, t, Ts))
    t, m = iso_curve(fun)
    inv = 1 / 523.15 - 1 / TREF
    kv, kc = math.exp(p[0] - p[1] * 1e3 / R * inv), math.exp(p[2] - p[3] * 1e3 / R * inv)
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.002)
    return preds_from_curve(t, m, 100 * (ash + (1 - ash) * p[4] * kc / (kc + kv)), fun(t2, 30 + 50 * t2)[-1])


def csa_organic(p, t, TsC):
    """Competing volatile/char steps with a shared autocatalytic factor: rate_i = k_i S (1 - S + z)."""
    TK = TsC + 273.15
    inv = 1 / TK - 1 / TREF
    kv = np.exp(p[0] - p[1] * 1e3 / R * inv)
    kc = np.exp(p[2] - p[3] * 1e3 / R * inv)
    z = math.exp(p[5])
    S, C = 1.0, 0.0
    out = np.empty(len(t))
    out[0] = 1.0
    for j in range(1, len(t)):
        dt = t[j] - t[j - 1]
        b = 0.5 * (kv[j] + kv[j - 1] + kc[j] + kc[j - 1])
        c = 0.5 * (kc[j] + kc[j - 1])
        # logistic-type update for S' = -b S (1 - S + z), exact for constant b
        q = 1 + z
        e = math.exp(-b * q * dt)
        S1 = q * S * e / (q - S + S * e)
        C += (c / b) * (S - S1) if b > 0 else 0.0
        S = S1
        out[j] = S + p[4] * C
    return out


def csa_family(series, ash):
    p0s = [[-4.0, 200, -4.8, 150, 0.35, -3.0], [-3.5, 180, -5.0, 120, 0.3, -1.0], [-4.2, 230, -4.5, 170, 0.45, -5.0]]
    fn = lambda p, t, Ts: ash + (1 - ash) * csa_organic(p, t, Ts)
    p = fit(series, ash, fn, p0s, [-12, 40, -12, 20, 0, -12], [4, 400, 4, 400, 1, 3], [1, 20, 1, 20, 0.1, 1])
    fun = lambda t, Ts: 100 * fn(p, t, Ts)
    t, m = iso_curve(fun)
    inv = 1 / 523.15 - 1 / TREF
    kv, kc = math.exp(p[0] - p[1] * 1e3 / R * inv), math.exp(p[2] - p[3] * 1e3 / R * inv)
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.002)
    return preds_from_curve(t, m, 100 * (ash + (1 - ash) * p[4] * kc / (kc + kv)), fun(t2, 30 + 50 * t2)[-1])


def par_organic(p, t, TsC):
    TK = TsC + 273.15
    inv = 1 / TK - 1 / TREF
    w = p[6:9]
    out = np.full(len(t), 1.0 - w.sum())
    dt = np.diff(t)
    for i in range(3):
        k = np.exp(p[2 * i] - p[2 * i + 1] * 1e3 / R * inv)
        I = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * dt)])
        out = out + w[i] * np.exp(-I)
    return out


def par_family(series, ash):
    p0s = [np.array([-2.0, 150, -3.5, 200, -6.0, 120, 0.2, 0.6, 0.12]),
           np.array([-1.0, 180, -3.0, 230, -5.0, 100, 0.3, 0.5, 0.1])]
    fn = lambda p, t, Ts: ash + (1 - ash) * par_organic(np.asarray(p), t, Ts)
    p = fit(series, ash, fn, p0s, [-15, 30] * 3 + [0, 0, 0], [5, 400] * 3 + [1, 1, 1], [1, 20] * 3 + [0.1] * 3)
    fun = lambda t, Ts: 100 * fn(p, t, Ts)
    t, m = iso_curve(fun)
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.002)
    return preds_from_curve(t, m, 100 * (ash + (1 - ash) * (1 - sum(p[6:9]))), fun(t2, 30 + 50 * t2)[-1])


def friedman(series, ash):
    ramps = [s for s in series if not s["iso"]]
    alphas = np.linspace(0.05, 0.95, 37)
    rows = []
    ends = {}
    for s in ramps:
        t, Ts, y = s["t"], s["Ts"], s["y"]
        m = Ts > 190
        t, Ts, y = t[m], Ts[m], A.smooth(y[m], 9)
        yend = float(np.mean(y[-30:]))
        ends[s["beta"]] = yend
        a = (1 - y) / (1 - yend)
        da = np.gradient(a, t)
        rows.append([(np.interp(al, a, Ts), np.interp(al, a, da)) for al in alphas])
    rows = np.array(rows)                                  # runs x alphas x (T, rate)
    Ea, lnAf = [], []
    for j in range(len(alphas)):
        x = 1 / (rows[:, j, 0] + 273.15)
        yv = np.log(np.maximum(rows[:, j, 1], 1e-12))
        sl, ic = np.polyfit(x, yv, 1)
        Ea.append(-sl * R)
        lnAf.append(ic)
    Ea, lnAf = np.array(Ea), np.array(lnAf)
    yres = ends[min(ends)]                                # slowest ramp
    def mass_iso(T):
        rate = np.exp(lnAf - Ea / (R * (T + 273.15)))       # da/dt at each alpha
        tt = np.concatenate([[0.0], np.cumsum(np.diff(alphas) / (0.5 * (rate[1:] + rate[:-1])))])
        tt += alphas[0] / rate[0]
        return tt, alphas
    tt, al = mass_iso(250.0)
    t = np.arange(0, 60 * 60 + 0.5, 0.5)
    a_t = np.interp(t, tt, al, left=0.0, right=1.0)
    m = 100 * (1 - a_t * (1 - yres))
    return preds_from_curve(t, m, 100 * yres, 100 * ends[max(ends)])


def sb_family(series, ash):
    """Single autocatalytic reaction with the residue taken as constant (that of the slowest ramp)."""
    ramps = [s for s in series if not s["iso"]]
    yres = max(float(np.mean(s["y"][-30:])) for s in ramps if s["beta"] == min(x["beta"] for x in ramps))

    def org(p, t, TsC):
        TK = TsC + 273.15
        k = np.exp(p[0] - p[1] * 1e3 / R * (1 / TK - 1 / TREF))
        a = np.empty(len(t))
        a[0] = 1e-4
        for j in range(1, len(t)):
            kk = 0.5 * (k[j] + k[j - 1])
            aa = a[j - 1]
            f = (aa ** p[2]) * ((1 - aa) ** p[3])
            a[j] = min(aa + kk * f * (t[j] - t[j - 1]), 1 - 1e-12)
        return 1 - a * (1 - yres)
    p = fit(series, ash, org, [[-3.0, 200, 0.3, 1.0], [-2.5, 180, 0.5, 1.2]], [-15, 40, 0, 0.3], [5, 400, 1.5, 3],
            [1, 20, 0.1, 0.1])
    fun = lambda t, Ts: 100 * org(p, t, Ts)
    t, m = iso_curve(fun, dt=1.0)
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.005)
    return preds_from_curve(t, m, 100 * yres, fun(t2, 30 + 50 * t2)[-1])


# ----------------------------------------------------------------------------- other first-order networks
def _arr(lnk, E, TK):
    return np.exp(lnk - E * 1e3 / R * (1 / TK - 1 / TREF))


def net_mass(kind, p, t, TsC):
    """Mass fraction (organic basis) for three-step first-order networks other than the reference one.
    branch_native : S -> gas (k1); S -> A, no mass change (k2); A -> nu char + gas (k3)
    lossy_inter   : S -> nu1 I + gas (k1); I -> gas (k2); I -> nu2 char + gas (k3)
    char_native   : S -> A, no mass change (k1); A -> gas (k2); S -> nu char + gas (k3)
    Integrated with the implicit trapezoidal rule."""
    TK = TsC + 273.15
    k1, k2, k3 = _arr(p[0], p[1], TK), _arr(p[2], p[3], TK), _arr(p[4], p[5], TK)
    n = len(t)
    M = np.zeros((n, 3, 3))
    if kind == "branch_native":
        M[:, 0, 0] = -(k1 + k2); M[:, 1, 0] = k2; M[:, 1, 1] = -k3; M[:, 2, 1] = k3
        w = np.array([1.0, 1.0, p[6]])
    elif kind == "lossy_inter":
        M[:, 0, 0] = -k1; M[:, 1, 0] = k1; M[:, 1, 1] = -(k2 + k3); M[:, 2, 1] = k3
        w = np.array([1.0, p[6], p[6] * p[7]])
    else:
        M[:, 0, 0] = -(k1 + k3); M[:, 1, 0] = k1; M[:, 1, 1] = -k2; M[:, 2, 0] = k3
        w = np.array([1.0, 1.0, p[6]])
    x = np.array([1.0, 0.0, 0.0])
    out = np.empty(n)
    out[0] = 1.0
    I3 = np.eye(3)
    for j in range(1, n):
        h = t[j] - t[j - 1]
        x = np.linalg.solve(I3 - 0.5 * h * M[j], (I3 + 0.5 * h * M[j - 1]) @ x)
        out[j] = w @ x
    return out


def net_family(series, ash, kind):
    nparam = 8 if kind == "lossy_inter" else 7
    rng = np.random.default_rng(7)
    p0s = []
    for _ in range(10):
        q = [rng.uniform(-6, -1), rng.uniform(140, 280), rng.uniform(-6, -1), rng.uniform(140, 280),
             rng.uniform(-6, -1), rng.uniform(120, 260), rng.uniform(0.1, 0.8)]
        if nparam == 8:
            q.append(rng.uniform(0.1, 0.8))
        p0s.append(q)
    lo = [-15, 40, -15, 40, -15, 40] + [0.0] * (nparam - 6)
    hi = [5, 400, 5, 400, 5, 400] + [1.0] * (nparam - 6)
    fn = lambda p, t, Ts: ash + (1 - ash) * net_mass(kind, p, t, Ts)
    p = fit(series, ash, fn, p0s, lo, hi, [1, 20, 1, 20, 1, 20] + [0.1] * (nparam - 6))
    fun = lambda t, Ts: 100 * fn(p, t, Ts)
    t, m = iso_curve(fun, dt=1.0)
    k1, k2, k3 = (_arr(p[0], p[1], 523.15), _arr(p[2], p[3], 523.15), _arr(p[4], p[5], 523.15))
    if kind == "branch_native":
        lim = p[6] * k2 / (k1 + k2)
    elif kind == "lossy_inter":
        lim = p[6] * p[7] * k3 / (k2 + k3)
    else:
        lim = p[6] * k3 / (k1 + k3)
    t2 = np.arange(0, 570 / 50 + 1e-9, 0.005)
    return preds_from_curve(t, m, 100 * (ash + (1 - ash) * lim), fun(t2, 30 + 50 * t2)[-1])


def main(variant, data_dir, out_json):
    kw = {}
    if variant == "static_lag":
        kw["lag"] = "static"
    elif variant == "no_lag":
        kw["lag"] = "none"
    elif variant == "no_blank":
        kw["blank"] = False
    elif variant == "iso_t0":
        kw["iso_t0"] = True
    elif variant == "ramps_only":
        kw["use_iso"] = False
    elif variant == "fine_steps":
        kw["grid_kw"] = dict(max_step_K=0.25, max_step_min=0.5)
    elif variant == "obs150":
        kw["grid_kw"] = dict(nobs=150)
    elif variant == "obs600":
        kw["grid_kw"] = dict(nobs=600)
    elif variant == "dry_alt":
        kw["dry_alt"] = True
    elif variant == "raw_blank":
        kw["raw_blank"] = True
    series, ash = reduce_runs(data_dir, **kw)
    if variant == "no_init":
        res = cs_family(series, ash)
    elif variant == "parallel":
        res = par_family(series, ash)
    elif variant == "cs_auto":
        res = csa_family(series, ash)
    elif variant in ("branch_native", "lossy_inter", "char_native"):
        res = net_family(series, ash, variant)
    elif variant == "friedman":
        res = friedman(series, ash)
    elif variant == "sb_single":
        res = sb_family(series, ash)
    else:
        res = ref_family(series, ash)
    res["_rms"] = LAST.get("rms")
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:4])
