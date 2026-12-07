#!/usr/bin/env python3
"""Structurally independent solver (fairness check; not run by the verifier).
usage: independent_solver.py DATA_DIR OUT_JSON

Differences from the reference solution:
- own .Spe parser; energy calibration from Gaussian-fit centroids (scipy curve_fit), quadratic;
- peak shapes from separate per-line fits on the calibration spectrum (Gaussian, exponential tail,
  step), interpolated linearly in energy, instead of one joint shape fit;
- peak areas by Poisson maximum likelihood (Cash statistic) with a linear continuum;
- coincidence summing by Monte Carlo simulation of 2e7 decays per nuclide (paths drawn from the decay
  scheme, each photon fully absorbed / partially absorbed / undetected), instead of exact enumeration;
- peak-to-total interpolated linearly in energy; efficiency curve ln(eps) cubic in ln(E) over 165-1836 keV
  plus a separate point at 122 keV handled by the same curve family.
"""
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import erfc, erfcx

LN2 = np.log(2.0)
SQ2 = np.sqrt(2.0)


def parse(path):
    txt = open(path).read().replace("\r", "")
    sec = {}
    cur = None
    for line in txt.split("\n"):
        if line.startswith("$"):
            cur = line.strip()[1:-1]
            sec[cur] = []
        elif cur:
            sec[cur].append(line)
    n0, n1 = map(int, sec["DATA"][0].split())
    y = np.array([float(v) for v in sec["DATA"][1:2 + n1 - n0]])
    live, real = map(float, sec["MEAS_TIM"][0].split())
    start = dt.datetime.strptime(sec["DATE_MEA"][0].strip(), "%m/%d/%Y %H:%M:%S")
    c = [float(v) for v in sec["MCA_CAL"][1].split()[:3]]
    return dict(y=y, live=live, real=real, start=start, c=c)


def gauss_lin(x, a, m, s, b0, b1):
    return a * np.exp(-0.5 * ((x - m) / s) ** 2) + b0 + b1 * (x - m)


def recal(sp, Es, fw=1.5):
    c = sp["c"]
    ch = np.arange(len(sp["y"]))
    E = c[0] + c[1] * ch + c[2] * ch ** 2
    cents = []
    for E0 in Es:
        m = (E > E0 - 4 * fw) & (E < E0 + 4 * fw)
        x, y = ch[m], sp["y"][m]
        p0 = [y.max() - np.median(y), x[np.argmax(y)], fw / c[1] / 2.35, np.median(y), 0]
        p, _ = curve_fit(gauss_lin, x, y, p0=p0, sigma=np.sqrt(np.maximum(y, 1)), maxfev=20000)
        cents.append(p[1])
    cents = np.array(cents)
    sp["c"] = list(np.polyfit(cents, Es, 2)[::-1])
    return sp


def energy(sp, ch):
    c = sp["c"]
    return c[0] + c[1] * ch + c[2] * ch ** 2


def shape_fn(x, s, eta, tau, step):
    g = np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    b = (x / s + s / tau) / SQ2
    t = np.where(b > 0, np.exp(-0.5 * (x / s) ** 2) * erfcx(np.maximum(b, 0)),
                 np.exp(np.minimum(x / tau + s * s / (2 * tau * tau), 700)) * erfc(np.minimum(b, 0))) / (2 * tau)
    st = step * (1 - eta) / (np.sqrt(2 * np.pi) * s) * 0.5 * erfc(x / (SQ2 * s))
    return (1 - eta) * g + eta * t + st


def columns(sp, ch, E0s, shp):
    sub = (np.arange(6) + 0.5) / 6 - 0.5
    Ef = energy(sp, ch[:, None] + sub[None, :])
    dE = sp["c"][1] + 2 * sp["c"][2] * ch
    out = []
    for E0 in E0s:
        s, eta, tau, step = shp(E0)
        out.append(shape_fn(Ef - E0, s, eta, tau, step).mean(1) * dE)
    return np.array(out).T if out else np.zeros((len(ch), 0))


def cash_fit(sp, lo, hi, free, shp, fixed=None, shift_free=True):
    fixed = fixed or {}
    ch = np.arange(len(sp["y"]))
    E = energy(sp, ch)
    m = (E > lo) & (E < hi)
    ch, y = ch[m], sp["y"][m]
    u = (ch - ch.mean()) / len(ch)

    def build(dE):
        P = columns(sp, ch, [e + dE for e in free], shp)
        F = columns(sp, ch, [e + dE for e in fixed], shp) @ np.array(list(fixed.values())) if fixed else 0 * u
        return P, F

    def nll(theta, P, F):
        A = theta[:P.shape[1]]
        b0, b1 = theta[P.shape[1]:]
        mu = P @ A + F + b0 + b1 * u
        if np.any(mu <= 0):
            return 1e18
        return float(np.sum(mu - y * np.log(mu)))

    best = None
    for dE in (np.linspace(-0.4, 0.4, 9) if shift_free else [0.0]):
        P, F = build(dE)
        X = np.hstack([P, np.ones((len(ch), 1)), u[:, None]])
        th0 = np.linalg.lstsq(X / np.sqrt(np.maximum(y, 1))[:, None], y / np.sqrt(np.maximum(y, 1)) - F / np.sqrt(np.maximum(y, 1)), rcond=None)[0]
        th0[-2] = max(th0[-2], 1.0)
        r = minimize(nll, th0, args=(P, F), method="Powell", options=dict(maxiter=20000, xtol=1e-6, ftol=1e-10))
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x, dE, P, F)
    _, th, dE, P, F = best
    mu = P @ th[:P.shape[1]] + F + th[-2] + th[-1] * u
    X = np.hstack([P, np.ones((len(ch), 1)), u[:, None]])
    H = (X / mu[:, None]).T @ X
    cov = np.linalg.pinv(H)
    return {e: (th[k], np.sqrt(cov[k, k])) for k, e in enumerate(free)}


def calib_shapes(cal):
    Es = [122.0607, 165.8575, 279.1952, 391.698, 661.657, 898.042, 1173.228, 1332.492, 1836.063]
    ch = np.arange(len(cal["y"]))
    E = energy(cal, ch)
    rows = []
    for E0 in Es:
        w = 1.0 + 0.0008 * E0
        m = (E > E0 - 12 * w) & (E < E0 + 4 * w)
        if E0 < 130:
            m = (E > 108) & (E < 140)
        x, y = ch[m], cal["y"][m]
        u = (x - x.mean()) / len(x)

        def resid(p):
            s, eta, tau, lstep, d = p
            sh = lambda e: (s, eta, tau, 10 ** lstep)  # noqa: E731
            cols = [columns(cal, x, [E0 + d], sh)[:, 0]]
            if E0 < 130:
                cols.append(columns(cal, x, [136.4736 + d], sh)[:, 0])
            X = np.vstack(cols + [np.ones_like(u), u]).T
            wt = 1 / np.sqrt(np.maximum(y, 1))
            co = np.linalg.lstsq(X * wt[:, None], y * wt, rcond=None)[0]
            return (y - X @ co) * wt

        from scipy.optimize import least_squares
        best = None
        for tau0 in (0.8, 1.6, 3.0):
            for eta0 in (0.04, 0.12):
                r = least_squares(resid, [0.4 + 0.0003 * E0, eta0, tau0, -3.5, 0.0],
                                  bounds=([0.15, 0.0, 0.2, -6.0, -1.0], [2.0, 0.4, 6.0, -2.5, 1.0]),
                                  x_scale="jac", max_nfev=3000)
                if best is None or r.cost < best.cost:
                    best = r
        rows.append([E0] + list(best.x[:4]))
    rows = np.array(rows)
    # smooth: sigma^2 linear+quadratic in E, eta and tau linear in E, common step
    E0 = rows[:, 0]
    s2 = np.polyfit(E0, rows[:, 1] ** 2, 2)
    eta = np.polyfit(np.log(E0), rows[:, 2], 1)
    tau = np.polyfit(E0, rows[:, 3], 1)
    step = 10 ** np.median(rows[:, 4])
    return lambda e: (np.sqrt(np.polyval(s2, e)), float(np.clip(np.polyval(eta, np.log(e)), 0, 0.5)),
                      float(max(np.polyval(tau, e), 0.1)), step)


# ----------------------------------------------------------------------------- Monte Carlo summing
def mc_apparent(nd, eff, ptot, n=20_000_000, seed=5, chunk=2_000_000):
    out = {}
    for t in nd["transitions"]:
        out.setdefault(round(t["from_keV"], 3), []).append(t)
    paths = []

    def walk(level, p, ph):
        ts = out.get(round(level, 3), [])
        if not ts:
            paths.append((p, ph))
            return
        tot = sum(t["transition_per_100_decays"] for t in ts)
        for t in ts:
            walk(t["to_keV"], p * t["transition_per_100_decays"] / tot,
                 ph + [(t["gamma_keV"], t["gamma_per_100_decays"] / t["transition_per_100_decays"])])

    for lev, f in nd["feeding_percent"].items():
        walk(float(lev), f / 100.0, [])
    probs = np.array([p for p, _ in paths])
    tot = probs.sum()
    kmax = max(len(ph) for _, ph in paths)
    Eg = np.zeros((len(paths), kmax))
    pg = np.zeros((len(paths), kmax))
    for i, (_, ph) in enumerate(paths):
        for j, (e, q) in enumerate(ph):
            Eg[i, j], pg[i, j] = e, q
    ep = np.where(Eg > 0, eff(np.maximum(Eg, 1.0)), 0.0)
    et = np.where(Eg > 0, ep / ptot(np.maximum(Eg, 1.0)), 0.0)
    rng = np.random.default_rng(seed)
    tally = {}
    done = 0
    while done < n:
        m = min(chunk, n - done)
        idx = rng.choice(len(paths), size=m, p=probs / tot)
        r1 = rng.random((m, kmax))
        r2 = rng.random((m, kmax))
        emitted = r1 < pg[idx]
        fep = emitted & (r2 < ep[idx])
        part = emitted & (r2 >= ep[idx]) & (r2 < et[idx])
        ok = (~part.any(1)) & fep.any(1)
        s = np.round((Eg[idx] * fep).sum(1)[ok], 1)
        vals, cnt = np.unique(s, return_counts=True)
        for v, c in zip(vals, cnt):
            tally[v] = tally.get(v, 0) + c
        done += m
    return {e: c / n * tot for e, c in tally.items()}


def p_at(tab, E, tol=0.35):
    return sum(v for e, v in tab.items() if abs(e - E) <= tol)


def main(d, outp):
    J = lambda f: os.path.join(d, f)  # noqa: E731
    cal, bkg, smp = parse(J("CAL.Spe")), parse(J("BKG.Spe")), parse(J("SAMPLE.Spe"))
    ND = {k: v for k, v in json.load(open(J("nuclear_data.json"))).items() if not k.startswith("_")}
    pt = np.array([[float(x) for x in l.split()[:2]] for l in open(J("peak_to_total.txt"))
                   if l.strip() and not l.startswith("#")])
    ptot = lambda e: np.interp(e, pt[:, 0], pt[:, 1])  # noqa: E731
    ref = None
    cert = {}
    for line in open(J("cal_certificate.txt")):
        if line.startswith("# Reference date:"):
            ref = dt.datetime.strptime(line.split(":", 1)[1].strip()[:16], "%Y-%m-%d %H:%M")
        elif line.strip() and not line.startswith("#"):
            cert[line.split()[0]] = float(line.split()[1])
    info = {l.split("=")[0].strip(): l.split("=")[1].strip() for l in open(J("sample_info.txt")) if "=" in l}
    vol = float(info["volume_L"])
    tsamp = dt.datetime.strptime(info["sampling_datetime_utc"], "%Y-%m-%d %H:%M")

    recal(cal, [122.0607, 279.1952, 661.657, 898.042, 1173.228, 1332.492, 1836.063])
    recal(bkg, [351.932, 609.316, 1460.822, 2614.511], fw=2.0)
    recal(smp, [604.721, 661.657, 795.864, 1460.822, 2614.511], fw=2.0)
    shp = calib_shapes(cal)

    # efficiency with Monte Carlo summing, iterated
    days = lambda a, b: (b - a).total_seconds() / 86400  # noqa: E731
    t0 = days(ref, cal["start"])
    trc = cal["real"] / 86400
    groups = [([122.0607, 136.4736], 112, 142), ([165.8575], 157, 175), ([279.1952], 270, 289),
              ([391.698], 382, 401), ([661.657], 650, 672), ([898.042], 886, 909), ([1173.228], 1160, 1185),
              ([1332.492], 1319, 1345), ([1836.063], 1821, 1850)]
    owner = {round(t["gamma_keV"], 3): n for n in cert for t in ND[n]["transitions"]}
    raw = []
    for lines, lo, hi in groups:
        r = cash_fit(cal, lo, hi, lines, shp)
        for E in lines:
            n = owner[round(E, 3)]
            lam = LN2 / ND[n]["half_life_days"]
            A = cert[n] * np.exp(-lam * t0) * (1 - np.exp(-lam * trc)) / (lam * trc)
            I = sum(t["gamma_per_100_decays"] for t in ND[n]["transitions"] if abs(t["gamma_keV"] - E) < 0.05) / 100
            raw.append((E, n, r[E][0] / (A * cal["live"]), r[E][1] / r[E][0], I))
    eff = None
    for it in range(4):
        X, Y, W = [], [], []
        mc_cache = {}
        for E, n, papp, rel, I in raw:
            if eff is None:
                f = 1.0
            else:
                if n not in mc_cache:
                    mc_cache[n] = mc_apparent(ND[n], eff, ptot, n=4_000_000 if it < 3 else 20_000_000)
                f = p_at(mc_cache[n], E) / (I * float(eff(E)))
            X.append(np.log(E)); Y.append(np.log(papp / (I * f))); W.append(1 / np.hypot(rel, 0.003))
        X, Y, W = map(np.array, (X, Y, W))
        sel = X >= np.log(160)
        c3 = np.polyfit(X[sel], Y[sel], 3, w=W[sel])
        eff = (lambda c: (lambda e: np.exp(np.polyval(c, np.log(np.asarray(e, float))))))(c3)

    sample = ("Mn-54", "Co-60", "Cs-134", "Cs-137")
    app = {n: mc_apparent(ND[n], eff, ptot) for n in sample}
    ts = days(tsamp, smp["start"])
    trs = smp["real"] / 86400
    kf = {}
    for n in sample:
        lam = LN2 / ND[n]["half_life_days"]
        kf[n] = np.exp(lam * ts) * lam * trs / (1 - np.exp(-lam * trs))
    rois = {"Mn-54": [(826, 843, [834.848, 835.7])], "Cs-137": [(652, 671, [661.657])],
            "Cs-134": [(596, 618, [604.721, 609.316]), (786, 810, [795.864, 801.953]), (557, 590, [563.246, 569.331, 583.187])],
            "Co-60": [(1158, 1184, [1173.228]), (1323, 1342, [1332.492])]}
    use = {"Mn-54": [834.848], "Cs-137": [661.657], "Cs-134": [604.721, 795.864, 569.331, 801.953],
           "Co-60": [1173.228, 1332.492]}

    def est(n, fixed_fn=None):
        vals = []
        for lo, hi, lines in rois[n]:
            fixed = fixed_fn(lo, hi) if fixed_fn else None
            r = cash_fit(smp, lo, hi, lines, shp, fixed=fixed)
            for E in lines:
                if E not in use[n]:
                    continue
                a, s = r[E]
                if n in ("Co-60", "Cs-137"):
                    rb = cash_fit(bkg, lo, hi, [E], shp)
                    a, s = a - rb[E][0] * smp["live"] / bkg["live"], np.hypot(s, rb[E][1] * smp["live"] / bkg["live"])
                den = smp["live"] * p_at(app[n], E) * vol
                vals.append((a / den * kf[n], s / den * kf[n]))
        v = np.array(vals)
        w = 1 / v[:, 1] ** 2
        return float((v[:, 0] * w).sum() / w.sum()), float(w.sum() ** -0.5)

    cs134 = est("Cs-134")
    A134 = cs134[0] * vol / kf["Cs-134"] * smp["live"]

    def co_fixed(lo, hi):
        fx = {}
        for e, p in app["Cs-134"].items():
            if lo + 1 < e < hi - 1 and p > 1e-5:
                fx[e] = fx.get(e, 0) + A134 * p
        return fx

    co = est("Co-60", co_fixed)
    present = co[0] > 3 * co[1]
    res = {"Mn54_Bq_per_L": est("Mn-54")[0], "Co60_present": bool(present),
           "Co60_Bq_per_L": co[0] if present else 0.0, "Cs134_Bq_per_L": cs134[0],
           "Cs137_Bq_per_L": est("Cs-137")[0]}
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    json.dump(res, open(outp, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
