"""Reference reduction of electrical-sensing-zone list-mode data: forward model of the pulse train
(Poisson arrivals, pulse overlap, threshold, dead time) fitted to the observed events.

python3 analyze.py DATA_DIR OUT_JSON
"""
import json, os, re, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

def read_run(path):
    hdr = {}
    for line in open(path):
        if line.startswith("#") and "=" in line:
            k, v = line[1:].split("=", 1); hdr[k.strip()] = v.strip()
    ev = pd.read_csv(path, comment="#").values
    return hdr, ev

def detect(t, h, tau, thr, dead):
    """Events from pulses h*sin^2(pi (t' - t)/tau): overlap merging, threshold, dead time."""
    o = np.argsort(t); t = t[o]; h = h[o]
    end = t + tau
    prev_max = np.r_[-np.inf, np.maximum.accumulate(end)[:-1]]
    newc = t >= prev_max                                   # pulse starts a new overlap cluster
    cid = np.cumsum(newc) - 1
    size = np.bincount(cid)
    single = size[cid] == 1
    hs, ts = h[single], t[single]
    keep = hs > thr
    w = tau * (1 - 2 / np.pi * np.arcsin(np.sqrt(np.minimum(thr / hs[keep], 1.0))))
    S = [ts[keep] + (tau - w) / 2]; W = [w]; P = [hs[keep]]
    grid = 0.1
    multi = np.where(size > 1)[0]
    starts_idx = np.searchsorted(cid, multi)
    for c0, i0 in zip(multi, starts_idx):
        idx = slice(i0, i0 + size[c0])
        tc, hc = t[idx], h[idx]
        tt = np.arange(tc[0], tc[-1] + tau + grid, grid)
        x = (tt[None, :] - tc[:, None]) / tau
        sig = (hc[:, None] * np.where((x >= 0) & (x <= 1), np.sin(np.pi * x) ** 2, 0.0)).sum(0)
        ab = sig > thr
        if ab.any():
            dd = np.diff(ab.astype(np.int8))
            st = np.where(dd == 1)[0] + 1; en = np.where(dd == -1)[0] + 1
            if ab[0]: st = np.r_[0, st]
            if ab[-1]: en = np.r_[en, len(tt)]
            for a_, b_ in zip(st, en):
                S.append([tt[a_]]); W.append([(b_ - a_) * grid]); P.append([sig[a_:b_].max()])
    S = np.concatenate(S); W = np.concatenate(W); P = np.concatenate(P)
    o = np.argsort(S); S, W, P = S[o], W[o], P[o]
    E = S + W
    last = np.r_[-np.inf, np.maximum.accumulate(E)[:-1]]
    k = S >= last + dead
    return np.c_[S[k], W[k], P[k]]

def main(d, out):
    meth = {}
    for line in open(os.path.join(d, "method.txt")):
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); meth[k.strip()] = v.strip()
    thr = float(meth["pulse_threshold_mV"]); vm = float(meth["metered_volume_mL"])
    hb, bg = read_run(os.path.join(d, "runs", "background.csv"))
    hc, cal = read_run(os.path.join(d, "runs", "calibration.csv"))
    hs, smp = read_run(os.path.join(d, "runs", "sample.csv"))
    t_s = float(hs["analysis_time_s"]); t_b = float(hb["analysis_time_s"])
    dil = float(re.search(r"1:([\d.]+)", hs["content"]).group(1))
    dbead = float(re.search(r"diameter ([\d.]+) um", hc["content"]).group(1))
    # pulse duration from isolated sample events: w = tau (1 - 2/pi asin(sqrt(thr/h)))
    gaps = np.diff(smp[:, 0]) - smp[:-1, 1]
    iso = np.r_[gaps[0] > 60, (gaps[1:] > 60) & (gaps[:-1] > 60), gaps[-1] > 60]
    ok = iso & (smp[:, 2] > 2 * thr)
    tau = float(np.median(smp[ok, 1] / (1 - 2 / np.pi * np.arcsin(np.sqrt(thr / smp[ok, 2])))))
    dead = float(np.percentile(gaps[gaps > 0], 0.05))
    # calibration: modal bead height -> K (mV per um^3); response kernel = bead height / mode
    hcal = cal[:, 2][cal[:, 2] > 3 * thr]
    hist, ed = np.histogram(hcal, bins=400)
    c = 0.5 * (ed[1:] + ed[:-1]); sm = np.convolve(hist, np.ones(9) / 9, mode="same")
    mode = c[np.argmax(sm)]
    kern = hcal / mode
    K = mode / (np.pi / 6 * dbead ** 3)
    # observed sample histogram in monomer-free units (mV)
    rng0 = np.random.default_rng(12345)
    edges = np.linspace(thr, 4.0 * np.median(smp[:, 2]), 90)
    obs, _ = np.histogram(smp[:, 2], bins=edges)
    nobs = len(smp)
    deb_rate = len(bg) / t_b
    T = t_s * 1e6
    def forward(p, rng):
        R, f, mu, sg = p
        n = rng.poisson(R * t_s)
        tt = rng.random(n) * T
        d1 = np.exp(mu + sg * rng.standard_normal(n)); v = np.pi / 6 * d1 ** 3
        dm = rng.random(n) < f
        v[dm] += np.pi / 6 * np.exp(mu + sg * rng.standard_normal(dm.sum())) ** 3
        h = K * v * kern[rng.integers(0, len(kern), n)]
        nd = rng.poisson(deb_rate * t_s)
        td = rng.random(nd) * T; hd = bg[rng.integers(0, len(bg), nd), 2]
        return detect(np.r_[tt, td], np.r_[h, hd], tau, thr, dead)
    seeds = [101, 202]
    def cost(q):
        R, f, mu, sg = q[0] * 1e3, q[1], q[2], q[3]
        if f < 0 or sg <= 0.005 or R <= 0:
            return 1e12
        c = 0.0
        for s in seeds:
            e = forward((R, f, mu, sg), np.random.default_rng(s))
            m, _ = np.histogram(e[:, 2], bins=edges)
            c += np.sum((m - obs) ** 2 / np.maximum(obs + m, 2.0)) + (len(e) - nobs) ** 2 / nobs
        return c / len(seeds)
    # starting values: monomer peak and naive doublet region
    hm = np.median(smp[:, 2]); vm1 = hm / K
    mu0 = np.log((6 * vm1 / np.pi) ** (1 / 3)); sg0 = 0.035
    R0 = nobs / t_s * 1.05
    f0 = max(np.mean((smp[:, 2] > 1.7 * hm) & (smp[:, 2] < 2.6 * hm)) * 0.6, 0.002)
    best = None
    for start in ([R0 / 1e3, f0, mu0, sg0],):
        r = minimize(cost, start, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=0.02, maxfev=400))
        if best is None or r.fun < best.fun:
            best = r
    # the doublet fraction sits near a bound (it may be zero): refine it on a grid with the others fixed,
    # then polish all four parameters once more
    q = best.x.copy()
    grid = np.unique(np.clip(np.r_[np.linspace(q[1] - 0.025, q[1] + 0.012, 16), 0.0], 0.0, None))
    cs = [cost(np.r_[q[0], g, q[2], q[3]]) for g in grid]
    q[1] = grid[int(np.argmin(cs))]
    r = minimize(cost, q, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=0.02, maxfev=150,
                 initial_simplex=np.array([q] + [q + dx for dx in np.diag([0.02 * q[0], 0.004, 0.003, 0.004])])))
    if r.fun < cost(q):
        q = r.x
    R, f, mu, sg = q[0] * 1e3, q[1], q[2], q[3]
    flow = vm / t_s
    res = dict(concentration_per_mL=float(R / flow * dil), doublet_fraction=float(max(f, 0.0)),
               median_diameter_um=float(np.exp(mu)))
    json.dump(res, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
