"""Independent reduction (written separately from solution/analyze.py).

python3 independent_solver.py DATA_DIR OUT_JSON
Differences: calibration from the median of the central bead population, dead time from the shortest gap,
mean pulse duration of isolated events, 2-D (height x width) Poisson deviance, Nelder-Mead on scaled parameters, two other
random-number streams, and the doublet fraction counted per detected object.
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
    meth = dict(l.split("=", 1) for l in open(os.path.join(d, "method.txt")) if "=" in l and not l.startswith("#"))
    meth = {k.strip(): v.strip() for k, v in meth.items()}
    thr = float(meth["pulse_threshold_mV"]); vm = float(meth["metered_volume_mL"])
    hb, bg = read_run(os.path.join(d, "runs", "background.csv"))
    hc, cal = read_run(os.path.join(d, "runs", "calibration.csv"))
    hs, smp = read_run(os.path.join(d, "runs", "sample.csv"))
    t_s = float(hs["analysis_time_s"]); t_b = float(hb["analysis_time_s"])
    dil = float(re.search(r"1:([\d.]+)", hs["content"]).group(1))
    dbead = float(re.search(r"diameter ([\d.]+) um", hc["content"]).group(1))
    hcal = np.sort(cal[:, 2][cal[:, 2] > 3 * thr])
    core = hcal[int(0.1 * len(hcal)):int(0.6 * len(hcal))]          # bulk of the bead peak (edge tail excluded)
    ref = np.median(core)
    K = ref / (np.pi / 6 * dbead ** 3)
    kern = hcal / ref
    gaps = np.diff(smp[:, 0]) - smp[:-1, 1]
    dead = float(np.median(np.sort(gaps[gaps > 0])[:max(5, len(gaps) // 1000)]))     # edge of the gap distribution
    iso = np.r_[False, (gaps[1:] > 80) & (gaps[:-1] > 80), False] & (smp[:, 2] > 3 * thr)
    tau0 = float(np.median(smp[iso, 1] / (1 - 2 / np.pi * np.arcsin(np.sqrt(thr / smp[iso, 2])))))
    hm = np.median(smp[:, 2])
    he = np.linspace(thr, 3.6 * hm, 60); we = np.array([0, 0.75, 1.15, 1.6, 2.2, 4.0]) * tau0
    obs, _, _ = np.histogram2d(smp[:, 2], smp[:, 1], bins=(he, we))
    T = t_s * 1e6; deb = len(bg) / t_b
    def model_events(p, rng):
        R, f, mu, sg, tau = p
        n = rng.poisson(R * t_s); tt = rng.random(n) * T
        v = np.pi / 6 * np.exp(mu + sg * rng.standard_normal(n)) ** 3
        dm = rng.random(n) < f
        v[dm] += np.pi / 6 * np.exp(mu + sg * rng.standard_normal(dm.sum())) ** 3
        h = K * v * kern[rng.integers(0, len(kern), n)]
        nd = rng.poisson(deb * t_s)
        e = detect(np.r_[tt, rng.random(nd) * T], np.r_[h, bg[rng.integers(0, len(bg), nd), 2]], tau, thr, dead)
        return e
    def dev(q):
        R, f, mu, sg = q[0] * 1e3, q[1] / 100, q[2], q[3] / 100
        if not (R > 0 and 0 <= f < 0.3 and sg > 0.003): return 1e12
        tot = 0.0
        for s in (7, 8, 9):
            e = model_events((R, f, mu, sg, tau0), np.random.default_rng(s))
            m, _, _ = np.histogram2d(e[:, 2], e[:, 1], bins=(he, we)); m = m + 0.5
            tot += 2 * np.sum(m - obs + np.where(obs > 0, obs * np.log(np.maximum(obs, 1e-12) / m), 0))
            tot += 4 * (len(e) - len(smp)) ** 2 / len(smp)      # total event count (weighted)
        return tot / 3
    vm1 = hm / K; mu0 = np.log((6 * vm1 / np.pi) ** (1 / 3))
    fg = 100 * 0.5 * np.mean((smp[:, 2] > 1.7 * hm) & (smp[:, 2] < 2.6 * hm))
    x0 = np.array([len(smp) / t_s / 1e3 * 1.04, fg, mu0, 3.4])
    simplex = np.array([x0] + [x0 + dx for dx in np.diag([0.04 * x0[0], 1.0, 0.01, 0.5])])
    r = minimize(dev, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=0.05, maxfev=350, initial_simplex=simplex))
    R, f, mu = r.x[0] * 1e3, r.x[1] / 100, r.x[2]
    json.dump(dict(concentration_per_mL=float(R / (vm / t_s) * dil), doublet_fraction=float(max(f, 0)),
                   median_diameter_um=float(np.exp(mu))), open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
