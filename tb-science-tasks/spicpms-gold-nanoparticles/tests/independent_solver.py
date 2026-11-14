"""Independent reduction used to check the expected values and calibrate the tolerances.

Differs from solution/analyze.py in every fitted stage:
- ionic sensitivity by weighted regression of dead-time-corrected rates;
- reference particles: only isolated events (no other event within 3 ms) are used, and K, the
  particle-to-particle spread and the ion-cloud width are found by matching the mean and variance
  of their summed counts and their mean dwell-profile width to values computed by quadrature
  (Gauss-Hermite over size and spread, Poisson variance, dead time on a fine time grid), not by
  generating a model record of the run;
- sample: the dwell-count distribution itself (log-binned histogram of all 600 000 dwells) is
  fitted with a forward model that builds the ion rate on a 10-us grid by FFT convolution, instead of
  the reference's event-sum histogram from per-particle sub-bin deposition.

python3 independent_solver.py DATA_DIR -> prints JSON
"""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize, least_squares


def load(path):
    hdr, v = {}, []
    for line in open(path):
        if line.startswith("#"):
            k, x = line[1:].split("=", 1); hdr[k.strip()] = x.strip()
        elif line[0].isdigit():
            v.append(int(line))
    return hdr, np.array(v)


def solve(d):
    M = json.load(open(os.path.join(d, "method.json")))
    dw = M["dwell_time_us"] * 1e-6; tau = M["dead_time_ns"] * 1e-9
    q = M["sample_uptake_mL_per_min"] / 60.0; rho = M["gold_density_g_per_cm3"]
    rmu, rsd = M["reference_material"]["mean_diameter_nm"], M["reference_material"]["sd_diameter_nm"]
    mass = lambda dn: rho * math.pi / 6 * (dn * 1e-7) ** 3 * 1e15

    # ionic
    C, R, W = [], [], []
    for r in M["runs"]:
        if r["kind"] == "ionic_standard":
            _, c = load(os.path.join(d, r["file"]))
            ro = c.mean() / dw
            rt = ro / (1 - ro * tau)
            C.append(r["dissolved_Au_ug_per_L"]); R.append(rt); W.append(len(c) * dw / max(rt, 1.0))
    W = np.sqrt(np.array(W))
    A = np.vstack([np.array(C), np.ones(len(C))]).T
    S, b0 = np.linalg.lstsq(A * W[:, None], np.array(R) * W, rcond=None)[0]

    # reference: isolated events
    _, cr = load(os.path.join(d, "runs/reference.csv"))
    bgr = np.median(cr[cr < 3]) if (cr < 3).any() else 0.0
    bgr = cr[cr <= 2].mean()
    above = cr > 4
    dd = np.diff(np.concatenate([[0], above.astype(int), [0]]))
    st, en = np.nonzero(dd == 1)[0], np.nonzero(dd == -1)[0]
    iso_ = np.ones(len(st), bool)
    gap = 30
    iso_[1:] &= (st[1:] - en[:-1]) > gap
    iso_[:-1] &= (st[1:] - en[:-1]) > gap
    S_, W_ = [], []
    for a, b in zip(st[iso_], en[iso_]):
        a2, b2 = max(a - 4, 0), min(b + 4, len(cr))
        seg = cr[a2:b2] - bgr
        s = seg.sum(); S_.append(s)
        x = np.arange(len(seg)); m1 = (seg * x).sum() / s
        W_.append((seg * (x - m1) ** 2).sum() / s)
    S_, W_ = np.array(S_), np.array(W_)
    # robust trimming of the rare unresolved pairs
    med = np.median(S_)
    keep = S_ < 1.6 * med
    obs = np.array([S_[keep].mean(), S_[keep].var(), W_[keep].mean()])

    gx, gw = np.polynomial.hermite_e.hermegauss(24); gw = gw / gw.sum()
    fine = 2e-6
    tgrid = np.arange(-6e-4, 6e-4, fine)
    rs = np.random.default_rng(5)
    phases = rs.random(64)

    def ref_moments(K, sJ, sig):
        # mean over size, spread and dwell phase of observed counts and of the dwell-profile width
        mus = (K * mass(rmu + rsd * gx))[:, None] * np.exp(sJ * gx - 0.5 * sJ * sJ)[None, :]
        wts = gw[:, None] * gw[None, :]
        shape = np.exp(-0.5 * (tgrid / sig) ** 2); shape /= shape.sum()
        # observed fraction as a function of mu (dead time acts on the instantaneous rate)
        mu_grid = np.exp(np.linspace(math.log(mus.min() * 0.8), math.log(mus.max() * 1.25), 40))
        frac, width = [], []
        for mu in mu_grid:
            r = mu * shape / fine
            o = r / (1 + r * tau) * fine
            frac.append(o.sum() / mu)
            ws = []
            for ph in phases[:16]:
                idx = np.floor((tgrid / dw) + ph).astype(int)
                prof = np.bincount(idx - idx.min(), weights=o)
                x = np.arange(len(prof)); m1 = (prof * x).sum() / prof.sum()
                ws.append((prof * (x - m1) ** 2).sum() / prof.sum())
            width.append(np.mean(ws))
        f = np.interp(np.log(mus), np.log(mu_grid), frac)
        wv = np.interp(np.log(mus), np.log(mu_grid), width)
        mo = mus * f
        mean = (wts * mo).sum()
        var = (wts * (mo ** 2 + mo)).sum() - mean ** 2      # Poisson counting about each mean
        return np.array([mean, var, (wts * wv).sum()])

    def res(p):
        K, sJ, sig = math.exp(p[0]), abs(p[1]), p[2] * 1e-6
        m = ref_moments(K, sJ, sig)
        return [(m[0] - obs[0]) / obs[0] * 200, (m[1] - obs[1]) / obs[1] * 10, (m[2] - obs[2]) / obs[2] * 50]

    mm = mass(rmu) * (1 + 3 * (rsd / rmu) ** 2)
    sol = least_squares(res, [math.log(obs[0] / mm * 1.1), 0.1, 90.0], x_scale=[0.1, 0.03, 10.0])
    K, sJ, sig = math.exp(sol.x[0]), abs(sol.x[1]), sol.x[2] * 1e-6
    eta = S / (K * 1e6 * q)

    # sample: fit the dwell-count histogram with an FFT-grid forward model
    hdr, cs = load(os.path.join(d, "runs/sample.csv"))
    dil = float(hdr["dilution"].split(":")[1])
    n = len(cs)
    edges = np.unique(np.concatenate([np.arange(0, 20), np.round(np.exp(np.linspace(math.log(20), math.log(cs.max() + 2), 40)))])).astype(int)
    hobs = np.histogram(cs, edges)[0].astype(float)
    g = 10e-6
    sub = int(round(dw / g))
    mult = 2
    ng = n * sub * mult
    T = n * dw * mult
    rsS = np.random.default_rng(77)
    ut = rsS.random(200000); zd = rsS.standard_normal(200000); zj = rsS.standard_normal(200000)
    kx = np.arange(-int(5 * sig / g), int(5 * sig / g) + 1) * g
    ker = np.exp(-0.5 * (kx / sig) ** 2); ker /= ker.sum()
    nfft = 1 << int(math.ceil(math.log2(ng + len(ker))))
    KF = np.fft.rfft(ker, nfft)

    def model_record(lam, med, sg, bg):
        k = int(round(lam * T))
        t = ut[:k] * T
        mu = K * mass(med * np.exp(math.log(sg) * zd[:k])) * np.exp(sJ * zj[:k] - 0.5 * sJ * sJ)
        dep = np.bincount((t / g).astype(np.int64), weights=mu, minlength=ng)[:ng]
        ions = np.fft.irfft(np.fft.rfft(dep, nfft) * KF, nfft)[len(ker) // 2: len(ker) // 2 + ng]
        r = bg + np.maximum(ions, 0) / g
        o = r / (1 + r * tau) * g
        lamd = o.reshape(-1, sub).sum(1)
        return np.random.default_rng(78).poisson(lamd)

    def obj(p):
        c = model_record(math.exp(p[0]), math.exp(p[1]), 1 + abs(p[2]), math.exp(p[3]))
        h = np.histogram(c, edges)[0] / mult
        return ((hobs - h) ** 2 / (hobs + h + 1)).sum()

    above = cs > np.percentile(cs, 99)
    lam0 = 150.0
    p0 = [math.log(lam0), math.log(30.0), 0.4, math.log(max(cs[cs <= np.percentile(cs, 80)].mean(), 0.1) / dw)]
    best = None
    for st0 in (p0, [p0[0], math.log(36.0), 0.3, p0[3]]):
        r = minimize(obj, st0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-2, "maxfev": 350})
        if best is None or r.fun < best.fun:
            best = r
    for _ in range(2):   # restart Nelder-Mead from the best point until it stops improving
        r = minimize(obj, best.x, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-2, "maxfev": 350})
        if r.fun < best.fun - 1e-3:
            best = r
        else:
            break
    lam, med, sg, bg = math.exp(best.x[0]), math.exp(best.x[1]), 1 + abs(best.x[2]), math.exp(best.x[3])
    return {"number_concentration_per_mL": lam / (q * eta) * dil, "median_diameter_nm": med,
            "dissolved_Au_ug_per_L": (bg - b0) / S * dil}, {"K": K, "sJ": sJ, "sig_us": sig * 1e6, "sg": sg}


if __name__ == "__main__":
    r, aux = solve(sys.argv[1])
    print(json.dumps(r))
