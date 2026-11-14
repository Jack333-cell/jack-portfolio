"""Reference reduction of a single-particle ICP-MS day by forward-model fitting.

python3 analyze.py DATA_DIR OUT_JSON

1. Ionic standards: dead-time-corrected count rates against concentration give the dissolved
   sensitivity S (counts/s per ug/L) and the blank rate.
2. A forward model of the dwell-count record: particles at Poisson times, expected ions K*m*J spread
   as a Gaussian cloud over 20-us sub-bins, dissolved background, non-paralyzable dead time as
   r/(1 + r*tau) on the sub-bin rates, Poisson counts per dwell.
3. Reference run: K (ions per fg), the particle-to-particle spread sJ, the cloud width and the
   reference particle rate are fitted to the event-sum histogram, the event shape statistic and
   the event count. Transport efficiency eta = S / (K * 1e6 fg/mL * q).
4. Sample run: dissolved background rate, particle rate, log-normal median and geometric SD are
   fitted to the event-sum histogram, the event count and the mean of the dwells outside events.
"""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import norm, poisson

SUB = 5          # sub-bins per dwell


def load_counts(path):
    hdr = {}
    vals = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                k, v = line[1:].split("=", 1)
                hdr[k.strip()] = v.strip()
            elif line[0].isdigit():
                vals.append(int(line))
    return hdr, np.array(vals, dtype=np.int64)


class RecordModel:
    def __init__(self, n_dwell, dwell, tau, seed, mult=2):
        self.nd = n_dwell * mult
        self.dw = dwell
        self.T = self.nd * dwell
        self.tau = tau
        self.mult = mult
        self.rs = np.random.default_rng(seed)
        self.u_t = self.rs.random(400000)
        self.z_d = self.rs.standard_normal(400000)
        self.z_j = self.rs.standard_normal(400000)
        self.seed = seed

    def run(self, rate, diam_from_z, K, sJ, sig, bg_cps, rho):
        n = int(round(rate * self.T))
        t = self.u_t[:n] * self.T
        d = diam_from_z(self.z_d[:n])
        m = rho * math.pi / 6 * (d * 1e-7) ** 3 * 1e15
        mu = K * m * np.exp(sJ * self.z_j[:n] - 0.5 * sJ * sJ)
        dt = self.dw / SUB
        nsub = self.nd * SUB
        L = int(math.ceil(4.5 * sig / dt)) + 1
        c = np.floor(t / dt).astype(np.int64)
        offs = np.arange(-L, L + 1)
        idx = c[:, None] + offs[None, :]
        lo = (idx * dt - t[:, None]) / sig
        hi = ((idx + 1) * dt - t[:, None]) / sig
        w = (ndtr(hi) - ndtr(lo)) * mu[:, None]
        ok = (idx >= 0) & (idx < nsub)
        ions = np.bincount(idx[ok], weights=w[ok], minlength=nsub)
        r = bg_cps + ions / dt
        obs = r / (1 + r * self.tau) * dt
        lam = obs.reshape(self.nd, SUB).sum(1)
        rs = np.random.default_rng(self.seed + 1)
        return rs.poisson(lam)


def bg_threshold(c, k=5.0):
    mu = c.mean()
    p = norm.sf(k)
    for _ in range(200):
        thr = poisson.isf(p, max(mu, 1e-6))
        m2 = c[c <= thr].mean()
        if abs(m2 - mu) < 1e-12:
            break
        mu = m2
    return mu, poisson.isf(p, max(mu, 1e-6))


def event_stats(c, thr, w=2):
    above = c > thr
    d = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    a = np.maximum(st - w, 0); b = np.minimum(en + w, len(c))
    cs = np.concatenate([[0], np.cumsum(c)])
    cs2 = np.concatenate([[0], np.cumsum(c.astype(float) ** 2)])
    sums = cs[b] - cs[a]
    sq = cs2[b] - cs2[a]
    inev = np.zeros(len(c) + 1, np.int64)
    np.add.at(inev, a, 1); np.add.at(inev, b, -1)
    mask = np.cumsum(inev)[:-1] > 0
    out_mean = c[~mask].mean()
    return sums.astype(float), sq / np.maximum(sums.astype(float), 1) ** 2, out_mean


IGNORE_DEAD_TIME = False   # ablation switch for the README table only


def main(data_dir, out_json):
    M = json.load(open(os.path.join(data_dir, "method.json")))
    dwell = M["dwell_time_us"] * 1e-6
    tau = 0.0 if IGNORE_DEAD_TIME else M["dead_time_ns"] * 1e-9
    q = M["sample_uptake_mL_per_min"] / 60.0
    rho = M["gold_density_g_per_cm3"]
    ref_mu, ref_sd = M["reference_material"]["mean_diameter_nm"], M["reference_material"]["sd_diameter_nm"]

    # ---- 1. ionic calibration
    C, R = [], []
    for r in M["runs"]:
        if r["kind"] == "ionic_standard":
            _, c = load_counts(os.path.join(data_dir, r["file"]))
            ro = c.mean() / dwell
            C.append(r["dissolved_Au_ug_per_L"]); R.append(ro / (1 - ro * tau))
    S, b0 = np.polyfit(C, R, 1)

    # ---- 2. reference particles
    _, cref = load_counts(os.path.join(data_dir, "runs/reference.csv"))
    mu_b, thr_r = bg_threshold(cref)
    sums_r, shape_r, out_r = event_stats(cref, thr_r)
    bg_ref = mu_b / dwell
    model_r = RecordModel(len(cref), dwell, tau, 11)
    lo_, hi_ = np.percentile(sums_r, [0.5, 99.5])
    edges_r = np.linspace(lo_, hi_, 31)
    sh_edges = np.linspace(0.1, 0.6, 21)
    hr, _ = np.histogram(sums_r, edges_r)
    hs, _ = np.histogram(shape_r, sh_edges)

    def ref_obj(p):
        K, sJ, sig, lam = math.exp(p[0]), abs(p[1]), abs(p[2]) * 1e-6, math.exp(p[3])
        c = model_r.run(lam, lambda z: ref_mu + ref_sd * z, K, sJ, sig, bg_ref, rho)
        s, sh, _ = event_stats(c, thr_r)
        h1, _ = np.histogram(s, edges_r); h2, _ = np.histogram(sh, sh_edges)
        h1 = h1 / model_r.mult; h2 = h2 / model_r.mult
        x = ((hr - h1) ** 2 / (hr + h1 + 1)).sum() + ((hs - h2) ** 2 / (hs + h2 + 1)).sum()
        x += (len(sums_r) - len(s) / model_r.mult) ** 2 / len(sums_r)
        return x

    m_mean = rho * math.pi / 6 * ((ref_mu ** 3 + 3 * ref_mu * ref_sd ** 2) * 1e-21) * 1e15
    K0 = np.median(sums_r) / m_mean
    T_ref = len(cref) * dwell
    p0 = [math.log(K0 * 1.15), 0.1, 90.0, math.log(len(sums_r) / T_ref * 1.05)]
    best = None
    for start in (p0, [p0[0], 0.08, 70.0, p0[3]], [p0[0], 0.12, 110.0, p0[3]]):
        r = minimize(ref_obj, start, method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-3, "maxfev": 400, "initial_simplex": None})
        if best is None or r.fun < best.fun:
            best = r
    K, sJ, sig = math.exp(best.x[0]), abs(best.x[1]), abs(best.x[2]) * 1e-6
    eta = S / (K * 1e6 * q)

    # ---- 3. sample
    hdr, cs = load_counts(os.path.join(data_dir, "runs/sample.csv"))
    dil = float(hdr["dilution"].split(":")[1])
    mu_s, thr_s = bg_threshold(cs)
    sums_s, _, _ = event_stats(cs, thr_s)
    edges_s = np.exp(np.linspace(math.log(max(thr_s, 1)), math.log(np.percentile(sums_s, 99.8)), 31))
    hsmp, _ = np.histogram(sums_s, edges_s)
    # low part of the dwell-count distribution: separates dissolved (Poisson) background from the
    # extra dispersion of particles too small to be detected as events
    low_edges = np.arange(0, int(thr_s) + 2) - 0.5
    hlow, _ = np.histogram(cs, low_edges)
    model_s = RecordModel(len(cs), dwell, tau, 23)
    T_s = len(cs) * dwell

    def smp_obj(p):
        lam, med, sg, bg = math.exp(p[0]), math.exp(p[1]), 1 + abs(p[2]), math.exp(p[3])
        c = model_s.run(lam, lambda z: med * np.exp(math.log(sg) * z), K, sJ, sig, bg, rho)
        s, _, o = event_stats(c, thr_s)
        h, _ = np.histogram(s, edges_s)
        h = h / model_s.mult
        hl, _ = np.histogram(c, low_edges)
        hl = hl / model_s.mult
        x = ((hsmp - h) ** 2 / (hsmp + h + 1)).sum() + ((hlow - hl) ** 2 / (hlow + hl + 1)).sum()
        x += (len(sums_s) - len(s) / model_s.mult) ** 2 / len(sums_s)
        return x

    # start: naive estimates
    bg0 = mu_s / dwell
    m0 = np.median(sums_s) / K
    d0 = (m0 / 1e15 / rho * 6 / math.pi) ** (1 / 3) * 1e7
    p0 = [math.log(len(sums_s) / T_s * 1.1), math.log(d0 * 0.95), 0.4, math.log(bg0 * 0.9)]
    best = None
    for start in (p0, [p0[0] + 0.1, p0[1] - 0.05, 0.5, p0[3]]):
        r = minimize(smp_obj, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxfev": 500})
        if best is None or r.fun < best.fun:
            best = r
    lam, med, sg, bg = math.exp(best.x[0]), math.exp(best.x[1]), 1 + abs(best.x[2]), math.exp(best.x[3])
    res = {"number_concentration_per_mL": lam / (q * eta) * dil,
           "median_diameter_nm": med,
           "dissolved_Au_ug_per_L": (bg - b0) / S * dil}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
