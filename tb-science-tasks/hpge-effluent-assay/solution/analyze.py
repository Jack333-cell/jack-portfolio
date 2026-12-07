#!/usr/bin/env python3
"""Reference analysis: HPGe effluent assay with true-coincidence-summing corrections.
usage: analyze.py DATA_DIR OUT_JSON

1. Read the ORTEC .Spe spectra (counts, live and real time, start of count).
2. Re-determine the energy calibration of every spectrum from known lines (the header calibration is older
   than the measurements); calibrate the Hypermet peak shape (Gaussian width, low-energy exponential tail,
   step) jointly on isolated lines of the calibration standard.
3. Coincidence summing: for every nuclide, enumerate all decay paths of the stated decay scheme and, for every
   photon, the three outcomes full-energy absorption (eps_p), partial deposit (eps_t - eps_p) or no
   interaction (1 - eps_t), with eps_t = eps_p / (peak-to-total). This gives the apparent full-energy-peak
   probability per decay of every line (summing-out) and of every sum energy (summing-in), e.g. Cs-134
   569.3 + 604.7 = 1174.05 keV next to Co-60 1173.2 keV.
4. Full-energy-peak efficiency from the standard: decay from the certificate date to the start of the count,
   decay during the count (real time), live time, divided by the summing factor of each line; ln(eps_p) as a
   quartic in ln(E) over 122-1836 keV; iterated with the summing factors (they depend on the curve).
5. Peak areas by multiplet fits with all known lines and sum peaks of each region; Cs-134 contributions under
   the Co-60 lines are fixed from the Cs-134 activity. Shield contamination (Cs-137, Co-60) is subtracted
   using the background spectrum scaled by live time.
6. Activity concentration per line = net area / (live time x mean decay factor x apparent probability),
   decay-corrected to the sampling time; lines combined by inverse-variance weights. Co-60 is reported
   present when its net activity exceeds 3 standard uncertainties.
"""
import datetime as dt
import itertools
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc, erfcx

LN2 = np.log(2.0)
SQ2 = np.sqrt(2.0)
CAL_FIT = [122.0607, 165.8575, 279.1952, 391.698, 661.657, 898.042, 1173.228, 1332.492, 1836.063]
# energies of every line that can appear (room background, shield, standard, sample nuclides)
BKG_LINES = [72.805, 74.969, 84.94, 87.3, 238.632, 295.224, 351.932, 511.0, 583.187, 609.316, 911.204,
             968.971, 1120.295, 1460.822, 1764.498, 2614.511]
SAMPLE = ("Mn-54", "Co-60", "Cs-134", "Cs-137")
USE = {"Mn-54": [834.848], "Co-60": [1173.228, 1332.492], "Cs-134": [569.331, 604.721, 795.864, 801.953],
       "Cs-137": [661.657]}
ROIS = [(557, 590), (596, 618), (652, 671), (786, 810), (826, 843), (1158, 1184), (1323, 1342)]
def read_spe(path):
    L = open(path).read().replace("\r", "").split("\n")
    i = L.index("$DATA:")
    a, b = map(int, L[i + 1].split())
    counts = np.array([float(x) for x in L[i + 2:i + 3 + b - a]])
    live, real = map(float, L[L.index("$MEAS_TIM:") + 1].split())
    start = dt.datetime.strptime(L[L.index("$DATE_MEA:") + 1].strip(), "%m/%d/%Y %H:%M:%S")
    cal = [float(x) for x in L[L.index("$MCA_CAL:") + 2].split()[:3]]
    return dict(counts=counts, live=live, real=real, start=start, hcal=cal)


def read_kv(path):
    d = {}
    for line in open(path):
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def read_certificate(path):
    ref, act = None, {}
    for line in open(path):
        if line.startswith("# Reference date:"):
            ref = dt.datetime.strptime(line.split(":", 1)[1].strip()[:16], "%Y-%m-%d %H:%M")
        elif line.strip() and not line.startswith("#"):
            p = line.split()
            act[p[0]] = float(p[1])
    return ref, act


def days(a, b):
    return (b - a).total_seconds() / 86400.0


# ----------------------------------------------------------------------------- peak shape
class Shape:
    """Hypermet parameters as smooth functions of energy."""
    def __init__(self):
        self.w = np.array([0.4, 0.0017, 2e-7])     # FWHM^2 = w0 + w1 E + w2 E^2
        self.ft = np.array([0.04, 0.0])            # tail fraction = ft0 + ft1 ln(E/300)
        self.tau = np.array([0.6, 0.0006])         # tail slope (keV) = t0 + t1 E
        self.step = 1.5e-4                         # step height / Gaussian height

    def params(self, E):
        f = np.sqrt(max(self.w[0] + self.w[1] * E + self.w[2] * E * E, 0.05))
        ft = float(np.clip(self.ft[0] + self.ft[1] * np.log(E / 300.0), 0.0, 0.5))
        tau = float(max(self.tau[0] + self.tau[1] * E, 0.1))
        return f / 2.3548, ft, tau


def hypermet(x, sig, ft, tau, step):
    g = np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
    b = (x / sig + sig / tau) / SQ2
    t = np.where(b > 0, np.exp(-0.5 * (x / sig) ** 2) * erfcx(np.maximum(b, 0)),
                 np.exp(np.minimum(x / tau + sig ** 2 / (2 * tau ** 2), 700)) * erfc(np.minimum(b, 0)))
    t /= 2 * tau
    s = step * (1 - ft) / (np.sqrt(2 * np.pi) * sig) * 0.5 * erfc(x / (SQ2 * sig))
    return (1 - ft) * g + ft * t + s


class Spec:
    def __init__(self, d, cal=None):
        self.__dict__.update(d)
        self.cal = list(cal if cal is not None else d["hcal"])
        self.ch = np.arange(len(self.counts))

    def energy(self, ch):
        c = self.cal
        return c[0] + c[1] * ch + c[2] * ch * ch

    def channel(self, E):
        c0, c1, c2 = self.cal
        return (-c1 + np.sqrt(c1 * c1 - 4 * c2 * (c0 - E))) / (2 * c2) if c2 else (E - c0) / c1

    def window(self, lo, hi):
        a, b = int(np.floor(self.channel(lo))), int(np.ceil(self.channel(hi)))
        return np.arange(max(a, 0), min(b, len(self.counts)))


def peak_columns(sp, idx, E0s, shape, shift, wscale, extra=None, sub=8):
    """Channel-integrated unit-area Hypermet profiles for lines at E0s (keV) on channels idx."""
    if len(E0s) == 0:
        return np.zeros((len(idx), 0))
    f = (np.arange(sub) + 0.5) / sub - 0.5
    chs = idx[:, None] + f[None, :]
    E = sp.energy(chs)
    wid = sp.cal[1] + 2 * sp.cal[2] * idx
    cols = []
    for k, E0 in enumerate(E0s):
        sig, ft, tau = shape.params(E0)
        sig = sig * wscale
        if extra is not None and extra[k]:
            sig = np.sqrt(sig ** 2 + (extra[k] / 2.3548) ** 2)
        cols.append(hypermet(E - E0 - shift, sig, ft, tau, shape.step).mean(1) * wid)
    return np.array(cols).T


def fit_multiplet(sp, lo, hi, lines, shape, fixed=None, nbkg=3, free_shift=True, free_width=True,
                  extra=None):
    """lines: energies of all components; fixed: {energy: area} components with known area.
    Returns dict energy -> (area, sigma) for the free components."""
    fixed = fixed or {}
    idx = sp.window(lo, hi)
    y = sp.counts[idx]
    xc = (idx - idx.mean()) / max(len(idx), 1)
    B = np.array([xc ** k for k in range(nbkg)]).T
    free = [E for E in lines if E not in fixed]
    ext = extra or {}

    def design(p):
        sh, ws = p
        P = peak_columns(sp, idx, free, shape, sh, ws, [ext.get(E, 0.0) for E in free])
        F = np.zeros(len(idx))
        if fixed:
            Pf = peak_columns(sp, idx, list(fixed), shape, sh, ws, [ext.get(E, 0.0) for E in fixed])
            F = Pf @ np.array(list(fixed.values()))
        return np.hstack([P, B]), F

    def solve(p, var):
        X, F = design(p)
        w = 1 / np.sqrt(var)
        coef, *_ = np.linalg.lstsq(X * w[:, None], (y - F) * w, rcond=None)
        r = (y - F - X @ coef) * w
        return coef, X, F, float(r @ r)

    var = np.maximum(y, 1.0)
    p = np.array([0.0, 1.0])
    for _ in range(3):
        def obj(q):
            q = np.array([q[0] if free_shift else 0.0, q[1] if free_width else 1.0])
            if abs(q[0]) > 1.5 or not 0.7 < q[1] < 1.4:
                return 1e12
            return solve(q, var)[3]
        if free_shift or free_width:
            p = minimize(obj, p, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=400)).x
            p = np.array([p[0] if free_shift else 0.0, p[1] if free_width else 1.0])
        coef, X, F, chi2 = solve(p, var)
        var = np.maximum(X @ coef + F, 1.0)
    coef, X, F, chi2 = solve(p, var)
    w = 1 / np.sqrt(var)
    cov = np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))
    dof = max(len(idx) - X.shape[1] - 2, 1)
    scale = max(chi2 / dof, 1.0)
    out = {E: (coef[k], np.sqrt(cov[k, k] * scale)) for k, E in enumerate(free)}
    return out, dict(shift=p[0], wscale=p[1], chi2dof=chi2 / dof)


# ----------------------------------------------------------------------------- calibration steps
def find_peak_channel(sp, E, half=4.0):
    idx = sp.window(E - half, E + half)
    y = sp.counts[idx] - np.median(sp.counts[sp.window(E - 4 * half, E + 4 * half)])
    k = int(np.argmax(y))
    j = idx[max(k - 2, 0):k + 3]
    yy = np.maximum(sp.counts[j] - np.median(sp.counts[sp.window(E - 4 * half, E + 4 * half)]), 0)
    return float((j * yy).sum() / max(yy.sum(), 1e-9))


def energy_calibrate(sp, Es, shape, rounds=2):
    """Re-determine the quadratic energy calibration from known lines (centroids by Hypermet fits)."""
    for r in range(rounds + 1):
        chs = []
        for E in Es:
            if r == 0:
                chs.append(find_peak_channel(sp, E, half=4.0))
                continue
            res, info = fit_multiplet(sp, E - 6 * np.sqrt(shape.w[1] * E + shape.w[0]) / 2.35 - 3,
                                      E + 4 * np.sqrt(shape.w[1] * E + shape.w[0]) / 2.35 + 3, [E], shape,
                                      nbkg=2, free_width=True)
            chs.append(sp.channel(E + info["shift"]))
        chs = np.array(chs)
        A = np.array([np.ones_like(chs), chs, chs ** 2]).T
        sp.cal = list(np.linalg.lstsq(A, np.array(Es), rcond=None)[0])
    return sp




def shape_calibrate(cal, shape):
    """Joint fit of the Hypermet parameters over isolated calibration lines: FWHM^2 quadratic in E, tail
    fraction linear in ln E, tail slope linear in E, one step ratio; each line has its own area and a
    linear continuum (solved linearly), plus a small position shift."""
    from scipy.optimize import least_squares
    Es = [122.0607, 165.8575, 279.1952, 391.698, 661.657, 898.042, 1173.228, 1332.492, 1836.063]
    wins = []
    for E in Es:
        f = np.sqrt(shape.w[0] + shape.w[1] * E + shape.w[2] * E * E)
        lo, hi = E - 9 * f - 6, E + 5 * f
        lines = [E, 136.4736] if E == 122.0607 else [E]
        if E == 122.0607:
            hi = 140.0
        idx = cal.window(lo, hi)
        wins.append((idx, lines, cal.counts[idx], np.maximum(cal.counts[idx], 1.0)))

    def unpack(p):
        s = Shape()
        s.w = np.array(p[0:3]) * np.array([1.0, 1e-3, 1e-7])
        s.ft = np.array(p[3:5])
        s.tau = np.array([p[5], p[6] * 1e-3])
        s.step = 10 ** p[7]
        return s

    def resid(p, ret=False):
        s = unpack(p)
        out = []
        for k, (idx, lines, y, var) in enumerate(wins):
            xc = (idx - idx.mean()) / len(idx)
            P = peak_columns(cal, idx, lines, s, p[8 + k], 1.0)
            X = np.hstack([P, np.ones((len(idx), 1)), xc[:, None]])
            w = 1 / np.sqrt(var)
            coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
            out.append((y - X @ coef) * w)
        return np.concatenate(out)

    p0 = [shape.w[0], shape.w[1] * 1e3, shape.w[2] * 1e7, 0.04, 0.0, 0.6, 0.6, -3.8] + [0.0] * len(Es)
    lb = [0.0, 0.5, -5.0, 0.0, -0.2, 0.1, -1.0, -6.0] + [-1.0] * len(Es)
    ub = [2.0, 5.0, 10.0, 0.4, 0.2, 3.0, 3.0, -2.0] + [1.0] * len(Es)
    best = None
    for tau0 in (0.4, 0.9):
        p0[5] = tau0
        r = least_squares(resid, p0, bounds=(lb, ub), x_scale="jac", max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    s = unpack(best.x)
    # refit the variances with the model (Pearson weights)
    shape.w, shape.ft, shape.tau, shape.step = s.w, s.ft, s.tau, s.step
    return shape, best.x



# ----------------------------------------------------------------------------- coincidence summing
def load_nuclear_data(path):
    return {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def read_peak_to_total(path):
    a = np.array([[float(x) for x in l.split()[:2]] for l in open(path) if l.strip() and not l.startswith("#")])
    return lambda E: np.exp(np.interp(np.log(E), np.log(a[:, 0]), np.log(a[:, 1])))


def decay_paths(nd):
    out = {}
    for t in nd["transitions"]:
        out.setdefault(round(t["from_keV"], 3), []).append(t)
    paths = []

    def walk(level, prob, photons):
        ts = out.get(round(level, 3), [])
        if not ts:
            paths.append((prob, photons))
            return
        tot = sum(t["transition_per_100_decays"] for t in ts)
        for t in ts:
            walk(t["to_keV"], prob * t["transition_per_100_decays"] / tot,
                 photons + [(t["gamma_keV"], t["gamma_per_100_decays"] / t["transition_per_100_decays"])])

    for lev, f in nd["feeding_percent"].items():
        walk(float(lev), f / 100.0, [])
    return paths


def apparent_fep(nd, eff, pt):
    """Apparent full-energy-peak probability per decay for every energy that can be recorded as a peak
    (single lines with summing-out, and sums of coincident full-energy deposits)."""
    peaks = {}
    for prob, photons in decay_paths(nd):
        opts = []
        for E, pg in photons:
            ep = float(eff(E))
            et = ep / float(pt(E))
            opts.append([(1 - pg * et, 0.0, False), (pg * ep, E, True)])
        for combo in itertools.product(*opts):
            if not any(o[2] for o in combo):
                continue
            p = prob
            for o in combo:
                p *= o[0]
            E = round(sum(o[1] for o in combo), 2)
            peaks[E] = peaks.get(E, 0.0) + p
    return peaks


def prob_at(peaks, E, tol=0.3):
    return sum(p for e, p in peaks.items() if abs(e - E) <= tol)


def summing_factor(nd, E, eff, pt):
    """Apparent / nominal full-energy-peak probability of the line at E."""
    nominal = sum(t["gamma_per_100_decays"] for t in nd["transitions"] if abs(t["gamma_keV"] - E) < 0.05) / 100.0
    return prob_at(apparent_fep(nd, eff, pt), E) / (nominal * float(eff(E)))


# ----------------------------------------------------------------------------- efficiency
def mean_decay(lam, treal):
    x = lam * treal
    return (1 - np.exp(-x)) / x if x > 1e-12 else 1.0


def efficiency_curve(cal, cert_ref, cert, shape, ND, pt):
    groups = [([122.0607, 136.4736], 115, 142), ([165.8575], 158, 174), ([279.1952], 271, 288),
              ([391.698], 383, 400), ([511.0, 514.0048], 500, 524), ([661.657], 652, 671),
              ([898.042], 888, 908), ([1173.228], 1162, 1184), ([1332.492], 1321, 1344),
              ([1836.063], 1823, 1849)]
    owner = {}
    for n in cert:
        for t in ND[n]["transitions"]:
            owner[round(t["gamma_keV"], 3)] = n
    t0 = days(cert_ref, cal.start)
    treal = cal.real / 86400.0
    raw = []
    for lines, lo, hi in groups:
        extra = {511.0: 2.4} if 511.0 in lines else None
        res, _ = fit_multiplet(cal, lo, hi, lines, shape, extra=extra, free_width=511.0 not in lines)
        for E in lines:
            n = owner.get(round(E, 3))
            if n is None:
                continue
            lam = LN2 / ND[n]["half_life_days"]
            A = cert[n] * np.exp(-lam * t0) * mean_decay(lam, treal)
            I = sum(t["gamma_per_100_decays"] for t in ND[n]["transitions"] if abs(t["gamma_keV"] - E) < 0.05) / 100
            a, s = res[E]
            raw.append((E, n, a / (A * I * cal.live), s / a))
    coef = None
    eff = None
    for it in range(4):
        pts = []
        for E, n, e_app, rel in raw:
            f = summing_factor(ND[n], E, eff, pt) if eff is not None else 1.0
            pts.append((E, e_app / f, rel))
        pts = np.array(pts)
        w = 1 / np.sqrt(pts[:, 2] ** 2 + 0.003 ** 2)
        V = np.vander(np.log(pts[:, 0]), 5)
        coef = np.linalg.lstsq(V * w[:, None], np.log(pts[:, 1]) * w, rcond=None)[0]
        eff = (lambda c: (lambda E: np.exp(np.polyval(c, np.log(E)))))(coef.copy())
    return eff, pts


# ----------------------------------------------------------------------------- main
def roi_components(lo, hi, extra_lines):
    out = []
    for E in sorted(round(E, 3) for E in BKG_LINES + extra_lines if lo + 1.0 < E < hi - 1.0):
        if not any(abs(E - e) <= 0.3 for e in out):
            out.append(E)
    return out


def analyze(data_dir):
    J = lambda f: os.path.join(data_dir, f)  # noqa: E731
    cal = Spec(read_spe(J("CAL.Spe")))
    bkg = Spec(read_spe(J("BKG.Spe")))
    smp = Spec(read_spe(J("SAMPLE.Spe")))
    cert_ref, cert = read_certificate(J("cal_certificate.txt"))
    info = read_kv(J("sample_info.txt"))
    vol = float(info["volume_L"])
    t_samp = dt.datetime.strptime(info["sampling_datetime_utc"], "%Y-%m-%d %H:%M")
    ND = load_nuclear_data(J("nuclear_data.json"))
    pt = read_peak_to_total(J("peak_to_total.txt"))

    shape = Shape()
    energy_calibrate(cal, CAL_FIT, shape)
    shape, _ = shape_calibrate(cal, shape)
    energy_calibrate(cal, CAL_FIT, shape)
    shape, _ = shape_calibrate(cal, shape)
    energy_calibrate(bkg, [74.969, 351.932, 609.316, 1460.822, 1764.498, 2614.511], shape)
    energy_calibrate(smp, [351.932, 604.721, 609.316, 661.657, 795.864, 1460.822, 1764.498, 2614.511], shape)
    eff, effpts = efficiency_curve(cal, cert_ref, cert, shape, ND, pt)

    app = {n: apparent_fep(ND[n], eff, pt) for n in SAMPLE}
    # every peak energy a sample nuclide can produce with non-negligible probability
    sample_peaks = {}
    for n in SAMPLE:
        for E, p in sorted(app[n].items()):
            if p <= 2e-5:
                continue
            near = [e for e in sample_peaks if abs(e - E) <= 0.3]
            key = near[0] if near else round(E, 3)
            if not near and any(abs(E - e) <= 0.3 for e in USE[n]):
                key = [e for e in USE[n] if abs(E - e) <= 0.3][0]
            sample_peaks.setdefault(key, [])
            if n not in sample_peaks[key]:
                sample_peaks[key].append(n)

    ts = days(t_samp, smp.start)
    treal = smp.real / 86400.0
    k = {n: np.exp(LN2 / ND[n]["half_life_days"] * ts) / mean_decay(LN2 / ND[n]["half_life_days"], treal)
         for n in SAMPLE}          # activity at sampling / mean activity during the count

    def fit_rois(sp, fixed_counts=None, with_sample=True):
        out = {}
        for lo, hi in ROIS:
            comps = roi_components(lo, hi, list(sample_peaks) if with_sample else [661.657, 1173.228, 1332.492])
            fixed = {E: v for E, v in (fixed_counts or {}).items() if E in comps}
            extra = {511.0: 2.4} if 511.0 in comps else None
            res, _ = fit_multiplet(sp, lo, hi, comps, shape, fixed=fixed, extra=extra)
            out.update(res)
        return out

    a_b = fit_rois(bkg, with_sample=False)
    rb = smp.live / bkg.live

    def activities(a_s):
        acts = {}
        for n in SAMPLE:
            vals = []
            for E in USE[n]:
                if E not in a_s:
                    continue
                a, s = a_s[E]
                if E in a_b and n in ("Cs-137", "Co-60"):
                    a, s = a - a_b[E][0] * rb, np.hypot(s, a_b[E][1] * rb)
                d = smp.live * prob_at(app[n], E) * vol
                vals.append((a / d * k[n], s / d * k[n]))
            v = np.array(vals)
            w = 1 / v[:, 1] ** 2
            acts[n] = (float((v[:, 0] * w).sum() / w.sum()), float(1 / np.sqrt(w.sum())))
        return acts

    a1 = fit_rois(smp)
    acts = activities(a1)
    # second pass: Cs-134 contributions under the Co-60 lines fixed from the Cs-134 activity
    cs = acts["Cs-134"][0]
    fixed = {}
    for E, ns in sample_peaks.items():
        if "Cs-134" in ns and 1155 < E < 1190:
            fixed[E] = cs * vol / k["Cs-134"] * smp.live * prob_at(app["Cs-134"], E)
    a2 = fit_rois(smp, fixed)
    acts2 = activities(a2)
    acts2["Cs-134"] = acts["Cs-134"]
    co, sco = acts2["Co-60"]
    present = bool(co > 3 * sco)
    return {
        "Mn54_Bq_per_L": acts2["Mn-54"][0],
        "Co60_present": present,
        "Co60_Bq_per_L": co if present else 0.0,
        "Cs134_Bq_per_L": acts2["Cs-134"][0],
        "Cs137_Bq_per_L": acts2["Cs-137"][0],
    }, dict(acts=acts2, eff=effpts.tolist(), shape=dict(w=list(shape.w), ft=list(shape.ft), tau=list(shape.tau)))


if __name__ == "__main__":
    res, diag = analyze(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    if os.environ.get("HPGE_DIAG"):
        print(json.dumps(diag, indent=1, default=float))
    print(json.dumps(res, indent=2))
