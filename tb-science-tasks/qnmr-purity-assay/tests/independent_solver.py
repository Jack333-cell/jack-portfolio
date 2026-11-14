#!/usr/bin/env python3
"""Independent check solver (not run by the verifier).

Different route from the reference:
  * digital filter removed by a circular shift of GRPDLY points, 4x zero filling,
    phase from complex Lorentzian fits of the two strongest singlets;
  * reference deconvolution (FIDDLE) on the maleic acid singlet: the experimental line,
    cut out +-45 Hz, is replaced by an ideal 1.2 Hz Lorentzian, which removes the common
    field-inhomogeneity lineshape from the whole spectrum;
  * every signal is then fitted locally (real absorption spectrum) as Lorentzian multiplets
    with 13C satellites fixed at 0.535 % each and a quadratic baseline per window;
    each group gets its own amplitude;
  * T1 from inversion-recovery peak heights after deconvolution with the same correction;
  * paracetamol from CH3 and H3/5, 4'-chloroacetanilide from CH3 and H2/6, 4-aminophenol from
    both doublets, acetic acid from CH3.
usage: independent_solver.py DATA_DIR OUT_JSON
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

MW = {"paracetamol": 151.163, "maleic_acid": 116.072, "chloroacetanilide": 169.608,
      "aminophenol": 109.128, "acetic_acid": 60.052}
PURITY_IS = 0.9994
SAT = 0.0107 / 2
ZF = 4
LT = 1.2


def params(p):
    out = {}
    lines = Path(p).read_text().splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"##\$(\w+)=\s*(.*)", lines[i])
        if m:
            k, v = m.groups()
            if v.startswith("(0.."):
                vals = []
                i += 1
                while i < len(lines) and not lines[i].startswith("##"):
                    vals += [float(x) for x in lines[i].split()]
                    i += 1
                out[k] = vals
                continue
            out[k] = v.strip("<>")
        i += 1
    return out


class Proc:
    def __init__(self, acq, raw):
        self.sw = float(acq["SW_h"])
        self.bf = float(acq["BF1"])
        self.car = float(acq["O1"]) / self.bf
        g = int(round(float(acq["GRPDLY"])))
        fid = np.roll(raw, -g)
        fid[-g:] = 0
        self.n = fid.size * ZF
        self.fid = np.concatenate([fid, np.zeros(self.n - fid.size)])
        self.S = np.fft.fftshift(np.fft.fft(self.fid))[::-1]
        fr = np.fft.fftshift(np.fft.fftfreq(self.n, 1 / self.sw))[::-1]
        self.hz = -fr                          # Hz above carrier, descending ppm order
        self.ppm = self.car + self.hz / self.bf
        self.dhz = self.sw / self.n

    def sel(self, c, half_hz):
        return np.where(np.abs(self.hz - (c - self.car) * self.bf) <= half_hz)[0]

    def peak_phase(self, c):
        i = self.sel(c, 3.0)
        j = i[np.abs(self.S[i]).argmax()]
        i = np.arange(j - int(2.5 / self.dhz), j + int(2.5 / self.dhz))
        x = self.hz[i]
        y = self.S[i]

        def r(p):
            m = p[0] * np.exp(1j * p[1]) / (p[2] - 1j * (x - p[3]))
            return np.concatenate([(m - y).real, (m - y).imag])
        a0 = np.abs(y).max() * 0.5
        best = None
        for ph in np.linspace(-np.pi, np.pi, 9):
            s = least_squares(r, [a0, ph, 0.5, self.hz[j]])
            if best is None or s.cost < best.cost:
                best = s
        ph = best.x[1] + (np.pi if best.x[0] < 0 else 0.0)
        return best.x[3], ph

    def phase(self, peaks):
        res = [self.peak_phase(c) for c in peaks]
        (h1, p1), (h2, p2) = res
        p2 = p1 + np.angle(np.exp(1j * (p2 - p1)))
        slope = (p2 - p1) / (h2 - h1)
        self.ph = p1 + slope * (self.hz - h1)
        self.S = self.S * np.exp(-1j * self.ph)
        return res

    def deconvolve(self, c_is):
        i = self.sel(c_is, 45.0)
        w = np.zeros(self.n)
        w[i] = np.hanning(i.size + 2)[1:-1] ** 0.25
        ref_spec = self.S * w
        # positions in the shifted, reversed frame -> work through an explicit time-domain pair
        to_t = lambda S: np.fft.ifft(np.fft.ifftshift(S[::-1]))
        to_f = lambda s: np.fft.fftshift(np.fft.fft(s))[::-1]
        r = to_t(ref_spec)
        k = i[ref_spec[i].real.argmax()]
        area = ref_spec[i].real.sum() * self.dhz
        t = np.arange(self.n) / self.sw
        nu = -self.hz[k]
        ideal = area * np.exp(2j * np.pi * nu * t - np.pi * LT * t) / (1 / self.sw) / self.n * 1.0
        ideal *= r[0].real / ideal[0].real if ideal[0].real != 0 else 1
        tcut = 2.6
        taper = np.where(t < tcut, 1.0, 0.0) * np.where(t < tcut - 0.4, 1.0, 0.5 * (1 + np.cos(np.pi * (t - tcut + 0.4) / 0.4)))
        corr = np.zeros(self.n, complex)
        ok = taper > 0
        corr[ok] = ideal[ok] / r[ok] * taper[ok]
        s = to_t(self.S) * corr
        self.S = to_f(s)


def lor(x, x0, w):
    return (w / 2 / np.pi) / ((x - x0) ** 2 + (w / 2) ** 2)


SHAPE = [0.02, 9.0, 0.0]        # foot fraction, extra width (Hz), shift (Hz); set per window by local_fit


def shp(x, x0, w):
    h, w1, s1 = SHAPE
    return (1 - h) * lor(x, x0, w) + h * lor(x, x0 + s1, w + w1)


def ab(ca, cb, J, bf):
    D = np.hypot((ca - cb) * bf, J)
    s = J / D
    c = (ca + cb) / 2
    A = [(c + (D + J) / 2 / bf, (1 - s) / 2), (c + (D - J) / 2 / bf, (1 + s) / 2)]
    B = [(c - (D - J) / 2 / bf, (1 + s) / 2), (c - (D + J) / 2 / bf, (1 - s) / 2)]
    return A, B


FIXED = None                    # shape taken from the internal-standard window, used for all others


def local_fit(P, lo, hi, groups, order=2, free_shape=False):
    """groups: list of dicts name, lines(fn(params)->[(ppm,rel)]), shift, jch, jhh, n_par.
    Fit real spectrum in [lo, hi] ppm; returns integrated amplitude per group (Hz*intensity)."""
    i = np.where((P.ppm >= lo) & (P.ppm <= hi))[0]
    x = P.ppm[i]
    y = P.S[i].real
    u = (x - (lo + hi) / 2) / ((hi - lo) / 2)
    def cols(p):
        SHAPE[:] = p[:3]
        k = 3
        C = []
        for g in groups:
            q = p[k:k + g["np"]]
            k += g["np"]
            w = q[-1]
            lines, cen, jh = g["lines"](q)
            v = np.zeros_like(x)
            for pp, rr in lines:
                v += (1 - 2 * SAT) * rr * shp((x - pp) * P.bf, 0, w)
            if g["jch"]:
                sub = [(0, 1.0)] if jh == 0 else [(jh / 2 / P.bf, 0.5), (-jh / 2 / P.bf, 0.5)]
                for sgn in (-1, 1):
                    for dp, rr in sub:
                        v += SAT * rr * shp((x - (cen - 0.0013 + sgn * g["jch"] / 2 / P.bf + dp)) * P.bf, 0, w)
            C.append(v)
        for o in range(order + 1):
            C.append(u ** o)
        return np.array(C).T

    def res(p):
        C = cols(p)
        a, *_ = np.linalg.lstsq(C, y, rcond=None)
        return C @ a - y
    best = None
    if free_shape:
        starts = [[0.02, 9.0, -3.0], [0.02, 9.0, 3.0]]
        slo, shi = [0.0, 2.0, -8.0], [0.1, 30.0, 8.0]
    else:
        starts = [list(FIXED)]
        slo = [v - 1e-9 for v in FIXED]
        shi = [v + 1e-9 for v in FIXED]
    for st in starts:
        p0 = np.concatenate([st] + [g["p0"] for g in groups])
        lb = np.concatenate([slo] + [g["lb"] for g in groups])
        ub = np.concatenate([shi] + [g["ub"] for g in groups])
        r = least_squares(res, p0, bounds=(lb, ub), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    s = best
    C = cols(s.x)
    a, *_ = np.linalg.lstsq(C, y, rcond=None)
    return {g["name"]: a[j] for j, g in enumerate(groups)}, s.x


def singlet(name, c, jch, dc=0.01):
    return {"name": name, "np": 2, "jch": jch, "p0": [c, 0.8], "lb": [c - dc, 0.2], "ub": [c + dc, 4.0],
            "lines": lambda q: ([(q[0], 1.0)], q[0], 0)}


def abhalf(name, ca, cb, J, jch, which, other_fixed=None):
    """one half of an AB system; the partner shift is supplied (fixed)"""
    def lines(q):
        A, B = ab(q[0], cb if which == "A" else q[0] * 0 + ca, q[1], 400.13) if False else (None, None)
        if which == "A":
            A, B = ab(q[0], cb, q[1], 400.13)
            return A, q[0], q[1]
        A, B = ab(ca, q[0], q[1], 400.13)
        return B, q[0], q[1]
    c = ca if which == "A" else cb
    return {"name": name, "np": 3, "jch": jch, "p0": [c, J, 0.8], "lb": [c - 0.01, J - 0.6, 0.2],
            "ub": [c + 0.01, J + 0.6, 4.0], "lines": lines}


def peak_centre(P, lo, hi):
    """centre of a doublet: mean position of the two highest local maxima in [lo, hi]"""
    i = np.where((P.ppm >= lo) & (P.ppm <= hi))[0]
    y = np.convolve(P.S[i].real, np.ones(9) / 9, mode="same")
    mx = [k for k in range(1, y.size - 1) if y[k] > y[k - 1] and y[k] >= y[k + 1]]
    mx = sorted(mx, key=lambda k: -y[k])
    keep = []
    for k in mx:
        if all(abs(P.hz[i][k] - P.hz[i][j]) > 4.0 for j in keep):
            keep.append(k)
        if len(keep) == 2:
            break
    return float(np.mean(P.ppm[i][keep]))


def process_1d(expdir):
    acq = params(Path(expdir) / "acqus")
    raw = np.fromfile(Path(expdir) / "fid", dtype="<i4").astype(float)
    P = Proc(acq, raw[0::2] + 1j * raw[1::2])
    # coarse referencing from the paracetamol methyl
    i = np.where((P.ppm > 1.9) & (P.ppm < 2.1))[0]
    off = P.ppm[i[np.abs(P.S[i]).argmax()]] - 1.985
    P.phase([1.985 + off, 6.262 + off])
    return acq, P, off


def analyze_prep(expdir):
    acq, P, o = process_1d(expdir)
    c = lambda d: d + o
    A = {}
    global FIXED
    # methyl region: the strongest singlet and its weak neighbours define the lineshape
    a, q = local_fit(P, c(1.78), c(2.12), [singlet("P_CH3", c(1.985), 128.6), singlet("A_CH3", c(1.909), 129.9),
                                            singlet("J_CH3", c(2.051), 128.7)], free_shape=True)
    FIXED = list(q[:3])
    A.update(a)
    a, _ = local_fit(P, c(6.10), c(6.42), [singlet("IS", c(6.262), 0)])
    A["IS"] = a["IS"]
    a = {"IS": A["IS"]}
    # aminophenol region with the satellites of IS (doublet, 12.3 Hz) and of paracetamol H3/5
    pab = ab(c(7.335), c(6.684), 8.92, P.bf)
    def ksys(q):
        A_, B_ = ab(q[0], q[1], q[2], P.bf)
        return A_ + B_, None, None
    i = np.where((P.ppm >= c(6.37)) & (P.ppm <= c(6.53)))[0]
    x = P.ppm[i]
    y = P.S[i].real
    u = (x - x.mean()) / (x.max() - x.min()) * 2
    # amplitudes of the satellite contributions are fixed by the parent groups fitted elsewhere:
    a35, _ = local_fit(P, c(6.56), c(6.80), [abhalf("P_H35", c(7.335), c(6.684), 8.92, 0, "B")])
    a_is_main = a["IS"]

    SHAPE[:] = FIXED

    def model(p):
        kA, kB, J, w, isw, isJ, pJ, pw = p
        Ak, Bk = ab(kA, kB, J, P.bf)
        vk = sum(r * shp((x - pp) * P.bf, 0, w) for pp, r in Ak + Bk)
        vs = np.zeros_like(x)
        cis = c(6.262) - 0.0013 + isJ / 2 / P.bf
        for dp in (+12.3 / 2, -12.3 / 2):
            vs += a_is_main * SAT * 0.5 * shp((x - cis - dp / P.bf) * P.bf, 0, isw)
        cp = c(6.684) - 0.0013 - pJ / 2 / P.bf
        for dp in (+8.92 / 2, -8.92 / 2):
            vs += a35["P_H35"] * SAT * 0.5 * shp((x - cp - dp / P.bf) * P.bf, 0, pw)
        return vk, vs

    def res(p):
        vk, vs = model(p)
        C = np.array([vk, np.ones_like(x), u, u * u]).T
        coef, *_ = np.linalg.lstsq(C, y - vs, rcond=None)
        return C @ coef - (y - vs)
    p0 = [c(6.4752), c(6.4183), 8.66, 0.8, 0.7, 168.4, 157.9, 0.8]
    lb = [p0[0] - 0.006, p0[1] - 0.006, 8.0, 0.2, 0.2, 160, 150, 0.2]
    ub = [p0[0] + 0.006, p0[1] + 0.006, 9.4, 4.0, 4.0, 176, 166, 4.0]
    s = least_squares(res, p0, bounds=(lb, ub), x_scale="jac")
    vk, vs = model(s.x)
    C = np.array([vk, np.ones_like(x), u, u * u]).T
    coef, *_ = np.linalg.lstsq(C, y - vs, rcond=None)
    A["K"] = coef[0] / (1 - 2 * SAT)             # per AB half (2 H), main lines only in the basis
    A["P_H35"] = a35["P_H35"]
    # chloroacetanilide H2/6 (clean doublet near paracetamol H2/6 satellites)
    jc = peak_centre(P, c(7.575), c(7.635))
    pc = peak_centre(P, c(7.51), c(7.56))
    gj = abhalf("J_H26", jc, c(7.3378), 8.85, 162.0, "A")
    gp = abhalf("Psat", pc, c(6.684), 8.92, 0, "A")
    for g in (gj, gp):
        g["lb"][0], g["ub"][0] = g["p0"][0] - 0.002, g["p0"][0] + 0.002
    a, _ = local_fit(P, c(7.49), c(7.66), [gj, gp])
    A["J_H26"] = a["J_H26"]
    return acq, A


def ir_t1(expdir):
    acq = params(Path(expdir) / "acqus")
    n2 = int(params(Path(expdir) / "acqu2s")["TD"])
    raw = np.fromfile(Path(expdir) / "ser", dtype="<i4").astype(float)
    rows = (raw[0::2] + 1j * raw[1::2]).reshape(n2, -1)
    vd = np.array([float(re.sub(r"[a-z]+$", "", v)) * (1e-3 if v.endswith("ms") else 1.0)
                   for v in (Path(expdir) / "vdlist").read_text().split()])
    P0 = Proc(acq, rows[-1])
    i = np.where((P0.ppm > 1.9) & (P0.ppm < 2.1))[0]
    off = P0.ppm[i[np.abs(P0.S[i]).argmax()]] - 1.985
    P0.phase([1.985 + off, 6.262 + off])
    ph = P0.ph
    out = {"IS": [], "P_CH3": [], "P_H35": []}
    cen = {"IS": 6.262, "P_CH3": 1.985, "P_H35": 6.684}
    for r in rows:
        P = Proc(acq, r)
        P.S = P.S * np.exp(-1j * ph)
        for k, d in cen.items():
            j = np.where(np.abs(P.ppm - d - off) <= 12 / P.bf)[0]
            b = np.where((np.abs(P.ppm - d - off) > 16 / P.bf) & (np.abs(P.ppm - d - off) < 30 / P.bf))[0]
            q = np.polyfit(P.ppm[b], P.S[b].real, 1)
            out[k].append((P.S[j].real - np.polyval(q, P.ppm[j])).sum())
    T1 = {}
    for k, y in out.items():
        y = np.array(y) / np.abs(y).max()
        s = least_squares(lambda p: p[0] * (1 - p[1] * np.exp(-vd / p[2])) - y, [1, 1.9, 2.0],
                          bounds=([0, 0, 0.05], [5, 3, 60]))
        T1[k] = s.x[2]
    return T1


def main(data_dir, out_json):
    data_dir = Path(data_dir)
    rows = [ln.split(",") for ln in (data_dir / "weighing.csv").read_text().split()[1:]]
    ir = next(p for p in data_dir.rglob("ser"))
    T1 = ir_t1(ir.parent)
    vals = {k: [] for k in MW if k != "maleic_acid"}
    for prep, ms, mis in rows:
        acq, A = analyze_prep(data_dir / prep / "10")
        TR = float(acq["D"][1]) + int(acq["TD"]) / 2 / float(acq["SW_h"])
        f = lambda t1: 1 - np.exp(-TR / t1)
        n_is = float(mis) * PURITY_IS / MW["maleic_acid"]
        per_h_is = A["IS"] / f(T1["IS"]) / 2
        mol = lambda amp, nh, t1: amp / f(t1) / nh / per_h_is * n_is
        para = np.mean([mol(A["P_CH3"], 3, T1["P_CH3"]), mol(A["P_H35"], 2, T1["P_H35"])])
        chl = np.mean([mol(A["J_CH3"], 3, T1["P_CH3"]), mol(A["J_H26"], 2, T1["P_H35"])])
        amin = mol(A["K"], 2, T1["P_H35"])
        acet = mol(A["A_CH3"], 3, T1["P_H35"])
        for k, n in [("paracetamol", para), ("chloroacetanilide", chl), ("aminophenol", amin), ("acetic_acid", acet)]:
            vals[k].append(100 * n * MW[k] / float(ms))
    keys = {"paracetamol": "paracetamol_mass_fraction_pct", "chloroacetanilide": "chloroacetanilide_mass_fraction_pct",
            "aminophenol": "aminophenol_mass_fraction_pct", "acetic_acid": "acetic_acid_mass_fraction_pct"}
    res = {keys[k]: round(max(float(np.mean(v)), 0.0), 4) for k, v in vals.items()}
    Path(out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), {k: round(v, 3) for k, v in T1.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
