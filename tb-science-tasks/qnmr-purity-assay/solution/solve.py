#!/usr/bin/env python3
"""Reference analysis: 1H qNMR purity of a paracetamol lot with maleic acid as internal standard.

usage: python3 analyze.py DATA_DIR OUT_JSON

Per preparation:
  * read the Bruker FID, Fourier transform without zero filling;
  * fit three spectral regions (1.70-2.30, 5.95-6.95, 7.05-7.75 ppm) jointly in the
    complex frequency domain: every line is a Lorentzian convolved with one shared
    field-inhomogeneity function (main component plus a broad, shifted component),
    with zero- and first-order phase (the digital-filter group delay is fitted),
    13C satellites of every C-H group at 1.07 % / 2 each, and a cubic complex
    baseline per region; amplitudes per compound are solved linearly (variable projection);
  * correct each signal for incomplete longitudinal relaxation, 1 - exp(-TR/T1),
    TR = D1 + AQ, with T1 from the inversion-recovery series of preparation 1.
Mass fractions are averaged over the preparations.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

P_C13 = 0.0107
ISO = -0.0013
M = {"paracetamol": 151.163, "maleic_acid": 116.072, "chloroacetanilide": 169.608,
     "aminophenol": 109.128, "acetic_acid": 60.052}
P_IS = 99.94
CPDS = ["paracetamol", "maleic_acid", "chloroacetanilide", "aminophenol", "acetic_acid"]
REGIONS = [(1.70, 2.30), (5.95, 6.95), (7.05, 7.75)]

# group: compound, nH, kind ('s' singlet, 'abA'/'abB' half of an AB system named by key), nominal ppm,
#        satellite J_CH (Hz, None = fixed nominal), satellite J_HH splitting, T1 key
GROUPS = {
    "P_CH3": ("paracetamol", 3, "s", 1.985, 128.6, 0.0),
    "P_H26": ("paracetamol", 2, ("P", "A"), 7.335, 160.6, 8.9),
    "P_H35": ("paracetamol", 2, ("P", "B"), 6.684, 157.9, 8.9),
    "IS_CH": ("maleic_acid", 2, "s", 6.262, 168.4, 12.3),
    "J_CH3": ("chloroacetanilide", 3, "s", 2.051, 128.7, 0.0),
    "J_H26": ("chloroacetanilide", 2, ("J", "A"), 7.603, 162.0, 8.85),
    "J_H35": ("chloroacetanilide", 2, ("J", "B"), 7.338, 165.0, 8.85),
    "K_H26": ("aminophenol", 2, ("K", "A"), 6.475, 156.0, 8.66),
    "K_H35": ("aminophenol", 2, ("K", "B"), 6.418, 155.0, 8.66),
    "A_CH3": ("acetic_acid", 3, "s", 1.909, 129.9, 0.0),
}
FIT_JCH = ["P_CH3", "P_H26", "P_H35", "IS_CH"]
AB = {"P": ("P_H26", "P_H35"), "J": ("J_H26", "J_H35"), "K": ("K_H26", "K_H35")}


def read_jcamp(path):
    txt = Path(path).read_text()
    par = {}
    for m in re.finditer(r"##\$(\w+)= *(\([^)]*\)\n[^#]*|[^\n]*)", txt):
        k, v = m.group(1), m.group(2).strip()
        if v.startswith("("):
            par[k] = [float(x) for x in v.split(")", 1)[1].split()]
        elif v.startswith("<"):
            par[k] = v.strip("<>")
        else:
            try:
                par[k] = float(v)
            except ValueError:
                par[k] = v
    return par


def read_fid(expdir, name="fid"):
    par = read_jcamp(Path(expdir) / "acqus")
    dt = "<i4" if int(par.get("BYTORDA", 0)) == 0 else ">i4"
    if int(par.get("DTYPA", 0)) == 2:
        dt = dt.replace("i4", "f8")
    raw = np.fromfile(Path(expdir) / name, dtype=dt).astype(float)
    data = raw[0::2] + 1j * raw[1::2]
    return par, data


class Spectrum:
    def __init__(self, par, fid):
        self.par = par
        self.bf1 = par["BF1"]
        self.o1p = par["O1"] / par["BF1"]
        self.dw = 1.0 / par["SW_h"]
        self.n = fid.size
        self.X = np.fft.fft(fid) / np.abs(fid).max()
        self.f = np.fft.fftfreq(self.n, self.dw)              # Hz; a line at ppm d sits at f = -(d - o1p) bf1
        self.ppm = self.o1p - self.f / self.bf1
        self.grp = par.get("GRPDLY", 0.0)

    def idx(self, lo, hi):
        return np.where((self.ppm >= lo) & (self.ppm <= hi))[0]


def ab_pattern(ca, cb, J, bf1):
    D = np.hypot((ca - cb) * bf1, J)
    s = J / D
    c = 0.5 * (ca + cb)
    A = [(c + (D + J) / 2 / bf1, (1 - s) / 2), (c + (D - J) / 2 / bf1, (1 + s) / 2)]
    B = [(c - (D - J) / 2 / bf1, (1 + s) / 2), (c - (D + J) / 2 / bf1, (1 - s) / 2)]
    return A, B


class Model:
    """Nonlinear vector: phi0, tau_frac, log h, log w0, log w1, s1, then per group (ppm, log width),
    per AB system J, then J_CH for FIT_JCH."""

    def __init__(self, sp, rfac):
        self.sp = sp
        self.rfac = rfac                     # group -> relaxation factor
        self.idx = np.concatenate([sp.idx(*r) for r in REGIONS])
        self.reg = np.concatenate([np.full(sp.idx(*r).size, i) for i, r in enumerate(REGIONS)])
        self.fk = sp.f[self.idx]
        self.y = sp.X[self.idx]
        self.names = list(GROUPS)
        self.nb = 4                           # cubic complex baseline per region
        self.u = np.zeros_like(self.fk)
        for i, (lo, hi) in enumerate(REGIONS):
            m = self.reg == i
            fc = -((lo + hi) / 2 - sp.o1p) * sp.bf1
            hw = (hi - lo) / 2 * sp.bf1
            self.u[m] = (self.fk[m] - fc) / hw

    def unpack(self, th):
        g = {}
        k = 6
        for nm in self.names:
            g[nm] = [th[k], np.exp(th[k + 1])]
            k += 2
        J = {}
        for a in AB:
            J[a] = th[k]
            k += 1
        jch = {}
        for nm in FIT_JCH:
            jch[nm] = th[k]
            k += 1
        return th[:6], g, J, jch

    def lines(self, th):
        """per compound list of (ppm, rel amp, width)"""
        (phi0, tauf, lh, lw0, lw1, s1), g, J, jch = self.unpack(th)
        bf1 = self.sp.bf1
        out = {c: [] for c in CPDS}
        pats = {}
        for a, (na, nb) in AB.items():
            pa, pb = ab_pattern(g[na][0], g[nb][0], J[a], bf1)
            pats[na], pats[nb] = pa, pb
        for nm, (cpd, nh, kind, d0, jc0, jhh) in GROUPS.items():
            d, lw = g[nm]
            pat = pats[nm] if nm in pats else [(d, 1.0)]
            amp = nh * self.rfac.get(nm, 1.0)
            for p, r in pat:
                out[cpd].append((p, amp * r * (1 - P_C13), lw))
            jc = jch.get(nm, jc0)
            jsplit = J[kind[0]] if isinstance(kind, tuple) else jhh
            sub = [(0.0, 1.0)] if jsplit == 0 else [(+jsplit / 2 / bf1, 0.5), (-jsplit / 2 / bf1, 0.5)]
            for s in (-1, 1):
                for dp, r in sub:
                    out[cpd].append((d + ISO + s * jc / 2 / bf1 + dp, amp * P_C13 / 2 * r, lw))
        return out

    def basis(self, th):
        (phi0, tauf, lh, lw0, lw1, s1), g, J, jch = self.unpack(th)
        h = 1 / (1 + np.exp(-lh))
        w0, w1 = np.exp(lw0), np.exp(lw1)
        sp = self.sp
        tau = (sp.grp + tauf) * sp.dw
        rot = np.exp(1j * phi0 - 2j * np.pi * self.fk * tau)
        cols = []
        for cpd, ls in self.lines(th).items():
            v = np.zeros(self.fk.size, complex)
            for p, a, lw in ls:
                nu = (p - sp.o1p) * sp.bf1
                v += a * ((1 - h) / (np.pi * (lw + w0) + 2j * np.pi * (self.fk + nu))
                          + h / (np.pi * (lw + w1) + 2j * np.pi * (self.fk + nu - s1)))
            cols.append(v * rot)
        for i in range(len(REGIONS)):
            m = (self.reg == i).astype(float)
            for p in range(self.nb):
                cols.append(m * self.u ** p * rot)
                cols.append(1j * m * self.u ** p * rot)
        return np.array(cols).T

    def solve(self, th):
        B = self.basis(th)
        A = np.vstack([B.real, B.imag])
        y = np.concatenate([self.y.real, self.y.imag])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coef, y - A @ coef

    def resid(self, th):
        return self.solve(th)[1]


def initial(sp, ref_shift):
    th = [0.0, 0.0, np.log(0.025 / 0.975), np.log(0.5), np.log(9.0), 0.0]
    for nm, (cpd, nh, kind, d0, jc0, jhh) in GROUPS.items():
        th += [d0 + ref_shift, np.log(0.45)]
    th += [8.9, 8.85, 8.66]
    th += [GROUPS[nm][4] for nm in FIT_JCH]
    return np.array(th)


def locate(sp):
    """referencing offset from the paracetamol methyl singlet (largest peak 1.8-2.2 ppm)"""
    i = sp.idx(1.85, 2.10)
    j = i[np.abs(sp.X[i]).argmax()]
    return sp.ppm[j] - 1.985


def phase_guess(sp, ref):
    """zero-order phase and delay from the two strongest singlets"""
    best = None
    for tf in np.linspace(-0.5, 1.0, 31):
        tau = (sp.grp + tf) * sp.dw
        ph = []
        for d in (1.985 + ref, 6.262 + ref):
            i = sp.idx(d - 0.004, d + 0.004)
            j = i[np.abs(sp.X[i]).argmax()]
            ph.append(np.angle(sp.X[j] * np.exp(2j * np.pi * sp.f[j] * tau)))
        dphi = np.angle(np.exp(1j * (ph[0] - ph[1])))
        if best is None or abs(dphi) < best[0]:
            best = (abs(dphi), tf, ph[0])
    return best[1], best[2]


def fit_spectrum(sp, rfac, verbose=False):
    ref = locate(sp)
    th0 = initial(sp, ref)
    tf, p0 = phase_guess(sp, ref)
    th0[0], th0[1] = p0, tf
    mdl = Model(sp, rfac)
    # stage 1: phase, delay, shim and the strong groups; stage 2: everything
    strong = [0, 1, 2, 3, 4, 5]
    for nm in ["P_CH3", "IS_CH", "P_H26", "P_H35"]:
        k = 6 + 2 * mdl.names.index(nm)
        strong += [k, k + 1]
    nfix = len(th0)
    lo = np.full(nfix, -np.inf)
    hi = np.full(nfix, np.inf)
    lo[2], hi[2] = np.log(0.001), np.log(0.2 / 0.8)
    lo[3], hi[3] = np.log(0.05), np.log(3.0)
    lo[4], hi[4] = np.log(2.0), np.log(40.0)
    lo[5], hi[5] = -10.0, 10.0
    for i, nm in enumerate(mdl.names):
        k = 6 + 2 * i
        lo[k], hi[k] = th0[k] - 0.02, th0[k] + 0.02
        lo[k + 1], hi[k + 1] = np.log(0.05), np.log(5.0)
    kj = 6 + 2 * len(mdl.names)
    lo[kj:kj + 3], hi[kj:kj + 3] = 7.5, 10.5
    lo[kj + 3:], hi[kj + 3:] = th0[kj + 3:] - 8, th0[kj + 3:] + 8
    th = th0.copy()
    th[0] = np.angle(np.exp(1j * th[0]))

    def sub(idx, th):
        idx = np.array(idx)

        def f(x):
            t = th.copy()
            t[idx] = x
            return mdl.resid(t)
        r = least_squares(f, th[idx], bounds=(lo[idx], hi[idx]), x_scale="jac", max_nfev=300)
        th = th.copy()
        th[idx] = r.x
        return th
    for s in (0.0, 4.0, -4.0):
        pass
    th = sub(strong, th)
    # hump shift sign ambiguity: try both signs
    alt = th.copy()
    alt[5] = -th[5] if abs(th[5]) > 0.2 else 3.0
    alt = sub(strong, alt)
    if np.sum(mdl.resid(alt) ** 2) < np.sum(mdl.resid(th) ** 2):
        th = alt
    th = sub(list(range(nfix)), th)
    coef, res = mdl.solve(th)
    chi = np.sum(res ** 2) / res.size
    if verbose:
        print("  chi2/pt %.3e  h %.4f w0 %.3f w1 %.2f s1 %.2f tau %.3f" % (
            chi, 1 / (1 + np.exp(-th[2])), np.exp(th[3]), np.exp(th[4]), th[5], th[1]), file=sys.stderr)
    return dict(zip(CPDS, coef[:len(CPDS)])), th, mdl


def t1_from_ir(expdir, verbose=False):
    par = read_jcamp(Path(expdir) / "acqus")
    par2 = read_jcamp(Path(expdir) / "acqu2s")
    n2 = int(par2["TD"])
    td = int(par["TD"])
    raw = np.fromfile(Path(expdir) / "ser", dtype="<i4").astype(float)
    rows = (raw[0::2] + 1j * raw[1::2]).reshape(n2, td // 2)
    vd = []
    for ln in (Path(expdir) / "vdlist").read_text().split():
        m = re.match(r"([0-9.eE+-]+)\s*(ms|us|s)?", ln)
        v = float(m.group(1))
        v *= {"ms": 1e-3, "us": 1e-6, "s": 1.0, None: 1.0}[m.group(2)]
        vd.append(v)
    vd = np.array(vd)
    sp = Spectrum(par, rows[-1])
    ref = locate(sp)
    tf, p0 = phase_guess(sp, ref)
    tau = (sp.grp + tf) * sp.dw
    win = {"IS_CH": (6.262, 10), "P_CH3": (1.985, 10), "P_H26": (7.335, 14), "P_H35": (6.684, 14)}
    ints = {k: [] for k in win}
    for r in rows:
        s = Spectrum(par, r)
        X = s.X * np.abs(r).max() * np.exp(-1j * p0 + 2j * np.pi * s.f * tau)
        for k, (d, hz) in win.items():
            c = d + ref
            i = s.idx(c - hz / s.bf1, c + hz / s.bf1)
            fl = np.concatenate([s.idx(c - (hz + 20) / s.bf1, c - (hz + 5) / s.bf1),
                                 s.idx(c + (hz + 5) / s.bf1, c + (hz + 20) / s.bf1)])
            bl = np.polyval(np.polyfit(s.ppm[fl], X[fl].real, 1), s.ppm[i])
            ints[k].append((X[i].real - bl).sum())
    T1 = {}
    for k, y in ints.items():
        y = np.array(y)

        def f(p):
            return p[0] - p[1] * np.exp(-vd / p[2]) - y
        r = least_squares(f, [y[-1], 2 * y[-1], 2.0], bounds=([-np.inf, -np.inf, 0.05], [np.inf, np.inf, 50]))
        T1[k] = r.x[2]
    if verbose:
        print("  T1", {k: round(v, 3) for k, v in T1.items()}, file=sys.stderr)
    return T1


def analyze(data_dir, verbose=False):
    data_dir = Path(data_dir)
    w = {}
    for ln in (data_dir / "weighing.csv").read_text().strip().splitlines()[1:]:
        p, a, b = ln.split(",")
        w[p.strip()] = (float(a), float(b))
    irdir = [d for d in sorted(data_dir.glob("*/*")) if (d / "ser").exists()][0]
    T1 = t1_from_ir(irdir, verbose)
    t1g = {"IS_CH": T1["IS_CH"], "P_CH3": T1["P_CH3"], "P_H26": T1["P_H26"], "P_H35": T1["P_H35"],
           "A_CH3": T1["P_H26"], "J_CH3": T1["P_CH3"], "J_H26": T1["P_H26"], "J_H35": T1["P_H26"],
           "K_H26": T1["P_H35"], "K_H35": T1["P_H35"]}
    res = {c: [] for c in CPDS if c != "maleic_acid"}
    for prep in sorted(w):
        d = data_dir / prep / "10"
        par, fid = read_fid(d)
        TR = par["D"][1] + (par["TD"] / 2) / par["SW_h"]
        rfac = {g: 1 - np.exp(-TR / t) for g, t in t1g.items()}
        sp = Spectrum(par, fid)
        if verbose:
            print(prep, "TR %.2f  IS factor %.4f" % (TR, rfac["IS_CH"]), file=sys.stderr)
        amp, th, mdl = fit_spectrum(sp, rfac, verbose)
        m_s, m_is = w[prep]
        n_is = m_is * P_IS / 100 / M["maleic_acid"]
        for c in res:
            n = amp[c] / amp["maleic_acid"] * n_is
            res[c].append(100 * n * M[c] / m_s)
        if verbose:
            print("  ", {c: round(v[-1], 4) for c, v in res.items()}, file=sys.stderr)
    return {c: float(np.mean(v)) for c, v in res.items()}


KEYS = {"paracetamol": "paracetamol_mass_fraction_pct", "chloroacetanilide": "chloroacetanilide_mass_fraction_pct",
        "aminophenol": "aminophenol_mass_fraction_pct", "acetic_acid": "acetic_acid_mass_fraction_pct"}

if __name__ == "__main__":
    r = analyze(sys.argv[1], verbose=True)
    out = {KEYS[k]: round(max(v, 0.0) if k != "paracetamol" else v, 4) for k, v in r.items()}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
