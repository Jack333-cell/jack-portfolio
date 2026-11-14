#!/usr/bin/env python3
"""Independent solver: python3 independent_solver.py DATA_DIR OUT_JSON

Structurally different from the reference: one global detector model whose
Gaussian width, tail, tail slope, shelf and escape fractions are smooth
functions of energy fitted jointly to all standards; pile-up as a linear
self-convolution column (pairs + triples of the de-piled spectrum) whose
coefficient gives the pulse-pair time; drift as a straight line fitted to all
monitor measurements.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import os, sys, csv, json, datetime
import numpy as np
from scipy.special import erfc
from scipy.optimize import least_squares


SI_KA, SI_KB = 1.7398, 1.8359
FIT_LO, FIT_HI = 1.25, 30.0

# tabulated emission lines (keV) with approximate relative rates; groups of
# lines closer than ~30 eV are kept with fixed internal ratios
def _k(a1, a2, b1, b2=None):
    g = [[(a1, 1.0), (a2, 0.507)], [(b1, 1.0)]]
    if b2: g.append([(b2, 1.0)])
    return g
GROUPS = {
    'P': _k(2.0137, 2.0127, 2.1391), 'Cl': _k(2.6224, 2.6208, 2.8156),
    'K': _k(3.3138, 3.3111, 3.5896), 'Ca': _k(3.6917, 3.6881, 4.0127),
    'Ti': _k(4.5109, 4.5049, 4.9318), 'V': _k(4.9522, 4.9446, 5.4273),
    'Cr': _k(5.4147, 5.4055, 5.9467), 'Mn': _k(5.8988, 5.8877, 6.4905),
    'Fe': _k(6.4038, 6.3908, 7.0580), 'Co': _k(6.9303, 6.9153, 7.6494),
    'Ni': _k(7.4782, 7.4609, 8.2647), 'Cu': _k(8.0478, 8.0278, 8.9053),
    'Zn': _k(8.6389, 8.6158, 9.5720), 'Ga': _k(9.2517, 9.2248, 10.2642, 10.3664),
    'As': _k(10.5437, 10.5080, 11.7262, 11.8643), 'Se': _k(11.2224, 11.1814, 12.4959, 12.6520),
    'Br': _k(11.9242, 11.8776, 13.2914, 13.4695), 'Sr': _k(14.1650, 14.0979, 15.8357, 16.0846),
    'Cs': [[(3.7950, 1)], [(4.2865, 1), (4.2722, .11)], [(4.6198, 1), (4.6494, .088)],
           [(4.7167, 1)], [(4.9358, 1)], [(5.2804, 1)]],
    'Ba': [[(3.9541, 1)], [(4.4663, 1), (4.4513, .11)], [(4.8275, 1), (4.8521, .086)],
           [(4.9262, 1)], [(5.1565, 1)], [(5.5311, 1)]],
    'Pb': [[(9.1845, 1)], [(10.5515, 1), (10.4495, .112)], [(11.3493, 1)], [(12.3067, 1)],
           [(12.6137, 1), (12.6226, .417)], [(12.7944, 1)], [(14.7644, 1)],
           [(15.0973, 1)], [(15.2163, 1)]],
}
SAMPLE_ELS = ['K', 'Ca', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
              'As', 'Se', 'Br', 'Sr', 'Ba', 'Pb']
QC_ELS = ['Ti', 'Fe', 'Zn', 'Pb']
BG_PEAKS = [(20.2161, 1.0), (20.0737, .51), (22.7236, .26), (2.6966, 1.0),
            (6.4038, 1.0), (6.3908, .507), (7.0580, .206), (7.4782, 1.0), (7.4609, .507),
            (8.2647, .208), (8.0478, 1.0), (8.0278, .507), (8.9053, .203)]

# ---------------- I/O ----------------
def read_mca(path):
    with open(path, errors='replace') as f:
        txt = f.read().replace('\r', '')
    hdr, rest = txt.split('<<DATA>>', 1)
    data = rest.split('<<END>>', 1)[0]
    counts = np.array([float(v) for v in data.split()], float)
    meta = {}
    for line in hdr.splitlines():
        if ' - ' in line:
            k, v = line.split(' - ', 1); meta[k.strip()] = v.strip()
    st = datetime.datetime.strptime(meta['START_TIME'], '%m/%d/%Y %H:%M:%S')
    return dict(N=counts, LT=float(meta['LIVE_TIME']), RT=float(meta['REAL_TIME']), start=st)

def load(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir, 'run_log.csv'))))
    cert = {}
    for r in csv.DictReader(open(os.path.join(data_dir, 'standards_certificate.csv'))):
        cert.setdefault(r['standard_id'], {})[r['element']] = float(r['areal_density_ng_per_cm2'])
    specs = []
    for r in rows:
        s = read_mca(os.path.join(data_dir, r['file']))
        s.update(id=r['sample_id'], type=r['type'].strip().lower(), sub=r['substrate'].strip(),
                 uA=float(r['tube_uA']), pos=int(r['position']))
        specs.append(s)
    t0 = min(s['start'] for s in specs)
    for s in specs:
        s['t'] = ((s['start'] - t0).total_seconds() + s['RT'] / 2) / 3600.0
    return specs, cert

# ---------------- detector model ----------------
TH_NAMES = ['n2', 'fano', 't0', 't1', 'tl', 'b0', 'b1', 's0', 'sg', 'e0', 'e1']
TH0 = np.array([900., 0.42, 0.02, 0.04, 2.0, 0.025, 0.009, 0.004, 0.6, 0.05, 2.0])

def shapes(x, E0, th, extra2):
    n2, fano, t0, t1, tl, b0, b1, s0, sg, e0, e1 = th
    E0 = np.asarray(E0, float)[:, None]
    def sig(E): return np.sqrt(np.maximum(n2 + fano * E * 1000 + extra2, 50.0)) / 1000
    s = sig(E0)
    t = t0 + t1 * np.exp(-E0 / tl); b = b0 + b1 * E0
    sh = s0 * (4.0 / E0) ** sg
    fe = np.where(E0 > 1.84, e0 * (E0 / 2) ** -e1, 0.0)
    d = x[None, :] - E0
    g = np.exp(-0.5 * (d / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    arg = np.minimum(d / b + s * s / (2 * b * b), 50)
    tail = 0.5 / b * np.exp(arg) * erfc((d / s + s / b) / np.sqrt(2))
    shelf = 0.5 * erfc(d / (np.sqrt(2) * s)) / E0
    prim = (1 - t - sh) * g + t * tail + sh * shelf
    Ea, Eb = E0 - SI_KA, E0 - SI_KB
    sa, sb = sig(np.maximum(Ea, .1)), sig(np.maximum(Eb, .1))
    esc = 0.88 * np.exp(-0.5 * ((x - Ea) / sa) ** 2) / (np.sqrt(2 * np.pi) * sa) + \
          0.12 * np.exp(-0.5 * ((x - Eb) / sb) ** 2) / (np.sqrt(2 * np.pi) * sb)
    return (1 - fe) * prim + fe * esc

def group_shape(x, grp, th, extra2, g):
    E = [e for e, _ in grp]; w = np.array([r for _, r in grp]); w = w / w.sum()
    return (w[:, None] * shapes(x, E, th, extra2)).sum(0) * g

def _conv_e(N, off, g, k=2):
    """k-fold self-convolution with the (k-1)*offset/gain channel shift."""
    n = len(N)
    F = np.fft.rfft(N, 4 * n)
    ph = np.exp(-2j * np.pi * np.fft.rfftfreq(4 * n) * (off / g) * (k - 1))
    return np.maximum(np.fft.irfft(F ** k * ph, 4 * n)[:n], 0)

TAU0 = [2.0e-7]
_CC = {}
def selfconv(N, off, g, LT=1.0):
    key = (id(N), round(off, 4), round(g, 8), TAU0[0])
    if key not in _CC:
        _CC[key] = _selfconv(N, off, g, LT)
    return _CC[key]

def _selfconv(N, off, g, LT=1.0):
    """Pile-up column: pairs + triples of the de-piled spectrum (first-order
    de-piling with the current pulse-pair time), scaled so coefficient = tau/LT."""
    tau = TAU0[0]
    P = N.copy()
    for _ in range(3):
        c2 = _conv_e(P, off, g)
        P = N - tau / LT * c2
    c2 = _conv_e(P, off, g); c3 = _conv_e(P, off, g, 3)
    return c2 + 0.5 * tau / LT * c3

def true_rate(S):
    """Input rate R from observed counts: sum N/LT = R - tau R^2 (tau later)."""
    return S['N'].sum() / S['LT']

# ---------------- blanks ----------------
def calibrate_blank(B, th):
    """Energy calibration of a blank from windowed fits of its discrete lines."""
    N = B['N']; ch = np.arange(len(N)); xn = -0.02 + 0.01 * ch
    wins = [(2.45, 2.95, [(2.6966, 1)]),
            (6.05, 7.30, [(6.4038, 1), (6.3908, .507), (7.0580, .206)]),
            (7.25, 7.75, [(7.4782, 1), (7.4609, .507)]),
            (7.80, 9.15, [(8.0478, 1), (8.0278, .507), (8.9053, .203)]),
            (19.85, 20.55, [(20.2161, 1), (20.0737, .51)]),
            (22.45, 23.10, [(22.7236, 1)])]
    def res(p):
        off, g = p; out = []
        for lo, hi, grp in wins:
            m = (xn > lo) & (xn < hi); x = off + g * ch[m]
            u = (x - x.mean())
            A = np.array([group_shape(x, grp, th, 0.0, g), np.ones_like(x), u, u * u]).T
            w = 1 / np.sqrt(N[m] + 1)
            Aw = A * w[:, None]; sc = np.sqrt((Aw ** 2).sum(0)) + 1e-300
            c, *_ = np.linalg.lstsq(Aw / sc, N[m] * w, rcond=None)
            out.append(Aw / sc @ c - N[m] * w)
        return np.concatenate(out)
    r = least_squares(res, [-0.02, 0.01], x_scale=[0.005, 1e-5], diff_step=1e-4)
    return r.x

def blank_template(blanks, cals, flux, th=None):
    """Mean blank density per keV normalised to unit flux (raw counts)."""
    xs, ys = [], []
    for B, (off, g) in zip(blanks, cals):
        x = off + g * np.arange(len(B['N']))
        ys.append(B['N'] / g / flux(B)); xs.append(x)
    xg = xs[0]
    y = np.mean([np.interp(xg, x, yy) for x, yy in zip(xs, ys)], axis=0)
    return lambda x: np.interp(x, xg, y)

# ---------------- spectrum fit ----------------
class Fitter:
    def __init__(self, S, comps, bgfun, th):
        self.S, self.comps, self.bgfun, self.th = S, comps, bgfun, th
        self.ch = np.arange(len(S['N']))
        self.N = S['N']
        self.w = 1 / np.sqrt(self.N + 1.0)

    def design(self, off, g, extra2, th=None):
        th = self.th if th is None else th
        x = off + g * self.ch
        xn = -0.02 + 0.01 * self.ch
        m = (xn > FIT_LO) & (xn < FIT_HI)
        xm = x[m]
        cols = [sum(group_shape(xm, grp, th, extra2, g) * r for grp, r in comp)
                for comp in self.comps]
        bg = self.bgfun(xm) * g
        u = xm / 20
        cols += [bg, bg * u, bg * u * u]
        cols.append(selfconv(self.N, off, g, self.S['LT'])[m])
        return m, np.array(cols).T

    def solve(self, p, th=None):
        m, A = self.design(*p, th=th)
        w = self.w[m]
        Aw = A * w[:, None]
        sc = np.sqrt((Aw ** 2).sum(0)) + 1e-300
        c, *_ = np.linalg.lstsq(Aw / sc, self.N[m] * w, rcond=None)
        return m, A, c / sc

    def resid(self, p, th=None):
        m, A, c = self.solve(p, th)
        return (A @ c - self.N[m]) * self.w[m]

    def fit(self, p0, extra_free=True):
        if extra_free:
            f = lambda p: self.resid(p)
            r = least_squares(f, p0, x_scale=[0.003, 1e-5, 50], diff_step=[1e-3, 1e-5, 1e-2],
                              bounds=([-0.1, 0.0095, -400], [0.1, 0.0105, 3000]))
        else:
            f = lambda p: self.resid([p[0], p[1], p0[2]])
            r = least_squares(f, p0[:2], x_scale=[0.003, 1e-5], diff_step=[1e-3, 1e-5])
            r.x = np.array([r.x[0], r.x[1], p0[2]])
        self.p = r.x
        m, A, c = self.solve(self.p)
        self.c = c
        self.chi2 = float(np.sum(((A @ c - self.N[m]) * self.w[m]) ** 2) / m.sum())
        return self

def std_components(cert_entry):
    comps, labels = [], []
    for el in cert_entry:
        for gi, grp in enumerate(GROUPS[el]):
            comps.append([(grp, 1.0)]); labels.append((el, gi))
    return comps, labels

# ---------------- main ----------------
def main(data_dir, out_json):
    specs, cert = load(data_dir)
    stds = [s for s in specs if s['type'] == 'standard']
    blanks = {sub: [s for s in specs if s['type'] == 'blank' and s['sub'] == sub]
              for sub in set(s['sub'] for s in specs if s['type'] == 'blank')}
    qcs = [s for s in specs if s['type'] == 'qc']
    samples = [s for s in specs if s['type'] == 'sample']

    th = TH0.copy()
    flux0 = lambda S: S['uA'] * S['LT']
    bcal = {sub: [calibrate_blank(B, th) for B in L] for sub, L in blanks.items()}
    bgf = {sub: blank_template(blanks[sub], bcal[sub], flux0) for sub in blanks}
    def bg_for(S):
        f = bgf[S['sub']]; fl = flux0(S)
        return lambda x: f(x) * fl

    # ---- stage A: global detector parameters from the standards ----
    fits = []
    for S in stds:
        comps, labels = std_components(cert[S['id']])
        F = Fitter(S, comps, bg_for(S), th)
        F.labels = labels
        F.fit([-0.02, 0.01, 7.0 * true_rate(S) / 1000])
        fits.append(F)
    cal = np.array([F.p for F in fits])
    for it in range(2):
        def gres(q):
            thq = q[:11]
            out = []
            for i, F in enumerate(fits):
                out.append(F.resid([q[11 + 3 * i], q[12 + 3 * i], q[13 + 3 * i]], thq))
            return np.concatenate(out)
        q0 = np.concatenate([th, cal.ravel()])
        lo = [100, 0.2, 0, 0, 0.5, 0.005, 0, 0, 0, 0, 0.5] + [-0.1, 0.0095, -500] * len(fits)
        hi = [3000, 0.8, 0.2, 0.3, 8, 0.2, 0.05, 0.05, 3, 0.3, 5] + [0.1, 0.0105, 3000] * len(fits)
        q0 = np.clip(q0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        xs = np.concatenate([[50, .02, .003, .005, .2, .003, .001, .0005, .1, .005, .1],
                             np.tile([0.003, 1e-5, 50], len(fits))])
        r = least_squares(gres, q0, bounds=(lo, hi), x_scale=xs, max_nfev=60)
        th = r.x[:11]; cal = r.x[11:].reshape(-1, 3)
        for F, p in zip(fits, cal):
            F.th = th; F.p = p
        bcal = {sub: [calibrate_blank(B, th) for B in L] for sub, L in blanks.items()}
        bgf = {sub: blank_template(blanks[sub], bcal[sub], flux0) for sub in blanks}
        for F, S in zip(fits, stds):
            F.bgfun = bg_for(S)
            F.fit(F.p)

    # pile-up constant from the per-spectrum self-convolution coefficients
    def tau_est(F):
        return F.c[-1] * F.S['LT']   # coefficient of conv(N) = tau / LT
    taus = np.array([tau_est(F) for F in fits]); Rs = np.array([true_rate(F.S) for F in fits])

    # ---- stage B: QC and samples (detector model fixed) ----
    def fit_unknown(S, els):
        comps = []
        for el in els:
            comps.append(LINEPAT[el])
        F = Fitter(S, comps, bg_for(S), th)
        F.fit([-0.02, 0.01, 7.0 * true_rate(S) / 1000])
        return F

    # element line patterns from standards
    pat = {}
    for F in fits:
        for (el, gi), c in zip(F.labels, F.c):
            pat.setdefault(el, {}).setdefault(gi, []).append(c)
    LINEPAT = {}
    for el, d in pat.items():
        tot = None
        rel = {}
        for F in fits:
            if el not in cert[F.S['id']]: continue
            cs = [c for (e, gi), c in zip(F.labels, F.c) if e == el]
            s = sum(cs)
            for (e, gi), c in zip([l for l in F.labels if l[0] == el], cs):
                rel.setdefault(gi, []).append((c / s, s))
        LINEPAT[el] = [(GROUPS[el][gi], np.average([a for a, _ in v], weights=[b for _, b in v]))
                       for gi, v in rel.items()]

    qfits = [fit_unknown(S, QC_ELS) for S in qcs]
    sfits = [fit_unknown(S, SAMPLE_ELS) for S in samples]
    allt = np.concatenate([taus, [tau_est(F) for F in qfits + sfits]])
    allR = np.concatenate([Rs, [true_rate(F.S) for F in qfits + sfits]])
    wts = allR ** 2
    tau = float(np.sum(wts * allt) / np.sum(wts))
    TAU0[0] = tau
    qfits = [fit_unknown(S, QC_ELS) for S in qcs]
    sfits = [fit_unknown(S, SAMPLE_ELS) for S in samples]
    if os.environ.get('XRF_DEBUG'): print('taus', np.round(allt*1e7,2), np.round(allR))

    def prim_rate(F, k):
        S = F.S
        rec = true_rate(S); lam = tau * rec / (1 - tau * rec)
        return F.c[k] / (S['LT'] * np.exp(-lam) / (1 + lam))

    # drift from the monitor: rate_e(t) = A_e (1 + d t)
    qt = np.array([F.S['t'] for F in qfits])
    rates = np.array([[prim_rate(F, k) / F.S['uA'] for k in range(len(QC_ELS))] for F in qfits])
    def dres(p):
        d = p[0]; A = p[1:]
        return ((A[None, :] * (1 + d * qt[:, None])) / rates - 1).ravel()
    dp = least_squares(dres, np.concatenate([[0.0], rates.mean(0)])).x
    D = lambda t: 1 + dp[0] * t

    # sensitivities
    sens = {}
    for F in fits:
        S = F.S
        tot = {}
        for (el, gi), k in zip(F.labels, range(len(F.labels))):
            tot[el] = tot.get(el, 0) + prim_rate(F, k)
        for el, v in tot.items():
            sens.setdefault(el, []).append(v / (cert[S['id']][el] * S['uA'] * D(S['t'])))
    sens = {el: float(np.mean(v)) for el, v in sens.items()}
    # pattern normalisation: LINEPAT weights sum to 1, so amplitude = total counts of element

    out = {}
    for F in sfits:
        S = F.S
        res = {}
        for el in ['V', 'Co', 'As', 'Pb']:
            k = SAMPLE_ELS.index(el)
            res[el] = round(float(prim_rate(F, k) / (sens[el] * S['uA'] * D(S['t']))), 4)
        out[S['id']] = res
    with open(out_json, 'w') as f:
        json.dump({'filters': out}, f, indent=2)
    if os.environ.get('XRF_DEBUG'):
        print('theta', dict(zip(TH_NAMES, np.round(th, 4))))
        print('tau', tau, 'drift', dp[0], 'chi2 std', [round(F.chi2, 2) for F in fits])
        print('chi2 samples', [round(F.chi2, 2) for F in sfits], 'qc', [round(F.chi2, 2) for F in qfits])

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
