#!/usr/bin/env python3
"""Reference analysis: python3 analyze.py DATA_DIR OUT_JSON

Per-element detector response (Gaussian + exponential tail + shelf + Si
escape) fitted on each element's own thin-film standard; substrate blanks as
raw count templates with their variance in the weights; exact compound-Poisson
pile-up removal with one pulse-pair time shared by all spectra; live time,
tube current and monitor-interpolated drift; then fits of every filter.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import os, sys, csv, json, datetime
import numpy as np
from scipy.special import erfc
from scipy.optimize import least_squares

LINE_E = {
    'P': [[2.0137, 2.0127], [2.1391]], 'Cl': [[2.6224, 2.6208], [2.8156]],
    'K': [[3.3138, 3.3111], [3.5896]], 'Ca': [[3.6917, 3.6881], [4.0127]],
    'Ti': [[4.5109, 4.5049], [4.9318]], 'V': [[4.9522, 4.9446], [5.4273]],
    'Cr': [[5.4147, 5.4055], [5.9467]], 'Mn': [[5.8988, 5.8877], [6.4905]],
    'Fe': [[6.4038, 6.3908], [7.0580]], 'Co': [[6.9303, 6.9153], [7.6494]],
    'Ni': [[7.4782, 7.4609], [8.2647]], 'Cu': [[8.0478, 8.0278], [8.9053]],
    'Zn': [[8.6389, 8.6158], [9.5720]], 'Ga': [[9.2517, 9.2248], [10.2642], [10.3664]],
    'As': [[10.5437, 10.5080], [11.7262], [11.8643]], 'Se': [[11.2224, 11.1814], [12.4959], [12.6520]],
    'Br': [[11.9242, 11.8776], [13.2914], [13.4695]], 'Sr': [[14.1650, 14.0979], [15.8357], [16.0846]],
    'Cs': [[3.7950], [4.2865, 4.2722], [4.6198, 4.6494], [4.7167], [4.9358], [5.2804]],
    'Ba': [[3.9541], [4.4663, 4.4513], [4.8275, 4.8521], [4.9262], [5.1565], [5.5311]],
    'Pb': [[9.1845], [10.5515, 10.4495], [11.3493], [12.3067], [12.6137, 12.6226], [12.7944],
           [14.7644], [15.0973], [15.2163]],
}
SUB_W = {2: [1.0, 0.507]}
PAIR_W = {('Cs', 1): [1, .11], ('Cs', 2): [1, .088], ('Ba', 1): [1, .11], ('Ba', 2): [1, .086],
          ('Pb', 1): [1, .112], ('Pb', 4): [1, .417]}
ELS = ['K', 'Ca', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'As', 'Se', 'Br', 'Sr', 'Ba', 'Pb']
OWN_STD = {'Ga': 'STD-GaP', 'Cs': 'STD-CsCl', 'Cl': 'STD-KCl'}
LO, HI = 1.25, 30.0
ESC = (1.7398, 1.8359)

def parse(path):
    txt = open(path, errors='replace').read().replace('\r', '')
    head, body = txt.split('<<DATA>>', 1)
    N = np.array(body.split('<<END>>')[0].split(), dtype=float)
    kv = dict(l.split(' - ', 1) for l in head.splitlines() if ' - ' in l)
    return dict(N=N, LT=float(kv['LIVE_TIME']), RT=float(kv['REAL_TIME']),
                start=datetime.datetime.strptime(kv['START_TIME'].strip(), '%m/%d/%Y %H:%M:%S'))

def weights(grp_i, el, n):
    return PAIR_W.get((el, grp_i), SUB_W.get(n, [1.0] * n))[:n]

def peak(x, E0, sig, t, b, s, f):
    """unit-area line: Gaussian + exp tail + flat shelf, escape pair."""
    d = x - E0
    g = np.exp(-0.5 * (d / sig) ** 2) / (2.5066282746 * sig)
    a = np.minimum(d / b + sig * sig / (2 * b * b), 60)
    tl = np.exp(a) * erfc((d / sig + sig / b) / 1.41421356) / (2 * b)
    sh = erfc(d / (1.41421356 * sig)) / (2 * E0)
    p = (1 - t - s) * g + t * tl + s * sh
    if E0 > 1.84 and f > 0:
        e = 0.0
        for de, w in zip(ESC, (0.88, 0.12)):
            se = np.sqrt(max(sig ** 2 - 0.421e-3 * de, 1e-6))
            e = e + w * np.exp(-0.5 * ((d + de) / se) ** 2) / (2.5066282746 * se)
        p = (1 - f) * p + f * e
    return p

def sigma(E, noise2):
    return np.sqrt(np.maximum(noise2 + 0.421 * E * 1000, 100)) / 1000

def element_cols(el, x, g, noise2, par):
    t, b, s, f = par
    cols = []
    for gi, grp in enumerate(LINE_E[el]):
        w = weights(gi, el, len(grp))
        c = sum(wi * peak(x, E, sigma(E, noise2), t, b, s, f) for E, wi in zip(grp, w)) / sum(w) * g
        cols.append(c)
    return cols

def depile(N, LT, off, g, tau):
    """Remove pulse pile-up exactly for compound-Poisson pile-up: every recorded
    event is 1+K photons with K ~ Poisson(lam), lam = R tau; each added photon
    shifts the event by offset/gain channels.  Solved in Fourier space.
    Returns (single-photon counts per channel, lam)."""
    n = len(N)
    tot = N.sum(); rec = tot / LT
    lam = tau * rec / (1 - tau * rec)
    So = np.fft.rfft(N / tot, 4 * n)
    ph = np.exp(-2j * np.pi * np.fft.rfftfreq(4 * n) * (off / g))
    S = So.copy()
    for _ in range(40):
        S = So * np.exp(lam) * np.exp(-lam * S * ph)
    s = np.fft.irfft(S, 4 * n)[:n]
    return tot * np.exp(-lam) * s, lam

def lsq(A, y, w):
    Aw = A * w[:, None]; sc = np.sqrt((Aw ** 2).sum(0)) + 1e-300
    c = np.linalg.lstsq(Aw / sc, y * w, rcond=None)[0] / sc
    return c

class Spec:
    def __init__(self, d, row):
        self.__dict__.update(d)
        self.id = row['sample_id']; self.type = row['type'].strip().lower()
        self.sub = row['substrate'].strip(); self.uA = float(row['tube_uA'])
        ch = np.arange(len(self.N)); xn = -0.02 + 0.01 * ch
        self.m = (xn > LO) & (xn < HI); self.ch = ch[self.m]
        self.y = self.N[self.m]

def blank_counts(blanks, cals):
    """raw blank density per keV per unit flux, with its variance."""
    xs = [off + g * np.arange(len(B.N)) for B, (off, g) in zip(blanks, cals)]
    def f(x):
        v = np.zeros_like(x); var = np.zeros_like(x)
        for B, xx, (off, g) in zip(blanks, xs, cals):
            fl = B.uA * B.LT
            v += np.interp(x, xx, B.N) / g / fl
            var += np.interp(x, xx, B.N) / (g * fl) ** 2
        k = len(blanks)
        return v / k, var / k ** 2
    return f

def blank_cal(B):
    """calibrate blank on Rh K Rayleigh lines plus instrument Cu K-alpha"""
    xn = -0.02 + 0.01 * np.arange(len(B.N))
    W = [(19.9, 20.6, [20.2161, 20.0737], [1, .51]), (22.4, 23.1, [22.7236], [1]),
         (7.8, 8.3, [8.0478, 8.0278], [1, .507]), (6.15, 6.65, [6.4038, 6.3908], [1, .507])]
    def r(p):
        off, g = p; out = []
        for lo, hi, Es, ws in W:
            m = (xn > lo) & (xn < hi); x = off + g * np.arange(len(B.N))[m]
            pk = sum(w * peak(x, E, sigma(E, 900), .02, .08, .003, 0) for E, w in zip(Es, ws))
            A = np.array([pk, np.ones_like(x), x - x.mean()]).T
            wt = 1 / np.sqrt(B.N[m] + 1); c = lsq(A, B.N[m], wt)
            out.append((A @ c - B.N[m]) * wt)
        return np.concatenate(out)
    return least_squares(r, [-0.02, 0.01], x_scale=[0.005, 1e-5], diff_step=1e-4).x

def model(S, els_par, p, tau, bgf, ret=False):
    off, g, noise2 = p
    x = off + g * S.ch
    cols, labels = [], []
    for el, par in els_par:
        cc = element_cols(el, x, g, noise2, par)
        cols += cc; labels += [(el, i) for i in range(len(cc))]
    b, bvar = bgf(x)
    fl = S.uA * S.LT
    u = x / 20
    cols += [b * g * fl, b * g * fl * u, b * g * fl * u * u]
    A = np.array(cols).T
    key = (round(off, 7), round(g, 10), tau)
    if getattr(S, '_dk', None) != key:
        P, lam = depile(S.N, S.LT, off, g, tau)
        S._dk, S._P, S.lam = key, P[S.m], lam
    var = S.y + 1 + bvar * (g * fl) ** 2
    w = 1 / np.sqrt(var)
    c = lsq(A, S._P, w)
    r = (A @ c - S._P) * w
    if ret:
        return c, labels, float(np.sum(r ** 2) / len(r))
    return r

def merge_groups(el, c, labels):
    v = {gi: c[k] for k, (e, gi) in enumerate(labels) if e == el}
    return v

def main(dd, out):
    rows = list(csv.DictReader(open(os.path.join(dd, 'run_log.csv'))))
    specs = [Spec(parse(os.path.join(dd, r['file'])), r) for r in rows]
    cert = {}
    for r in csv.DictReader(open(os.path.join(dd, 'standards_certificate.csv'))):
        cert.setdefault(r['standard_id'], {})[r['element']] = float(r['areal_density_ng_per_cm2'])
    t0 = min(s.start for s in specs)
    for s in specs:
        s.t = (s.start - t0).total_seconds() + s.RT / 2
    bl = {sub: [s for s in specs if s.type == 'blank' and s.sub == sub] for sub in
          set(s.sub for s in specs if s.type == 'blank')}
    bgf = {sub: blank_counts(L, [blank_cal(B) for B in L]) for sub, L in bl.items()}
    stds = [s for s in specs if s.type == 'standard']

    # --- per-standard fits with per-element response parameters, tau shared ---
    P0 = [0.03, 0.06, 0.004, 0.02]
    def std_pack(tau):
        res = {}
        for S in stds:
            els = list(cert[S.id])
            def rr(q):
                ep = [(el, q[3 + 4 * i: 7 + 4 * i]) for i, el in enumerate(els)]
                return model(S, ep, q[:3], tau, bgf[S.sub])
            q0 = [-0.02, 0.01, 1000] + P0 * len(els)
            lo = [-0.1, 0.0095, 100] + [0, 0.005, 0, 0] * len(els)
            hi = [0.1, 0.0105, 4000] + [0.3, 0.5, 0.05, 0.3] * len(els)
            if hasattr(S, 'q'): q0 = S.q
            r = least_squares(rr, q0, bounds=(lo, hi),
                              x_scale=[0.003, 1e-5, 50] + [0.01, 0.01, 0.001, 0.005] * len(els))
            S.q = r.x; res[S.id] = r
        return res
    tau = 3e-7
    for _ in range(2):
        std_pack(tau)
        # refine tau on the highest-rate standards
        hi_rate = sorted(stds, key=lambda S: -S.N.sum() / S.LT)[:6]
        def tr(tq):
            out = []
            for S in hi_rate:
                els = list(cert[S.id])
                ep = [(el, S.q[3 + 4 * i: 7 + 4 * i]) for i, el in enumerate(els)]
                out.append(model(S, ep, S.q[:3], tq[0], bgf[S.sub]))
            return np.concatenate(out)
        tau = float(least_squares(tr, [tau], x_scale=[1e-7]).x[0])
    elpar = {}
    for S in stds:
        for i, el in enumerate(cert[S.id]):
            if el in OWN_STD and OWN_STD[el] != S.id: continue
            elpar[el] = S.q[3 + 4 * i: 7 + 4 * i]

    def norm(S):
        # single-photon counts = photon rate * LT * exp(-lam) / (1 + lam)
        rec = S.N.sum() / S.LT; lam = tau * rec / (1 - tau * rec)
        return S.LT * np.exp(-lam) / (1 + lam) * S.uA

    def fit_unknown(S, els):
        ep = lambda q: [(el, elpar[el]) for el in els]
        rr = lambda q: model(S, ep(q), q, tau, bgf[S.sub])
        q = least_squares(rr, [-0.02, 0.01, 1100], x_scale=[0.003, 1e-5, 50],
                          bounds=([-0.1, 0.0095, 100], [0.1, 0.0105, 4000])).x
        c, lab, chi = model(S, ep(q), q, tau, bgf[S.sub], ret=True)
        tot = {}
        for k, (el, gi) in enumerate(lab):
            tot[el] = tot.get(el, 0) + c[k]
        return tot, chi

    # pattern: within-element group ratios fixed to the standard
    pat = {}
    for S in stds:
        els = list(cert[S.id])
        ep = [(el, S.q[3 + 4 * i: 7 + 4 * i]) for i, el in enumerate(els)]
        c, lab, chi = model(S, ep, S.q[:3], tau, bgf[S.sub], ret=True)
        S.c, S.lab = c, lab
        for el in els:
            if el in OWN_STD and OWN_STD[el] != S.id: continue
            v = merge_groups(el, c, lab); tot = sum(v.values())
            pat[el] = {gi: a / tot for gi, a in v.items()}
    # rebuild element columns as single pattern columns
    global element_cols
    _ec = element_cols
    def element_cols(el, x, g, noise2, par):
        cc = _ec(el, x, g, noise2, par)
        if el in pat:
            return [sum(pat[el][i] * cc[i] for i in range(len(cc)))]
        return cc

    qcs = [s for s in specs if s.type == 'qc']
    qrate = []
    for S in qcs:
        tot, chi = fit_unknown(S, ['Ti', 'Fe', 'Zn', 'Pb'])
        qrate.append([tot[e] / norm(S) for e in ['Ti', 'Fe', 'Zn', 'Pb']])
    qrate = np.array(qrate); qrate = qrate / qrate.mean(0)
    qd = qrate.mean(1); qt = np.array([S.t for S in qcs])
    D = lambda t: float(np.interp(t, qt, qd))   # piecewise-linear, flat outside

    sens = {}
    for S in stds:
        for el in cert[S.id]:
            if el in OWN_STD and OWN_STD[el] != S.id: continue
            tot = sum(merge_groups(el, S.c, S.lab).values())
            sens[el] = tot / norm(S) / D(S.t) / cert[S.id][el]
    out_d = {}
    for S in specs:
        if S.type != 'sample': continue
        tot, chi = fit_unknown(S, ELS)
        out_d[S.id] = {el: round(float(tot[el] / norm(S) / D(S.t) / sens[el]), 4)
                       for el in ['V', 'Co', 'As', 'Pb']}
    json.dump({'filters': out_d}, open(out, 'w'), indent=2)
    if os.environ.get('XRF_DEBUG'):
        print('tau', tau, 'D', qd)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
