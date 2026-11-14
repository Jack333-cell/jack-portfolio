#!/usr/bin/env python3
"""Reference solution, stage 2: full-spectrum refinement of the H-Y spectra.

Stage 1 (analyze_lines.py, line-list analysis) assigns the 1-0, 2-1, 2-0 and
3-1 bands and provides starting values for every parameter.  This stage fits
a complete model spectrum - every H-Y line of the four bands as a Voigt profile
(Doppler width from the fitted temperature, common Lorentz width), the
reference-gas lines, a Legendre baseline and the etalon fringe - directly to
both raw spectra by nonlinear least squares, so every quantity is estimated
from the full line profiles (precision close to the Cramer-Rao bound).
Baseline coefficients and reference-gas line areas enter linearly and are
solved exactly at every step (variable projection); impurity lines are removed
by iterative masking of residual outliers.

Usage: python3 refine_global.py DATA_DIR SEED_JSON OUT_JSON
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

DATA = sys.argv[1] if len(sys.argv) > 1 else '/app/data'
SEED = sys.argv[2] if len(sys.argv) > 2 else '/tmp/hy_seed.json'
OUT = sys.argv[3] if len(sys.argv) > 3 else '/app/results.json'
t0 = time.time()

h = 6.62607015e-34; c = 299792458.0; u = 1.66053906660e-27
kB = 1.380649e-23; c2 = 1.438776877
mH, mYA, mYB = 1.00782503, 78.9183376, 80.9162897
MU = {'A': mH * mYA / (mH + mYA), 'B': mH * mYB / (mH + mYB)}
MASS = {'A': mH + mYA, 'B': mH + mYB}
RHO = {'A': 1.0, 'B': np.sqrt(MU['A'] / MU['B'])}
JMAX = 27
HALF = 6.0            # Voigt evaluation half-window, cm^-1 (far wings go into the baseline)


def log(*a):
    print(f'[{time.time() - t0:7.1f}s]', *a, file=sys.stderr, flush=True)


def load(fn):
    d = np.loadtxt(fn, delimiter=',', skiprows=1)
    return d[:, 0], d[:, 1]


xr, yr = {}, {}
xr['f'], yr['f'] = load(f'{DATA}/fundamental.csv')
xr['o'], yr['o'] = load(f'{DATA}/overtone.csv')
cal = np.loadtxt(f'{DATA}/cal_lines.csv', skiprows=1)

# ------------------------------------------------------------ calibration
pts = []
for reg in 'fo':
    x, y = xr[reg], yr[reg]
    for t in cal:
        if t < x[0] + 0.5 or t > x[-1] - 0.5:
            continue
        s = np.abs(x - t) < 0.35
        xx, yy = x[s], y[s]

        def mod(p):
            return p[0] + p[1] * (xx - t) + p[2] * voigt_profile(xx - p[3], 0.002, p[4])
        p0 = [np.median(yy), 0.0, max(yy.max() - np.median(yy), 1e-3) * np.pi * 0.04,
              t + 0.03, 0.04]
        try:
            f = least_squares(lambda p: mod(p) - yy, p0,
                              bounds=([-1, -1, 0, t - 0.09, 0.01], [1, 1, 1, t + 0.09, 0.15]))
        except Exception:
            continue
        J = f.jac
        cov = np.linalg.pinv(J.T @ J) * np.mean(f.fun ** 2)
        pts.append((t, f.x[3], np.sqrt(max(cov[3, 3], 1e-12)) + 2e-4))
t_, g_, e_ = map(np.array, zip(*pts))
keep = np.ones(len(t_), bool)
for it in range(6):
    A = np.vstack([np.ones(keep.sum()), t_[keep]]).T
    a_cal, b_cal = np.linalg.lstsq(A / e_[keep, None], g_[keep] / e_[keep], rcond=None)[0]
    z = (g_ - a_cal - b_cal * t_) / e_
    keep = np.abs(z) < 4 * max(1.4826 * np.median(np.abs(z[keep])), 1.0)
log(f'calibration a={a_cal:.5f} b-1={b_cal - 1:.3e} ({keep.sum()}/{len(t_)} reference lines)')
nu = {r: (xr[r] - a_cal) / b_cal for r in 'fo'}
STEP = {r: nu[r][1] - nu[r][0] for r in 'fo'}
CORE_N = {r: int(0.4 / STEP[r]) for r in 'fo'}
NOISE = {}
for r in 'fo':
    NOISE[r] = 1.4826 * np.median(np.abs(np.diff(yr[r], 2))) / np.sqrt(6)
SIG2 = np.mean([NOISE[r] ** 2 for r in 'fo'])
log(f'noise estimate {NOISE}')

# ------------------------------------------------------------ model
BASE = ['we', 'wexe', 'weye', 'Be', 'ae', 'ge', 'De', 'be', 'H', 'T', 'fA',
        'Kf', 'Ko', 'Kh', 'Kq', 'Cf', 'Co', 'Ch', 'Cq', 'gam', 'P']
SCALE = dict(we=1, wexe=1, weye=1e-3, Be=1, ae=0.1, ge=1e-3, De=1e-4, be=1e-6, H=1e-9,
             T=100, fA=1, Kf=1, Ko=1, Kh=1, Kq=1, Cf=0.01, Co=0.01, Ch=0.01, Cq=0.01,
             gam=0.01, P=1)
# (v'', v', strength key, Herman-Wallis key) for each recorded region
REGION_BANDS = {'f': ((0, 1, 'Kf', 'Cf'), (1, 2, 'Kh', 'Ch')),
                'o': ((0, 2, 'Ko', 'Co'), (1, 3, 'Kq', 'Cq'))}


def consts(p, iso):
    r = RHO[iso]
    return dict(we=p['we'] * r, wexe=p['wexe'] * r ** 2, weye=p['weye'] * r ** 3,
                Be=p['Be'] * r ** 2, ae=p['ae'] * r ** 3, ge=p['ge'] * r ** 4,
                De=p['De'] * r ** 4, be=p['be'] * r ** 5, H=p['H'] * r ** 6)


def term(k, v, J):
    """Term value measured from (v=0, J=0)."""
    x = J * (J + 1.0)
    w = v + .5
    G = k['we'] * (w - .5) - k['wexe'] * (w ** 2 - .25) + k['weye'] * (w ** 3 - .125)
    return (G + (k['Be'] - k['ae'] * w + k['ge'] * w ** 2) * x
            - (k['De'] + k['be'] * w) * x ** 2 + k['H'] * x ** 3)


def Qfull(k, T):
    """Rovibrational partition function (v <= 6, J <= 40), zero at (0, 0)."""
    J = np.arange(0, 41)
    return sum(np.sum((2 * J + 1) * np.exp(-c2 * term(k, v, J) / T)) for v in range(7))


def line_list(p, perts=(), jmax=JMAX):
    """Every line of both isotopologues: (positions, strengths, mass, region, J'')."""
    out = []
    for iso in 'AB':
        k = consts(p, iso)
        Q = Qfull(k, p['T'])
        f = p['fA'] if iso == 'A' else 1 - p['fA']
        for reg, bands in REGION_BANDS.items():
            for vl, vu, Kn, Cn in bands:
                K, C = p[Kn], p[Cn]
                Jl = np.arange(0, jmax + 1, dtype=float)
                for br in 'RP':
                    if br == 'R':
                        Ju, m, JL = Jl + 1, Jl + 1, Jl
                    else:
                        Ju, m, JL = Jl[1:] - 1, -Jl[1:], Jl[1:]
                    lower = term(k, vl, JL)
                    S = K * f * np.abs(m) * (1 + C * m) ** 2 * np.exp(-c2 * lower / p['T']) / Q
                    out.append((term(k, vu, Ju) - lower, S, MASS[iso], reg, JL))
    return out


def lines_spectrum(p, perts, reg, jmax=JMAX):
    """Vectorised sum of Voigt profiles on the calibrated grid of region reg."""
    g = nu[reg]
    n_half = int(HALF / STEP[reg])
    offs = np.arange(-n_half, n_half + 1)
    cen, S, sig = [], [], []
    for n0, s_, M, rr, _ in line_list(p, perts, jmax):
        if rr != reg:
            continue
        ok = (s_ > 1e-7) & (n0 > g[0] - HALF) & (n0 < g[-1] + HALF)
        cen.append(n0[ok]); S.append(s_[ok])
        sig.append(n0[ok] * np.sqrt(kB * p['T'] / (M * u * c ** 2)))
    if not cen:
        return np.zeros_like(g)
    cen, S, sig = np.concatenate(cen), np.concatenate(S), np.concatenate(sig)
    i_c = np.round((cen - g[0]) / STEP[reg]).astype(int)
    idx = i_c[:, None] + offs[None, :]
    valid = (idx >= 0) & (idx < g.size)
    idxc = np.clip(idx, 0, g.size - 1)
    dx = g[idxc] - cen[:, None]
    gam = p['gam']
    # wings: Lorentzian + second-order Doppler term (sigma^2/2) L'';
    # exact Voigt in the core, where that expansion is not accurate
    x2g2 = dx ** 2 + gam ** 2
    prof = gam / np.pi / x2g2 * (1 + sig[:, None] ** 2 * (3 * dx ** 2 - gam ** 2) / x2g2 ** 2)
    core = np.abs(offs) <= CORE_N[reg]
    prof[:, core] = voigt_profile(dx[:, core], sig[:, None], gam)
    prof *= S[:, None]
    prof[~valid] = 0.0
    return np.bincount(idxc.ravel(), weights=prof.ravel(), minlength=g.size)


LEG = {}
for reg in 'fo':
    xx = 2 * (nu[reg] - nu[reg][0]) / (nu[reg][-1] - nu[reg][0]) - 1
    LEG[reg] = np.polynomial.legendre.legvander(xx, 12)
CALCOLS = {}


def design(p, reg):
    g = nu[reg]
    cols = [LEG[reg], np.sin(2 * np.pi * g / p['P'])[:, None],
            np.cos(2 * np.pi * g / p['P'])[:, None]]
    for t in cal:
        if g[0] + 0.3 < t < g[-1] - 0.3:
            col = np.zeros_like(g)
            i0, i1 = np.searchsorted(g, [t - HALF, t + HALF])
            col[i0:i1] = voigt_profile(g[i0:i1] - t, 0.002, p['gam'])
            cols.append(col[:, None])
    return np.hstack(cols)


_PROJ = {}


def projector(p, reg, mask):
    """Cached thin QR of the linear (baseline + reference-line) design on mask.

    The linear block depends only on the etalon period P and the Lorentz width,
    so it is rebuilt only when those change (or the mask changes).
    """
    key = (reg, round(p['P'], 12), round(p['gam'], 12), mask.tobytes().__hash__())
    hit = _PROJ.get(key)
    if hit is None:
        X = design(p, reg)
        Qm, Rm = np.linalg.qr(X[mask])
        hit = (X, Qm, Rm)
        if len(_PROJ) >= 4:          # bounded: each entry is ~100 MB
            _PROJ.clear()
        _PROJ[key] = hit
    return hit


class Model:
    def __init__(self, masks=None):
        self.mask = masks or {r: np.ones_like(nu[r], bool) for r in 'fo'}

    def full_resid(self, p, perts, reg, jmax=JMAX):
        r0 = yr[reg] - lines_spectrum(p, perts, reg, jmax)
        m = self.mask[reg]
        X, Qm, Rm = projector(p, reg, m)
        beta = np.linalg.solve(Rm, Qm.T @ r0[m])
        return r0 - X @ beta

    def resid(self, p, perts, jmax=JMAX, regions='fo'):
        return np.concatenate([self.full_resid(p, perts, r, jmax)[self.mask[r]]
                               for r in regions])

    def rss(self, p, perts, regions='fo'):
        return float(np.sum(self.resid(p, perts, regions=regions) ** 2))


def scale_of(n):
    return SCALE[n]


def fit(model, p, free, perts, jmax=JMAX, max_nfev=60, loss='linear'):
    names = list(free)
    v0 = np.array([p[n] / scale_of(n) for n in names])

    def f(v):
        q = dict(p)
        for n, val in zip(names, v):
            q[n] = val * scale_of(n)
        return model.resid(q, perts, jmax)
    r = least_squares(f, v0, method='trf', diff_step=1e-7, max_nfev=max_nfev,
                      x_scale='jac', loss=loss, f_scale=3 * np.sqrt(SIG2))
    q = dict(p)
    for n, val in zip(names, r.x):
        q[n] = val * scale_of(n)
    return q, float(np.sum(r.fun ** 2)), r


def outlier_mask(p, perts, base_masks=None):
    """Mask residual outliers (impurities) at 6 sigma, padded by 0.15 cm^-1."""
    m0 = Model(base_masks)
    masks = {}
    for reg in 'fo':
        r = m0.full_resid(p, perts, reg)
        bad = np.abs(r) > 6 * NOISE[reg]
        k = int(0.15 / STEP[reg])
        bad = np.convolve(bad.astype(float), np.ones(2 * k + 1), 'same') > 0
        masks[reg] = ~bad
    return masks


# ------------------------------------------------------------ refinement from the stage-1 seed
seed = json.load(open(SEED))
perts = []
p = {k: float(seed['params'][k]) for k in BASE}
log(f'seed: T={p["T"]:.1f}, fA={p["fA"]:.4f}, P={p["P"]:.4f}')
masks = outlier_mask(p, perts)
p, rss, _ = fit(Model(masks), p, BASE, perts, max_nfev=40, loss='huber')
for it in range(3):
    masks = outlier_mask(p, perts)
    p, rss, r = fit(Model(masks), p, BASE, perts, max_nfev=80)
    n = sum(int(m.sum()) for m in masks.values())
    log(f'refinement {it}: chi2/N = {rss / SIG2 / n:.4f}')

# ------------------------------------------------------------ outputs
res = {}
for iso in 'AB':
    k = consts(p, iso)

    def Bv(vv):
        return k['Be'] - k['ae'] * (vv + .5) + k['ge'] * (vv + .5) ** 2
    res[f'isotopologue_{iso}'] = dict(
        nu0_fundamental=term(k, 1, 0), nu0_overtone=term(k, 2, 0),
        nu0_hot=term(k, 2, 0) - term(k, 1, 0),
        B0=Bv(0), B1=Bv(1), B2=Bv(2), B3=Bv(3), D0=k['De'] + 0.5 * k['be'],
        omega_e=k['we'], omega_e_x_e=k['wexe'], omega_e_y_e=k['weye'],
        B_e=k['Be'], alpha_e=k['ae'], gamma_e=k['ge'])
res['r_e_angstrom'] = np.sqrt(h / (8 * np.pi ** 2 * c * 100 * MU['A'] * u * p['Be'])) * 1e10
res['fraction_A'] = p['fA']
res['T_rot_K'] = p['T']
res = json.loads(json.dumps(res, default=float))
json.dump(res, open(OUT, 'w'), indent=2)
print(json.dumps(res, indent=2))
log('done')
