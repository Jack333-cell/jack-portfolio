#!/usr/bin/env python3
"""Reference solution, stage 1: line list, assignment, position and intensity fits.

Works from measured line positions and areas; its result seeds the full
line-profile refinement of stage 2 (refine_global.py).  On its own it is also
a complete, less precise solver.

  1. Etalon period; peak detection; joint Voigt fits of each peak cluster on a
     quadratic + etalon local baseline with a common Lorentz width.
  2. Linear wavenumber calibration from the reference-gas lines.
  3. Starting constants from the line list alone (isotope doublets, band gap,
     branch following, lock-in scan), then staged J-by-J assignment of both
     isotopologues in the 1-0 and 2-0 bands with an isotopically combined
     (Born-Oppenheimer) model and robust outlier rejection.
  4. The weak hot bands 2-1 and 3-1 are predicted, assigned from a
     low-threshold line list and added; omega_e y_e and gamma_e are freed.
  5. Line-area fit (all four bands) for T, f_A, K_band, C_band; r_e.

Usage: python3 analyze_lines.py DATA_DIR OUT_JSON [SEED_JSON]
"""
import json
import sys

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import voigt_profile

DATA = sys.argv[1] if len(sys.argv) > 1 else '/app/data'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/app/results.json'
SEED_OUT = sys.argv[3] if len(sys.argv) > 3 else None

h = 6.62607015e-34; c = 299792458.0; u = 1.66053906660e-27
kB = 1.380649e-23; c2 = 1.438776877
mH, mYA, mYB = 1.00782503, 78.9183376, 80.9162897
MU = {'A': mH * mYA / (mH + mYA), 'B': mH * mYB / (mH + mYB)}
RHO = {'A': 1.0, 'B': np.sqrt(MU['A'] / MU['B'])}
M_HY = 0.5 * (mH + mYA + mH + mYB)
EQ = ['we', 'wexe', 'weye', 'Be', 'ae', 'ge', 'De', 'be', 'H']
EQ_SCALE = dict(we=1, wexe=1, weye=1e-3, Be=1, ae=0.1, ge=1e-3, De=1e-4, be=1e-6, H=1e-9)

def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load(fn):
    d = np.loadtxt(fn, delimiter=',', skiprows=1)
    return d[:, 0], d[:, 1]


# ------------------------------------------------------------------ peaks
def etalon_period(x, y):
    """Period of the channel spectrum from a periodogram of line-free points.

    Line-free points are selected by masking +-0.6 cm^-1 around every detected
    line (selecting by absorbance level instead would clip the fringe and
    create a spurious second harmonic).
    """
    from scipy.signal import lombscargle
    step = x[1] - x[0]
    base = median_filter(y, size=int(4.0 / step))
    r = y - base
    sig = 1.4826 * np.median(np.abs(np.diff(r))) / np.sqrt(2)
    idx, _ = find_peaks(r, height=4 * sig, distance=int(0.05 / step))
    free = np.ones_like(x, bool)
    k = int(0.6 / step)
    for i in idx:
        free[max(0, i - k): i + k] = False
    xx, yy = x[free], y[free]
    d = yy - np.polyval(np.polyfit(xx - xx.mean(), yy, 8), xx - xx.mean())
    per = np.linspace(0.6, 5.0, 3000)
    pw = np.concatenate([lombscargle(xx[::4], (d - d.mean())[::4], 2 * np.pi / per[i:i + 250])
                         for i in range(0, len(per), 250)])
    return float(per[np.argmax(pw)])


ETALON_P = None


def extract_peaks(x, y, band, T_guess, gam=None, extra=(), thr=5.0, half=1.0):
    """Fit every peak cluster with Voigt profiles on a quadratic local baseline.

    gam: if given, the common Lorentz half-width is held fixed (the instruction
    states it is the same for all lines), which stabilises weak-line areas.
    extra: additional trial centres (e.g. predicted weak lines) that
    are fitted even if they are below the generic detection threshold.
    """
    step = x[1] - x[0]
    base = median_filter(y, size=int(4.0 / step))
    r = y - base
    sig = 1.4826 * np.median(np.abs(np.diff(r))) / np.sqrt(2)
    idx, _ = find_peaks(r, height=thr * sig, distance=int(0.05 / step), prominence=0.8 * thr * sig)
    pk = list(x[idx])
    targeted = set()
    for e_ in extra:
        if x[0] + 1 < e_ < x[-1] - 1 and min(abs(np.array(pk) - e_)) > 0.08:
            pk.append(e_)
            targeted.add(e_)
    pk = sorted(pk)
    clusters, cur = [], [pk[0]]
    for q in pk[1:]:
        # every peak inside a window is fitted jointly; clusters are capped at
        # 8 peaks (split at the widest gap) to keep the local fits small
        if q - cur[-1] < 1.6 * half:
            cur.append(q)
        else:
            clusters.append(cur)
            cur = [q]
    clusters.append(cur)
    capped = []
    while clusters:
        cl = clusters.pop()
        if len(cl) <= 8:
            capped.append(cl)
        else:
            i = int(np.argmax(np.diff(cl))) + 1
            clusters += [cl[:i], cl[i:]]
    clusters = sorted(capped)
    out = []
    for cl in clusters:
        s = (x > cl[0] - half) & (x < cl[-1] + half)
        xx, yy = x[s], y[s]
        x0 = xx.mean()
        n = len(cl)
        sigD = [c0 * np.sqrt(kB * T_guess / (M_HY * u * c ** 2)) for c0 in cl]
        # local baseline: quadratic + the etalon fringe (global period, local phase)
        se = np.sin(2 * np.pi * xx / ETALON_P)
        ce = np.cos(2 * np.pi * xx / ETALON_P)
        p0 = [np.median(yy), 0.0, 0.0, 0.0, 0.0]
        lb, ub = [-1, -5, -50, -1, -1], [1, 5, 50, 1, 1]
        for c0 in cl:
            j = np.argmin(abs(xx - c0))
            g0 = 0.06 if gam is None else gam      # generic start; width is fitted
            p0 += [c0, max(yy[j] - p0[0], 1e-3) * np.pi * g0, g0]
            dw = 0.15 if c0 in targeted else 0.05     # targeted slots may move further
            if gam is None:
                lb += [c0 - dw, 0, 0.01]
                ub += [c0 + dw, 1, 0.12]
            else:      # width pinned (tiny box keeps the parameter vector uniform)
                lb += [c0 - dw, 0, gam - 1e-9]
                ub += [c0 + dw, 1, gam + 1e-9]
        p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)

        NB = 5

        def model(p):
            m = p[0] + p[1] * (xx - x0) + p[2] * (xx - x0) ** 2 + p[3] * se + p[4] * ce
            for k in range(n):
                c0, a, g = p[NB + 3 * k: NB + 3 + 3 * k]
                m = m + a * voigt_profile(xx - c0, sigD[k], g)
            return m
        f = least_squares(lambda p: model(p) - yy, p0, bounds=(lb, ub))
        J = f.jac
        cov = np.linalg.pinv(J.T @ J) * np.sum(f.fun ** 2) / max(len(yy) - len(p0), 1)
        if gam is not None:     # drop the pinned width columns from the covariance
            keepc = [i for i in range(len(p0)) if not (i >= NB and (i - NB) % 3 == 2)]
            Jr = J[:, keepc]
            covr = np.linalg.pinv(Jr.T @ Jr) * np.sum(f.fun ** 2) / max(len(yy) - len(keepc), 1)
            cov = np.zeros((len(p0), len(p0)))
            cov[np.ix_(keepc, keepc)] = covr
        for k in range(n):
            c0, a, g = f.x[NB + 3 * k: NB + 3 + 3 * k]
            e = np.sqrt(abs(cov[NB + 3 * k, NB + 3 * k]))
            ae = np.sqrt(abs(cov[NB + 1 + 3 * k, NB + 1 + 3 * k]))
            if a < 3 * ae:          # not a significant line (e.g. empty targeted slot)
                continue
            out.append(dict(obs=c0, area=a, width=g, band=band, nblend=n,
                            err=max(e, 5e-5), aerr=ae))
    return out




# ------------------------------------------------------------------ model
BANDS = {'fund': ((0, 1), (1, 2)), 'ot': ((0, 2), (1, 3))}
MAIN = ((0, 1), (0, 2))
HOT = ((1, 2), (1, 3))


def consts(q, iso):
    r = RHO[iso]
    return dict(we=q['we'] * r, wexe=q['wexe'] * r ** 2, weye=q.get('weye', 0.0) * r ** 3,
                Be=q['Be'] * r ** 2, ae=q['ae'] * r ** 3, ge=q.get('ge', 0.0) * r ** 4,
                De=q['De'] * r ** 4, be=q['be'] * r ** 5, H=q['H'] * r ** 6,
                dG3=q.get('dG3', 0.0), dB3=q.get('dB3', 0.0))


def term(k, v, J):
    """Term value measured from (v=0, J=0).  dG3/dB3: temporary v=3 offsets
    used only while the 3-1 hot band is being located."""
    x = J * (J + 1.0)
    w = v + .5
    G = (k['we'] * (w - .5) - k['wexe'] * (w ** 2 - .25) + k['weye'] * (w ** 3 - .125))
    e = (G + (k['Be'] - k['ae'] * w + k['ge'] * w ** 2) * x
         - (k['De'] + k['be'] * w) * x ** 2 + k['H'] * x ** 3)
    if v == 3:
        e = e + k.get('dG3', 0.0) + k.get('dB3', 0.0) * x
    return e


def band_name(vl, vu):
    return 'fund' if vu - vl == 1 else 'ot'


def predict(q, Jmax, bands):
    L = []
    for iso in 'AB':
        k = consts(q, iso)
        for vl, vu in bands:
            for Jl in range(Jmax + 1):
                for br, Ju, m in (('R', Jl + 1, Jl + 1), ('P', Jl - 1, -Jl)):
                    if Ju < 0:
                        continue
                    L.append(dict(iso=iso, vl=vl, v=vu, band=band_name(vl, vu), br=br,
                                  J=Jl, Ju=Ju, m=m,
                                  nu=term(k, vu, Ju) - term(k, vl, Jl)))
    return L


def line_nu(q, l):
    k = consts(q, l['iso'])
    return term(k, l['v'], l['Ju']) - term(k, l['vl'], l['J'])


def sc(n):
    return EQ_SCALE.get(n, 1.0)


def Qfull(k, T):
    """Rovibrational partition function (v <= 6, J <= 40), zero at (0, 0)."""
    J = np.arange(0, 41)
    return sum(np.sum((2 * J + 1) * np.exp(-c2 * term(k, v, J) / T)) for v in range(7))


def isotope_doublet_lines(L):
    """Higher-wavenumber member of each isotope doublet (isotopologue A).

    Every H-Y line has a partner from the other isotopologue a small, almost
    constant distance below it (A is lighter, so its lines lie higher); the
    distance is the sharp peak of the histogram of small line separations.
    Impurity and reference lines have no such partner and are dropped.
    """
    d = (L[None, :] - L[:, None]).ravel()
    d = d[(d > 0.1) & (d < 1.5)]
    h, e = np.histogram(d, bins=np.arange(0.1, 1.5, 0.01))
    off = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
    A = np.array([x for x in L if np.any(((x - L) > 0.5 * off) & ((x - L) < 1.6 * off))])
    return A, off


def follow_branches(A, c):
    """Grow the R/P assignment outward from m = +-1, refitting a polynomial
    nu = c0 + c1 m + c2 m^2 + c3 m^3 at each step so the numbering cannot slip."""
    for it in range(10):
        asg = {}
        for m in range(-26, 27):
            if m == 0:
                continue
            pred = c[0] + c[1] * m + c[2] * m * m + c[3] * m ** 3
            j = int(np.argmin(abs(A - pred)))
            if abs(A[j] - pred) < 0.25 * abs(c[1]):
                asg[m] = A[j]
        core = [m for m in sorted(asg) if abs(m) <= 2 + 2 * it]
        if len(core) < 3:
            break
        ms = np.array(core, float)
        cc = np.polyfit(ms, [asg[m] for m in core], min(3, len(core) - 1, 2 + it))[::-1]
        c = np.zeros(4)
        c[:len(cc)] = cc
    return c, len(core)


def initial_constants(nu, band_of, calset, area=None):
    """Starting constants for the combined fit, estimated from the line list only.

    Fundamental: isotope doublets identify isotopologue-A lines; the band gap
    (largest spacing between consecutive A lines in the central half of the
    band) separates P(1) from R(0); the R and P branches are then followed
    outward, giving nu0 (c0), B'+B'' (c1) and B'-B'' (c2).
    Overtone: B'' and alpha from the fundamental predict its line spacing, so
    only its origin is scanned; the branches are then followed the same way.
    Dunham relations give omega_e, omega_e x_e, B_e, alpha_e; D_e from the
    Kratzer relation D_e = 4 B_e^3 / omega_e^2.
    """
    free = np.array([j not in calset for j in range(len(nu))])
    # fundamental
    Lf = np.sort(nu[(band_of == 'fund') & free])
    Af, off_f = isotope_doublet_lines(Lf)
    lo, hi = Af[0], Af[-1]
    # band-gap candidates: spacings between A lines i and i+1 or i+2 in the
    # central half (an impurity line with a chance partner can sit inside the
    # true P(1)/R(0) gap, and a single missing line leaves a hole about as
    # wide as it); the candidate whose branches index the most lines wins
    cands = []
    for step in (1, 2):
        for i in range(len(Af) - step):
            mid = 0.5 * (Af[i] + Af[i + step])
            if lo + 0.25 * (hi - lo) < mid < hi - 0.25 * (hi - lo):
                cands.append((Af[i + step] - Af[i], i, i + step))
    # numbering test: shifted numberings fit the same line sequence almost as
    # well, but only the correct one has an empty null gap (no line at m = 0)
    # with lines present at both m = +1 and m = -1
    def has_line(x, tol):
        return bool(np.min(abs(Lf - x)) < tol)
    best = None
    for width, i, j in sorted(cands, reverse=True)[:10]:
        c_try, n_try = follow_branches(Af, np.array([0.5 * (Af[i] + Af[j]), 0.5 * width, 0, 0]))
        # shifted numberings put a real line within ~0.1 cm^-1 of m = 0
        null_ok = (not has_line(c_try[0], 0.2)
                   and has_line(c_try[0] + c_try[1] + c_try[2] + c_try[3], 0.3)
                   and has_line(c_try[0] - c_try[1] + c_try[2] - c_try[3], 0.3))
        score = n_try + (100 if null_ok else 0)
        if best is None or score > best[2]:
            best = (c_try, n_try, score)
    cf, nf, _ = best
    B0 = 0.5 * (cf[1] - cf[2])
    alpha = -cf[2]
    log(f'fundamental: doublet offset {off_f:.3f} cm^-1, {len(Af)} A lines, {nf} assigned; '
        f'nu0={cf[0]:.3f} B0={B0:.4f} alpha={alpha:.4f}')
    # overtone: spacing predicted, origin scanned
    Lo = np.sort(nu[(band_of == 'ot') & free])
    Ao, off_o = isotope_doublet_lines(Lo)
    B2 = B0 - 2 * alpha
    m = np.array([mm for mm in range(-15, 16) if mm != 0], float)
    nu0s = np.arange(Ao[0], Ao[-1], 0.02)
    pred = nu0s[:, None] + (B2 + B0) * m[None, :] + (B2 - B0) * m[None, :] ** 2
    i = np.clip(np.searchsorted(Ao, pred), 1, len(Ao) - 1)
    dd = np.minimum(abs(Ao[i] - pred), abs(Ao[i - 1] - pred))
    score = np.sum(dd < 0.3, axis=1) - np.sum(np.where(dd < 0.3, dd, 0), axis=1)
    nu0o = nu0s[int(np.argmax(score))]
    co, no = follow_branches(Ao, np.array([nu0o, B2 + B0, B2 - B0, 0.0]))
    log(f'overtone: doublet offset {off_o:.3f} cm^-1, {len(Ao)} A lines, {no} assigned; nu0={co[0]:.3f}')
    nuf, nuo = cf[0], co[0]
    wexe = (2 * nuf - nuo) / 2
    we = nuf + 2 * wexe
    Be = B0 + alpha / 2
    q = dict(we=we, wexe=wexe, Be=Be, ae=alpha, De=4 * Be ** 3 / we ** 2, be=0.0, H=0.0)
    log('data-derived start: ' + ', '.join(f'{k_}={v:.6g}' for k_, v in q.items()))
    return q

def lock_in(q, nu, band_of, calset):
    """Bring starting constants into the capture range of the line assignment.

    For the fundamental, a joint scan of a band-origin shift (+-3 cm^-1), a B_e
    scale factor (+-3 %) and an alpha_e offset (+-0.03 cm^-1) maximises the
    number of predicted low-J lines (both isotopologues, J'' <= 8) matched
    within 0.08 cm^-1; the overtone origin shift (+-8 cm^-1) is then scanned.  The two origin
    shifts are converted back to omega_e and omega_e x_e.
    """
    free = np.array([j not in calset for j in range(len(nu))])
    Jl = np.arange(0, 9, dtype=float)

    def band_lines(qq, band):
        v = 1 if band == 'fund' else 2
        out = []
        for iso in 'AB':
            k = consts(qq, iso)
            out += list(term(k, v, Jl + 1) - term(k, 0, Jl))          # R
            out += list(term(k, v, Jl[1:] - 1) - term(k, 0, Jl[1:]))  # P
        return np.array(out)

    def count(pred, L):
        i = np.clip(np.searchsorted(L, pred), 1, len(L) - 1)
        d = np.minimum(abs(L[i] - pred), abs(L[i - 1] - pred))
        return np.sum(d < 0.08, axis=-1) - 2 * np.sum(np.where(d < 0.08, d, 0), axis=-1)

    Lf = np.sort(nu[(band_of == 'fund') & free])
    Lo = np.sort(nu[(band_of == 'ot') & free])
    shifts_f = np.arange(-3.0, 3.0001, 0.01)
    shifts_o = np.arange(-8.0, 8.0001, 0.01)
    best = None
    for sc_ in np.arange(0.97, 1.03001, 0.0005):            # B_e scale
        for da in np.arange(-0.03, 0.03001, 0.003):          # alpha_e offset
            qq = dict(q, Be=q['Be'] * sc_, ae=q['ae'] + da)
            pf = band_lines(qq, 'fund')
            c = count(pf[None, :] + shifts_f[:, None], Lf)
            k = int(np.argmax(c))
            if best is None or c[k] > best[0]:
                best = (c[k], sc_, da, shifts_f[k])
    _, sc_, da, df = best
    qq = dict(q, Be=q['Be'] * sc_, ae=q['ae'] + da)
    po = band_lines(qq, 'ot')
    c = count(po[None, :] + shifts_o[:, None], Lo)
    do = shifts_o[int(np.argmax(c))]
    # nu_f = we - 2 wexe, nu_o = 2 we - 6 wexe  ->  solve for the corrections
    dwexe = (2 * df - do) / 2
    dwe = df + 2 * dwexe
    q2 = dict(qq, we=q['we'] + dwe, wexe=q['wexe'] + dwexe)
    log(f'lock-in: B_e scale {sc_:.4f}, alpha_e {da:+.3f}, origin shifts fund {df:+.2f} / ot {do:+.2f} cm^-1')
    return q2


def main():
    xf, yf = load(f'{DATA}/fundamental.csv')
    xo, yo = load(f'{DATA}/overtone.csv')
    cal = np.loadtxt(f'{DATA}/cal_lines.csv', skiprows=1)
    # Doppler widths here (~0.002 cm^-1) are far below the Lorentz width, so a
    # generic room-temperature guess is enough for the line-list stage; the
    # temperature itself is fitted later from the line intensities
    T_guess = 300.0
    global ETALON_P
    ETALON_P = etalon_period(xf, yf)
    log(f'etalon period {ETALON_P:.4f} cm^-1')
    peaks = extract_peaks(xf, yf, 'fund', T_guess) + extract_peaks(xo, yo, 'ot', T_guess)
    strong = [q_['width'] for q_ in peaks if q_['area'] > 20 * q_['aerr']]
    GAM = float(np.median(strong))
    log(f'common Lorentz half-width {GAM:.5f} cm^-1 from {len(strong)} well-measured lines')
    peaks = (extract_peaks(xf, yf, 'fund', T_guess, GAM)
             + extract_peaks(xo, yo, 'ot', T_guess, GAM))
    obs = np.array([q['obs'] for q in peaks])
    log('peaks', len(peaks))
    weak = (extract_peaks(xf, yf, 'fund', T_guess, GAM, thr=3.0, half=0.5)
            + extract_peaks(xo, yo, 'ot', T_guess, GAM, thr=3.0, half=0.5))
    log('low-threshold line list', len(weak))

    # -------------------------------------------------- calibration
    S, O = 0.0, 0.0
    for it in range(4):
        pairs = []
        for t in cal:
            pp = t * (1 + S) + O
            j = int(np.argmin(abs(obs - pp)))
            if abs(obs[j] - pp) < (0.05 if it == 0 else 0.006):
                pairs.append((t, obs[j], peaks[j]['err'], j))
        t, g, e, js = map(np.array, zip(*pairs))
        A = np.vstack([t, np.ones_like(t)]).T
        sol = np.linalg.lstsq(A / e[:, None], g / e, rcond=None)[0]
        S, O = sol[0] - 1, sol[1]
    calset = set(int(j) for j in js)
    nu = (obs - O) / (1 + S)
    err = np.array([q['err'] for q in peaks]) / (1 + S)
    band_of = np.array([q['band'] for q in peaks])
    log(f'calibration S={S:.4e} O={O:.5f} ({len(pairs)} reference lines)')
    w_nu = (np.array([q_['obs'] for q_ in weak]) - O) / (1 + S)
    w_err = np.array([q_['err'] for q_ in weak]) / (1 + S)
    w_band = np.array([q_['band'] for q_ in weak])
    w_free = np.array([np.min(abs(t_ - cal)) > 0.01 for t_ in w_nu])

    # hot-band lines are weak: merge the low-threshold list into the main list
    obs0 = np.array([q_['obs'] for q_ in peaks])
    add = [w_ for w_ in weak if np.min(abs(obs0 - w_['obs'])) > 0.05]
    peaks = peaks + add
    obs = np.array([q_['obs'] for q_ in peaks])
    nu = (obs - O) / (1 + S)
    err = np.array([q_['err'] for q_ in peaks]) / (1 + S)
    band_of = np.array([q_['band'] for q_ in peaks])
    calset = set(int(np.argmin(abs(nu - t))) for t in cal if np.min(abs(nu - t)) < 0.006)
    strong = np.zeros(len(peaks), bool)
    strong[:len(obs0)] = True
    log(f'merged line list: {len(peaks)} peaks ({len(add)} weak only)')

    def assign(q, Jmax, tol, bands, only_strong=False):
        best = {}
        for l in predict(q, Jmax, bands):
            d = np.where(band_of == l['band'], abs(nu - l['nu']), 9e9)
            if only_strong:
                d = np.where(strong, d, 9e9)
            for j in calset:
                d[j] = 9e9
            j = int(np.argmin(d))
            if d[j] < tol and (j not in best or d[j] < best[j][1]):
                best[j] = (l, d[j])
        return [(l, j) for j, (l, _) in best.items()]

    def fit(q, asg, free, keep):
        names = list(free)
        js = np.array([j for _, j in asg])
        w = 1 / np.maximum(err[js], 1e-4)

        def unpack(v):
            qq = dict(q)
            for n, val in zip(names, v):
                qq[n] = val * sc(n)
            return qq

        def res(v):
            qq = unpack(v)
            return ((np.array([line_nu(qq, l) for l, _ in asg]) - nu[js]) * w)[keep]
        n_res = int(np.sum(keep))
        f = least_squares(res, [q[n] / sc(n) for n in names], x_scale='jac',
                          method='lm' if n_res > len(names) else 'trf')
        qq = unpack(f.x)
        z = (np.array([line_nu(qq, l) for l, _ in asg]) - nu[js]) * w
        return qq, z

    def robust_fit(q, asg, free, n_it=5):
        keep = np.ones(len(asg), bool)
        for it in range(n_it):
            q, z = fit(q, asg, free, keep)
            keep = abs(z) < 4.0 * max(1.4826 * np.median(abs(z[keep])), 1.0)
        return q, z, keep

    # -------------------------------------------------- main bands
    q = initial_constants(nu[strong], band_of[strong],
                          set(j for j in calset if j < len(obs0)))
    q.update(weye=0.0, ge=0.0)
    q = lock_in(q, nu[strong], band_of[strong], set(j for j in calset if j < len(obs0)))
    q.setdefault('weye', 0.0)
    q.setdefault('ge', 0.0)
    E7 = ['we', 'wexe', 'Be', 'ae', 'ge', 'De', 'be', 'H']   # B0, B1, B2 fix gamma_e
    for Jmax, tol, free in ((5, 0.4, ['we', 'wexe', 'Be', 'ae']),
                            (9, 0.25, ['we', 'wexe', 'Be', 'ae', 'De']),
                            (13, 0.15, E7), (18, 0.1, E7), (23, 0.08, E7), (27, 0.06, E7)):
        asg = assign(q, Jmax, tol, MAIN, only_strong=True)
        q, z, keep = robust_fit(q, asg, free)
        log(f'main bands J<={Jmax}: {len(asg)} lines, {np.sum(~keep)} rejected, '
            f'chi-rms {np.sqrt(np.mean(z[keep] ** 2)):.2f}')

    # -------------------------------------------------- hot bands
    # omega_e y_e and gamma_e are not separable from the main bands alone; the
    # 2-1 and 3-1 bands add v = 3 and fix them.  Their first prediction is
    # uncertain by ~0.1-0.3 cm^-1, so the hot-band origin and B offsets are
    # scanned before assignment.
    def hot_scan(q):
        """Locate the 3-1 hot band.  Its lower level v = 1 is known from the
        1-0 band, so only the v = 3 level is uncertain: a grid of offsets
        (dG3, dB3) applied to v = 3 maximises the number of low-J 3-1 lines
        (J'' <= 10) matched within 0.03 cm^-1.  (The 2-1 band connects levels
        already fixed by the 1-0 and 2-0 bands and needs no search.)"""
        hl = predict(q, 10, ((1, 3),))
        nu0 = np.array([l['nu'] for l in hl])
        xu = np.array([l['Ju'] * (l['Ju'] + 1.0) for l in hl])
        L = np.sort(nu[(band_of == 'ot') & ~np.isin(np.arange(len(nu)), list(calset))])
        gB = np.arange(-0.01, 0.01001, 0.00005)
        best = (-1, 0.0, 0.0)
        for dG in np.arange(-3.0, 3.0001, 0.005):
            pr = nu0[None, :] + dG + gB[:, None] * xu[None, :]
            i = np.clip(np.searchsorted(L, pr), 1, len(L) - 1)
            d = np.minimum(abs(L[i] - pr), abs(L[i - 1] - pr))
            cnt = np.sum(d < 0.03, axis=1) - 5 * np.sum(np.where(d < 0.03, d, 0), axis=1)
            k = int(np.argmax(cnt))
            if cnt[k] > best[0]:
                best = (cnt[k], dG, gB[k])
        return dict(q, dG3=best[1], dB3=best[2]), best[0]
    q_scan, nmatch = hot_scan(q)
    log(f'3-1 band scan: score {nmatch:.1f}; v=3 offsets dG3={q_scan["dG3"]:+.3f} '
        f'dB3={q_scan["dB3"]:+.5f}')
    def merged(q, Jmax, tol_main, tol_hot, q_hot=None):
        """Main- and hot-band assignments.  A peak matched by a main-band line
        stays with it (a weak hot line blended into a strong main line cannot
        be measured there).

        q_hot (optional) predicts the hot bands only: the scanned v = 3 offsets
        place the 3-1 lines, while the main bands keep their own fit."""
        main = assign(q, 27, tol_main, MAIN)
        taken = set(j for _, j in main)
        hot = [(l, j) for l, j in assign(q_hot or q, Jmax, tol_hot, HOT) if j not in taken]
        return main + hot

    def nhot(asg, keep):
        return [sum(1 for (l, _), k in zip(asg, keep) if k and (l['vl'], l['v']) == b_)
                for b_ in HOT]

    # the hot bands are weak and sit among stronger lines: tight windows, grown in J
    for Jmax, tol in ((10, 0.03), (16, 0.03), (22, 0.03), (27, 0.025)):
        asg = merged(q, Jmax, 0.04, tol, q_scan if Jmax == 10 else None)
        q, z, keep = robust_fit(q, asg, EQ)
        log(f'all bands, hot J<={Jmax}: {keep.sum()}/{len(asg)} lines kept, hot (2-1, 3-1) '
            f'{nhot(asg, keep)}, weye={q["weye"]:.5f} ge={q["ge"]:.6f}')

    # -------------------------------------------------- intensities
    sel = [(l, j) for (l, j), k in zip(asg, keep) if k]
    A_obs = np.array([peaks[j]['area'] for _, j in sel])
    m = np.array([l['m'] for l, _ in sel], float)
    isA = np.array([l['iso'] == 'A' for l, _ in sel])
    bidx = np.array([[(0, 1), (0, 2), (1, 2), (1, 3)].index((l['vl'], l['v'])) for l, _ in sel])
    E0 = np.array([term(consts(q, l['iso']), l['vl'], l['J']) for l, _ in sel])
    kA, kB = consts(q, 'A'), consts(q, 'B')

    def amodel(v):
        T, fA = v[0], v[1]
        K = np.array(v[2:6])[bidx]
        C = np.array(v[6:10])[bidx]
        QA, QB = Qfull(kA, T), Qfull(kB, T)
        return (K * np.where(isA, fA, 1 - fA) * abs(m) * (1 + C * m) ** 2
                * np.exp(-c2 * E0 / T) / np.where(isA, QA, QB))
    aerr = np.array([max(peaks[j]['aerr'], 1e-5) for _, j in sel]) + 0.003 * A_obs
    ki = np.ones(len(sel), bool)
    v = np.array([600, 0.5, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    for it in range(5):
        fi = least_squares(lambda v: ((amodel(v) - A_obs) / aerr)[ki], v, x_scale='jac',
                           bounds=([200, 0.05, 0.01, 0.01, 0.01, 0.01, -0.2, -0.2, -0.2, -0.2],
                                   [2000, 0.95, 50, 50, 50, 50, 0.2, 0.2, 0.2, 0.2]))
        v = fi.x
        rr = (amodel(v) - A_obs) / aerr
        ki = abs(rr) < 4 * max(1.4826 * np.median(abs(rr[ki])), 1.0)
    log(f'intensity fit T={v[0]:.2f} fA={v[1]:.4f} ({ki.sum()} lines)')

    # -------------------------------------------------- outputs
    res = {}
    for iso in 'AB':
        k = consts(q, iso)

        def Bv(vv):
            return k['Be'] - k['ae'] * (vv + .5) + k['ge'] * (vv + .5) ** 2
        res[f'isotopologue_{iso}'] = dict(
            nu0_fundamental=term(k, 1, 0), nu0_overtone=term(k, 2, 0),
            nu0_hot=term(k, 2, 0) - term(k, 1, 0),
            B0=Bv(0), B1=Bv(1), B2=Bv(2), B3=Bv(3), D0=k['De'] + .5 * k['be'],
            omega_e=k['we'], omega_e_x_e=k['wexe'], omega_e_y_e=k['weye'],
            B_e=k['Be'], alpha_e=k['ae'], gamma_e=k['ge'])
    res['r_e_angstrom'] = np.sqrt(h / (8 * np.pi ** 2 * c * 100 * MU['A'] * u * q['Be'])) * 1e10
    res['fraction_A'] = v[1]
    res['T_rot_K'] = v[0]
    res = json.loads(json.dumps(res, default=float))
    json.dump(res, open(OUT, 'w'), indent=2)
    if SEED_OUT:
        params = {k_: q[k_] for k_ in EQ}
        params.update(T=v[0], fA=v[1], Kf=v[2], Ko=v[3], Kh=v[4], Kq=v[5],
                      Cf=v[6], Co=v[7], Ch=v[8], Cq=v[9], gam=GAM, P=ETALON_P)
        json.dump(json.loads(json.dumps(dict(params=params), default=float)),
                  open(SEED_OUT, 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
