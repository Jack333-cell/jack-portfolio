#!/usr/bin/env python3
"""Reference solution: whole-powder-pattern modelling (WPPM) in Fourier space.

Stage 1 (LaB6 SRM 660c): lattice parameter fixed at the certified value; refine goniometer
zero Z, the Voigt instrument profile (Gaussian FWHM^2 = U tan^2 + V tan + W, Lorentzian
FWHM = X / cos + Y tan) and the Finger-Cox-Jephcoat axial-divergence parameters S/L, H/L.
Every line is synthesised in Fourier space (Voigt transform x FCJ-kernel transform x exact
phase shift).  Peak intensities and background are linear parameters solved by weighted least
squares at every step (variable projection).

FCJ kernel: the weight W / (h |cos 2phi|) is integrated in the axial offset h, where it becomes
the smooth density W / ((1 + h^2) sin 2phi); its cumulative is evaluated at sub-step bin edges
in 2phi (1/8 of the data step), so the 1/sqrt singularity at 2phi -> 2theta_c is integrated
exactly, and the binned kernel is transformed with a long FFT whose first N/2+1 frequencies
coincide with the data grid's.

Stage 2 (CeO2): instrument and Z fixed.  Each reflection's line profile is synthesised as
the inverse Fourier transform of
    instrument Voigt transform  x  FCJ kernel transform  x  A_S(L)  x  A_D(L)
  A_S: lognormal spheres, closed form (Scardi & Leoni 2001):
       A_S(L) = [M3 P3(L) - 1.5 L M2 P2(L) + 0.5 L^3 M0 P0(L)] / M3,
       Mk = exp(k mu + k^2 s^2 / 2), Pk(L) = erfc((ln L - mu - k s^2) / (s sqrt 2)) / 2
  A_D: Wilkens dislocations with cubic contrast factor C = C_h00 (1 - q H^2).
Members of an {hkl} group with equal h^2+k^2+l^2 but different H^2 (e.g. 333/511) get their
own profile and a common refined intensity weighted by multiplicity.
Every reflection is a K-alpha1/K-alpha2 pair; positions include zero error and specimen
displacement.  Refined: a, s, ln(median), ln(sigma), ln(rho), ln(R_e), q.
"""
import json
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc, voigt_profile

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/root/results/ceo2_microstructure.json")

meta = json.loads((DATA / "instrument.json").read_text())
L1, L2 = meta["wavelength_kalpha1_angstrom"], meta["wavelength_kalpha2_angstrom"]
K21 = meta["intensity_ratio_kalpha2_to_kalpha1"]
RG = meta["goniometer_radius_mm"]
A_STD = meta["lab6_certified_lattice_parameter_angstrom"]
CH00 = meta["ceo2_contrast_factor_h00"]
FLN = 2 * np.sqrt(2 * np.log(2))


def load(name):
    d = np.loadtxt(DATA / name, comments="#")
    return d[:, 0], d[:, 1]


def background_basis(x):
    u = 2 * (x - x.min()) / (x.max() - x.min()) - 1
    cols = [np.polynomial.chebyshev.chebval(u, np.eye(7)[i]) for i in range(7)]
    cols += [np.exp(-(x - x.min()) / t) for t in (2.5, 5.0, 10.0)]
    return np.array(cols).T


def project(x, y, P, Bg, w=None):
    if w is None:
        w = 1 / np.sqrt(np.maximum(y, 1.0))
    A = np.hstack([P, Bg])
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    return (A @ coef - y) * w


# ---------------------------------------------------------------- stage 1: instrument
def qlist(a, fcc, tt_max):
    dmin = L1 / (2 * np.sin(np.radians(tt_max / 2 + 0.6)))
    return np.array(sorted({h*h + k*k + l*l for h in range(1, 14) for k in range(h + 1) for l in range(k + 1)
                            if (not fcc or h % 2 == k % 2 == l % 2) and a / np.sqrt(h*h + k*k + l*l) >= dmin}), float)


lx, ly = load(meta["standard_pattern"])
cx, cy = load(meta["sample_pattern"])
h = cx[1] - cx[0]
x0 = cx[0]
N = 1 << 15
SUB = 8
assert np.allclose(np.diff(cx), h) and np.allclose(lx, cx)
u = np.fft.rfftfreq(N, np.radians(h))                     # cycles per radian of 2theta


def fcj_ft(tt_c, SL, HL):
    """Transform (on the data-grid frequencies) of the unit-area FCJ kernel of a line at tt_c (deg)."""
    c0 = np.cos(np.radians(tt_c))
    a1, a2 = abs(HL - SL), SL + HL
    hh = np.concatenate([np.linspace(0, a1, 600, endpoint=False), np.linspace(a1, a2, 2400)])
    W = np.where(hh <= a1, 2 * min(SL, HL), a2 - hh)
    phi2 = np.arccos(np.clip(c0 * np.sqrt(1 + hh * hh), -1, 1))
    g = W / ((1 + hh * hh) * np.maximum(np.abs(np.sin(phi2)), 1e-12))
    Fc = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(hh))])
    ad = np.abs(np.degrees(phi2) - tt_c)                   # |offset| grows monotonically with h
    sgn = -1 if tt_c < 90 else 1
    dlt = h / SUB
    nb = int(np.ceil(ad[-1] / dlt)) + 2
    edges = (np.arange(nb + 1) - 0.5) * dlt
    edges[0] = 0.0
    mass = np.diff(np.interp(edges, ad, Fc))
    arr = np.zeros(N * SUB)
    arr[(sgn * np.arange(nb)) % (N * SUB)] = mass
    return np.fft.rfft(arr)[: N // 2 + 1] / Fc[-1]


def line_profile(F, pos):
    """Inverse transform of F placed at pos (deg) on the data grid, per degree."""
    return np.fft.irfft(F * np.exp(-2j * np.pi * u * np.radians(pos - x0)), N)[: cx.size] / np.radians(h) * np.radians(1.0)


def instrument_ft(th, U, V, W, X, Y):
    t, c = np.tan(th), np.cos(th)
    sg = np.radians(np.sqrt(max(U * t * t + V * t + W, 1e-10)) / FLN)
    gm = np.radians(max(X / c + Y * t, 1e-6) / 2)
    return np.exp(-2 * np.pi ** 2 * sg ** 2 * u ** 2 - 2 * np.pi * gm * u)


def lab6_cols(p):
    Z, U, V, W, X, Y, SL, HL = p
    cols = np.zeros((lx.size, ql.size))
    for j, Q in enumerate(ql):
        for lam, w in ((L1, 1.0), (L2, K21)):
            arg = lam * np.sqrt(Q) / (2 * A_STD)
            if arg >= 1:
                continue
            th = np.arcsin(arg)
            pos = np.degrees(2 * th) + Z
            cols[:, j] += w * line_profile(instrument_ft(th, U, V, W, X, Y) * fcj_ft(pos, SL, HL), pos)
    return cols


ql = qlist(A_STD, False, lx.max())
Bl, Bc = background_basis(lx), background_basis(cx)
res_std = lambda p: project(lx, ly, lab6_cols(p), Bl)
p0 = np.array([0.0, 0.003, 0.0, 0.003, 0.02, 0.01, 0.03, 0.02])
p0[0] = min(np.arange(-0.20, 0.101, 0.01), key=lambda z: np.sum(res_std(np.r_[z, p0[1:]]) ** 2))
fs = least_squares(res_std, p0, x_scale=[0.01, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 5e-3, 5e-3],
                   bounds=([-1, -1, -1, -1, -1, -1, 1e-4, 1e-4], [1, 1, 1, 1, 1, 1, 0.2, 0.2]))
Z, (U, V, W, X, Y), (SL, HL) = fs.x[0], fs.x[1:6], fs.x[6:]
print("LaB6: Z=%.5f UVWXY=%s S/L=%.4f H/L=%.4f chi2/N=%.3f"
      % (Z, np.round(fs.x[1:6], 5), SL, HL, np.mean(fs.fun ** 2)), flush=True)

# ---------------------------------------------------------------- stage 2: WPPM

# Wilkens f*(eta) tabulated once on a log grid
eta_t = np.geomspace(1e-7, 1e5, 20001)
v = np.linspace(0, 1, 200001)
gv = np.where(v > 0, np.arcsin(v) / np.where(v > 0, v, 1), 1.0)
cumI = np.concatenate([[0], np.cumsum((gv[1:] + gv[:-1]) / 2 * np.diff(v))])
f_t = np.empty_like(eta_t)
sm = eta_t < 1
e = eta_t[sm]
I = np.interp(e, v, cumI)
f_t[sm] = (-np.log(e) + 7 / 4 - np.log(2) + 512 / (90 * np.pi * e) + 2 / np.pi * (1 - 1 / (4 * e * e)) * I
           - (769 / (180 * e) + 41 * e / 90 + 2 * e ** 3 / 90) * np.sqrt(1 - e * e) / np.pi
           - (11 / (12 * e * e) + 7 / 2 + e * e / 3) * np.arcsin(e) / np.pi + e * e / 6)
e = eta_t[~sm]
f_t[~sm] = 512 / (90 * np.pi * e) - (11 / 24 + np.log(2 * e) / 4) / (e * e)
lnf = lambda eta: np.interp(np.log(np.maximum(eta, 1e-7)), np.log(eta_t), f_t)


def mult(hkl):
    return len({tuple(a * b for a, b in zip(p, s)) for p in permutations(hkl) for s in product((1, -1), repeat=3)})


groups = {}
for h_ in range(1, 13):
    for k_ in range(h_ + 1):
        for l_ in range(k_ + 1):
            if h_ % 2 == k_ % 2 == l_ % 2:
                groups.setdefault(h_*h_ + k_*k_ + l_*l_, []).append((h_, k_, l_))
dmin = L1 / (2 * np.sin(np.radians(cx.max() / 2 + 1.0)))
groups = {q: g for q, g in groups.items() if 5.43 / np.sqrt(q) >= dmin}
QS = sorted(groups)
members = {q: [(mult(m) / sum(mult(mm) for mm in groups[q]),
                (m[0]**2 * m[1]**2 + m[1]**2 * m[2]**2 + m[2]**2 * m[0]**2) / q**2) for m in groups[q]] for q in QS}


def size_A(L, mu, s):
    Ls = np.maximum(L, 1e-12)
    P = lambda k: 0.5 * erfc((np.log(Ls) - mu - k * s * s) / (np.sqrt(2) * s))
    M = lambda k: np.exp(k * mu + k * k * s * s / 2)
    return (M(3) * P(3) - 1.5 * L * M(2) * P(2) + 0.5 * L ** 3 * M(0) * P(0)) / M(3)


def ceo2_cols(p):
    a, s_mm, lnmed, lnsig, lnrho, lnRe, q = p
    mu, sig, rhoA, Re, b = np.log(10 * np.exp(lnmed)), np.exp(lnsig), np.exp(lnrho) * 1e-20, 10 * np.exp(lnRe), a / np.sqrt(2)
    cols = np.zeros((cx.size, len(QS)))
    for j, Q in enumerate(QS):
        d = a / np.sqrt(Q)
        for lam, w in ((L1, 1.0), (L2, K21)):
            th = np.arcsin(lam / (2 * d))
            c = np.cos(th)
            pos = np.degrees(2 * th) + Z - np.degrees(2 * s_mm * c / RG)
            L = u * lam / c
            base = instrument_ft(th, U, V, W, X, Y) * fcj_ft(pos, SL, HL) * size_A(L, mu, sig)
            strain = (np.pi / 2) * rhoA * CH00 * b * b * (L / d) ** 2 * lnf(L / Re)
            F = sum(wm * np.exp(-strain * (1 - q * H2)) for wm, H2 in members[Q]) * base
            cols[:, j] += w * line_profile(F, pos)
    return cols


# CeO2 lines are broad: weight by a locally smoothed count estimate, which avoids the
# downward intensity bias of weighting with the raw (noisy) counts.
wc = 1 / np.sqrt(np.maximum(np.convolve(cy, np.ones(9) / 9, mode='same'), 1.0))
res_ce = lambda p: project(cx, cy, ceo2_cols(p), Bc, wc)
start = None
for a0 in np.arange(5.400, 5.4301, 0.0005):
    for med0 in (5.0, 10.0):
        p = np.array([a0, 0.0, np.log(med0), np.log(0.35), np.log(1e15), np.log(10.0), 1.0])
        r = np.sum(res_ce(p) ** 2)
        if start is None or r < start[0]:
            start = (r, p)
best = None
for sig0 in (0.2, 0.35, 0.5):
    for Re0 in (5.0, 20.0):
        p = start[1].copy()
        p[3], p[5] = np.log(sig0), np.log(Re0)
        f = least_squares(res_ce, p, x_scale=[1e-4, 0.01, 0.05, 0.05, 0.2, 0.2, 0.1],
                          bounds=([5.3, -1, np.log(0.5), np.log(0.02), np.log(1e12), np.log(0.3), -2],
                                  [5.5, 1, np.log(200), np.log(1.5), np.log(1e18), np.log(1e4), 2.99]))
        print("  start sig=%.2f Re=%.0f -> cost %.1f" % (sig0, Re0, 2 * f.cost), flush=True)
        if best is None or f.cost < best.cost:
            best = f
a, s_mm, lnmed, lnsig, lnrho, lnRe, q = best.x
med, sig, rho = np.exp(lnmed), np.exp(lnsig), np.exp(lnrho)
mean_D = med * np.exp(sig * sig / 2)
print("CeO2: a=%.5f s=%.4f median=%.3f nm sigma=%.4f <D>=%.3f nm rho=%.3e Re=%.2f nm q=%.3f chi2/N=%.3f"
      % (a, s_mm, med, sig, mean_D, rho, np.exp(lnRe), q, np.mean(best.fun ** 2)))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "lattice_parameter_angstrom": round(float(a), 5),
    "mean_diameter_nm": round(float(mean_D), 3),
    "lognormal_sigma": round(float(sig), 4),
    "dislocation_density_m2": float(f"{rho:.4e}"),
    "outer_cutoff_radius_nm": round(float(np.exp(lnRe)), 3),
    "contrast_q": round(float(q), 3),
}, indent=2) + "\n")
