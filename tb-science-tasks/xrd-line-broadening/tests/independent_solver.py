#!/usr/bin/env python3
"""Structurally independent solver for xrd-line-broadening.

Authoring-side check only: never run by test.sh. Usage:
    python3 independent_solver.py <data_dir> <output.json>

Differences from solution/solve.py:
  * Instrument: individual Voigt(x)FCJ doublet fits to every LaB6 line in its own window, with the
    two axial-divergence parameters found by Nelder-Mead on the summed per-line cost, then
    least-squares regression of the fitted widths onto the Caglioti-type laws
    (no whole-pattern fit of the standard).
  * FCJ kernel: weighted samples in the 2phi offset via the substitution delta = sign * t^2
    (oracle: cumulative in the axial offset h), applied by real-space convolution.
  * Size coefficients: numerical quadrature over the lognormal diameter distribution
    (no closed-form erfc expression).
  * Line profiles: built in REAL space - the sample profile in s by direct cosine
    quadrature of A(L), mapped to 2theta, then numerically convolved with a sampled
    Voigt instrument profile and placed by linear interpolation (no FFT, no phase shifts).
  * Background: Legendre polynomial of degree 12; weights 1/sqrt(raw counts).
  * Optimiser: Levenberg-Marquardt ("lm") with a single start from per-peak estimates.
"""
import json
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares, minimize
from scipy.special import voigt_profile

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
m = json.loads((DATA / "instrument.json").read_text())
L1, L2, K = m["wavelength_kalpha1_angstrom"], m["wavelength_kalpha2_angstrom"], m["intensity_ratio_kalpha2_to_kalpha1"]
RG, ASTD, CH00 = m["goniometer_radius_mm"], m["lab6_certified_lattice_parameter_angstrom"], m["ceo2_contrast_factor_h00"]
lx, ly = np.loadtxt(DATA / m["standard_pattern"]).T
cx, cy = np.loadtxt(DATA / m["sample_pattern"]).T
FL = 2 * np.sqrt(2 * np.log(2))


# ------------------------------------------------ instrument from individual LaB6 lines
def tt_of(d, lam):
    return np.degrees(2 * np.arcsin(lam / (2 * d)))


def fcj_samples(tt_c, SL, HL, n=3000):
    """FCJ kernel as weighted samples in the 2phi offset, using delta = sign * t^2 so the
    W / (h |cos 2phi|) singularity at 2phi -> 2theta_c becomes the finite density f * 2t."""
    c0 = np.cos(np.radians(tt_c))
    edge = np.degrees(np.arccos(np.clip(c0 * np.sqrt(1 + (SL + HL) ** 2), -1, 1))) - tt_c
    sgn = np.sign(edge) if edge != 0 else -1.0
    tm = np.sqrt(abs(edge))
    tq = (np.arange(n) + 0.5) * tm / n
    dl = sgn * tq * tq
    ph = np.radians(tt_c + dl)
    hh = np.sqrt(np.maximum(np.cos(ph) ** 2 / c0 ** 2 - 1, 1e-300))
    W = np.where(hh <= abs(HL - SL), 2 * min(SL, HL), np.maximum(SL + HL - hh, 0))
    w = W / (hh * np.abs(np.cos(ph))) * 2 * tq
    return dl, w / w.sum()


def compress(dl, w, step):
    """Nearest-node masses on a sub-grid of the given step (deg)."""
    k = np.rint(dl / step).astype(int)
    ks = np.arange(k.min(), k.max() + 1)
    return ks * step, np.bincount(k - k.min(), weights=w, minlength=ks.size)


lab_d = sorted({ASTD / np.sqrt(h*h + k*k + l*l) for h in range(1, 12) for k in range(h + 1) for l in range(k + 1)},
               reverse=True)
lab_d = [d for d in lab_d if L2 / (2 * d) < 1 and tt_of(d, L2) < lx.max() - 0.7]
windows = []
for d in lab_d:
    t1, t2 = tt_of(d, L1), tt_of(d, L2)
    sel = (lx > min(t1, t2) - 0.7) & (lx < max(t1, t2) + 0.7)
    x, y = lx[sel], ly[sel]
    if y.max() - y.min() > 30 * np.sqrt(max(y.min(), 1)):     # keep lines well above noise
        windows.append((d, t1, t2, x, y))


def fit_line(win, SL, HL):
    d, t1, t2, x, y = win
    k1 = compress(*fcj_samples(t1, SL, HL), 0.002)
    k2 = compress(*fcj_samples(t2, SL, HL), 0.002)

    def model(p):
        A, z, sg, gm, b0, b1 = p
        v1 = voigt_profile((x - t1 - z)[:, None] - k1[0][None, :], sg, gm) @ k1[1]
        v2 = voigt_profile((x - t2 - z)[:, None] - k2[0][None, :], sg, gm) @ k2[1]
        return A * (v1 + K * v2) + b0 + b1 * (x - t1)

    r = least_squares(lambda p: (model(p) - y) / np.sqrt(np.maximum(y, 1)),
                      [max(y.max() - y.min(), 1) * 0.05, 0.0, 0.02, 0.02, y.min(), 0.0],
                      bounds=([0, -0.3, 1e-4, 1e-4, -np.inf, -np.inf], [np.inf, 0.3, 0.5, 0.5, np.inf, np.inf]))
    return r


def total_cost(sh):
    SL, HL = np.abs(sh) + 1e-5
    return sum(2 * fit_line(w, SL, HL).cost for w in windows)


nm = minimize(total_cost, [0.03, 0.02], method="Nelder-Mead", options=dict(xatol=2e-4, fatol=0.5, maxiter=120))
SL, HL = np.abs(nm.x) + 1e-5
rows = []
for w in windows:
    r = fit_line(w, SL, HL)
    rows.append((np.radians(w[1] / 2), r.x[1], r.x[2] * FL, 2 * r.x[3]))
rows = np.array(rows)
th, Zs, fg, fl = rows.T
Z = float(np.median(Zs))
t = np.tan(th)
U, V, W = np.linalg.lstsq(np.c_[t * t, t, np.ones_like(t)], fg ** 2, rcond=None)[0]
X, Y = np.linalg.lstsq(np.c_[1 / np.cos(th), t], fl, rcond=None)[0]
print(f"instrument from {len(rows)} LaB6 lines: Z={Z:.4f} U={U:.5f} V={V:.5f} W={W:.5f} X={X:.5f} Y={Y:.5f} "
      f"S/L={SL:.4f} H/L={HL:.4f}", flush=True)

# ------------------------------------------------ sample model pieces
eta_g = np.geomspace(1e-6, 1e4, 1500)


def fstar(e):
    if e >= 1:
        return 512 / (90 * np.pi * e) - (11 / 24 + np.log(2 * e) / 4) / (e * e)
    I = quad(lambda v: np.arcsin(v) / v if v > 0 else 1.0, 0, e)[0]
    return (-np.log(e) + 7 / 4 - np.log(2) + 512 / (90 * np.pi * e) + 2 / np.pi * (1 - 1 / (4 * e * e)) * I
            - (769 / (180 * e) + 41 * e / 90 + 2 * e ** 3 / 90) * np.sqrt(1 - e * e) / np.pi
            - (11 / (12 * e * e) + 7 / 2 + e * e / 3) * np.arcsin(e) / np.pi + e * e / 6)


f_g = np.array([fstar(e) for e in eta_g])
Lq = np.linspace(0, 1200, 1201)                     # Angstrom, quadrature grid for the cosine transform
wq = np.full(Lq.size, Lq[1] - Lq[0]); wq[[0, -1]] /= 2


def A_size(mu, sg):
    Dg = np.exp(np.linspace(mu - 7 * sg, mu + 7 * sg, 500))
    g = np.exp(-(np.log(Dg) - mu) ** 2 / (2 * sg * sg)) / (Dg * sg)
    wD = Dg ** 3 * g * np.gradient(Dg)
    x = Lq[:, None] / Dg[None, :]
    T = np.where(x <= 1, 1 - 1.5 * x + 0.5 * x ** 3, 0.0)
    return (T @ wD) / wD.sum()


fam = {}
for h in range(1, 12):
    for k in range(h + 1):
        for l in range(k + 1):
            if h % 2 == k % 2 == l % 2:
                fam.setdefault(h*h + k*k + l*l, []).append((h, k, l))
mult = lambda hkl: len({tuple(a * b for a, b in zip(p, s)) for p in permutations(hkl) for s in product((1, -1), repeat=3)})
QS = [q for q in sorted(fam) if L2 * np.sqrt(q) / (2 * 5.42) < np.sin(np.radians(71))]

dx = 0.01
kx = np.arange(-1500, 1501) * dx                     # +-15 deg working grid for each line


def kernel_on_kx(pos):
    """FCJ kernel on the kx grid by cloud-in-cell assignment (preserves mass and centroid)."""
    dl, w = fcj_samples(pos, SL, HL)
    f = dl / dx + 1500
    i0 = np.floor(f).astype(int)
    fr = f - i0
    k = np.bincount(i0, weights=w * (1 - fr), minlength=kx.size) + np.bincount(i0 + 1, weights=w * fr, minlength=kx.size + 1)[: kx.size]
    return k[: kx.size]


def line_profile(AL, lam, th_b, pos):
    """Profile vs 2theta offset (deg) on grid kx: cosine transform in s, then Voigt and FCJ convolution."""
    k = np.cos(th_b) / lam * np.pi / 180                # ds per degree of 2theta
    half = 2 * (np.cos(2 * np.pi * np.outer(kx[1500:] * k, Lq)) @ (AL * wq)) * k
    p = np.concatenate([half[:0:-1], half])              # profile is even in s
    tt = np.tan(th_b)
    inst = voigt_profile(kx, np.sqrt(max(U * tt * tt + V * tt + W, 1e-10)) / FL, max(X / np.cos(th_b) + Y * tt, 1e-6) / 2)
    return np.convolve(np.convolve(p, inst, mode="same") * dx, kernel_on_kx(pos), mode="same")


cut = (cx >= 20.5)
xx, yy = cx[cut], cy[cut]
uu = (xx - xx.mean()) / (xx.max() - xx.mean())
Bg = np.array([np.polynomial.legendre.legval(uu, np.eye(13)[i]) for i in range(13)]).T
wt = 1 / np.sqrt(np.maximum(yy, 1))


def columns(p):
    a, dlt, lnmed, sg, lnrho, lnRe, q = p
    AS = A_size(np.log(10 * np.exp(lnmed)), sg)
    rhoA, Re, b = np.exp(lnrho) * 1e-20, 10 * np.exp(lnRe), a / np.sqrt(2)
    fsL = np.interp(np.log(np.maximum(Lq, 1e-6) / Re), np.log(eta_g), f_g)
    cols = []
    for Q in QS:
        d = a / np.sqrt(Q)
        mem = [(mult(hk), (hk[0]**2*hk[1]**2 + hk[1]**2*hk[2]**2 + hk[2]**2*hk[0]**2) / Q**2) for hk in fam[Q]]
        msum = sum(w for w, _ in mem)
        col = np.zeros_like(xx)
        for lam, wl in ((L1, 1.0), (L2, K)):
            th_b = np.arcsin(lam / (2 * d))
            AL = sum(w / msum * np.exp(-(np.pi / 2) * rhoA * CH00 * (1 - q * H2) * b * b * (Lq / d) ** 2 * fsL)
                     for w, H2 in mem) * AS
            pos = np.degrees(2 * th_b) + Z - np.degrees(2 * dlt * np.cos(th_b) / RG)
            prof = line_profile(AL, lam, th_b, pos)
            col += wl * np.interp(xx - pos, kx, prof, left=0, right=0)
        cols.append(col)
    return np.array(cols).T


def resid(p):
    A = np.hstack([columns(p), Bg])
    c, *_ = np.linalg.lstsq(A * wt[:, None], yy * wt, rcond=None)
    return (A @ c - yy) * wt


# starting point: a from the strongest-line positions, broad defaults otherwise
a0 = min(np.arange(5.40, 5.43, 0.0005), key=lambda a: np.sum(resid([a, 0, np.log(8), 0.4, np.log(1e15), np.log(10), 1.0]) ** 2))
p0 = np.array([a0, 0.0, np.log(8.0), 0.4, np.log(1e15), np.log(10.0), 1.0])
fit = least_squares(resid, p0, method="lm", x_scale=[1e-4, 0.01, 0.05, 0.02, 0.2, 0.2, 0.1], max_nfev=400)
a, dlt, lnmed, sg, lnrho, lnRe, q = fit.x
print(f"alt: a={a:.5f} delta={dlt:.4f} median={np.exp(lnmed):.3f} sigma={sg:.4f} rho={np.exp(lnrho):.3e} "
      f"Re={np.exp(lnRe):.2f} q={q:.3f} chi2/N={np.mean(fit.fun**2):.3f} nfev={fit.nfev}")
OUT.write_text(json.dumps({
    "lattice_parameter_angstrom": float(a),
    "mean_diameter_nm": float(np.exp(lnmed + sg * sg / 2)),
    "lognormal_sigma": float(abs(sg)),
    "dislocation_density_m2": float(np.exp(lnrho)),
    "outer_cutoff_radius_nm": float(np.exp(lnRe)),
    "contrast_q": float(q),
}) + "\n")
