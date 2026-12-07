#!/usr/bin/env python3
"""Generate the synthetic Cu K-alpha powder patterns for the xrd-line-broadening task.

Authoring-side script, kept in tests/ so it never reaches the agent image.
Truth values are generator inputs, written to expected.json.

Physics (Bragg-Brentano, no monochromator, Cu K-alpha1/alpha2 doublet):
  * positions: Bragg's law per wavelength + goniometer zero Z
    + specimen displacement  d(2theta) = -2 s cos(theta) / R  (rad)
  * intensities: multiplicity |F|^2 Lorentz-polarisation Debye-Waller, Cromer-Mann form factors
  * instrument (both specimens): Voigt, Gaussian FWHM^2 = U tan^2 + V tan + W,
    Lorentzian FWHM = X / cos + Y tan
  * CeO2 sample profile, built in Fourier space (Warren-Averbach / WPPM):
      A(L) = A_S(L) * A_D(L)
    A_S: spheres with a lognormal diameter distribution g(D) (median exp(mu), shape sigma).
         Volume-weighted common-volume function, integrated NUMERICALLY over D here:
           A_S(L) = int D^3 g(D) T(L/D) dD / int D^3 g(D) dD,  T(x) = 1 - 3x/2 + x^3/2 (x<=1)
    A_D: Wilkens restrictedly-random dislocations,
           A_D(L) = exp[-(pi/2) rho C_hkl b^2 (L/d_hkl)^2 f*(L/R_e)],
         cubic contrast factor C_hkl = C_h00 (1 - q H^2), H^2 = (h2k2+k2l2+l2h2)/(h2+k2+l2)^2,
         b = a/sqrt(2)  (1/2<110> Burgers vector of fluorite).
    The profile in 2theta (rad) is the inverse transform of A(u lambda / cos theta) times the
    instrument Voigt transform exp(-2 pi^2 sigma^2 u^2 - 2 pi gamma |u|).
  * axial divergence (both specimens): every instrumental line is further convolved with the
    Finger-Cox-Jephcoat (1994) kernel, specimen and detector axial half-lengths S_L, H_L (units of R).
  * smooth background, Poisson counts.
"""
import json
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import voigt_profile

LAM1, LAM2, K21 = 1.540593, 1.544414, 0.5
R_GONIO = 240.0
A_LAB6 = 4.156826
C_H00 = 0.19
TT = np.round(np.arange(20.0, 140.0 + 1e-9, 0.01), 2)

TRUTH = dict(
    lattice_parameter_angstrom=5.41530,
    lognormal_median_nm=8.0,
    lognormal_sigma=0.45,
    dislocation_density_m2=2.0e15,
    outer_cutoff_radius_nm=12.0,
    contrast_q=1.6,
    specimen_displacement_mm=0.150,
)
INSTR = dict(zero_shift_deg=-0.060, U=0.0040, V=-0.0020, W=0.0025, X=0.050, Y=0.010,
             S_L=0.035, H_L=0.025)

CM = {
    "Ce": [21.1671, 2.81219, 19.7695, 0.226836, 11.8513, 17.6083, 3.33049, 127.113, 1.86264],
    "O":  [3.04850, 13.2771, 2.28680, 5.70110, 1.54630, 0.323900, 0.867000, 32.9089, 0.250800],
    "La": [20.5780, 2.94817, 19.5990, 0.244475, 11.3727, 18.7726, 3.28719, 133.124, 2.14678],
    "B":  [2.05450, 23.2185, 1.33260, 1.02100, 1.09790, 60.3498, 0.706800, 0.140300, -0.193200],
}


def fform(el, s):
    c = CM[el]
    return sum(c[2 * i] * np.exp(-c[2 * i + 1] * s * s) for i in range(4)) + c[8]


def multiplicity(h, k, l):
    return len({tuple(x * y for x, y in zip(p, sg))
                for p in permutations((h, k, l)) for sg in product((1, -1), repeat=3)})


def families(a, rule):
    dmin = LAM1 / (2 * np.sin(np.radians(70.5)))
    fams = {}
    for h, k, l in product(range(13), repeat=3):
        if h >= k >= l and h > 0 and rule(h, k, l) and a / np.sqrt(h*h + k*k + l*l) >= dmin:
            fams.setdefault(h*h + k*k + l*l, []).append((h, k, l))
    return [(fams[q], a / np.sqrt(q)) for q in sorted(fams)]


def F2_ceo2(h, k, l, s):
    F = 4 * (fform("Ce", s) + 2 * fform("O", s) * np.cos(np.pi * (h + k + l) / 2))
    return F * F


def F2_lab6(h, k, l, s, x=0.1975):
    F = fform("La", s) + 0j
    for p in [(x, .5, .5), (-x, .5, .5), (.5, x, .5), (.5, -x, .5), (.5, .5, x), (.5, .5, -x)]:
        F += fform("B", s) * np.exp(2j * np.pi * (h * p[0] + k * p[1] + l * p[2]))
    return abs(F) ** 2


def wilkens_fstar(eta):
    """Wilkens (1970) f*(eta), eta = L / R_e."""
    eta = np.atleast_1d(np.asarray(eta, float))
    out = np.empty_like(eta)
    small = eta < 1
    e = eta[~small]
    out[~small] = 512 / (90 * np.pi * e) - (11 / 24 + np.log(2 * e) / 4) / (e * e)
    for i in np.nonzero(small)[0]:
        e = max(eta[i], 1e-9)
        I = quad(lambda v: np.arcsin(v) / v if v > 0 else 1.0, 0, e)[0]
        out[i] = (-np.log(e) + 7 / 4 - np.log(2) + 512 / (90 * np.pi * e)
                  + 2 / np.pi * (1 - 1 / (4 * e * e)) * I
                  - 1 / np.pi * (769 / (180 * e) + 41 * e / 90 + 2 * e ** 3 / 90) * np.sqrt(1 - e * e)
                  - 1 / np.pi * (11 / (12 * e * e) + 7 / 2 + e * e / 3) * np.arcsin(e) + e * e / 6)
    return out


def size_coeff_numeric(L, mu, sig):
    """A_S(L) by numerical integration over the lognormal diameter distribution (L, D in Angstrom)."""
    Dg = np.exp(np.linspace(mu - 9 * sig, mu + 9 * sig, 6001))
    g = np.exp(-(np.log(Dg) - mu) ** 2 / (2 * sig * sig)) / (Dg * sig * np.sqrt(2 * np.pi))
    w = Dg ** 3 * g
    norm = np.trapezoid(w, Dg)
    out = np.empty_like(L)
    for i, Li in enumerate(L):
        x = np.clip(Li / Dg, 0, 1)
        T = np.where(Li < Dg, 1 - 1.5 * x + 0.5 * x ** 3, 0.0)
        out[i] = np.trapezoid(w * T, Dg) / norm
    return out


def make_size_table(mu, sig):
    Lg = np.concatenate([[0.0], np.geomspace(1e-2, np.exp(mu + 9 * sig), 3000)])
    return Lg, size_coeff_numeric(Lg, mu, sig)


def make_fstar_table(Re):
    eg = np.concatenate([[1e-9], np.geomspace(1e-6, 1e4, 4000)])
    return eg * Re, wilkens_fstar(eg)


def fcj_kernel_ft(tt_c_deg, SL, HL, xg, h_deg, N):
    """Finger-Cox-Jephcoat axial-divergence kernel for a line at 2theta_c, transformed to Fourier space.

    The FCJ weight in 2phi, W / (h |cos 2phi|), is re-expressed in the axial offset h (units of L),
    where cos 2phi = cos 2theta_c sqrt(1 + h^2); the density in h is then the smooth function
    W(h) / ((1 + h^2) sin 2phi). It is sampled finely in h, histogrammed onto the profile grid
    (bin-integrated, so the integrable 1/sqrt singularity at 2phi -> 2theta_c is exact) and FFT'd.
    """
    c0 = np.cos(np.radians(tt_c_deg))
    n = 400000
    hh = (np.arange(n) + 0.5) * (SL + HL) / n
    W = np.where(hh <= abs(HL - SL), 2 * min(SL, HL), SL + HL - hh)
    phi2 = np.arccos(np.clip(c0 * np.sqrt(1 + hh * hh), -1, 1))
    w = W / ((1 + hh * hh) * np.abs(np.sin(phi2)))
    delta = np.degrees(phi2) - tt_c_deg
    idx = np.rint(delta / h_deg).astype(int) + N // 2
    k = np.bincount(idx, weights=w, minlength=N)[:N]
    k /= k.sum()
    return np.fft.rfft(np.fft.ifftshift(k))


def pattern(a, F2, rule, B_iso, scale, rng, bg, s_mm, sample=None):
    y = bg(TT).astype(float)
    h_deg = 0.0025
    N = 1 << 17
    h_rad = np.radians(h_deg)
    u = np.fft.rfftfreq(N, h_rad)
    xg = (np.arange(N) - N // 2) * h_deg
    if sample:
        tabS = make_size_table(np.log(sample["median_nm"] * 10), sample["sigma"])
        tabF = make_fstar_table(sample["Re_nm"] * 10)
        rho_A2 = sample["rho_m2"] * 1e-20
        b = a / np.sqrt(2)
    for hkls, d in families(a, rule):
        I_fam = sum(multiplicity(*hkl) * F2(*hkl, 1 / (2 * d)) for hkl in hkls)
        # all members of a {hkl} group with equal h2+k2+l2 share d; contrast factor per member
        for lam, wl in ((LAM1, 1.0), (LAM2, K21)):
            if lam / (2 * d) >= 1:
                continue
            th = np.arcsin(lam / (2 * d))
            t, c = np.tan(th), np.cos(th)
            pos = np.degrees(2 * th) + INSTR["zero_shift_deg"] + np.degrees(-2 * s_mm * c / R_GONIO)
            sig_i = np.radians(np.sqrt(INSTR["U"] * t * t + INSTR["V"] * t + INSTR["W"]) / (2 * np.sqrt(2 * np.log(2))))
            gam_i = np.radians((INSTR["X"] / c + INSTR["Y"] * t) / 2)
            Finst = np.exp(-2 * np.pi ** 2 * sig_i ** 2 * u ** 2 - 2 * np.pi * gam_i * u)
            Finst = Finst * fcj_kernel_ft(pos, INSTR["S_L"], INSTR["H_L"], xg, h_deg, N)
            lp = (1 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * c)
            dw = np.exp(-2 * B_iso * (np.sin(th) / lam) ** 2)
            prof = np.zeros_like(TT)
            for (hh, kk, ll) in hkls:
                m = multiplicity(hh, kk, ll) * F2(hh, kk, ll, 1 / (2 * d)) / I_fam
                F = Finst.copy()
                if sample:
                    L = u * lam / c                                   # Angstrom
                    AS = np.interp(L, *tabS, right=0.0)
                    H2 = (hh*hh*kk*kk + kk*kk*ll*ll + ll*ll*hh*hh) / (hh*hh + kk*kk + ll*ll) ** 2
                    C = C_H00 * (1 - sample["q"] * H2)
                    fs = np.interp(L, *tabF)
                    AD = np.exp(-(np.pi / 2) * rho_A2 * C * b * b * (L / d) ** 2 * fs)
                    F = F * AS * AD
                p = np.fft.fftshift(np.fft.irfft(F, N)) / h_rad * np.radians(1.0)   # per degree
                prof += m * np.interp(TT - pos, xg, p)
            y += scale * wl * I_fam * lp * dw * prof
    return rng.poisson(np.maximum(y, 0)).astype(int)


def make(seed=20261017, outdir=None, truth=None):
    T = dict(TRUTH, **(truth or {}))
    rng = np.random.default_rng(seed)
    fcc = lambda h, k, l: h % 2 == k % 2 == l % 2
    lab6 = pattern(A_LAB6, F2_lab6, lambda *x: True, 0.30, 0.0016, rng,
                   lambda x: 220 + 600 * np.exp(-(x - 20) / 6) - 0.4 * (x - 20), 0.0)
    ceo2 = pattern(T["lattice_parameter_angstrom"], F2_ceo2, fcc, 0.55, 2.4e-3, rng,
                   lambda x: 180 + 900 * np.exp(-(x - 20) / 5) + 60 * np.exp(-((x - 27) / 6) ** 2) - 0.3 * (x - 20),
                   T["specimen_displacement_mm"],
                   sample=dict(median_nm=T["lognormal_median_nm"], sigma=T["lognormal_sigma"],
                               rho_m2=T["dislocation_density_m2"], Re_nm=T["outer_cutoff_radius_nm"], q=T["contrast_q"]))
    if outdir:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        for name, yy in (("lab6_srm660c.xy", lab6), ("ceo2_nano.xy", ceo2)):
            with open(out / name, "w") as f:
                f.write("# 2theta_deg counts\n")
                f.writelines(f"{x:.2f} {c:d}\n" for x, c in zip(TT, yy))
        mu, s = np.log(T["lognormal_median_nm"]), T["lognormal_sigma"]
        derived = dict(mean_diameter_nm=float(np.exp(mu + s * s / 2)))
        json.dump(dict(truth=dict(T, **derived), instrument=INSTR, contrast_factor_h00=C_H00, seed=seed),
                  open(out / "generation_truth.json", "w"), indent=2)
    return lab6, ceo2


if __name__ == "__main__":
    make(outdir=sys.argv[1] if len(sys.argv) > 1 else ".")
