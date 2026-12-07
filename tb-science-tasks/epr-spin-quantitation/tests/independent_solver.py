#!/usr/bin/env python3
"""Structurally independent analysis (not run by the verifier).

python3 independent_solver.py DATA_DIR OUT_JSON

Differences from solution/analyze.py:
* own BES3T parser and normalisation;
* powder average by Gauss-Legendre quadrature in cos(theta) (and phi);
* field modulation by direct quadrature over the modulation phase
  (y(B + Bm/2 cos phi) cos phi) instead of the Fourier/Bessel route;
* Legendre baseline of degree 4, cavity term as a free broad derivative
  Gaussian whose centre/width are fitted on each spectrum family;
* saturation handled in one joint fit of all spectra of a tube, amplitudes
  tied to N * sqrt(P)/sqrt(1+P/P1/2) per species;
* presence of environment II by an F-test on the main sample spectrum.
"""
import json
import os
import re
import sys

import numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares
from scipy.stats import f as fdist

CMT = 0.0714477180
ISO = ((0.6915, 1.0), (0.3085, 1.07126))


def load(stem):
    p = {}
    for line in open(stem + ".DSC"):
        t = line.split(None, 1)
        if len(t) == 2 and re.match(r"^[A-Z0-9]+$", t[0]):
            p.setdefault(t[0], t[1].strip())
    y = np.fromfile(stem + ".DTA", ">f8")
    n = int(p["XPTS"])
    B = (float(p["XMIN"]) + float(p["XWID"]) * np.linspace(0, 1, n)) * 0.1
    nrm = 10 ** (float(p["RCAG"]) / 20) * int(p["AVGS"]) * float(p["SPTP"])
    y = y / nrm
    r = np.diff(y, 2)
    sig = np.std(r[np.abs(r - np.median(r)) < 5 * np.std(r)]) / np.sqrt(6)
    return dict(B=B, y=y, sig=sig, nu=float(p["MWFQ"]) * 1e-6, P=float(p["MWPW"]) * 1e3,
                bm=float(p["B0MA"]) * 1e3)


XC, WC = L.leggauss(600)
XC, WC = 0.5 * (XC + 1), 0.5 * WC
XR, WR = L.leggauss(110)
XR, WR = 0.5 * (XR + 1), 0.5 * WR
PH = (np.arange(90) + 0.5) / 90 * np.pi / 2


def orient(rhombic):
    if not rhombic:
        s = np.sqrt(1 - XC ** 2)
        return np.stack([s, 0 * s, XC], 1), WC
    C, P = np.meshgrid(XR, PH, indexing="ij")
    W = np.repeat(WR, len(PH)) / len(PH)
    S = np.sqrt(1 - C ** 2)
    return np.stack([(S * np.cos(P)).ravel(), (S * np.sin(P)).ravel(), C.ravel()], 1), W


MPHI = (np.arange(48) + 0.5) / 48 * np.pi


def harmonic(Bgrid, nu, g, A, I, iso, sres, sg, sA, bm):
    """First-harmonic signal on Bgrid by modulation-phase quadrature."""
    g = np.array(g, float)
    A = np.array(A, float)
    rh = not (g[0] == g[1] and A[0] == A[1])
    l, w = orient(rh)
    gg = np.sqrt((l ** 2 * g ** 2).sum(1))
    trans = 0.5 * ((g ** 2).sum() - (g ** 4 * l ** 2).sum(1) / gg ** 2) / gg
    K = np.sqrt(((A * g * l) ** 2).sum(1)) / gg
    dgp = ((g * np.array(sg)) * l ** 2).sum(1) / gg
    ra = np.divide(np.array(sA, float), A, out=np.zeros(3), where=A != 0)
    dKp = (((A * g) ** 2) * ra * l ** 2).sum(1) / (gg ** 2 * np.maximum(K, 1e-12))
    B0 = CMT * nu / gg
    h = Bgrid[1] - Bgrid[0]
    ext = np.arange(Bgrid[0] - bm, Bgrid[-1] + bm + h, h)
    y = np.zeros_like(ext)
    ms = np.arange(-I, I + 0.5)
    for ab, sc in iso:
        for m in ms:
            c = B0 - CMT * m * K * sc / gg
            s = np.sqrt(sres ** 2 + (B0 * dgp / gg + CMT * m * dKp * sc / gg) ** 2)
            idx0 = np.searchsorted(ext, (c - 6 * s).min())
            idx1 = np.searchsorted(ext, (c + 6 * s).max())
            if idx1 <= idx0:
                continue
            e = ext[idx0:idx1]
            z = (e[None, :] - c[:, None]) / s[:, None]
            y[idx0:idx1] += ((w * trans * ab / len(ms) / s)[:, None] * np.exp(-0.5 * z * z)).sum(0) / np.sqrt(2 * np.pi)
    a = bm / 2
    out = np.zeros_like(Bgrid)
    for ph in MPHI:
        out += np.interp(Bgrid + a * np.cos(ph), ext, y) * np.cos(ph)
    return out * 2 / len(MPHI)


GRID = {"cu": np.arange(245.0, 368.0, 0.01), "rad": np.arange(325.0, 347.0, 0.008), "e": np.arange(331.0, 341.0, 0.004)}


def comp(kind, p, nu, bm):
    if kind == "cu":
        gpe, gpa, ape, apa, sr, s1, s2, s3, s4 = p
        G = GRID["cu"]
        return G, harmonic(G, nu, (gpe, gpe, gpa), (ape, ape, apa), 1.5, ISO, abs(sr), (s1, s1, s2), (s3, s3, s4), bm), gpe
    if kind == "rad":
        gx, gy, gz, ax, ay, az, sr = p
        G = GRID["rad"]
        return G, harmonic(G, nu, (gx, gy, gz), (ax, ay, az), 1.0, ((1.0, 1.0),), abs(sr), (0, 0, 0), (0, 0, 0), bm), 2.006
    sr, ge = p
    G = GRID["e"]
    return G, harmonic(G, nu, (ge,) * 3, (0, 0, 0), 0.0, ((1.0, 1.0),), abs(sr), (0, 0, 0), (0, 0, 0), bm), ge


def nuisance(d, cav):
    x = 2 * (d["B"] - d["B"][0]) / (d["B"][-1] - d["B"][0]) - 1
    bc = CMT * d["nu"] / cav[0]
    z = (d["B"] - bc) / cav[1]
    return np.column_stack([-z * np.exp(-0.5 * z * z)] + [L.legval(x, np.eye(5)[k]) for k in range(5)])


def place(c, d, nuref):
    G, y, gi = c
    return np.interp(d["B"] - CMT * (d["nu"] - nuref) / gi, G, y, left=0, right=0)


def joint(spectra, kinds, p, nsplit, cav, ret=False):
    """Joint fit of all spectra of one tube.  p = shape params..., P_half per
    species; linear: N per species (global) + E' and nuisance per spectrum."""
    nuref = spectra[0]["nu"]
    shapes, k = [], 0
    for kd in kinds:
        n = {"cu": 9, "rad": 7, "e": 2}[kd]
        shapes.append((kd, p[k:k + n]))
        k += n
    ph = np.abs(p[k:k + nsplit])
    cache = {}
    nsp = nsplit
    blocks, ys = [], []
    nloc = 1 + 6
    ns = len(spectra)
    for i, d in enumerate(spectra):
        cols = []
        for j, (kd, q) in enumerate(shapes):
            key = (j, d["bm"])
            if key not in cache:
                cache[key] = comp(kd, q, nuref, d["bm"])
            cols.append(place(cache[key], d, nuref))
        Gm = np.zeros((len(d["B"]), nsp + ns * nloc))
        for j in range(nsp):
            Gm[:, j] = cols[j] * np.sqrt(d["P"]) / np.sqrt(1 + d["P"] / ph[j])
        Gm[:, nsp + i * nloc] = cols[nsp]          # E' free per spectrum
        Gm[:, nsp + i * nloc + 1: nsp + (i + 1) * nloc] = nuisance(d, cav)
        blocks.append(Gm / d["sig"])
        ys.append(d["y"] / d["sig"])
    M = np.vstack(blocks)
    yv = np.concatenate(ys)
    cs = np.linalg.norm(M, axis=0)
    cs[cs == 0] = 1
    c, *_ = np.linalg.lstsq(M / cs, yv, rcond=None)
    r = yv - (M / cs) @ c
    if ret:
        return r, (c / cs)[:nsp]
    return r


EP_FIX = None  # (width, g) of the E' line pinned for the sample fits (from the blank)


def limits(kinds, nextra):
    lo, hi = [], []
    for kd in kinds:
        if kd == "cu":
            lo += [2.0, 2.15, 0, 300, 0.1, 0, 0, 0, 0]
            hi += [2.12, 2.45, 140, 720, 1.5, 0.04, 0.04, 60, 60]
        elif kd == "rad":
            lo += [2.005, 2.003, 1.999, 8, 8, 80, 0.1]
            hi += [2.013, 2.010, 2.005, 26, 26, 110, 0.6]
        elif EP_FIX is not None:
            lo += [EP_FIX[0] - 1e-7, EP_FIX[1] - 1e-9]
            hi += [EP_FIX[0] + 1e-7, EP_FIX[1] + 1e-9]
        else:
            lo += [0.02, 1.999]
            hi += [0.12, 2.0025]
    return np.array(lo + [0.001] * nextra), np.array(hi + [1e7] * nextra)


def fit_joint(spectra, kinds, p0, nsp, cav, nfev=60):
    lo, hi = limits(kinds, nsp)
    p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
    s = least_squares(lambda p: joint(spectra, kinds, p, nsp, cav), p0, bounds=(lo, hi),
                      x_scale=np.abs(p0) * 0.01 + 1e-4, diff_step=2e-4, max_nfev=nfev)
    r, N = joint(spectra, kinds, s.x, nsp, cav, ret=True)
    return s, N, (r ** 2).sum(), len(r)


def single(d, kinds, p0, cav, nfev=150):
    """Shape fit of a single spectrum (power-independent shapes)."""
    nsp = sum(1 for k in kinds if k != "e")
    p0 = np.asarray(list(p0) + [1e6] * nsp, float)
    lo, hi = limits(kinds, 0)
    q0 = np.clip(p0[:-nsp], lo + 1e-9, hi - 1e-9)
    s = least_squares(lambda p: joint([d], kinds, np.r_[p, [1e6] * nsp], nsp, cav), q0, bounds=(lo, hi),
                      x_scale=np.abs(q0) * 0.01 + 1e-4, diff_step=2e-4, max_nfev=nfev, xtol=1e-12, ftol=1e-12)
    return s.x, (s.fun ** 2).sum(), len(s.fun)


def ep_locate(d):
    """g of the narrow E' line: zero crossing between the extrema of the
    high-pass-filtered derivative signal in the free-electron region."""
    B, y = d["B"], d["y"]
    k = 61
    hp = y - np.convolve(y, np.ones(k) / k, mode="same")
    gw = CMT * d["nu"] / B
    sel = np.where((gw > 1.9985) & (gw < 2.0030))[0]
    i_max = sel[np.argmax(hp[sel])]
    i_min = sel[np.argmin(hp[sel])]
    a, b = sorted((i_max, i_min))
    seg = hp[a:b + 1]
    j = np.where(np.sign(seg[:-1]) != np.sign(seg[1:]))[0]
    if len(j) == 0:
        return 2.0006
    j = a + j[len(j) // 2]
    Bz = B[j] - hp[j] * (B[j + 1] - B[j]) / (hp[j + 1] - hp[j])
    return float(np.clip(CMT * d["nu"] / Bz, 1.9990, 2.0024))


def main(dd, out):
    D = {f[:-4]: load(os.path.join(dd, f[:-4])) for f in os.listdir(dd) if f.endswith(".DSC")}
    blank = D["blank"]

    def rb(q):
        r, _ = joint([blank], ["e"], np.r_[q[2:4]], 0, (q[0], q[1]), ret=True)
        return r
    qb = least_squares(rb, [2.02, 30.0, 0.06, ep_locate(blank)], x_scale=[0.003, 2, 0.005, 0.0002]).x
    cav, g_blank = tuple(qb[:2]), float(qb[3])

    std = [D[k] for k in sorted(D) if k.startswith("std_cu")]
    smp = [D[k] for k in sorted(D) if k.startswith("sample")]
    ps, _, _ = single(D["std_cu"], ["cu", "e"], [2.08, 2.39, 30, 410, 0.7, 0.006, 0.014, 10, 25, 0.055, ep_locate(D["std_cu"])], cav)
    s, N, _, _ = fit_joint(std, ["cu", "e"], np.r_[ps, 40.0], 1, cav, nfev=20)
    kper = N[0] / 998.0

    cu1 = [2.06, 2.27, 45, 510, 0.55, 0.004, 0.01, 8, 18]
    cu2 = [2.05, 2.235, 55, 555, 0.6, 0.005, 0.012, 10, 22]
    rad = [2.0094, 2.0062, 2.0022, 17, 17, 94, 0.27]
    # the blank was recorded in the sample session: same E' line shape and field offset;
    # pin the E' width and position to the blank's, its amplitude stays free
    global EP_FIX
    EP_FIX = (float(qb[2]), float(qb[3]))
    e0 = list(EP_FIX)
    m = D["sample"]
    x1, c1, n = single(m, ["cu", "rad", "e"], cu1 + rad + e0, cav)
    x2, c2, _ = single(m, ["cu", "cu", "rad", "e"], list(x1[:9]) + cu2 + list(x1[9:]), cav)
    k1, k2 = len(x1) + 2 + 6, len(x2) + 3 + 6
    F = ((c1 - c2) / (k2 - k1)) / (c2 / (n - k2))
    present = fdist.sf(F, k2 - k1, n - k2) < 1e-6
    if present:
        s, N, _, _ = fit_joint(smp, ["cu", "cu", "rad", "e"], np.r_[x2, 40, 55, 3.0], 3, cav, nfev=20)
        res = dict(cu_I_uM=N[0] / kper, cu_II_uM=N[1] / kper, tempo_uM=N[2] / kper)
    else:
        s, N, _, _ = fit_joint(smp, ["cu", "rad", "e"], np.r_[x1, 40, 3.0], 2, cav, nfev=20)
        res = dict(cu_I_uM=N[0] / kper, cu_II_uM=0.0, tempo_uM=N[1] / kper)
    res = {k: float(v) for k, v in res.items()}
    res["cu_II_present"] = bool(present)
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
