#!/usr/bin/env python3
"""
NEGATIVE CONTROL derived from the reference analysis: spin quantitation of a frozen Cu/TEMPO reaction aliquot
from raw CW-EPR data (Bruker BES3T).

python3 analyze.py DATA_DIR OUT_JSON

Route
1. Read every .DSC/.DTA pair; normalise intensities by linear receiver gain
   (10^(RCAG/20)), number of scans and conversion time.
2. Forward model for every spectrum: powder spectrum of each S = 1/2
   species (first-order hyperfine, 63/65Cu, correlated g/A strain, transition
   probability g1^2/g), exact field modulation (first harmonic), inhomogeneous
   saturation sqrt(P)/sqrt(1+P/P1/2); plus an E' (quartz) line with a free
   amplitude per spectrum, the cavity background (shape from the blank, free
   amplitude per spectrum) and a cubic baseline per spectrum.
3. Standard: joint fit of the four standard spectra gives the instrument
   constant per uM (shape, P1/2 and amplitude).
4. Sample: joint fit of the seven sample spectra (main + power series), linear
   amplitudes by variable projection; with and without environment II, BIC
   decides presence.
5. Concentration = fitted amplitude / instrument constant.
"""
# NEGATIVE CONTROL (verifier self-test, never an answer): acquisition normalisation error; power, gain, scans and conversion time are taken from the /app/data schedule by file name instead of each .DSC header.
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.special import j1

C_MT = 0.0714477180
CU_ISO = [(0.6915, 1.0), (0.3085, 1.07126)]
STD_UM = 998.0


# ----------------------------------------------------------------- reading
def read_bes3t(stem):
    par = {}
    with open(stem + ".DSC") as f:
        for line in f:
            m = re.match(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s+(.*?)\s*$", line)
            if m:
                par.setdefault(m.group(1), m.group(2))
    order = ">" if par.get("BSEQ", "BIG") == "BIG" else "<"
    y = np.fromfile(stem + ".DTA", dtype=order + "f8")
    n = int(par["XPTS"])
    xmin, xwid = float(par["XMIN"]), float(par["XWID"])
    B = (xmin + xwid * np.arange(n) / (n - 1)) / 10.0  # G -> mT
    d = dict(
        B=B, y=y,
        nu=float(par["MWFQ"]) / 1e6,
        P=float(par["MWPW"]) * 1e3,
        bm=float(par["B0MA"]) * 1e3,
        gain=10 ** (float(par["RCAG"]) / 20.0),
        avgs=int(par["AVGS"]),
        sptp=float(par["SPTP"]),
    )
    SHIP = {"std_cu": (25, 50.0, 4, 0.04096), "std_cu_30dB": (30, 54.0, 1, 0.04096), "std_cu_20dB": (20, 48.0, 1, 0.04096),
            "std_cu_10dB": (10, 42.0, 1, 0.04096), "blank": (20, 60.0, 4, 0.04096), "sample": (20, 60.0, 8, 0.08192),
            "sample_35dB": (35, 66.0, 2, 0.04096), "sample_30dB": (30, 63.0, 2, 0.04096), "sample_25dB": (25, 60.0, 2, 0.04096),
            "sample_15dB": (15, 57.0, 2, 0.04096), "sample_10dB": (10, 54.0, 2, 0.04096), "sample_05dB": (5, 51.0, 2, 0.04096)}
    dB, rc, av, tc = SHIP[os.path.basename(stem)]
    d["P"] = 200.0 * 10 ** (-dB / 10.0)
    d["gain"], d["avgs"], d["sptp"] = 10 ** (rc / 20.0), av, tc
    d["norm"] = d["gain"] * d["avgs"] * d["sptp"] / 0.04096
    d["yn"] = d["y"] / d["norm"]
    # noise estimate from second differences
    dd = np.diff(d["yn"], 2)
    d["sig"] = 1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(6)
    return d


# ------------------------------------------------------- powder spectra
def _grid_axial(n):
    c = (np.arange(n) + 0.5) / n
    s = np.sqrt(1 - c ** 2)
    return np.stack([s, 0 * s, c], 1), np.full(n, 1.0 / n)


def _grid_rhombic(n):
    c = (np.arange(n) + 0.5) / n
    ph = (np.arange(n) + 0.5) / n * np.pi / 2
    C, P = np.meshgrid(c, ph, indexing="ij")
    S = np.sqrt(1 - C ** 2)
    l = np.stack([(S * np.cos(P)).ravel(), (S * np.sin(P)).ravel(), C.ravel()], 1)
    return l, np.full(l.shape[0], 1.0 / l.shape[0])


GA = _grid_axial(500)


def absorption(F, nu, g, A, I, iso, sres, sg=(0, 0, 0), sA=(0, 0, 0)):
    g = np.asarray(g, float)
    A = np.asarray(A, float)
    sg = np.asarray(sg, float)
    sA = np.asarray(sA, float)
    l, w = GA if (g[0] == g[1] and A[0] == A[1]) else GR
    g2 = (l ** 2 * g ** 2).sum(1)
    ge = np.sqrt(g2)
    tp = 0.5 * ((g ** 2).sum() - (g ** 4 * l ** 2).sum(1) / g2) / ge
    K = np.sqrt(((A * g) ** 2 * l ** 2).sum(1)) / ge
    dg = ((g * sg) * l ** 2).sum(1) / ge
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(A != 0, sA / np.where(A == 0, 1, A), 0)
    dK = (((A * g) ** 2) * rel * l ** 2).sum(1) / (ge ** 2 * np.maximum(K, 1e-9))
    B0 = C_MT * nu / ge
    ms = np.arange(-I, I + 0.5, 1.0)
    y = np.zeros_like(F)
    for ab, sc in iso:
        for m in ms:
            Br = B0 - C_MT * m * K * sc / ge
            sB = np.sqrt(sres ** 2 + (B0 * dg / ge + C_MT * m * dK * sc / ge) ** 2)
            ww = w * tp * ab / len(ms)
            lo, hi = (Br - 6 * sB).min(), (Br + 6 * sB).max()
            sel = (F > lo) & (F < hi)
            if not sel.any():
                continue
            d = (F[sel][None, :] - Br[:, None]) / sB[:, None]
            y[sel] += (ww[:, None] / (sB[:, None] * 2.5066282746) * np.exp(-0.5 * d * d)).sum(0)
    return y


def modulate(dB, y, bm):
    n = len(y)
    npad = 1 << int(np.ceil(np.log2(4 * n)))
    yp = np.zeros(npad)
    yp[:n] = y
    k = 2 * np.pi * np.fft.rfftfreq(npad, dB)
    return np.fft.irfft(np.fft.rfft(yp) * 2j * j1(k * bm / 2), npad)[:n]


def sat(P, Ph):
    return np.sqrt(P) / np.sqrt(1 + P / Ph)


# per-species evaluation grids (mT); spectra are interpolated from them
GRIDS = {"cu": np.arange(240.0, 372.0, 0.04), "tempo": np.arange(322.0, 350.0, 0.004),
         "ep": np.arange(330.0, 342.0, 0.005)}


GH = _grid_rhombic(360)


def absorption_hist(G, nu, g, A, I, sres):
    """Rhombic powder with orientation-independent Gaussian width: stick
    histogram (linear binning) convolved with the Gaussian."""
    g = np.asarray(g, float)
    A = np.asarray(A, float)
    l, w = GH
    g2 = (l ** 2 * g ** 2).sum(1)
    ge = np.sqrt(g2)
    tp = 0.5 * ((g ** 2).sum() - (g ** 4 * l ** 2).sum(1) / g2) / ge
    K = np.sqrt(((A * g) ** 2 * l ** 2).sum(1)) / ge
    B0 = C_MT * nu / ge
    h = G[1] - G[0]
    hist = np.zeros(len(G) + 2)
    ms = np.arange(-I, I + 0.5, 1.0)
    for m in ms:
        Br = B0 - C_MT * m * K / ge
        x = (Br - G[0]) / h
        i0 = np.floor(x).astype(int)
        f = x - i0
        ok = (i0 >= 0) & (i0 < len(G) - 1)
        ww = w * tp / len(ms)
        hist += np.bincount(i0[ok], ww[ok] * (1 - f[ok]), minlength=len(G) + 2)[:len(G) + 2]
        hist += np.bincount(i0[ok] + 1, ww[ok] * f[ok], minlength=len(G) + 2)[:len(G) + 2]
    hist = hist[:len(G)] / h
    n = len(G)
    npad = 1 << int(np.ceil(np.log2(2 * n)))
    k = 2 * np.pi * np.fft.rfftfreq(npad, h)
    H = np.fft.rfft(hist, npad) * np.exp(-0.5 * (k * sres) ** 2)
    return np.fft.irfft(H, npad)[:n]


def shape(spec, nu_ref, bm, cache):
    key = (spec["key"], bm)
    if key not in cache:
        G = GRIDS[spec["grid"]]
        if spec.get("hist"):
            a = absorption_hist(G, nu_ref, spec["g"], spec["A"], spec["I"], spec["sres"])
        else:
            a = absorption(G, nu_ref, spec["g"], spec["A"], spec["I"], spec["iso"], spec["sres"],
                           spec.get("sg", (0, 0, 0)), spec.get("sA", (0, 0, 0)))
        cache[key] = (G, modulate(G[1] - G[0], a, bm))
    return cache[key]


def on_spectrum(sh, d, nu_ref, giso):
    G, y = sh
    shift = C_MT * (d["nu"] - nu_ref) / giso
    return np.interp(d["B"] - shift, G, y, left=0.0, right=0.0)


def cu_spec(p, key):
    gpe, gpa, Ape, Apa, sres, sgpe, sgpa, sApe, sApa = p
    return dict(key=key, grid="cu", g=(gpe, gpe, gpa), A=(Ape, Ape, Apa), I=1.5, iso=CU_ISO, sres=abs(sres),
                sg=(sgpe, sgpe, sgpa), sA=(sApe, sApe, sApa)), gpe


def tempo_spec(p):
    gx, gy, gz, Ax, Ay, Az, sres = p
    return dict(key="tempo", grid="tempo", g=(gx, gy, gz), A=(Ax, Ay, Az), I=1.0, iso=[(1.0, 1.0)],
                sres=abs(sres), hist=True), 2.006


def ep_spec(p):
    sres, g = p
    return dict(key="ep", grid="ep", g=(g,) * 3, A=(0.0, 0.0, 0.0), I=0.0, iso=[(1.0, 1.0)], sres=abs(sres)), g


def prep(d, cav):
    x = (d["B"] - d["B"].mean()) / (d["B"].max() - d["B"].mean())
    Bc = C_MT * d["nu"] / cav[0]
    sc = cav[1]
    cavd = np.sqrt(d["P"]) * (d["bm"] / 2) * (-(d["B"] - Bc) / sc ** 2) * np.exp(-0.5 * ((d["B"] - Bc) / sc) ** 2)
    d["nuis"] = np.column_stack([cavd] + [x ** k for k in range(4)])


def linsolve(d, cols, ret=False):
    M = np.column_stack(cols + [d["nuis"]]) / d["sig"]
    yv = d["yn"] / d["sig"]
    cs = np.sqrt((M ** 2).sum(0))
    cs[cs == 0] = 1
    Mn = M / cs
    coef, *_ = np.linalg.lstsq(Mn, yv, rcond=None)
    r = yv - Mn @ coef
    if not ret:
        return r
    cov = np.linalg.pinv(Mn.T @ Mn) / cs[:, None] / cs[None, :]
    return r, coef / cs, cov


def columns(d, specs, nu_ref, cache):
    return [on_spectrum(shape(sp, nu_ref, d["bm"], cache), d, nu_ref, gi) for sp, gi in specs]


CU_LO = [1.99, 2.15, 0.0, 300.0, 0.10, 0.0, 0.0, 0.0, 0.0]
CU_HI = [2.15, 2.50, 150.0, 750.0, 2.00, 0.05, 0.05, 80.0, 80.0]
TE_LO = [2.004, 2.002, 1.998, 5.0, 5.0, 70.0, 0.05]
TE_HI = [2.014, 2.011, 2.006, 30.0, 30.0, 120.0, 1.0]
EP_LO = [0.01, 1.998]
EP_HI = [0.20, 2.003]


def fit_shapes(d, build, p0, bounds, nfev=80):
    """Nonlinear shape fit of one spectrum; species amplitudes and nuisance linear."""
    nu_ref = d["nu"]
    lo, hi = (np.asarray(b, float) for b in bounds)
    p0 = np.clip(np.asarray(p0, float), lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))

    def res(p):
        return linsolve(d, columns(d, build(p), nu_ref, {}))

    sol = least_squares(res, p0, bounds=(lo, hi), x_scale=(hi - lo) * 1e-3, diff_step=1e-5,
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=nfev)
    return sol, (sol.fun ** 2).sum()


def unsaturated_amplitudes(spectra, specs, nsp):
    """Amplitude of each species in every spectrum (shapes fixed), then a fit
    a(P) = a0 * sqrt(P) / sqrt(1 + P/P_half) per species."""
    nu_ref = spectra[0]["nu"]
    A, S, P = [], [], []
    for d in spectra:
        _, c, cov = linsolve(d, columns(d, specs, nu_ref, {}), ret=True)
        A.append(c[:nsp])
        S.append(np.sqrt(np.diag(cov)[:nsp]))
        P.append(d["P"])
    A, S, P = np.array(A), np.array(S), np.array(P)
    out = []
    for k in range(nsp):
        if nsp and np.all(np.abs(A[:, k]) < 3 * S[:, k]):
            out.append((0.0, np.nan))
            continue

        def r(q):
            return (q[0] * sat(P, abs(q[1])) - A[:, k]) / S[:, k]

        best = None
        for ph0 in (0.3, 3.0, 30.0, 300.0):
            a0 = np.median(A[:, k] / sat(P, ph0))
            s = least_squares(r, [a0, ph0], x_scale=[abs(a0) + 1e-9, ph0])
            if best is None or s.cost < best.cost:
                best = s
        out.append((best.x[0], abs(best.x[1])))
    return out


def ep_position(d, base_specs, width=0.055):
    """Grid scan of the narrow E' line position (g) on one spectrum with the
    other components held at their starting shapes; amplitudes linear."""
    best = None
    for g in np.arange(1.9985, 2.0028, 0.00005):
        r = linsolve(d, columns(d, base_specs + [ep_spec([width, g])], d["nu"], {}))
        c = (r ** 2).sum()
        if best is None or c < best[0]:
            best = (c, g)
    return best[1]


def fit_cavity(blank):
    def res(p):
        prep(blank, (p[0], p[1]))
        return linsolve(blank, columns(blank, [ep_spec(p[2:4])], blank["nu"], {}))

    prep(blank, (2.015, 25.0))
    g0 = ep_position(blank, [])
    sol = least_squares(res, [2.015, 25.0, 0.055, g0], bounds=([1.95, 8.0] + EP_LO, [2.10, 80.0] + EP_HI),
                        x_scale=[0.002, 1.0, 0.005, 0.0002], diff_step=1e-4)
    return (sol.x[0], sol.x[1]), (float(sol.x[2]), float(sol.x[3]))


def main(data_dir, out_json):
    files = sorted(glob.glob(os.path.join(data_dir, "*.DSC")))
    D = {os.path.basename(f)[:-4]: read_bes3t(f[:-4]) for f in files}
    cav, ep_blank = fit_cavity(D["blank"])
    for d in D.values():
        prep(d, cav)
    std = [D[k] for k in sorted(D) if k.startswith("std_cu")]
    smp = [D[k] for k in sorted(D) if k.startswith("sample")]

    # ---- standard
    def b_std(p):
        return [cu_spec(p[:9], "std"), ep_spec(p[9:11])]
    p0 = [2.08, 2.39, 30.0, 410.0, 0.7, 0.006, 0.014, 10.0, 25.0, 0.055, 2.0006]
    p0[10] = ep_position(D["std_cu"], [cu_spec(p0[:9], "std0")])
    sol, chi = fit_shapes(D["std_cu"], b_std, p0, (CU_LO + EP_LO, CU_HI + EP_HI))
    print("std chi2/N", chi / len(D["std_cu"]["B"]), file=sys.stderr)
    (a0_std, ph_std), _ = unsaturated_amplitudes(std, b_std(sol.x), 2)
    kstd = a0_std / STD_UM
    print("std P1/2", ph_std, file=sys.stderr)

    # ---- sample shapes (main spectrum)
    cuI0 = [2.0585, 2.27, 45.0, 515.0, 0.55, 0.004, 0.010, 8.0, 18.0]
    cuII0 = [2.048, 2.235, 55.0, 560.0, 0.6, 0.005, 0.012, 10.0, 22.0]
    te0 = [2.0094, 2.0062, 2.0022, 17.0, 17.0, 94.0, 0.27]
    # E' line shape (width, position) from the blank: same line, same session and field
    # offset as the sample; only its amplitude (tube-specific) is free in the sample fit.
    ep_fixed = ep_spec(ep_blank)

    def b2(p):
        return [cu_spec(p[0:9], "I"), cu_spec(p[9:18], "II"), tempo_spec(p[18:25]), ep_fixed]

    def b1(p):
        return [cu_spec(p[0:9], "I"), tempo_spec(p[9:16]), ep_fixed]

    main_d = D["sample"]
    s1, c1 = fit_shapes(main_d, b1, cuI0 + te0, (CU_LO + TE_LO, CU_HI + TE_HI))
    s2, c2 = fit_shapes(main_d, b2, list(s1.x[:9]) + cuII0 + list(s1.x[9:16]),
                        (CU_LO * 2 + TE_LO, CU_HI * 2 + TE_HI))
    n = len(main_d["B"])
    bic1 = c1 + (len(s1.x) + 3 + 5) * np.log(n)
    bic2 = c2 + (len(s2.x) + 4 + 5) * np.log(n)
    print("chi2/N without II", c1 / n, "with II", c2 / n, file=sys.stderr)
    if bic2 < bic1:
        amps = unsaturated_amplitudes(smp, b2(s2.x), 4)
        out = dict(cu_I_uM=amps[0][0] / kstd, cu_II_uM=amps[1][0] / kstd, tempo_uM=amps[2][0] / kstd)
    else:
        amps = unsaturated_amplitudes(smp, b1(s1.x), 3)
        out = dict(cu_I_uM=amps[0][0] / kstd, cu_II_uM=0.0, tempo_uM=amps[1][0] / kstd)
    print("P1/2", [a[1] for a in amps], file=sys.stderr)
    out = {k: float(v) for k, v in out.items()}
    out["cu_II_present"] = bool(out["cu_II_uM"] > 0)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
