"""Negative controls: the reference solution with one step replaced (env VARIANT):
  plainblank    the mean raw blank is subtracted (no smoothing, no per-injection scale/offset)
  noexcipient   the placebo peak X is not part of the per-injection fit
  linear        the detector is treated as linear (stray-light fraction 0)
  equalweights  each compound spectrum is the plain mean of its low and high standard
  nosst         D is located freely in each sample instead of relative to B from the
                resolution solution
  arank3        no stray-light correction; instead A is given three spectral components
                (SVD of its standards), so the non-linear part is absorbed as "more A"
  atemplate     A is not resolved as a free profile: each injection is fitted with a shifted,
                scaled copy of the A 100 % standard and its time derivative (plus the B, C,
                D, X templates), i.e. the sample's A band is assumed to look like the standard's
usage: VARIANT=... python3 shortcut_controls.py DATA_DIR OUT_JSON
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import sys
V = os.environ.get("VARIANT", "")

# usage: python solve.py [DATA_DIR [OUT_JSON]]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("HPLC_DATA", "/app/data"))
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("HPLC_OUT", "/app/output/results.json"))


def load():
    seq = json.loads((DATA / "sequence.json").read_text())
    mats = {}
    for e in seq["sequence"]:
        arr = np.loadtxt(DATA / e["file"], delimiter=",", skiprows=1)
        mats[e["file"][:-4]] = arr[:, 1:]
        t = arr[:, 0]
    with open(DATA / seq["sequence"][0]["file"]) as f:
        wl = np.array([float(h[1:]) for h in f.readline().strip().split(",")[1:]])
    return seq, t, wl, mats


def main():
    seq, t, wl, X = load()
    dt = t[1] - t[0]
    blanks = [e["file"][:-4] for e in seq["sequence"] if e["type"] == "blank"]
    B0 = np.mean([X[b] for b in blanks], axis=0)
    B0 = B0 - B0[(t > 0.5) & (t < 1.5)].mean(0)
    # the gradient baseline is smooth: low-pass it so that blank noise is not
    # copied into every injection (it would be common to all of them)
    # (quadratic Savitzky-Golay keeps the curvature of the gradient hump)
    from scipy.signal import savgol_filter
    B0 = savgol_filter(B0, 241, 2, axis=0, mode="interp")
    if V == "plainblank":
        Braw = np.mean([X[b] for b in blanks], axis=0)
    quiet = ((t > 0.5) & (t < 3.2)) | ((t > 5.85) & (t < 7.4)) | ((t > 8.4) & (t < 9.9))

    def debase(Y):
        # Y ~ alpha * B0 + beta(lambda) on quiet regions
        G = B0[quiet] - B0[quiet].mean(0)
        H = Y[quiet] - Y[quiet].mean(0)
        alpha = (G * H).sum() / (G * G).sum()
        beta = Y[quiet].mean(0) - alpha * B0[quiet].mean(0)
        return Y - alpha * B0 - beta

    Yc = {k: (v - Braw) if V == "plainblank" else debase(v) for k, v in X.items()}
    stds = {e["file"][:-4]: e for e in seq["sequence"] if e["type"] == "standard"}
    Astd = [k for k, e in stds.items() if e["compound"] == "A"]
    win = (t > 3.3) & (t < 5.85)

    # --- stray light from the A standards
    def lin(Y, s):
        v = 10 ** (-Y) * (1 + s) - s
        return -np.log10(np.clip(v, 1e-12, None))

    # stray light makes the absorbance of a pure band non-bilinear: the spectrum
    # flattens where the absorbance is high. Choose s so that every pure A
    # standard is rank one (one spectrum x one elution profile) after linearisation.
    def spread(s):
        tot = 0.0
        for k in Astd:
            L = lin(Yc[k][win], s)
            L = L[L.max(1) > 0.02]
            sv = np.linalg.svd(L, compute_uv=False)
            tot += (sv[1:] ** 2).sum()
        return tot
    s = 0.0 if V in ("linear", "arank3") else minimize_scalar(spread, bounds=(0, 3e-3), method="bounded", options={"xatol": 1e-7}).x
    print("stray light fraction %.2e" % s)
    Z = {k: lin(v, s) for k, v in Yc.items()}

    # --- spectra and templates
    comp = {}

    def rank1(blocks):
        """matched-filter rank-1 fit of several injections of one compound:
        Z_j(t, wl) ~ conc_j * p_j(t) * S(wl); p_j unit-sum, S per mg/mL."""
        S = sum(Zj[win].sum(0) / cj for Zj, cj in blocks) / len(blocks)
        for _ in range(20):
            profs = []
            for Zj, cj in blocks:
                p = Zj @ S / (S @ S) / cj
                p[~win] = 0
                core = p > 0.02 * p.max()
                core = np.convolve(core, np.ones(41), "same") > 0      # peak region +-5 s
                p[~core] = 0
                profs.append(p / p.sum())
            num = sum(cj * (pj[:, None] * Zj).sum(0) for (Zj, cj), pj in zip(blocks, profs))
            den = sum(cj * cj * (pj * pj).sum() for (Zj, cj), pj in zip(blocks, profs))
            S = num / den
        if V == "equalweights":
            S = sum((cj * pj[:, None] * Zj).sum(0) / (cj * cj * (pj * pj).sum()) for (Zj, cj), pj in zip(blocks, profs)) / len(blocks)
        return S, profs

    for c in "BCD":
        ks = sorted((k for k, e in stds.items() if e["compound"] == c), key=lambda k: stds[k]["concentration_mg_per_mL"])
        S, profs = rank1([(Z[k], stds[k]["concentration_mg_per_mL"]) for k in ks])
        comp[c] = (S, profs[-1])            # template profile from the higher standard
    # placebo peak X: spectrum and profile from the placebo injection (window 3.45-3.85)
    xw = (t > 3.45) & (t < 3.9)
    Sx = Z["placebo"][xw].sum(0)
    px = Z["placebo"] @ Sx / (Sx @ Sx)
    px[~xw] = 0
    comp["X"] = (Sx, px / px.sum())        # amount in placebo units (1 = as in placebo)
    SA = np.mean([Z[k][win].sum(0) / stds[k]["concentration_mg_per_mL"] for k in Astd], axis=0)

    # arank3: A as a 3-component spectral subspace from its standards (absorbs the
    # stray-light distortion instead of correcting the detector)
    UA = np.linalg.svd(np.vstack([Z[k][win] - np.median(Z[k][win], 0) for k in Astd]), full_matrices=False)[2][:3].T
    freq = np.fft.rfftfreq(t.size, d=dt)
    A100 = Z[sorted(Astd, key=lambda k: stds[k]["concentration_mg_per_mL"])[1]]

    def shifted(p, d):
        # band-limited (Fourier) shift; linear interpolation would broaden the template
        return np.fft.irfft(np.fft.rfft(p) * np.exp(-2j * np.pi * freq * d), n=t.size)

    def fit(Zi, dD_offset=None):
        Zw = Zi[win]
        u = SA / np.linalg.norm(SA)
        P = np.eye(len(wl)) - (UA @ UA.T if V == "arank3" else np.outer(u, u))
        names = ["B", "C", "D"] if V == "noexcipient" else ["B", "C", "D", "X"]
        d = {n: 0.0 for n in names}

        def solve(d):
            cols = [np.outer(shifted(comp[n][1], d[n])[win], comp[n][0]) for n in names]
            if V == "atemplate":
                At = np.fft.irfft(np.fft.rfft(A100, axis=0) * np.exp(-2j * np.pi * freq * d.get("A", 0.0))[:, None], n=t.size, axis=0)[win]
                cols = cols + [At, np.gradient(At, dt, axis=0)]
                M = np.stack([c.ravel() for c in cols], 1)
                y = Zw.ravel()
            else:
                M = np.stack([(c @ P).ravel() for c in cols], 1)
                y = (Zw @ P).ravel()
            c, *_ = np.linalg.lstsq(M, y, rcond=None)
            r = y - M @ c
            return c, r, M
        free = [n for n in ["B", "C", "X"] if n in names] + (["D"] if dD_offset is None else [])
        if V == "atemplate":
            free = ["A"] + free
            d["A"] = 0.0
        for it in range(3):
            for n in free:
                def obj(x):
                    dd = dict(d)
                    dd[n] = x
                    return (solve(dd)[1] ** 2).sum()
                d[n] = minimize_scalar(obj, bounds=(-0.04, 0.04), method="bounded", options={"xatol": 1e-5}).x
            # in a sample D is too small to locate by itself under A; its position
            # relative to B is taken from the system-suitability solution
            if dD_offset is not None:
                d["D"] = d["B"] + dD_offset
        c, r, M = solve(d)
        s2 = (r @ r) / (r.size - M.shape[1] - (0 if V == "atemplate" else Zw.shape[0]))
        cov = np.linalg.inv(M.T @ M) * s2
        if V == "atemplate":
            return dict(zip(names, c)), dict(zip(names, np.sqrt(np.diag(cov)))), c[len(names)], d
        rest = Zw - sum(ci * np.outer(shifted(comp[n][1], d[n])[win], comp[n][0]) for ci, n in zip(c, names))
        a = rest @ SA / (SA @ SA) if V != "arank3" else (rest @ UA @ UA.T).sum(1)
        return dict(zip(names, c)), dict(zip(names, np.sqrt(np.diag(cov)))), a.sum(), d

    # D position relative to B from the system-suitability solution (D spiked)
    sst = next(e["file"][:-4] for e in seq["sequence"] if e["type"] == "system_suitability")
    _, _, _, dsst = fit(Z[sst])
    dD_offset = dsst["D"] - dsst["B"]
    print("D-B retention offset from the resolution solution %.4f min" % dD_offset)

    # A calibration through the three standards (linear, free intercept)
    xs, ys = [], []
    for k in Astd:
        _, _, aA, _ = fit(Z[k])
        xs.append(stds[k]["concentration_mg_per_mL"])
        ys.append(aA)
    slope, icpt = np.polyfit(xs, ys, 1)
    print("A calibration slope %.5f intercept %.2e" % (slope, icpt))
    nominal = seq["nominal_A_mg_per_mL"]
    res = {"A": [], "B": [], "C": [], "D": [], "zD": []}
    for e in seq["sequence"]:
        if e["type"] != "sample":
            continue
        k = e["file"][:-4]
        c, se, aA, d = fit(Z[k], None if V == "nosst" else dD_offset)
        res["A"].append((aA - icpt) / slope)
        for n in "BCD":
            res[n].append(c[n])
        res["zD"].append(c["D"] / se["D"])
        print(k, "A %.5f B %.6f C %.6f D %.6f (z %.1f) X %.3f shifts %s" % (
            res["A"][-1], c["B"], c["C"], c["D"], c["D"] / se["D"], c.get("X", 0.0), {n: round(v, 4) for n, v in d.items()}))
    present = bool(min(res["zD"]) > 5)
    out = {
        "assay_A_percent": round(100 * np.mean(res["A"]) / nominal, 3),
        "impurity_B_percent": round(100 * np.mean(res["B"]) / nominal, 4),
        "impurity_C_percent": round(100 * np.mean(res["C"]) / nominal, 4),
        "impurity_D_present": present,
        "impurity_D_percent": round(100 * np.mean(res["D"]) / nominal, 4) if present else 0.0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
