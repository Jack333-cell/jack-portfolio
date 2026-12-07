"""Structurally independent analysis used to check the tolerances.

Differences from the reference solution:
- baseline: the blank smoothed by a least-squares cubic spline, scaled per
  wavelength, plus a quadratic in time per wavelength, fitted on peak-free regions
  (reference: Savitzky-Golay smoothed blank, one scale factor and a constant per
  wavelength);
- stray light: chosen so that the 232/276 nm absorbance ratio inside the pure A
  bands does not depend on the absorbance level (reference: each pure A standard
  must be rank one after linearisation);
- spectra and templates: leading singular vectors of each standard's window,
  combined over the low and high standards with weights proportional to the
  squared concentration (reference: matched-filter rank-1 iterations, template
  from the high standard);
- retention shifts: started from the cross-correlation of each component's
  per-time-point unmixed profile with its template, refined by a golden-section
  search on the LSQR residual (reference: bounded scalar search on the projected
  residual);
- final fit: one joint sparse linear least-squares problem with the free A profile
  and the four template amounts as unknowns (reference: projection along the A
  spectrum), solved with LSQR;
- D present if the D amount in the mean of the three sample injections exceeds
  6 standard errors of the mean (replicate scatter).
Usage: python independent_solver.py DATADIR OUT.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, diags, hstack, kron, identity
from scipy.sparse.linalg import lsqr


def main(d, outp):
    d = Path(d)
    seq = json.loads((d / "sequence.json").read_text())
    X = {}
    for e in seq["sequence"]:
        a = np.loadtxt(d / e["file"], delimiter=",", skiprows=1)
        X[e["file"][:-4]] = a[:, 1:]
        t = a[:, 0]
    dt = t[1] - t[0]
    nw = next(iter(X.values())).shape[1]
    wl = np.arange(210, 210 + 2 * nw, 2)
    blank = np.mean([X[e["file"][:-4]] for e in seq["sequence"] if e["type"] == "blank"], axis=0)
    # smooth the blank with a least-squares cubic spline (knots every 0.5 min) per
    # wavelength, so that its noise is not used as a regressor
    from scipy.interpolate import make_lsq_spline
    knots = np.r_[[t[0]] * 4, np.arange(0.5, 9.5, 0.5), [t[-1]] * 4]
    blank = np.column_stack([make_lsq_spline(t, blank[:, j], knots, k=3)(t) for j in range(blank.shape[1])])
    quiet = ((t > 0.6) & (t < 3.25)) | ((t > 5.9) & (t < 7.35)) | ((t > 8.5) & (t < 9.9))
    tq = (t - 5.0) / 5.0
    G = np.stack([np.ones_like(t), tq, tq ** 2], 1)

    def debase(Y):
        if os.environ.get("IND_BASE") == "ref":
            Gq = blank[quiet] - blank[quiet].mean(0)
            Hq = Y[quiet] - Y[quiet].mean(0)
            al = (Gq * Hq).sum() / (Gq * Gq).sum()
            return Y - al * blank - (Y[quiet].mean(0) - al * blank[quiet].mean(0))
        out = np.empty_like(Y)
        for j in range(nw):
            A = np.column_stack([blank[:, j], G])
            c, *_ = np.linalg.lstsq(A[quiet], Y[quiet, j], rcond=None)
            out[:, j] = Y[:, j] - A @ c
        return out

    Y = {k: debase(v) for k, v in X.items()}
    std = {e["file"][:-4]: e for e in seq["sequence"] if e["type"] == "standard"}
    win = (t > 3.3) & (t < 5.85)
    j232, j276 = int(np.argmin(abs(wl - 232))), int(np.argmin(abs(wl - 276)))
    Ak = sorted((k for k in std if std[k]["compound"] == "A"), key=lambda k: std[k]["concentration_mg_per_mL"])

    def lin(Ym, s):
        return -np.log10(np.clip(10 ** (-Ym) * (1 + s) - s, 1e-12, None))

    # within a pure A band the 232/276 nm absorbance ratio must not depend on how
    # high the absorbance is; regress the ratio on the 276 nm absorbance across all
    # three A standards and choose s that makes the slope zero
    def ratio_slope(s):
        xs_, ys_ = [], []
        for k in Ak:
            L = lin(Y[k][win], s)
            m = L[:, j276] > 0.05
            xs_.append(L[m, j276])
            ys_.append(L[m, j232] / L[m, j276])
        return np.polyfit(np.concatenate(xs_), np.concatenate(ys_), 1)[0]
    s = brentq(ratio_slope, 0.0, 3e-3) if ratio_slope(0) * ratio_slope(3e-3) < 0 else 0.0
    Z = {k: lin(v, s) for k, v in Y.items()}

    # spectra / templates by SVD of each standard window
    def svd1(M):
        u, sv, vt = np.linalg.svd(M, full_matrices=False)
        p, S = u[:, 0] * sv[0], vt[0]
        if S.sum() < 0:
            p, S = -p, -S
        return p, S

    freq = np.fft.rfftfreq(t.size, d=dt)

    def shift(p, dd):
        return np.fft.irfft(np.fft.rfft(p) * np.exp(-2j * np.pi * freq * dd), n=t.size)

    def centroid(p, m):
        w = np.clip(p * m, 0, None)
        return (t * w).sum() / w.sum()

    spec, templ = {}, {}
    for c in "BCD":
        ks = sorted((k for k in std if std[k]["compound"] == c), key=lambda k: std[k]["concentration_mg_per_mL"])
        Ss, ps = [], []
        for k in ks:
            p, S = svd1(Z[k][win])
            full = np.zeros(t.size)
            full[win] = p
            # keep the peak (above 2 % of its height, padded by 10 s); outside it is only noise
            m = np.convolve(full > 0.02 * full.max(), np.ones(81), "same") > 0
            full[~m] = 0
            area = full.sum()
            Ss.append(S * area / std[k]["concentration_mg_per_mL"])
            ps.append(full / area)
        w = np.array([std[k]["concentration_mg_per_mL"] for k in ks]) ** 2   # signal-to-noise weights
        S = (w[:, None] * np.array(Ss)).sum(0) / w.sum()
        m = np.convolve(ps[-1] > 0.02 * ps[-1].max(), np.ones(81), "same") > 0
        ref = ps[-1]
        al = [shift(p, centroid(ref, m) - centroid(p, m)) for p in ps]
        prof = (w[:, None] * np.array(al)).sum(0) / w.sum()
        prof[~m] = 0
        spec[c], templ[c] = S, prof / prof.sum()
    xw = (t > 3.45) & (t < 3.9)
    p, S = svd1(Z["placebo"][xw])
    full = np.zeros(t.size)
    full[xw] = p
    full[(t < t[np.argmax(full)] - 0.15)] = 0
    spec["X"], templ["X"] = S * full.sum(), full / full.sum()
    SA = np.mean([Z[k][win].sum(0) / std[k]["concentration_mg_per_mL"] for k in Ak], axis=0)

    names = ["B", "C", "D", "X"]
    allS = np.array([SA] + [spec[n] for n in names]).T
    wins = {"B": (t > 5.12) & (t < 5.7), "C": (t > 3.42) & (t < 3.7), "D": (t > 4.98) & (t < 5.3),
            "X": (t > 3.5) & (t < 3.85)}
    tw = np.where(win)[0]
    nt = tw.size

    def xcorr_shift(prof, tmpl):
        # shift maximising the overlap of the unmixed profile with the template,
        # evaluated near the template apex (parabolic refinement on a 1 ms grid)
        apex = t[np.argmax(tmpl)]
        m = (t > apex - 0.08) & (t < apex + 0.12)
        grid = np.arange(-0.03, 0.0301, 0.001)
        cc = np.array([(prof[m] * shift(tmpl, g)[m]).sum() for g in grid])
        i = int(np.clip(np.argmax(cc), 1, grid.size - 2))
        den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        return grid[i] + (0.5 * 0.001 * (cc[i - 1] - cc[i + 1]) / den if den != 0 else 0.0)

    def shifts(Zi):
        C, *_ = np.linalg.lstsq(allS, Zi.T, rcond=None)
        return {n: xcorr_shift(C[i + 1], templ[n]) for i, n in enumerate(names)}

    sst = next(e["file"][:-4] for e in seq["sequence"] if e["type"] == "system_suitability")
    off = 0.0

    Ablock = kron(identity(nt, format="csr"), csr_matrix(SA[:, None])).tocsc()

    def solve(Zi, dd):
        cols = [shift(templ[n], dd[n])[tw][:, None] * spec[n][None, :] for n in names]
        Mb = csr_matrix(np.stack([c.ravel() for c in cols], 1))
        M = hstack([Ablock, Mb]).tocsr()
        y = Zi[tw].ravel()
        # column scaling: the A block and the trace templates differ by orders of
        # magnitude, which slows LSQR down badly without it
        sc = 1.0 / np.sqrt(np.asarray(M.multiply(M).sum(0)).ravel())
        Ms = M @ diags(sc)
        out = lsqr(Ms, y, atol=1e-15, btol=1e-15, iter_lim=50000)
        return out[0] * sc, out[3]     # solution, residual norm

    def fit(Zi, refine=True, d_free=False):
        # shifts: cross-correlation start, then refined by a golden-section search on
        # the residual of the joint linear problem; D placed relative to B
        dd = shifts(Zi)
        dd["D"] = dd["B"] + off
        if refine:
            from scipy.optimize import minimize_scalar
            for n in (["B", "C", "X"] + (["D"] if d_free else [])):
                def obj(x):
                    d2 = dict(dd)
                    d2[n] = x
                    if n == "B" and not d_free:
                        d2["D"] = x + off
                    return solve(Zi, d2)[1]
                dd[n] = minimize_scalar(obj, bracket=(dd[n] - 0.004, dd[n] + 0.004), tol=1e-3).x
                if n == "B" and not d_free:
                    dd["D"] = dd["B"] + off
        sol, _ = solve(Zi, dd)
        return sol[:nt].sum(), dict(zip(names, sol[nt:])), dd

    _, _, dsst = fit(Z[sst], d_free=True)
    off = dsst["D"] - dsst["B"]
    xs = [std[k]["concentration_mg_per_mL"] for k in Ak]
    ys = [fit(Z[k], refine=False)[0] for k in Ak]
    sl, ic = np.polyfit(xs, ys, 1)
    nom = seq["nominal_A_mg_per_mL"]
    res = {"A": [], "B": [], "C": [], "D": []}
    for e in seq["sequence"]:
        if e["type"] != "sample":
            continue
        aA, c, _ = fit(Z[e["file"][:-4]])
        res["A"].append((aA - ic) / sl)
        for n in "BCD":
            res[n].append(c[n])
    dmean = np.mean(res["D"])
    dsem = np.std(res["D"], ddof=1) / np.sqrt(len(res["D"]))
    present = bool(dmean > 6 * max(dsem, 1e-12))
    out = {
        "assay_A_percent": float(100 * np.mean(res["A"]) / nom),
        "impurity_B_percent": float(100 * np.mean(res["B"]) / nom),
        "impurity_C_percent": float(100 * np.mean(res["C"]) / nom),
        "impurity_D_present": present,
        "impurity_D_percent": float(100 * dmean / nom) if present else 0.0,
    }
    print("stray %.2e" % s, json.dumps(out))
    Path(outp).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
