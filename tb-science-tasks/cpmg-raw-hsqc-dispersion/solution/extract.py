"""Stage 0 of the reference solution: peak intensities from the raw 2D planes.

1. Each plane is divided by its number of scans (signal per scan).
2. Shapes: on the scan-weighted mean of all planes of a field, every listed site starts
   at its exact 15N shift and listed 1H shift; additional peaks are found as residual
   maxima above 12 sigma and added as unassigned components. Components are grouped into
   clusters (close in both dimensions); each cluster window is fitted with products of
   Lorentzians (centre and half width in each dimension, amplitude) plus a constant.
3. Amplitudes: with the shapes fixed, every plane is fitted by linear least squares in
   each cluster window (one amplitude per component plus a constant offset).
Returns a DataFrame with columns site, field_1H_MHz, nu_cpmg_Hz, replicate, intensity.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares


def lor(x, c, w):
    return 1.0 / (1.0 + ((x - c) / w) ** 2)


def noise_sd(img):
    """Robust per-point noise from the median absolute deviation of first differences."""
    d = np.diff(img, axis=1).ravel()
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def clusters(comps, dn=0.8, dh=0.10):
    n = len(comps)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if abs(comps[i]["n"] - comps[j]["n"]) < dn and abs(comps[i]["h"] - comps[j]["h"]) < dh:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def fit_window(img, H, N, comps, idx, sd):
    nmin = min(comps[i]["n"] for i in idx) - 0.9
    nmax = max(comps[i]["n"] for i in idx) + 0.9
    hmin = min(comps[i]["h"] for i in idx) - 0.12
    hmax = max(comps[i]["h"] for i in idx) + 0.12
    jn = np.where((N >= nmin) & (N <= nmax))[0]
    jh = np.where((H >= hmin) & (H <= hmax))[0]
    sub = img[np.ix_(jn, jh)]
    n, h = N[jn], H[jh]
    th0, lo, hi = [], [], []
    for i in idx:
        c = comps[i]
        th0 += [c["n"], c["h"], np.log(0.12), np.log(0.018)]
        dn, dh = (0.08, 0.035) if c["site"] else (0.25, 0.05)   # site centres: 15N exact, 1H listed to 0.03 ppm
        lo += [c["n"] - dn, c["h"] - dh, np.log(0.02), np.log(0.004)]
        hi += [c["n"] + dn, c["h"] + dh, np.log(0.6), np.log(0.08)]

    def design(th):
        cols = [np.outer(lor(n, th[4 * k], np.exp(th[4 * k + 2])), lor(h, th[4 * k + 1], np.exp(th[4 * k + 3]))).ravel()
                for k in range(len(idx))]
        return np.column_stack(cols + [np.ones(sub.size)])

    def res(th):
        X = design(th)
        a, *_ = np.linalg.lstsq(X, sub.ravel(), rcond=None)
        return (X @ a - sub.ravel()) / sd
    best = None
    for dh_shift in (0.0, 0.02, -0.02):
        st = np.array(th0, float)
        st[1::4] += dh_shift * np.array([0 if comps[i]["site"] else 1 for i in idx])
        st = np.clip(st, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        r = least_squares(res, st, bounds=(lo, hi), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    return dict(jn=jn, jh=jh, X=design(best.x), theta=best.x, chi2=2 * best.cost, npts=sub.size)


def extract(data_dir):
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "experiment.json").read_text())
    ax = meta["axes"]
    H = np.linspace(ax["h1_ppm"]["start_ppm"], ax["h1_ppm"]["end_ppm"], ax["h1_ppm"]["points"])
    N = np.linspace(ax["n15_ppm"]["start_ppm"], ax["n15_ppm"]["end_ppm"], ax["n15_ppm"]["points"])
    idx = pd.read_csv(data_dir / "planes.csv")
    rows = []
    for f in sorted(idx.field_1H_MHz.unique()):
        pl = idx[idx.field_1H_MHz == f].sort_values("plane")
        cube = np.load(data_dir / f"hsqc_planes_{f}MHz.npy").astype(np.float64)
        scans = pl.scans.to_numpy(float)
        cube = cube / scans[:, None, None]
        mean = np.tensordot(scans, cube, axes=1) / scans.sum()
        sd = noise_sd(mean)
        comps = [dict(site=s["site"], n=s["major_state_n15_shift_ppm"], h=s["h1_shift_ppm"]) for s in meta["sites"]]
        # pass 1 with listed sites only; residual maxima become extra components
        for _ in range(3):
            model = np.zeros_like(mean)
            fits = []
            for g in clusters(comps):
                w = fit_window(mean, H, N, comps, g, sd)
                a, *_ = np.linalg.lstsq(w["X"], mean[np.ix_(w["jn"], w["jh"])].ravel(), rcond=None)
                th = w["theta"]
                for k in range(len(g)):        # full-grid shapes, so peak tails outside windows are modelled
                    model += a[k] * np.outer(lor(N, th[4 * k], np.exp(th[4 * k + 2])),
                                             lor(H, th[4 * k + 1], np.exp(th[4 * k + 3])))
                fits.append((g, w))
            resid = mean - model - np.median(mean - model)
            peaks = (resid == maximum_filter(resid, size=7)) & (resid > 12 * sd)
            listed = [(c["n"], c["h"]) for c in comps if c["site"]]
            new = [dict(site=None, n=N[i], h=H[j]) for i, j in zip(*np.nonzero(peaks))
                   if not any(abs(N[i] - a) < 0.3 and abs(H[j] - b) < 0.035 for a, b in listed)]
            if not new:
                break
            comps += new
        # amplitudes plane by plane with fixed shapes
        for g, w in fits:
            X = w["X"]
            for k, row in enumerate(pl.itertuples()):
                a, *_ = np.linalg.lstsq(X, cube[k][np.ix_(w["jn"], w["jh"])].ravel(), rcond=None)
                for m, ci in enumerate(g):
                    if comps[ci]["site"]:
                        rows.append((comps[ci]["site"], int(f), float(row.nu_cpmg_Hz), int(row.replicate), a[m]))
        print(f"field {f}: noise/pt {sd:.4g}, {len(comps)} components "
              f"({sum(1 for c in comps if not c['site'])} unassigned)", flush=True)
    return pd.DataFrame(rows, columns=["site", "field_1H_MHz", "nu_cpmg_Hz", "replicate", "intensity"])
