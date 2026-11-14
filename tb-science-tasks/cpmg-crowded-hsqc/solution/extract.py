"""Stage 0 of the reference solution: peak intensities from the raw 2D planes.

1. Each plane is divided by its number of scans (signal per scan).
2. Whole-plane model on the scan-weighted mean plane: every listed site (15N centre at its listed
   shift, 1H centre within 0.035 ppm of the listed value) plus a quadratic baseline, refined by
   variable projection (amplitudes and baseline linear). Unassigned peaks are added from residual
   maxima of that global model above 12 sigma, and the model is refined again.
3. Overlapped groups: their shapes are refitted against the whole stack of planes (the changing
   amplitude ratios separate partners), with every other peak and the baselines fixed.
4. Every plane is solved linearly: all peak shapes plus its own quadratic baseline.
Local windows with local backgrounds are not used: the crowded spectrum's long Lorentzian tails
and the plane-dependent baselines would bias them.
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


def baseline_terms(H, N):
    x = (H - H.mean()) / (H.max() - H.mean())
    y = (N - N.mean()) / (N.max() - N.mean())
    one = np.ones((N.size, H.size))
    return [one, y[:, None] * one, x[None, :] * one, (y ** 2)[:, None] * one, (x ** 2)[None, :] * one,
            y[:, None] * x[None, :]]


def global_extract(f, pl, cube, mean, H, N, comps, sd):
    """Whole-plane model: all peaks (Lorentzian products) + quadratic baseline, shapes refined on the
    scan-weighted mean plane; unassigned peaks found as residual maxima of that global model."""
    comps = [dict(c) for c in comps]
    th = []
    for c in comps:                        # crude starting shapes
        th += [c["n"], c["h"], np.log(0.2), np.log(0.03)]
    th = np.array(th)
    for it in range(4):
        th, model_peaks = refine_global(mean, H, N, comps, th, sd)
        resid = mean - model_peaks
        resid = resid - baseline_fit(resid, H, N)
        peaks = (resid == maximum_filter(resid, size=7)) & (resid > 12 * sd)
        listed = [(c["n"], c["h"]) for c in comps if c["site"]]
        known = [(th[4 * k], th[4 * k + 1]) for k in range(len(comps))]
        new = [(N[i], H[j]) for i, j in zip(*np.nonzero(peaks))
               if not any(abs(N[i] - a) < 0.3 and abs(H[j] - b) < 0.035 for a, b in listed)
               and not any(abs(N[i] - a) < 0.15 and abs(H[j] - b) < 0.02 for a, b in known)]
        if not new:
            break
        for n0, h0 in new:
            comps.append(dict(site=None, n=n0, h=h0))
            th = np.concatenate([th, [n0, h0, np.log(0.15), np.log(0.02)]])
    Bf = np.array([b.ravel() for b in baseline_terms(H, N)]).T
    Y = cube.reshape(len(pl), -1).T
    w = np.sqrt(pl.scans.to_numpy(float))            # per-scan noise sd scales as 1/sqrt(scans)
    for _ in range(2):
        X = np.hstack([design_full(th, N, H, len(comps)), Bf])
        A = np.linalg.lstsq(X, Y, rcond=None)[0]
        # overlapped clusters: shapes refined against the whole stack of planes (the changing amplitude
        # ratios separate the partners), with every other peak and the baselines held at the global model
        for g in clusters([dict(n=th[4 * k], h=th[4 * k + 1]) for k in range(len(comps))], dn=0.5, dh=0.06):
            if len(g) < 2:
                continue
            nn = [th[4 * k] for k in g]
            hh = [th[4 * k + 1] for k in g]
            jn = np.where((N >= min(nn) - 0.9) & (N <= max(nn) + 0.9))[0]
            jh = np.where((H >= min(hh) - 0.12) & (H <= max(hh) + 0.12))[0]
            idx = (jn[:, None] * H.size + jh[None, :]).ravel()
            others = [k for k in range(len(comps)) if k not in g]
            ctx = X[idx][:, others + list(range(len(comps), len(comps) + 6))] @ \
                np.vstack([A[others], A[len(comps):]])
            Yw = Y[idx] - ctx
            n_, h_ = N[jn], H[jh]

            def res(p, g=g, n_=n_, h_=h_, Yw=Yw):
                S = np.column_stack([np.outer(lor(n_, p[4 * i], np.exp(p[4 * i + 2])),
                                              lor(h_, p[4 * i + 1], np.exp(p[4 * i + 3]))).ravel() for i in range(len(g))])
                a = np.linalg.lstsq(S, Yw, rcond=None)[0]
                return ((S @ a - Yw) * w[None, :] / sd).ravel()
            p0 = np.concatenate([th[4 * k:4 * k + 4] for k in g])
            lo_, hi_ = [], []
            for k in g:
                c = comps[k]
                dn, dh = (0.08, 0.035) if c["site"] else (0.25, 0.05)
                lo_ += [c["n"] - dn, c["h"] - dh, np.log(0.02), np.log(0.004)]
                hi_ += [c["n"] + dn, c["h"] + dh, np.log(0.8), np.log(0.08)]
            p0 = np.clip(p0, np.array(lo_) + 1e-9, np.array(hi_) - 1e-9)
            r = least_squares(res, p0, bounds=(lo_, hi_), x_scale="jac")
            for i, k in enumerate(g):
                th[4 * k:4 * k + 4] = r.x[4 * i:4 * i + 4]
    X = np.hstack([design_full(th, N, H, len(comps)), Bf])
    A = np.linalg.lstsq(X, Y, rcond=None)[0]
    print(f"field {f}: global model, {len(comps)} components ({sum(1 for c in comps if not c['site'])} unassigned)",
          flush=True)
    out = []
    for m, c in enumerate(comps):
        if c["site"]:
            for k, row in enumerate(pl.itertuples()):
                out.append((c["site"], int(f), float(row.nu_cpmg_Hz), int(row.replicate), A[m, k]))
    return out


def design_full(th, n, h, K):
    return np.column_stack([np.outer(lor(n, th[4 * k], np.exp(th[4 * k + 2])),
                                     lor(h, th[4 * k + 1], np.exp(th[4 * k + 3]))).ravel() for k in range(K)])


def baseline_fit(img, H, N):
    B = np.array([b.ravel() for b in baseline_terms(H, N)]).T
    c, *_ = np.linalg.lstsq(B, img.ravel(), rcond=None)
    return (B @ c).reshape(img.shape)


def refine_global(mean, H, N, comps, th0, sd):
    K = len(comps)
    lo, hi = [], []
    for c in comps:
        dn, dh = (0.08, 0.035) if c["site"] else (0.25, 0.05)
        lo += [c["n"] - dn, c["h"] - dh, np.log(0.02), np.log(0.004)]
        hi += [c["n"] + dn, c["h"] + dh, np.log(0.8), np.log(0.08)]
    th0 = np.clip(th0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    Ns, Hs = N, H[::2]                       # full 15N resolution (overlaps), every 2nd 1H point
    Bs = np.array([b[:, ::2].ravel() for b in baseline_terms(H, N)]).T
    ys = mean[:, ::2].ravel()

    def res(th):
        X = np.hstack([design_full(th, Ns, Hs, K), Bs])
        a, *_ = np.linalg.lstsq(X, ys, rcond=None)
        return (X @ a - ys) / sd
    r = least_squares(res, th0, bounds=(lo, hi), x_scale="jac", max_nfev=80)
    Xf = np.hstack([design_full(r.x, N, H, K), np.array([b.ravel() for b in baseline_terms(H, N)]).T])
    a, *_ = np.linalg.lstsq(Xf, mean.ravel(), rcond=None)
    return r.x, (Xf[:, :K] @ a[:K]).reshape(mean.shape)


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
        rows += global_extract(f, pl, cube, mean, H, N, comps, sd)
    return pd.DataFrame(rows, columns=["site", "field_1H_MHz", "nu_cpmg_Hz", "replicate", "intensity"])
