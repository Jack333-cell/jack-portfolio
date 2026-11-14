"""Authoring copy of solution/extract.py with the alternative extraction routes used for the
README's rejected routes (selected by the EXTRACT_VARIANT environment variable; not run by the
verifier). Unset: the reference whole-plane extraction.
"""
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
import os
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
        extra = [np.ones(sub.size)]
        if os.environ.get("EXTRACT_VARIANT") in ("window_lin", "diffwin_lin"):     # authoring: sloped local background
            nn, hh = np.meshgrid(n - n.mean(), h - h.mean(), indexing="ij")
            extra += [nn.ravel(), hh.ravel()]
        return np.column_stack(cols + extra)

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


def baseline_terms(H, N):
    x = (H - H.mean()) / (H.max() - H.mean())
    y = (N - N.mean()) / (N.max() - N.mean())
    one = np.ones((N.size, H.size))
    return [one, y[:, None] * one, x[None, :] * one, (y ** 2)[:, None] * one, (x ** 2)[None, :] * one,
            y[:, None] * x[None, :]]


def global_amplitudes(f, pl, cube, mean, H, N, comps, fits, sd):
    """Refine every peak shape over the whole plane together with a quadratic baseline, then solve
    every plane linearly (all shapes + 6 baseline terms). Starts from the window fits."""
    th0, lo, hi = [], [], []
    order = []
    for g, w in fits:
        for k, ci in enumerate(g):
            c = comps[ci]
            t = w["theta"][4 * k:4 * k + 4]
            th0 += list(t)
            dn, dh = (0.08, 0.035) if c["site"] else (0.25, 0.05)
            lo += [c["n"] - dn, c["h"] - dh, np.log(0.02), np.log(0.004)]
            hi += [c["n"] + dn, c["h"] + dh, np.log(0.6), np.log(0.08)]
            order.append(ci)
    th0 = np.clip(th0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    base = np.array([b.ravel() for b in baseline_terms(H, N)]).T
    # use every 2nd point in each dimension for the shape refinement (speed); full grid for amplitudes
    sub_n, sub_h = slice(None, None, 2), slice(None, None, 2)
    Ns, Hs = N[sub_n], H[sub_h]
    base_s = np.array([b[sub_n, sub_h].ravel() for b in baseline_terms(H, N)]).T
    ys = mean[sub_n, sub_h].ravel()

    def design(th, n, h):
        return np.column_stack([np.outer(lor(n, th[4 * k], np.exp(th[4 * k + 2])),
                                         lor(h, th[4 * k + 1], np.exp(th[4 * k + 3]))).ravel()
                                for k in range(len(order))])

    def res(th):
        X = np.hstack([design(th, Ns, Hs), base_s])
        a, *_ = np.linalg.lstsq(X, ys, rcond=None)
        return (X @ a - ys) / sd
    r = least_squares(res, th0, bounds=(lo, hi), x_scale="jac", max_nfev=60)
    X = np.hstack([design(r.x, N, H), base])
    A = np.linalg.lstsq(X, cube.reshape(len(pl), -1).T, rcond=None)[0]
    out = []
    for m, ci in enumerate(order):
        if comps[ci]["site"]:
            for k, row in enumerate(pl.itertuples()):
                out.append((comps[ci]["site"], int(f), float(row.nu_cpmg_Hz), int(row.replicate), A[m, k]))
    return out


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


def diff_window_extract(f, pl, cube, H, N, comps, sd):
    """Authoring emulation of the GPT-6 Sol route: reference-minus-CPMG difference images (unassigned
    peaks cancel), site groups in windows, shared Lorentzian shapes + local constant fitted to the mean
    difference image, linear difference amplitudes per plane, reference amplitudes from the same shapes,
    intensity = reference amplitude - difference amplitude."""
    nus = pl.nu_cpmg_Hz.to_numpy()
    refk = np.where(nus == 0)[0]
    ref = cube[refk].mean(0)
    diffs = ref[None] - cube
    dmean = diffs[nus > 0].mean(0)
    sites = [dict(c) for c in comps]
    out = []
    for g in clusters(sites):
        w = fit_window(dmean, H, N, sites, g, sd)
        X = w["X"]
        sub = lambda img: img[np.ix_(w["jn"], w["jh"])].ravel()
        a_ref = np.linalg.lstsq(X, sub(ref), rcond=None)[0]
        for k, row in enumerate(pl.itertuples()):
            a_d = np.linalg.lstsq(X, sub(diffs[k]), rcond=None)[0]
            for m, ci in enumerate(g):
                out.append((sites[ci]["site"], int(f), float(row.nu_cpmg_Hz), int(row.replicate),
                            a_ref[m] - a_d[m]))
    return out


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
        if os.environ.get("EXTRACT_VARIANT") != "noscans":
            cube = cube / scans[:, None, None]
        mean = np.tensordot(scans, cube, axes=1) / scans.sum()
        sd = noise_sd(mean)
        comps = [dict(site=s["site"], n=s["major_state_n15_shift_ppm"], h=s["h1_shift_ppm"]) for s in meta["sites"]]
        if os.environ.get("EXTRACT_VARIANT", "") in ("diffwin", "diffwin_lin"):
            rows += diff_window_extract(f, pl, cube, H, N, comps, sd)
            continue
        if os.environ.get("EXTRACT_VARIANT", "") not in ("window", "window_lin", "height", "boxsum", "noscans_height"):
            rows += global_extract(f, pl, cube, mean, H, N, comps, sd)
            continue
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
        EV = os.environ.get("EXTRACT_VARIANT", "")
        if EV in ("height", "boxsum", "noscans_height"):
            for s in meta["sites"]:
                i = np.argmin(abs(N - s["major_state_n15_shift_ppm"]))
                j = np.argmin(abs(H - s["h1_shift_ppm"]))
                for k, row in enumerate(pl.itertuples()):
                    if EV == "boxsum":
                        sel = cube[k][(abs(N - N[i]) < 0.3)][:, abs(H - H[j]) < 0.04]
                        v = sel.sum()
                    else:   # height at the local maximum within +-2 points of the listed position
                        v = cube[k][i - 2:i + 3, j - 2:j + 3].max()
                    rows.append((s["site"], int(f), float(row.nu_cpmg_Hz), int(row.replicate), v))
            continue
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
