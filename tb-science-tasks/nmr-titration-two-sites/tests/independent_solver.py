"""Independent analysis of the HSQC titration, written separately from solution/solve.py and used
only to calibrate the tolerances (the verifier does not run it).

python3 independent_solver.py DATA_DIR OUT_JSON

Every stage differs from the reference:
- baseline: each plane's quadratic baseline is re-estimated on the whole plane from the residual
  of the full peak model, alternating with the peak fits (the reference projects it out inside
  every fit on the window pixels);
- noise: robust spread of the full-model residual far from peaks (reference: replicate difference);
- lineshape: eigendecomposition of the 2x2 exchange matrix in each dimension (reference: closed
  form of the resolvent);
- free spectrum: peak-by-peak local fits swept Gauss-Seidel (reference: whole-plane variable
  projection);
- candidates: chi^2 excess of each residue's core box against the static model of every plane
  (reference: plane-by-plane tracking);
- per-residue exact fits, each residue with its own Kd and koff; sites from gaps in log Kd of
  the strong reporters, number of sites by BIC (reference: k-means on fast-exchange Kd, chi^2
  drop > 100);
- membership of every residue by BIC (reference: fixed 30 chi^2 threshold);
- global refinement alternating site parameters and per-residue parameters, the free-state
  position, widths and volume of every reporter refitted (reference: joint least squares with
  free-state parameters fixed);
- free ligand from a vectorised Newton iteration (reference: brentq per plane).
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

TWO_PI = 2 * math.pi


# ---------------------------------------------------------------- data
class Titration:
    def __init__(self, d):
        E = json.load(open(os.path.join(d, "experiment.json")))
        self.Hm, self.Nm = E["h1_larmor_MHz"], E["n15_larmor_MHz"]
        ah, an = E["axes"]["h1_ppm"], E["axes"]["n15_ppm"]
        self.h = np.linspace(ah["start_ppm"], ah["end_ppm"], ah["points"])
        self.n = np.linspace(an["start_ppm"], an["end_ppm"], an["points"])
        self.wH = TWO_PI * self.Hm * self.h
        self.wN = TWO_PI * self.Nm * self.n
        rows = list(csv.DictReader(open(os.path.join(d, "titration.csv"))))
        rows.sort(key=lambda r: int(r["plane"]))
        arr = np.load(os.path.join(d, "hsqc_titration_planes.npy")).astype(float)
        self.Y = np.array([arr[int(r["plane"])] for r in rows])
        V0, P0, S = E["initial_volume_uL"], E["initial_protein_uM"], E["ligand_stock_uM"]
        add = np.array([float(r["ligand_stock_added_uL"]) for r in rows])
        self.scans = np.array([float(r["scans"]) for r in rows])
        Vt = V0 + add
        self.Pt = P0 * V0 / Vt
        self.Lt = S * add / Vt
        self.scale = (V0 / Vt) * self.scans / 16.0          # dilution x scans, relative to plane 0
        self.ref = np.flatnonzero(add == 0)
        self.names = [a["residue"] for a in E["assignments"]]
        self.listed = [(a["free_h1_shift_ppm"], a["free_n15_shift_ppm"]) for a in E["assignments"]]
        x = (self.h - self.h.mean()) / (self.h.max() - self.h.mean())
        y = (self.n - self.n.mean()) / (self.n.max() - self.n.mean())
        X, Yg = np.meshgrid(x, y)
        self.Q = np.stack([np.ones_like(X), X, Yg, X * X, Yg * Yg, X * Yg]).reshape(6, -1).T
        self.Qpinv = np.linalg.pinv(self.Q)
        self.nq = len(rows)


def free_ligand(Lt, Pt, Kds):
    """Vectorised Newton iteration for x + Pt sum_j x/(x+Kd_j) = Lt (monotone, convex)."""
    Lt = np.asarray(Lt, float); Pt = np.asarray(Pt, float)
    x = np.zeros_like(Lt)
    for _ in range(200):
        f = x + Pt * sum(x / (x + k) for k in Kds) - Lt
        g = 1 + Pt * sum(k / (x + k) ** 2 for k in Kds)
        step = f / g
        x = np.clip(x - step, 0.0, Lt)
        if np.all(np.abs(step) <= 1e-12 * np.maximum(Lt, 1.0)):
            break
    return x


# ---------------------------------------------------------------- lineshape (eigendecomposition)
def _dim(w, Om_f, Om_b, R, kfb, kbf):
    """Resolvent (i w - L)^-1 for every w from the eigendecomposition of the exchange matrix L."""
    L = np.array([[1j * Om_f - R - kfb, kbf], [kfb, 1j * Om_b - R - kbf]])
    lam, V = np.linalg.eig(L)
    Vi = np.linalg.inv(V)
    g = 1.0 / (1j * w[:, None] - lam[None, :])                # [w, eigen]
    return np.einsum("ae,we,eb->wab", V, g, Vi)              # [w, 2, 2]


def shape(wN, wH, ONf, ONb, OHf, OHb, RN, RH, pb, kex):
    """States-absorptive 2D spectrum of a two-site exchanging spin, unit volume."""
    pf = 1.0 - pb
    kfb, kbf = pb * kex, pf * kex
    if pb <= 0:
        lN = RN / (RN ** 2 + (wN - ONf) ** 2); lH = RH / (RH ** 2 + (wH - OHf) ** 2)
        return np.outer(lN, lH)
    GN = _dim(wN, ONf, ONb, RN, kfb, kbf)
    GH = _dim(wH, OHf, OHb, RH, kfb, kbf)
    vN = (GN @ np.array([pf, pb])).real                      # [wN, state]
    rH = (np.ones(2) @ GH).real                              # [wH, state]
    return vN @ rH.T


# ---------------------------------------------------------------- peaks and model
class Peak:
    def __init__(self, h, n, gH=15.0, gN=8.0, vol=1.0, name=None):
        self.h, self.n, self.gH, self.gN, self.vol, self.name = h, n, gH, gN, vol, name
        self.site = None
        self.dH = 0.0
        self.dN = 0.0


def box(T, h, n, dh, dn):
    r0, r1 = np.searchsorted(T.n, n - dn), np.searchsorted(T.n, n + dn)
    c0, c1 = np.searchsorted(T.h, h - dh), np.searchsorted(T.h, h + dh)
    return slice(max(r0, 0), r1), slice(max(c0, 0), c1)


OWN = {}      # residues fitted on their own site (one-site ligand balance): key -> (Kd, koff)


def peak_planes(T, p, sites, Lf, rows, cols, planes=None):
    """Contribution of peak p to every plane on the box rows x cols: [plane, rows, cols]."""
    planes = range(T.nq) if planes is None else planes
    if p.site is not None and p.site not in sites and p.site in OWN:
        Kd, koff, comp = OWN[p.site]
        sites = {p.site: (Kd, koff)}
        Lf = free_ligand(T.Lt, T.Pt, [Kd] + list(comp))
    wN, wH = T.wN[rows], T.wH[cols]
    ONf, OHf = TWO_PI * T.Nm * p.n, TWO_PI * T.Hm * p.h
    RN, RH = TWO_PI * p.gN, TWO_PI * p.gH
    out = []
    if p.site is None:
        s = shape(wN, wH, ONf, ONf, OHf, OHf, RN, RH, 0.0, 0.0)
        return np.array([p.vol * T.scale[q] * s for q in planes])
    Kd, koff = sites[p.site]
    ONb, OHb = TWO_PI * T.Nm * (p.n + p.dN), TWO_PI * T.Hm * (p.h + p.dH)
    for q in planes:
        pb = Lf[q] / (Lf[q] + Kd)
        pb = min(pb, 1 - 1e-9)
        out.append(p.vol * T.scale[q] * shape(wN, wH, ONf, ONb, OHf, OHb, RN, RH, pb, koff / (1 - pb)))
    return np.array(out)


def lfree(T, sites):
    if not sites:
        return T.Lt.copy()
    return free_ligand(T.Lt, T.Pt, [v[0] for v in sites.values()])


def full_model(T, peaks, sites, skip=None):
    Lf = lfree(T, sites)
    allr, allc = slice(None), slice(None)
    tot = np.zeros(T.Y.shape)
    for p in peaks:
        if p is skip:
            continue
        tot += peak_planes(T, p, sites, Lf, allr, allc)
    return tot


def baselines(T, resid_planes):
    """Quadratic baseline of every plane, fitted on the whole plane to the residual of the model."""
    return np.array([(T.Q @ (T.Qpinv @ r.ravel())).reshape(r.shape) for r in resid_planes])


# ---------------------------------------------------------------- stage A: free spectrum
def free_spectrum(T):
    ref = T.ref
    M0 = np.mean([T.Y[q] / T.scale[q] for q in ref], axis=0)
    peaks = [Peak(h, n, name=nm) for (h, n), nm in zip(T.listed, T.names)]
    # starting volumes from the heights at the listed positions
    for p in peaks:
        r, c = np.searchsorted(T.n, p.n), np.searchsorted(T.h, p.h)
        p.vol = max(M0[r, c], 0.1) * (TWO_PI * p.gN) * (TWO_PI * p.gH)
    base = np.zeros_like(M0)
    for rnd in range(6):
        for grp in clusters(peaks):
            hs = [p.h for p in grp]; ns = [p.n for p in grp]
            rows, cols = box(T, 0.5 * (min(hs) + max(hs)), 0.5 * (min(ns) + max(ns)),
                             0.5 * (max(hs) - min(hs)) + 0.10, 0.5 * (max(ns) - min(ns)) + 0.9)
            others = np.zeros_like(M0[rows, cols])
            for o in peaks:
                if o not in grp:
                    others += o.vol * shape(T.wN[rows], T.wH[cols], TWO_PI * T.Nm * o.n, 0, TWO_PI * T.Hm * o.h, 0,
                                            TWO_PI * o.gN, TWO_PI * o.gH, 0.0, 0.0)
            tgt = M0[rows, cols] - base[rows, cols] - others

            def res(x):
                m = 0
                for j in range(len(grp)):
                    h, n, gH, gN, v = x[5 * j:5 * j + 5]
                    m = m + v * shape(T.wN[rows], T.wH[cols], TWO_PI * T.Nm * n, 0, TWO_PI * T.Hm * h, 0,
                                      TWO_PI * gN, TWO_PI * gH, 0.0, 0.0)
                return (m - tgt).ravel()
            x0, lo, hi = [], [], []
            for p in grp:
                x0 += [p.h, p.n, p.gH, p.gN, p.vol]
                lo += [p.h - 0.02, p.n - 0.2, 3.0, 2.0, 0.0]; hi += [p.h + 0.02, p.n + 0.2, 60.0, 40.0, np.inf]
            x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=100)
            for j, p in enumerate(grp):
                p.h, p.n, p.gH, p.gN, p.vol = r.x[5 * j:5 * j + 5]
        model = sum(p.vol * shape(T.wN, T.wH, TWO_PI * T.Nm * p.n, 0, TWO_PI * T.Hm * p.h, 0,
                                  TWO_PI * p.gN, TWO_PI * p.gH, 0.0, 0.0) for p in peaks)
        resid = M0 - model
        base = (T.Q @ (T.Qpinv @ resid.ravel())).reshape(M0.shape)
        resid = resid - base
        far = far_mask(T, peaks)
        sig0 = 1.4826 * np.median(np.abs(resid[far]))
        if rnd in (1, 3):                                   # unassigned peaks at residual maxima
            work = resid.copy()
            for _ in range(6):
                k = np.unravel_index(np.argmax(work), work.shape)
                if work[k] < 20 * sig0:
                    break
                h0, n0 = T.h[k[1]], T.n[k[0]]
                if all(abs(h0 - p.h) > 0.03 or abs(n0 - p.n) > 0.3 for p in peaks):
                    q = Peak(h0, n0, 10.0, 5.0, work[k] * (TWO_PI * 5.0) * (TWO_PI * 10.0))
                    peaks.append(q)
                rows, cols = box(T, h0, n0, 0.06, 0.6)
                work[rows, cols] = 0
    return peaks


def clusters(peaks, dh=0.10, dn=0.8):
    """Groups of peaks whose centres lie within dh (1H) and dn (15N) ppm of another member."""
    left = list(peaks); out = []
    while left:
        grp = [left.pop(0)]
        grow = True
        while grow:
            grow = False
            for o in list(left):
                if any(abs(o.h - g.h) < dh and abs(o.n - g.n) < dn for g in grp):
                    grp.append(o); left.remove(o); grow = True
        out.append(grp)
    return out


def far_mask(T, peaks):
    m = np.ones((len(T.n), len(T.h)), bool)
    for p in peaks:
        rows, cols = box(T, p.h, p.n, 0.25, 2.2)
        m[rows, cols] = False
    return m


# ---------------------------------------------------------------- stage B: candidates
def candidates(T, peaks, nres, base, sig):
    static = full_model(T, peaks, {})
    out = []
    for i in range(nres):
        p = peaks[i]
        rows, cols = box(T, p.h, p.n, 2.5 * p.gH / T.Hm, 2.5 * p.gN / T.Nm)
        ex = 0.0
        for q in range(T.nq):
            if q in T.ref:
                continue
            r = (T.Y[q][rows, cols] - base[q][rows, cols] - static[q][rows, cols]) / sig[q]
            ex += (r * r).sum() - r.size
        if ex > 400:
            out.append((ex, i))
    return [i for _, i in sorted(out, reverse=True)]


# ---------------------------------------------------------------- residue fits
def win(T, p):
    return box(T, p.h, p.n, 0.30, 2.7)


def target(T, peaks, sites, base, p):
    """Data minus baseline minus every other peak, on p's window."""
    rows, cols = win(T, p)
    Lf = lfree(T, sites)
    t = T.Y[:, rows, cols] - base[:, rows, cols]
    for o in peaks:
        if o is not p:
            t = t - peak_planes(T, o, sites, Lf, rows, cols)
    return t, rows, cols, Lf


def fit_residue_own(T, peaks, base, sig, p, comp=()):
    """Exact fit of one residue with its own site: Kd, koff, dH, dN; the ligand balance holds its
    own site plus competing sites of fixed Kd (comp)."""
    tgt, rows, cols, _ = target(T, peaks, {}, base, p)
    sw = sig[:, None, None]
    # starting bound positions: positive maxima of the last plane's residual
    q_last = int(np.argmax(T.Lt))
    resid_last = tgt[q_last] - peak_planes(T, p, {}, T.Lt, rows, cols, [q_last])[0]
    starts = []
    work = resid_last.copy()
    for _ in range(3):
        k = np.unravel_index(np.argmax(work), work.shape)
        starts.append((T.h[cols][k[1]] - p.h, T.n[rows][k[0]] - p.n))
        r0, c0 = k
        work[max(0, r0 - 8):r0 + 9, max(0, c0 - 8):c0 + 9] = -np.inf
    keep = (p.site, p.dH, p.dN)
    best = None
    for Kd in (15.0, 50.0, 150.0, 500.0, 1500.0):
        Lf1 = free_ligand(T.Lt, T.Pt, [Kd] + list(comp))
        pb_last = Lf1[q_last] / (Lf1[q_last] + Kd)
        for koff in (150.0, 600.0, 2000.0):
            for dh0, dn0 in starts:
                for sc in (1.0, 1.0 / max(pb_last, 0.3)):
                    dH, dN = float(np.clip(dh0 * sc, -0.3, 0.3)), float(np.clip(dn0 * sc, -3, 3))
                    p.site, p.dH, p.dN = "own", dH, dN
                    m = peak_planes(T, p, {"own": (Kd, koff)}, Lf1, rows, cols)
                    c2 = (((tgt - m) / sw) ** 2).sum()
                    if best is None or c2 < best[0]:
                        best = (c2, Kd, koff, dH, dN)

    def res(x):
        Kd, koff = math.exp(x[0]), math.exp(x[1])
        Lf1 = free_ligand(T.Lt, T.Pt, [Kd] + list(comp))
        p.site, p.dH, p.dN = "own", x[2], x[3]
        return ((tgt - peak_planes(T, p, {"own": (Kd, koff)}, Lf1, rows, cols)) / sw).ravel()
    x0 = [math.log(best[1]), math.log(best[2]), best[3], best[4]]
    lo = [math.log(1.0), math.log(10.0), -0.35, -3.2]; hi = [math.log(2e4), math.log(2e4), 0.35, 3.2]
    x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=200)
    out = dict(Kd=math.exp(r.x[0]), koff=math.exp(r.x[1]), dH=r.x[2], dN=r.x[3], chi2=2 * r.cost)
    p.site, p.dH, p.dN = keep
    return out


def last_plane_starts(T, peaks, sites, base, p, n=3):
    """Displacements of the largest positive maxima of the last plane's residual in p's window."""
    keep = p.site
    p.site = None
    tgt, rows, cols, Lf = target(T, peaks, sites, base, p)
    q = int(np.argmax(T.Lt))
    work = tgt[q] - peak_planes(T, p, sites, Lf, rows, cols, [q])[0]
    p.site = keep
    out = []
    for _ in range(n):
        k = np.unravel_index(np.argmax(work), work.shape)
        out.append((float(T.h[cols][k[1]] - p.h), float(T.n[rows][k[0]] - p.n)))
        work[max(0, k[0] - 8):k[0] + 9, max(0, k[1] - 8):k[1] + 9] = -np.inf
    return out


def fit_residue_in_site(T, peaks, sites, base, sig, p, full=False, nfev=100):
    """Fit one residue's dH, dN (and, if full, its free position, widths and volume) with the site
    parameters fixed; returns chi^2 on its window."""
    tgt, rows, cols, Lf = target(T, peaks, sites, base, p)
    sw = sig[:, None, None]

    def setx(x):
        p.dH, p.dN = x[0], x[1]
        if full:
            p.h, p.n, p.gH, p.gN, p.vol = x[2:]

    def res(x):
        setx(x)
        return ((tgt - peak_planes(T, p, sites, Lf, rows, cols)) / sw).ravel()
    x0 = [p.dH, p.dN] + ([p.h, p.n, p.gH, p.gN, p.vol] if full else [])
    lo = [-0.35, -3.2] + ([p.h - 0.01, p.n - 0.08, 3.0, 2.0, 0.0] if full else [])
    hi = [0.35, 3.2] + ([p.h + 0.01, p.n + 0.08, 60.0, 40.0, np.inf] if full else [])
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=nfev)
    setx(r.x)
    return 2 * r.cost


def chi2_static(T, peaks, sites, base, sig, p):
    keep = p.site
    p.site = None
    tgt, rows, cols, Lf = target(T, peaks, sites, base, p)
    c2 = (((tgt - peak_planes(T, p, sites, Lf, rows, cols)) / sig[:, None, None]) ** 2).sum()
    p.site = keep
    return c2


# ---------------------------------------------------------------- global pieces
def union_mask(T, peaks, members):
    m = np.zeros((len(T.n), len(T.h)), bool)
    for p in members:
        rows, cols = win(T, p)
        m[rows, cols] = True
    return m


def fit_sites(T, peaks, sites, base, sig, members, nfev=40):
    """Site parameters (log Kd, log koff of every site) with all residue parameters fixed, on the
    union of the members' windows."""
    keys = sorted(sites)
    mask = union_mask(T, peaks, members)
    rr = np.flatnonzero(mask.any(1)); cc = np.flatnonzero(mask.any(0))
    rows, cols = slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1)
    sub = mask[rows, cols]
    stat = [p for p in peaks if p.site is None]
    mov = [p for p in peaks if p.site is not None]
    static = sum(peak_planes(T, p, {}, T.Lt, rows, cols) for p in stat)
    data = T.Y[:, rows, cols] - base[:, rows, cols] - static
    sw = sig[:, None, None]

    def res(x):
        st = {k: (math.exp(x[2 * j]), math.exp(x[2 * j + 1])) for j, k in enumerate(keys)}
        Lf = lfree(T, st)
        m = sum(peak_planes(T, p, st, Lf, rows, cols) for p in mov)
        return ((data - m) / sw)[:, sub].ravel()
    x0 = [math.log(v) for k in keys for v in sites[k]]
    lo = [math.log(1.0), math.log(10.0)] * len(keys); hi = [math.log(2e4), math.log(2e4)] * len(keys)
    x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    r = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", max_nfev=nfev)
    for j, k in enumerate(keys):
        sites[k] = (math.exp(r.x[2 * j]), math.exp(r.x[2 * j + 1]))
    return 2 * r.cost, int(sub.sum()) * T.nq


def total_chi2(T, peaks, sites, base, sig, members):
    mask = union_mask(T, peaks, members)
    m = full_model(T, peaks, sites)
    r = (T.Y - base - m) / sig[:, None, None]
    return float((r[:, mask] ** 2).sum()), int(mask.sum()) * T.nq


def joint_fit(T, peaks, sites, base, sig, nfev=40):
    """All site parameters and every member's dH, dN, free position, widths and volume fitted
    jointly on the union of the members' windows; block-sparse finite-difference Jacobian."""
    keys = sorted(sites)
    mem = [p for p in peaks if p.site is not None]
    mask = union_mask(T, peaks, mem)
    rr = np.flatnonzero(mask.any(1)); cc = np.flatnonzero(mask.any(0))
    R0, C0 = rr[0], cc[0]
    rows, cols = slice(R0, rr[-1] + 1), slice(C0, cc[-1] + 1)
    sub = mask[rows, cols]
    pos = -np.ones(sub.shape, int); pos[sub] = np.arange(int(sub.sum()))
    npx = int(sub.sum())
    static = sum((peak_planes(T, p, {}, T.Lt, rows, cols) for p in peaks if p.site is None),
                 np.zeros((T.nq,) + sub.shape))
    data = ((T.Y[:, rows, cols] - base[:, rows, cols] - static) / sig[:, None, None])[:, sub]
    wins = []
    for p in mem:
        wr, wc = win(T, p)
        lr, lc = slice(wr.start - R0, wr.stop - R0), slice(wc.start - C0, wc.stop - C0)
        idx = pos[lr, lc]
        wins.append((wr, wc, idx >= 0, idx[idx >= 0]))
    npar = 2 * len(keys) + 7 * len(mem)

    def unpack(x):
        st = {k: (math.exp(x[2 * j]), math.exp(x[2 * j + 1])) for j, k in enumerate(keys)}
        o = 2 * len(keys)
        for m, p in enumerate(mem):
            p.dH, p.dN, p.h, p.n, p.gH, p.gN, p.vol = x[o + 7 * m:o + 7 * m + 7]
        return st

    def contrib(m, st, Lf):
        p = mem[m]
        wr, wc, ok, ix = wins[m]
        c = peak_planes(T, p, st, Lf, wr, wc) / sig[:, None, None]
        return c[:, ok], ix

    def model(st, Lf):
        tot = np.zeros((T.nq, npx))
        parts = []
        for m in range(len(mem)):
            c, ix = contrib(m, st, Lf)
            tot[:, ix] += c
            parts.append((c, ix))
        return tot, parts

    def res(x):
        st = unpack(x)
        tot, _ = model(st, lfree(T, st))
        return (data - tot).ravel()

    def jac(x):
        st = unpack(x)
        Lf = lfree(T, st)
        tot, parts = model(st, Lf)
        J = np.zeros((T.nq * npx, npar))
        for j, k in enumerate(keys):
            for t in range(2):
                x2 = x.copy(); x2[2 * j + t] += 1e-5
                st2 = unpack(x2)
                Lf2 = lfree(T, st2) if t == 0 else Lf
                d = np.zeros((T.nq, npx))
                for m, p in enumerate(mem):
                    if t == 0 or p.site == k:
                        c2, ix = contrib(m, st2, Lf2)
                        d[:, ix] += c2 - parts[m][0]
                J[:, 2 * j + t] = -(d / 1e-5).ravel()
        unpack(x)
        o = 2 * len(keys)
        steps = [1e-5, 1e-4, 1e-5, 1e-4, 1e-3, 1e-3, None]
        for m, p in enumerate(mem):
            for t in range(7):
                hstep = steps[t] if steps[t] is not None else 1e-4 * max(abs(x[o + 7 * m + 6]), 1.0)
                x2 = x.copy(); x2[o + 7 * m + t] += hstep
                unpack(x2)
                c2, ix = contrib(m, st, Lf)
                d = np.zeros((T.nq, npx)); d[:, ix] = c2 - parts[m][0]
                J[:, o + 7 * m + t] = -(d / hstep).ravel()
            unpack(x)
        return J

    x0, lo, hi = [], [], []
    for k in keys:
        x0 += [math.log(sites[k][0]), math.log(sites[k][1])]
        lo += [math.log(1.0), math.log(10.0)]; hi += [math.log(2e4), math.log(2e4)]
    for p in mem:
        x0 += [p.dH, p.dN, p.h, p.n, p.gH, p.gN, p.vol]
        lo += [-0.35, -3.2, p.h - 0.01, p.n - 0.08, 3.0, 2.0, 0.0]
        hi += [0.35, 3.2, p.h + 0.01, p.n + 0.08, 60.0, 40.0, np.inf]
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), x_scale="jac", max_nfev=nfev)
    st = unpack(r.x)
    for k in keys:
        sites[k] = st[k]
    return 2 * r.cost


def refresh_baseline(T, peaks, sites):
    return baselines(T, T.Y - full_model(T, peaks, sites))


def refine(T, peaks, sites, base, sig, rounds=4, full=True):
    members = [p for p in peaks if p.site is not None]
    for _ in range(rounds):
        for p in members:
            fit_residue_in_site(T, peaks, sites, base, sig, p, full=full, nfev=60)
        fit_sites(T, peaks, sites, base, sig, members)
        base = refresh_baseline(T, peaks, sites)
    return base


# ---------------------------------------------------------------- main
def main(data_dir, out_json):
    T = Titration(data_dir)
    peaks = free_spectrum(T)
    nres = len(T.names)
    base = refresh_baseline(T, peaks, {})
    far = far_mask(T, peaks)
    r0 = (T.Y - base - full_model(T, peaks, {}))
    s16 = np.median([1.4826 * np.median(np.abs(r0[q][far])) / math.sqrt(T.scans[q] / 16) for q in T.ref])
    sig = s16 * np.sqrt(T.scans / 16.0)
    cand = candidates(T, peaks, nres, base, sig)
    print("candidates", [T.names[i] for i in cand], file=sys.stderr, flush=True)

    # per-residue exact fits (each its own site), three Gauss-Seidel sweeps in order of decreasing
    # signal; candidates enter the model as they are fitted so that their neighbours see them, and
    # a residue whose fitted shifts are negligible returns to the static model
    own = {}

    def own_sweeps(nsweep, comp_of):
        for sweep in range(nsweep):
            for i in cand:
                p = peaks[i]
                p.site = None
                o = fit_residue_own(T, peaks, base_[0], sig, p, comp_of(i))
                own[i] = o
                c_static = chi2_static(T, peaks, {}, base_[0], sig, p)
                rows, cols = win(T, p)
                n_win = T.nq * (rows.stop - rows.start) * (cols.stop - cols.start)
                if o["chi2"] + 4 * math.log(n_win) >= c_static:     # BIC: four parameters not justified
                    p.site, p.dH, p.dN = None, 0.0, 0.0
                    own[i]["static"] = True
                    continue
                p.site = f"own{i}"; p.dH, p.dN = o["dH"], o["dN"]
                OWN[p.site] = (o["Kd"], o["koff"], tuple(comp_of(i)))
            own_sites = {k: v for k, v in OWN.items()}
            base_[0] = baselines(T, T.Y - own_model(T, peaks, own_sites))

    def sound(o):
        return (not o.get("static")) and abs(o["dN"]) >= 0.45 and 1.5 < o["Kd"] < 1.5e4 and 12 < o["koff"] < 1.5e4

    def cluster():
        strong = sorted([i for i in cand if sound(own[i])], key=lambda i: own[i]["Kd"])
        if not strong:
            strong = sorted(cand, key=lambda i: own[i]["Kd"])
        groups = [[strong[0]]]
        for a, b in zip(strong, strong[1:]):
            if math.log(own[b]["Kd"] / own[a]["Kd"]) > math.log(2.0):
                groups.append([b])
            else:
                groups[-1].append(b)
        return groups

    base_ = [base]
    # pass 1: one-site balance for every residue; pass 2: the other groups' Kd as competitors
    own_sweeps(3, lambda i: ())
    for it in range(2):
        groups = cluster()
        gkd = [float(np.exp(np.mean([math.log(own[i]["Kd"]) for i in g]))) for g in groups]

        def comp_of(i, groups=groups, gkd=gkd):
            mine = next((j for j, g in enumerate(groups) if i in g), None)
            if mine is None:
                mine = int(np.argmin([abs(math.log(own[i]["Kd"] / k)) for k in gkd]))
            return [k for j, k in enumerate(gkd) if j != mine]
        OWN.clear()
        for p in peaks:
            p.site = None
        own_sweeps(2, comp_of)
    base = base_[0]
    for i in cand:
        o = own[i]
        print("%s own: Kd %.0f koff %.0f dH %+.3f dN %+.3f%s" % (T.names[i], o["Kd"], o["koff"], o["dH"], o["dN"],
              " static" if o.get("static") else ""), file=sys.stderr, flush=True)
    groups = cluster()
    structures = [groups]
    g = groups
    while len(g) > 1:                        # merges of the closest neighbouring groups
        gaps = [math.log(own[g[j + 1][0]]["Kd"] / own[g[j][-1]]["Kd"]) for j in range(len(g) - 1)]
        j = int(np.argmin(gaps))
        g = g[:j] + [g[j] + g[j + 1]] + g[j + 2:]
        structures.append(g)

    cpeaks = [peaks[i] for i in cand]
    _, npx = total_chi2(T, peaks, {}, base, sig, cpeaks)
    pen = 2 * math.log(npx)                  # BIC cost of two parameters
    base0 = base
    best = None
    for gr in structures:
        if len(gr) > 3:
            continue
        for p in peaks:
            p.site = None
        sites = {}
        for j, grp in enumerate(gr):
            k = f"S{j + 1}"
            sites[k] = (float(np.exp(np.mean([math.log(own[i]["Kd"]) for i in grp]))),
                        float(np.exp(np.mean([math.log(own[i]["koff"]) for i in grp]))))
            for i in grp:
                peaks[i].site = k; peaks[i].dH, peaks[i].dN = own[i]["dH"], own[i]["dN"]
        b2 = refine(T, peaks, sites, base0, sig, rounds=3, full=False)
        sites, b2 = membership(T, peaks, cand, own, sites, b2, sig, pen)
        c2, _ = total_chi2(T, peaks, sites, b2, sig, cpeaks)
        nmem = sum(p.site is not None for p in peaks)
        bic = c2 + pen * (len(sites) + nmem)
        print("structure", len(sites), "sites", nmem, "members chi2 %.0f BIC %.0f" % (c2, bic), file=sys.stderr, flush=True)
        if best is None or bic < best[0]:
            best = (bic, dict(sites), {i: (peaks[i].site, peaks[i].dH, peaks[i].dN) for i in cand}, b2)
    _, sites, state, base = best
    for p in peaks:
        p.site = None
    for i, (s_, dH, dN) in state.items():
        peaks[i].site, peaks[i].dH, peaks[i].dN = s_, dH, dN

    for rnd in range(2):
        joint_fit(T, peaks, sites, base, sig, nfev=40)
        base = refresh_baseline(T, peaks, sites)
        sites, base = membership(T, peaks, cand, own, sites, base, sig, pen)
    joint_fit(T, peaks, sites, base, sig, nfev=60)
    base = refresh_baseline(T, peaks, sites)
    joint_fit(T, peaks, sites, base, sig, nfev=60)
    for p in peaks[:nres]:
        if p.site is not None and abs(p.dH) < MIN_DH / 2 and abs(p.dN) < MIN_DN / 2:
            p.site, p.dH, p.dN = None, 0.0, 0.0
    sites = {k: v for k, v in sites.items() if any(p.site == k for p in peaks)}
    out = {"binding_sites": []}
    for k in sorted(sites):
        out["binding_sites"].append({
            "Kd_uM": float(sites[k][0]), "koff_per_s": float(sites[k][1]),
            "shift_changes_ppm": {p.name: {"dH": float(p.dH), "dN": float(p.dN)} for p in peaks[:nres] if p.site == k}})
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    return out


MIN_DH, MIN_DN = 0.015, 0.12          # every reporter exceeds one of these (instruction)


def membership(T, peaks, cand, own, sites, base, sig, pen):
    """Each candidate in every site (dH, dN refitted) or in none, by BIC; two sweeps."""
    for sweep in range(2):
        for i in cand:
            p = peaks[i]
            saved = (p.site, p.dH, p.dN)
            opts = []
            starts = ([(saved[1], saved[2])] if saved[0] is not None else []) + [(own[i]["dH"], own[i]["dN"])]
            starts += last_plane_starts(T, peaks, sites, base, p)
            for k in sites:
                Kd = sites[k][0]
                Lf = lfree(T, sites)
                pbl = Lf[int(np.argmax(T.Lt))] / (Lf[int(np.argmax(T.Lt))] + Kd)
                trial = starts + [(dh / max(pbl, 0.3), dn / max(pbl, 0.3)) for dh, dn in starts[-3:]]
                bestk = None
                for dh0, dn0 in trial:
                    p.site = k
                    p.dH, p.dN = float(np.clip(dh0, -0.34, 0.34)), float(np.clip(dn0, -3.1, 3.1))
                    c2 = fit_residue_in_site(T, peaks, sites, base, sig, p, nfev=40)
                    if bestk is None or c2 < bestk[0]:
                        bestk = (c2, p.dH, p.dN)
                opts.append((bestk[0] + pen, k, bestk[1], bestk[2]))
            p.site = None
            opts.append((chi2_static(T, peaks, sites, base, sig, p), None, 0.0, 0.0))
            c, k, dH, dN = min(opts, key=lambda o: o[0])
            if k is not None and abs(dH) < MIN_DH / 2 and abs(dN) < MIN_DN / 2:
                k, dH, dN = None, 0.0, 0.0       # below half the smallest reporter shift the task allows
            p.site, p.dH, p.dN = k, dH, dN
        used = {p.site for p in peaks if p.site is not None}
        sites = {k: v for k, v in sites.items() if k in used}
        if not sites:
            break
        base = refine(T, peaks, sites, base, sig, rounds=2, full=False)
    return sites, base


def own_model(T, peaks, own_sites):
    """Full model with every candidate on its own site (one-site ligand balance each)."""
    tot = np.zeros(T.Y.shape)
    for p in peaks:
        if p.site is None:
            tot += peak_planes(T, p, {}, T.Lt, slice(None), slice(None))
        else:
            Kd, koff, comp = own_sites[p.site]
            Lf = free_ligand(T.Lt, T.Pt, [Kd] + list(comp))
            tot += peak_planes(T, p, {p.site: (Kd, koff)}, Lf, slice(None), slice(None))
    return tot


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
