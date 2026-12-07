"""Reference analysis of the HSQC titration: whole-plane 2D Bloch-McConnell lineshape model.

python3 solve.py DATA_DIR OUT_JSON

1. Ligand-free planes: all assigned peaks + quadratic baseline fitted to the whole mean reference
   plane by variable projection; residual maxima become unassigned peaks.
2. Tracking: every plane fitted as a whole, each peak a 2D Lorentzian started from the previous
   plane. Candidates are residues displaced or broadened by more than 0.12 half widths; initial Kd
   and shift changes from fast-exchange shift curves.
3. Sites: candidates clustered in log Kd into 1, 2 or 3 sites, each refined with the exact model;
   more sites kept only if chi^2 drops by more than 100.
4. Global fit: exact 2D lineshapes (exchange in both evolution periods, States, absorption) for
   all planes on the union of candidate windows, every other peak modelled, per-plane quadratic
   baselines projected out, free ligand from the mass balance over all sites, dilution applied.
5. Discrete checks: each residue moved to every other site (kept if chi^2 drops) and to none (kept
   if it costs less than 30); final refit.
"""
import csv, itertools, json, math, os, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # one BLAS thread: the host may report more cores than are allotted
import numpy as np
from scipy.optimize import brentq, least_squares, minimize
import scipy.linalg
import scipy.optimize._lsq.trf as _trf


def _thin_svd(J, full_matrices=False, **kw):
    """Thin SVD of a tall Jacobian from the eigendecomposition of J^T J (about 5x faster than
    LAPACK here); falls back to the direct SVD when J is ill-conditioned."""
    m, n = J.shape
    if full_matrices or m < 20 * n:
        return scipy.linalg.svd(J, full_matrices=full_matrices, **kw)
    w, V = np.linalg.eigh(J.T @ J)
    w, V = w[::-1], V[:, ::-1]
    if w[-1] <= w[0] * 1e-12:
        return scipy.linalg.svd(J, full_matrices=False, **kw)
    s = np.sqrt(w)
    return (J @ V) / s, s, V.T


_trf.svd = _thin_svd


# ---------------------------------------------------------------- physics
def free_ligand(Lt, Pt, Kds):
    if Lt <= 0:
        return 0.0
    f = lambda x: x + Pt * sum(x / (x + k) for k in Kds) - Lt
    return brentq(f, 0.0, Lt, xtol=1e-15, rtol=1e-14)


def lineshape(wN, wH, OmNf, OmNb, OmHf, OmHb, RN, RH, pb, kex):
    pf = 1.0 - pb
    kfb, kbf = pb * kex, pf * kex
    a = 1j * (wN - OmNf) + RN + kfb; d = 1j * (wN - OmNb) + RN + kbf; det = a * d - kfb * kbf
    vf = ((d * pf + kbf * pb) / det).real; vb = ((kfb * pf + a * pb) / det).real
    a = 1j * (wH - OmHf) + RH + kfb; d = 1j * (wH - OmHb) + RH + kbf; det = a * d - kfb * kbf
    rf = ((d + kfb) / det).real; rb = ((kbf + a) / det).real
    return np.outer(vf, rf) + np.outer(vb, rb)


class Data:
    def __init__(self, d):
        E = json.load(open(os.path.join(d, "experiment.json")))
        self.E = E
        self.Hm, self.Nm = E["h1_larmor_MHz"], E["n15_larmor_MHz"]
        ah, an = E["axes"]["h1_ppm"], E["axes"]["n15_ppm"]
        self.h = np.linspace(ah["start_ppm"], ah["end_ppm"], ah["points"])
        self.n = np.linspace(an["start_ppm"], an["end_ppm"], an["points"])
        self.wH = 2 * math.pi * self.h * self.Hm
        self.wN = 2 * math.pi * self.n * self.Nm
        rows = list(csv.DictReader(open(os.path.join(d, "titration.csv"))))
        self.planes = np.load(os.path.join(d, "hsqc_titration_planes.npy")).astype(float)
        V0, P0, S = E["initial_volume_uL"], E["initial_protein_uM"], E["ligand_stock_uM"]
        self.Pt, self.Lt, self.fac = [], [], []
        for r in rows:
            v = float(r["ligand_stock_added_uL"])
            Vt = V0 + v
            self.Pt.append(P0 * V0 / Vt); self.Lt.append(S * v / Vt)
            self.fac.append(V0 / Vt * float(r["scans"]) / 16.0)
        self.scans = np.array([float(r["scans"]) for r in rows])
        self.fac = np.array(self.fac)
        # normalised planes (per 16 scans, undiluted protein); noise sd per normalised plane
        rep = [i for i, r in enumerate(rows) if float(r["ligand_stock_added_uL"]) == 0]
        X, Y = np.meshgrid((self.h - self.h.mean()) / (self.h.max() - self.h.mean()),
                           (self.n - self.n.mean()) / (self.n.max() - self.n.mean()))
        Bq = np.stack([np.ones_like(X), X, Y, X * X, Y * Y, X * Y]).reshape(6, -1).T
        diff = (self.planes[rep[0]] - self.planes[rep[1]]).ravel()
        diff = diff - Bq @ np.linalg.lstsq(Bq, diff, rcond=None)[0]     # the replicates' baselines differ
        s16 = 1.4826 * np.median(np.abs(diff)) / math.sqrt(2) / math.sqrt(self.scans[rep[0]] / 16)
        self.sig = s16 * np.sqrt(self.scans / 16.0)
        self.names = [a["residue"] for a in E["assignments"]]
        self.listed = {a["residue"]: (a["free_h1_shift_ppm"], a["free_n15_shift_ppm"]) for a in E["assignments"]}
        X, Y = np.meshgrid((self.h - self.h.mean()) / (self.h.max() - self.h.mean()),
                           (self.n - self.n.mean()) / (self.n.max() - self.n.mean()))
        self.B = np.stack([np.ones_like(X), X, Y, X * X, Y * Y, X * Y]).reshape(6, -1).T

    def om(self, hp, np_):
        return 2 * math.pi * hp * self.Hm, 2 * math.pi * np_ * self.Nm


# ---------------------------------------------------------------- static-peak whole-plane fits
def _lor(w, Om, R):
    """1D absorption Lorentzian and its derivatives with respect to Om and R."""
    d = w - Om; q = R * R + d * d
    return R / q, 2 * R * d / (q * q), (d * d - R * R) / (q * q)


def static_fit(D, img, pk, lo, hi, nfev):
    """Whole-plane least squares of static 2D Lorentzians (h, n, HWHM_H Hz, HWHM_N Hz per peak) plus
    the quadratic baseline; amplitudes and baseline solved linearly (variable projection) and an
    analytic Kaufman Jacobian for the peak parameters."""
    y = img.ravel(); npk = len(pk)
    cH, cN = 2 * math.pi * D.Hm, 2 * math.pi * D.Nm

    def parts(x):
        P = x.reshape(npk, 4)
        LH = [_lor(D.wH, cH * h, 2 * math.pi * gH) for h, _, gH, _ in P]
        LN = [_lor(D.wN, cN * n, 2 * math.pi * gN) for _, n, _, gN in P]
        A = np.empty((y.size, npk + D.B.shape[1]))
        for i in range(npk):
            A[:, i] = np.outer(LN[i][0], LH[i][0]).ravel()
        A[:, npk:] = D.B
        return LH, LN, A

    def solve(x):
        LH, LN, A = parts(x)
        Q, Rm = np.linalg.qr(A)
        c = np.linalg.solve(Rm, Q.T @ y)
        return LH, LN, A, Q, c

    def resid(x):
        _, _, A, _, c = solve(x)
        return A @ c - y

    def jac(x):
        LH, LN, A, Q, c = solve(x)
        J = np.empty((y.size, 4 * npk))
        for i in range(npk):
            cols = [np.outer(LN[i][0], LH[i][1] * cH), np.outer(LN[i][1] * cN, LH[i][0]),
                    np.outer(LN[i][0], LH[i][2] * 2 * math.pi), np.outer(LN[i][2] * 2 * math.pi, LH[i][0])]
            for t, col in enumerate(cols):
                J[:, 4 * i + t] = c[i] * col.ravel()
        return J - Q @ (Q.T @ J)

    x0 = np.clip(np.array(pk, float).ravel(), np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    r = least_squares(resid, x0, jac=jac, bounds=(lo, hi), x_scale="jac", max_nfev=nfev)
    _, _, A, _, c = solve(r.x)
    return r.x.reshape(npk, 4), c, (y - A @ c).reshape(img.shape)


# ---------------------------------------------------------------- step 1: free spectrum
def fit_free(D):
    ref_idx = [i for i in range(len(D.Lt)) if D.Lt[i] == 0]
    img = np.mean([D.planes[i] / D.fac[i] for i in ref_idx], axis=0)
    peaks = [list(D.listed[n]) + [15.0, 8.0] for n in D.names]     # h, n, HWHM_H Hz, HWHM_N Hz

    def shapes(pk):
        out = []
        for (hp, np_, gH, gN) in pk:
            OH, ON = D.om(hp, np_)
            out.append(lineshape(D.wN, D.wH, ON, ON, OH, OH, 2 * math.pi * abs(gN), 2 * math.pi * abs(gH), 0.0, 1.0).ravel())
        return np.array(out)

    def solve_lin(pk):
        A = np.vstack([shapes(pk), D.B.T]).T
        c, *_ = np.linalg.lstsq(A, img.ravel(), rcond=None)
        return c, A

    def resid(x, npk):
        pk = x.reshape(npk, 4)
        c, A = solve_lin(pk)
        return (A @ c - img.ravel())

    for rnd in range(3):
        npk = len(peaks)
        x0 = np.array(peaks).ravel()
        lo = []; hi = []
        for i, (hp, np_, gH, gN) in enumerate(peaks):
            lo += [hp - 0.05, np_ - 0.4, 3, 2]; hi += [hp + 0.05, np_ + 0.4, 40, 25]
        P, c, res = static_fit(D, img, peaks, lo, hi, 60)
        peaks = [list(p) for p in P]
        sig16 = D.sig[ref_idx[0]] / D.fac[ref_idx[0]] / math.sqrt(len(ref_idx))
        k = np.unravel_index(np.argmax(res), res.shape)
        if res[k] < 8 * sig16 * 3 or rnd == 2:
            break
        # add unassigned peaks at residual maxima (up to 4 per round)
        for _ in range(4):
            k = np.unravel_index(np.argmax(res), res.shape)
            if res[k] < 24 * sig16:
                break
            peaks.append([D.h[k[1]], D.n[k[0]], 10.0, 5.0])
            res[max(0, k[0] - 6):k[0] + 7, max(0, k[1] - 6):k[1] + 7] = 0
    c, A = solve_lin(peaks)
    nres = len(D.names)
    vol = c[:len(peaks)]
    return [dict(h=p[0], n=p[1], gH=p[2], gN=p[3], vol=v) for p, v in zip(peaks, vol)], nres


# ---------------------------------------------------------------- model of all planes
class Model:
    def __init__(self, D, peaks, nres):
        self.D, self.peaks, self.nres = D, peaks, nres
        self.site_of = {}                       # residue index -> site key
        self.delta = {}                         # residue index -> (dH, dN)
        self.sites = {}                         # site key -> [Kd, koff]

    def Lfree(self, sites):
        Kds = [v[0] for v in sites.values()]
        return [free_ligand(L, P, Kds) if Kds else L for L, P in zip(self.D.Lt, self.D.Pt)]

    def peak_planes(self, i, Lf, site_par=None, delta=None, rows=slice(None), cols=slice(None)):
        D, p = self.D, self.peaks[i]
        wN, wH = D.wN[rows], D.wH[cols]
        OH, ON = D.om(p["h"], p["n"])
        RH, RN = 2 * math.pi * p["gH"], 2 * math.pi * p["gN"]
        out = []
        for k in range(len(D.Lt)):
            if site_par is None:
                s = lineshape(wN, wH, ON, ON, OH, OH, RN, RH, 0.0, 1.0)
            else:
                Kd, koff = site_par
                pb = min(Lf[k] / (Lf[k] + Kd), 1 - 1e-9); kex = koff / (1 - pb)
                OHb, ONb = D.om(p["h"] + delta[0], p["n"] + delta[1])
                s = lineshape(wN, wH, ON, ONb, OH, OHb, RN, RH, pb, kex)
            out.append(p["vol"] * D.fac[k] * s)
        return np.array(out)

    def all_planes(self, sites, site_of, delta, rows=slice(None), cols=slice(None), skip=()):
        Lf = self.Lfree(sites)
        tot = 0
        for i in range(len(self.peaks)):
            if i in skip:
                continue
            if i in site_of:
                tot = tot + self.peak_planes(i, Lf, sites[site_of[i]], delta[i], rows, cols)
            else:
                tot = tot + self.peak_planes(i, Lf, None, None, rows, cols)
        return tot


def baseline_resid(D, model_planes, rows=slice(None), cols=slice(None)):
    """Residual (normalised by sigma) after solving each plane's quadratic baseline linearly."""
    nr = D.planes.shape[1]; nc = D.planes.shape[2]
    idx = np.arange(nr * nc).reshape(nr, nc)[rows, cols].ravel()
    B = D.B[idx]
    out = []
    for k in range(len(D.Lt)):
        r = D.planes[k][rows, cols].ravel() - model_planes[k].ravel()
        c, *_ = np.linalg.lstsq(B, r, rcond=None)
        out.append((r - B @ c) / D.sig[k])
    return np.concatenate(out)


def window(D, p, dh=0.32, dn=2.6):
    rows = slice(np.searchsorted(D.n, p["n"] - dn), np.searchsorted(D.n, p["n"] + dn))
    cols = slice(np.searchsorted(D.h, p["h"] - dh), np.searchsorted(D.h, p["h"] + dh))
    return rows, cols


# ---------------------------------------------------------------- step 2: plane-by-plane tracking
def track(D, peaks):
    """Whole-plane fit of every plane, each peak a single 2D Lorentzian started from the previous
    plane; returns per-plane (h, n, gH, gN, vol) for every peak."""
    def shapes(pk):
        out = []
        for (hp, np_, gH, gN) in pk:
            OH, ON = D.om(hp, np_)
            out.append(lineshape(D.wN, D.wH, ON, ON, OH, OH, 2 * math.pi * abs(gN), 2 * math.pi * abs(gH), 0.0, 1.0).ravel())
        return np.array(out)

    cur = [[p["h"], p["n"], p["gH"], p["gN"]] for p in peaks]
    traj = []
    order = np.argsort(D.Lt, kind="stable")
    for k in order:
        img = D.planes[k].ravel() / D.fac[k]

        def resid(x):
            A = np.vstack([shapes(x.reshape(-1, 4)), D.B.T]).T
            c, *_ = np.linalg.lstsq(A, img, rcond=None)
            return A @ c - img

        lo, hi = [], []
        for (hp, np_, gH, gN) in cur:
            lo += [hp - 0.12, np_ - 0.9, 3, 2]; hi += [hp + 0.12, np_ + 0.9, 120, 80]
        P, c, _ = static_fit(D, img.reshape(D.planes.shape[1:]), cur, lo, hi, 40)
        cur = [list(v) for v in P]
        traj.append((k, [cur[i] + [c[i]] for i in range(len(cur))]))
        print("tracked plane", k, file=sys.stderr, flush=True)
    traj.sort()
    return np.array([t[1] for t in traj])      # [plane, peak, (h, n, gH, gN, vol)]


# ---------------------------------------------------------------- step 3-5: sites and global fit
class Global:
    """Model of all planes on the union of windows around the candidate residues: static peaks +
    perturbed residues with shared site parameters; per-plane quadratic baselines are projected
    out linearly. The Jacobian is assembled from per-residue window derivatives."""

    def __init__(self, D, peaks, cand):
        self.D, self.peaks = D, peaks
        nr, nc = D.planes.shape[1:]
        mask = np.zeros((nr, nc), bool)
        self.win = {}
        for i in cand:
            rows, cols = window(D, peaks[i], 0.40, 3.2)
            self.win[i] = (rows, cols)
            mask[rows, cols] = True
        self.mask = mask
        self.flat = np.flatnonzero(mask.ravel())
        B = D.B[self.flat]
        self.B = B
        self.Bp = np.linalg.pinv(B)
        self.y = np.array([D.planes[k].ravel()[self.flat] for k in range(len(D.Lt))])
        self.stat_cache = {}
        # index of window pixels inside the masked vector
        pos = -np.ones(nr * nc, int); pos[self.flat] = np.arange(len(self.flat))
        self.wpos = {i: pos[np.arange(nr * nc).reshape(nr, nc)[r, c].ravel()] for i, (r, c) in self.win.items()}

    def proj(self, v):            # remove quadratic baseline from a masked plane vector
        return v - self.B @ (self.Bp @ v)

    def static(self, assign):
        key = tuple(sorted(assign))
        if key not in self.stat_cache:
            D = self.D
            tot = np.zeros(self.y.shape)
            for i, p in enumerate(self.peaks):
                if i in assign:
                    continue
                OH, ON = D.om(p["h"], p["n"])
                s = lineshape(D.wN, D.wH, ON, ON, OH, OH, 2 * math.pi * p["gN"], 2 * math.pi * p["gH"], 0.0, 1.0).ravel()[self.flat]
                tot += p["vol"] * D.fac[:, None] * s[None]
            self.stat_cache = {key: tot}
        return self.stat_cache[key]

    def contrib(self, i, Kd, koff, dl, Lf):
        """Contribution of residue i in its window: array [plane, window pixel]."""
        D, p = self.D, self.peaks[i]
        rows, cols = self.win[i]
        OH, ON = D.om(p["h"], p["n"]); OHb, ONb = D.om(p["h"] + dl[0], p["n"] + dl[1])
        RH, RN = 2 * math.pi * p["gH"], 2 * math.pi * p["gN"]
        out = []
        for q in range(len(D.Lt)):
            pb = min(Lf[q] / (Lf[q] + Kd), 1 - 1e-9)
            out.append(p["vol"] * D.fac[q] * lineshape(D.wN[rows], D.wH[cols], ON, ONb, OH, OHb, RN, RH, pb, koff / (1 - pb)).ravel())
        return np.array(out)

    def lfree(self, sites):
        Kds = [math.exp(sites[k][0]) for k in sorted(sites)]
        return [free_ligand(L, P, Kds) for L, P in zip(self.D.Lt, self.D.Pt)]

    def model(self, assign, sites, delta):
        Lf = self.lfree(sites)
        m = self.static(assign).copy()
        for i, k in assign.items():
            m[:, self.wpos[i]] += self.contrib(i, math.exp(sites[k][0]), math.exp(sites[k][1]), delta[i], Lf)
        return m

    def proj_all(self, F):        # proj() applied to every row of F [plane, masked pixel]
        return F - (F @ self.Bp.T) @ self.B.T

    def resid(self, assign, sites, delta):
        m = self.model(assign, sites, delta)
        return (self.proj_all(self.y - m) / self.D.sig[:, None]).ravel()

    def fit(self, assign, sites, delta, nfev=60):
        keys = sorted(sites)
        res_ids = sorted(assign)
        nq = len(self.D.Lt); npx = len(self.flat)

        def unpack(x):
            st = {k: [x[2 * j], x[2 * j + 1]] for j, k in enumerate(keys)}
            o = 2 * len(keys)
            dl = {i: (x[o + 2 * j], x[o + 2 * j + 1]) for j, i in enumerate(res_ids)}
            return st, dl

        def jac(x):
            st, dl = unpack(x)
            Lf = self.lfree(st)
            J = np.zeros((nq * npx, len(x)), order="F")       # columns contiguous
            base = {i: self.contrib(i, math.exp(st[assign[i]][0]), math.exp(st[assign[i]][1]), dl[i], Lf) for i in res_ids}

            sig = np.asarray(self.D.sig, float)[:, None]
            coef = {}                                          # baseline coefficients per column

            def put(col, i, dc):
                w = self.wpos[i]
                J[:, col].reshape(nq, npx)[:, w] -= dc / sig
                coef[col] = coef.get(col, 0.0) + dc @ self.Bp[:, w].T
            for j, k in enumerate(keys):
                for t in range(2):
                    h = 1e-4
                    st2 = {kk: list(v) for kk, v in st.items()}; st2[k][t] += h
                    Lf2 = self.lfree(st2) if t == 0 else Lf
                    for i in res_ids:
                        kk = assign[i]
                        c2 = self.contrib(i, math.exp(st2[kk][0]), math.exp(st2[kk][1]), dl[i], Lf2)
                        if kk == k or t == 0:
                            put(2 * j + t, i, (c2 - base[i]) / h)
            o = 2 * len(keys)
            for jj, i in enumerate(res_ids):
                for t, h in ((0, 1e-5), (1, 1e-4)):
                    d2 = list(dl[i]); d2[t] += h
                    c2 = self.contrib(i, math.exp(st[assign[i]][0]), math.exp(st[assign[i]][1]), d2, Lf)
                    put(o + 2 * jj + t, i, (c2 - base[i]) / h)
            for col, cf in coef.items():                       # add back the projected-out baseline part
                J[:, col].reshape(nq, npx)[:] += (cf @ self.B.T) / sig
            return J

        x0 = [v for k in keys for v in sites[k]] + [v for i in res_ids for v in delta[i]]
        lo = [math.log(0.5), math.log(5.0)] * len(keys) + [-0.6, -5.0] * len(res_ids)
        hi = [math.log(5e4), math.log(5e4)] * len(keys) + [0.6, 5.0] * len(res_ids)
        x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r = least_squares(lambda x: self.resid(assign, *unpack(x)), x0, jac=jac, bounds=(lo, hi),
                          x_scale="jac", max_nfev=nfev)
        st, dl = unpack(r.x)
        return 2 * r.cost, st, dl


def single_site_curve(Lt, Pt, Kd):
    return np.array([free_ligand(L, P, [Kd]) for L, P in zip(Lt, Pt)])


# ---------------------------------------------------------------- main
def main(data_dir, out_json, cached=None):
    D = Data(data_dir)
    if cached is None:
        peaks, nres = fit_free(D)
        T = track(D, peaks)
    else:
        peaks, nres, T = cached
    ref = [q for q in range(len(D.Lt)) if D.Lt[q] == 0]
    h0 = T[ref, :, 0].mean(0); n0 = T[ref, :, 1].mean(0)

    # ---- step 3: candidates from the trajectories (displacement or broadening beyond noise)
    hw_h = np.array([p["gH"] for p in peaks]) / D.Hm; hw_n = np.array([p["gN"] for p in peaks]) / D.Nm
    cand, init = [], {}
    for i in range(nres):
        dh = T[:, i, 0] - h0[i]; dn = T[:, i, 1] - n0[i]
        disp = np.sqrt((dh / hw_h[i]) ** 2 + (dn / hw_n[i]) ** 2)
        broad = T[:, i, 2] / peaks[i]["gH"] - 1
        if disp.max() > 0.12 or broad.max() > 0.12:
            cand.append(i)
            # fast-exchange shift curve with its own Kd (initial values only)
            best = None
            for Kd in np.exp(np.linspace(math.log(5), math.log(5000), 61)):
                Lf = single_site_curve(D.Lt, D.Pt, Kd); pb = Lf / (Lf + Kd)
                A = pb[:, None]
                ch, *_ = np.linalg.lstsq(A, dh, rcond=None); cn, *_ = np.linalg.lstsq(A, dn, rcond=None)
                e = ((A @ ch - dh) / hw_h[i]) ** 2 + ((A @ cn - dn) / hw_n[i]) ** 2
                if best is None or e.sum() < best[0]:
                    best = (e.sum(), Kd, ch[0], cn[0])
            init[i] = best[1:]
            print(D.names[i], "candidate: Kd0 %.0f dH0 %+.3f dN0 %+.3f" % best[1:], file=sys.stderr, flush=True)

    G = Global(D, peaks, cand)

    def kmeans_split(ids, k):
        v = np.array([math.log(init[i][0]) for i in ids])
        cents = np.quantile(v, np.linspace(0.2, 0.8, k))
        for _ in range(50):
            lab = np.argmin(np.abs(v[:, None] - cents[None]), 1)
            cents = np.array([v[lab == j].mean() if (lab == j).any() else cents[j] for j in range(k)])
        return {i: f"S{lab[j] + 1}" for j, i in enumerate(ids)}, cents

    def fit_structure(nsite, assign=None):
        if assign is None:
            assign, cents = kmeans_split(cand, nsite)
        else:
            cents = None
        keys = sorted(set(assign.values()))
        best = None
        for koff in (150.0, 400.0, 1000.0, 3000.0):
            sites = {}
            for k in keys:
                kd = np.median([init[i][0] for i in assign if assign[i] == k])
                sites[k] = [math.log(kd * 0.7), math.log(koff)]
            delta = {i: (init[i][1] * 1.1, init[i][2] * 1.1) for i in assign}
            c2 = (G.resid(assign, sites, delta) ** 2).sum()
            if best is None or c2 < best[0]:
                best = (c2, sites, delta)
        c2, sites, delta = G.fit(assign, best[1], best[2], nfev=80)
        return c2, assign, sites, delta

    results = {}
    for nsite in (1, 2, 3):
        if nsite > len(cand):
            break
        results[nsite] = fit_structure(nsite)
        print("sites", nsite, "chi2", round(results[nsite][0]), file=sys.stderr, flush=True)
    ns = 1
    for k in (2, 3):
        if k in results and results[ns][0] - results[k][0] > 100:
            ns = k
    c2, assign, sites, delta = results[ns]

    # ---- step 6: discrete checks: move each residue to every other site or to none
    improved = True
    while improved:
        improved = False
        for i in list(assign):
            for alt in [k for k in sites if k != assign[i]] + [None]:
                a2 = dict(assign)
                if alt is None:
                    del a2[i]
                else:
                    a2[i] = alt
                if not a2 or len(set(a2.values())) < len(sites):
                    continue
                d2 = {j: delta[j] for j in a2}
                c, s2, dl2 = G.fit(a2, sites, d2, nfev=30)
                # another site must lower chi^2; dropping a residue is accepted if it costs < 30
                accept = (c < c2 - 1e-6) if alt is not None else (c < c2 + 30.0)
                if accept:
                    print("move", D.names[i], assign[i], "->", alt, round(c2), "->", round(c), file=sys.stderr, flush=True)
                    c2, assign, sites, delta = c, a2, s2, dl2
                    improved = True
                    break
            if improved:
                break
    c2, sites, delta = G.fit(assign, sites, delta, nfev=150)
    out = {"binding_sites": []}
    for k in sorted(sites):
        out["binding_sites"].append({
            "Kd_uM": math.exp(sites[k][0]), "koff_per_s": math.exp(sites[k][1]),
            "shift_changes_ppm": {D.names[i]: {"dH": float(delta[i][0]), "dN": float(delta[i][1])}
                                  for i in sorted(assign) if assign[i] == k}})
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
