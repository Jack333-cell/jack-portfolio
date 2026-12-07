import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pass
from fitlib import load_cell, w2_from_files, dcenter, R_GAS  # noqa: E402
from lamm import simulate_batch  # noqa: E402

M1, VBAR, RHO, ETA, T = 28350.0, 0.7315, 1.01640, 0.011980, 293.15
RHO_W, ETA_W = 0.998234, 0.010020
BUOY = 1 - VBAR * RHO
FPM = 3.31
R_LO, R_HI = 6.075, 7.10
BOTTOMS = (7.2010, 7.1985, 7.2030)        # per cell, as stated in the instruction


def D_of(s, M):
    return s * R_GAS * T / (M * BUOY)


def s20w(s):
    return s * (ETA / ETA_W) * (1 - VBAR * RHO_W) / BUOY


def fix_jumps(Y, thr=0.5):
    """Remove integer fringe-count jumps: steps between neighbouring pixels near an integer."""
    Y = Y.copy()
    dy = np.diff(Y, axis=1)
    k = np.where(np.abs(dy) > thr, np.round(dy), 0.0)
    Y[:, 1:] -= np.cumsum(k, axis=1)
    return Y, int((k != 0).sum())


def glitch_scans(Y, fac=3.0, win=50):
    """Scans containing a segment whose local roughness is far above typical."""
    d2 = np.diff(Y, 2, axis=1) ** 2
    nw = d2.shape[1] // win
    loc = np.sqrt(d2[:, :nw * win].reshape(len(Y), nw, win).mean(2))
    return loc.max(1) > fac * np.median(loc)


class Data:
    def __init__(self, data_dir, cells=("1", "2", "3"), every=1, rstep=1, clean=True):
        self.cells = []
        self.log = {}
        for c in cells:
            t, w2t, r, Y = load_cell(data_dir, c)
            idx = np.where((r >= R_LO) & (r <= R_HI))[0]
            Y = Y[:, idx]
            r = r[idx]
            keep = np.ones(len(t), bool)
            if clean:
                Y, nj = fix_jumps(Y)
                keep = ~glitch_scans(Y)
                self.log[c] = dict(jumps=nj, dropped=list(np.where(~keep)[0] + 1))
            sel = np.where(keep)[0][::every]
            self.cells.append(dict(t=t[sel], w2t=w2t[sel], r=r[::rstep], Y=Y[sel][:, ::rstep]))
        self.w2f, self.ramp = w2_from_files(self.cells[0]["t"], self.cells[0]["w2t"])


class Model:
    """theta layout: s1, sn (S, buffer), log10 Kd(uM), log10 koff,
    [s_agg, log10 D_agg(1e-7), (agg weight fraction if use_ks)], [s_buf, log10 D_buf(1e-6)],
    [s_buf2, log10 D_buf2(1e-7) if use_mic: second buffer component], [ks (ml/mg) if use_ks], W per cell (uM, reacting protein), meniscus per cell.

    use_ks: hydrodynamic non-ideality s(c) = s0 / (1 + ks c_total); the aggregate then
    enters c_total, so its concentration is a nonlinear parameter (a weight fraction that
    is the same in every cell) instead of a linear amplitude."""

    def __init__(self, data, n, use_agg, koff=None, N=600, dt=10.0, use_buf=True, use_ks=False, use_mic=False):
        self.data, self.n, self.use_agg, self.koff = data, n, use_agg, koff
        self.use_buf = use_buf
        self.use_mic = use_mic
        self.use_ks = use_ks
        self.N, self.dt = N, dt
        self.nc = len(data.cells)
        self.k = 4 + (2 + use_ks) * use_agg + 2 * use_buf + 2 * use_mic + use_ks

    def unpack(self, th):
        p = dict(s1=th[0] * 1e-13, sn=th[1] * 1e-13, Kd=10 ** th[2] * 1e-6,
                 koff=10 ** th[3] if self.koff is None else self.koff)
        j = 4
        p["extra"] = []
        p["fa"] = None
        if self.use_agg:
            p["extra"].append((th[j] * 1e-13, 10 ** th[j + 1] * 1e-7))
            j += 2
            if self.use_ks:
                p["fa"] = th[j]
                j += 1
        if self.use_buf:
            p["extra"].append((th[j] * 1e-13, 10 ** th[j + 1] * 1e-6))
            j += 2
        if self.use_mic:
            p["extra"].append((th[j] * 1e-13, 10 ** th[j + 1] * 1e-7))
            j += 2
        p["ks"] = th[j] if self.use_ks else 0.0
        p["W"] = th[self.k:self.k + self.nc] * 1e-6
        p["men"] = th[self.k + self.nc:self.k + 2 * self.nc]
        return p

    def curves(self, th):
        p = self.unpack(th)
        n = self.n
        extra = p["extra"]
        nl_agg = self.use_agg and self.use_ks          # aggregate concentration is nonlinear
        cells = []
        for c, d in enumerate(self.data.cells):
            c0 = [1.0] * len(extra)
            if nl_agg:
                c0[0] = p["W"][c] * M1 * p["fa"] / (1.0 - p["fa"])   # mg/ml
            cells.append(dict(meniscus=p["men"][c], bottom=BOTTOMS[c], W=p["W"][c], t=d["t"], extra_c0=c0))
        wts = ([1.0] if nl_agg else ([0.0] if self.use_agg else [])) + ([0.0] if self.use_buf else []) + ([0.0] if self.use_mic else [])
        res = simulate_batch(cells, self.data.w2f, n, p["Kd"], p["koff"], p["s1"], D_of(p["s1"], M1),
                             p["sn"], D_of(p["sn"], n * M1), extra_sD=extra, N=self.N, dt=self.dt,
                             ks=p["ks"], M1w=M1, wts=wts)
        out = []
        q0 = 1 if nl_agg else 0                        # first extra species fitted linearly
        for d, (r_c, cs) in zip(self.data.cells, res):
            sig = (cs[0] + cs[1]) * M1 * FPM
            if nl_agg:
                sig = sig + cs[2] * FPM
            Mr = np.array([np.interp(d["r"], r_c, x) for x in sig])
            Ms = [np.array([np.interp(d["r"], r_c, x) for x in cs[2 + q]]) for q in range(q0, len(extra))]
            out.append((Mr, Ms))
        return out

    def residuals(self, th, return_parts=False):
        res, parts = [], []
        for d, (Mr, Ms) in zip(self.data.cells, self.curves(th)):
            E = dcenter(d["Y"] - Mr).ravel()
            a = []
            if Ms:
                P = np.array([dcenter(x).ravel() for x in Ms]).T
                a, *_ = np.linalg.lstsq(P, E, rcond=None)
                E = E - P @ a
            res.append(E)
            parts.append(list(np.atleast_1d(a)))
        r = np.concatenate(res)
        return (r, parts) if return_parts else r


_POOL_MODEL = None


def _eval(th):
    return _POOL_MODEL.residuals(th)


def fit(model, x0, lb=None, ub=None, steps=None, pool=None, verbose=0, max_nfev=60):
    global _POOL_MODEL
    _POOL_MODEL = model
    x0 = np.asarray(x0, float)
    steps = np.full(x0.size, 1e-4) if steps is None else np.asarray(steps)
    free = np.ones(x0.size, bool)
    if model.koff is not None:
        free[3] = False
    xf0 = x0[free]

    def full(xf):
        x = x0.copy()
        x[free] = xf
        return x

    def fun(xf):
        return model.residuals(full(xf))

    def jac(xf):
        x = full(xf)
        f0 = model.residuals(x)
        pts = []
        hs = []
        for i in np.where(free)[0]:
            xi = x.copy()
            h = steps[i] * max(1.0, abs(x[i]))
            xi[i] += h
            pts.append(xi)
            hs.append(h)
        F = pool.map(_eval, pts) if pool is not None else [model.residuals(p) for p in pts]
        return np.array([(Fi - f0) / h for Fi, h in zip(F, hs)]).T

    t0 = time.time()
    bounds = (-np.inf, np.inf) if lb is None else (np.asarray(lb)[free], np.asarray(ub)[free])
    r = least_squares(fun, xf0, jac=jac, bounds=bounds, method="trf", x_scale="jac",
                      verbose=verbose, max_nfev=max_nfev)
    x = full(r.x)
    chi2 = float((r.fun ** 2).sum())
    return x, chi2, r, time.time() - t0
