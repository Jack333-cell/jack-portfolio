#!/usr/bin/env python3
"""Reference analysis: probe diffusion in a hydrogel from raw sCMOS single-molecule movies.

Usage: python3 analyze.py DATA_DIR OUT_JSON

Pipeline
1. Camera: offset and read variance per pixel from the dark frames, conversion with the gain
   map, hot pixels (offset/variance outliers) replaced by the median of their neighbours.
2. Detection and localization: difference-of-Gaussians peaks, variance-weighted least-squares
   fit of a pixel-integrated Gaussian (x, y, width, photons, background) in 7x7 windows.
3. Linking: frame-to-frame Hungarian assignment within 1.2 um, separately for each field.
4. Depth calibration from the focus series of immobilised probe: each isolated molecule's
   detection curve gives its own focal position; aligned curves give the detection probability
   and the localization variance versus depth, and the dependence of the detection range on
   brightness (degree of labelling).
5. Kinetic model: jump distances at lags 1-6 pooled from all fields; for each state the
   probability of staying detected (depth and lateral field) is propagated with transfer
   matrices; per-axis variance 2D(n dt - te/3) + localization variance at both ends; field
   window factor; a small uniform component for mislinked pairs. Maximum likelihood on binned
   squared displacements gives f_fast, D_fast and D_slow.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- TIFF reading
import struct
import numpy as np

def read_tiff(path):
    raw = np.fromfile(path, dtype=np.uint8)
    b = raw.tobytes()
    assert b[:4] == b'II*\x00'
    off = struct.unpack_from('<I', b, 4)[0]
    pages, desc = [], ""
    while off:
        nt = struct.unpack_from('<H', b, off)[0]
        t = {}
        for k in range(nt):
            tag, typ, cnt = struct.unpack_from('<HHI', b, off + 2 + 12 * k)
            if typ == 3 and cnt == 1:
                val = struct.unpack_from('<H', b, off + 2 + 12 * k + 8)[0]
            else:
                val = struct.unpack_from('<I', b, off + 2 + 12 * k + 8)[0]
            t[tag] = (typ, cnt, val)
        w, h, bits = t[256][2], t[257][2], t[258][2]
        fmt = t.get(339, (3, 1, 1))[2]
        dt = '<u2' if (bits == 16 and fmt == 1) else '<f4'
        if 270 in t and not desc:
            typ, cnt, val = t[270]
            desc = b[val:val + cnt].rstrip(b'\x00').decode('ascii')
        so = t[273][2]
        pages.append(np.frombuffer(b, dtype=dt, count=w * h, offset=so).reshape(h, w))
        off = struct.unpack_from('<I', b, off + 2 + 12 * nt)[0]
    return np.array(pages), desc

import json, os
import numpy as np
from scipy import ndimage, optimize
from scipy.optimize import linear_sum_assignment
from scipy.special import erf


W = 7          # fitting window (pixels)
HW = W // 2


# ---------------------------------------------------------------- camera
def camera_model(dark, gain):
    dark = dark.astype(np.float64)
    off = dark.mean(0)
    var_adu = dark.var(0)
    rn2 = var_adu / gain ** 2                          # read variance in e-^2 (+ dark shot)
    med_off = np.median(off)
    mad = np.median(np.abs(off - med_off)) * 1.4826
    vmed = np.median(rn2)
    vmad = np.median(np.abs(rn2 - vmed)) * 1.4826
    hot = (off - med_off > 6 * mad + 2 * gain) | (rn2 - vmed > 8 * vmad + 4)
    return off, rn2, hot


def to_photons(stack, off, gain, hot):
    e = (stack.astype(np.float32) - off) / gain
    if hot.any():
        # replace hot pixels with the median of their 3x3 neighbours (excluding other hot pixels)
        good = (~hot).astype(np.float32)
        num = ndimage.uniform_filter(e * good, size=(1, 3, 3), mode='nearest')
        den = ndimage.uniform_filter(np.broadcast_to(good, e.shape).astype(np.float32), size=(1, 3, 3), mode='nearest')
        e = np.where(hot[None], num / np.maximum(den, 1e-6), e)
    return e


# ---------------------------------------------------------------- detection
def detect(img_e, thr, border=HW):
    g1 = ndimage.gaussian_filter(img_e, (0, 1.0, 1.0))
    g2 = ndimage.uniform_filter(img_e, (1, 9, 9))
    f = g1 - g2
    mx = ndimage.maximum_filter(f, size=(1, 5, 5))
    pk = (f == mx) & (f > thr)
    pk[:, :border] = pk[:, -border:] = False
    pk[:, :, :border] = pk[:, :, -border:] = False
    return np.argwhere(pk)          # (frame, row, col)


# ---------------------------------------------------------------- localization
def _model(p, xx, yy):
    x0, y0, s, N, b = [p[:, k][:, None, None] for k in range(5)]
    sq = np.sqrt(2) * s
    ex = 0.5 * (erf((xx + 0.5 - x0) / sq) - erf((xx - 0.5 - x0) / sq))
    ey = 0.5 * (erf((yy + 0.5 - y0) / sq) - erf((yy - 0.5 - y0) / sq))
    return b + N * ex * ey


def localize(img_e, rn2, peaks, iters=25):
    """Vectorized weighted least squares (sCMOS variance-weighted) Gaussian fits."""
    nf, H, Wd = img_e.shape
    t, r, c = peaks.T
    dr, dc = np.mgrid[-HW:HW + 1, -HW:HW + 1]
    rows = r[:, None, None] + dr
    cols = c[:, None, None] + dc
    d = img_e[t[:, None, None], rows, cols].astype(np.float64)
    v_rn = rn2[rows, cols]
    yy, xx = dr[None].astype(float), dc[None].astype(float)
    b0 = np.percentile(d.reshape(len(d), -1), 20, axis=1)
    N0 = np.clip((d - b0[:, None, None]).sum((1, 2)), 10, None)
    p = np.column_stack([np.zeros(len(d)), np.zeros(len(d)), np.full(len(d), 1.2), N0, b0])
    lam = np.full(len(d), 1e-2)
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3])

    def cost(p):
        m = _model(p, xx, yy)
        w = 1.0 / (np.clip(m, 1e-3, None) + v_rn)
        return ((d - m) ** 2 * w).sum((1, 2)), m, w

    cst, m, w = cost(p)
    for _ in range(iters):
        J = np.empty(d.shape + (5,))
        for k in range(5):
            dp = np.zeros_like(p)
            dp[:, k] = eps[k] * np.maximum(1, np.abs(p[:, k]))
            J[..., k] = (_model(p + dp, xx, yy) - m) / dp[:, k][:, None, None]
        Jf = J.reshape(len(d), -1, 5)
        wf = w.reshape(len(d), -1)
        rf = (d - m).reshape(len(d), -1)
        A = np.einsum('npi,np,npj->nij', Jf, wf, Jf)
        g = np.einsum('npi,np,np->ni', Jf, wf, rf)
        Ad = A + lam[:, None, None] * np.eye(5)[None] * np.maximum(np.diagonal(A, axis1=1, axis2=2), 1e-9)[:, :, None]
        try:
            step = np.linalg.solve(Ad, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(g)
        pn = p + step
        pn[:, 2] = np.clip(pn[:, 2], 0.4, 6.0)
        pn[:, 0:2] = np.clip(pn[:, 0:2], -HW, HW)
        cn, mn, wn = cost(pn)
        ok = cn < cst
        p = np.where(ok[:, None], pn, p)
        cst = np.where(ok, cn, cst)
        m = np.where(ok[:, None, None], mn, m)
        w = np.where(ok[:, None, None], wn, w)
        lam = np.where(ok, lam * 0.3, lam * 10)
    out = np.column_stack([t, c + p[:, 0], r + p[:, 1], p[:, 2], p[:, 3], p[:, 4], cst / (W * W)])
    return out   # frame, x(px), y(px), sigma(px), N, b, reduced chi2


def accept(loc):
    s, N, chi = loc[:, 3], loc[:, 4], loc[:, 6]
    return (s > 0.65) & (s < 3.5) & (N > 40) & (chi < 4) & (np.abs(loc[:, 1] - np.round(loc[:, 1])) < 10)


def process_stack(stack, off, gain, hot, rn2, thr):
    e = to_photons(stack, off, gain, hot)
    pk = detect(e, thr)
    if len(pk) == 0:
        return np.zeros((0, 7))
    loc = []
    for i in range(0, len(pk), 20000):
        loc.append(localize(e, rn2, pk[i:i + 20000]))
    loc = np.vstack(loc)
    return loc[accept(loc)]


# ---------------------------------------------------------------- linking
def link(loc, pix, rmax_um):
    """Frame-to-frame Hungarian linking without gaps. Returns track id per localization."""
    order = np.lexsort((loc[:, 1], loc[:, 0]))
    loc = loc[order]
    fr = loc[:, 0].astype(int)
    tid = -np.ones(len(loc), int)
    nxt = 0
    starts = np.searchsorted(fr, np.arange(fr.max() + 2))
    prev = np.arange(starts[0], starts[1])
    tid[prev] = np.arange(nxt, nxt + len(prev)); nxt += len(prev)
    rmax = rmax_um / pix
    for k in range(1, fr.max() + 1):
        cur = np.arange(starts[k], starts[k + 1])
        if len(prev) and len(cur):
            dx = loc[prev, 1][:, None] - loc[cur, 1][None]
            dy = loc[prev, 2][:, None] - loc[cur, 2][None]
            dd = np.hypot(dx, dy)
            big = 1e6
            cm = np.where(dd < rmax, dd ** 2, big)
            ri, ci = linear_sum_assignment(cm)
            okk = cm[ri, ci] < big
            tid[cur[ci[okk]]] = tid[prev[ri[okk]]]
        new = cur[tid[cur] < 0]
        tid[new] = np.arange(nxt, nxt + len(new)); nxt += len(new)
        prev = cur
    return loc, tid


def jumps(loc, tid, pix, maxlag):
    out = {n: [] for n in range(1, maxlag + 1)}
    o = np.lexsort((loc[:, 0], tid))
    l, t = loc[o], tid[o]
    br = np.flatnonzero(np.diff(t)) + 1
    for seg in np.split(np.arange(len(t)), br):
        if len(seg) < 2:
            continue
        xy = l[seg, 1:3] * pix
        for n in range(1, min(maxlag, len(seg) - 1) + 1):
            out[n].append(np.sum((xy[n:] - xy[:-n]) ** 2, 1))
    return {n: (np.concatenate(v) if v else np.zeros(0)) for n, v in out.items()}


# ---------------------------------------------------------------- z detection profile
def zprofile(zs, zmeta, off, gain, hot, rn2, thr, pix, iso_px=8.0):
    posn = np.array(zmeta['position'])
    zall = np.array(zmeta['z_offset_um'])
    out = [_zprofile_one(zs[posn == q], zall[posn == q], off, gain, hot, rn2, thr, pix, iso_px)
           for q in np.unique(posn)]
    keep = [k for o in out for k in o[0]]
    raw = np.array([c for o in out for c in o[1]])
    # detection edge versus brightness: regress the fitted half-width on log photon count
    # (removes the fit noise of individual curves, keeps brightness heterogeneity)
    lnN, h = raw[:, 0], raw[:, 1]
    cf = np.polyfit(lnN, h, 1)
    classes = np.column_stack([np.zeros(len(raw)), np.polyval(cf, lnN),
                               np.full(len(raw), np.median(raw[:, 2])), np.full(len(raw), np.median(raw[:, 3]))])
    det_n = sum(o[2] for o in out); det_k = sum(o[3] for o in out)
    vsum = sum(o[4] for o in out); vw = sum(o[5] for o in out)
    zb = out[0][6]
    pz = det_k / np.maximum(det_n, 1)
    var = np.where(vw > 0, vsum / np.maximum(vw, 1), np.nan) * pix ** 2
    good = ~np.isnan(var) & (vw >= 10)
    c = np.polyfit(zb[good] ** 2, np.log(var[good]), 1, w=np.sqrt(vw[good]))
    varf = np.exp(np.polyval(c, zb ** 2))
    return zb, pz, varf, len(keep), classes


def _zprofile_one(zs, zoff, off, gain, hot, rn2, thr, pix, iso_px):
    """Detection probability and localization variance (um^2, per axis) versus depth, from a
    focus series of immobile molecules distributed in depth. Each molecule's own focal position
    is the centre of its fitted detection curve."""
    loc = process_stack(zs, off, gain, hot, rn2, thr)
    nfr = len(zoff)
    # molecules: clusters of localizations in xy (immobile)
    H, _, _ = np.histogram2d(loc[:, 1], loc[:, 2], bins=[np.arange(0, zs.shape[2] + 1, 1.0),
                                                       np.arange(0, zs.shape[1] + 1, 1.0)])
    Hs = ndimage.gaussian_filter(H, 1.0)
    pk = (Hs == ndimage.maximum_filter(Hs, 5)) & (Hs > 3.0)
    cand = np.argwhere(pk) + 0.5
    cent = []
    for cx, cy in cand:
        sel = np.hypot(loc[:, 1] - cx, loc[:, 2] - cy) < 1.5
        if sel.sum() >= 6:
            cent.append(np.median(loc[sel, 1:3], 0))
    cent = np.array(cent)
    dmat = np.hypot(cent[:, 0][:, None] - cent[:, 0][None], cent[:, 1][:, None] - cent[:, 1][None])
    np.fill_diagonal(dmat, 1e9)
    iso = cent[dmat.min(1) > iso_px]
    nm = len(iso)
    hit = np.zeros((nfr, nm), bool)
    pos = np.full((nfr, nm, 2), np.nan)
    fr = loc[:, 0].astype(int)
    for k in range(nfr):
        Lk = loc[fr == k]
        if len(Lk):
            dd = np.hypot(Lk[:, 1][:, None] - iso[:, 0][None], Lk[:, 2][:, None] - iso[:, 1][None])
            j = dd.argmin(0)
            h = dd[j, np.arange(nm)] < 2.0
            hit[k] = h
            pos[k, h] = Lk[j[h], 1:3]
    classes, keep = [], []
    for m in range(nm):
        y = hit[:, m].astype(float)
        if y.sum() < 6:
            continue
        zc0 = np.average(zoff, weights=y)
        def nll(q):
            c0, h, w, a = q[0], np.exp(q[1]), np.exp(q[2]), 1 / (1 + np.exp(-q[3]))
            b = 1 / (1 + np.exp(-q[4])) * 0.05
            pr = b + (a - b) / (1 + np.exp((np.abs(zoff - c0) - h) / w))
            pr = np.clip(pr, 1e-6, 1 - 1e-6)
            return -(y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum()
        r = optimize.minimize(nll, [zc0, np.log(0.5), np.log(0.08), 4.0, -3.0], method='Nelder-Mead',
                              options=dict(maxiter=3000, xatol=1e-5, fatol=1e-6))
        c0, h, w, a = r.x[0], np.exp(r.x[1]), np.exp(r.x[2]), 1 / (1 + np.exp(-r.x[3]))
        w = max(w, 0.02)
        # use molecules whose whole detection curve lies inside the scanned range
        if zoff.min() + h + 4 * w < c0 < zoff.max() - h - 4 * w:
            infoc = (np.abs(zoff - c0) < 0.15) & hit[:, m]
            if infoc.sum() < 3:
                continue
            # in-focus photon count of this molecule
            Nm = []
            for k in np.flatnonzero(infoc):
                Lk = loc[fr == k]
                dd = np.hypot(Lk[:, 1] - iso[m, 0], Lk[:, 2] - iso[m, 1])
                Nm.append(Lk[dd.argmin(), 4])
            classes.append((np.log(np.median(Nm)), h, w, a)); keep.append((m, c0))
    classes = np.array(classes)
    # pooled, aligned curves: detection and localization variance versus depth
    zb = np.round(np.arange(-1.3, 1.3001, 0.05), 3)
    det_n = np.zeros(len(zb)); det_k = np.zeros(len(zb))
    vsum = np.zeros(len(zb)); vw = np.zeros(len(zb))
    for m, c0 in keep:
        depth = zoff - c0
        idx = np.round((depth - zb[0]) / 0.05).astype(int)
        ok = (idx >= 0) & (idx < len(zb))
        np.add.at(det_n, idx[ok], 1)
        np.add.at(det_k, idx[ok], hit[ok, m])
        for s_ in np.unique(zoff):
            fr_s = np.flatnonzero(zoff == s_)
            P = pos[fr_s, m]
            P = P[~np.isnan(P[:, 0])]
            if len(P) >= 3:
                i = int(np.round((s_ - c0 - zb[0]) / 0.05))
                if 0 <= i < len(zb):
                    vsum[i] += P.var(0, ddof=1).mean() * (len(P) - 1)
                    vw[i] += len(P) - 1
    return keep, classes, det_n, det_k, vsum, vw, zb


# ---------------------------------------------------------------- depth-resolved transfer model
class DepthModel:
    def __init__(self, z, pz, var, dt, te, maxlag, zlim=1.3, nz=53, classes=None, field_um=None):
        self.field = field_um
        self.zg = np.linspace(-zlim, zlim, nz)
        self.p = np.clip(np.interp(self.zg, z, pz, left=0, right=0), 0, 1)
        if classes is not None:
            # per-molecule curves, centred (focal offset of the z-stack plane is common to all)
            c0m = np.median(classes[:, 0])
            self.pm = np.array([a / (1 + np.exp((np.abs(self.zg - (c0 - c0m)) - h) / w)) for c0, h, w, a in classes])
        else:
            self.pm = self.p[None]
        self.v = np.interp(self.zg, z, var)
        self.dt, self.te, self.maxlag = dt, te, maxlag
        self.dz = self.zg[1] - self.zg[0]

    def endpoint_weights(self, D):
        """W[n][j, i]: P(detected at frames 0..n, start z_i, end z_j) for uniform start density."""
        s2 = 2 * D * self.dt
        zg = self.zg
        if s2 < (0.2 * self.dz) ** 2:
            K = np.eye(len(zg))
        else:
            # bin-integrated Gaussian kernel (absorbing outside the grid)
            e = np.concatenate([zg - self.dz / 2, [zg[-1] + self.dz / 2]])
            cdf = 0.5 * (1 + erf((e[None, :] - zg[:, None]) / np.sqrt(2 * s2)))
            K = np.diff(cdf, axis=1).T          # K[j, i] = P(z_j | z_i)
        Ws = [0.0] * self.maxlag
        for p in self.pm:
            M = np.diag(p)                      # rows: current z, cols: start z
            for n in range(1, self.maxlag + 1):
                M = p[:, None] * (K @ M)
                Ws[n - 1] = Ws[n - 1] + M
        Ws = [w / len(self.pm) for w in Ws]
        if self.field:
            Sx = self.lateral(D)
            Ws = [w * Sx[n] ** 2 for n, w in enumerate(Ws, start=1)]
        return Ws

    def lateral(self, D):
        """Probability that a molecule uniformly placed in the analysed field stays inside it
        at each of the next n frames (one axis)."""
        L = self.field
        xg = np.linspace(0, L, 241)
        dx = xg[1] - xg[0]
        s2 = 2 * D * self.dt
        e = np.concatenate([xg - dx / 2, [xg[-1] + dx / 2]])
        cdf = 0.5 * (1 + erf((e[None, :] - xg[:, None]) / np.sqrt(2 * s2)))
        K = np.diff(cdf, axis=1).T
        v = np.ones(len(xg))
        S = [1.0]
        for n in range(self.maxlag):
            v = K @ v
            S.append(v.sum() / len(xg))
        return np.array(S)

    def lag_cdf(self, D, kappa, edges, n, W):
        """Mixture CDF increments of r^2 over bin edges for one population at lag n."""
        w = W[n - 1]
        tot = w.sum()
        var_ax = 2 * D * (n * self.dt - self.te / 3) + kappa * (self.v[:, None] + self.v[None, :])
        m = 2 * var_ax                          # mean of r^2
        wf = (w / max(tot, 1e-300)).ravel()
        mf = m.ravel()
        keep = wf > 1e-7
        mk = mf[keep, None]
        u = edges[None, :]
        ex = np.exp(-u / mk)
        if self.field:
            # field-window factor 1 - a r + b r^2 (angle-averaged (1-|dx|/L)(1-|dy|/L))
            L = self.field
            a, b = 4 / (np.pi * L), 1 / (np.pi * L ** 2)
            F0 = -ex
            F1 = -(u + mk) * ex
            Fh = -np.sqrt(u) * ex + 0.5 * np.sqrt(np.pi * mk) * erf(np.sqrt(u / mk))
            F = F0 - a * Fh + b * F1
            Finf = 0.0 - a * 0.5 * np.sqrt(np.pi * mk) + 0.0
            norm = Finf - F[:, :1]               # integral from 0 to infinity
            probs = (wf[keep, None] * np.diff(F, axis=1) / norm).sum(0)
            tail = (wf[keep] * ((Finf[:, 0] - F[:, -1]) / norm[:, 0])).sum()
        else:
            probs = (wf[keep, None] * (ex[:, :-1] - ex[:, 1:])).sum(0)
            tail = (wf[keep] * ex[:, -1]).sum()
        return tot, probs, tail


def fit_kinetics(J, model, rlink, start=None, nbins=60):
    lags = [n for n in range(1, model.maxlag + 1) if len(J[n]) > 50]
    hist = {}
    R2 = rlink ** 2
    for n in lags:
        hi = max(np.percentile(J[n], 99.9), 1e-3)
        edges = np.concatenate([[0], np.geomspace(1e-5, hi, nbins)])
        h, _ = np.histogram(J[n], edges)
        tailc = (J[n] > hi).sum()
        hist[n] = (edges, h, tailc)

    def unpack(th):
        return (1 / (1 + np.exp(-th[0])), np.exp(th[1]), np.exp(th[2]), np.exp(th[3]),
                1 / (1 + np.exp(-th[4])))

    def nll(th):
        f, Df, Ds, kap, eps = unpack(th)
        Wf = model.endpoint_weights(Df)
        Ws = model.endpoint_weights(Ds)
        tot = 0.0
        for n in lags:
            edges, h, tailc = hist[n]
            tf, pf, qf = model.lag_cdf(Df, kap, edges, n, Wf)
            ts, ps, qs = model.lag_cdf(Ds, kap, edges, n, Ws)
            a = f * tf / (f * tf + (1 - f) * ts)
            # mislinked pairs: r uniform in the linking disc -> r^2 uniform on [0, R^2]
            pm = np.diff(np.clip(edges, 0, R2)) / R2
            qm = max(0.0, 1 - min(edges[-1], R2) / R2)
            pr = (1 - eps) * (a * pf + (1 - a) * ps) + eps * pm
            qr = (1 - eps) * (a * qf + (1 - a) * qs) + eps * qm
            tot -= (h * np.log(np.maximum(pr, 1e-300))).sum() + tailc * np.log(max(qr, 1e-300))
        return tot

    th0 = start if start is not None else np.array([0.0, np.log(1.5), np.log(0.08), 0.0, -4.0])
    best = None
    for fs in (-0.8, 0.0, 0.8):
        for dsr in (0.02, 0.08):
            t0 = th0.copy(); t0[0] = fs; t0[2] = np.log(dsr * np.exp(t0[1]))
            r = optimize.minimize(nll, t0, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=1e-3))
            if best is None or r.fun < best.fun:
                best = r
    r = optimize.minimize(nll, best.x, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-7, fatol=1e-6))
    f, Df, Ds, kap, eps = unpack(r.x)
    if Ds > Df:
        f, Df, Ds = 1 - f, Ds, Df
    return dict(f_fast=f, D_fast=Df, D_slow=Ds, kappa=kap, mislink=eps, nll=r.fun)


def load(datadir):
    import glob
    movies, metas = [], []
    for f in sorted(glob.glob(os.path.join(datadir, 'movie_*.tif'))):
        m, d = read_tiff(f)
        movies.append(m); metas.append(json.loads(d))
    dark, _ = read_tiff(os.path.join(datadir, 'dark.tif'))
    gain, _ = read_tiff(os.path.join(datadir, 'gain_map.tif'))
    zs, zdesc = read_tiff(os.path.join(datadir, 'zstack.tif'))
    return movies, metas, dark, gain[0].astype(np.float64), zs, json.loads(zdesc)


THR = 7.0
RLINK = 1.2
MAXLAG = 6


def analyze(datadir):
    movies, metas, dark, gain, zs, zmeta = load(datadir)
    meta = metas[0]
    pix = meta['pixel_size_um']
    dt = meta['frame_interval_ms'] / 1e3
    te = meta['pulse_length_ms'] / 1e3
    off, rn2, hot = camera_model(dark, gain)
    z, pz, var, niso, cls = zprofile(zs, zmeta, off, gain, hot, rn2, THR, pix)
    Js = []
    for mov in movies:
        loc = process_stack(mov, off, gain, hot, rn2, THR)
        loc, tid = link(loc, pix, RLINK)
        Js.append(jumps(loc, tid, pix, MAXLAG))
    J = {n: np.concatenate([j[n] for j in Js]) for n in range(1, MAXLAG + 1)}
    model = DepthModel(z, pz, var, dt, te, MAXLAG, classes=cls,
                       field_um=(movies[0].shape[1] - 2 * HW - 1) * pix)
    res = fit_kinetics(J, model, RLINK)
    return {"D_fast_um2_per_s": float(res["D_fast"]), "D_slow_um2_per_s": float(res["D_slow"]),
            "f_fast": float(res["f_fast"])}


if __name__ == "__main__":
    import sys
    out = analyze(sys.argv[1])
    tmp = sys.argv[2] + ".part"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, sys.argv[2])
    print(json.dumps(out))
