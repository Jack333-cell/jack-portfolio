"""Structurally independent analysis used to check that the tolerances are fair.

Differences from the reference solution:
- method of lines on a radial grid refined near the meniscus, integrated with a
  stiff BDF solver; the reaction is fully coupled to transport (no splitting);
- the run is described by the standard omega^2 t time transform (constant omega^2,
  effective time = omega^2 t / omega^2), applied to transport and kinetics alike;
- fringe jumps are found from a median-filtered first difference, glitched scans
  from robust per-scan residual scatter after a first fit;
- time-invariant and radial-invariant offsets are estimated explicitly by
  alternating least squares instead of double-centring;
- hydrodynamic non-ideality s(c) = s0 / (1 + ks c_total) enters through the face
  fluxes in the right-hand side (the Jacobian passed to BDF uses the lagged s).
Usage: python3 independent_solver.py <data_dir> <out_json>
"""
import glob
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.sparse import diags, bmat, csr_matrix  # noqa: E402

M1, VBAR, RHO, ETA, T = 28350.0, 0.7315, 1.01640, 0.011980, 293.15
RHO_W, ETA_W = 0.998234, 0.010020
RG = 8.314462618e7
FPM = 3.31
BOTS = (7.2010, 7.1985, 7.2030)
RPM = 50000.0
W2 = (RPM * 2 * np.pi / 60) ** 2
NREAC = 4


def read(dd, c):
    fs = sorted(glob.glob(os.path.join(dd, f"{c}*.IP")))
    w2t, Y = [], []
    for f in fs:
        L = open(f).read().split("\n")
        w2t.append(float(L[1].split()[5]))
        a = np.array([[float(v) for v in l.split()] for l in L[2:] if l.strip()])
        r = a[:, 0]
        Y.append(a[:, 1])
    return np.array(w2t), r, np.array(Y)


def dejump(Y):
    d = np.diff(Y, axis=1)
    base = median_filter(d, size=(1, 9))
    step = d - base
    k = np.round(step)
    k[np.abs(step) < 0.6] = 0
    out = Y.copy()
    out[:, 1:] -= np.cumsum(k, axis=1)
    return out


def grid(m, bot, N=320):
    # quadratic stretching: finer near the meniscus where the boundaries start
    u = np.linspace(0, 1, N + 1)
    rf = m + (bot - m) * (0.35 * u + 0.65 * u ** 2)
    rc = 0.5 * (rf[1:] + rf[:-1])
    return rf, rc


def transport(rf, rc, s, D):
    """Sparse operator for dc/dt of one species (finite volume, central faces)."""
    vol = 0.5 * (rf[1:] ** 2 - rf[:-1] ** 2)
    rfi = rf[1:-1]
    h = rc[1:] - rc[:-1]
    w = (rfi - rc[:-1]) / h            # interpolation weight to face
    lo = rfi * (D / h + s * W2 * rfi * (1 - w))     # coefficient of c_j in -J (flux to the right)
    hi = rfi * (D / h - s * W2 * rfi * w)
    N = rc.size
    main = np.zeros(N)
    main[:-1] -= lo / vol[:-1]
    main[1:] -= hi / vol[1:]
    up = hi / vol[:-1]
    dn = lo / vol[1:]
    return diags([dn, main, up], [-1, 0, 1], format="csr")


def simulate(m, W, n, Kd, koff, sp, extra, teff, ks=0.0, c0=None, wts=None, bot=7.20):
    """sp: (s1, D1, sn, Dn); extra: list of (s, D); c0: their initial concentrations
    (default 1); wts: their mg/ml per unit concentration in c_total (0 = no effect, and
    their own s is then concentration-independent)."""
    rf, rc = grid(m, bot)
    N = rc.size
    s1, D1, sn, Dn = sp
    c0 = [1.0] * len(extra) if c0 is None else c0
    wts = [0.0] * len(extra) if wts is None else wts
    SD = [(s1, D1), (sn, Dn)] + list(extra)
    nsp = len(SD)
    kon = koff / Kd ** (n - 1)
    vol = 0.5 * (rf[1:] ** 2 - rf[:-1] ** 2)
    rfi = rf[1:-1]
    hh = rc[1:] - rc[:-1]
    ww = (rfi - rc[:-1]) / hh
    wv = np.array([M1, n * M1] + list(wts))
    nonid = [True, True] + [w > 0 for w in wts]

    def gface(y):
        if ks <= 0.0:
            return np.ones(N - 1)
        ct = (y.reshape(nsp, N) * wv[:, None]).sum(0)
        return 1.0 / (1.0 + ks * ((1 - ww) * ct[:-1] + ww * ct[1:]))

    def Lblock(g):
        Ls = [transport(rf, rc, sq * (g if nonid[i] else 1.0), Dq) for i, (sq, Dq) in enumerate(SD)]
        return bmat([[Ls[i] if i == j else None for j in range(nsp)] for i in range(nsp)], format="csr")
    # equilibrium start
    A = min(W, Kd)
    for _ in range(100):
        A -= (A + n * A ** n / Kd ** (n - 1) - W) / (1 + n * n * A ** (n - 1) / Kd ** (n - 1))
    B = A ** n / Kd ** (n - 1)
    y0 = np.concatenate([np.full(N, A), np.full(N, B)] + [np.full(N, q) for q in c0])
    Lblk = Lblock(np.ones(N - 1))

    def f(t, y):
        g = gface(y)
        dy = np.empty_like(y)
        for i, (sq, Dq) in enumerate(SD):
            c = y[i * N:(i + 1) * N]
            sf = sq * (g if nonid[i] else 1.0)
            F = rfi * (Dq / hh) * (c[:-1] - c[1:]) + rfi ** 2 * W2 * sf * ((1 - ww) * c[:-1] + ww * c[1:])
            d = np.zeros(N)
            d[:-1] -= F / vol[:-1]
            d[1:] += F / vol[1:]
            dy[i * N:(i + 1) * N] = d
        a, b = y[:N], y[N:2 * N]
        rate = kon * np.maximum(a, 0) ** n - koff * b
        dy[:N] -= n * rate
        dy[N:2 * N] += rate
        return dy

    def jac(t, y):
        a = np.maximum(y[:N], 0)
        da = kon * n * a ** (n - 1)
        Lj = Lblock(gface(y))
        Jr = bmat([[diags(-n * da), diags(np.full(N, n * koff))], [diags(da), diags(np.full(N, -koff))]])
        Z = [[None] * nsp for _ in range(nsp)]
        Z[0][0], Z[0][1], Z[1][0], Z[1][1] = Jr.blocks if hasattr(Jr, "blocks") else (diags(-n * da), diags(np.full(N, n * koff)), diags(da), diags(np.full(N, -koff)))
        for i in range(nsp):
            for j in range(nsp):
                if Z[i][j] is None:
                    Z[i][j] = csr_matrix((N, N))
        return (Lj + bmat(Z, format="csr")).tocsc()

    sol = solve_ivp(f, (0, teff[-1]), y0, method="BDF", t_eval=teff, jac=jac, rtol=1e-6, atol=1e-12 * max(W, 1e-6))
    Yt = sol.y.T
    return rc, Yt[:, :N] + n * Yt[:, N:2 * N], [Yt[:, (2 + q) * N:(3 + q) * N] for q in range(len(extra))]


def remove_offsets(E, iters=60):
    """Alternating least squares for E ~ ti(r) + ri(t); returns residual."""
    ti = np.zeros(E.shape[1])
    ri = np.zeros(E.shape[0])
    for _ in range(iters):
        ri = (E - ti).mean(1)
        ti = (E - ri[:, None]).mean(0)
    return E - ri[:, None] - ti[None, :]


class Problem:
    def __init__(self, dd, every=3, rstep=3):
        self.cells = []
        for c in "123":
            w2t, r, Y = read(dd, c)
            sel = (r > 6.08) & (r < 7.09)
            Y = dejump(Y[:, sel])
            # glitch screen: robust scatter of second differences in 40-pixel blocks
            d2 = np.abs(np.diff(Y, 2, axis=1))
            nb = d2.shape[1] // 40
            blk = np.median(d2[:, :nb * 40].reshape(len(Y), nb, 40), axis=2).max(1)
            keep = blk < 2.5 * np.median(blk)
            idx = np.where(keep)[0][::every]
            self.cells.append(dict(teff=w2t[idx] / W2, r=r[sel][::rstep], Y=Y[idx][:, ::rstep]))

    def resid(self, th):
        s1, sn = th[0] * 1e-13, th[1] * 1e-13
        buoy = 1 - VBAR * RHO
        D1 = s1 * RG * T / (M1 * buoy)
        Dn = sn * RG * T / (NREAC * M1 * buoy)
        Kd, koff = 10 ** th[2] * 1e-6, 10 ** th[3]
        extra = [(th[4] * 1e-13, 10 ** th[5] * 1e-7), (th[6] * 1e-13, 10 ** th[7] * 1e-6),
                 (th[16] * 1e-13, 10 ** th[17] * 1e-7)]          # aggregate, two buffer components
        fa, ks = th[14], th[15]
        out = []
        self.amps = []
        for c, cell in enumerate(self.cells):
            W, m = th[8 + c] * 1e-6, th[11 + c]
            cagg = W * M1 * fa / (1 - fa)                    # aggregate mg/ml
            rc, cr, cx = simulate(m, W, NREAC, Kd, koff, (s1, D1, sn, Dn), extra, cell["teff"],
                                  ks=ks, c0=[cagg, 1.0, 1.0], wts=[1.0, 0.0, 0.0], bot=BOTS[c])
            Mr = (np.array([np.interp(cell["r"], rc, x) for x in cr]) * M1
                  + np.array([np.interp(cell["r"], rc, x) for x in cx[0]])) * FPM
            Bx = [np.array([np.interp(cell["r"], rc, x) for x in cx[q]]) for q in (1, 2)]
            E = remove_offsets(cell["Y"] - Mr).ravel()
            P = np.array([remove_offsets(b).ravel() for b in Bx]).T
            a, *_ = np.linalg.lstsq(P, E, rcond=None)
            self.amps.append(a)
            out.append(E - P @ a)
        return np.concatenate(out)


def main(dd, outp):
    pr = Problem(dd)
    x0 = np.array([2.3, 4.8, np.log10(8.0), -2.0, 9.0, np.log10(2.5), 0.2, np.log10(5.0), 4, 12, 34, 6.02, 6.04, 6.03,
                   0.03, 0.005, 1.2, np.log10(4.0)])
    lb = [1, 2, -1, -5, 4.5, -0.5, 0, -0.5, 0.5, 0.5, 0.5, 5.98, 5.98, 5.98, 0.0, 0.0, 0.3, -0.5]
    ub = [4, 9, 3, 1, 40, 1, 1.5, 1.5, 80, 80, 80, 6.08, 6.08, 6.08, 0.3, 0.05, 4.0, 1.5]
    r = least_squares(pr.resid, x0, bounds=(lb, ub), x_scale="jac", diff_step=1e-4, max_nfev=60)
    th = r.x
    pr.resid(th)
    f = (ETA / ETA_W) * (1 - VBAR * RHO_W) / (1 - VBAR * RHO)
    load = th[8:11] * 1e-6 * M1 / (1 - th[14])
    out = {"stoichiometry": NREAC, "s20w_monomer": th[0] * f, "s20w_oligomer": th[1] * f, "Kd_uM": 10 ** th[2],
           "koff_per_s": 10 ** th[3],
           "nonparticipating": {"present": True, "s20w": th[4] * f, "weight_fraction": float(th[14])},
           "loading_mg_per_ml": {c: float(v) for c, v in zip("123", load)},
           "meniscus_cm": {c: float(v) for c, v in zip("123", th[11:14])}}
    json.dump(out, open(outp, "w"), indent=2)
    print(json.dumps(out, indent=2), "ks", th[15], "s_buf2", th[16], "chi2", float((r.fun ** 2).sum()), "nfev", r.nfev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
