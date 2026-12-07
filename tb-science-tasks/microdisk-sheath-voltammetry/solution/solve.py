"""Reference solution: E0', k0, alpha, D_O, D_R and bulk concentration from cyclic
voltammograms at a microdisk electrode in a thin insulating sheath (RG = 2).

Method
1. Faradaic current = analyte - blank (the background is identical, no adsorption).
2. Forward model: axisymmetric (r, z) finite-volume diffusion of O and R around a
   disk of radius a flush with the end of an insulating cylinder of radius RG*a,
   with solution also behind the sheath plane; Butler-Volmer kinetics solved fully
   implicitly through the response matrix of the electrode cells. Geometric grids
   refined at the disk edge (0.001 a) and sheath edge; verified against the exact
   long-time microdisk asymptote and a 4x finer grid (agreement 0.16 % of peak).
3. Starting values: D*C from the slow-scan plateau with the finite-sheath
   steady-state factor computed by the same simulator; C*sqrt(D) from the fast scan.
4. Global weighted least squares over all five scan rates.
"""
import os

# One thread per math library: the fit runs two worker processes, and multi-threaded
# BLAS (which sizes itself to the host's cores, not the container's CPU quota) would
# oversubscribe the CPUs badly.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from scipy.optimize import least_squares

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

F, RG_GAS, TK = 96485.33212, 8.314462618, 298.15
FRT = F / (RG_GAS * TK)


def _graded(x0, x1, h0, h1_max, ratio):
    """Nodes from x0 to x1 starting with spacing h0, growing by ratio up to h1_max."""
    xs = [x0]
    h = h0
    while xs[-1] + h < x1 - 1e-15:
        xs.append(xs[-1] + h)
        h = min(h * ratio, h1_max)
    xs.append(x1)
    return np.array(xs)


def _two_sided(x0, x1, h_end, ratio):
    """Nodes on [x0, x1] refined at both ends."""
    mid = 0.5 * (x0 + x1)
    left = _graded(x0, mid, h_end, (x1 - x0) / 6, ratio)
    right = x1 - _graded(0, x1 - mid, h_end, (x1 - x0) / 6, ratio)[::-1]
    return np.unique(np.concatenate([left, right]))


class Grid:
    def __init__(self, a, rg, L, hmin=0.004, ratio=1.15):
        """a: disk radius (m); rg: sheath ratio; L: far-field distance (m); hmin in units of a."""
        h = hmin * a
        # r: [0, a] refined toward the edge, [a, rg*a] both ends, beyond expanding
        r_disk = a - _graded(0, a, h, a / 8, ratio)[::-1]
        r_disk[0] = 0.0
        r_sh = _two_sided(a, rg * a, h, ratio) if rg > 1.0001 else np.array([a])
        r_out = rg * a + _graded(0, L, h, L / 4, ratio)
        self.r = np.unique(np.concatenate([r_disk, r_sh, r_out]))
        z_up = _graded(0, L, h, L / 4, ratio)
        z_dn = -_graded(0, L, h, L / 4, ratio)[::-1]
        self.z = np.unique(np.concatenate([z_dn, z_up]))
        self.a, self.rg = a, rg
        rc = 0.5 * (self.r[1:] + self.r[:-1])
        zc = 0.5 * (self.z[1:] + self.z[:-1])
        self.nr, self.nz = rc.size, zc.size
        RC, ZC = np.meshgrid(rc, zc, indexing="ij")
        self.active = ~((RC < rg * a) & (ZC < 0))
        self.idx = -np.ones((self.nr, self.nz), int)
        self.idx[self.active] = np.arange(self.active.sum())
        self.n = int(self.active.sum())
        self.rc, self.zc = rc, zc
        dr = np.diff(self.r)
        dz = np.diff(self.z)
        self.vol = (np.pi * (self.r[1:] ** 2 - self.r[:-1] ** 2))[:, None] * dz[None, :]
        # electrode cells: first cell above z = 0 with r_cell inside the disk
        j0 = int(np.searchsorted(self.z, 0.0))          # z[j0] == 0 -> cell j0 spans [0, z1]
        assert abs(self.z[j0]) < 1e-18
        self.j0 = j0
        self.e_i = np.where(self.r[1:] <= a * (1 + 1e-12))[0]
        self.e_cells = self.idx[self.e_i, j0]
        self.e_area = np.pi * (self.r[self.e_i + 1] ** 2 - self.r[self.e_i] ** 2)
        self.h_half = dz[j0] / 2
        self.dr, self.dz = dr, dz

    def laplacian(self, D):
        """Sparse matrix L (rows: cells) with L c = sum of diffusive flows (mol/s per mol/m^3),
        plus vector b of flows from the bulk boundary (multiply by c_bulk)."""
        rows, cols, vals = [], [], []
        diag = np.zeros(self.n)
        bnd = np.zeros(self.n)
        r, z = self.r, self.z
        for i in range(self.nr):
            for j in range(self.nz):
                k = self.idx[i, j]
                if k < 0:
                    continue
                # radial neighbour i+1
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if di:
                        face_r = r[i + 1] if di > 0 else r[i]
                        area = 2 * np.pi * face_r * self.dz[j]
                        if face_r == 0:
                            continue
                    else:
                        area = np.pi * (r[i + 1] ** 2 - r[i] ** 2)
                    if 0 <= ii < self.nr and 0 <= jj < self.nz:
                        kk = self.idx[ii, jj]
                        if kk < 0:
                            continue                           # insulator: no flux
                        dist = (abs(self.rc[ii] - self.rc[i]) if di else abs(self.zc[jj] - self.zc[j]))
                        g = D * area / dist
                        rows.append(k); cols.append(kk); vals.append(g)
                        diag[k] -= g
                    else:
                        # outer boundary (bulk), except the axis and the z = 0 plane handled elsewhere
                        if di == -1 and i == 0:
                            continue                           # axis
                        half = (self.dr[i] if di else self.dz[j]) / 2
                        g = D * area / half
                        diag[k] -= g
                        bnd[k] += g
                # z = 0 plane: disk / sheath faces bounding the first cell above the plane are
                # handled as no-flux here (the electrode flux enters through the response matrix)
        L = sp.csc_matrix((vals, (rows, cols)), shape=(self.n, self.n)) + sp.diags(diag)
        return L.tocsc(), bnd


class CVSim:
    def __init__(self, grid, D_O, D_R, unit=None):
        self.g = grid
        self.D = {"O": D_O, "R": D_R}
        self.L = {}
        self.b = {}
        L1, b1 = unit if unit is not None else grid.laplacian(1.0)
        for s in "OR":
            self.L[s], self.b[s] = self.D[s] * L1, self.D[s] * b1
        self.vol = grid.vol[grid.active].ravel() if False else grid.vol.ravel()[np.flatnonzero(grid.active.ravel())]
        # active cells in idx order
        order = np.argsort(grid.idx[grid.active])
        self.vol = grid.vol[grid.active][order]
        self.cache = {}

    def _setup(self, dt):
        if dt in self.cache:
            return self.cache[dt]
        g = self.g
        out = {}
        for s in "OR":
            A = (sp.diags(self.vol / dt) - self.L[s]).tocsc()
            lu = splu(A)
            # response of all cells to a unit molar flux (mol/m^2/s) leaving through each electrode face
            U = np.zeros((g.n, g.e_cells.size))
            U[g.e_cells, np.arange(g.e_cells.size)] = g.e_area
            Gfull = lu.solve(U)
            out[s] = (lu, Gfull, Gfull[g.e_cells, :])
        self.cache[dt] = out
        return out

    def run(self, E_steps, dt_steps, E0, k0, alpha, c_bulk):
        """E_steps: electrode potential at the end of each step; dt_steps: step lengths.
        Returns current (A) at the end of each step."""
        g = self.g
        cO = np.full(g.n, c_bulk)
        cR = np.zeros(g.n)
        h = g.h_half
        ne = g.e_cells.size
        I = np.empty(len(E_steps))
        for m, (E, dt) in enumerate(zip(E_steps, dt_steps)):
            st = self._setup(dt)
            aO = st["O"][0].solve(self.vol / dt * cO + self.b["O"] * c_bulk)
            aR = st["R"][0].solve(self.vol / dt * cR)
            eta = E - E0
            kf = k0 * np.exp(-alpha * FRT * eta)
            kb = k0 * np.exp((1 - alpha) * FRT * eta)
            # J (flux of O into the electrode) per face; face concentrations
            # cO_f = cO_cell - J h / D_O ; cR_f = cR_cell + J h / D_R ;
            # cO_cell = aO_e - GO J ; cR_cell = aR_e + GR J
            M = (np.diag(np.full(ne, 1 + kf * h / self.D["O"] + kb * h / self.D["R"]))
                 + kf * st["O"][2] + kb * st["R"][2])
            rhs = kf * aO[g.e_cells] - kb * aR[g.e_cells]
            J = np.linalg.solve(M, rhs)
            cO = aO - st["O"][1] @ J
            cR = aR + st["R"][1] @ J
            I[m] = -F * np.sum(J * g.e_area)
        return I


def triangle_cv(e_start, e_switch, v, de=0.001, sub=4):
    n = int(round(abs(e_start - e_switch) / de))
    sgn = np.sign(e_switch - e_start)
    pts = np.concatenate([e_start + sgn * de * np.arange(n + 1), e_switch - sgn * de * np.arange(1, n + 1)])
    fine = []
    for k in range(1, pts.size):
        fine.extend(pts[k - 1] + (pts[k] - pts[k - 1]) * (np.arange(1, sub + 1) / sub))
    dt = de / v / sub
    return pts, np.array(fine), np.full(len(fine), dt), sub


DATA = Path("/root/data")
OUT = Path("/root/results")
A_DISK, RG = 5.00e-6, 2.0
df = pd.read_csv(DATA / "voltammograms.csv")
EXPTS = []
for v, d in df.groupby("scan_rate_V_s"):
    an = d[d.solution == "analyte"].sort_values("point")
    bl = d[d.solution == "blank"].sort_values("point")
    EXPTS.append((float(v), an.E_V.to_numpy(), an.current_A.to_numpy() - bl.current_A.to_numpy()))
E_START, E_SWITCH = EXPTS[0][1][0], EXPTS[0][1].min()


D_MAX = 3.0e-9          # m^2/s, upper bound used only to size the simulation domain
_GRIDS = {}


def grid_for(v, ratio):
    """Grid and unit-D Laplacian, built once per (scan rate, grid ratio) and reused."""
    key = (v, ratio)
    if key not in _GRIDS:
        t_total = 2 * (E_START - E_SWITCH) / v
        g = Grid(A_DISK, RG, 7 * np.sqrt(D_MAX * t_total) + 20 * A_DISK, hmin=0.001, ratio=ratio)
        _GRIDS[key] = (g, g.laplacian(1.0))
    return _GRIDS[key]


def sim_cv(v, p, ratio=1.20, sub=1):
    E0, k0, alpha, DO, DR, C = p
    g, unit = grid_for(v, ratio)
    s = CVSim(g, DO, DR, unit)
    pts, fine, dts, sub = triangle_cv(E_START, E_SWITCH, v, sub=sub)
    I = s.run(fine, dts, E0, k0, alpha, C)
    return np.concatenate([[0.0], I[sub - 1::sub]])


def phys(th):
    E0, lk0, alpha, lDO, lDR, lC = th
    return (E0, 10 ** lk0 * 1e-2, alpha, 10 ** lDO * 1e-4, 10 ** lDR * 1e-4, 10 ** lC)


def one(args):
    (v, E, I), p, ratio = args
    return (sim_cv(v, p, ratio=ratio) - I) / np.abs(I).max()


if __name__ == "__main__":
    pool = Pool(2)

    def resid_at(ratio):
        return lambda th: np.concatenate(pool.map(one, [(e, phys(th), ratio) for e in EXPTS]))

    # starting values from the limiting regimes
    slow = EXPTS[0]
    i_lim = abs(np.median(slow[2][np.argsort(slow[1])[:40]]))     # plateau at the most negative potentials
    f_rg = abs(sim_cv(slow[0], (0.0, 1.0, 0.5, 1e-9, 1e-9, 1.0))[np.argmin(slow[1])]) / (4 * F * 1e-9 * 1.0 * A_DISK)
    DC = i_lim / (4 * F * A_DISK * f_rg)                          # m^2/s * mol/m^3
    fast = EXPTS[-1]
    ip = abs(fast[2].min())
    # irreversible planar peak with alpha ~ 0.5: ip = 0.4958 F A C sqrt(alpha F v D / RT)
    CsD = ip / (0.4958 * F * np.pi * A_DISK ** 2 * np.sqrt(0.5 * FRT * fast[0]))
    D0 = (DC / CsD) ** 2
    C0 = DC / D0
    E0g = slow[1][np.argmin(np.abs(np.abs(slow[2]) - i_lim / 2))]
    print(f"plateau {i_lim:.4g} A, sheath factor {f_rg:.4f}, start D={D0*1e4:.3g} cm2/s C={C0:.3g} mM E1/2={E0g:.3f}")
    lo, hi = [-1, -5, 0.1, -6, -6, -2], [1.5, 1, 0.9, -3.5, -3.5, 1.5]
    xs = [0.005, 0.05, 0.01, 0.01, 0.01, 0.01]
    # stage 1: coarse grid (ratio 1.30, 0.5 % of peak) from the limiting-regime estimates
    best = None
    for st in ([E0g, -1.5, 0.5, np.log10(D0 * 1e4), np.log10(D0 * 1e4), np.log10(C0)],):
        r = least_squares(resid_at(1.30), st, bounds=(lo, hi), x_scale=xs, diff_step=1e-4, xtol=1e-6, ftol=1e-6)
        print("stage 1", np.round(st, 4), "->", np.round(r.x, 5), round(r.cost, 4), flush=True)
        if best is None or r.cost < best.cost:
            best = r
    # stage 2: polish on the fitting grid (ratio 1.20, 0.25 % of peak vs a 4x finer grid)
    best = least_squares(resid_at(1.20), best.x, bounds=(lo, hi), x_scale=xs, diff_step=1e-4, xtol=1e-7, ftol=1e-8)
    print("stage 2 ->", np.round(best.x, 5), round(best.cost, 4), flush=True)
    E0, k0, alpha, DO, DR, C = phys(best.x)
    res = dict(E0_V=round(float(E0), 5), k0_cm_s=float(f"{k0 * 100:.5g}"), alpha=round(float(alpha), 4),
               D_O_cm2_s=float(f"{DO * 1e4:.5g}"), D_R_cm2_s=float(f"{DR * 1e4:.5g}"),
               conc_mM=float(f"{C:.5g}"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "microdisk_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
