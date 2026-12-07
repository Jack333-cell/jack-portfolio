# microdisk-sheath-voltammetry

## Difficulty

Microdisk voltammetry over several decades of scan rate is the standard way electrochemists obtain diffusion coefficients, unknown concentrations and electron-transfer kinetics from one sample. Physical electrochemists and sensor developers do it routinely, and it is a known source of error. The agent receives 10 raw voltammograms (5 scan rates from 0.02 to 200 V/s, analyte and blank) at a 5 µm Pt disk. The instruction gives the electrode geometry as measured: the glass sheath is a cylinder only twice the disk radius, with solution all around the tip. It gives no transport model and no geometry factor. The analyte concentration is unknown (partial decomposition).

1. **Two-dimensional diffusion.** The response moves from a steady-state sigmoid (0.02 V/s, diffusion layer ≈ 8 disk radii) to planar-like peaks with edge enhancement (200 V/s). No 1D model is valid across this range. The 1D hemisphere of equivalent radius $2a/\pi$, a common quick model, has the right steady state but a transient current that is 19 % low at short times.
2. **Thin insulating sheath.** With RG = 2, molecules also reach the disk from behind the plane of the tip. That raises the steady-state current by 11.7 % over the infinite insulating plane assumed by every textbook microdisk formula ($i_{ss} = 4nFDCa$, Shoup–Szabo, Aoki), so $D\cdot C$ from the plateau is biased by the same amount. The steady-state factor for this geometry is 1.117. Only a simulation of the stated geometry, with solution behind the sheath, gets it right.
3. **Unknown concentration.** $D_O$ and $C$ are separated only by combining the plateau ($\propto D C$) with the transient regime ($\propto C\sqrt D$). Any geometric error therefore splits unevenly between $D_O$ and $C$, which are each graded at ±1 %.
4. **Quasi-reversible kinetics.** The kinetic parameter $k^0 a/D \approx 0.8$ makes even the steady-state wave kinetically shifted. At 200 V/s it is nearly irreversible, so $k^0$, $\alpha$, $E^{0\prime}$ and $D_R$ need a joint fit.
5. **Charging current.** It reaches 65 % of the faradaic peak at 200 V/s and is removed with the blanks.

The data are **synthetic**, generated with known parameters. The generator (below) uses axisymmetric finite volumes with edge cells of 0.001 a and a growth ratio of 1.06. It solves the kinetics fully implicitly through the electrode-cell response matrix. It agrees with the exact long-time microdisk asymptote to 0.06 %. Charging current $C_{dl}A\,dE/dt$ and Gaussian noise (seed 20261020) are added.

| true parameter | value |
|---|---|
| $E^{0\prime}$ | +0.200 V vs Ag/AgCl |
| $k^0$, $\alpha$ | 0.020 cm/s, 0.45 |
| $D_O$, $D_R$ | 1.20 × 10⁻⁵, 0.95 × 10⁻⁵ cm²/s |
| concentration of O | 0.820 mM (nominal 1.00) |
| disk radius, RG | 5.00 µm, 2.0 |

<details><summary>Data generator (authoring source, not shipped to the agent): disk2d.py and generate_data.py</summary>

```python
"""Axisymmetric finite-volume simulation of cyclic voltammetry at a microdisk
electrode with a finite insulating sheath (RG), Butler-Volmer kinetics.

Geometry (cylindrical r, z): disk 0 <= r <= a at z = 0; insulating sheath
a < r <= RG*a at z = 0; the insulator body occupies {r <= RG*a, z < 0}. Solution
fills z > 0 and {r > RG*a, z <= 0}. Far boundaries held at bulk concentration.

Implicit Euler in time; electrode fluxes are solved exactly each step through the
response (Green's) matrix of the surface cells, so the kinetics are fully implicit.
Reaction O + e- <-> R, bulk O only; IUPAC current (cathodic negative).
"""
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
    def __init__(self, grid, D_O, D_R):
        self.g = grid
        self.D = {"O": D_O, "R": D_R}
        self.L = {}
        self.b = {}
        for s in "OR":
            self.L[s], self.b[s] = grid.laplacian(self.D[s])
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
```

```python
"""Synthetic cyclic voltammograms at a Pt microdisk in a thin glass sheath.

Ground truth fixed by construction (TRUTH). Run:
    python3 generate_data.py <out_dir> [seed]

O + e- <-> R, Butler-Volmer kinetics, bulk O only (concentration C, unknown to
the agent), unequal D_O and D_R. Mass transport: axisymmetric diffusion to a disk
of radius a flush with the end of a coaxial insulating cylinder of radius RG*a
(solution also behind the sheath plane). Fine finite-volume grid (disk2d.py;
growth ratio 1.06, edge cells 0.001 a), implicit Euler with 4 sub-steps per mV.
Double-layer charging current Cdl*A*dE/dt (identical in the blank) and Gaussian
noise are added. Ohmic drop is negligible (nA currents).
"""
import json
import sys
from pathlib import Path

import numpy as np

from disk2d import F, CVSim, Grid, triangle_cv

A_DISK = 5.00e-6          # m
RG = 2.0                  # sheath outer radius / disk radius
CDL = 0.30                # F/m^2 (30 uF/cm^2)
SCAN_RATES = (0.02, 0.2, 2.0, 20.0, 200.0)
E_START, E_SWITCH = 0.50, -0.30      # V vs Ag/AgCl
TRUTH = dict(E0_V=0.200, k0_cm_s=0.020, alpha=0.45, D_O_cm2_s=1.20e-5, D_R_cm2_s=0.95e-5, conc_mM=0.820)


def simulate(v, p=TRUTH, hmin=0.001, ratio=1.06, sub=4):
    DO, DR = p["D_O_cm2_s"] * 1e-4, p["D_R_cm2_s"] * 1e-4
    t_total = 2 * (E_START - E_SWITCH) / v
    L = 7 * np.sqrt(max(DO, DR) * t_total) + 20 * A_DISK
    g = Grid(A_DISK, RG, L, hmin=hmin, ratio=ratio)
    sim = CVSim(g, DO, DR)
    pts, fine, dts, sub = triangle_cv(E_START, E_SWITCH, v, sub=sub)
    I = sim.run(fine, dts, p["E0_V"], p["k0_cm_s"] * 1e-2, p["alpha"], p["conc_mM"])
    i_pts = np.concatenate([[0.0], I[sub - 1::sub]])
    return pts, i_pts, g.n


def charging(pts, v):
    sign = np.where(np.arange(pts.size) <= (pts.size - 1) // 2, -1.0, 1.0)  # cathodic sweep first
    sign[0] = -1.0
    return CDL * np.pi * A_DISK ** 2 * v * sign


def write(out_dir, seed=20261020):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in SCAN_RATES:
        pts, i_f, n = simulate(v)
        ic = charging(pts, v)
        sd = 5e-12 + 0.002 * np.abs(i_f).max()
        for kind, cur in (("analyte", i_f + ic), ("blank", ic)):
            noisy = cur + rng.normal(0, sd, cur.size)
            rows += [(v, kind, k, e, x) for k, (e, x) in enumerate(zip(pts, noisy))]
        print(f"v={v}: cells={n}, min i={i_f.min():.4g} A", flush=True)
    with open(out / "voltammograms.csv", "w") as fh:
        fh.write("scan_rate_V_s,solution,point,E_V,current_A\n")
        for v, kind, k, e, x in rows:
            fh.write(f"{v:g},{kind},{k},{e:.4f},{x:.6e}\n")


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261020)
    print(json.dumps(TRUTH))
```

</details>

## Reference solution

`solution/solve.py`:

1. **Faradaic current.** Each blank is subtracted point by point from its analyte voltammogram.
2. **Forward model.** Axisymmetric finite-volume diffusion of O and R around the stated geometry:
   - a disk of radius $a$ flush with the end of a coaxial insulating cylinder of radius $2a$;
   - solution in $z>0$ and behind the tip plane outside the cylinder;
   - geometric grids refined at the disk edge (0.001 $a$) and the sheath corner;
   - Butler–Volmer kinetics solved fully implicitly. The surface-cell response matrices reduce each step to one sparse back-substitution per species plus a small dense solve.
   The fitting grid (growth ratio 1.20, one substep per mV) agrees with the generator's finer grid (ratio 1.06, four substeps) to 0.25 % of peak current.
3. **Starting values.**
   - D·C comes from the slow-scan plateau, divided by the finite-sheath steady-state factor the same simulator computes (1.117).
   - C·√D comes from the 200 V/s peak.
   - E⁰′ comes from the slow-scan half-wave potential.
4. **Fit.** Global least squares over all five scan rates, each normalised by its peak current, for $E^{0\prime}$, $\log k^0$, $\alpha$, $\log D_O$, $\log D_R$ and $\log C$. It runs in two stages: a fast pre-fit on a coarser grid (ratio 1.30), then a polish on the fitting grid.

The key insight is that the plateau measures $D C$ only through a geometry factor. Because the sheath is thin, that factor is 1.117, not the textbook 1, and any error in it splits unevenly between $D$ and $C$ once the transient data fix $C\sqrt D$.

## Verification

`tests/test_outputs.py` reads `/root/results/microdisk_results.json`. Contract checks run first: the output must be a regular file (non-blocking open, no symlinks) containing a JSON object with no duplicate keys and exactly six keys. Values must be finite numbers, all positive except $E^{0\prime}$, with $\alpha < 1$. Correctness checks then compare each value with the generating parameter, which is truth by construction. All 20 checks must pass for reward 1. `test.sh` writes 0 first, and a CTRF report goes to `/logs/verifier/ctrf.json`.

**Tolerances.** Each tolerance is the reference method's |bias| + 5σ over independent noise realisations, plus an allowance for the discretisation error of any converged 2D simulation (≤ 0.5 % of current; the fitting grid differs from a 4× finer grid by 0.25 %). They are not tuned to the oracle: the independent implementation below passes every one with at least a 3× margin.

| quantity | tolerance | reference worst error (seeds 1–20) | independent implementation |
|---|---|---|---|
| $E^{0\prime}$ | ±1 mV | 0.15 mV | +0.06 mV |
| $k^0$ | ±2 % | 0.18 % | −0.36 % |
| $\alpha$ | ±0.005 | 0.0002 | −0.0004 |
| $D_O$ | ±1 % | 0.28 % | +0.09 % |
| $D_R$ | ±2 % | 0.46 % | −0.02 % |
| concentration | ±1 % | 0.21 % | +0.31 % |

**Calibration** (reference solution on noise seeds 1–20 of the generator; the same noise-free fine-grid currents with fresh Gaussian noise):

| quantity | bias | σ | |bias| + 5σ |
|---|---|---|---|
| $E^{0\prime}$ | −0.04 mV | 0.05 mV | 0.29 mV |
| $k^0$ | +0.04 % | 0.09 % | 0.51 % |
| $\alpha$ | 0.0000 | 0.0001 | 0.0007 |
| $D_O$ | +0.17 % | 0.06 % | 0.47 % |
| $D_R$ | +0.24 % | 0.12 % | 0.82 % |
| concentration | +0.11 % | 0.05 % | 0.38 % |

All 20 seeds and the shipped data score reward 1. On the shipped data the reference gives $E^{0\prime}$ 0.20006 V, $k^0$ 0.01999 cm/s, $\alpha$ 0.4497, $D_O$ 1.2030 × 10⁻⁵, $D_R$ 0.9510 × 10⁻⁵ cm²/s and C 0.8205 mM. The oracle takes about 6.5 min on 2 CPUs (6 min 23 s measured offline). It pins the math libraries to one thread per process: multi-threaded BLAS sizes itself to the host's cores rather than the container's CPU quota, and oversubscription made an earlier version take hours in Harbor.

**Structurally independent correct implementation.** A second, separately written analysis was run on the shipped data and scored by the real verifier (`tests/test_outputs.py`). It shares no code with `solution/solve.py` or the generator, and differs from both in structure:
- dimensionless formulation ($\tau = D_O t/a^2$, lengths in units of $a$);
- a linearly graded grid built from the distance to the disk edge and the sheath corner ($h = h_0 + g\,d$), not geometric growth;
- per-substep electrode flux unknowns with the kinetic resistance folded into the boundary term, one substep per mV in the fit;
- unweighted residuals in nA rather than peak-normalised;
- an optimiser started far from the truth ($D = 2\times10^{-5}$ cm²/s, $C$ = 0.5 mM).

Its raw fit (no post-hoc corrections) scores reward 1 (20/20 checks):

| | $E^{0\prime}$ (V) | $k^0$ (cm/s) | $\alpha$ | $D_O$ (cm²/s) | $D_R$ (cm²/s) | C (mM) |
|---|---|---|---|---|---|---|
| independent fit | 0.20006 | 0.01993 | 0.4496 | 1.2011 × 10⁻⁵ | 0.9498 × 10⁻⁵ | 0.8225 |
| error | +0.06 mV | −0.36 % | −0.0004 | +0.09 % | −0.02 % | +0.31 % |

Two independent correct implementations therefore land within 0.5 % of the truth on every graded quantity, at least 3× inside every tolerance. The two shortcut fits below miss by 2–32 %. The calibrated bounds separate a correct, converged treatment of the stated geometry from an incorrect or under-resolved one; they are not tuned to either correct implementation.

Shortcut routes on the shipped data, fitted with the same global machinery and scored by the verifier (all reward 0):

| route | $E^{0\prime}$ | $k^0$ | $\alpha$ | $D_O$ | $D_R$ | C (mM) | fails on |
|---|---|---|---|---|---|---|---|
| 2D disk in an infinite insulating plane (RG → ∞) | 0.2022 | 0.0236 | 0.449 | 1.584 × 10⁻⁵ (+32 %) | 1.137 × 10⁻⁵ (+20 %) | 0.676 (−18 %) | $D_O$, $D_R$, C |
| 1D hemisphere of radius $2a/\pi$ | 0.2021 | 0.0230 | 0.433 | 1.254 × 10⁻⁵ (+4.5 %) | 0.845 × 10⁻⁵ (−11 %) | 0.838 (+2.2 %) | $D_O$, $D_R$ |

The infinite-plane fit is a complete, correct 2D analysis for the textbook geometry. It fails only because the stated sheath is thin.

**Runs performed.**

- Oracle → reward 1; nop → reward 0.
- The oracle was also run with networking disabled (`unshare -n`, DNS confirmed failing) on Python 3.12 with numpy 1.26.4, scipy 1.13.1 and pandas 2.2.2.
- The verifier was run with pytest 8.4.1 and pytest-json-ctrf 0.3.5.
- Docker was unavailable in the authoring workspace, so the Harbor `-a oracle` / `-a nop` runs and the roster runs must be repeated before submission.

**Data checksum (sha256).**
`voltammograms.csv` d88d3b2c4e059ce67ecc0ee1ee1b9604270f672402e6f31e84553d6e49ab66b5
