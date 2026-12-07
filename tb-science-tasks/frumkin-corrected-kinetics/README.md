# frumkin-corrected-kinetics

## Difficulty

Intrinsic electron-transfer kinetics of charged complexes are measured at mercury in a series of supporting-electrolyte concentrations and corrected for the diffuse double layer (the Frumkin correction). This is classic physical-electrochemistry research: testing Marcus theory, or comparing outer-sphere rate constants across electrode materials. The agent receives 32 raw voltammograms (4 NaF concentrations × 4 scan rates, analyte and blank) recorded at a hanging mercury drop. The instruction states experimental facts:

- drop radius, PZC, compact-layer capacitance, no specific adsorption, permittivity;
- the measured uncompensated resistances;
- the start potential and the 15 s hold of each fresh drop before the scan.

It defines the reported $k^0$ and $\alpha$ as Frumkin-corrected Butler–Volmer constants. It gives no rate law, no double-layer model, no diffusion geometry and no initial condition. Six coupled effects must all be handled:

1. **Diffuse-layer correction.** $\phi_2(E)$ follows from Gouy–Chapman–Stern theory and the stated constants. It ranges from −0.13 V (0.01 M) to −0.05 V (0.5 M) at $E^{0\prime}$, so the apparent rate constant of the 2+/1+ couple changes about 150-fold across the series. It also varies along each sweep. Using $\phi_2$ at $E^{0\prime}$ only (the textbook "corrected Tafel" route) biases $\alpha$ by +0.11.
2. **Pre-electrolysis during the hold.** The start potential is only 50 mV positive of $E^{0\prime}$. During the stated 15 s hold, about 12 % of the complex at the surface is reduced and a depletion layer about 100 µm thick forms. Assuming uniform bulk at point 0, the standard initial condition, lowers $D_O$ and $D_R$ by 16–24 %.
3. **Spherical diffusion** at the 0.4 mm drop. Planar diffusion inflates $D_O$ by 19 % and makes $D_R$ unidentifiable.
4. **Ohmic drop of the total current.** The uncompensated resistance is 300 Ω at 0.01 M and acts on the faradaic plus charging current.
5. **Potential-dependent charging current.** It follows from the same double-layer model and reaches 26–31 % of the peak current at 5 V/s.
6. **Unequal diffusion coefficients.** $D_O \neq D_R$.

The data are **synthetic**, generated with known parameters. The generator (below) uses implicit finite-volume spherical diffusion on a geometric grid and simulates the 15 s hold with geometric time steps. It solves the ohmic coupling at every step by root-finding and adds Gaussian current noise (seed 20261020). It was checked against Randles–Ševčík theory plus the spherical term for a reversible couple (agreement within 0.1 %).

| true parameter | value |
|---|---|
| $E^{0\prime}$ | −0.950 V vs SCE |
| $k^0$ (Frumkin-corrected) | 2.0 × 10⁻⁴ cm/s |
| $\alpha$ | 0.42 |
| $D_O$, $D_R$ | 6.0 × 10⁻⁶, 7.5 × 10⁻⁶ cm²/s |
| apparent $k^0$ at 0.01 / 0.5 M (not graded) | 0.52 / 0.0035 cm/s |

<details><summary>Data generator (authoring source, not shipped to the agent)</summary>

```python
"""Synthetic cyclic voltammograms: one-electron reduction of a dicationic complex
at a hanging mercury drop, in four NaF concentrations, with diffuse-layer
(Frumkin) effects on the electrode kinetics.

Ground truth fixed by construction (TRUTH). Run:
    python3 generate_data.py <out_dir> [seed]

Physics
-------
O(2+) + e-  <->  R(1+)          formal potential E0 (vs SCE), one electron
* spherical diffusion to a drop of radius R0 (finite-volume, implicit Euler,
  geometric grid), unequal D_O and D_R, bulk O only;
* Butler-Volmer kinetics written for the reaction plane (OHP):
      k_f = k0 exp(-z_O f phi2) exp(-alpha f (E_eff - phi2 - E0))
      k_b = k0 exp(-z_R f phi2) exp((1 - alpha) f (E_eff - phi2 - E0))
  (concentrations at the OHP follow Boltzmann; the driving force is E - phi2);
* phi2(E) from the Gouy-Chapman-Stern model of a 1:1 electrolyte, no specific
  adsorption: sigma_M = Ci (E - E_pzc - phi2) = sqrt(8 R T eps c) sinh(f phi2 / 2);
* charging current i_c = A d sigma_M / dt, evaluated at E_eff;
* uncompensated resistance: E_eff = E_app - i Ru  (IUPAC current, anodic > 0);
* Gaussian current noise.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

F, R_GAS, T = 96485.33212, 8.314462618, 298.15
FRT = F / (R_GAS * T)
EPS = 78.36 * 8.8541878128e-12          # F/m, water at 25 C
R0 = 0.400e-3                            # m, drop radius
AREA = 4 * np.pi * R0 ** 2
C_BULK = 0.200                           # mol/m^3 (0.200 mM)
E_PZC = -0.472                           # V vs SCE, Hg | NaF
CI = 0.20                                # F/m^2 inner-layer (Stern) capacitance
Z_O, Z_R = 2, 1
ELECTROLYTES = {0.010: 300.0, 0.030: 110.0, 0.100: 35.0, 0.500: 8.0}   # M : Ru (ohm)
SCAN_RATES = (0.05, 0.2, 1.0, 5.0)       # V/s
E_START, E_SWITCH = -0.900, -1.350
T_REST = 15.0                            # s at E_START on a fresh drop before point 0
DE = 0.001                               # V, sampling interval

TRUTH = dict(E0_V=-0.950, k0_cm_s=2.0e-4, alpha=0.42, D_O_cm2_s=6.0e-6, D_R_cm2_s=7.5e-6)


def phi2_of_E(E, c_molar):
    """Diffuse-layer potential at the OHP (V), Gouy-Chapman-Stern, 1:1 electrolyte."""
    a = np.sqrt(8 * R_GAS * T * EPS * c_molar * 1e3)
    E = np.atleast_1d(np.asarray(E, float))
    out = np.empty_like(E)
    for i, e in enumerate(E):
        g = lambda p: CI * (e - E_PZC - p) - a * np.sinh(FRT * p / 2)
        x = e - E_PZC
        out[i] = brentq(g, min(0.0, x) - 1e-9, max(0.0, x) + 1e-9)
    return out


def sigma_of_E(E, c_molar):
    return CI * (E - E_PZC - phi2_of_E(E, c_molar))


def waveform(v, e_start=None):
    e_start = E_START if e_start is None else e_start
    n = int(round((e_start - E_SWITCH) / DE))
    down = e_start - DE * np.arange(n + 1)
    up = E_SWITCH + DE * np.arange(1, n + 1)
    return np.concatenate([down, up])


def simulate_cv(v, c_molar, ru, p=TRUTH, sub=8, t_rest=None, e_start=None):
    """Applied potential and total current (A) every DE. Before point 0 the fresh
    drop is held at e_start for t_rest seconds (initially uniform bulk solution)."""
    t_rest = T_REST if t_rest is None else t_rest
    e_start = E_START if e_start is None else e_start
    E_app = waveform(v, e_start)
    dt_scan = DE / v / sub
    t_total = t_rest + 2 * (e_start - E_SWITCH) / v
    k0 = p["k0_cm_s"] * 1e-2
    D = {"O": p["D_O_cm2_s"] * 1e-4, "R": p["D_R_cm2_s"] * 1e-4}
    dmax = 6 * np.sqrt(max(D.values()) * t_total)
    h = 0.02 * np.sqrt(min(D.values()) * min(dt_scan, 1e-5))
    faces = [R0]
    while faces[-1] < R0 + dmax:
        faces.append(faces[-1] + h)
        h *= 1.05
    faces = np.array(faces)
    centres = 0.5 * (faces[1:] + faces[:-1])
    vol = (faces[1:] ** 3 - faces[:-1] ** 3) / 3
    n = centres.size
    from scipy.linalg import solve_banded
    coefs = {s: D[s] * faces[1:-1] ** 2 / (centres[1:] - centres[:-1]) for s in "OR"}
    couts = {s: D[s] * faces[-1] ** 2 / (faces[-1] - centres[-1]) for s in "OR"}
    unit = np.zeros(n); unit[0] = R0 ** 2
    cache = {}

    def mats(dt):
        if dt not in cache:
            m = {}
            for s in "OR":
                ab = np.zeros((3, n)); ab[1] = vol / dt
                ab[1, :-1] += coefs[s]; ab[1, 1:] += coefs[s]
                ab[0, 1:] = -coefs[s]; ab[2, :-1] = -coefs[s]; ab[1, -1] += couts[s]
                m[s] = (ab, solve_banded((1, 1), ab, unit))
            cache[dt] = m
        return cache[dt]

    phi_tab_E = np.linspace(E_SWITCH - 0.6, e_start + 0.3, 3001)
    phi_tab = phi2_of_E(phi_tab_E, c_molar)
    sig_tab = CI * (phi_tab_E - E_PZC - phi_tab)
    phi = lambda e: np.interp(e, phi_tab_E, phi_tab)
    sig = lambda e: np.interp(e, phi_tab_E, sig_tab)
    st = dict(cO=np.full(n, C_BULK), cR=np.zeros(n), e_prev=e_start)

    def step(dt, ea):
        m = mats(dt)
        rhsO = vol / dt * st["cO"]; rhsO[-1] += couts["O"] * C_BULK
        aO = solve_banded((1, 1), m["O"][0], rhsO)
        aR = solve_banded((1, 1), m["R"][0], vol / dt * st["cR"])
        rO, rR = m["O"][1][0], m["R"][1][0]

        def parts(e):
            ph = phi(e)
            eta = e - ph - p["E0_V"]
            kf = k0 * np.exp(-Z_O * FRT * ph - p["alpha"] * FRT * eta)
            kb = k0 * np.exp(-Z_R * FRT * ph + (1 - p["alpha"]) * FRT * eta)
            J = (kf * aO[0] - kb * aR[0]) / (1 + kf * rO + kb * rR)
            return J, -F * AREA * J + AREA * (sig(e) - sig(st["e_prev"])) / dt

        e_eff = brentq(lambda e: ea - e - parts(e)[1] * ru, ea - 0.5, ea + 0.5, xtol=1e-10)
        J, itot = parts(e_eff)
        st["cO"] = aO - m["O"][1] * J
        st["cR"] = aR + m["R"][1] * J
        st["e_prev"] = e_eff
        return itot

    # rest at the start potential on a fresh drop (geometric time steps)
    t, dt, i_rest = 0.0, 1e-5, 0.0
    while t < t_rest - 1e-12:
        dt_ = min(dt, t_rest - t)
        i_rest = step(dt_, e_start)
        t += dt_
        dt *= 1.08
    out_i = np.empty(E_app.size)
    out_i[0] = i_rest                 # current flowing at the end of the rest (point 0)
    for kk in range(1, E_app.size):
        for s_ in range(sub):
            ea = E_app[kk - 1] + (E_app[kk] - E_app[kk - 1]) * (s_ + 1) / sub
            itot = step(dt_scan, ea)
        out_i[kk] = itot
    return E_app, out_i


def write(out_dir, seed=20261020):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c, ru in ELECTROLYTES.items():
        for v in SCAN_RATES:
            E, i = simulate_cv(v, c, ru)
            _, ib = simulate_cv(v, c, ru, p=dict(TRUTH, k0_cm_s=0.0))   # blank: no faradaic process
            sd_f = 2e-9 + 0.002 * np.abs(i).max()
            for kind, cur in (("analyte", i), ("blank", ib)):
                noisy = cur + rng.normal(0, sd_f if kind == "analyte" else 2e-9 + 0.002 * np.abs(ib).max(), cur.size)
                for k_, (e, x) in enumerate(zip(E, noisy)):
                    rows.append((c, v, kind, k_, e, x))
    with open(out / "voltammograms.csv", "w") as fh:
        fh.write("naf_M,scan_rate_V_s,solution,point,E_applied_V,current_A\n")
        for c, v, kind, k_, e, x in rows:
            fh.write(f"{c:g},{v:g},{kind},{k_},{e:.4f},{x:.6e}\n")


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261020)
    print(json.dumps(TRUTH))
```

</details>

## Reference solution

`solution/solve.py` fits a forward model of every recorded current; no peak-parameter shortcuts are used.

1. **Double layer.** For each electrolyte, $\phi_2(E)$ and the metal charge $\sigma_M(E)$ come from Gouy–Chapman–Stern theory: compact capacitance 20 µF/cm² in series with a 1:1 Gouy–Chapman diffuse layer, PZC −0.472 V. On the blanks, this model plus the stated $R_u$ reproduces the charging currents to the noise level.
2. **Simulation.** Each voltammogram is simulated in four parts:
   - spherical finite-volume diffusion of O and R on an expanding grid;
   - Frumkin-corrected Butler–Volmer kinetics at the OHP: Boltzmann factors $e^{-z f\phi_2}$ on O (z = 2) and R (z = 1), with driving force $E-\phi_2-E^{0\prime}$;
   - the charging current $A\,d\sigma_M/dt$;
   - the ohmic coupling $E = E_{app} - iR_u$, solved by Newton iteration at each sub-step.
   Each run starts from uniform bulk and simulates the 15 s hold at −0.900 V before point 0.
3. **Fit.** All 16 analyte voltammograms are fitted jointly by least squares, each normalised by its peak current. The five parameters are $E^{0\prime}$, $\log k^0$, $\alpha$, $\log D_O$ and $\log D_R$.

The key insight is that the double-layer correction, the ohmic drop, the charging current and the diffusion history all act on the same raw current. Only a model that carries all four through every step separates $k^0$ from $\alpha$ and $D$ from the initial state.

## Verification

`tests/test_outputs.py` reads `/root/results/kinetics.json`. Contract checks run first: the output must be a regular file (non-blocking open, no symlinks) containing a JSON object with no duplicate keys and exactly five keys. Values must be finite numbers, and $k^0$, $\alpha$ and the D values must be positive, with $\alpha < 1$. Correctness checks then compare each value with the generating parameter, which is truth by construction. The oracle is an independent implementation from the generator (Newton versus Brent root-finding, different grids and time stepping). All 17 checks must pass for reward 1. `test.sh` writes 0 first, and a CTRF report goes to `/logs/verifier/ctrf.json`.

**Tolerances.**

| quantity | tolerance | rationale |
|---|---|---|
| $E^{0\prime}$ | ±5 mV | typical reproducibility of formal potentials from CV |
| $k^0$ | ±25 % | double-layer-corrected rate constants are rarely reproducible to better than 20–30 % |
| $\alpha$ | ±0.04 | a typical uncertainty of a fitted transfer coefficient |
| $D_O$ | ±6 % | the uncertainty of D from voltammetry with known area and concentration |
| $D_R$ | ±10 % | weaker, because $D_R$ comes only from the return sweeps |

Correct-method spread over 6 independent noise realisations (seeds 1–6):

| quantity | mean error | SD | max \|error\| | tolerance |
|---|---|---|---|---|
| $E^{0\prime}$ | +0.05 mV | 0.03 mV | 0.09 mV | 5 mV |
| $k^0$ | −0.04 % | 0.07 % | 0.14 % | 25 % |
| $\alpha$ | −0.0001 | 0.0003 | 0.0005 | 0.04 |
| $D_O$ | +0.01 % | 0.01 % | 0.03 % | 6 % |
| $D_R$ | −0.33 % | 0.18 % | 0.54 % | 10 % |

All 6 realisations, and the shipped data (−0.94996 V, 1.9995 × 10⁻⁴ cm/s, 0.4201, 6.0013 × 10⁻⁶, 7.482 × 10⁻⁶ cm²/s), score reward 1. Each fit takes 3–6 min, which limited the spread to 6 seeds.

Shortcut routes on the shipped data, each fitted with the same global machinery and scored by the verifier (all reward 0):

| route | $E^{0\prime}$ | $k^0$ | $\alpha$ | $D_O$ | $D_R$ | fails on |
|---|---|---|---|---|---|---|
| uniform bulk at point 0 (hold ignored) | −0.9555 | 1.87 × 10⁻⁴ | 0.455 | 5.05 × 10⁻⁶ | 5.72 × 10⁻⁶ | $E^{0\prime}$, $D_O$, $D_R$ |
| no Frumkin correction | −0.9587 | 2.20 × 10⁻² | 0.423 | 5.96 × 10⁻⁶ | 1.28 × 10⁻⁵ | $E^{0\prime}$, $k^0$, $D_R$ |
| Frumkin with $\phi_2$ fixed at its $E^{0\prime}$ value | −0.9500 | 2.55 × 10⁻⁴ | 0.532 | 6.02 × 10⁻⁶ | 7.57 × 10⁻⁶ | $k^0$, $\alpha$ |
| driving force corrected, OHP concentrations not | −0.8335 | 2.52 × 10⁻² | 0.178 | 6.81 × 10⁻⁶ | 1.92 × 10⁻⁶ | all |
| planar diffusion | −0.9775 | 2.97 × 10⁻⁴ | 0.445 | 7.12 × 10⁻⁶ | 1.0 × 10⁻⁴ (bound) | $E^{0\prime}$, $k^0$, $D_O$, $D_R$ |

**Runs performed.**

- Oracle → reward 1; nop → reward 0. The uniform-bulk answer → reward 0.
- The oracle was also run with networking disabled (`unshare -n`, DNS confirmed failing) on Python 3.12 with numpy 1.26.4, scipy 1.13.1 and pandas 2.2.2. It takes about 3–6 min on 2 CPUs.
- The verifier was run with pytest 8.4.1 and pytest-json-ctrf 0.3.5.
- Docker was unavailable in the authoring workspace, so the Harbor `-a oracle` / `-a nop` runs and the roster runs must be repeated before submission.

**Data checksum (sha256).**
`voltammograms.csv` 80c09f22975428270e5f9d91cc207468f3affd8bca3df728cbdcdfc4a3af2c56
