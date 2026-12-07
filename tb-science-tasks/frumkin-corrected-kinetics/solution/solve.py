"""Reference solution: double-layer-corrected electrode kinetics from cyclic voltammetry
at a hanging mercury drop in four NaF concentrations.

Forward model of every recorded current (no peak-parameter shortcuts):
* spherical diffusion (finite volume, implicit Euler, expanding grid) with D_O, D_R;
* Frumkin-corrected Butler-Volmer kinetics at the OHP, phi2(E) from Gouy-Chapman-
  Stern (1:1 electrolyte, inner-layer capacitance Ci, E_pzc);
* charging current A d(sigma_M)/dt from the same double-layer model;
* uncompensated resistance coupling E_eff = E_app - i Ru, solved every step;
* the 15 s hold of each fresh drop at the start potential (-0.900 V, only 50 mV
  positive of E0') is simulated from a uniform bulk solution, so every scan starts
  from the partly pre-electrolysed diffusion layer that the hold produces.
All 16 analyte voltammograms are fitted jointly for E0, k0, alpha, D_O, D_R.
The blank voltammograms are used only as a check of the double-layer model.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.optimize import brentq, least_squares

DATA = Path("/root/data")
OUT = Path("/root/results")
F, RG, TK = 96485.33212, 8.314462618, 298.15
FRT = F / (RG * TK)
EPS = 78.36 * 8.8541878128e-12
R0 = 0.400e-3
AREA = 4 * np.pi * R0 ** 2
CB = 0.200                  # mol/m^3
E_PZC, CI = -0.472, 0.20
Z_O, Z_R = 2, 1
RU = {0.01: 300.0, 0.03: 110.0, 0.1: 35.0, 0.5: 8.0}


def dl_tables(c):
    a = np.sqrt(8 * RG * TK * EPS * c * 1e3)
    Eg = np.linspace(-2.2, 0.0, 4401)
    ph = np.array([brentq(lambda p: CI * (e - E_PZC - p) - a * np.sinh(FRT * p / 2),
                          min(0, e - E_PZC) - 1e-9, max(0, e - E_PZC) + 1e-9) for e in Eg])
    return Eg, ph, CI * (Eg - E_PZC - ph)


DL = {c: dl_tables(c) for c in RU}

df = pd.read_csv(DATA / "voltammograms.csv")
EXPTS = []
for (c, v), d in df[df.solution == "analyte"].groupby(["naf_M", "scan_rate_V_s"]):
    d = d.sort_values("point")
    EXPTS.append((float(c), float(v), d.E_applied_V.to_numpy(), d.current_A.to_numpy()))


T_REST = 15.0          # s, fresh drop held at the start potential before point 0


def simulate(E_app, v, c, p, sub=4, faradaic=True, t_rest=T_REST):
    E0, k0, alpha, DO, DR = p
    Eg, ph_t, sg_t = DL[c]
    dt = abs(E_app[1] - E_app[0]) / v / sub
    ttot = t_rest + (E_app.size - 1) * abs(E_app[1] - E_app[0]) / v
    D = {"O": DO, "R": DR}
    faces = [R0]; h = 0.05 * np.sqrt(min(DO, DR) * min(dt, 1e-5))
    while faces[-1] < R0 + 6.5 * np.sqrt(max(DO, DR) * ttot):
        faces.append(faces[-1] + h); h *= 1.08
    faces = np.array(faces); cen = 0.5 * (faces[1:] + faces[:-1])
    vol = (faces[1:] ** 3 - faces[:-1] ** 3) / 3; n = cen.size
    coefs = {s: D[s] * faces[1:-1] ** 2 / np.diff(cen) for s in "OR"}
    cout = {s: D[s] * faces[-1] ** 2 / (faces[-1] - cen[-1]) for s in "OR"}
    e0 = np.zeros(n); e0[0] = R0 ** 2
    cache = {}

    def get(dt_):
        if dt_ not in cache:
            mm, rr = {}, {}
            for s in "OR":
                ab = np.zeros((3, n)); ab[1] = vol / dt_
                ab[1, :-1] += coefs[s]; ab[1, 1:] += coefs[s]; ab[0, 1:] = -coefs[s]; ab[2, :-1] = -coefs[s]
                ab[1, -1] += cout[s]
                mm[s] = ab; rr[s] = solve_banded((1, 1), ab, e0)
            cache[dt_] = (mm, rr)
        return cache[dt_]

    cO = np.full(n, CB); cR = np.zeros(n)
    ru = RU[c]
    eprev = E_app[0]
    sprev = np.interp(eprev, Eg, sg_t)
    out = np.zeros(E_app.size)
    # rest period at the start potential, then the scan
    sched = []
    t_, h_ = 0.0, 1e-5
    while t_ < t_rest - 1e-12:
        d_ = min(h_, t_rest - t_); sched.append((0, d_, E_app[0])); t_ += d_; h_ *= 1.1
    for kk in range(1, E_app.size):
        for s_ in range(sub):
            sched.append((kk, dt, E_app[kk - 1] + (E_app[kk] - E_app[kk - 1]) * (s_ + 1) / sub))
    i = 0.0
    for kk, dt, ea in sched:
            mats, resp = get(dt)
            aO = solve_banded((1, 1), mats["O"], vol / dt * cO + np.r_[np.zeros(n - 1), cout["O"] * CB])
            aR = solve_banded((1, 1), mats["R"], vol / dt * cR)

            def g(e):
                ph = np.interp(e, Eg, ph_t)
                if faradaic:
                    eta = e - ph - E0
                    kf = k0 * np.exp(-Z_O * FRT * ph - alpha * FRT * eta)
                    kb = k0 * np.exp(-Z_R * FRT * ph + (1 - alpha) * FRT * eta)
                    J = (kf * aO[0] - kb * aR[0]) / (1 + kf * resp["O"][0] + kb * resp["R"][0])
                else:
                    J = 0.0
                i = -F * AREA * J + AREA * (np.interp(e, Eg, sg_t) - sprev) / dt
                return ea - e - i * ru, J, i

            # Newton with numerical derivative, bracketed fallback
            e = eprev
            for _ in range(30):
                r0_, _, _ = g(e)
                d = (g(e + 1e-6)[0] - r0_) / 1e-6
                step = -r0_ / d
                e += np.clip(step, -0.05, 0.05)
                if abs(step) < 1e-9:
                    break
            _, J, i = g(e)
            cO = aO - resp["O"] * J
            cR = aR + resp["R"] * J
            eprev = e
            sprev = np.interp(e, Eg, sg_t)
            out[kk] = i
    return out


def one(args):
    (c, v, E, I), p = args
    m = simulate(E, v, c, p)
    return (m - I) / np.abs(I).max()


def to_phys(th):
    E0, lk0, alpha, lDO, lDR = th
    return (E0, 10 ** lk0 * 1e-2, alpha, 10 ** lDO * 1e-4, 10 ** lDR * 1e-4)


POOL = Pool(2)


def resid(th):
    p = to_phys(th)
    return np.concatenate(POOL.map(one, [(e, p) for e in EXPTS]))


if __name__ == "__main__":
    # blank check of the double-layer + Ru model
    bl = []
    for (c, v), d in df[df.solution == "blank"].groupby(["naf_M", "scan_rate_V_s"]):
        d = d.sort_values("point")
        m = simulate(d.E_applied_V.to_numpy(), v, c, (0, 1, 0.5, 1e-9, 1e-9), faradaic=False)
        bl.append(np.sqrt(np.mean((m - d.current_A.to_numpy()) ** 2)) / np.abs(d.current_A).max())
    print("blank rms misfit / max |i|:", np.round(bl, 4))
    best = None
    for st in ([-0.95, -3.5, 0.5, -5.2, -5.2], [-0.90, -4.0, 0.4, -5.0, -5.0], [-1.0, -3.0, 0.6, -5.4, -5.0]):
        r = least_squares(resid, st, bounds=([-1.3, -7, 0.1, -6.5, -6.5], [-0.6, 1, 0.9, -4, -4]),
                          x_scale=[0.01, 0.1, 0.02, 0.02, 0.02], diff_step=1e-4)
        print("start", st, "->", r.x, r.cost)
        if best is None or r.cost < best.cost:
            best = r
        if r.cost < 1.0:
            break
    E0, k0, alpha, DO, DR = to_phys(best.x)
    res = dict(E0_V_vs_SCE=round(float(E0), 5), k0_cm_s=float(f"{k0 * 100:.5g}"), alpha=round(float(alpha), 4),
               D_O_cm2_s=float(f"{DO * 1e4:.5g}"), D_R_cm2_s=float(f"{DR * 1e4:.5g}"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kinetics.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
