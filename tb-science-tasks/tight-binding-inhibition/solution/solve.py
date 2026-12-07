"""Reference solution: global progress-curve fit of a slow, tight-binding inhibitor.

1. Calibration -> fluorescence model F = b0 + b1*S + G * Q(eps*S) * P,
   with Q(A) = (1 - 10^-A) / (ln10 * A) (primary inner filter from substrate).
2. Each read is converted to [P] using S(t) = S0 - P(t) (root solve per read).
3. Isolated single-read spikes are rejected with a running-median test.
4. All wells are fitted jointly by integrating, per well, product P and the
   inhibitor-bound enzyme C = [EI] + [ESI]:
       dP/dt = kcat (Et - C) S / (Km + S),           S = S0 - P
       dC/dt = kon_app(S) (Et - C)(It - C) - koff C
   with kon_app(S) = (koff/Ki)(1 + S/(alpha Km)) / (1 + S/Km), starting from the
   substrate-free pre-incubation equilibrium C(0) = Morrison(Et, It, Ki).
   Et (active sites) is a free parameter; Morrison is not used for the rates.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

DATA = Path("/root/data")
OUT = Path("/root/results")
LN10 = np.log(10.0)


def q_ife(a):
    a = np.asarray(a, float)
    safe = np.maximum(a, 1e-12)
    return np.where(a < 1e-9, 1.0, (1 - 10 ** (-safe)) / (LN10 * safe))


# ---------- 1. calibration ----------
cal = pd.read_csv(DATA / "product_calibration.csv")


def cal_resid(th):
    b0, b1, g, eps = th
    pred = b0 + b1 * cal.substrate_uM + g * q_ife(eps * cal.substrate_uM) * cal.product_uM
    return (pred - cal.rfu) / np.sqrt(16 + (0.008 * cal.rfu) ** 2)


cfit = least_squares(cal_resid, [500, 1, 50, 0.002], bounds=([0, -50, 1, 0], [1e5, 50, 1e4, 0.1]))
B0, B1, G, EPS = cfit.x


def f_model(p, s0):
    s = s0 - p
    return B0 + B1 * s + G * q_ife(EPS * s) * p


def rfu_to_p(f, s0):
    lo, hi = -0.2 * s0 - 5, s0
    flo, fhi = f_model(lo, s0) - f, f_model(hi, s0) - f
    if flo * fhi > 0:
        return lo if abs(flo) < abs(fhi) else hi
    return brentq(lambda p: f_model(p, s0) - f, lo, hi, xtol=1e-9)


# ---------- 2-3. traces -> product, spike rejection ----------
pc = pd.read_csv(DATA / "progress_curves.csv").sort_values(["well", "time_s"])
wells = []
for wid, d in pc.groupby("well", sort=True):
    s0 = float(d.substrate_uM.iloc[0])
    it = float(d.inhibitor_nM.iloc[0])
    t = d.time_s.to_numpy(float)
    f = d.rfu.to_numpy(float)
    med = pd.Series(f).rolling(5, center=True, min_periods=3).median().to_numpy()
    sd = np.sqrt(16 + (0.008 * f) ** 2)
    keep = np.abs(f - med) < 6 * sd
    p = np.array([rfu_to_p(x, s0) for x in f])
    wells.append(dict(s0=s0, it=it, t=t[keep], p=p[keep], sd=sd[keep] / (G * q_ife(EPS * s0))))

T_END = max(w["t"].max() for w in wells)
DT = 1.0
GRID = np.arange(0, T_END + DT / 2, DT)
S0 = np.array([w["s0"] for w in wells])
IT = np.array([w["it"] for w in wells])


def morrison_bound(et, it, k):
    b = et + it + k
    return (b - np.sqrt(np.maximum(b * b - 4 * et * it, 0))) / 2


def integrate(th):
    km, kcat, ki, alpha, et, koff = np.exp(th)
    kon = koff / ki

    def f(p, c):
        s = np.maximum(S0 - p, 0)
        fe = et - c
        kapp = kon * (1 + s / (alpha * km)) / (1 + s / km)
        return kcat * fe * 1e-3 * s / (km + s), kapp * fe * (IT - c) - koff * c

    # RK4 step small enough for the fastest binding relaxation (stable up to the
    # rapid-equilibrium limit): lambda_max ~ kon (Et + It + Ki) + koff
    lam = kon * (et + IT.max() + ki) * max(1.0, alpha ** -1) + koff
    nsub = int(min(max(np.ceil(lam * DT / 0.5), 1), 400))
    h = DT / nsub
    p = np.zeros_like(S0)
    c = morrison_bound(et, IT, ki)
    cmax = np.minimum(et, IT)
    traj = np.empty((GRID.size, S0.size))
    traj[0] = p
    for k in range(1, GRID.size):  # classical RK4, vectorised over wells
        for _ in range(nsub):
            a1, b1 = f(p, c)
            a2, b2 = f(p + h / 2 * a1, c + h / 2 * b1)
            a3, b3 = f(p + h / 2 * a2, c + h / 2 * b2)
            a4, b4 = f(p + h * a3, c + h * b3)
            p = p + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            c = np.clip(c + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4), 0, cmax)
        traj[k] = p
    return traj


IDX = [np.rint(w["t"] / DT).astype(int) for w in wells]


def resid(th):
    traj = integrate(th)
    return np.concatenate([(traj[IDX[j], j] - w["p"]) / w["sd"] for j, w in enumerate(wells)])


best = None
for start in ([15, 5, 1, 2, 10, 0.01], [40, 10, 5, 10, 5, 0.001], [10, 20, 0.5, 1, 15, 0.05],
              [20, 10, 2, 3, 10, 0.2]):
    # koff <= 0.5 /s spans slow binding through effectively rapid equilibrium
    fit = least_squares(resid, np.log(start), loss="soft_l1", f_scale=3.0, x_scale=1.0,
                        bounds=(np.log([0.1, 0.01, 1e-3, 1e-2, 0.1, 1e-5]),
                                np.log([1e4, 1e4, 1e3, 1e4, 1e3, 0.5])))
    if best is None or fit.cost < best.cost:
        best = fit
km, kcat, ki, alpha, et, koff = np.exp(best.x)

if alpha > 50:
    mech = "competitive"
elif alpha < 0.02:
    mech = "uncompetitive"
elif abs(np.log(alpha)) < np.log(1.25):
    mech = "noncompetitive"
else:
    mech = "mixed"

OUT.mkdir(parents=True, exist_ok=True)
res = dict(km_uM=round(float(km), 4), kcat_per_s=round(float(kcat), 4), ki_nM=round(float(ki), 4),
           alpha=round(float(alpha), 4), active_enzyme_nM=round(float(et), 4), mechanism=mech)
print(f"fitted koff = {koff:.6f} /s (diagnostic, not reported)")
(OUT / "inhibition_constants.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
