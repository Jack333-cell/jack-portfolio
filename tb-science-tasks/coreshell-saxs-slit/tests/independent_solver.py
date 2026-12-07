"""Independent check solver (not run by the verifier; shares no code with solution/).

Structural differences from the reference solution:
- Schulz averages by Gauss-Legendre quadrature in cumulative probability (gamma quantiles)
  instead of a trapezoid grid in radius;
- Percus-Yevick S(q) from a numerical Fourier transform of the Wertheim direct
  correlation function instead of the closed Kinning-Thomas expression;
- slit smearing by piecewise Gauss-Legendre quadrature over the half-profile, evaluating
  the model directly at sqrt(q^2+u^2) (no interpolation grid);
- solvent subtracted point by point; water level from a weighted mean;
- fit in log-parameters with a differential-evolution start, then trust-region refinement.
Usage: python3 independent_solver.py <data_dir> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares
from scipy.special import roots_legendre
from scipy.stats import gamma as gamma_dist

d = Path(sys.argv[1])
cfg = json.loads((d / "setup.json").read_text())
df = pd.read_csv(d / "saxs_counts.csv")
q = df["q_nm_inv"].values.astype(float)

norm = {k: cfg["exposure_s"][k] * cfg["transmission"][k] for k in cfg["exposure_s"]}
emp = df["empty_counts"].values / norm["empty"]
emp_v = df["empty_counts"].values / norm["empty"] ** 2
net = {k: df[f"{k}_counts"].values / norm[k] - emp for k in ("sample", "solvent", "water")}
var = {k: df[f"{k}_counts"].values / norm[k] ** 2 + emp_v for k in ("sample", "solvent", "water")}
ww = 1 / var["water"]
cal = cfg["water_absolute_intensity_per_cm"] / (np.sum(ww * net["water"]) / np.sum(ww))
S_s, V_s = net["sample"] * cal, var["sample"] * cal ** 2
S_v, V_v = net["solvent"] * cal, var["solvent"] * cal ** 2
rho = cfg["sld"]
c_sh = (rho["core"] - rho["shell"]) * 1e10      # cm^-2
c_so = (rho["shell"] - rho["solvent"]) * 1e10

# slit quadrature (symmetric trapezoid, half-profile doubled)
kq = 2 * np.pi / cfg["wavelength_nm"] / cfg["sample_to_detector_mm"]
a = cfg["slit_profile_at_detector"]["top_half_length_mm"] * kq
b = cfg["slit_profile_at_detector"]["base_half_length_mm"] * kq
x, w = roots_legendre(40)
u1, w1 = a / 2 * (x + 1), a / 2 * w
u2, w2 = a + (b - a) / 2 * (x + 1), (b - a) / 2 * w
uu = np.concatenate([u1, u2])
wu = np.concatenate([w1, w2 * (b - u2) / (b - a)])
wu = wu / wu.sum()
QQ = np.sqrt(q[:, None] ** 2 + uu[None, :] ** 2).ravel()

UC, WC = roots_legendre(120)
UC, WC = (UC + 1) / 2, WC / 2              # Gauss-Legendre in cumulative probability
xg, wg = roots_legendre(64)
xg, wg = (xg + 1) / 2, wg / 2


def s_py(Q, d_hs, eta):
    al = (1 + 2 * eta) ** 2 / (1 - eta) ** 4
    be = -6 * eta * (1 + eta / 2) ** 2 / (1 - eta) ** 4
    ga = eta * al / 2
    c = -(al + be * xg + ga * xg ** 3)
    k = np.outer(Q * d_hs, xg)
    sinc = np.where(k > 1e-8, np.sin(k) / np.where(k > 1e-8, k, 1), 1.0)
    ct = 24 * eta * (sinc * (c * xg ** 2 * wg)).sum(1)
    return 1 / (1 - ct)


def j(xv):
    return 3 * (np.sin(xv) - xv * np.cos(xv)) / xv ** 3


def cross(Q, rbar, p, t, phi):
    z = 1 / p ** 2 - 1
    r = gamma_dist.ppf(UC, z + 1, scale=rbar / (z + 1))
    wl = WC
    rt = r + t
    vc = 4 / 3 * np.pi * r ** 3 * 1e-21
    vt = 4 / 3 * np.pi * rt ** 3 * 1e-21
    F = c_sh * vc * j(np.outer(Q, r)) + c_so * vt * j(np.outer(Q, rt))
    n = phi / np.dot(wl, vt)
    return n * ((F ** 2) @ wl + (F @ wl) ** 2 * (s_py(Q, 2 * (rbar + t), phi) - 1))


def res(lp):
    rbar, p, t, phi = np.exp(lp)
    m = (cross(QQ, rbar, p, t, phi).reshape(q.size, -1) * wu).sum(1)
    y = S_s - (1 - phi) * S_v
    return (m - y) / np.sqrt(V_s + (1 - phi) ** 2 * V_v)


bounds = np.log([[2, 0.05, 0.3, 0.01], [15, 0.45, 6, 0.35]])
de = differential_evolution(lambda lp: np.sum(res(lp) ** 2), list(zip(*bounds)), seed=3, maxiter=25,
                            popsize=8, tol=1e-8, polish=False)
fit = least_squares(res, de.x, bounds=bounds, x_scale="jac", xtol=1e-12, ftol=1e-12)
rbar, p, t, phi = np.exp(fit.x)
out = dict(mean_core_radius_nm=rbar, polydispersity=p, shell_thickness_nm=t, volume_fraction=phi)
Path(sys.argv[2]).write_text(json.dumps(out, indent=2))
print(f"chi2/dof {np.sum(fit.fun ** 2) / (q.size - 4):.3f}", json.dumps(out))
