"""Reference solution: core-shell nanoparticle size distribution, shell thickness and
volume fraction from slit-collimated SAXS on an absolute scale.

1. Absolute calibration: per measurement X, R_X = C_X/(t_X T_X) - C_E/(t_E T_E) removes
   the transmission-weighted capillary/air scattering. Sigma_X = 0.01632 R_X / R_water.
2. Particle cross-section: Sigma_p = Sigma_sample - (1 - phi) Sigma_solvent, because the
   solvent occupies only the volume fraction 1 - phi of the dispersion.
3. Model (stated in the instruction): Schulz core radii, constant shell, decoupling
   approximation with a Percus-Yevick structure factor (radius = mean outer radius,
   volume fraction phi), number density phi / <V_outer> (number average).
4. Slit smearing: trapezoidal profile along the slit, converted from mm at the detector
   to q with u = (2 pi / lambda) y / L.
5. Weighted least squares for (mean core radius, polydispersity, shell, phi).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gammaln

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/data")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/root/results/nanoparticle_saxs.json")

setup = json.loads((DATA / "setup.json").read_text())
raw = pd.read_csv(DATA / "saxs_counts.csv")
q = raw.q_nm_inv.to_numpy(float)
t = setup["exposure_s"]
T = setup["transmission"]
lam = setup["wavelength_nm"]
L = setup["sample_to_detector_mm"]
sp = setup["slit_profile_at_detector"]
sld = setup["sld"]
IW = setup["water_absolute_intensity_per_cm"]

# ---------- 1. absolute calibration ----------
def rate(name):
    c = raw[f"{name}_counts"].to_numpy(float)
    return c / (t[name] * T[name]), c / (t[name] * T[name]) ** 2


rE, vE = rate("empty")
nets = {}
for x in ("sample", "solvent", "water"):
    r, v = rate(x)
    nets[x] = (r - rE, v + vE)
water_mean = np.mean(nets["water"][0])                  # water scattering is q-independent
scale = IW / water_mean
sig_sample = nets["sample"][0] * scale
var_sample = nets["sample"][1] * scale ** 2
sig_solv = np.full(q.size, np.mean(nets["solvent"][0]) * scale)   # solvent scattering is flat
var_solv = (np.mean(nets["solvent"][1]) / q.size) * scale ** 2

# ---------- 2-4. model ----------
SLD_CM2, NM3_CM3 = 1e-6 * 1e16, 1e-21


def phi3(x):
    x = np.asarray(x, float)
    out = np.empty_like(x)
    s = np.abs(x) < 1e-3
    out[s] = 1 - x[s] ** 2 / 10 + x[s] ** 4 / 280
    xl = x[~s]
    out[~s] = 3 * (np.sin(xl) - xl * np.cos(xl)) / xl ** 3
    return out


def schulz(rm, sr, n=160):
    z = 1 / sr ** 2 - 1                                   # Schulz: p = 1/sqrt(z+1)
    r = np.linspace(max(rm * (1 - 7 * sr), 1e-4), rm * (1 + 7 * sr), n)
    w = np.exp((z + 1) * np.log(z + 1) - gammaln(z + 1) - np.log(rm) + z * np.log(r / rm) - (z + 1) * r / rm)
    w *= np.gradient(r)
    return r, w / w.sum()


def py(qv, rhs, eta):
    A = np.maximum(2 * rhs * qv, 1e-6)
    a = (1 + 2 * eta) ** 2 / (1 - eta) ** 4
    b = -6 * eta * (1 + eta / 2) ** 2 / (1 - eta) ** 4
    g = eta * a / 2
    s, c = np.sin(A), np.cos(A)
    G = (a * (s - A * c) / A ** 2 + b * (2 * A * s + (2 - A ** 2) * c - 2) / A ** 3
         + g * (-A ** 4 * c + 4 * ((3 * A ** 2 - 6) * c + (A ** 3 - 6 * A) * s + 6)) / A ** 5)
    return 1 / (1 + 24 * eta * G / A)


def sigma_particles(qv, rm, sr, sh, phi):
    r, w = schulz(rm, sr)
    rt = r + sh
    vc, vt = 4 / 3 * np.pi * r ** 3, 4 / 3 * np.pi * rt ** 3
    qq = qv[:, None]
    F = ((sld["core"] - sld["shell"]) * vc * phi3(qq * r)
         + (sld["shell"] - sld["solvent"]) * vt * phi3(qq * rt)) * SLD_CM2 * NM3_CM3
    vmean = np.sum(w * vt) * NM3_CM3                      # number-average outer volume
    n = phi / vmean
    F1, F2 = F @ w, (F ** 2) @ w
    S = py(qv, rm + sh, phi)
    return n * (F2 + F1 ** 2 * (S - 1))


k_slit = 2 * np.pi / lam / L                            # q per mm along the slit
y1, y2 = sp["top_half_length_mm"], sp["base_half_length_mm"]
U = np.linspace(-y2 * k_slit, y2 * k_slit, 121)
W = np.clip((y2 * k_slit - np.abs(U)) / ((y2 - y1) * k_slit), 0, 1)
W /= np.trapz(W, U)
QS = np.sqrt(q[:, None] ** 2 + U[None, :] ** 2)
QGRID = np.linspace(0.0, QS.max() * 1.0001, 900)


def model(th):
    rm, sr, sh, phi = th
    base = sigma_particles(QGRID, rm, sr, sh, phi)
    return np.trapz(np.interp(QS, QGRID, base) * W[None, :], U, axis=1)


def resid(th):
    phi = th[3]
    f = 1 - phi
    obs = sig_sample - f * sig_solv
    err = np.sqrt(var_sample + f ** 2 * var_solv)
    return (model(th) - obs) / err


if __name__ == "__main__":
    best = None
    for st in ([5.0, 0.2, 1.5, 0.05], [7.0, 0.1, 2.5, 0.10], [6.0, 0.15, 1.0, 0.03], [4.5, 0.08, 3.0, 0.12]):
        r = least_squares(resid, st, bounds=([1, 0.02, 0.1, 0.001], [20, 0.5, 8, 0.4]), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    rm, sr, sh, phi = best.x
    res = dict(mean_core_radius_nm=round(float(rm), 5), polydispersity=round(float(sr), 6),
               shell_thickness_nm=round(float(sh), 5), volume_fraction=round(float(phi), 6))
    print(f"chi2/dof={2 * best.cost / (q.size - 4):.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
