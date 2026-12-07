"""Synthetic slit-collimated SAXS raw data: core-shell nanoparticles in toluene, the
solvent, a water calibration standard and the empty capillary.

Ground truth fixed by construction (TRUTH). Run:
    python3 generate_data.py <out_dir> [seed]

Count model for measurement X with exposure t_X and transmission T_X, in one
reusable capillary of fixed path length:
    C_X(q) = t_X * T_X * [ K * Sigma_X,smeared(q) + P(q) ]     (X = sample, solvent, water)
    C_empty(q) = t_E * T_E * P(q)
K = flux x path length x detector constant, P = parasitic (capillary/air) scattering.
Sigma_sample = particles + (1 - phi) * Sigma_solvent; Sigma_water = 0.01632 cm^-1.
Slit smearing: trapezoidal beam-length profile at the detector, converted to q by
u = (2 pi / lambda) * y / L (small-angle). Poisson noise on all counts.
"""
import json
import sys
from pathlib import Path

import numpy as np

from saxs import slit_smear, unsmeared

TRUTH = dict(mean_core_radius_nm=6.0, polydispersity=0.25, shell_thickness_nm=2.0, volume_fraction=0.15)
SLD = dict(core=18.6, shell=10.6, solvent=7.9)          # 1e-6 A^-2
LAMBDA_NM = 0.15418
DIST_MM = 264.0
SLIT_TOP_HALF_MM = 5.0
SLIT_BASE_HALF_MM = 9.0
WATER_ABS = 0.01632                                      # cm^-1
SOLVENT_ABS = 0.0195                                     # cm^-1 (flat), not given to the agent
K_SCALE = 5.0e4                                          # counts / s per cm^-1 (incl. path length)
EXPOSURE = dict(sample=1800.0, solvent=1800.0, water=3600.0, empty=1800.0)
TRANS = dict(sample=0.2715, solvent=0.3012, water=0.2486, empty=0.8603)
Q = np.round(np.arange(0.10, 3.0001, 0.01), 4)


def u_of_mm(y_mm):
    return 2 * np.pi / LAMBDA_NM * y_mm / DIST_MM


def parasitic(q):
    return 1500.0 * (q / 0.1) ** -2.6 + 9.0                # counts / s


def sigmas(truth=TRUTH):
    u1, u2 = u_of_mm(SLIT_TOP_HALF_MM), u_of_mm(SLIT_BASE_HALF_MM)
    part = lambda qq: unsmeared(qq, truth["mean_core_radius_nm"], truth["polydispersity"],
                                truth["shell_thickness_nm"], truth["volume_fraction"],
                                SLD["core"], SLD["shell"], SLD["solvent"])
    s_part = slit_smear(part, Q, u1, u2)
    s_sample = s_part + (1 - truth["volume_fraction"]) * SOLVENT_ABS
    return dict(sample=s_sample, solvent=np.full(Q.size, SOLVENT_ABS), water=np.full(Q.size, WATER_ABS),
                particles=s_part)


def expected_counts(truth=TRUTH):
    sg = sigmas(truth)
    P = parasitic(Q)
    out = {}
    for x in ("sample", "solvent", "water"):
        out[x] = EXPOSURE[x] * TRANS[x] * (K_SCALE * sg[x] + P)
    out["empty"] = EXPOSURE["empty"] * TRANS["empty"] * P
    return out


def write(out_dir, seed=20261025, lam=None):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lam = expected_counts() if lam is None else lam
    cnt = {k: rng.poisson(v) for k, v in lam.items()}
    with open(out / "saxs_counts.csv", "w") as fh:
        fh.write("q_nm_inv,sample_counts,solvent_counts,water_counts,empty_counts\n")
        for i, q in enumerate(Q):
            fh.write(f"{q:.2f},{cnt['sample'][i]},{cnt['solvent'][i]},{cnt['water'][i]},{cnt['empty'][i]}\n")
    setup = dict(
        wavelength_nm=LAMBDA_NM,
        sample_to_detector_mm=DIST_MM,
        slit_profile_at_detector=dict(shape="symmetric trapezoid", top_half_length_mm=SLIT_TOP_HALF_MM,
                                      base_half_length_mm=SLIT_BASE_HALF_MM),
        exposure_s={k: v for k, v in EXPOSURE.items()},
        transmission={k: v for k, v in TRANS.items()},
        water_absolute_intensity_per_cm=WATER_ABS,
        sld_units="1e-6 per A^2",
        sld=dict(core=SLD["core"], shell=SLD["shell"], solvent=SLD["solvent"]),
    )
    (out / "setup.json").write_text(json.dumps(setup, indent=2) + "\n")


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261025)
    print(json.dumps(TRUTH))
