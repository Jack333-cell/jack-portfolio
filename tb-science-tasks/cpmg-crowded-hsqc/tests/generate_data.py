"""Synthetic two-field 15N constant-time CPMG relaxation-dispersion data recorded as raw
2D 1H-15N planes, for a protein domain with three independent two-site exchange processes
and non-exchanging sites.

Ground truth fixed by construction (PROCESSES, SITES). Run:
    python3 generate_data.py <out_dir> [seed]

Per site and field, the major-state magnetisation ratio I(nu)/I0 comes from exact
Bloch-McConnell propagation (cpmg.py). Each plane is
    plane(H, N) = scans * [ sum_peaks A_peak * L_H(H) * L_N(N) + baseline_plane(H, N) ] + noise,
with L_H, L_N unit-height Lorentzians (centre, half width fixed per peak and field),
A_peak = I0(site, field) * ratio for site peaks and a constant for impurity peaks,
noise ~ N(0, sigma_field^2 * scans) per point; baseline_plane is a random quadratic polynomial
in the two scaled shift coordinates, different in every plane.
"""
import json
import sys
from pathlib import Path

import numpy as np

from cpmg import TWO_PI, cpmg_intensity_ratio

T_RELAX = 0.040
FIELDS = {600: dict(n15_MHz=60.8124, h1_MHz=600.13, pw180_us=100.0, r1=1.35),
          800: dict(n15_MHz=81.0832, h1_MHz=800.17, pw180_us=110.0, r1=1.05)}
CARRIER_PPM = 118.0
NU_CPMG = [25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
           600.0, 700.0, 800.0, 900.0, 1000.0]
DUPLICATES = [50.0, 500.0]
SCANS_REF, SCANS_CPMG = 16, 8
AX_H = dict(start_ppm=6.5, end_ppm=10.0, points=480)
AX_N = dict(start_ppm=103.0, end_ppm=134.0, points=384)
PROCESSES = {"P1": dict(kex_per_s=1500.0, pB=0.045), "P2": dict(kex_per_s=420.0, pB=0.070),
             "P3": dict(kex_per_s=250.0, pB=0.050)}
SITES = [  # 15N shift (ppm), 1H shift (ppm), process, dd (ppm), R2 600/800, 1H / 15N half widths (Hz)
    dict(site="N1", dA=126.84, dH=8.620, proc="P1", dd=+2.60, r2={600: 7.4, 800: 9.1}, wH=24.0, wN=17.0),
    dict(site="N2", dA=110.27, dH=7.950, proc="P2", dd=-1.80, r2={600: 6.8, 800: 8.6}, wH=23.0, wN=18.5),
    dict(site="N3", dA=121.55, dH=8.310, proc="P1", dd=+3.40, r2={600: 8.1, 800: 10.2}, wH=25.0, wN=18.0),
    dict(site="N4", dA=130.62, dH=9.012, proc=None, dd=0.0, r2={600: 7.2, 800: 8.9}, wH=23.5, wN=15.0),
    dict(site="N5", dA=130.30, dH=9.040, proc="P1", dd=-4.10, r2={600: 7.9, 800: 9.8}, wH=24.5, wN=18.5),
    dict(site="N6", dA=107.38, dH=7.410, proc="P2", dd=+2.20, r2={600: 6.2, 800: 7.7}, wH=22.5, wN=18.0),
    dict(site="N7", dA=116.15, dH=8.880, proc="P1", dd=-0.32, r2={600: 6.9, 800: 8.4}, wH=23.0, wN=15.5),
    dict(site="N8", dA=123.90, dH=7.660, proc=None, dd=0.0, r2={600: 7.6, 800: 9.5}, wH=24.0, wN=15.0),
    dict(site="N9", dA=121.85, dH=8.285, proc="P2", dd=+0.26, r2={600: 7.0, 800: 8.8}, wH=23.5, wN=16.0),
    dict(site="N10", dA=105.24, dH=9.380, proc=None, dd=0.0, r2={600: 6.6, 800: 8.1}, wH=22.0, wN=14.5),
    dict(site="N11", dA=113.40, dH=8.050, proc="P3", dd=+1.40, r2={600: 7.3, 800: 9.0}, wH=23.0, wN=15.5),
    dict(site="N12", dA=125.70, dH=7.820, proc="P3", dd=-1.00, r2={600: 6.9, 800: 8.6}, wH=22.5, wN=15.0),
    # crowding neighbours: each sits 2.5-3.5 half widths from a weak or non-exchanging site, in a different process
    dict(site="N13", dA=116.72, dH=8.955, proc="P2", dd=+2.00, r2={600: 7.1, 800: 8.9}, wH=24.0, wN=18.0),
    dict(site="N14", dA=122.25, dH=8.395, proc=None, dd=0.0, r2={600: 7.5, 800: 9.3}, wH=23.0, wN=15.5),
    dict(site="N15", dA=125.12, dH=7.745, proc="P1", dd=+2.80, r2={600: 7.8, 800: 9.7}, wH=24.5, wN=18.0),
    dict(site="N16", dA=113.95, dH=8.140, proc="P1", dd=-2.30, r2={600: 7.6, 800: 9.4}, wH=24.0, wN=18.0),
    dict(site="N17", dA=110.82, dH=8.040, proc=None, dd=0.0, r2={600: 6.7, 800: 8.3}, wH=22.0, wN=14.5),
    dict(site="N18", dA=107.92, dH=7.495, proc="P1", dd=+1.90, r2={600: 7.0, 800: 8.7}, wH=23.5, wN=17.5),
    dict(site="N19", dA=126.28, dH=8.705, proc="P2", dd=-1.50, r2={600: 7.2, 800: 9.0}, wH=23.5, wN=17.5),
    dict(site="N20", dA=123.33, dH=7.580, proc="P2", dd=+2.40, r2={600: 7.3, 800: 9.1}, wH=24.0, wN=18.0),
]
IMPURITIES = [dict(dN=116.30, dH=8.940, amp=0.35, wH=10.0, wN=7.0),
              dict(dN=112.05, dH=7.205, amp=0.60, wH=10.0, wN=7.0),
              dict(dN=124.42, dH=9.605, amp=0.45, wH=10.0, wN=7.0)]
I0_SCALE = {"N1": 1.00, "N2": 0.86, "N3": 1.12, "N4": 0.93, "N5": 1.05, "N6": 0.78, "N7": 0.97,
            "N8": 1.09, "N9": 0.91, "N10": 0.82, "N11": 0.95, "N12": 0.88, "N13": 1.10, "N14": 0.96,
            "N15": 1.04, "N16": 1.08, "N17": 0.90, "N18": 0.99, "N19": 1.06, "N20": 1.02}
FIELD_GAIN = {600: 1.0, 800: 1.42}
NOISE_PT = 0.024          # per-point noise sd per sqrt(scan), fraction of a unit-I0 peak per scan
OFFSET_SD = 0.004         # per-plane constant offset sd per scan, same units
# the listed 1H shifts are the assignment-table values (within 0.03 ppm of the peak centres)
LISTED_DH_ERR = {"N1": 0.012, "N2": -0.021, "N3": 0.008, "N4": -0.017, "N5": 0.015, "N6": -0.009,
                 "N7": -0.010, "N8": -0.013, "N9": 0.019, "N10": -0.006, "N11": 0.014, "N12": -0.018,
                 "N13": 0.011, "N14": -0.016, "N15": 0.007, "N16": -0.012, "N17": 0.018, "N18": -0.005,
                 "N19": 0.013, "N20": -0.020}
# smooth per-plane baseline: quadratic polynomial in the two scaled shift coordinates, random per plane
BASELINE_SD = 0.010       # per scan, per coefficient, same units as amplitudes


def axes():
    h = np.linspace(AX_H["start_ppm"], AX_H["end_ppm"], AX_H["points"])
    n = np.linspace(AX_N["start_ppm"], AX_N["end_ppm"], AX_N["points"])
    return h, n


def lorentz(x, c, w):
    return 1.0 / (1.0 + ((x - c) / w) ** 2)


def true_ratios():
    out = {}
    for s in SITES:
        for f, fp in FIELDS.items():
            om_a = TWO_PI * (s["dA"] - CARRIER_PPM) * fp["n15_MHz"]
            dw = TWO_PI * s["dd"] * fp["n15_MHz"]
            kex, pb = (PROCESSES[s["proc"]]["kex_per_s"], PROCESSES[s["proc"]]["pB"]) if s["proc"] else (0.0, 0.0)
            for nu in NU_CPMG:
                out[(s["site"], f, nu)] = cpmg_intensity_ratio(
                    nu, T_RELAX, fp["pw180_us"] * 1e-6, om_a, dw, s["r2"][f], fp["r1"], kex, pb)
    return out


def plane_list():
    rows = []
    for nu in [0.0, 0.0] + NU_CPMG + DUPLICATES:
        rows.append(nu)
    out, seen = [], {}
    for nu in sorted(rows, key=lambda v: (v, )):
        seen[nu] = seen.get(nu, 0) + 1
        out.append((nu, seen[nu], SCANS_REF if nu == 0 else SCANS_CPMG))
    return out


def shapes(f):
    h, n = axes()
    fp = FIELDS[f]
    S = []
    for s in SITES:
        S.append(np.outer(lorentz(n, s["dA"], s["wN"] / fp["n15_MHz"]), lorentz(h, s["dH"], s["wH"] / fp["h1_MHz"])))
    for p in IMPURITIES:
        S.append(np.outer(lorentz(n, p["dN"], p["wN"] / fp["n15_MHz"]), lorentz(h, p["dH"], p["wH"] / fp["h1_MHz"])))
    return np.array(S, dtype=np.float64)


def write(out_dir, seed=20261027, ratios=None):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ratios = true_ratios() if ratios is None else ratios
    planes = plane_list()
    index = []
    for f in FIELDS:
        S = shapes(f)
        g = FIELD_GAIN[f]
        cube = np.empty((len(planes), AX_N["points"], AX_H["points"]), dtype=np.float32)
        for k, (nu, rep, scans) in enumerate(planes):
            amps = [g * I0_SCALE[s["site"]] * (1.0 if nu == 0 else ratios[(s["site"], f, nu)]) for s in SITES]
            amps += [g * p["amp"] for p in IMPURITIES]
            img = np.tensordot(np.array(amps), S, axes=1) * scans
            h, n = axes()
            x = (h - h.mean()) / (h.max() - h.mean())
            y = (n - n.mean()) / (n.max() - n.mean())
            c = rng.normal(0, BASELINE_SD * g * scans, 6)
            img += (c[0] + c[1] * y[:, None] + c[2] * x[None, :] + c[3] * y[:, None] ** 2
                    + c[4] * x[None, :] ** 2 + c[5] * y[:, None] * x[None, :])
            img += rng.normal(0, NOISE_PT * g * np.sqrt(scans), img.shape)
            cube[k] = (img * 1.0e5).astype(np.float32)
            index.append((f, k, nu, rep, scans))
        np.save(out / f"hsqc_planes_{f}MHz.npy", cube)
    with open(out / "planes.csv", "w") as fh:
        fh.write("field_1H_MHz,plane,nu_cpmg_Hz,replicate,scans\n")
        for f, k, nu, rep, scans in index:
            fh.write(f"{f},{k},{nu:g},{rep},{scans}\n")
    meta = dict(
        nucleus="15N", temperature_K=298.0, constant_time_relaxation_s=T_RELAX, carrier_ppm=CARRIER_PPM,
        fields={str(f): dict(h1_larmor_MHz=fp["h1_MHz"], n15_larmor_MHz=fp["n15_MHz"], pulse_180_us=fp["pw180_us"],
                             R1_per_s=fp["r1"]) for f, fp in FIELDS.items()},
        axes=dict(h1_ppm=AX_H, n15_ppm=AX_N),
        sites=[dict(site=s["site"], major_state_n15_shift_ppm=s["dA"],
                    h1_shift_ppm=round(s["dH"] + LISTED_DH_ERR[s["site"]], 3)) for s in SITES],
    )
    (out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")


GRADED = dict(processes=[dict(kex_per_s=p["kex_per_s"], pB=p["pB"],
                              dw_ppm={s["site"]: abs(s["dd"]) for s in SITES if s["proc"] == name})
                         for name, p in PROCESSES.items()])

if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261027)
    print(json.dumps(GRADED))
