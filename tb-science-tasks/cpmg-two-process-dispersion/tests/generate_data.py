"""Synthetic two-field 15N constant-time CPMG relaxation-dispersion data for a protein
domain with two independent two-site exchange processes and non-exchanging sites.

Ground truth fixed by construction (PROCESSES, SITES). Run:
    python3 generate_data.py <out_dir> [seed]

Exact Bloch-McConnell propagation (cpmg.py): finite rectangular 180-degree pulses
about x, chemical-shift offsets from the carrier, R1 and R2 (equal in both states),
exchange; intensity = x-magnetisation of the major state at the end of the block.
Reference intensities (no CPMG block) and CPMG intensities carry Gaussian noise of
fixed absolute size per site and field.
"""
import json
import sys
from pathlib import Path

import numpy as np

from cpmg import TWO_PI, cpmg_intensity_ratio

T_RELAX = 0.040                     # s, constant-time CPMG period
FIELDS = {600: dict(n15_MHz=60.8124, pw180_us=100.0, r1=1.35),
          800: dict(n15_MHz=81.0832, pw180_us=110.0, r1=1.05)}
CARRIER_PPM = 118.0
NU_CPMG = [25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0,
           600.0, 700.0, 800.0, 900.0, 1000.0]
DUPLICATES = [50.0, 500.0]          # recorded twice
PROCESSES = {"P1": dict(kex_per_s=1500.0, pB=0.045), "P2": dict(kex_per_s=420.0, pB=0.070)}
SITES = [  # delta_A (ppm), process (None = no exchange), delta_B - delta_A (ppm), R2 600, R2 800 (s^-1)
    dict(site="N1", dA=126.84, proc="P1", dd=+2.60, r2={600: 7.4, 800: 9.1}),
    dict(site="N2", dA=110.27, proc="P2", dd=-1.80, r2={600: 6.8, 800: 8.6}),
    dict(site="N3", dA=121.55, proc="P1", dd=+3.40, r2={600: 8.1, 800: 10.2}),
    dict(site="N4", dA=130.62, proc=None, dd=0.0, r2={600: 7.2, 800: 8.9}),
    dict(site="N5", dA=129.63, proc="P1", dd=-4.10, r2={600: 7.9, 800: 9.8}),
    dict(site="N6", dA=107.38, proc="P2", dd=+2.20, r2={600: 6.2, 800: 7.7}),
    dict(site="N7", dA=116.15, proc="P1", dd=-0.45, r2={600: 6.9, 800: 8.4}),
    dict(site="N8", dA=123.90, proc=None, dd=0.0, r2={600: 7.6, 800: 9.5}),
    dict(site="N9", dA=119.82, proc="P2", dd=+0.30, r2={600: 7.0, 800: 8.8}),
    dict(site="N10", dA=105.24, proc=None, dd=0.0, r2={600: 6.6, 800: 8.1}),
]
I0_SCALE = {"N1": 1.00, "N2": 0.86, "N3": 1.12, "N4": 0.93, "N5": 1.05, "N6": 0.78, "N7": 0.97,
            "N8": 1.09, "N9": 0.91, "N10": 0.82}
NOISE_FRAC = 0.003                  # noise sd as a fraction of each site's reference intensity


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


def write(out_dir, seed=20261025, ratios=None):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ratios = true_ratios() if ratios is None else ratios
    rows = []
    for s in SITES:
        for f in FIELDS:
            i0 = 1.0e6 * I0_SCALE[s["site"]] * (1.0 if f == 600 else 1.42)
            sd = NOISE_FRAC * i0
            for rep in (1, 2):
                rows.append((s["site"], f, 0.0, rep, i0 + rng.normal(0, sd)))
            for nu in NU_CPMG:
                for rep in ((1, 2) if nu in DUPLICATES else (1,)):
                    rows.append((s["site"], f, nu, rep, i0 * ratios[(s["site"], f, nu)] + rng.normal(0, sd)))
    with open(out / "cpmg_intensities.csv", "w") as fh:
        fh.write("site,field_1H_MHz,nu_cpmg_Hz,replicate,intensity\n")
        for site, f, nu, rep, x in rows:
            fh.write(f"{site},{f},{nu:g},{rep},{x:.1f}\n")
    meta = dict(
        nucleus="15N", temperature_K=298.0, constant_time_relaxation_s=T_RELAX,
        carrier_ppm=CARRIER_PPM,
        fields={str(f): dict(n15_larmor_MHz=fp["n15_MHz"], pulse_180_us=fp["pw180_us"], R1_per_s=fp["r1"])
                for f, fp in FIELDS.items()},
        sites=[dict(site=s["site"], major_state_shift_ppm=s["dA"]) for s in SITES],
    )
    (out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")


GRADED = dict(processes=[dict(kex_per_s=p["kex_per_s"], pB=p["pB"],
                              dw_ppm={s["site"]: abs(s["dd"]) for s in SITES if s["proc"] == name})
                         for name, p in PROCESSES.items()])

if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261025)
    print(json.dumps(GRADED))
