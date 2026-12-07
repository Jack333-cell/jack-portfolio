"""Generates the 1H-15N HSQC titration planes of the task (truth by construction).

python3 generate_data.py OUT_DIR [SEED [CASE_JSON]]
SEED changes only noise and baselines. CASE_JSON (optional) replaces the binding system: a ligand
with its own sites {"sites": {name: {"Kd_uM", "koff_per_s"}}, "reporters": {residue: [site, dH, dN]}};
the protein, its spectrum, the impurities and the titration are unchanged.
"""
import csv, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmrmodel as M

H_MHZ, N_MHZ = 600.13, 60.8124
H_AX = (6.8, 9.8, 400)        # start ppm, end ppm, points
N_AX = (104.0, 134.0, 360)
V0_UL, P0_UM, STOCK_UM = 500.0, 300.0, 25000.0
ADDED_UL = [0.0, 0.0, 1.5, 3.0, 4.5, 6.0, 9.0, 12.0, 18.0, 24.0, 36.0, 48.0, 60.0]
SCANS = [16, 16, 16, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32]
REPLICATE = [1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

SITES = {"S1": {"Kd_uM": 45.0, "koff_per_s": 700.0},
         "S2": {"Kd_uM": 420.0, "koff_per_s": 220.0}}

# name: (free 1H ppm, free 15N ppm, site or None, dH ppm, dN ppm, volume, HWHM_H Hz, HWHM_N Hz)
RES = {
    "R1":  (8.470, 120.95, None, 0, 0, 1.00, 15.0, 8.0),
    "R2":  (8.420, 120.60, "S1", 0.120, 1.10, 1.10, 14.0, 7.5),
    "R3":  (8.200, 118.30, "S2", 0.150, -1.80, 1.00, 16.0, 8.5),
    "R4":  (7.950, 115.60, None, 0, 0, 0.90, 13.5, 7.0),
    "R5":  (7.880, 115.20, "S1", -0.180, 0.60, 1.20, 15.5, 8.0),
    "R6":  (8.095, 122.78, None, 0, 0, 1.10, 14.5, 7.5),
    "R7":  (8.950, 124.10, "S2", -0.090, 1.30, 0.95, 16.5, 9.0),
    "R8":  (9.120, 126.30, "S1", 0.080, -1.60, 1.00, 13.0, 7.0),
    "R9":  (9.050, 126.05, None, 0, 0, 0.85, 14.0, 7.5),
    "R10": (7.700, 113.10, None, 0, 0, 1.00, 15.0, 8.0),
    "R11": (8.060, 122.90, "S1", 0.022, 0.13, 0.55, 15.5, 8.5),
    "R12": (7.450, 108.90, "S2", 0.050, 2.10, 1.05, 14.5, 7.0),
    "R13": (7.505, 111.00, None, 0, 0, 0.95, 13.5, 7.5),
    "R14": (7.620, 110.40, "S1", -0.100, 0.90, 1.00, 16.0, 8.5),
    "R15": (8.340, 116.70, None, 0, 0, 0.90, 14.0, 7.0),
    "R16": (8.310, 127.40, "S2", -0.018, -0.16, 0.60, 15.0, 8.0),
    "R17": (8.770, 129.10, "S1", 0.220, -0.40, 1.15, 13.5, 7.5),
    "R18": (8.338, 127.27, None, 0, 0, 1.05, 14.5, 8.0),
    "R19": (9.400, 131.20, "S2", 0.110, 0.70, 1.00, 15.5, 8.5),
    "R20": (9.335, 130.90, None, 0, 0, 0.95, 14.0, 7.5),
}
# unassigned peaks (buffer/impurity), diluted with the sample: 1H, 15N, volume, HWHM_H, HWHM_N
IMP = [(8.100, 119.00, 0.45, 9.0, 5.0), (7.800, 112.40, 0.35, 10.0, 5.5), (8.880, 125.00, 0.40, 9.5, 5.0)]

HEIGHT_SCALE = 1.6e4      # converts volume per 16 scans to spectrum units
NOISE_16 = 0.035          # noise sd per point at 16 scans
LISTED_JITTER = (0.006, 0.05)   # assignment-table shifts differ from peak centres by up to this


def axes():
    h = np.linspace(*H_AX[:2], H_AX[2]); n = np.linspace(*N_AX[:2], N_AX[2])
    return h, n


def concentrations():
    out = []
    for v in ADDED_UL:
        Vt = V0_UL + v
        out.append((P0_UM * V0_UL / Vt, STOCK_UM * v / Vt, V0_UL / Vt))
    return out


def use_case(case):
    """Replace the binding system (sites and reporting residues) by that of another ligand."""
    global SITES, RES
    SITES = {k: dict(v) for k, v in case["sites"].items()}
    rep = case["reporters"]
    RES = {name: (r[0], r[1]) + ((rep[name][0], rep[name][1], rep[name][2]) if name in rep else (None, 0, 0)) + r[5:]
           for name, r in RES.items()}


def planes(seed=1):
    rng = np.random.default_rng(seed)
    h, n = axes()
    wH = 2 * math.pi * h * H_MHZ; wN = 2 * math.pi * n * N_MHZ
    Kds = [SITES[s]["Kd_uM"] for s in sorted(SITES)]
    out = []
    for p, (Pt, Lt, dil) in enumerate(concentrations()):
        Lf = M.free_ligand(Lt, Pt, Kds)
        img = np.zeros((len(n), len(h)))
        for name, (hf, nf, site, dH, dN, vol, gH, gN) in RES.items():
            if site is None:
                pb, kex = 0.0, 1.0
            else:
                Kd, koff = SITES[site]["Kd_uM"], SITES[site]["koff_per_s"]
                pb = Lf / (Lf + Kd); kex = koff / (1 - pb)
            img += vol * dil * M.shape_2d(wN, wH, 2 * math.pi * nf * N_MHZ, 2 * math.pi * (nf + dN) * N_MHZ,
                                          2 * math.pi * hf * H_MHZ, 2 * math.pi * (hf + dH) * H_MHZ,
                                          2 * math.pi * gN, 2 * math.pi * gH, pb, kex)
        for (hf, nf, vol, gH, gN) in IMP:
            img += vol * dil * M.shape_2d(wN, wH, 2 * math.pi * nf * N_MHZ, 0.0, 2 * math.pi * hf * H_MHZ, 0.0,
                                          2 * math.pi * gN, 2 * math.pi * gH, 0.0, 1.0)
        sc = SCANS[p] / 16.0
        img *= HEIGHT_SCALE * sc
        x = (h - h.mean()) / (h.max() - h.mean()); y = (n - n.mean()) / (n.max() - n.mean())
        X, Y = np.meshgrid(x, y)
        c = rng.normal(0, 1, 6) * np.array([0.05, 0.04, 0.04, 0.03, 0.03, 0.025]) * sc
        img += c[0] + c[1] * X + c[2] * Y + c[3] * X * X + c[4] * Y * Y + c[5] * X * Y
        img += rng.normal(0, NOISE_16 * math.sqrt(sc), img.shape)
        out.append(img.astype(np.float32))
    return np.stack(out)


def write(out_dir, seed=1):
    os.makedirs(out_dir, exist_ok=True)
    arr = planes(seed)
    np.save(os.path.join(out_dir, "hsqc_titration_planes.npy"), arr)
    with open(os.path.join(out_dir, "titration.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["plane", "ligand_stock_added_uL", "replicate", "scans"])
        for p, v in enumerate(ADDED_UL):
            w.writerow([p, f"{v:.1f}", REPLICATE[p], SCANS[p]])
    rj = np.random.default_rng(12345)
    sites = []
    for name, r in RES.items():
        sites.append({"residue": name,
                      "free_h1_shift_ppm": round(r[0] + rj.uniform(-1, 1) * LISTED_JITTER[0], 3),
                      "free_n15_shift_ppm": round(r[1] + rj.uniform(-1, 1) * LISTED_JITTER[1], 2)})
    exp = {"temperature_K": 298.0,
           "h1_larmor_MHz": H_MHZ, "n15_larmor_MHz": N_MHZ,
           "axes": {"h1_ppm": {"start_ppm": H_AX[0], "end_ppm": H_AX[1], "points": H_AX[2]},
                    "n15_ppm": {"start_ppm": N_AX[0], "end_ppm": N_AX[1], "points": N_AX[2]}},
           "initial_volume_uL": V0_UL, "initial_protein_uM": P0_UM, "ligand_stock_uM": STOCK_UM,
           "assignments": sites}
    with open(os.path.join(out_dir, "experiment.json"), "w") as fh:
        json.dump(exp, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as fh:
            use_case(json.load(fh))
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
