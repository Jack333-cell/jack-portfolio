"""Generate one AMS radiocarbon wheel (raw cycle data) for the reduction task.

python3 generate_data.py SEED OUT_DIR [LOT] [TRUTH_JSON]
Writes wheel.csv, standards.txt and cycles.csv. Not run by the verifier; tests/heldout/build.py
imports it at image build.
"""
import json, os, sys
import numpy as np

REF = 1.176e-12            # (14C/12C) of the modern reference (0.95 OxI at -19 per mil), normalised
R13_VPDB = 0.0111802
E = 1.602176634e-19
F_OXII, D_OXII = 1.3407, -17.8
NPASS, NCYC, TCYC = 10, 10, 30.0
I_FULL = 60.0              # uA of 12C- for a full-size (1 mg C) target

LOTS = {
    "shipped": dict(unknowns={"U1": (0.6213, -25.9, 1.02, "charcoal"), "U2": (0.8347, 1.3, 0.94, "marine shell carbonate"),
                              "U3": (0.4528, -19.6, 0.061, "bone collagen"), "U4": (0.01231, -24.8, 1.05, "subfossil wood")},
                    mc=1.21e-3, fmach=3.1e-4, eps0=-11.4, kappa=-8.3, drift=0.012, trans=0.47),
    "H1": dict(unknowns={"U1": (0.7406, -27.4, 0.97, "charcoal"), "U2": (0.9012, 0.4, 1.01, "marine shell carbonate"),
                         "U3": (0.3177, -21.1, 0.048, "bone collagen"), "U4": (0.00684, -23.9, 0.99, "subfossil wood")},
               mc=1.74e-3, fmach=2.2e-4, eps0=-9.7, kappa=-10.1, drift=-0.009, trans=0.52),
    "H2": dict(unknowns={"U1": (0.5532, -24.6, 1.08, "charcoal"), "U2": (0.7719, 2.2, 0.88, "marine shell carbonate"),
                         "U3": (0.6081, -18.9, 0.072, "bone collagen"), "U4": (0.01857, -26.2, 1.03, "subfossil wood")},
               mc=0.86e-3, fmach=4.0e-4, eps0=-13.2, kappa=-6.6, drift=0.018, trans=0.43),
    "H3": dict(unknowns={"U1": (0.6894, -26.3, 0.92, "charcoal"), "U2": (0.8685, 0.9, 0.96, "marine shell carbonate"),
                         "U3": (0.5143, -20.4, 0.055, "bone collagen"), "U4": (0.00973, -25.3, 1.06, "subfossil wood")},
               mc=1.47e-3, fmach=2.7e-4, eps0=-10.5, kappa=-9.2, drift=0.005, trans=0.49),
}

def random_lot(rng):
    u = lambda a, b: float(rng.uniform(a, b))
    return dict(unknowns={"U1": (u(0.5, 0.8), u(-28, -24), u(0.85, 1.1), "charcoal"),
                          "U2": (u(0.75, 0.92), u(-0.5, 2.5), u(0.85, 1.05), "marine shell carbonate"),
                          "U3": (u(0.3, 0.65), u(-22, -18.5), u(0.045, 0.08), "bone collagen"),
                          "U4": (u(0.005, 0.02), u(-27, -23.5), u(0.9, 1.1), "subfossil wood")},
                mc=u(0.8e-3, 1.8e-3), fmach=u(2e-4, 4.2e-4), eps0=u(-14, -9), kappa=u(-11, -6),
                drift=u(-0.012, 0.02), trans=u(0.42, 0.53))

def build_wheel(seed, lot):
    rng = np.random.default_rng(seed)
    L = lot
    targets = [("OX1", "OxII", 1.01, F_OXII, D_OXII), ("BK1", "blank", 0.042, 0.0, -29.0),
               ("U1", None, None, None, None), ("OX2", "OxII", 0.98, F_OXII, D_OXII),
               ("U2", None, None, None, None), ("BK2", "blank", 0.105, 0.0, -29.0),
               ("U3", None, None, None, None), ("OX3", "OxII", 1.03, F_OXII, D_OXII),
               ("BK3", "blank", 0.31, 0.0, -29.0), ("U4", None, None, None, None),
               ("BK4", "blank", 0.99, 0.0, -29.0), ("OX4", "OxII", 1.00, F_OXII, D_OXII)]
    wheel, tg = [], []
    for pos, (tid, kind, m, F, d) in enumerate(targets, start=1):
        if kind is None:
            F, d, m, mat = L["unknowns"][tid]
            kind = mat
            irms = round(d + rng.normal(0, 0.1), 1)
        else:
            irms = "" if kind == "blank" else D_OXII
        m = round(m, 3)
        # graphite: constant modern contamination of the processing chain, target-specific graphitisation fractionation
        mtot = m + L["mc"]
        Fg = (m * F + L["mc"] * 1.0) / mtot
        eps_g = rng.normal(-1.5, 1.7) * (1 + 0.04 / max(m, 0.04))     # per mil, larger for small targets
        dg = d + eps_g
        wheel.append(f"{pos},{tid},{kind},{m:.3f},{irms}")
        tg.append(dict(pos=pos, m=m, mtot=mtot, Fg=Fg, dg=dg))
    rows = ["pass,position,cycle,start_time_s,duration_s,I12_uA,I13_nA,counts14"]
    t = 0.0
    total = NPASS * len(tg) * (NCYC * TCYC + 15.0)
    for p in range(1, NPASS + 1):
        for g in tg:
            t += 15.0                                  # wheel move and settling
            for c in range(1, NCYC + 1):
                I = I_FULL * (1 - np.exp(-g["mtot"] / 0.18)) * (1 - 0.035 * (p - 1) / NPASS) * (1 + rng.normal(0, 0.01))
                eps_m = L["eps0"] + L["kappa"] * (1 - I / I_FULL) + rng.normal(0, 0.15)   # machine fractionation, per mil
                r13 = R13_VPDB * (1 + g["dg"] / 1000) * (1 + eps_m / 1000)
                r14 = g["Fg"] * REF * ((1 + g["dg"] / 1000) / 0.975) ** 2 * (1 + eps_m / 1000) ** 2
                r14 += L["fmach"] * REF                                                    # machine background
                trans = L["trans"] * (1 + L["drift"] * t / total)
                n12 = I * 1e-6 / E * TCYC
                cnt = rng.poisson(r14 * n12 * trans)
                I13 = I * r13 * 1e3 * (1 + rng.normal(0, 2e-4))                            # nA
                rows.append(f"{p},{g['pos']},{c},{t:.1f},{TCYC:.1f},{I:.4f},{I13:.5f},{cnt}")
                t += TCYC
    files = {}
    files["wheel.csv"] = ("position,target_id,material,mass_mg_C,delta13C_IRMS_permil\n" + "\n".join(wheel) + "\n")
    files["standards.txt"] = "\n".join([
        "# Reference materials on this wheel",
        f"OxII (NIST SRM 4990C oxalic acid): F14C = {F_OXII}, delta13C = {D_OXII} per mil VPDB",
        "blank: phthalic anhydride, 14C-free (F14C = 0), combusted and graphitised with the samples",
        "all targets (standards, blanks and unknowns) went through the same combustion/hydrolysis and graphitisation line",
        ""])
    files["cycles.csv"] = "\n".join(rows) + "\n"
    truth = {u: dict(F14C=v[0], age_BP=float(-8033.0 * np.log(v[0]))) for u, v in L["unknowns"].items()}
    return files, truth

def write(seed, out, lot_name, truth_path=None):
    lot = LOTS[lot_name] if lot_name in LOTS else random_lot(np.random.default_rng(seed + 31))
    files, truth = build_wheel(seed, lot)
    os.makedirs(out, exist_ok=True)
    for name, txt in files.items():
        with open(os.path.join(out, name), "w") as fh:
            fh.write(txt)
    if truth_path:
        with open(truth_path, "w") as fh:
            json.dump(truth, fh, indent=2)
    return truth, lot

if __name__ == "__main__":
    seed, out = int(sys.argv[1]), sys.argv[2]
    lot = sys.argv[3] if len(sys.argv) > 3 else "shipped"
    tp = sys.argv[4] if len(sys.argv) > 4 else None
    print(json.dumps(write(seed, out, lot, tp)[0], indent=2))
