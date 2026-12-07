"""Generate one simulated quadrupole ICP-MS isotope-dilution run for Pb (raw dual-mode detector data).

python3 generate_data.py SEED OUT_DIR [LOT] [TRUTH_JSON]
Writes sequence.csv, preparations.csv, certificates.txt and runs/<run_id>.csv. Not run by the verifier;
tests/heldout/build.py imports it at image build.
"""
import json, os, sys
import numpy as np

MASS = {202: 201.970643, 204: 203.973044, 206: 205.974466, 207: 206.975897, 208: 207.976653}
MASS_HG204 = 203.973494
HG_AB = {202: 0.2974, 204: 0.0682}                # IUPAC natural Hg abundances
SRM981 = {204: 0.059042, 206: 1.0, 207: 0.91464, 208: 2.1681}   # certified atom ratios to 206Pb
SPIKE = {204: 0.00010, 206: 0.99520, 207: 0.00380, 208: 0.00090}  # atom fractions (certificate)
ISOS = [202, 204, 206, 207, 208]
DWELL, SWEEPS, NREAD, NBLANK = 0.010, 25, 50, 25
PULSE_TRIP = 3.0e6        # cps at the detector: the pulse stage is switched off above this
TAU_STORED, PA_STORED = 20.0e-9, 1.093e-4      # values held by the instrument software
PA_SLOPE = 0.0035          # relative change of the analog/pulse factor per mass unit

LOTS = {
    "shipped": dict(samples={"S1": (14.83, {204: 0.05521, 207: 0.85377, 208: 2.09218}, 0.0),
                             "S2": (47.26, {204: 0.05402, 207: 0.83994, 208: 2.07135}, 3.1),
                             "S3": (6.17, {204: 0.05788, 207: 0.88152, 208: 2.12871}, 0.6)},
                    tau=23.6e-9, pa=1.0702e-4, f0=1.071, fdrift=0.084, spike_w=0.4874, sens=14.35e5,
                    hg_gas=830.0),
    "H1": dict(samples={"S1": (22.41, {204: 0.05462, 207: 0.84711, 208: 2.08307}, 1.4),
                        "S2": (9.06, {204: 0.05697, 207: 0.87013, 208: 2.11512}, 0.0),
                        "S3": (58.93, {204: 0.05356, 207: 0.83402, 208: 2.06422}, 0.3)},
               tau=25.9e-9, pa=1.0811e-4, f0=1.034, fdrift=-0.062, spike_w=0.4874, sens=12.60e5,
               hg_gas=640.0),
    "H2": dict(samples={"S1": (35.70, {204: 0.05589, 207: 0.86020, 208: 2.10133}, 0.0),
                        "S2": (5.42, {204: 0.05842, 207: 0.89005, 208: 2.13740}, 4.6),
                        "S3": (17.88, {204: 0.05433, 207: 0.84266, 208: 2.07770}, 0.9)},
               tau=21.8e-9, pa=1.0598e-4, f0=1.108, fdrift=0.115, spike_w=0.4874, sens=16.45e5,
               hg_gas=1010.0),
    "H3": dict(samples={"S1": (11.24, {204: 0.05637, 207: 0.86654, 208: 2.11003}, 2.2),
                        "S2": (28.65, {204: 0.05491, 207: 0.85102, 208: 2.08791}, 0.0),
                        "S3": (41.03, {204: 0.05374, 207: 0.83810, 208: 2.06890}, 1.7)},
               tau=24.7e-9, pa=1.0754e-4, f0=1.052, fdrift=0.041, spike_w=0.4874, sens=13.65e5,
               hg_gas=720.0),
}

def random_lot(rng):
    u = lambda a, b: float(rng.uniform(a, b))
    samples = {}
    for s in ("S1", "S2", "S3"):
        a = u(0, 1)
        samples[s] = (u(5.0, 60.0), {204: 0.0535 + 0.0050 * a + u(-2e-4, 2e-4), 207: 0.833 + 0.058 * a,
                                     208: 2.063 + 0.075 * a}, 0.0 if rng.random() < 0.4 else u(0.3, 5.0))
    return dict(samples=samples, tau=u(21e-9, 26e-9), pa=u(1.058e-4, 1.083e-4), f0=u(1.03, 1.11),
                fdrift=u(-0.08, 0.12), spike_w=0.4874, sens=u(12.0e5, 16.5e5), hg_gas=u(600, 1050))

# ---------------- chemistry ----------------
def fractions_from_ratios(R):
    s = 1 + R[204] + R[207] + R[208]
    return {204: R[204] / s, 206: 1 / s, 207: R[207] / s, 208: R[208] / s}

def atomic_weight(ab):
    return sum(ab[i] * MASS[i] for i in (204, 206, 207, 208))

ASSAY_W = 0.10017          # ug/g Pb, SRM 981 composition, gravimetric
SPIKE_NOMINAL = 0.500      # ug/g on the spike label

def blend_moles(parts):
    """parts: list of (mass_g, w_ug_per_g, abundances) -> moles of each Pb isotope (umol)."""
    n = {i: 0.0 for i in (204, 206, 207, 208)}
    for m, w, ab in parts:
        N = m * w / atomic_weight(ab)
        for i in n:
            n[i] += N * ab[i]
    return n

# ---------------- instrument ----------------
def detector(rate_true, tau, pa, rng):
    """rate_true: cps arriving at the detector. Returns pulse counts (or None), analog value, reported cps."""
    if rate_true < PULSE_TRIP:
        rm = rate_true / (1 + rate_true * tau)
        counts = int(rng.poisson(rm * DWELL * SWEEPS))
    else:
        counts = None
    analog = rate_true * pa * (1 + rng.normal(0, 4e-4)) + rng.normal(0, 3.0e-2)
    if counts is not None:
        r = counts / (DWELL * SWEEPS)
        rep = r / (1 - r * TAU_STORED)
    else:
        rep = analog / PA_STORED
    return counts, analog, rep

def simulate(seed, lot):
    rng = np.random.default_rng(seed)
    L = lot
    srm = fractions_from_ratios(SRM981)
    sp = SPIKE
    sol, seq, runs = [], [], {}
    # ---- solutions (gravimetric blends) ----
    solutions = {}
    solutions["SRM981_a"] = dict(desc="SRM 981 in 2% HNO3", parts=[(1.0, 0.0005, srm)])
    solutions["SRM981_b"] = dict(desc="SRM 981 in 2% HNO3", parts=[(1.0, 0.0012, srm)])
    solutions["SRM981_c"] = dict(desc="SRM 981 in 2% HNO3", parts=[(1.0, 0.0025, srm)])
    solutions["SRM981_d"] = dict(desc="SRM 981 in 2% HNO3", parts=[(1.0, 0.0050, srm)])
    solutions["SRM981_br"] = dict(desc="SRM 981 bracketing standard", parts=[(1.0, 0.0018, srm)])
    for k, (ma, ms) in enumerate(((0.50211, 0.20437), (0.49876, 0.30192))):
        solutions[f"RID{k + 1}"] = dict(desc="assay standard + spike blend", masses=dict(assay=ma, spike=ms),
                                        parts=[(ma, ASSAY_W, srm), (ms, L["spike_w"], sp)])
    for s, (w, R, hg) in L["samples"].items():
        ab = fractions_from_ratios({206: 1.0, **R})
        mx = round(float(rng.uniform(0.9, 1.1)), 5)
        target = 0.45                                  # aim n208/n206 of the blend
        nx = mx * w * 1e-3 / atomic_weight(ab)
        # spike mass for R_b ~ target
        ny_per_g = L["spike_w"] / atomic_weight(sp)
        n206y = (nx * ab[208] - target * nx * ab[206]) / (target * sp[206] - sp[208]) / ny_per_g
        my = round(float(n206y * rng.uniform(0.92, 1.08)), 5)
        solutions[f"{s}_blend"] = dict(desc=f"sample {s} digest + spike blend", masses=dict(sample=mx, spike=my),
                                       parts=[(mx, w * 1e-3, ab), (my, L["spike_w"], sp)], hg=hg)
        solutions[f"{s}_nat"] = dict(desc=f"sample {s} digest unspiked", parts=[(1.0, w * 1e-3, ab)], hg=hg)
    # measured concentration scaling: blends and digests are diluted to ~1-2 ng/g before measurement
    order = ["SRM981_a", "SRM981_b", "SRM981_c", "SRM981_d", "SRM981_br", "RID1", "RID2", "SRM981_br",
             "S1_blend", "S2_blend", "S3_blend", "SRM981_br", "S1_nat", "S2_nat", "S3_nat", "SRM981_br"]
    dil = {}
    for k, v in solutions.items():
        n = blend_moles(v["parts"]); tot = sum(n.values()) * atomic_weight(srm)
        mtot = sum(p[0] for p in v["parts"])
        conc = tot / mtot * 1e3            # ng/g in the blend
        if k.startswith("SRM981"):
            dil[k] = 1.0
        elif k.endswith("_nat"):
            dil[k] = conc / float(rng.uniform(1.5, 4.5))
        else:
            dil[k] = conc / float(rng.uniform(2.5, 5.5))
    t = 0.0
    T_total = len(order) * 420.0
    for idx, k in enumerate(order):
        v = solutions[k]
        n = blend_moles(v["parts"]); mtot = sum(p[0] for p in v["parts"])
        ab = {i: n[i] / sum(n.values()) for i in n}
        conc = sum(n.values()) * atomic_weight(srm) / mtot * 1e3 / dil[k]    # ng/g as measured
        if k.startswith("SRM981"):
            conc = v["parts"][0][1] * 1e3
        rid = f"R{idx + 1:02d}"
        rows = ["time_s,phase," + ",".join(f"m{i}_pulse_counts,m{i}_analog,m{i}_cps_reported" for i in ISOS)]
        hg_sample = 1.2e5 * HG_AB[202] * v.get("hg", 0.0) / dil.get(k, 1.0)   # cps at m202 from the sample
        for phase, nr in (("blank", NBLANK), ("sample", NREAD)):
            for r in range(nr):
                t += DWELL * SWEEPS * len(ISOS) + 0.15
                f = L["f0"] + L["fdrift"] * t / T_total
                flick = 1 + rng.normal(0, 0.004)
                vals = []
                for i in ISOS:
                    pb = 0.0 if i == 202 else (L["sens"] * conc * ab[i] if phase == "sample" else 0.0)
                    pb_mem = 0.0 if i == 202 else 18.0 * srm[i]
                    rate = (pb * flick + pb_mem) * (MASS[i] / MASS[206]) ** f
                    if i in (202, 204):
                        hg202 = L["hg_gas"] + (hg_sample * flick if phase == "sample" else 0.0)
                        m_hg = MASS[202] if i == 202 else MASS_HG204
                        rate += hg202 * HG_AB[i] / HG_AB[202] * (m_hg / MASS[202]) ** f
                    c, a, rep = detector(rate, L["tau"], L["pa"] * (1 + PA_SLOPE * (i - 206)), rng)
                    vals.append(f"{'' if c is None else c},{a:.5f},{rep:.1f}")
                rows.append(f"{t:.2f},{phase}," + ",".join(vals))
            t += 20.0
        t += 60.0
        runs[rid] = "\n".join(rows) + "\n"
        seq.append(f"{rid},{k},{runs[rid].count(chr(10)) - 1}")
    # ---- files ----
    files = {}
    files["certificates.txt"] = "\n".join([
        "# Reference materials and nuclide data",
        "SRM981 certified atom ratios: 204Pb/206Pb = 0.059042, 207Pb/206Pb = 0.91464, 208Pb/206Pb = 2.1681",
        "SRM981 is used for all SRM981_* solutions (in 2% HNO3)",
        f"assay standard: SRM981 lead, gravimetric Pb mass fraction = {ASSAY_W} ug/g",
        "spike: enriched 206Pb, atom fractions 204 = 0.00010, 206 = 0.99520, 207 = 0.00380, 208 = 0.00090",
        f"spike: Pb mass fraction on the label = {SPIKE_NOMINAL:.3f} ug/g (nominal)",
        "atomic masses (u): 202Hg = 201.970643, 204Hg = 203.973494, 204Pb = 203.973044, 206Pb = 205.974466, "
        "207Pb = 206.975897, 208Pb = 207.976653",
        "natural Hg atom fractions: 202Hg = 0.2974, 204Hg = 0.0682",
        ""])
    files["method.txt"] = "\n".join([
        "# Quadrupole ICP-MS acquisition method (all runs)",
        "isotopes = 202, 204, 206, 207, 208",
        f"dwell_per_isotope_s = {DWELL}",
        f"sweeps_per_reading = {SWEEPS}",
        "detector = dual-stage discrete-dynode electron multiplier (pulse-counting and analog stages)",
        "each run: rinse-acid readings (phase = blank) followed by readings of the solution (phase = sample)",
        ""])
    files["sequence.csv"] = "run_id,solution,n_readings\n" + "\n".join(seq) + "\n"
    lines = ["solution,description,mass_assay_standard_g,mass_sample_g,mass_spike_g"]
    for k, v in solutions.items():
        m = v.get("masses", {})
        lines.append(f"{k},{v['desc']},{m.get('assay', '')},{m.get('sample', '')},{m.get('spike', '')}")
    files["preparations.csv"] = "\n".join(lines) + "\n"
    truth = {}
    for s, (w, R, hg) in L["samples"].items():
        truth[s] = dict(pb_ng_per_g=w, r208_206=R[208], r207_206=R[207], r206_204=1.0 / R[204])
    return files, runs, truth

def write(seed, out, lot_name, truth_path=None):
    lot = LOTS[lot_name] if lot_name in LOTS else random_lot(np.random.default_rng(seed + 777))
    files, runs, truth = simulate(seed, lot)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    for name, txt in files.items():
        with open(os.path.join(out, name), "w") as fh:
            fh.write(txt)
    for rid, txt in runs.items():
        with open(os.path.join(out, "runs", f"{rid}.csv"), "w") as fh:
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
