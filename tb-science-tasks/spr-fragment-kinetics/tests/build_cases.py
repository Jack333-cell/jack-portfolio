"""Builds the surface plasmon resonance data sets of the spr-fragment-kinetics task.

Not run by the verifier. `python3 build_cases.py --all TASK_DIR` writes environment/data (the shipped
set), tests/cases/case_<set>.json for the four graded sets and tests/expected.json (true values and
tolerances). `python3 build_cases.py --one SEED OUT_DIR TRUTH_JSON [NOISE_SEED]` writes a single set for
calibration work (NOISE_SEED: same constants, new noise, drift and DMSO mismatches).

Physics of the instrument (magnitudes typical of a Biacore-class instrument with
a carboxymethyl-dextran sensor chip and a fragment-sized analyte in 2 % DMSO running buffer):
  * two flow cells in series: Fc1 (reference surface, no protein) upstream of Fc2 (immobilised
    protein); the sample front reaches Fc1 a tubing delay after the valve opens and Fc2 a further
    inter-cell delay later; both delays are a fixed volume divided by the flow rate;
  * the sample plug is dispersed: at each cell the sample fraction rises as 1 - exp(-t/tau) after the
    front arrives and falls the same way after the rear arrives (tau proportional to 1/flow);
  * bulk refractive index: the sample's DMSO content differs slightly from the running buffer; the
    bulk response at Fc1 is S * (DMSO_sample - DMSO_run) plus a small term from the analyte itself;
    at Fc2 the immobilised protein excludes part of the probed volume, so the bulk response there is
    (1 - eps) * B - gam * B^2 / 1000 of the Fc1 bulk response B;
  * every injection (buffer included) produces a small matrix response on Fc2 alone, identical in
    every cycle: a first-order approach to a plateau while sample is present and a slower first-order
    recovery afterwards;
  * analyte binding at Fc2: 1:1, two-compartment mass transport with transport coefficient
    kt = kt30 * (flow / 30)^(1/3) (RU M^-1 s^-1); the immobilised protein loses activity at a constant
    fractional rate, so the capacity falls by a constant factor from one 4-minute cycle to the next;
  * the recorded window of each cycle ends at 240 s, before dissociation is complete; every cycle is
    followed by an unrecorded regeneration and stabilisation, so each cycle starts from a surface free
    of bound compound (binding integrated from R = 0);
  * a control compound binding the same site is injected at a fixed concentration at intervals;
  * settling after the (unrecorded) regeneration: both cells relax as exp(-t/settle_tau) with an
    amplitude that differs from cycle to cycle; on Fc2 (protein layer) the amplitude is settle_k times
    that on Fc1;
  * slow linear drift common to both cells plus a small differential drift, white noise per cell,
    sampled at 5 Hz.
"""
import json, os, sys
import numpy as np

DT_OUT = 0.2
T_END = 240.0
T_ON, T_OFF = 30.0, 90.0
DMSO_RUN = 2.0
SOLV_LEVELS = [1.50, 1.70, 1.85, 2.00, 2.15, 2.35, 2.55, 2.80]
MW_ANALYTE, MW_CONTROL = 312.4, 245.3
CONTROL_UM = 20.0
TOL = {"ka_per_M_per_s": 0.06, "kd_per_s": 0.06, "KD_nM": 0.06}   # relative; see README


def draw_params(seed):
    r = np.random.default_rng(seed)
    p = {}
    p["ka"] = float(10 ** r.uniform(np.log10(1.5e5), np.log10(8e5)))
    p["kd"] = float(10 ** r.uniform(np.log10(0.015), np.log10(0.12)))
    p["Rmax"] = float(r.uniform(30, 55))              # analyte capacity of fresh surface, RU
    p["kt30"] = float(p["ka"] * p["Rmax"] / r.uniform(1.2, 2.6))  # transport-limitation number 1.2-2.6 at 30 uL/min
    p["decay"] = float(r.uniform(0.012, 0.018))       # fractional activity loss per cycle (4 min)
    p["ka_c"], p["kd_c"] = float(r.uniform(6e5, 1.5e6)), float(r.uniform(0.3, 0.8))
    p["S"] = float(r.uniform(1150, 1260))             # RU per % DMSO
    p["eps"] = float(r.uniform(0.06, 0.10))
    p["gam"] = float(r.uniform(0.03, 0.05))
    p["analyte_ri"] = 0.012                           # RU per uM analyte (Fc1 bulk)
    p["v_tube"], p["v_cell"] = float(r.uniform(0.9, 1.3)), float(r.uniform(0.22, 0.34))  # uL
    p["tau30"] = float(r.uniform(0.8, 1.3))           # s at 30 uL/min
    p["matrix"] = float(r.uniform(-4.0, -2.5))        # RU, Fc2 matrix response plateau
    p["matrix_tau_on"] = float(r.uniform(14, 24))     # s, approach while sample is present
    p["matrix_tau_off"] = float(r.uniform(30, 50))    # s, recovery in running buffer
    p["noise"] = float(r.uniform(0.08, 0.12))
    p["dmso_sd"] = float(r.uniform(0.04, 0.06))      # % DMSO, sample-to-sample
    p["settle_tau"] = float(r.uniform(40, 80))      # s, post-regeneration settling of both cells
    p["settle_k"] = float(r.uniform(2.0, 3.2))        # Fc2 settling relative to Fc1 (protein layer)
    p["base1"], p["base2"] = float(r.uniform(18000, 23000)), float(r.uniform(25000, 31000))
    KD_uM = p["kd"] / p["ka"] * 1e6
    top = float(np.round(KD_uM * r.uniform(8, 14), 3))
    p["concs_uM"] = [round(top / 2 ** i, 5) for i in range(7, -1, -1)]
    return p, r


def schedule():
    s = [("solvent", 30, None, lv) for lv in SOLV_LEVELS]
    s.append(("control", 30, CONTROL_UM, None))
    for flow in (30, 90):
        s.append(("blank", flow, 0.0, None))
        for i in range(4):
            s.append(("analyte", flow, i, None))
        s.append(("control", flow, CONTROL_UM, None))
        s.append(("blank", flow, 0.0, None))
        for i in range(4, 8):
            s.append(("analyte", flow, i, None))
        s.append(("control", flow, CONTROL_UM, None))
        s.append(("blank", flow, 0.0, None))
    s += [("solvent", 30, None, lv) for lv in SOLV_LEVELS]
    return s


def profile(t, front, rear, tau):
    a = np.where(t > front, 1 - np.exp(-np.clip(t - front, 0, None) / tau), 0.0)
    b = np.where(t > rear, 1 - np.exp(-np.clip(t - rear, 0, None) / tau), 0.0)
    return a - b


def bind_curve(t, c_prof_M, ka, kd, Rm, kt, sub=0.01):
    """Two-compartment binding response integrated with RK4 on a fine grid."""
    tf = np.arange(0.0, T_END + 1e-9, sub)
    cf = np.interp(tf, t, c_prof_M) if len(t) != len(tf) else c_prof_M

    def f(R, C):
        cs = (kt * C + kd * R) / (kt + ka * (Rm - R))
        return ka * cs * (Rm - R) - kd * R

    R = np.zeros_like(tf)
    for i in range(len(tf) - 1):
        c0, c1 = cf[i], cf[i + 1]
        cm = 0.5 * (c0 + c1)
        k1 = f(R[i], c0); k2 = f(R[i] + 0.5 * sub * k1, cm)
        k3 = f(R[i] + 0.5 * sub * k2, cm); k4 = f(R[i] + sub * k3, c1)
        R[i + 1] = R[i] + sub * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return tf, R


def make_set(seed, noise_seed=None):
    p, r = draw_params(seed)
    if noise_seed is not None:          # same constants, new experimental randomness
        r = np.random.default_rng(noise_seed)
    tf = np.arange(0.0, T_END + 1e-9, 0.01)
    t = np.arange(0.0, T_END + 1e-9, DT_OUT)
    cycles = []
    for k, (kind, flow, conc_spec, lv) in enumerate(schedule(), start=1):
        fs = flow / 60.0                       # uL/s
        tau = p["tau30"] * 30.0 / flow
        d1 = p["v_tube"] / fs
        d2 = d1 + p["v_cell"] / fs
        if kind == "solvent":
            dmso, conc = lv, 0.0
        else:
            dmso = DMSO_RUN + r.normal(0, p["dmso_sd"])
            conc = p["concs_uM"][conc_spec] if kind == "analyte" else conc_spec
        B = p["S"] * (dmso - DMSO_RUN) + p["analyte_ri"] * conc
        B2 = (1 - p["eps"]) * B - p["gam"] * B * B / 1000.0
        pr1 = profile(tf, T_ON + d1, T_OFF + d1, tau)
        pr2 = profile(tf, T_ON + d2, T_OFF + d2, tau)
        # matrix response: first-order approach while the sample is present at Fc2
        m = np.zeros_like(tf)
        a = np.where(pr2 > 0.5, 0.01 / p["matrix_tau_on"], 0.01 / p["matrix_tau_off"])
        for i in range(len(tf) - 1):
            m[i + 1] = m[i] + a[i] * (p["matrix"] * pr2[i] - m[i])
        cap = (1 - p["decay"]) ** (k - 1)
        if kind == "analyte":
            _, R = bind_curve(tf, conc * 1e-6 * pr2, p["ka"], p["kd"], p["Rmax"] * cap, p["kt30"] * (flow / 30) ** (1 / 3))
        elif kind == "control":
            Rc = p["Rmax"] * MW_CONTROL / MW_ANALYTE
            _, R = bind_curve(tf, conc * 1e-6 * pr2, p["ka_c"], p["kd_c"], Rc * cap, p["kt30"] * MW_CONTROL / MW_ANALYTE * 1.18 * (flow / 30) ** (1 / 3))
        else:
            R = np.zeros_like(tf)
        idx = np.round(t / 0.01).astype(int)
        a_set = r.uniform(1.0, 8.0)          # RU, Fc1 settling left over from the regeneration
        settle = a_set * np.exp(-t / p["settle_tau"])
        drift_c = r.normal(0, 0.012)
        drift_d = r.normal(0, 0.0025)
        base1 = p["base1"] + r.normal(0, 3)
        base2 = p["base2"] + r.normal(0, 3)
        fc1 = base1 + settle + drift_c * t + B * pr1[idx] + r.normal(0, p["noise"], t.size)
        fc2 = base2 + p["settle_k"] * settle + (drift_c + drift_d) * t + B2 * pr2[idx] + m[idx] + R[idx] + r.normal(0, p["noise"], t.size)
        cycles.append(dict(cycle=k, kind=kind, flow=flow, conc=conc, dmso_nominal=lv, t=t, fc1=fc1, fc2=fc2))
    truth = {"ka_per_M_per_s": p["ka"], "kd_per_s": p["kd"], "KD_nM": p["kd"] / p["ka"] * 1e9}
    return cycles, truth, p


def cycle_text(c):
    head = [f"# cycle = {c['cycle']}", f"# kind = {c['kind']}", f"# flow_uL_per_min = {c['flow']}",
            f"# injection_start_s = {T_ON:.1f}", f"# injection_stop_s = {T_OFF:.1f}",
            f"# sample_conc_uM = {c['conc']:.5f}"]
    if c["kind"] == "solvent":
        head.append(f"# solvent_dmso_percent = {c['dmso_nominal']:.2f}")
    rows = ["time_s,fc1_RU,fc2_RU"] + [f"{a:.1f},{b:.2f},{d:.2f}" for a, b, d in zip(c["t"], c["fc1"], c["fc2"])]
    return "\n".join(head + rows) + "\n"


def set_files(cycles):
    files = {}
    lines = ["cycle,file,kind,flow_uL_per_min,sample_conc_uM"]
    for c in cycles:
        fn = f"cycles/cycle_{c['cycle']:02d}.csv"
        files[fn] = cycle_text(c)
        lines.append(f"{c['cycle']},{fn},{c['kind']},{c['flow']},{c['conc']:.5f}")
    files["cycles.csv"] = "\n".join(lines) + "\n"
    return files


def write_dir(files, out):
    for rel, text in files.items():
        path = os.path.join(out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as fh:
            fh.write(text)


SEEDS = {"shipped": 20261110, "H1": 7301, "H2": 7302, "H3": 7303}

if __name__ == "__main__":
    if sys.argv[1] == "--one":
        ns = int(sys.argv[5]) if len(sys.argv) > 5 else None
        cyc, truth, p = make_set(int(sys.argv[2]), ns)
        write_dir(set_files(cyc), sys.argv[3])
        if len(sys.argv) > 4:
            json.dump({"truth": truth, "params": p}, open(sys.argv[4], "w"), indent=1)
    elif sys.argv[1] == "--all":
        task = sys.argv[2]
        here = os.path.dirname(os.path.abspath(__file__))
        exp = {"truth": {}, "tolerance": TOL}
        for name, seed in SEEDS.items():
            cyc, truth, _ = make_set(seed)
            files = set_files(cyc)
            exp["truth"][name] = truth
            with open(os.path.join(here, "cases", f"case_{name}.json"), "w") as fh:
                json.dump({"files": files}, fh)
            if name == "shipped":
                write_dir(files, os.path.join(task, "environment", "data"))
        json.dump(exp, open(os.path.join(here, "expected.json"), "w"), indent=2)
