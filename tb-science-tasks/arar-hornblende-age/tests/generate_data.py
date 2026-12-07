"""Data generator for one 40Ar/39Ar analysis sequence (salts, flux monitors, furnace step heating
of a hornblende) on a single-collector noble-gas mass spectrometer.

python3 generate_data.py SEED OUT_DIR [LABEL]   -> writes the data set and prints the truth
python3 generate_data.py --all TASK_DIR         -> rebuilds environment/data and tests/cases/*

Everything the agent sees is written by `write()`. The truth (J at the unknown's position, the
age and the trapped 40Ar/36Ar) is known by construction and returned by `write()`.
"""
import csv, json, math, os, sys
from datetime import datetime, timedelta, timezone

import numpy as np

# ---------------------------------------------------------------- constants (also given to agent)
LAMBDA_40K = 5.463e-10            # 1/yr, total decay constant (Min et al. 2000)
T_MONITOR_MA = 28.201             # Fish Canyon sanidine (Kuiper et al. 2008)
HALF_37_D = 34.95                 # d
HALF_39_YR = 269.0                # yr
ATM_40_36 = 298.56                # Lee et al. 2006
ATM_38_36 = 0.1885
MASS = {"Ar40": 39.9623831, "Ar39": 38.9643130, "Ar38": 37.9627322,
        "Ar37": 36.9667759, "Ar36": 35.9675451}
ISOS = ("Ar40", "Ar39", "Ar38", "Ar37", "Ar36")
L37 = math.log(2) / (HALF_37_D * 24.0)              # 1/h
L39 = math.log(2) / (HALF_39_YR * 365.25 * 24.0)    # 1/h

MON_HEIGHTS = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
GRAINS_PER_HEIGHT = 4
STEP_T = (650, 750, 830, 890, 940, 980, 1010, 1040, 1070, 1100, 1140, 1200, 1300, 1450)
BLANK_T = (700, 1000, 1200, 1450)
K39_W = np.array([2, 3, 3, 3, 4, 6, 12, 18, 20, 14, 7, 4, 2, 2], float)
CA_SHAPE = np.array([0.15, 0.25, 0.35, 0.5, 0.7, 0.85, 1, 1, 1, 1, 1, 1.05, 1.1, 1.1])
RAD_FRAC = np.array([0.35, 0.5, 0.62, 0.72, 0.8, 0.86, 0.92, 0.94, 0.95, 0.94, 0.9, 0.85, 0.75, 0.6])

N_CYCLES = 15
CYCLE_S = 26.0
HOP_OFFSET = {"Ar40": 0.0, "Ar39": 5.0, "Ar38": 10.0, "Ar37": 15.0, "Ar36": 20.0}
T_FIRST = 12.0
N_BASE = 20


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def decay_factor(lam, segs, t):
    """Atoms present at time t per atom produced (constant production within each segment,
    production rate proportional to segment power)."""
    num = 0.0
    den = 0.0
    for (s, e, p) in segs:
        d = (e - s).total_seconds() / 3600.0
        num += p * (1 - math.exp(-lam * d)) / lam * math.exp(-lam * (t - e).total_seconds() / 3600.0)
        den += p * d
    return num / den


def draw_params(rng):
    P = {}
    P["J0"] = rng.uniform(0.0020, 0.0032)
    P["a1"] = rng.choice([-1, 1]) * rng.uniform(0.015, 0.03)
    P["a2"] = rng.choice([-1, 1]) * rng.uniform(0.008, 0.016)
    P["h_unknown"] = round(float(rng.uniform(14.0, 46.0)), 1)
    P["age_Ma"] = rng.uniform(12.0, 60.0)
    P["trapped"] = rng.uniform(320.0, 520.0)
    P["ca_main"] = rng.uniform(6.0, 14.0)            # 37Ar(Ca)/39Ar(K) as produced, main steps
    P["gas_scale"] = rng.uniform(50000.0, 85000.0)   # fA; 39Ar(K) summed over steps = gas_scale / R
    P["cl38"] = rng.uniform(0.02, 0.08)
    P["f36ca"] = rng.uniform(2.55e-4, 2.85e-4)
    P["f39ca"] = rng.uniform(6.5e-4, 7.6e-4)
    P["f38ca"] = rng.uniform(1.8e-5, 3.0e-5)
    P["f40k"] = rng.uniform(0.008, 0.020)
    P["f38k"] = rng.uniform(0.0115, 0.0130)
    P["blank_hot"] = rng.uniform(380.0, 650.0)       # extra furnace 40Ar at 1450 C, fA
    P["blank_scale"] = rng.uniform(140.0, 190.0)     # degC e-folding
    P["blank_cold"] = rng.uniform(3.0, 7.0)
    P["laser_blank"] = rng.uniform(2.0, 6.0)
    # mass-bias exponent for each session (A salts, B monitors, C unknown), differing by retune
    bB = rng.uniform(-0.55, -0.15)
    bC = bB + rng.choice([-1, 1]) * rng.uniform(0.25, 0.4)
    bC = float(np.clip(bC, -0.7, 0.0))
    if abs(bC - bB) < 0.25:
        bC = bB + 0.3 if bB < -0.35 else bB - 0.3
    P["beta"] = {"A": rng.uniform(-0.6, 0.0), "B": bB, "C": bC}
    P["beta_drift"] = {k: rng.uniform(-0.03, 0.03) for k in "ABC"}   # per day
    P["deplete"] = rng.uniform(1.5e-4, 3.5e-4)       # 1/s ionisation consumption
    P["xeno"] = int(rng.integers(2, 4))
    # source-pressure dependence of the mass bias: d(beta)/d ln(40Ar signal)
    P["beta_size"] = rng.choice([-1, 1]) * rng.uniform(0.07, 0.12)
    return P


def write(seed, out_dir, label="set"):
    rng = np.random.default_rng(seed)
    P = draw_params(rng)
    # ------------------------------------------------------------ irradiation
    t_irr = datetime(2026, 7, 1, 6, 0, tzinfo=timezone.utc) + timedelta(days=int(rng.integers(0, 60)),
                                                                         hours=int(rng.integers(0, 12)))
    d1 = float(rng.uniform(6, 12)); gap = float(rng.uniform(10, 40)); d2 = float(rng.uniform(6, 12))
    p1 = 1.0; p2 = float(rng.uniform(0.9, 1.1))
    segs = [(t_irr, t_irr + timedelta(hours=d1), p1),
            (t_irr + timedelta(hours=d1 + gap), t_irr + timedelta(hours=d1 + gap + d2), p2)]
    t_end = segs[-1][1]

    def J_at(h):
        x = (h - 30.0) / 30.0
        return P["J0"] * (1 + P["a1"] * x + P["a2"] * x * x)

    R_mon_of = lambda h: (math.exp(LAMBDA_40K * T_MONITOR_MA * 1e6) - 1) / J_at(h)
    R_unk = (math.exp(LAMBDA_40K * P["age_Ma"] * 1e6) - 1) / J_at(P["h_unknown"])

    session_start = {"A": t_end + timedelta(days=float(rng.uniform(8, 18))),
                     "B": t_end + timedelta(days=float(rng.uniform(24, 34))),
                     "C": t_end + timedelta(days=float(rng.uniform(42, 60)))}

    log = []
    files = {}
    counter = [0]
    air_count = [0]

    def beta_at(sess, t):
        days = (t - session_start[sess]).total_seconds() / 86400.0
        return P["beta"][sess] + P["beta_drift"][sess] * days

    def measure(true_amt, t, sess, n_cycles=N_CYCLES):
        """true_amt: amounts at inlet in fA (true isotope abundances). Returns csv text."""
        beta = beta_at(sess, t) + P["beta_size"] * math.log(sum(true_amt.values()) / 15000.0)
        base = float(rng.uniform(-1.5, 4.0))
        k0 = P["deplete"] * float(rng.uniform(0.9, 1.1))
        grow40 = float(rng.uniform(0.002, 0.006))       # fA/s outgassing ingrowth (atmospheric)
        lines = ["cycle,isotope,time_s,signal_fA"]
        for i in range(N_BASE):
            tt = -95.0 + 4.0 * i
            v = base + rng.normal(0, 0.035)
            lines.append(f"0,baseline,{tt:.1f},{v:.4f}")
        for c in range(1, n_cycles + 1):
            t0 = T_FIRST + (c - 1) * CYCLE_S
            for m in ISOS:
                tt = t0 + HOP_OFFSET[m] + float(rng.normal(0, 0.05))
                meas0 = true_amt[m] * (MASS[m] / MASS["Ar40"]) ** beta
                k = k0 * (1 + 0.008 * (MASS["Ar40"] - MASS[m]))
                g = 0.0
                if m == "Ar40":
                    g = grow40
                elif m == "Ar36":
                    g = grow40 / ATM_40_36 * (MASS["Ar36"] / MASS["Ar40"]) ** beta
                elif m == "Ar38":
                    g = grow40 / ATM_40_36 * ATM_38_36 * (MASS["Ar38"] / MASS["Ar40"]) ** beta
                I = meas0 * math.exp(-k * tt) + g * tt
                sd = math.sqrt(0.02 ** 2 + 1.6e-5 * abs(I) + (4e-5 * I) ** 2)
                v = I + base + rng.normal(0, sd)
                lines.append(f"{c},{m},{tt:.2f},{v:.4f}")
        return "\n".join(lines) + "\n"

    def atm(a40):
        a36 = a40 / ATM_40_36
        return {"Ar40": a40, "Ar39": 0.0, "Ar38": a36 * ATM_38_36, "Ar37": 0.0, "Ar36": a36}

    def add(*ds):
        out = {m: 0.0 for m in ISOS}
        for d in ds:
            for m in ISOS:
                out[m] += d.get(m, 0.0)
        return out

    def irradiated(k39, ca37, cl38, rad40, trap36, trapped_ratio, t):
        """amounts at inlet time t (fA, true abundances) of reactor-produced + natural argon."""
        F37 = decay_factor(L37, segs, t)
        F39 = decay_factor(L39, segs, t)
        a = {m: 0.0 for m in ISOS}
        a["Ar39"] = (k39 + P["f39ca"] * ca37) * F39
        a["Ar37"] = ca37 * F37
        a["Ar36"] = P["f36ca"] * ca37 + trap36
        a["Ar38"] = P["f38ca"] * ca37 + P["f38k"] * k39 + cl38 + trap36 * ATM_38_36
        a["Ar40"] = rad40 + P["f40k"] * k39 + trap36 * trapped_ratio
        return a

    def record(kind, material, height, extraction, temp, amt, sess, note=""):
        counter[0] += 1
        aid = f"AN{counter[0]:03d}"
        fname = f"analyses/{aid}.csv"
        body = measure(amt, seq_t[0], sess)
        hdr = [f"# analysis_id = {aid}", f"# kind = {kind}", f"# material = {material}",
               f"# extraction = {extraction}",
               f"# inlet_time = {iso(seq_t[0])}"]
        if temp is not None:
            hdr.append(f"# furnace_temperature_C = {temp}")
        files[fname] = "\n".join(hdr) + "\n" + body
        log.append({"analysis_id": aid, "file": fname, "kind": kind, "material": material,
                    "height_mm": "" if height is None else f"{height:.1f}",
                    "extraction": extraction, "temperature_C": "" if temp is None else str(temp),
                    "inlet_time": iso(seq_t[0])})

    def laser_blank_amt():
        return add(atm(P["laser_blank"] * float(rng.uniform(0.85, 1.15))))

    def furnace_blank_amt(T):
        b = P["blank_cold"] + P["blank_hot"] * math.exp((T - 1450.0) / P["blank_scale"])
        return add(atm(b * float(rng.uniform(0.96, 1.04))))

    def air_amt(shots):
        air_count[0] += 1
        a40 = 3100.0 * shots * (0.9995 ** air_count[0]) * float(rng.uniform(0.99, 1.01))
        return add(atm(a40), laser_blank_amt())

    shot_cycle = [1, 4, 16]

    def air(sess, minutes, shots=None):
        if shots is None:
            shots = shot_cycle[air_count[0] % 3]
        record("air", f"air pipette x{shots}", None, "pipette", None,
               air_amt(shots), sess)
        step(minutes)

    def air_trio(sess, minutes):
        for n in (1, 4, 16):
            air(sess, minutes, n)

    seq_t = [None]

    def step(minutes):
        seq_t[0] = seq_t[0] + timedelta(minutes=minutes * float(rng.uniform(0.92, 1.08)))

    # ------------------------------------------------------------ session A: salts
    seq_t[0] = session_start["A"]
    air_trio("A", 28)
    record("blank", "line blank", None, "laser", None, laser_blank_amt(), "A"); step(28)
    salt_heights = {"CaF2": round(float(rng.uniform(25, 35)), 1), "K-glass": round(float(rng.uniform(25, 35)), 1)}
    for i in range(3):
        t = seq_t[0]
        ca = float(rng.uniform(4.5e4, 6.5e4))
        a = irradiated(0.0, ca, 0.0, 0.0, 0.0, ATM_40_36, t)
        a = add(a, atm(float(rng.uniform(120, 320))), laser_blank_amt())
        record("caf2", "CaF2", salt_heights["CaF2"], "laser", None, a, "A"); step(28)
        t = seq_t[0]
        k = float(rng.uniform(1.0e4, 1.6e4))
        a = irradiated(k, 0.0, 0.0, 0.0, 0.0, ATM_40_36, t)
        a = add(a, atm(float(rng.uniform(15, 50))), laser_blank_amt())
        record("kglass", "K-glass", salt_heights["K-glass"], "laser", None, a, "A"); step(28)
        if i == 1:
            record("blank", "line blank", None, "laser", None, laser_blank_amt(), "A"); step(28)
    record("blank", "line blank", None, "laser", None, laser_blank_amt(), "A"); step(28)
    air_trio("A", 28)

    # ------------------------------------------------------------ session B: monitors
    seq_t[0] = session_start["B"]
    air_trio("B", 25)
    record("blank", "line blank", None, "laser", None, laser_blank_amt(), "B"); step(25)
    grains = [(h, g) for h in MON_HEIGHTS for g in range(GRAINS_PER_HEIGHT)]
    order = list(rng.permutation(len(grains)))
    xeno_idx = set(int(i) for i in rng.choice(len(grains), size=P["xeno"], replace=False))
    for n, gi in enumerate(order):
        h, _ = grains[gi]
        t = seq_t[0]
        k39 = float(rng.uniform(3000, 7000))
        R = R_mon_of(h)
        if gi in xeno_idx:
            R *= 1 + float(rng.uniform(0.05, 0.14))
        rad = R * k39
        f_atm = float(rng.uniform(0.005, 0.03))
        trap36 = rad * f_atm / ATM_40_36
        a = irradiated(k39, 0.012 * k39 * float(rng.uniform(0.7, 1.3)), 0.002 * k39, rad, trap36, ATM_40_36, t)
        a = add(a, laser_blank_amt())
        record("monitor", "FCs sanidine", h, "laser", None, a, "B"); step(25)
        if (n + 1) % 5 == 0:
            record("blank", "line blank", None, "laser", None, laser_blank_amt(), "B"); step(25)
        if (n + 1) % 7 == 0 and n + 1 < len(order):
            air("B", 25)
    record("blank", "line blank", None, "laser", None, laser_blank_amt(), "B"); step(25)
    air_trio("B", 25)

    # ------------------------------------------------------------ session C: furnace step heating
    seq_t[0] = session_start["C"]
    air_trio("C", 40)
    blank_order = list(BLANK_T)
    for T in blank_order:
        record("blank", "furnace blank", None, "furnace", T, furnace_blank_amt(T), "C"); step(40)
    k39_steps = P["gas_scale"] / R_unk * K39_W / K39_W.sum() * rng.uniform(0.9, 1.1, len(K39_W))
    ca_steps = P["ca_main"] * CA_SHAPE * rng.uniform(0.95, 1.05, len(K39_W))
    rf = np.clip(RAD_FRAC * rng.uniform(0.97, 1.03, len(K39_W)), 0.2, 0.975)
    for i, T in enumerate(STEP_T):
        t = seq_t[0]
        k39 = float(k39_steps[i])
        rad = R_unk * k39
        trap40 = rad * (1 - rf[i]) / rf[i]
        trap36 = trap40 / P["trapped"]
        a = irradiated(k39, float(ca_steps[i]) * k39, P["cl38"] * k39, rad, trap36, P["trapped"], t)
        a = add(a, furnace_blank_amt(T))
        record("unknown", "hornblende HB-7", P["h_unknown"], "furnace", T, a, "C"); step(40)
        if (i + 1) % 3 == 0 and i + 1 < len(STEP_T):
            air("C", 40)
    for T in reversed(blank_order):
        record("blank", "furnace blank", None, "furnace", T, furnace_blank_amt(T), "C"); step(40)
    air_trio("C", 40)

    # ------------------------------------------------------------ write
    os.makedirs(os.path.join(out_dir, "analyses"), exist_ok=True)
    for rel, text in files.items():
        with open(os.path.join(out_dir, rel), "w", newline="") as fh:
            fh.write(text)
    with open(os.path.join(out_dir, "run_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(log)
    irr = {"irradiation_segments": [{"start": iso(s), "end": iso(e), "relative_power": round(p, 4)}
                                    for (s, e, p) in segs],
           "can": "single aluminium can, all packages on its axis; height_mm is the height of a package above the can floor",
           "monitor_heights_mm": list(MON_HEIGHTS)}
    with open(os.path.join(out_dir, "irradiation.json"), "w") as fh:
        json.dump(irr, fh, indent=2)
        fh.write("\n")
    consts = {"lambda_40K_total_per_yr": LAMBDA_40K,
              "monitor_material": "FCs sanidine", "monitor_age_Ma": T_MONITOR_MA,
              "half_life_37Ar_days": HALF_37_D, "half_life_39Ar_years": HALF_39_YR,
              "atmospheric_40Ar_36Ar": ATM_40_36, "atmospheric_38Ar_36Ar": ATM_38_36,
              "isotope_mass_u": {"Ar36": MASS["Ar36"], "Ar37": MASS["Ar37"], "Ar38": MASS["Ar38"],
                                 "Ar39": MASS["Ar39"], "Ar40": MASS["Ar40"]}}
    with open(os.path.join(out_dir, "constants.json"), "w") as fh:
        json.dump(consts, fh, indent=2)
        fh.write("\n")
    truth = {"J": J_at(P["h_unknown"]), "age_Ma": P["age_Ma"], "trapped_40Ar_36Ar": P["trapped"]}
    return truth, P


SETS = {"shipped": 16, "H1": 5, "H2": 10, "H3": 25}


def build_all(task_dir):
    import shutil, hashlib, tempfile
    env_data = os.path.join(task_dir, "environment", "data")
    cases = os.path.join(task_dir, "tests", "cases")
    os.makedirs(cases, exist_ok=True)
    truth_all = {}
    for name, seed in SETS.items():
        tmp = tempfile.mkdtemp()
        truth, P = write(seed, tmp)
        truth_all[name] = truth
        packed = {}
        for root, dirs, fs in os.walk(tmp):
            for f in fs:
                p = os.path.join(root, f)
                packed[os.path.relpath(p, tmp)] = open(p).read()
        with open(os.path.join(cases, f"case_{name}.json"), "w") as fh:
            json.dump({"files": dict(sorted(packed.items()))}, fh)
        if name == "shipped":
            shutil.rmtree(env_data, ignore_errors=True)
            shutil.copytree(tmp, env_data)
        shutil.rmtree(tmp)
    return truth_all


if __name__ == "__main__":
    if sys.argv[1] == "--all":
        t = build_all(sys.argv[2])
        print(json.dumps(t, indent=2))
    else:
        truth, P = write(int(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "set")
        print(json.dumps({"truth": truth, "params": P}, indent=2, default=str))
