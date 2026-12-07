"""Build the thermogravimetry data sets of the tga-char-lifetime task. Not run by the verifier.

usage: generate_data.py OUT_DIR [SEED]          (one lot; prints its true values as JSON)
       generate_data.py --all TASK_DIR          (shipped lot into environment/data, expected.json)

Lot directory contents (same names as /app/data):
  runs.csv              index of the runs: file, kind, heating program
  runs/*.csv            raw exports: time / min, thermocouple temperature / degC, balance reading / mg
  curie_certificate.txt transition temperatures of the three magnetic reference alloys
  lot_info.txt          material lot, ash content by combustion (sample masses as weighed are in the run headers)

Physics in the data
- Material: dry organic matter decomposes through a native -> active step without mass change,
  followed by two competing first-order steps of the active material: one releases volatiles
  only, the other gives char (mass fraction nu of the reacting material) plus gas. Arrhenius rate
  constants, parameterised by ln k at 573.15 K and the activation energy. Mineral ash is inert;
  the char is stable to 650 degC. Moisture leaves by a first-order drying step (low E).
- Sample temperature: first-order lag behind the thermocouple, dTs/dt = (Ttc + delta(T) - Ts)/tau(T),
  with tau and delta linear in temperature.
- Balance: buoyancy B (1 - 303.15/T[K]) relative to the tare at 30 degC (blank B within 1 %),
  constant run offset, slow drift, white noise 0.4 ug, 0.1 ug resolution.
- Curie runs: three alloys, apparent mass steps (logistic in sample temperature, width ~0.7 K)
  centred on the certified transition temperature.
"""
import json
import math
import os
import sys

import numpy as np

R = 8.314462618
TREF = 573.15
RATES = (1, 2, 5, 10, 20)                  # K/min
ISO = (275.0, 295.0)                        # degC, isothermal hold temperatures
CURIE = {"alloy A": 163.0, "alloy B": 354.4, "alloy C": 596.0}
T_PRED = 250.0                              # degC, prediction temperature
DT_FINE = 0.005                             # min


# ----------------------------------------------------------------------------- programs
def ramp_program(beta):
    """Segments (kind, T_start, T_end, rate_or_duration). 30 degC 10 min, beta to 650, 650 degC 10 min."""
    return [("hold", 30.0, 30.0, 10.0), ("ramp", 30.0, 650.0, float(beta)), ("hold", 650.0, 650.0, 10.0)]


def iso_program(T, hold):
    return [("hold", 30.0, 30.0, 10.0), ("ramp", 30.0, 110.0, 10.0), ("hold", 110.0, 110.0, 30.0),
            ("ramp", 110.0, T, 20.0), ("hold", T, T, float(hold))]


def program_text(prog):
    out = []
    for kind, a, b, r in prog:
        out.append(f"{a:g} degC {r:g} min" if kind == "hold" else f"{a:g} to {b:g} degC at {r:g} K/min")
    return "; ".join(out)


def program_temperature(prog, t):
    """Programmed temperature at times t (min)."""
    t = np.asarray(t, float)
    T = np.full_like(t, prog[-1][2])
    t0 = 0.0
    done = np.zeros(t.shape, bool)
    for kind, a, b, r in prog:
        dur = r if kind == "hold" else (b - a) / r
        m = (~done) & (t <= t0 + dur)
        T[m] = a if kind == "hold" else a + r * (t[m] - t0)
        done |= m
        t0 += dur
    return T


def program_duration(prog):
    return sum(r if k == "hold" else (b - a) / r for k, a, b, r in prog)


# ----------------------------------------------------------------------------- kinetics
def rates(P, TK):
    inv = 1.0 / TK - 1.0 / TREF
    ki = np.exp(P["lnki"] - P["Ei"] * 1e3 / R * inv)
    kv = np.exp(P["lnkv"] - P["Ev"] * 1e3 / R * inv)
    kc = np.exp(P["lnkc"] - P["Ec"] * 1e3 / R * inv)
    return ki, kv, kc


def step_exact(S, A, C, a, b, c, dt):
    """Exact update of S' = -a S, A' = a S - b A, C' = c A over dt at constant rates."""
    ea, eb = math.exp(-a * dt), math.exp(-b * dt)
    ia = (1 - ea) / a if a * dt > 1e-12 else dt
    ib = (1 - eb) / b if b * dt > 1e-12 else dt
    if abs(b - a) > 1e-9 * max(a, b, 1e-30):
        g = a / (b - a)
        A1 = A * eb + S * g * (ea - eb)
        C1 = C + c * (A * ib + S * g * (ia - ib))
    else:
        A1 = A * eb + S * a * dt * ea
        C1 = C + c * (A * ib + S * a * (ib - dt * eb) / b) if b * dt > 1e-12 else C + c * (A * dt + S * a * dt * dt / 2)
    return S * ea, A1, C1


def organic_history(P, TsC, dt):
    """Organic fraction remaining (S + A + nu C) on a uniform grid of sample temperatures."""
    TK = TsC + 273.15
    ki, kv, kc = rates(P, TK)
    S, A, C = 1.0, 0.0, 0.0
    out = np.empty(len(TsC))
    out[0] = 1.0
    for j in range(1, len(TsC)):
        S, A, C = step_exact(S, A, C, 0.5 * (ki[j - 1] + ki[j]), 0.5 * (kv[j - 1] + kv[j] + kc[j - 1] + kc[j]),
                             0.5 * (kc[j - 1] + kc[j]), dt)
        out[j] = S + A + P["nu"] * C
    return out


def predictions(P):
    """True values of the graded predictions (sample at exactly the stated temperatures, dry unreacted start)."""
    ash = P["ash"]
    # isothermal 250 degC
    TK = T_PRED + 273.15
    ki, kv, kc = rates(P, TK)
    dt = 0.5
    t = np.arange(0, 24 * 60 * 40 + dt, dt)          # up to 40 days
    o = organic_history(P, np.full(len(t), T_PRED), dt)
    m = 100 * (ash + (1 - ash) * o)
    i24 = int(round(24 * 60 / dt))
    j = np.nonzero(m <= 95.0)[0]
    assert len(j), "t95 beyond 40 days"
    j = j[0]
    t95 = t[j - 1] + (m[j - 1] - 95.0) / (m[j - 1] - m[j]) * dt
    lim = 100 * (ash + (1 - ash) * P["nu"] * kc / (kc + kv))
    # ideal 50 K/min ramp 30 -> 600 degC, residue at 600 degC
    dt2 = 0.002
    t2 = np.arange(0, 570 / 50 + dt2 / 2, dt2)
    o2 = organic_history(P, 30 + 50 * t2, dt2)
    res50 = 100 * (ash + (1 - ash) * o2[-1])
    return {"t95_250C_h": float(t95 / 60), "mass_24h_250C_percent": float(m[i24]),
            "residue_limit_250C_percent": float(lim), "residue_50Kmin_percent": float(res50)}


# ----------------------------------------------------------------------------- instrument
def sample_temperature(P, Ttc, dt):
    """First-order lag of the sample behind the thermocouple (T-dependent tau, offset)."""
    Ts = np.empty_like(Ttc)
    Ts[0] = Ttc[0] + delta(P, Ttc[0])
    for j in range(1, len(Ttc)):
        Tm = 0.5 * (Ttc[j] + Ttc[j - 1])
        tau = tau_of(P, Ts[j - 1])
        target = Tm + delta(P, Tm)
        Ts[j] = target + (Ts[j - 1] - target) * math.exp(-dt / tau)
    return Ts


def tau_of(P, T):
    return P["tau0"] * (1.0 + P["tau1"] * (T - 300.0) / 300.0)


def delta(P, T):
    return P["d0"] + P["d1"] * (T - 300.0) / 300.0


def buoyancy(B, TtcC):
    return B * (1.0 - 303.15 / (TtcC + 273.15))


def write_run(path, header, t, T, m):
    with open(path, "w") as fh:
        for h in header:
            fh.write(f"# {h}\n")
        fh.write("time_min,temperature_C,mass_mg\n")
        for a, b, c in zip(t, T, m):
            fh.write(f"{a:.3f},{b:.2f},{c:.4f}\n")


def make_lot(out, seed, **kw):
    rng = np.random.default_rng(seed)
    P = dict(
        lnki=rng.uniform(-3.0, -1.5), Ei=rng.uniform(220, 255),
        lnkv=rng.uniform(-4.6, -3.6), Ev=rng.uniform(185, 215),
        lnkc=rng.uniform(-5.3, -4.3), Ec=rng.uniform(135, 165),
        nu=rng.uniform(0.28, 0.48), ash=rng.uniform(0.006, 0.03), moist=rng.uniform(0.03, 0.07),
        Ew=42.0, lnkw=math.log(0.3) + 42e3 / R * (1 / 353.15 - 1 / TREF),
        tau0=rng.uniform(0.28, 0.42), tau1=rng.uniform(-0.30, -0.15),
        d0=rng.uniform(-2.0, 0.5), d1=rng.uniform(-1.0, 1.0),
        B=rng.uniform(0.10, 0.14), lot=f"P-{int(rng.integers(100, 999))}",
    )
    P.update(kw)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    index = []
    weighed = {}

    def run(name, kind, prog, mass_fn, Bfac, sample_mass=None, noise=0.0004):
        dur = program_duration(prog)
        tf = np.arange(0.0, dur + DT_FINE / 2, DT_FINE)
        Tprog = program_temperature(prog, tf)
        Ttc = Tprog + 0.15 * np.sin(2 * np.pi * tf / 1.7 + rng.uniform(0, 6.3)) * (Tprog > 60) * 0.3
        Ts = sample_temperature(P, Ttc, DT_FINE)
        mtrue = mass_fn(tf, Ts)
        off = rng.normal(0, 0.003)
        drift = np.cumsum(rng.normal(0, 0.0005 * math.sqrt(DT_FINE / 60), len(tf)))
        reading = mtrue + buoyancy(P["B"] * Bfac, Ttc) + off + drift
        # export grid: about 0.25 K per point on ramps, at most 0.1 min
        beta_max = max([r for k, a, b, r in prog if k == "ramp"])
        dte = min(0.1, round(0.25 / beta_max, 4))
        step = max(1, int(round(dte / DT_FINE)))
        sel = np.arange(0, len(tf), step)
        T_out = Ttc[sel] + rng.normal(0, 0.03, len(sel))
        m_out = np.round(reading[sel] + rng.normal(0, noise, len(sel)), 4)
        header = [f"Run: {name}", f"Kind: {kind}", f"Program: {program_text(prog)}",
                  "Atmosphere: nitrogen 50 mL/min; open alumina crucible 70 uL",
                  "Columns: time / min; thermocouple temperature / degC; balance reading / mg (tared with the empty crucible at start)"]
        if sample_mass is not None:
            header.insert(2, f"Sample mass as weighed / mg: {sample_mass:.4f}")
        write_run(os.path.join(out, "runs", name + ".csv"), header, tf[sel], T_out, m_out)
        index.append((name + ".csv", kind, program_text(prog)))

    def sample_fn(m0):
        mdry = m0 * (1 - P["moist"])
        kw_ = lambda TK: np.exp(P["lnkw"] - P["Ew"] * 1e3 / R * (1 / TK - 1 / TREF))

        def f(tf, Ts):
            o = organic_history(P, Ts, DT_FINE)
            k = kw_(Ts + 273.15)
            W = m0 * P["moist"] * np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * DT_FINE)]))
            return mdry * (P["ash"] + (1 - P["ash"]) * o) + W
        return f

    zero = lambda tf, Ts: np.zeros_like(tf)
    progs = {f"{b:02d}Kmin": ramp_program(b) for b in RATES}
    progs.update({f"iso{int(T)}": iso_program(T, 360.0 if T < 285 else 240.0) for T in ISO})
    for tag, prog in progs.items():
        run(f"blank_{tag}", "blank", prog, zero, 1 + rng.normal(0, 0.008))
    for b in RATES:
        steps = {k: rng.uniform(0.04, 0.12) * rng.choice([-1, 1]) for k in CURIE}
        w = {k: rng.uniform(0.5, 0.9) for k in CURIE}
        prog = ramp_program(b)
        fn = lambda tf, Ts, steps=steps, w=w: sum(steps[k] * (1 / (1 + np.exp(-(Ts - CURIE[k]) / w[k]))) for k in CURIE)
        run(f"curie_{b:02d}Kmin", "curie", prog, fn, 1 + rng.normal(0, 0.008))
    for tag, prog in progs.items():
        m0 = float(rng.uniform(4.6, 5.4))
        weighed[tag] = m0
        run(f"sample_{tag}", "sample", prog, sample_fn(m0), 1 + rng.normal(0, 0.008), sample_mass=m0)

    with open(os.path.join(out, "runs.csv"), "w") as fh:
        fh.write("file,kind,program\n")
        for f, k, p in sorted(index):
            fh.write(f'{f},{k},"{p}"\n')
    with open(os.path.join(out, "curie_certificate.txt"), "w") as fh:
        fh.write("Magnetic reference alloys for thermogravimetric temperature calibration\n")
        fh.write("Transition temperature = temperature at the midpoint of the apparent mass step, in degC\n")
        for k, v in CURIE.items():
            fh.write(f"{k}: {v:.1f}\n")
    with open(os.path.join(out, "lot_info.txt"), "w") as fh:
        fh.write(f"Material lot: {P['lot']}\n")
        fh.write(f"Ash content (combustion in air at 750 degC, dry basis) / %: {100 * P['ash']:.2f}\n")
    truth = predictions(P)
    truth["_params"] = {k: (float(v) if not isinstance(v, str) else v) for k, v in P.items()}
    return truth


HELDOUT = {"H1": dict(seed=56), "H2": dict(seed=214), "H3": dict(seed=18)}
SHIPPED_SEED = 20261111

if __name__ == "__main__":
    if sys.argv[1] == "--all":
        task = sys.argv[2]
        tr = make_lot(os.path.join(task, "environment", "data"), SHIPPED_SEED)
        print(json.dumps(tr, indent=1))
    else:
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else SHIPPED_SEED
        print(json.dumps(make_lot(sys.argv[1], seed), indent=1))
