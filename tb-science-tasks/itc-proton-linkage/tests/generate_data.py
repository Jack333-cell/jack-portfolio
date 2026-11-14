"""Forward model that writes the raw ITC data sets of the itc-proton-linkage task.

Not run by the verifier. `python3 generate_data.py --all TASK_DIR` writes environment/data (the shipped
set), tests/cases/case_<set>.json (shipped, H1, H2, H3), tests/shipped_sha256.txt and
tests/expected.json (true values and tolerances).

Physics (all constants invented, magnitudes typical of a power-compensation microcalorimeter):
  * overfilled cell of V0 = 200.0 uL: every injected volume element pushes out an equal volume of the
    current cell solution into the inactive neck; the injection is integrated in sub-steps of 0.005 uL;
  * equilibria P + L <-> PL (Kd, same in every buffer) and 2 L <-> D (Kdim, the dimer does not bind);
  * observed binding enthalpy dH_obs = dH_bind + nH * dH_ion(buffer);
  * enthalpy content of a solution, relative to free monomeric ligand: h = dH_obs [PL] + dH_dim [D];
  * an injection heat proportional to the injected volume (q_mech per uL);
  * the first 0.4 uL injection carries ligand depleted by diffusion from the syringe tip;
  * heat flows into the instrument through a mixing stage (single exponential, injections only) and a
    two-exponential instrument response; the DP channel carries a per-run gain error, a drifting
    baseline and white noise.
"""
import json, os, sys
import numpy as np
from scipy.optimize import brentq

V0 = 200.0                   # uL
KDIM_UM = 250.0              # dimer dissociation constant, uM
DH_DIM = -7.0                # kcal per mol dimer formed
Q_MECH = -0.06               # ucal per uL injected (heat absorbed; negative = released)
BUFFERS = {"phosphate": 0.86, "HEPES": 4.88, "Tris": 11.34}   # ionisation enthalpy, kcal/mol, 25 C
DT = 0.1                     # internal time step, s
RATE = 0.5                   # injection rate, uL/s
PULSE_STARTS = (150.0, 400.0, 650.0)
PULSE_DUR = 10.0
PULSE_UCAL = 5.000
FIRST_INJ = 900.0
SPACING = 110.0
VOLS = [0.4] + [2.0] * 19
TAIL = 400.0


def free_ligand(Pt, Lt, Kd):
    if Lt <= 0:
        return 0.0
    f = lambda L: L + Pt * L / (Kd + L) + 2.0 * L * L / KDIM_UM - Lt
    return brentq(f, 0.0, Lt, xtol=1e-14, rtol=1e-14, maxiter=500)


def enthalpy_density(Pt, Lt, Kd, dH_obs):
    """Enthalpy content (kcal/mol x uM) relative to free monomeric ligand and free protein."""
    L = free_ligand(Pt, Lt, Kd)
    PL = Pt * L / (Kd + L)
    D = L * L / KDIM_UM
    return dH_obs * PL + DH_DIM * D


def heat_events(Pt0, Ls, Kd, dH_obs, first_frac):
    """Heat absorbed (ucal) per sub-step for every injection, with sub-step times."""
    times, heats = [], []
    Pt, Lt = Pt0, 0.0
    h_cell = enthalpy_density(Pt, Lt, Kd, dH_obs)
    for k, v in enumerate(VOLS):
        t0 = FIRST_INJ + k * SPACING
        n = int(round(v / 0.005))
        dv = v / n
        Lsyr = Ls * (first_frac if k == 0 else 1.0)
        h_syr = enthalpy_density(0.0, Lsyr, Kd, dH_obs)
        for j in range(n):
            # displaced volume leaves with the current composition, injected volume mixes in
            Pt_new = (Pt * (V0 - dv)) / V0
            Lt_new = (Lt * (V0 - dv) + Lsyr * dv) / V0
            h_new = enthalpy_density(Pt_new, Lt_new, Kd, dH_obs)
            dH = V0 * h_new - ((V0 - dv) * h_cell + dv * h_syr)      # kcal/mol * uM * uL = 1e-3 ucal
            q = dH * 1e-3 + Q_MECH * dv
            times.append(t0 + (j + 0.5) * dv / RATE)
            heats.append(q)
            Pt, Lt, h_cell = Pt_new, Lt_new, h_new
    return np.array(times), np.array(heats)


def exp_kernel(tau, n):
    t = np.arange(n) * DT
    k = np.exp(-t / tau)
    return k / k.sum()


def response_kernel(tau1, tau2, w1, n):
    return w1 * exp_kernel(tau1, n) + (1 - w1) * exp_kernel(tau2, n)


def smooth_noise(rng, t, amp, min_period):
    out = np.zeros_like(t)
    T = t[-1] - t[0]
    for _ in range(12):
        per = rng.uniform(min_period, 3 * T)
        out += rng.normal() * np.sin(2 * np.pi * t / per + rng.uniform(0, 2 * np.pi))
    return amp * out / np.sqrt(12 / 2)


def make_run(rng, kind, buffer, P_total, act, Ls, Kd, dH_bind, nH):
    dH_obs = dH_bind + nH * BUFFERS[buffer]
    t_end = FIRST_INJ + (len(VOLS) - 1) * SPACING + TAIL
    nt = int(round(t_end / DT)) + 1
    tgrid = np.arange(nt) * DT
    first_frac = rng.uniform(0.3, 0.8)
    Pt = P_total * act if kind == "titration" else 0.0
    ti, qi = heat_events(Pt, Ls, Kd, dH_obs, first_frac)
    inj = np.zeros(nt)
    np.add.at(inj, np.minimum((ti / DT).astype(int), nt - 1), qi / DT)       # ucal/s
    tau_mix = rng.uniform(2.0, 4.0)
    mixk = exp_kernel(tau_mix, int(40 * tau_mix / DT))
    inj = np.convolve(inj, mixk)[:nt]
    heater = np.zeros(nt)
    for s in PULSE_STARTS:
        heater[(tgrid >= s) & (tgrid < s + PULSE_DUR)] = -PULSE_UCAL / PULSE_DUR
    tau1, tau2, w1 = rng.uniform(28.0, 40.0), rng.uniform(3.0, 6.0), rng.uniform(0.70, 0.85)
    rk = response_kernel(tau1, tau2, w1, int(12 * tau1 / DT))
    signal = np.convolve(inj + heater, rk)[:nt]
    gain = rng.uniform(1.05, 1.12) ** rng.choice([-1.0, 1.0])
    base = rng.uniform(-0.05, 0.05) + rng.uniform(-4e-6, 4e-6) * tgrid \
        + smooth_noise(rng, tgrid, rng.uniform(0.0005, 0.0010), 1500.0)
    dp = gain * signal + base
    ts = np.arange(0, int(t_end) + 1)
    idx = np.round(ts / DT).astype(int)
    dp_s = dp[idx] + rng.normal(0, 0.0006, ts.size)
    hdr = {
        "kind": kind,
        "buffer": buffer,
        "buffer_pH": "7.40",
        "temperature_C": "25.0",
        "cell_volume_uL": "200.0",
        "cell_protein_uM": f"{P_total:.3f}" if kind == "titration" else "0.000",
        "syringe_ligand_uM": f"{Ls:.2f}",
        "calibration_pulse_ucal": f"{PULSE_UCAL:.3f}",
        "calibration_pulse_starts_s": ",".join(f"{s:.0f}" for s in PULSE_STARTS),
        "calibration_pulse_duration_s": f"{PULSE_DUR:.0f}",
        "injection_starts_s": ",".join(f"{FIRST_INJ + k * SPACING:.0f}" for k in range(len(VOLS))),
        "injection_volumes_uL": ",".join(f"{v:.1f}" for v in VOLS),
        "injection_rate_uL_per_s": f"{RATE:.1f}",
        "dp_unit": "ucal/s (factory calibration)",
        "sampling_s": "1",
    }
    lines = [f"# {k} = {v}" for k, v in hdr.items()] + ["time_s,dp_ucal_per_s"]
    lines += [f"{int(t)},{v:.6f}" for t, v in zip(ts, dp_s)]
    edges = np.array([FIRST_INJ + k * SPACING for k in range(len(VOLS))] + [1e9])
    q_true = [float(qi[(ti >= a) & (ti < b)].sum()) for a, b in zip(edges[:-1], edges[1:])]
    hidden = dict(q_true=q_true, gain=gain, tau1=tau1, tau2=tau2, w1=w1, tau_mix=tau_mix, first_frac=first_frac,
                  active_fraction=act if kind == "titration" else None, dH_obs=dH_obs)
    return "\n".join(lines) + "\n", hidden


def draw_truth(rng):
    while True:
        Kd = float(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
        dH = float(rng.uniform(-11.0, -4.0))
        nH = float(rng.uniform(-0.5, 1.2))
        obs = [dH + nH * v for v in BUFFERS.values()]
        if min(abs(o) for o in obs) >= 2.5:
            return Kd, dH, nH


def write(seed, outdir, truth=None):
    rng = np.random.default_rng(seed)
    if truth is None:
        Kd, dH, nH = draw_truth(rng)
    else:
        Kd, dH, nH = truth
    os.makedirs(os.path.join(outdir, "runs"), exist_ok=True)
    index = ["run_file,kind,buffer"]
    hidden = {}
    for buf in BUFFERS:
        act = rng.uniform(0.80, 0.97)
        P_total = rng.uniform(22.0, 28.0)
        for kind in ("blank", "titration"):
            Ls = rng.uniform(240.0, 260.0)
            text, h = make_run(rng, kind, buf, P_total, act, Ls, Kd, dH, nH)
            name = f"{'B' if kind == 'blank' else 'T'}_{buf}.csv"
            with open(os.path.join(outdir, "runs", name), "w") as fh:
                fh.write(text)
            index.append(f"runs/{name},{kind},{buf}")
            hidden[name] = h
    with open(os.path.join(outdir, "runs.csv"), "w") as fh:
        fh.write("\n".join(index) + "\n")
    with open(os.path.join(outdir, "buffers.csv"), "w") as fh:
        fh.write("buffer,pH,ionization_enthalpy_kcal_per_mol\n")
        for b, v in BUFFERS.items():
            fh.write(f"{b},7.40,{v:.2f}\n")
    t = {"Kd_uM": Kd, "dH_bind_kcal_per_mol": dH, "n_protons": nH}
    return t, hidden


SETS = {"shipped": 20261110, "H1": 7101, "H2": 7102, "H3": 7103}
TOL = {"Kd_rel": 0.07, "dH_abs_kcal_per_mol": 0.10, "nH_abs": 0.03}


def build_all(task_dir):
    """Write environment/data (shipped set), tests/cases/case_<set>.json for all four graded sets,
    tests/shipped_sha256.txt and tests/expected.json."""
    import hashlib, shutil, tempfile
    truth = {}
    cases = os.path.join(task_dir, "tests", "cases")
    os.makedirs(cases, exist_ok=True)
    for name, seed in SETS.items():
        out = os.path.join(task_dir, "environment", "data") if name == "shipped" else tempfile.mkdtemp()
        shutil.rmtree(out, ignore_errors=True)
        t, _ = write(seed, out)
        truth[name] = t
        files = {}
        for dp, ds, fs in os.walk(out):
            for f in fs:
                p = os.path.join(dp, f)
                files[os.path.relpath(p, out)] = open(p).read()
        with open(os.path.join(cases, f"case_{name}.json"), "w") as fh:
            json.dump({"files": dict(sorted(files.items()))}, fh)
        if name == "shipped":
            h = hashlib.sha256()
            for root, dirs, fs in os.walk(out):
                dirs.sort()
                for f in sorted(fs):
                    p = os.path.join(root, f)
                    h.update(os.path.relpath(p, out).encode())
                    h.update(open(p, "rb").read())
            with open(os.path.join(task_dir, "tests", "shipped_sha256.txt"), "w") as fh:
                fh.write(h.hexdigest() + "\n")
        else:
            shutil.rmtree(out)
    with open(os.path.join(task_dir, "tests", "expected.json"), "w") as fh:
        json.dump({"truth": truth, "tolerance": TOL}, fh, indent=2)
    return truth


if __name__ == "__main__":
    if sys.argv[1] == "--all":
        print(json.dumps(build_all(sys.argv[2]), indent=2))
    else:
        seed, out = int(sys.argv[1]), sys.argv[2]
        t, h = write(seed, out)
        print(json.dumps(t))
