"""Data generator for one single-particle ICP-MS measurement day (gold nanoparticles).

The ion stream is generated ion by ion: dissolved-gold ions arrive as a stationary Poisson
process; every particle arrives at a uniformly random time, yields a Poisson number of detected
ions whose mean is proportional to its mass times a log-normal particle-to-particle factor, and
spreads them in time as a Gaussian ion cloud. A non-paralyzable dead time acts on the merged
stream, and the surviving ions are binned into dwell times.

python3 generate_data.py SEED OUT_DIR       -> writes one data set, prints the truth
python3 generate_data.py --all TASK_DIR     -> rebuilds environment/data and tests/cases/*
"""
import json, math, os, sys

import numpy as np

DWELL_US = 100.0
DEAD_NS = 35.0
T_PARTICLE_S = 60.0
T_IONIC_S = 10.0
RHO_AU = 19.32                      # g/cm3
STANDARDS = (0.0, 0.25, 0.5, 1.0, 2.0)   # ug/L dissolved Au
REF_D_NM, REF_SD_NM = 60.0, 2.4          # certified reference: normal number distribution


def mass_fg(d_nm):
    r_cm = 0.5 * np.asarray(d_nm) * 1e-7
    return RHO_AU * 4.0 / 3.0 * math.pi * r_cm ** 3 * 1e15


def dead_time(t, tau):
    """Non-paralyzable dead time on sorted arrival times t (s)."""
    keep = np.ones(len(t), bool)
    gap = np.diff(t)
    # ions closer than tau to their predecessor need the sequential rule; the rest survive if
    # their predecessor survived or is far enough back, so loop only over the clustered runs
    idx = np.nonzero(gap < tau)[0] + 1
    tl = t.tolist()
    for i in idx.tolist():
        # find the last kept ion before i: walk back from i-1
        j = i - 1
        while not keep[j]:
            j -= 1
        if tl[i] - tl[j] < tau:
            keep[i] = False
    return keep


def stream(rng, T, bg_cps, n_particles_rate, diam_sampler, K, sJ, sig_c):
    """Return dwell counts and the list of particle diameters actually generated."""
    nb = rng.poisson(bg_cps * T)
    tb = rng.uniform(0, T, nb)
    npart = rng.poisson(n_particles_rate * T)
    t0 = rng.uniform(0, T, npart)
    d = diam_sampler(npart) if npart else np.zeros(0)
    mu = K * mass_fg(d) * np.exp(rng.normal(-0.5 * sJ ** 2, sJ, npart))
    ni = rng.poisson(mu)
    tp = np.repeat(t0, ni) + rng.normal(0, sig_c, ni.sum())
    t = np.concatenate([tb, tp])
    t = t[(t >= 0) & (t < T)]
    t.sort()
    keep = dead_time(t, DEAD_NS * 1e-9)
    t = t[keep]
    nd = int(round(T / (DWELL_US * 1e-6)))
    counts = np.bincount((t / (DWELL_US * 1e-6)).astype(np.int64), minlength=nd)[:nd]
    return counts, d


def write_run(path, header, counts):
    with open(path, "w") as fh:
        for k, v in header.items():
            fh.write(f"# {k} = {v}\n")
        fh.write("counts\n")
        fh.write("\n".join(map(str, counts.tolist())))
        fh.write("\n")


def draw(rng):
    P = {}
    P["sig_c_us"] = rng.uniform(70.0, 110.0)
    P["K_per_fg"] = rng.uniform(410.0, 730.0)
    P["sJ"] = rng.uniform(0.06, 0.14)
    P["eta"] = rng.uniform(0.04, 0.09)
    P["flow_mL_min"] = round(float(rng.uniform(0.30, 0.40)), 3)
    P["median_nm"] = rng.uniform(32.0, 45.0)
    P["sigma_g"] = rng.uniform(1.25, 1.45)
    P["dissolved_meas_ugL"] = rng.uniform(0.03, 0.15)
    P["rate_sample"] = rng.uniform(300.0, 450.0)          # particles/s reaching the plasma
    P["rate_ref"] = rng.uniform(40.0, 70.0)
    P["blank_ugL"] = rng.uniform(0.001, 0.006)
    P["dilution"] = int(rng.choice([1000, 2000, 5000]))
    return P


def write(seed, out):
    rng = np.random.default_rng(seed)
    P = draw(rng)
    q_mL_s = P["flow_mL_min"] / 60.0
    K = P["K_per_fg"]
    sig_c = P["sig_c_us"] * 1e-6
    # dissolved: fg/s reaching plasma = C[ug/L] * 1e6 fg/mL * q * eta ; counts/s = K * that
    S = K * 1e6 * q_mL_s * P["eta"]              # cps per ug/L
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    runs = []
    for c in STANDARDS:
        cnt, _ = stream(rng, T_IONIC_S, S * (c + P["blank_ugL"]), 0.0, None, K, P["sJ"], sig_c)
        name = f"runs/ionic_{c:.2f}ugL.csv"
        write_run(os.path.join(out, name), {"run": "ionic standard", "dissolved_Au_ug_per_L": f"{c:.2f}",
                                            "dwell_time_us": f"{DWELL_US:.0f}", "duration_s": f"{T_IONIC_S:.0f}"}, cnt)
        runs.append({"file": name, "kind": "ionic_standard", "dissolved_Au_ug_per_L": c})
    ref_sampler = lambda n: np.clip(rng.normal(REF_D_NM, REF_SD_NM, n), 1, None)
    cnt, _ = stream(rng, T_PARTICLE_S, S * P["blank_ugL"], P["rate_ref"], ref_sampler, K, P["sJ"], sig_c)
    write_run(os.path.join(out, "runs/reference.csv"),
              {"run": "reference nanoparticles", "dwell_time_us": f"{DWELL_US:.0f}", "duration_s": f"{T_PARTICLE_S:.0f}"}, cnt)
    runs.append({"file": "runs/reference.csv", "kind": "reference"})
    smp = lambda n: np.exp(rng.normal(math.log(P["median_nm"]), math.log(P["sigma_g"]), n))
    cnt, d = stream(rng, T_PARTICLE_S, S * (P["dissolved_meas_ugL"] + P["blank_ugL"]), P["rate_sample"], smp,
                    K, P["sJ"], sig_c)
    write_run(os.path.join(out, "runs/sample.csv"),
              {"run": "sample", "dilution": f"1:{P['dilution']}", "dwell_time_us": f"{DWELL_US:.0f}",
               "duration_s": f"{T_PARTICLE_S:.0f}"}, cnt)
    runs.append({"file": "runs/sample.csv", "kind": "sample"})
    method = {"sample_uptake_mL_per_min": P["flow_mL_min"], "dwell_time_us": DWELL_US, "dead_time_ns": DEAD_NS,
              "reference_material": {"mean_diameter_nm": REF_D_NM, "sd_diameter_nm": REF_SD_NM},
              "gold_density_g_per_cm3": RHO_AU, "runs": runs}
    with open(os.path.join(out, "method.json"), "w") as fh:
        json.dump(method, fh, indent=2)
        fh.write("\n")
    # truth from the particles actually generated in the sample run
    truth = {"number_concentration_per_mL": len(d) / T_PARTICLE_S / (q_mL_s * P["eta"]) * P["dilution"],
             "median_diameter_nm": float(np.median(d)),
             "dissolved_Au_ug_per_L": P["dissolved_meas_ugL"] * P["dilution"]}
    return truth, P


SETS = {"shipped": 3, "H1": 1, "H2": 5, "H3": 8}


def build_all(task_dir):
    import shutil, tempfile
    env_data = os.path.join(task_dir, "environment", "data")
    cases = os.path.join(task_dir, "tests", "cases")
    os.makedirs(cases, exist_ok=True)
    truth_all = {}
    for name, seed in SETS.items():
        tmp = tempfile.mkdtemp()
        truth, _ = write(seed, tmp)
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
        print(json.dumps(build_all(sys.argv[2]), indent=2))
    else:
        t, P = write(int(sys.argv[1]), sys.argv[2])
        print(json.dumps({"truth": t, "params": P}, indent=2))
