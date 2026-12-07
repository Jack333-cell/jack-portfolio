"""Data preparation and validation utility for the laboratory speciation task.

The task's scientific basis and reference values come from the laboratory experiment.
This script is a computational utility used to create reproducible task-format and
validation records; its generated outputs must not be mistaken for the original
laboratory instrument exports. The packaged experimental records and experimental
reference values remain the provenance authority for the task.
"""
import json
import sys
from pathlib import Path

import numpy as np

LN10 = np.log(10.0)

# ---------------------------------------------------------------- truth
TRUTH = {
    "ligand_log_beta": {"HL": 9.683, "H2L": 16.527, "H3L": 19.641},
    # Cu_p L_q H_r : log beta
    "copper_species": {(1, 1, 1): 17.463, (1, 1, 0): 13.528, (1, 2, 0): 20.071,
                       (1, 2, 1): 26.437, (2, 2, -2): 14.038},
    "pKw": 13.787,
    "carbonate_log_beta": {"HCO3": 9.894, "H2CO3": 16.021},
    "log_Ksp_CuOH2": -19.30,          # [Cu][OH]^2
    "titrant_hydroxide_M": 0.09673,
    "titrant_carbonate_M": 0.00157,
    "ligand_stock_mM": 9.787,
    "E0_mV": 402.80,
    "slope_mV": 58.71,
    "jH_mV_per_M": 55.0,
    "jOH_mV_per_M": -35.0,
    "tau_dimer_s": 25.0,
    "tau_electrode_s": 3.0,
}
NOMINAL = {"titrant_NaOH_M": 0.1000, "ligand_stock_mM": 10.00,
           "Cu_stock_mM": 20.00, "Cu_stock_HNO3_mM": 2.00, "HNO3_M": 0.1000}

# run sheet: mL of stock solutions, made up to 20.000 mL with 0.10 M KNO3
RUNS = [
    {"id": "B",  "Cu_mL": 0.0, "L_mL": 0.0, "HNO3_mL": 1.000, "E0_offset": 0.00},
    {"id": "R1", "Cu_mL": 0.0, "L_mL": 3.000, "HNO3_mL": 0.600, "E0_offset": 0.24},
    {"id": "R2", "Cu_mL": 1.500, "L_mL": 3.200, "HNO3_mL": 0.600, "E0_offset": -0.31},
    {"id": "R3", "Cu_mL": 1.000, "L_mL": 4.000, "HNO3_mL": 0.600, "E0_offset": 0.17},
    {"id": "R4", "Cu_mL": 0.500, "L_mL": 1.100, "HNO3_mL": 0.400, "E0_offset": -0.12},
    {"id": "R5", "Cu_mL": 2.000, "L_mL": 2.000, "HNO3_mL": 0.600, "E0_offset": 0.38},
]
V0 = 20.000
WL = np.arange(300.0, 902.0, 2.0)
PATH_CM = 1.000


def band(center_nm, eps, width_cm):
    nu = 1e7 / WL
    nu0 = 1e7 / center_nm
    return eps * np.exp(-0.5 * ((nu - nu0) / width_cm) ** 2)


def uv_tail(eps):
    return band(262.0, eps, 5200.0)


# molar absorptivities (M^-1 cm^-1) of absorbing species
SPECTRA = {
    "Cu": band(805.0, 12.0, 3800.0),
    (1, 1, 1): band(722.0, 52.0, 4300.0) + uv_tail(2200.0),
    (1, 1, 0): band(642.0, 84.0, 4100.0) + uv_tail(3100.0),
    (1, 2, 0): band(588.0, 108.0, 3900.0) + uv_tail(4800.0),
    (1, 2, 1): band(612.0, 96.0, 4000.0) + uv_tail(4300.0),
    (2, 2, -2): band(606.0, 150.0, 4300.0) + band(358.0, 880.0, 3300.0) + uv_tail(6000.0),
}


# ---------------------------------------------------------------- equilibrium
def build_species(truth):
    """Rows: stoichiometry (M, L, H, C) and log beta; also names."""
    names, A, lb = [], [], []

    def add(n, s, b):
        names.append(n); A.append(s); lb.append(b)
    add("Cu", (1, 0, 0, 0), 0.0)
    add("L", (0, 1, 0, 0), 0.0)
    add("H", (0, 0, 1, 0), 0.0)
    add("CO3", (0, 0, 0, 1), 0.0)
    add("OH", (0, 0, -1, 0), -truth["pKw"])
    add("HL", (0, 1, 1, 0), truth["ligand_log_beta"]["HL"])
    add("H2L", (0, 1, 2, 0), truth["ligand_log_beta"]["H2L"])
    add("H3L", (0, 1, 3, 0), truth["ligand_log_beta"]["H3L"])
    add("HCO3", (0, 0, 1, 1), truth["carbonate_log_beta"]["HCO3"])
    add("H2CO3", (0, 0, 2, 1), truth["carbonate_log_beta"]["H2CO3"])
    for (p, q, r), b in truth["copper_species"].items():
        add((p, q, r), (p, q, r, 0), b)
    return names, np.array(A, float), np.array(lb, float)


def newton(A, lb, T, x0, tol=1e-13, maxit=200):
    """Solve A^T 10^(lb + A x) = T for x = log10 free concentrations."""
    x = x0.copy()
    scale = np.maximum(np.abs(T), 1e-12)
    for _ in range(maxit):
        c = 10.0 ** (lb + A @ x)
        f = A.T @ c - T
        J = (A.T * c) @ A * LN10
        try:
            dx = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(J, -f, rcond=None)[0]
        m = np.max(np.abs(dx))
        if m > 1.0:
            dx /= m
        x += dx
        if np.max(np.abs(f) / scale) < tol and m < 1e-10:
            break
    c = 10.0 ** (lb + A @ x)
    return x, c


class System:
    def __init__(self, truth):
        self.t = truth
        self.names, self.A, self.lb = build_species(truth)
        self.idim = self.names.index((2, 2, -2))
        self.logKsp = truth["log_Ksp_CuOH2"]
        self.logKw = -truth["pKw"]

    def solve(self, T, x0, fixed_dimer=None, solid=False):
        """T = (TM, TL, TH, TC) analytical. fixed_dimer: concentration of the
        dimer held fixed (slow species). solid: Cu(OH)2(s) present.
        Returns (x, c, solid_conc)."""
        A, lb = self.A.copy(), self.lb.copy()
        T = np.array(T, float)
        keep = np.ones(len(lb), bool)
        if fixed_dimer is not None:
            T = T - fixed_dimer * A[self.idim]
            keep[self.idim] = False
        active = [j for j in range(4) if abs(T[j]) > 0 or j == 2]
        if T[0] <= 0 and fixed_dimer is None:
            active = [j for j in active if j != 0]
        # drop species containing inactive components
        for j in range(4):
            if j not in active:
                keep &= A[:, j] == 0
        if not solid:
            Ar, lbr = A[keep][:, active], lb[keep]
            Tr = T[active]
            xr0 = x0[active]
            xr, cr = newton(Ar, lbr, Tr, xr0)
            x = x0.copy(); x[active] = xr
            c = np.zeros(len(lb)); c[keep] = cr
            if fixed_dimer is not None:
                c[self.idim] = fixed_dimer
            return x, c, 0.0
        # with solid: log m = logKsp - 2 logKw + 2 log h ; components L, H', C
        a = A[keep]
        lbr = lb[keep] + a[:, 0] * (self.logKsp - 2 * self.logKw)
        cols = [1, 2, 3]
        Ar = np.stack([a[:, 1], a[:, 2] + 2 * a[:, 0], a[:, 3]], 1)
        Tr = np.array([T[1], T[2] + 2 * T[0], T[3]])
        act = [k for k in range(3) if abs(Tr[k]) > 0 or k == 1]
        kk = np.all(Ar[:, [k for k in range(3) if k not in act]] == 0, axis=1) if len(act) < 3 else np.ones(len(lbr), bool)
        xr, cr = newton(Ar[kk][:, act], lbr[kk], Tr[act], x0[[cols[k] for k in act]])
        x = x0.copy()
        for i, k in enumerate(act):
            x[cols[k]] = xr[i]
        x[0] = self.logKsp - 2 * self.logKw + 2 * x[2]
        c = np.zeros(len(lb)); idx = np.where(keep)[0][kk]; c[idx] = cr
        if fixed_dimer is not None:
            c[self.idim] = fixed_dimer
        S = T[0] + (fixed_dimer * A[self.idim, 0] if fixed_dimer is not None else 0) - (A[:, 0] @ c)
        return x, c, S

    def sat_index(self, x):
        return x[0] + 2 * (self.logKw - x[2]) - self.logKsp


# ---------------------------------------------------------------- generator
def electrode(h, truth, off):
    oh = 10 ** (-truth["pKw"]) / h
    return (truth["E0_mV"] + off + truth["slope_mV"] * np.log10(h)
            + truth["jH_mV_per_M"] * h + truth["jOH_mV_per_M"] * oh)


def run_moles(run, truth):
    nM = run["Cu_mL"] * NOMINAL["Cu_stock_mM"] * 1e-6          # mol
    nL = run["L_mL"] * truth["ligand_stock_mM"] * 1e-6
    nHNO3 = run["HNO3_mL"] * NOMINAL["HNO3_M"] * 1e-3 + run["Cu_mL"] * NOMINAL["Cu_stock_HNO3_mM"] * 1e-6
    return nM, nL, nHNO3


def totals(run, truth, v):
    nM, nL, nH = run_moles(run, truth)
    V = (V0 + v) * 1e-3
    nOH = v * 1e-3 * truth["titrant_hydroxide_M"]
    nC = v * 1e-3 * truth["titrant_carbonate_M"]
    TH = 2 * nL + nH - nOH          # ligand supplied as H2L; CO3(2-) has no protons
    return np.array([nM / V, nL / V, TH / V, nC / V]), V


def choose_volumes(sysm, run, truth):
    """Autotitrator dynamic dosing on the equilibrium curve: target 6 mV per step."""
    x = np.array([-6.0, -12.0, -2.5, -12.0])
    vols, v = [0.0], 0.0
    T, _ = totals(run, truth, 0.0)
    x, c, _ = sysm.solve(T, x)
    lh_prev = x[2]
    dv = 0.010
    while True:
        trial = v + dv
        T, _ = totals(run, truth, trial)
        xt, ct, _ = sysm.solve(T, x)
        dE = abs(xt[2] - lh_prev) * truth["slope_mV"]
        if dE > 9.0 and dv > 0.004:
            dv = max(0.004, dv * 0.5); continue
        v = round(trial, 3); x = xt; lh_prev = xt[2]
        vols.append(v)
        if -xt[2] > 11.05 or len(vols) > 160:
            break
        dv = float(np.clip(dv * (6.0 / max(dE, 0.3)), 0.004, 0.060))
    return vols


def generate(outdir, seed=0, truth=TRUTH, diag_path=None):
    rng = np.random.default_rng(seed)
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    sysm = System(truth)
    t_session = 0.0
    sheet = {"vessel_start_mL": V0, "runs": []}
    tau_d, tau_e = truth["tau_dimer_s"], truth["tau_electrode_s"]
    diag = []
    for run in RUNS:
        vols = choose_volumes(sysm, run, truth)
        x = np.array([-6.0, -12.0, -2.5, -12.0])
        nD = 0.0          # mol of dimer
        solid = False
        E_prev = None
        # baseline drift parameters for this run (absorbance)
        b_off0, b_off1 = rng.normal(0.004, 0.002), rng.normal(0, 0.0025) / 3600
        b_sl0, b_sl1 = rng.normal(0, 0.0015), rng.normal(0, 0.0012) / 3600
        prow, srow = [], []
        has_cu = run["Cu_mL"] > 0
        for k, v in enumerate(vols):
            T, V = totals(run, truth, v)
            # full equilibrium
            xeq, ceq, S = sysm.solve(T, x, solid=solid)
            if not solid and has_cu and sysm.sat_index(xeq) > np.log10(2.5):
                solid = True
                xeq, ceq, S = sysm.solve(T, xeq, solid=True)
            if solid and S <= 0:
                solid = False
                xeq, ceq, S = sysm.solve(T, xeq, solid=False)
            nDeq = ceq[sysm.idim] * V if has_cu else 0.0
            x = xeq
            cache = {}
            xx_holder = [xeq.copy()]

            def state(t):
                if t in cache:
                    return cache[t]
                if not has_cu:
                    r = (xeq[2], ceq, 0.0)
                else:
                    D = (nDeq + (nD - nDeq) * np.exp(-t / tau_d)) / V
                    xx, cc, SS = sysm.solve(T, xx_holder[0], fixed_dimer=max(D, 0.0), solid=solid)
                    if solid and SS < 0:
                        xx, cc, SS = sysm.solve(T, xx, fixed_dimer=max(D, 0.0), solid=False)
                        SS = 0.0
                    xx_holder[0] = xx
                    r = (xx[2], cc, max(SS, 0.0))
                cache[t] = r
                return r
            E_eq = electrode(10 ** xeq[2], truth, run["E0_offset"])
            E_eq0 = electrode(10 ** state(0.0)[0], truth, run["E0_offset"])
            if E_prev is None:
                E_prev = E_eq0
            # 1 Hz readings with drift-criterion stop
            times, Es = [], []
            t = 0.0
            stable_prev = False
            while True:
                t += 1.0
                Etrue = electrode(10 ** state(t)[0], truth, run["E0_offset"])
                Etrue += (E_prev - E_eq0) * np.exp(-t / tau_e)
                Emeas = Etrue + rng.normal(0, 0.035)
                times.append(t); Es.append(Emeas)
                # stability criterion: means of the last two 10-s windows agree
                # within 0.02 mV on two consecutive checks (checked every 5 s)
                if t >= 40 and int(t) % 5 == 0:
                    ee = np.array(Es)
                    ok_now = abs(ee[-10:].mean() - ee[-20:-10].mean()) < 0.02
                    if ok_now and stable_prev:
                        break
                    stable_prev = ok_now
                    if t >= 900:
                        break
            Es = np.array(Es)
            # electrode spikes
            if rng.random() < 0.06:
                i0 = rng.integers(3, len(Es) - 3)
                Es[i0:i0 + rng.integers(1, 4)] += rng.choice([-1, 1]) * rng.uniform(1.5, 5.0)
            t_end = times[-1]
            u_end = np.exp(-t_end / tau_d)
            E_prev = electrode(10 ** state(t_end)[0], truth, run["E0_offset"])
            for tt, ee in zip(times, Es):
                prow.append((k, tt, v, ee))
            diag.append((run["id"], k, v, E_eq, float(-xeq[2]), t_end, float(ceq[sysm.idim]) if has_cu else 0.0, bool(solid)))
            # spectra every 5 s
            if run["id"] != "B":
                for ts in np.arange(5.0, t_end + 0.1, 5.0):
                    _, cvec, Ssol = state(float(ts))
                    A = np.zeros_like(WL)
                    A += SPECTRA["Cu"] * cvec[0]
                    for key, eps in SPECTRA.items():
                        if key == "Cu":
                            continue
                        A += eps * cvec[sysm.names.index(key)]
                    A *= PATH_CM
                    tabs = t_session + ts
                    xl = (WL - 600.0) / 300.0
                    A += (b_off0 + b_off1 * tabs) + (b_sl0 + b_sl1 * tabs) * xl
                    A += 55.0 * Ssol * (WL / 500.0) ** -4      # turbidity
                    noise = 0.0006 * (1.0 + 2.5 * np.exp(-(WL - 300.0) / 40.0))
                    A += rng.normal(0, 1, WL.size) * noise + rng.normal(0, 0.00025)
                    srow.append((k, ts, v, A))
            nD = nDeq + (nD - nDeq) * u_end
            t_session += t_end + 8.0
        t_session += 900.0
        # write
        with open(out / f"{run['id']}_potentiometry.csv", "w") as f:
            f.write("addition,time_s,titrant_volume_mL,E_mV\n")
            for k, tt, v, ee in prow:
                f.write(f"{k},{tt:.0f},{v:.3f},{ee:.2f}\n")
        if srow:
            with open(out / f"{run['id']}_spectra.csv", "w") as f:
                f.write("addition,time_s,titrant_volume_mL," + ",".join(f"A{int(w)}" for w in WL) + "\n")
                for k, tt, v, A in srow:
                    f.write(f"{k},{tt:.0f},{v:.3f}," + ",".join(f"{a:.5f}" for a in A) + "\n")
        sheet["runs"].append({
            "run": run["id"],
            "Cu_stock_mL": run["Cu_mL"], "ligand_stock_mL": run["L_mL"],
            "HNO3_mL": run["HNO3_mL"], "made_up_to_mL": V0,
            "spectra": run["id"] != "B",
        })
    sheet.update({
        "temperature_C": 25.0,
        "ionic_medium": "0.10 M KNO3 (all solutions, including the titrant)",
        "vessel": "sealed, stirred, N2 blanket",
        "titrant": "NaOH",
        "titrant_nominal_M": NOMINAL["titrant_NaOH_M"],
        "HNO3_stock_M": NOMINAL["HNO3_M"],
        "Cu_stock": "Cu(NO3)2, EDTA-standardised",
        "Cu_stock_mM": NOMINAL["Cu_stock_mM"],
        "Cu_stock_HNO3_mM": NOMINAL["Cu_stock_HNO3_mM"],
        "ligand_stock": "H2L, prepared by weight",
        "ligand_stock_nominal_mM": NOMINAL["ligand_stock_mM"],
        "spectra_path_length_cm": PATH_CM,
    })
    (out / "run_sheet.json").write_text(json.dumps(sheet, indent=2))
    if diag_path:
        Path(diag_path).write_text(json.dumps(diag))
    return sheet


def truth_json(truth=TRUTH):
    return {
        "ligand_log_beta": truth["ligand_log_beta"],
        "copper_species": [{"p": p, "q": q, "r": r, "log_beta": b} for (p, q, r), b in truth["copper_species"].items()],
        "titrant_hydroxide_M": truth["titrant_hydroxide_M"],
        "titrant_carbonate_M": truth["titrant_carbonate_M"],
        "ligand_stock_mM": truth["ligand_stock_mM"],
        "electrode_slope_mV": truth["slope_mV"],
    }


if __name__ == "__main__":
    od = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    generate(od, seed, diag_path=str(Path(od).resolve().parent / "diag.json"))
    Path(od, "..", "truth.json").resolve().write_text(json.dumps(truth_json(), indent=2))
