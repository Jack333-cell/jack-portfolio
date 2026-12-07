"""Generate one simulated volumetric N2 (77 K) physisorption run as raw instrument files.

Usage: python3 generate_data.py SEED OUT_DIR [LOT] [TRUTH_JSON]
LOT selects the material and instrument condition set (shipped, H1, H2, H3, or cal for random).
Not run by the verifier; build.py imports it to create the graded lots at image build time.
"""
import json, os, sys
import numpy as np

R = 8314.462618                 # kPa cm3 / (mol K)
STP = 22414.0                   # cm3 STP / mol
ALPHA = 6.6e-5 / 0.133322368    # N2 non-ideality at 77 K, per kPa (6.6e-5 per Torr)
DLIQ = 0.0015468                # cm3 liquid N2 per cm3 STP
SIGMA = 0.162e-18               # m2 per N2 molecule
NA = 6.02214076e23

TARGETS = np.array([2.0e-6, 4.0e-6, 7.0e-6, 1.3e-5, 2.2e-5, 4.0e-5, 7.0e-5, 1.2e-4, 2.2e-4, 4.0e-4,
                    7.0e-4, 1.2e-3, 2.1e-3, 3.6e-3, 6.0e-3, 8.0e-3, 1.3e-2, 2.0e-2, 3.0e-2, 0.05, 0.075,
                    0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.36, 0.42, 0.48, 0.54, 0.59, 0.63, 0.66, 0.69,
                    0.72, 0.76, 0.80, 0.84, 0.88, 0.91, 0.935, 0.95, 0.965, 0.98, 0.99])

LOTS = {
    "shipped": dict(mat=dict(W0=0.215, E=17.2, nDA=2.1, vm_ext=42.0, C=95.0, Vmeso=0.31, pc=0.68, wc=0.035),
                    m_dry=0.02137, water=0.034, Vfw=9.72, Vfc=6.43, Tm=308.15, Troom=295.6, p0=101.92, he_dp0=-1.21),
    "H1": dict(mat=dict(W0=0.262, E=18.6, nDA=2.3, vm_ext=31.0, C=120.0, Vmeso=0.22, pc=0.62, wc=0.030),
               m_dry=0.01684, water=0.041, Vfw=10.15, Vfc=6.11, Tm=307.65, Troom=294.1, p0=101.31, he_dp0=1.37),
    "H2": dict(mat=dict(W0=0.168, E=16.1, nDA=1.9, vm_ext=55.0, C=80.0, Vmeso=0.38, pc=0.73, wc=0.040),
               m_dry=0.02862, water=0.027, Vfw=9.38, Vfc=6.82, Tm=308.65, Troom=296.8, p0=102.47, he_dp0=-1.48),
    "H3": dict(mat=dict(W0=0.239, E=17.9, nDA=2.0, vm_ext=47.0, C=105.0, Vmeso=0.27, pc=0.66, wc=0.033),
               m_dry=0.01941, water=0.038, Vfw=9.95, Vfc=6.57, Tm=307.95, Troom=295.2, p0=100.86, he_dp0=0.94),
}

def random_lot(rng):
    u = lambda a, b: float(rng.uniform(a, b))
    return dict(mat=dict(W0=u(0.16, 0.27), E=u(16.0, 19.0), nDA=u(1.9, 2.3), vm_ext=u(30, 56), C=u(80, 125),
                         Vmeso=u(0.22, 0.38), pc=u(0.62, 0.73), wc=u(0.030, 0.040)),
                m_dry=u(0.016, 0.029), water=u(0.025, 0.042), Vfw=u(9.3, 10.2), Vfc=u(6.1, 6.9),
                Tm=u(307.5, 308.7), Troom=u(294.0, 297.0), p0=u(100.8, 102.5), he_dp0=u(-1.5, 1.5))

def n_true(x, m, T=77.35):
    """Equilibrium amount adsorbed, cm3 STP per g of degassed sample, at p/p0 = x and bath T."""
    x = np.clip(np.asarray(x, float), 1e-12, 0.9999)
    A = R * 1e-6 * T * np.log(1.0 / x)              # kJ/mol
    wmic = m["W0"] * np.exp(-(A / m["E"]) ** m["nDA"]) / DLIQ
    xm = np.minimum(x, 0.95)
    bet = m["vm_ext"] * m["C"] * xm / ((1 - xm) * (1 - xm + m["C"] * xm))
    cap = m["Vmeso"] / DLIQ / (1 + np.exp(-(x - m["pc"]) / m["wc"]))
    return wmic + bet + cap

# ---------------- the conventions (identical to those the instruction specifies) ----------------
def bet_area(x, n):
    x = np.asarray(x); n = np.asarray(n)
    k = x <= 0.30; x, n = x[k], n[k]
    best = None
    for i in range(len(x)):
        for j in range(i + 5, len(x) + 1):
            xx, nn = x[i:j], n[i:j]
            if np.any(np.diff(nn * (1 - xx)) <= 0):
                continue
            s, b = np.polyfit(xx, xx / (nn * (1 - xx)), 1)
            if b <= 0 or s <= -b:
                continue
            C = 1 + s / b; xm = 1 / (np.sqrt(C) + 1)
            if not (xx[0] <= xm <= xx[-1]):
                continue
            key = (j - i, xx[-1])
            if best is None or key > best[0]:
                best = (key, 1 / (s + b))
    return best[1] / STP * NA * SIGMA

def total_pore_volume(x, n):
    return float(np.interp(0.95, x, n)) * DLIQ

def dr_volume(x, n):
    x = np.asarray(x); n = np.asarray(n)
    k = (x >= 1e-5) & (x <= 1e-2)
    s, b = np.polyfit(np.log10(1 / x[k]) ** 2, np.log10(n[k]), 1)
    return 10 ** b * DLIQ

def conventions(x, n):
    return dict(bet_area_m2_per_g=bet_area(x, n), total_pore_volume_cm3_per_g=total_pore_volume(x, n),
                dr_micropore_volume_cm3_per_g=dr_volume(x, n))

# ---------------- instrument simulation ----------------
VM = 21.847        # manifold reference volume, cm3 (instrument calibration, stated in the header)
DHVAP = 5577.0     # J/mol, N2 enthalpy of vaporisation near 77 K
TNBP = 77.355      # K, N2 normal boiling point (101.325 kPa)

def t_sat(p0):
    """Temperature at which pure N2 has saturation pressure p0 (Clausius-Clapeyron near the NBP)."""
    return 1.0 / (1.0 / TNBP - 8.314462618 * np.log(p0 / 101.325) / DHVAP)

def gauge(p, rng):
    """Two transducers: 0.1333 kPa full scale below 0.12 kPa, 133.3 kPa above."""
    if p < 0.12:
        return p * (1 + rng.normal(0, 0.0012)) + rng.normal(0, 2e-7)
    return p * (1 + rng.normal(0, 0.00025)) + rng.normal(0, 1e-4)

def simulate(seed, lot):
    rng = np.random.default_rng(seed)
    L = lot; mat = L["mat"]; m = L["m_dry"]
    Vfw, Vfc, Tm0 = L["Vfw"], L["Vfc"], L["Tm"]
    files = {}
    # --- masses
    tare = 14.82731 + rng.uniform(-0.3, 0.3)
    wet = m / (1 - L["water"])
    files["sample.txt"] = "\n".join([
        "# SORPTIVE N2   BATH LN2   ANALYSIS ADSORPTION",
        f"tube_tare_g = {tare:.5f}",
        f"tube_plus_sample_before_degas_g = {tare + wet + rng.normal(0, 4e-6):.5f}",
        "degas = 300 C, 12 h, vacuum below 1e-3 Pa; tube back-filled with He and reweighed",
        f"tube_plus_sample_after_degas_g = {tare + m + rng.normal(0, 4e-6):.5f}",
        f"manifold_volume_cm3 = {VM:.3f}",
        f"barometric_pressure_kPa = 101.325",
        ""])
    # --- He free-space expansions: bath down (cell at room T) and bath up (77 K)
    he = ["step,bath,T_manifold_K,T_room_K,T_bath_K,P_manifold_charged_kPa,P_after_expansion_kPa"]
    for step, bath in enumerate(["down", "down", "down", "up", "up", "up"]):
        Tm = Tm0 + rng.normal(0, 0.03); Troom = L["Troom"] + rng.normal(0, 0.05)
        P1 = rng.uniform(60, 95)
        Tbath = t_sat(L["p0"] + L["he_dp0"] + rng.normal(0, 0.03))
        Tcell = Troom if bath == "down" else Tbath
        # cell evacuated; gas from manifold expands into warm (Tm) and cold-zone (Tcell) parts
        n = P1 * VM / (R * Tm)
        P2 = n / (VM / (R * Tm) + Vfw / (R * Tm) + Vfc / (R * Tcell))
        tb = f"{Tbath + rng.normal(0, 0.003):.3f}" if bath == "up" else ""
        he.append(f"{step + 1},{bath},{Tm + rng.normal(0, 0.02):.3f},{Troom + rng.normal(0, 0.03):.2f},{tb},"
                  f"{gauge(P1, rng):.4f},{gauge(P2, rng):.4f}")
    files["freespace_he.csv"] = "\n".join(he) + "\n"
    # --- N2 adsorption doses
    summary = ["point,P_manifold_charged_kPa,P_equilibrium_kPa,T_manifold_K,T_bath_K,p0_kPa"]
    nads_cell = 0.0            # mol adsorbed
    gas_prev = 0.0             # mol of gas held in the cell after the previous point
    truth_x, truth_n = [], []
    for k, xt in enumerate(TARGETS):
        p0 = L["p0"] + 0.35 * np.sin(k / 8.0) + rng.normal(0, 0.03)
        Tm = Tm0 + 0.15 * np.sin(k / 13.0) + rng.normal(0, 0.02)
        Tb = t_sat(p0)
        gas_cell = lambda p: p * Vfw / (R * Tm) + p * Vfc / (R * Tb) * (1 + ALPHA * p)
        # dose pressure aimed at target equilibrium
        need = m * n_true(xt, mat, Tb) / STP + gas_cell(xt * p0) + xt * p0 * VM / (R * Tm)
        have = nads_cell + gas_prev
        Pd = float(np.clip((need - have) * R * Tm / VM, xt * p0 * 1.02, 132.0))
        n_total = Pd * VM / (R * Tm) + have
        lo, hi = 0.0, Pd
        for _ in range(90):
            p = 0.5 * (lo + hi)
            tot = p * VM / (R * Tm) + gas_cell(p) + m * n_true(p / p0, mat, Tb) / STP
            lo, hi = (p, hi) if tot < n_total else (lo, p)
        peq = 0.5 * (lo + hi)
        summary.append(f"{k + 1},{gauge(Pd, rng):.6g},{gauge(peq, rng):.6g},{Tm + rng.normal(0, 0.02):.3f},"
                       f"{Tb + rng.normal(0, 0.003):.3f},{p0 + rng.normal(0, 0.02):.3f}")
        nads_cell = m * n_true(peq / p0, mat, Tb) / STP
        gas_prev = gas_cell(peq)
        truth_x.append(peq / p0); truth_n.append(n_true(peq / p0, mat, Tb))
    files["n2_adsorption_summary.csv"] = "\n".join(summary) + "\n"
    truth = conventions(np.array(truth_x), np.array(truth_n))
    truth["sample_mass_g"] = m
    return files, truth, np.array(truth_x)

def write(seed, out, lot_name, truth_path=None):
    lot = LOTS[lot_name] if lot_name in LOTS else random_lot(np.random.default_rng(seed + 99991))
    files, truth, xt = simulate(seed, lot)
    os.makedirs(out, exist_ok=True)
    for name, txt in files.items():
        with open(os.path.join(out, name), "w") as fh:
            fh.write(txt)
    if truth_path:
        with open(truth_path, "w") as fh:
            json.dump(truth, fh, indent=2)
    return truth, xt

if __name__ == "__main__":
    seed, out = int(sys.argv[1]), sys.argv[2]
    lot = sys.argv[3] if len(sys.argv) > 3 else "shipped"
    tp = sys.argv[4] if len(sys.argv) > 4 else None
    tr, xt = write(seed, out, lot, tp)
    print(json.dumps(tr, indent=2))
