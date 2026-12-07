"""Reference reduction of a volumetric N2 (77 K) adsorption run.

python3 analyze.py DATA_DIR OUT_JSON
"""
import json, os, sys
import numpy as np

R = 8314.462618                 # kPa cm3 / (mol K)
STP = 22414.0
ALPHA = 6.6e-5 / 0.133322368    # N2 at 77 K, non-ideality correction per kPa
DLIQ = 0.0015468

def read_kv(path):
    d = {}
    for line in open(path):
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            try:
                d[k.strip()] = float(v.split()[0])
            except ValueError:
                d[k.strip()] = v.strip()
    return d

def read_csv(path):
    rows = [l.strip().split(",") for l in open(path) if l.strip()]
    head = rows[0]
    return {h: [r[i] for r in rows[1:]] for i, h in enumerate(head)}

def free_space(d, Vm):
    """Warm (manifold-temperature) and cold-zone volumes from He expansions with bath down and up."""
    he = read_csv(os.path.join(d, "freespace_he.csv"))
    A, b = [], []
    for bath, Tm, Tr, Tb, P1, P2 in zip(he["bath"], he["T_manifold_K"], he["T_room_K"], he["T_bath_K"],
                                       he["P_manifold_charged_kPa"], he["P_after_expansion_kPa"]):
        Tm, Tr, P1, P2 = map(float, (Tm, Tr, P1, P2))
        Tcell = Tr if bath == "down" else float(Tb)
        # P1 Vm/Tm = P2 (Vm/Tm + Vw/Tm + Vc/Tcell)
        A.append([P2 / Tm, P2 / Tcell]); b.append(P1 * Vm / Tm - P2 * Vm / Tm)
    Vw, Vc = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return Vw, Vc

def reduce(d):
    s = read_kv(os.path.join(d, "sample.txt"))
    mass = s["tube_plus_sample_after_degas_g"] - s["tube_tare_g"]
    Vm = s["manifold_volume_cm3"]
    Vw, Vc = free_space(d, Vm)
    summ = read_csv(os.path.join(d, "n2_adsorption_summary.csv"))
    n_in, xs, ns = 0.0, [], []
    for k, pt in enumerate(summ["point"]):
        Pd = float(summ["P_manifold_charged_kPa"][k]); Tm_d = float(summ["T_manifold_K"][k])
        p0 = float(summ["p0_kPa"][k])
        p = float(summ["P_equilibrium_kPa"][k]); Tm = Tm_d; Tb = float(summ["T_bath_K"][k])
        n_in += (Pd - p) * Vm / (R * Tm)                       # gas delivered by this dose
        gas = p * Vw / (R * Tm) + p * Vc / (R * Tb) * (1 + ALPHA * p)   # gas left in the sample cell
        xs.append(p / p0); ns.append((n_in - gas) * STP / mass)
    return np.array(xs), np.array(ns), mass

def bet_area(x, n):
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
    return best[1] / STP * 6.02214076e23 * 0.162e-18

def main(d, out):
    x, n, mass = reduce(d)
    res = dict(bet_area_m2_per_g=bet_area(x, n),
               total_pore_volume_cm3_per_g=float(np.interp(0.95, x, n)) * DLIQ,
               dr_micropore_volume_cm3_per_g=None)
    k = (x >= 1e-5) & (x <= 1e-2)
    s, b = np.polyfit(np.log10(1 / x[k]) ** 2, np.log10(n[k]), 1)
    res["dr_micropore_volume_cm3_per_g"] = 10 ** b * DLIQ
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
