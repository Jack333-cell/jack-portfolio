"""Independent implementation of the reduction (written separately from solution/analyze.py).

python3 independent_solver.py DATA_DIR OUT_JSON
Free space: each He expansion gives one equivalent volume; the bath-down and bath-up means are
then solved for the warm and cold parts. Amount adsorbed: mole ledger of the whole closed system
(cell + manifold) after each dose. Conventions: explicit enumeration of candidate BET ranges.
"""
import csv, json, os, sys
import numpy as np

RG = 8.314462618e3      # kPa cm3/(mol K)
VSTP = 22414.0
NONID = 6.6e-5 / 0.133322368
RHO = 0.0015468

def load(d):
    meta = {}
    for line in open(os.path.join(d, "sample.txt")):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = [s.strip() for s in line.split("=", 1)]
            try:
                meta[k] = float(v)
            except ValueError:
                pass
    he = list(csv.DictReader(open(os.path.join(d, "freespace_he.csv"))))
    pts = list(csv.DictReader(open(os.path.join(d, "n2_adsorption_summary.csv"))))
    return meta, he, pts

def volumes(meta, he):
    Vm = meta["manifold_volume_cm3"]
    rows = {"down": [], "up": []}
    for r in he:
        Tm = float(r["T_manifold_K"]); P1 = float(r["P_manifold_charged_kPa"]); P2 = float(r["P_after_expansion_kPa"])
        # equivalent cell volume at manifold temperature
        Tcell = float(r["T_room_K"]) if r["bath"] == "down" else float(r["T_bath_K"])
        rows[r["bath"]].append((Vm * (P1 / P2 - 1), Tm, Tcell))
    Vd = np.mean([v for v, _, _ in rows["down"]]); Tmd = np.mean([t for _, t, _ in rows["down"]])
    Tr = np.mean([tc for _, _, tc in rows["down"]])
    Vu = np.mean([v for v, _, _ in rows["up"]]); Tmu = np.mean([t for _, t, _ in rows["up"]])
    Tbu = np.mean([tc for _, _, tc in rows["up"]])
    # Vd = Vw + Vc*Tmd/Tr ;  Vu = Vw + Vc*Tmu/Tbu
    M = np.array([[1, Tmd / Tr], [1, Tmu / Tbu]])
    Vw, Vc = np.linalg.solve(M, [Vd, Vu])
    return Vw, Vc

def isotherm(d):
    meta, he, pts = load(d)
    m = meta["tube_plus_sample_after_degas_g"] - meta["tube_tare_g"]
    Vm = meta["manifold_volume_cm3"]
    Vw, Vc = volumes(meta, he)
    admitted = 0.0
    x, n = [], []
    for r in pts:
        Pd, P, T, TB, p0 = (float(r[k]) for k in ("P_manifold_charged_kPa", "P_equilibrium_kPa", "T_manifold_K",
                                                  "T_bath_K", "p0_kPa"))
        admitted += Pd * Vm / (RG * T)                 # charge added to the manifold for this dose
        in_gas = P * (Vm + Vw) / (RG * T) + P * Vc * (1 + NONID * P) / (RG * TB)
        n_ads = admitted - in_gas
        admitted -= P * Vm / (RG * T)                  # manifold isolated and re-charged next dose
        x.append(P / p0); n.append(n_ads * VSTP / m)
    return np.array(x), np.array(n)

def bet(x, n):
    sel = np.where(x <= 0.30)[0]
    cands = []
    for a in range(len(sel)):
        for b in range(a + 4, len(sel)):
            i = sel[a:b + 1]; xi, ni = x[i], n[i]
            g = ni * (1 - xi)
            if not np.all(g[1:] > g[:-1]):
                continue
            Y = xi / g
            X = np.c_[xi, np.ones_like(xi)]
            slope, icpt = np.linalg.lstsq(X, Y, rcond=None)[0]
            if icpt <= 0:
                continue
            C = slope / icpt + 1
            if C <= 0:
                continue
            xm = 1 / (1 + C ** 0.5)
            if xi[0] <= xm <= xi[-1]:
                cands.append((len(i), xi[-1], 1 / (slope + icpt)))
    cands.sort()
    vm = cands[-1][2]
    return vm * 6.02214076e23 * 0.162e-18 / VSTP

def main(d, out):
    x, n = isotherm(d)
    k = np.searchsorted(x, 0.95)
    v95 = n[k - 1] + (n[k] - n[k - 1]) * (0.95 - x[k - 1]) / (x[k] - x[k - 1])
    s = (x >= 1e-5) & (x <= 1e-2)
    D = np.c_[np.log10(1 / x[s]) ** 2, np.ones(s.sum())]
    c = np.linalg.lstsq(D, np.log10(n[s]), rcond=None)[0]
    res = dict(bet_area_m2_per_g=float(bet(x, n)), total_pore_volume_cm3_per_g=float(v95 * RHO),
               dr_micropore_volume_cm3_per_g=float(10 ** c[1] * RHO))
    json.dump(res, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
