"""Structurally independent analysis used to check the tolerances.

Differences from the reference solution:
- equilibrium potential per addition = median of the last ten 1-Hz readings
  (no running-median despiking, no window mean);
- the titration is fitted in the volume domain: for every addition the
  measured potential fixes [H+], the mass balances for Cu, L and carbonate
  are solved at that [H+], and the proton balance gives the titrant volume
  that would produce it; residuals are (v_calc - v_obs) weighted by the
  local dv/dE times the reading uncertainty;
- the blank is solved in closed form (v as an explicit function of [H+]);
- spectra are not used at all;
- Levenberg-Marquardt (MINPACK) instead of a trust-region reflective solver;
- precipitation in the 2:1 titration is found from the first volume residual
  above 10 uL in a fit of the other three copper titrations.
Usage: python independent_solver.py DATADIR OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

LN10 = np.log(10.0)


def readings(path):
    P = np.loadtxt(path, delimiter=",", skiprows=1)
    v, E = [], []
    for k in np.unique(P[:, 0]):
        g = P[P[:, 0] == k]
        v.append(g[0, 2]); E.append(np.median(g[-10:, 3]))
    return np.array(v), np.array(E)


class Setup:
    def __init__(self, d):
        self.d = Path(d)
        self.sheet = json.loads((self.d / "run_sheet.json").read_text())
        self.runs = {r["run"]: r for r in self.sheet["runs"]}
        self.data = {r: readings(self.d / f"{r}_potentiometry.csv") for r in self.runs}

    def moles(self, rid, cL):
        r = self.runs[rid]; sh = self.sheet
        nM = r["Cu_stock_mL"] * sh["Cu_stock_mM"] * 1e-6
        nL = r["ligand_stock_mL"] * cL * 1e-6
        nH = r["HNO3_mL"] * sh["HNO3_stock_M"] * 1e-3 + r["Cu_stock_mL"] * sh["Cu_stock_HNO3_mM"] * 1e-6
        return nM, nL, nH, r["made_up_to_mL"] * 1e-3


def logh_from_E(E, cal):
    """invert E = E0 + s log h + jH h + jOH Kw/h by Newton in log h"""
    E0, s, jH, jOH, pKw = cal["E0"], cal["s"], cal["jH"], cal["jOH"], cal["pKw"]
    x = (E - E0) / s
    for _ in range(30):
        h = 10 ** x; oh = 10 ** (-pKw) / h
        f = E0 + s * x + jH * h + jOH * oh - E
        df = s + LN10 * (jH * h - jOH * oh)
        x = x - f / df
    return x


def carb_alpha(h, k1, k2):
    a = np.stack([np.ones_like(h), 10 ** k1 * h, 10 ** (k1 + k2) * h ** 2])
    a /= a.sum(0)
    return a[1] + 2 * a[2]           # protons bound per carbonate


def blank_v(h, p, nH, V0):
    E0, s, jH, jOH, pKw, cOH, cC, k1, k2 = p
    g = h - 10 ** (-pKw) / h
    return (nH - V0 * g) / (cOH + g + cC * carb_alpha(h, k1, k2)) * 1e3     # mL


def fit_blank(S):
    v, E = S.data["B"]
    _, _, nH, V0 = S.moles("B", 0.0)

    def res(p):
        cal = dict(zip(["E0", "s", "jH", "jOH", "pKw"], p[:5]))
        lh = logh_from_E(E, cal)
        vc = blank_v(10 ** lh, p, nH, V0)
        # dv/dE numerically for weighting
        lh2 = logh_from_E(E + 0.05, cal)
        dv = (blank_v(10 ** lh2, p, nH, V0) - vc) / 0.05
        sv = np.sqrt((0.03 * dv) ** 2 + 0.000002 ** 2)
        return (vc - v) / sv
    hnom = nH / V0
    p0 = [E[0] - 59.16 * np.log10(hnom), 59.16, 0.0, 0.0, 13.8, 0.1, 0.001, 10.0, 6.2]
    r = least_squares(res, p0, method="lm", x_scale=[1, 0.1, 10, 10, 0.01, 1e-3, 1e-4, 0.01, 0.01], max_nfev=4000)
    names = ["E0", "s", "jH", "jOH", "pKw", "cOH", "cC", "k1", "k2"]
    print("blank", dict(zip(names, np.round(r.x, 5))), "cost", round(r.cost, 1))
    return dict(zip(names, r.x))


def solve_free(h, TM, TL, b_lig, cu):
    """free log m, log l at fixed h (2-D Newton, vectorised). cu: list of (p,q,r,logb)."""
    n = len(h)
    lh = np.log10(h)
    # ligand-only side reaction coefficient
    alphaL = np.ones(n)
    for i, b in enumerate(b_lig, start=1):
        alphaL = alphaL + 10 ** (b + i * lh)
    ll = np.log10(np.maximum(TL, 1e-30) / alphaL)
    lm = np.log10(np.maximum(TM, 1e-30))
    if not cu or np.all(TM <= 0):
        return np.full(n, -60.0), ll, alphaL
    for _ in range(200):
        fm = 10 ** lm - TM; fl = 10 ** ll * alphaL - TL
        Jmm = 10 ** lm * LN10; Jll = 10 ** ll * alphaL * LN10; Jml = np.zeros(n); Jlm = np.zeros(n)
        for p, q, r, b in cu:
            c = 10 ** (b + p * lm + q * ll + r * lh)
            fm += p * c; fl += q * c
            Jmm += p * p * c * LN10; Jml += p * q * c * LN10
            Jlm += q * p * c * LN10; Jll += q * q * c * LN10
        det = Jmm * Jll - Jml * Jlm
        dm = (-fm * Jll + fl * Jml) / det
        dl = (-fl * Jmm + fm * Jlm) / det
        mx = np.maximum(np.abs(dm), np.abs(dl))
        sc = np.where(mx > 1, 1 / mx, 1.0)
        lm += dm * sc; ll += dl * sc
        if np.max(mx) < 1e-11:
            break
    return lm, ll, alphaL


def titre(rid, S, cal, cL, b_lig, cu, lh, v_guess):
    """volume of titrant that yields log h = lh at each point (fixed point on dilution)."""
    nM, nL, nH, V0 = S.moles(rid, cL)
    h = 10 ** lh
    v = v_guess.copy() * 1e-3
    for _ in range(8):
        V = V0 + v
        TM, TL = nM / V, nL / V
        lm, ll, aL = solve_free(h, TM, TL, b_lig, cu)
        # protons bound (relative to the component definitions), per litre
        bound = h - 10 ** (-cal["pKw"]) / h
        for i, b in enumerate(b_lig, start=1):
            bound = bound + i * 10 ** (b + i * lh + ll)
        for p, q, r, b in cu:
            bound = bound + r * 10 ** (b + p * lm + q * ll + r * lh)
        ac = carb_alpha(h, cal["k1"], cal["k2"])
        # proton balance: 2 nL + nH - v cOH = V * bound + v cC ac
        v = (2 * nL + nH - V0 * bound) / (cal["cOH"] + bound + cal["cC"] * ac)
    return v * 1e3


def weighted_res(rid, S, cal, cL, b_lig, cu, dE0, mask=None):
    v, E = S.data[rid]
    c2 = dict(cal); c2["E0"] = cal["E0"] + dE0
    lh = logh_from_E(E, c2)
    vc = titre(rid, S, cal, cL, b_lig, cu, lh, v)
    lh2 = logh_from_E(E + 0.05, c2)
    dv = (titre(rid, S, cal, cL, b_lig, cu, lh2, v) - vc) / 0.05
    sv = np.sqrt((0.03 * dv) ** 2 + 0.0002 ** 2)
    r = (vc - v) / sv
    return r if mask is None else r[mask]


def main(d, out, keys=None):
    S = Setup(d)
    cal = fit_blank(S)

    def res_lig(p):
        return weighted_res("R1", S, cal, p[3], p[:3], [], p[4])
    r = least_squares(res_lig, [9.5, 16.0, 19.0, S.sheet["ligand_stock_nominal_mM"], 0.0], method="lm", max_nfev=4000)
    b_lig, cL = list(r.x[:3]), r.x[3]
    print("ligand", np.round(r.x, 4), "cost", round(r.cost, 1))
    keys = keys or [(1, 1, 1), (1, 1, 0), (1, 2, 0), (1, 2, 1), (2, 2, -2)]
    start = {(1, 1, 1): 17.0, (1, 1, 0): 13.0, (1, 2, 0): 19.5, (1, 2, 1): 26.0, (2, 2, -2): 13.5, (1, 1, -1): 5.0}
    ids = ["R2", "R3", "R4", "R5"]
    masks = {rid: None for rid in ids}
    v5, E5 = S.data["R5"]
    masks["R5"] = (E5 - cal["E0"]) / cal["s"] > -4.5      # acid part first

    def res_cu(p):
        cu = [(k[0], k[1], k[2], b) for k, b in zip(keys, p[:len(keys)])]
        return np.concatenate([weighted_res(rid, S, cal, cL, b_lig, cu, p[len(keys) + j], masks[rid])
                               for j, rid in enumerate(ids)])
    p0 = [start[k] for k in keys] + [0.0] * 4
    r = least_squares(res_cu, p0, method="lm", max_nfev=8000)
    # extend R5 until the first point that the model cannot reach
    cu = [(k[0], k[1], k[2], b) for k, b in zip(keys, r.x[:len(keys)])]
    c2 = dict(cal); c2["E0"] = cal["E0"] + r.x[-1]
    lh = logh_from_E(E5, c2)
    vc = titre("R5", S, cal, cL, b_lig, cu, lh, v5)
    bad = np.where((np.abs(vc - v5) > 0.010) & (lh > -9) & (-lh > 4.5))[0]
    cut = bad[0] if len(bad) else len(v5)
    masks["R5"] = np.arange(len(v5)) < cut
    r = least_squares(res_cu, r.x, method="lm", max_nfev=8000)
    print("copper", dict(zip(keys, np.round(r.x[:len(keys)], 4))), "R5 kept", cut, "cost", round(r.cost, 1))
    res = {"ligand_log_beta": dict(zip(["HL", "H2L", "H3L"], map(float, b_lig))),
           "copper_species": [{"p": k[0], "q": k[1], "r": k[2], "log_beta": float(b)} for k, b in zip(keys, r.x)],
           "ligand_stock_mM": float(cL), "pKw": float(cal["pKw"]), "_cost": float(r.cost)}
    Path(out).write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
