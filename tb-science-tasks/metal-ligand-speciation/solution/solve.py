"""Reference solution for metal-ligand-speciation.

Pipeline
  1. Equilibrium readings: for every addition, fit the 1 Hz mV trace (spikes
     removed) with E_inf + a exp(-t/tau_e) + b exp(-t/tau_s), tau_e and tau_s
     shared within a titration; fit the time-resolved spectra of the same
     addition with A_inf(lambda) + B(lambda) exp(-t/tau_s).
  2. Blank (strong acid vs titrant): E0, slope, acid/alkaline junction terms,
     pKw, titrant hydroxide and carbonate (carbonic acid constants fixed at
     their I = 0.1 M values).
  3. Ligand titration: three protonation constants, ligand stock
     concentration, E0 of that titration.
  4. Copper titrations, global: potentiometry + spectra (variable projection
     for molar absorptivities and a per-titration baseline that drifts
     linearly in time), E0 per titration, precipitation region in the 2:1
     titration excluded, species set chosen by forward selection / backward
     elimination with a significance threshold.
Writes results.json.
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")

DATA = Path(os.environ.get("MLS_DATA", "/app/data"))
OUT = Path(os.environ.get("MLS_OUT", "/app/output/results.json"))
LN10 = np.log(10.0)
LOGK_HCO3, LOGB_H2CO3 = 10.0, 16.2        # carbonate; refined from the blank
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ data
def load():
    sheet = json.loads((DATA / "run_sheet.json").read_text())
    runs = {}
    for r in sheet["runs"]:
        rid = r["run"]
        P = np.loadtxt(DATA / f"{rid}_potentiometry.csv", delimiter=",", skiprows=1)
        S = None
        if (DATA / f"{rid}_spectra.csv").exists():
            with open(DATA / f"{rid}_spectra.csv") as f:
                hdr = f.readline().strip().split(",")
            wl = np.array([float(h[1:]) for h in hdr[3:]])
            S = (wl, np.loadtxt(DATA / f"{rid}_spectra.csv", delimiter=",", skiprows=1))
        runs[rid] = {"sheet": r, "P": P, "S": S}
    return sheet, runs


def despike(E):
    from scipy.ndimage import median_filter
    m = median_filter(E, size=7, mode="nearest")
    return np.abs(E - m) < 0.4


def extract(run):
    """Equilibrium reading per addition.

    The autotitrator logs each addition until two successive 10-s window means
    agree; the end of each trace is therefore at equilibrium within ~0.1 mV
    even where a slow equilibrium makes the potential drift for minutes.
    Spikes are removed with a running median before averaging the last 10 s;
    the spectrum is the mean of those recorded in the same final window."""
    P = run["P"]
    adds = np.unique(P[:, 0]).astype(int)
    v, E, sE, dur, drift = [], [], [], [], []
    for k in adds:
        g = P[P[:, 0] == k]
        t, e = g[:, 1], g[:, 3]
        ok = despike(e)
        tt, ee = t[ok], e[ok]
        tail = tt >= tt.max() - 9.5
        E.append(ee[tail].mean())
        sE.append(np.sqrt(ee[tail].var(ddof=1) / tail.sum() + 0.03 ** 2))
        v.append(g[0, 2]); dur.append(t.max())
        early = (tt >= 10) & (tt <= 20)
        drift.append(ee[early].mean() - E[-1] if early.any() else 0.0)
    out = {"v": np.array(v), "E": np.array(E), "sE": np.array(sE), "dur": np.array(dur),
           "drift": np.array(drift)}
    if run["S"] is not None:
        wl, S = run["S"]
        A_inf = np.zeros((len(adds), len(wl)))
        nA = np.zeros(len(adds))
        ss, nn = np.zeros(len(wl)), 0
        for i, k in enumerate(adds):
            g = S[S[:, 0] == k]
            t, A = g[:, 1], g[:, 3:]
            m = t >= dur[i] - 10.5
            if m.sum() == 0:
                m = t == t.max()
            A_inf[i] = A[m].mean(0)
            nA[i] = m.sum()
            # noise per wavelength from successive-spectrum differences in the quiet tail
            if m.sum() >= 2:
                d = np.diff(A[m], axis=0)
                d -= d.mean(1, keepdims=True)
                ss += (d ** 2).sum(0) / 2.0; nn += len(d)
        out["sA"] = np.sqrt(ss / max(nn, 1))
        out["vA"] = 1.0 / nA
        out["wl"] = wl
        out["A"] = A_inf
    return out


# ------------------------------------------------------------------ chemistry
class Model:
    """Species table over components (M, L, H, C)."""

    def __init__(self, lig, pKw, cu=None, carbonate=True):
        rows, lb = [], []

        def add(s, b):
            rows.append(s); lb.append(b)
        add((1, 0, 0, 0), 0.0); add((0, 1, 0, 0), 0.0); add((0, 0, 1, 0), 0.0); add((0, 0, 0, 1), 0.0)
        add((0, 0, -1, 0), -pKw)
        for n, b in enumerate(lig, start=1):
            add((0, 1, n, 0), b)
        if carbonate:
            add((0, 0, 1, 1), LOGK_HCO3); add((0, 0, 2, 1), LOGB_H2CO3)
        self.cu_keys = []
        if cu:
            for key, b in cu.items():
                add((key[0], key[1], key[2], 0), b)
                self.cu_keys.append(key)
        self.A = np.array(rows, float)
        self.lb = np.array(lb, float)
        self.n0 = len(rows) - len(self.cu_keys)


def solve_batch(model, T, x0=None, iters=200):
    """T: (N,4) analytical totals; components with zero total get 1e-16."""
    A, lb = model.A, model.lb
    T = np.array(T, float)
    T[:, [0, 1, 3]] = np.maximum(T[:, [0, 1, 3]], 1e-16)
    N = len(T)
    x = np.tile(np.array([-6.0, -9.0, -5.0, -9.0]), (N, 1)) if x0 is None else x0.copy()
    scale = np.maximum(np.abs(T), 1e-12)
    for it in range(iters):
        lc = lb[None, :] + x @ A.T
        lc = np.minimum(lc, 2.0)
        c = 10.0 ** lc
        f = c @ A - T
        J = np.einsum("ns,sj,sk->njk", c, A, A) * LN10
        J += np.eye(4)[None] * 1e-30
        dx = np.linalg.solve(J, -f[..., None])[..., 0]
        m = np.max(np.abs(dx), axis=1, keepdims=True)
        dx = np.where(m > 1.0, dx / m, dx)
        x = x + dx
        if np.max(np.abs(f) / scale) < 1e-11:
            break
    c = 10.0 ** (lb[None, :] + x @ A.T)
    return x, c


def electrode(logh, E0, s, jH, jOH, pKw):
    h = 10.0 ** logh
    return E0 + s * logh + jH * h + jOH * 10.0 ** (-pKw) / h


# ------------------------------------------------------------------ titration geometry
def run_totals(sheet_run, v, cOH, cC, cL_mM, nominal):
    V = (sheet_run["made_up_to_mL"] + v) * 1e-3
    nM = sheet_run["Cu_stock_mL"] * nominal["Cu_mM"] * 1e-6
    nL = sheet_run["ligand_stock_mL"] * cL_mM * 1e-6
    nH = sheet_run["HNO3_mL"] * nominal["HNO3_M"] * 1e-3 + sheet_run["Cu_stock_mL"] * nominal["Cu_HNO3_mM"] * 1e-6
    TH = 2 * nL + nH - v * 1e-3 * cOH
    return np.c_[np.full_like(v, nM) / V, np.full_like(v, nL) / V, TH / V, v * 1e-3 * cC / V]


def parse_nominal(sheet):
    return {"Cu_mM": sheet["Cu_stock_mM"], "Cu_HNO3_mM": sheet["Cu_stock_HNO3_mM"],
            "HNO3_M": sheet["HNO3_stock_M"], "L_nominal_mM": sheet["ligand_stock_nominal_mM"],
            "NaOH_nominal_M": sheet["titrant_nominal_M"]}


# ------------------------------------------------------------------ fits
def fit_blank(ex, sr, nominal):
    """Strong acid vs titrant. The carbonate brought in by the titrant buffers
    the post-equivalence region; its two protonation constants are refined
    together with the electrode and titrant parameters."""
    global LOGK_HCO3, LOGB_H2CO3
    v, E, sE = ex["v"], ex["E"], np.maximum(ex["sE"], 0.02)
    cache = {}

    def model_E(p):
        E0, s, jH, jOH, pKw, cOH, cC, k1, k2 = p
        global LOGK_HCO3, LOGB_H2CO3
        LOGK_HCO3, LOGB_H2CO3 = k1, k1 + k2
        T = run_totals(sr, v, cOH, cC, 0.0, nominal)
        m = Model([], pKw, carbonate=True)
        x, _ = solve_batch(m, T, cache.get("x"))
        cache["x"] = x
        return electrode(x[:, 2], E0, s, jH, jOH, pKw)

    def res(p):
        return (model_E(p) - E) / sE
    # Gran-type start: E0 from the most acidic point with a Nernstian slope
    p0 = [E[0] - 59.16 * np.log10(sr["HNO3_mL"] * nominal["HNO3_M"] / (sr["made_up_to_mL"])), 59.16, 0.0, 0.0,
          13.78, nominal["NaOH_nominal_M"], 0.0005, 10.0, 6.2]
    lo = [-np.inf, 50, -500, -500, 13.0, 0.05, 0.0, 9.0, 5.5]
    hi = [np.inf, 62, 500, 500, 14.5, 0.15, 0.02, 11.0, 7.0]
    r = least_squares(res, p0, bounds=(lo, hi), x_scale=[1, 0.1, 10, 10, 0.01, 1e-4, 1e-4, 0.01, 0.01], max_nfev=600)
    J = r.jac
    cov = np.linalg.pinv(J.T @ J) * max(1.0, 2 * r.cost / max(len(E) - len(p0), 1))
    names = ["E0", "s", "jH", "jOH", "pKw", "cOH", "cC", "logK_HCO3", "logK_H2CO3"]
    model_E(r.x)
    log("blank chi2/dof %.2f" % (2 * r.cost / (len(E) - len(p0))),
        " ".join(f"{n}={x:.5g}±{np.sqrt(abs(cov[i, i])):.2g}" for i, (n, x) in enumerate(zip(names, r.x))))
    return dict(zip(names, r.x))


def fit_ligand(ex, sr, nominal, cal):
    v, E, sE = ex["v"], ex["E"], np.maximum(ex["sE"], 0.02)
    cache = {}

    def res(p):
        b1, b2, b3, cL, dE0 = p
        T = run_totals(sr, v, cal["cOH"], cal["cC"], cL, nominal)
        m = Model([b1, b2, b3], cal["pKw"])
        x, _ = solve_batch(m, T, cache.get("x"))
        cache["x"] = x
        return (electrode(x[:, 2], cal["E0"] + dE0, cal["s"], cal["jH"], cal["jOH"], cal["pKw"]) - E) / sE
    best = None
    for st in ([9.5, 16.5, 19.5], [10.0, 17.0, 20.0], [9.0, 15.5, 18.5]):
        r = least_squares(res, st + [nominal["L_nominal_mM"], 0.0],
                          x_scale=[0.01, 0.01, 0.01, 0.01, 0.1], max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    log("ligand chi2/dof %.2f" % (2 * best.cost / (len(E) - 5)), np.round(best.x, 4))
    return best.x


class MetalFit:
    def __init__(self, exs, runs, nominal, cal, lig, cL):
        self.ids = [r for r in ("R2", "R3", "R4", "R5") if r in exs]
        self.exs, self.runs, self.nom, self.cal, self.lig, self.cL = exs, runs, nominal, cal, lig, cL
        self.mask = {r: np.ones(len(exs[r]["v"]), bool) for r in self.ids}
        self.cache = {}
        self.wl = exs[self.ids[0]]["wl"]
        # spectral noise per wavelength from the extrapolation residual scale
        self.sA = np.sqrt(np.mean([exs[r]["sA"] ** 2 for r in self.ids], 0))
        self.sigE = {r: np.maximum(exs[r]["sE"], 0.02) for r in self.ids}

    def conc(self, keys, logb):
        out = {}
        m = Model(self.lig, self.cal["pKw"], cu=dict(zip(keys, logb)))
        for r in self.ids:
            ex = self.exs[r]
            T = run_totals(self.runs[r]["sheet"], ex["v"], self.cal["cOH"], self.cal["cC"], self.cL, self.nom)
            ck = (r, tuple(keys))
            x, c = solve_batch(m, T, self.cache.get(ck))
            self.cache[ck] = x
            out[r] = (x, c, m)
        return out

    def residuals(self, keys, p, want_spec=True, parts=False):
        nk = len(keys)
        logb, dE0 = p[:nk], p[nk:]
        cs = self.conc(keys, logb)
        resE, Crows, Arows, Grows, Wrows = [], [], [], [], []
        nR = len(self.ids)
        for j, r in enumerate(self.ids):
            ex = self.exs[r]; mk = self.mask[r]
            x, c, m = cs[r]
            Em = electrode(x[:, 2], self.cal["E0"] + dE0[j], self.cal["s"], self.cal["jH"], self.cal["jOH"], self.cal["pKw"])
            resE.append(((Em - ex["E"]) / self.sigE[r])[mk])
            if want_spec:
                # absorbing species: free Cu and all Cu complexes (concentration per Cu? no: per species)
                cols = [c[:, 0]] + [c[:, m.n0 + i] for i in range(nk)]
                Crows.append(np.stack(cols, 1)[mk])
                Arows.append(ex["A"][mk])
                Wrows.append(1.0 / np.sqrt(ex["vA"][mk] + 0.25 ** 2 / 6))
                n = mk.sum()
                k = np.arange(len(mk))[mk].astype(float)
                cum = np.cumsum(ex["dur"])[mk]
                G = np.zeros((n, 3 * nR))
                G[:, 3 * j] = 1.0; G[:, 3 * j + 1] = k / 100.0; G[:, 3 * j + 2] = cum / 3600.0
                Grows.append(G)
        rE = np.concatenate(resE)
        if not want_spec:
            return rE
        w = np.concatenate(Wrows)[:, None]
        C = np.vstack(Crows) * w; A = np.vstack(Arows) * w; G = np.vstack(Grows) * w
        xl = (self.wl - 600.0) / 300.0
        H = np.vstack([np.ones_like(xl), xl])
        # variable projection: A ~ C E + G B H
        Q, _ = np.linalg.qr(C)
        PA = A - Q @ (Q.T @ A)
        PG = G - Q @ (Q.T @ G)
        HHt = H @ H.T
        B = np.linalg.lstsq(PG, PA @ H.T @ np.linalg.inv(HHt), rcond=None)[0]
        R = (PA - PG @ B @ H) / self.sA[None, :]
        if parts:
            return rE, R
        return np.concatenate([rE, R.ravel()])

    def fit(self, keys, start, maxfev=200):
        nR = len(self.ids)
        p0 = np.r_[start, np.zeros(nR)]
        r = least_squares(lambda p: self.residuals(keys, p), p0, method="trf",
                          x_scale=np.r_[np.full(len(keys), 0.02), np.full(nR, 0.1)],
                          diff_step=1e-6, max_nfev=maxfev)
        rE, R = self.residuals(keys, r.x, parts=True)
        return r, float(rE @ rE), float((R ** 2).sum())


BASE = [(1, 1, 1), (1, 1, 0), (1, 2, 0)]
CANDIDATES = [(1, 2, 1), (1, 1, -1), (2, 2, -2), (1, 2, -1), (2, 1, 0), (2, 1, -1), (2, 2, -1)]


def guess_logb(key, cur):
    p, q, r = key
    b110 = cur.get((1, 1, 0), 13.0)
    # crude chemical starting values; refined by a 1-D scan
    if key == (1, 2, 1):
        return cur.get((1, 2, 0), b110 + 6) + 7
    if key == (1, 1, -1):
        return b110 - 8.5
    if key == (2, 2, -2):
        return 2 * b110 - 13
    if key == (1, 2, -1):
        return cur.get((1, 2, 0), b110 + 6) - 10
    if key == (2, 1, 0):
        return b110 + 3
    if key == (2, 1, -1):
        return b110 - 3
    if key == (2, 2, -1):
        return 2 * b110 - 6
    return b110


def main():
    sheet, runs = load()
    nominal = parse_nominal(sheet)
    exs = {}
    for rid, run in runs.items():
        exs[rid] = extract(run)
        log(f"{rid}: {len(exs[rid]['v'])} additions, longest wait {exs[rid]['dur'].max():.0f} s")
    cal = fit_blank(exs["B"], runs["B"]["sheet"], nominal)
    b1, b2, b3, cL, _ = fit_ligand(exs["R1"], runs["R1"]["sheet"], nominal, cal)
    lig = [b1, b2, b3]
    mf = MetalFit(exs, runs, nominal, cal, lig, cL)

    # precipitation in the metal-excess titration: fit without it first, then
    # flag the first addition from which the potential departs systematically
    def fit_set(keys, cur, maxfev=200):
        start = np.array([cur.get(k, guess_logb(k, cur)) for k in keys])
        r, cE, cS = mf.fit(keys, start, maxfev)
        return r, cE + cS, cE, cS

    r5 = "R5"
    ex5 = exs[r5]
    mf.mask[r5] = ex5["E"] < 0     # placeholder, set below
    # acid part only (pH below 4.5 judged from the blank calibration)
    ph5 = (ex5["E"] - cal["E0"]) / cal["s"]
    mf.mask[r5] = -ph5 < 4.5
    cur = {(1, 1, 1): 17.0, (1, 1, 0): 13.0, (1, 2, 0): 19.0, (2, 2, -2): 13.0}
    keys0 = BASE + [(2, 2, -2)]
    # rough start: scan log b110 on the potentiometry alone
    best = None
    for b110 in np.arange(10.0, 16.1, 1.0):
        st = {(1, 1, 1): b110 + 4, (1, 1, 0): b110, (1, 2, 0): b110 + 6, (2, 2, -2): 2 * b110 - 13}
        p = np.r_[[st[k] for k in keys0], np.zeros(len(mf.ids))]
        rr = mf.residuals(keys0, p, want_spec=False)
        if best is None or rr @ rr < best[0]:
            best = (rr @ rr, st)
    cur = best[1]
    r, chi, cE, cS = fit_set(keys0, cur, 300)
    cur = dict(zip(keys0, r.x[:len(keys0)]))
    log("initial", {k: round(v, 3) for k, v in cur.items()}, "chi2 %.0f (E %.0f, spec %.0f)" % (chi, cE, cS))
    # now examine R5 beyond the acid region
    mf.mask[r5] = np.ones(len(ex5["v"]), bool)
    p = np.r_[[cur[k] for k in keys0], r.x[len(keys0):]]
    rE = mf.residuals(keys0, p, want_spec=False)
    off = sum(mf.mask[x].sum() for x in mf.ids[:-1])
    dev = np.abs(rE[off:])
    bad = np.where((dev > 25) & (-ph5 > 4.5))[0]
    cut = bad[0] if len(bad) else len(dev)
    mf.mask[r5] = np.arange(len(dev)) < cut
    log(f"R5: precipitation/departure from addition {cut} (pH {-ph5[min(cut, len(dev) - 1)]:.2f}); {cut} kept")

    # forward selection from the base set
    keys = list(BASE)
    r, chi, cE, cS = fit_set(keys, cur, 300)
    cur.update(dict(zip(keys, r.x[:len(keys)])))
    nobs = len(r.fun)
    THRESH = 2.0 * (len(mf.wl) + 1) + 100.0
    log("selection threshold (scaled chi2 gain) %.0f" % THRESH)
    log("base", [round(x, 3) for x in r.x[:len(keys)]], "chi2 %.1f" % chi)
    history = [(tuple(keys), chi)]
    while True:
        trials = []
        for cand in CANDIDATES:
            if cand in keys:
                continue
            kk = keys + [cand]
            bestc = None
            g0 = guess_logb(cand, cur)
            for d in (-2.0, 0.0, 2.0):
                c2 = dict(cur); c2[cand] = g0 + d
                try:
                    rr, ch, _, _ = fit_set(kk, c2, 150)
                except Exception as e:
                    continue
                if bestc is None or ch < bestc[1]:
                    bestc = (rr, ch)
            if bestc:
                trials.append((bestc[1], cand, bestc[0]))
                log("  try", cand, "chi2 %.1f (gain %.1f)" % (bestc[1], chi - bestc[1]))
        if not trials:
            break
        trials.sort(key=lambda t: t[0])
        ch, cand, rr = trials[0]
        # significance: a new species brings one constant and one absorptivity per
        # wavelength, so the scaled gain must clearly exceed 2 x (n_lambda + 1)
        s2 = max(ch / (nobs - len(rr.x)), 1.0)
        if (chi - ch) / s2 < THRESH:
            break
        keys = keys + [cand]
        cur.update(dict(zip(keys, rr.x[:len(keys)])))
        chi = ch
        log("added", cand, "chi2 %.1f" % chi)
        history.append((tuple(keys), chi))
    # backward elimination
    changed = True
    while changed and len(keys) > 1:
        changed = False
        for k in list(keys):
            kk = [x for x in keys if x != k]
            rr, ch, _, _ = fit_set(kk, cur, 200)
            s2 = max(chi / (nobs - len(keys) - len(mf.ids)), 1.0)
            log("  drop", k, "chi2 %.1f (loss %.1f)" % (ch, ch - chi))
            if (ch - chi) / s2 < THRESH:
                keys = kk; chi = ch
                cur.update(dict(zip(keys, rr.x[:len(keys)])))
                changed = True
                log("removed", k)
                break
    r, chi, cE, cS = fit_set(keys, cur, 400)
    final = dict(zip(keys, r.x[:len(keys)]))
    log("final", {k: round(v, 4) for k, v in final.items()}, "chi2 %.1f E %.1f spec %.1f" % (chi, cE, cS))
    res = {
        "ligand_log_beta": {"HL": round(float(b1), 4), "H2L": round(float(b2), 4), "H3L": round(float(b3), 4)},
        "copper_species": [{"p": int(k[0]), "q": int(k[1]), "r": int(k[2]), "log_beta": round(float(v), 4)}
                           for k, v in sorted(final.items())],
        "titrant_hydroxide_M": round(float(cal["cOH"]), 6),
        "titrant_carbonate_M": round(float(cal["cC"]), 6),
        "ligand_stock_mM": round(float(cL), 4),
        "pKw": round(float(cal["pKw"]), 4),
        "electrode_slope_mV": round(float(cal["s"]), 3),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    log("wrote", OUT)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
