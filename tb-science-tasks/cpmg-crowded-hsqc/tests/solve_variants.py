"""Authoring copy of solution/solve.py with the switches used for the README's rejected
routes (not run by the verifier). CPMG_VARIANT=cr replaces the exact propagator by the
Carver-Richards closed form; EXTRACT_VARIANT (read by extract_variants.py) selects the peak
extraction: unset = the reference whole-plane model, window = cluster windows with a local
constant background, window_lin = cluster windows with a local constant + linear background.
With both unset this script gives the same result as solution/solve.py.
"""
"""Reference solution: peak intensities from raw 2D planes (extract.py), then exchange processes, their kinetics and per-site shift differences
from two-field 15N constant-time CPMG relaxation dispersion (exact Bloch-McConnell model).

Stages
1. Per-site fits of the raw intensities with the exact model (finite off-resonance
   pulses, R1, offsets): a no-exchange model (R2 and reference intensity per field) and
   a two-site exchange model (kex, pB, signed delta-delta in addition), multi-start over
   kex, pB and the sign. The noise level of each site and field is estimated from the
   exchange-model residuals. A site exchanges if the exchange model lowers chi^2 by more
   than the significance threshold. Off-resonance pulse effects alone produce apparent
   R2,eff dispersion at sites far from the carrier; the exact no-exchange model absorbs it.
2. Process count and assignment: exchanging sites with well-determined kex are clustered
   in ln kex; global fits with 1, 2 and 3 processes are compared, and every weakly
   determined site is tried in each process. Extra processes / reassignments are kept
   only if chi^2 drops by more than the threshold.
3. Final global fit: per process kex and pB; per site signed delta-delta, R2 and I0 per field.
"""
import itertools
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/data")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/root/results/exchange_processes.json")
VARIANT = os.environ.get("CPMG_VARIANT", "exact")     # authoring switch for shortcut studies
TWO_PI = 2 * np.pi
DCHI2_SITE = 30.0      # significance threshold, 3 extra parameters (p ~ 1e-6)
DCHI2_PROC = float(os.environ.get("DCHI2_PROC", 30.0))      # threshold for an extra process (2 parameters) or a reassignment

meta = json.loads((DATA / "experiment.json").read_text())
T = meta["constant_time_relaxation_s"]
CARRIER = meta["carrier_ppm"]
FIELDS = sorted(int(f) for f in meta["fields"])
FP = {int(f): v for f, v in meta["fields"].items()}
SITES = [s["site"] for s in meta["sites"]]
DELTA_A = {s["site"]: s["major_state_n15_shift_ppm"] for s in meta["sites"]}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_variants import extract                         # noqa: E402
df = extract(DATA)
DATA_K = {}
for s in SITES:
    for f in FIELDS:
        g = df[(df.site == s) & (df.field_1H_MHz == f)]
        DATA_K[(s, f)] = (g.nu_cpmg_Hz.to_numpy(float), g.intensity.to_numpy(float))
NUS = sorted(set(df.nu_cpmg_Hz) - {0})


def gen(omA, omB, w1, r2, r1, kex, pb):
    pa = 1 - pb
    kab, kba = pb * kex, pa * kex
    L = np.zeros((7, 7))
    for om, k_out, peq, o in ((omA, kab, pa, 1), (omB, kba, pb, 4)):
        L[o, o] = L[o + 1, o + 1] = -r2 - k_out
        L[o + 2, o + 2] = -r1 - k_out
        L[o, o + 1], L[o + 1, o] = -om, om
        L[o + 1, o + 2], L[o + 2, o + 1] = -w1, w1
        L[o + 2, 0] = r1 * peq
    for i in range(3):
        L[4 + i, 1 + i] += kab
        L[1 + i, 4 + i] += kba
    return L


def ratios(site, f, dd, r2, kex, pb):
    """I(nu)/I0 for every CPMG frequency (dict)."""
    fp = FP[f]
    mhz = fp["n15_larmor_MHz"]
    omA = TWO_PI * (DELTA_A[site] - CARRIER) * mhz
    dw = TWO_PI * dd * mhz
    pw = fp["pulse_180_us"] * 1e-6
    r1 = fp["R1_per_s"]
    if VARIANT == "cr":
        return {nu: np.exp(-r2eff_cr(nu, dw, r2, kex, pb) * T) for nu in NUS}
    if VARIANT == "onres":
        omA = 0.0
    if VARIANT == "idealpulse":
        pw = 1e-8
    Lp = gen(omA, omA + dw, np.pi / pw, r2, r1, kex, pb)
    P = expm(Lp * pw)
    L0 = gen(omA, omA + dw, 0.0, r2, r1, kex, pb)
    lam, V = np.linalg.eig(L0)                 # free precession for every delay from one eigensystem
    Vi = np.linalg.inv(V)
    m0 = np.array([1, 1 - pb, 0, 0, pb, 0, 0])
    out = {}
    for nu in NUS:
        tau = 1 / (2 * nu)
        half = ((V * np.exp(lam * (tau - pw) / 2)) @ Vi).real
        m = np.linalg.matrix_power(half @ P @ half, int(round(2 * nu * T))) @ m0
        out[nu] = m[1] / (1 - pb)
    return out


def r2eff_cr(nu, dw, r2, kex, pb):
    """Carver-Richards (ideal pulses, on resonance) - authoring shortcut only."""
    if kex <= 0 or pb <= 0 or dw == 0:
        return r2
    pa = 1 - pb
    tcp = 1 / (2 * nu)
    psi = kex ** 2 - dw ** 2
    zeta = -2 * dw * kex * (pa - pb)
    sq = np.sqrt(psi ** 2 + zeta ** 2)
    ep = tcp / np.sqrt(2) * np.sqrt(psi + sq)
    em = tcp / np.sqrt(2) * np.sqrt(max(-psi + sq, 0.0))
    dp = 0.5 * (1 + (psi + 2 * dw ** 2) / sq)
    dm = 0.5 * (-1 + (psi + 2 * dw ** 2) / sq)
    return r2 + 0.5 * (kex - np.arccosh(max(dp * np.cosh(ep) - dm * np.cos(em), 1.0)) / tcp)


def site_resid(site, dd, r2s, i0s, kex, pb, sig):
    out = []
    for j, f in enumerate(FIELDS):
        nu, y = DATA_K[(site, f)]
        rr = ratios(site, f, dd, r2s[j], kex, pb)
        pred = np.array([i0s[j] * (1.0 if n == 0 else rr[n]) for n in nu])
        out.append((pred - y) / sig[(site, f)])
    return np.concatenate(out)


def i0_guess(site, f):
    nu, y = DATA_K[(site, f)]
    return y[nu == 0].mean()


SIG = {k: 0.003 * i0_guess(*k) for k in DATA_K}          # provisional, replaced in stage 1


# ---------------- stage 1: per-site model choice ----------------
def fit_noex(site):
    th0 = [np.log(7.0)] * len(FIELDS) + [i0_guess(site, f) for f in FIELDS]
    nf = len(FIELDS)
    fun = lambda th: site_resid(site, 0.0, np.exp(th[:nf]), th[nf:], 0.0, 0.0, SIG)
    return least_squares(fun, th0, x_scale="jac")


def fit_ex_site(site):
    nf = len(FIELDS)

    def fun(th):
        return site_resid(site, th[2], np.exp(th[3:3 + nf]), th[3 + nf:], np.exp(th[0]),
                          1 / (1 + np.exp(-th[1])), SIG)
    best = None
    for kex0, pb0, dd0 in itertools.product((300.0, 1500.0), (0.05,), (0.6, 2.5)):
        for sgn in (+1, -1):
            th0 = [np.log(kex0), np.log(pb0 / (1 - pb0)), sgn * dd0] + [np.log(7.0)] * nf + \
                  [i0_guess(site, f) for f in FIELDS]
            r = least_squares(fun, th0, x_scale="jac", max_nfev=200,
                              bounds=([np.log(20), -7, -15] + [-3] * nf + [0] * nf,
                                      [np.log(2e4), 0, 15] + [5] * nf + [np.inf] * nf))
            if best is None or r.cost < best.cost:
                best = r
    return best


def stage1():
    res = {}
    for s in SITES:
        rn, rx = fit_noex(s), fit_ex_site(s)
        nf = len(FIELDS)
        # noise per field from the exchange-model residuals; chi^2 rescaled accordingly
        scale = []
        for j, f in enumerate(FIELDS):
            n = DATA_K[(s, f)][0].size
            seg = rx.fun[sum(DATA_K[(s, ff)][0].size for ff in FIELDS[:j]):][:n]
            fac = np.sqrt(np.sum(seg ** 2) / (n - (3 / nf + 2)))
            SIG[(s, f)] *= fac
            scale.append(np.full(n, fac))
        scale = np.concatenate(scale)
        rn.cost = 0.5 * np.sum((rn.fun / scale) ** 2)
        rx.cost = 0.5 * np.sum((rx.fun / scale) ** 2)
        rx.jac = rx.jac / scale[:, None]
        J = rx.jac
        try:
            cov = np.linalg.inv(J.T @ J)
            se_lnk = np.sqrt(cov[0, 0])
        except np.linalg.LinAlgError:
            se_lnk = np.inf
        res[s] = dict(dchi2=2 * (rn.cost - rx.cost), lnk=rx.x[0], se_lnk=se_lnk, x=rx.x)
        print(f"{s}: dchi2={res[s]['dchi2']:.1f} kex={np.exp(rx.x[0]):.0f} (se ln {se_lnk:.3f}) "
              f"pB={1 / (1 + np.exp(-rx.x[1])):.4f} dd={rx.x[2]:+.3f}", flush=True)
    return res


# ---------------- global fits ----------------
def global_fit(assign, nproc, seeds):
    """assign: {site: process index}; seeds: per-site stage-1 parameter vectors."""
    sites = sorted(assign, key=SITES.index)
    nf = len(FIELDS)
    ns = 1 + 2 * nf
    npar = 2 * nproc + ns * len(sites)
    th0 = np.zeros(npar)
    for p in range(nproc):
        mem = [s for s in sites if assign[s] == p]
        th0[2 * p] = np.median([seeds[s][0] for s in mem])
        th0[2 * p + 1] = np.median([seeds[s][1] for s in mem])
    for i, s in enumerate(sites):
        th0[2 * nproc + ns * i: 2 * nproc + ns * (i + 1)] = seeds[s][2:]
    sizes = [sum(DATA_K[(s, f)][0].size for f in FIELDS) for s in sites]
    offs = np.cumsum([0] + sizes)
    sp = lil_matrix((offs[-1], npar), dtype=int)
    for i, s in enumerate(sites):
        sp[offs[i]:offs[i + 1], 2 * assign[s]:2 * assign[s] + 2] = 1
        sp[offs[i]:offs[i + 1], 2 * nproc + ns * i: 2 * nproc + ns * (i + 1)] = 1

    def fun(th):
        out = []
        for i, s in enumerate(sites):
            p = assign[s]
            q = th[2 * nproc + ns * i: 2 * nproc + ns * (i + 1)]
            out.append(site_resid(s, q[0], np.exp(q[1:1 + nf]), q[1 + nf:], np.exp(th[2 * p]),
                                  1 / (1 + np.exp(-th[2 * p + 1])), SIG))
        return np.concatenate(out)
    r = least_squares(fun, th0, x_scale="jac", jac_sparsity=sp, max_nfev=300)
    r.sites, r.nproc, r.assign = sites, nproc, dict(assign)
    return r


def cluster(lnks, m):
    """Partition sorted ln kex values into m contiguous groups minimising within-group spread."""
    order = np.argsort(lnks)
    best = None
    for cuts in itertools.combinations(range(1, len(order)), m - 1):
        groups = np.split(order, cuts)
        cost = sum(np.sum((lnks[g] - lnks[g].mean()) ** 2) for g in groups)
        if best is None or cost < best[0]:
            best = (cost, groups)
    return best[1]


if __name__ == "__main__":
    st1 = stage1()
    exch = [s for s in SITES if st1[s]["dchi2"] > DCHI2_SITE]
    if VARIANT == "rexthresh":      # heuristic: R2,eff(25 Hz) - R2,eff(1000 Hz) above 0.5 s^-1 at the top field
        f = FIELDS[-1]
        exch = []
        for s in SITES:
            nu, y = DATA_K[(s, f)]
            r = -np.log(y[nu > 0] / y[nu == 0].mean()) / T
            if r[nu[nu > 0] == min(NUS)].mean() - r[nu[nu > 0] == max(NUS)].mean() > 0.5:
                exch.append(s)
    strong = [s for s in exch if st1[s]["se_lnk"] < 0.15]
    weak = [s for s in exch if s not in strong]
    print("exchanging:", exch, "strong:", strong, "weak:", weak, flush=True)
    seeds = {s: st1[s]["x"] for s in exch}
    lnks = np.array([st1[s]["lnk"] for s in strong])

    def fit_with(m):
        groups = cluster(lnks, m)
        base = {strong[i]: p for p, g in enumerate(groups) for i in g}
        # weak sites: start in the process with the nearest kex, then try every alternative
        cen = [np.mean(lnks[g]) for g in groups]
        assign = dict(base)
        for s in weak:
            assign[s] = int(np.argmin([abs(st1[s]["lnk"] - c) for c in cen]))
        r = global_fit(assign, m, seeds)
        for s in weak:
            for p in range(m):
                if p == r.assign[s]:
                    continue
                trial = dict(r.assign)
                trial[s] = p
                r2 = global_fit(trial, m, seeds)
                if 2 * (r.cost - r2.cost) > DCHI2_PROC:
                    r = r2
        return r

    best = fit_with(1)
    print(f"1 process: chi2={2 * best.cost:.1f}", flush=True)
    for m in (() if VARIANT == "oneproc" else (2, 3)):
        if m > len(strong):
            break
        r = fit_with(m)
        print(f"{m} processes: chi2={2 * r.cost:.1f}", flush=True)
        if 2 * (best.cost - r.cost) > DCHI2_PROC:
            best = r
        else:
            break
    # processes made only of weakly determined sites: try every subset of weak sites as a new
    # process, then re-place every weak site; keep a change only if chi^2 drops by > DCHI2_PROC
    def seeds_from(r):
        nf_, ns_ = len(FIELDS), 1 + 2 * len(FIELDS)
        out = {k: v.copy() for k, v in seeds.items()}
        for j, t in enumerate(r.sites):
            out[t][2:] = r.x[2 * r.nproc + ns_ * j: 2 * r.nproc + ns_ * (j + 1)]
            out[t][0], out[t][1] = r.x[2 * r.assign[t]], r.x[2 * r.assign[t] + 1]
        return out
    improved = True
    while improved and weak:
        improved = False
        best_new = None
        for k in range(1, len(weak) + 1):
            for sub in itertools.combinations(weak, k):
                trial = dict(best.assign)
                for t in sub:
                    trial[t] = best.nproc
                if set(trial.values()) != set(range(best.nproc + 1)) or any(
                        sum(1 for v in trial.values() if v == p) == 0 for p in range(best.nproc)):
                    continue
                sd = seeds_from(best)
                for t in sub:          # new process starts from the members' own single-site kex, pB
                    sd[t] = seeds[t].copy()
                r = global_fit(trial, best.nproc + 1, sd)
                if best_new is None or r.cost < best_new.cost:
                    best_new = r
        if best_new is not None and 2 * (best.cost - best_new.cost) > DCHI2_PROC:
            print(f"new weak-site process {sorted(t for t in best_new.assign if best_new.assign[t] == best.nproc)}: "
                  f"dchi2={2 * (best.cost - best_new.cost):.1f}", flush=True)
            best = best_new
            improved = True
        for t in weak:
            for p in range(best.nproc):
                if p == best.assign[t]:
                    continue
                trial = dict(best.assign)
                trial[t] = p
                if any(sum(1 for v in trial.values() if v == q) == 0 for q in range(best.nproc)):
                    continue
                r = global_fit(trial, best.nproc, seeds_from(best))
                if 2 * (best.cost - r.cost) > 1e-6 and r.cost < best.cost:
                    print(f"move {t} -> process {p}: dchi2={2 * (best.cost - r.cost):.1f}", flush=True)
                    best = r
    # backward elimination: merge two processes whenever the merge costs less than DCHI2_PROC
    while best.nproc > 1:
        cands = []
        for a, b in itertools.combinations(range(best.nproc), 2):
            remap = {}
            k = 0
            for p in range(best.nproc):
                if p == b:
                    continue
                remap[p] = k
                k += 1
            remap[b] = remap[a]
            trial = {t: remap[v] for t, v in best.assign.items()}
            cands.append(global_fit(trial, best.nproc - 1, seeds_from(best)))
        r = min(cands, key=lambda c: c.cost)
        if 2 * (r.cost - best.cost) < DCHI2_PROC:
            print(f"merge back to {r.nproc} processes: dchi2={2 * (r.cost - best.cost):.1f}", flush=True)
            best = r
            for t in weak + [x for x in best.sites if x not in weak]:
                for p in range(best.nproc):
                    if p == best.assign[t]:
                        continue
                    trial = dict(best.assign)
                    trial[t] = p
                    if any(sum(1 for v in trial.values() if v == q) == 0 for q in range(best.nproc)):
                        continue
                    r2 = global_fit(trial, best.nproc, seeds_from(best))
                    if r2.cost < best.cost:
                        best = r2
        else:
            break
    # final sign check per site in the chosen global model
    nf = len(FIELDS)
    ns = 1 + 2 * nf
    for i, s in enumerate(best.sites):
        alt = {k: v.copy() for k, v in seeds.items()}
        th = best.x
        for j, t in enumerate(best.sites):
            alt[t][2:] = th[2 * best.nproc + ns * j: 2 * best.nproc + ns * (j + 1)]
        for p in range(best.nproc):
            for t in best.sites:
                if best.assign[t] == p:
                    alt[t][0], alt[t][1] = th[2 * p], th[2 * p + 1]
        alt[s][2] = -alt[s][2]
        r = global_fit(best.assign, best.nproc, alt)
        if r.cost < best.cost - 1e-6:
            best = r
    procs = []
    for p in range(best.nproc):
        dw = {s: round(float(abs(best.x[2 * best.nproc + ns * i])), 5)
              for i, s in enumerate(best.sites) if best.assign[s] == p}
        procs.append(dict(kex_per_s=round(float(np.exp(best.x[2 * p])), 3),
                          pB=round(float(1 / (1 + np.exp(-best.x[2 * p + 1]))), 6), dw_ppm=dw))
    procs.sort(key=lambda d: -d["kex_per_s"])
    dof = best.fun.size - best.x.size
    print(f"variant={VARIANT} chi2/dof={2 * best.cost / dof:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(processes=procs), indent=2) + "\n")
    print(json.dumps(dict(processes=procs), indent=2))
