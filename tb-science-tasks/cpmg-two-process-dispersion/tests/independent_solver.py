"""Independent correct solver for cpmg-two-process-dispersion (authoring check; not run by
the verifier). Shares no code with solution/solve.py and differs in structure:

* works in R2eff space, R2eff = -ln(I / I0) / T with I0 the mean reference, errors
  propagated from a relative noise level pooled from all replicate pairs;
* propagators from eigendecompositions of the free and pulse generators and of the
  CPMG element (complex arithmetic), linear parameter scales, rad/s at 800 MHz;
* exchange at a site is accepted by an F-test (p < 1e-4) against the exact
  no-exchange model (which still contains offsets, finite pulses and R1);
* processes are found bottom-up: every exchanging site starts as its own process and
  the pair of groups whose merger costs least chi^2 is merged, as long as the cost is
  below the 1 - 1e-4 quantile of chi^2 with 2 degrees of freedom.

Usage: python3 independent_solver.py <data_dir> <out.json>
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2, f as fdist

data = Path(sys.argv[1])
meta = json.loads((data / "experiment.json").read_text())
Trel = meta["constant_time_relaxation_s"]
carrier = meta["carrier_ppm"]
fields = {int(k): v for k, v in meta["fields"].items()}
shiftA = {s["site"]: s["major_state_shift_ppm"] for s in meta["sites"]}
sites = list(shiftA)
tab = pd.read_csv(data / "cpmg_intensities.csv")
TOP = max(fields)

rel = []
for (s, fq, nu), g in tab.groupby(["site", "field_1H_MHz", "nu_cpmg_Hz"]):
    if len(g) == 2:
        i0 = tab[(tab.site == s) & (tab.field_1H_MHz == fq) & (tab.nu_cpmg_Hz == 0)].intensity.mean()
        rel.append((g.intensity.iloc[0] - g.intensity.iloc[1]) / np.sqrt(2) / i0)
noise = float(np.sqrt(np.mean(np.square(rel))))

pts = []
for (s, fq), g in tab.groupby(["site", "field_1H_MHz"]):
    ref = g[g.nu_cpmg_Hz == 0].intensity
    i0, n0 = ref.mean(), len(ref)
    for nu, h in g[g.nu_cpmg_Hz > 0].groupby("nu_cpmg_Hz"):
        im = h.intensity.mean()
        err = np.sqrt((noise * i0) ** 2 / len(h) / im ** 2 + noise ** 2 / n0) / Trel
        pts.append((s, fq, float(nu), -np.log(im / i0) / Trel, err))
pts = pd.DataFrame(pts, columns=["site", "f", "nu", "r2e", "err"])
by_site = {s: pts[pts.site == s].reset_index(drop=True) for s in sites}


def bm(oa, ob, w1, r2, r1, kex, pb):
    pa = 1 - pb
    kab, kba = pb * kex, pa * kex
    M = np.zeros((7, 7))
    for o, om, kout, peq in ((1, oa, kab, pa), (4, ob, kba, pb)):
        M[o:o + 3, o:o + 3] = [[-r2 - kout, -om, 0.0], [om, -r2 - kout, -w1], [0.0, w1, -r1 - kout]]
        M[o + 2, 0] = r1 * peq
    M[4:7, 1:4] += kab * np.eye(3)
    M[1:4, 4:7] += kba * np.eye(3)
    return M


def r2eff(site, fq, nus, dw_top, r2, kex, pb):
    fp = fields[fq]
    oa = 2 * np.pi * (shiftA[site] - carrier) * fp["n15_larmor_MHz"]
    ob = oa + dw_top * fp["n15_larmor_MHz"] / fields[TOP]["n15_larmor_MHz"]
    pw = fp["pulse_180_us"] * 1e-6
    lam0, V0 = np.linalg.eig(bm(oa, ob, 0.0, r2, fp["R1_per_s"], kex, pb))
    V0i = np.linalg.inv(V0)
    lam1, V1 = np.linalg.eig(bm(oa, ob, np.pi / pw, r2, fp["R1_per_s"], kex, pb))
    pulse = (V1 * np.exp(lam1 * pw)) @ np.linalg.inv(V1)
    m0 = np.array([1, 1 - pb, 0, 0, pb, 0, 0])
    out = []
    for nu in nus:
        free = (V0 * np.exp(lam0 * (1 / (2 * nu) - pw) / 2)) @ V0i
        mu, W = np.linalg.eig(free @ pulse @ free)
        m = ((W * mu ** int(round(2 * nu * Trel))) @ np.linalg.inv(W) @ m0).real
        out.append(-np.log(m[1] / (1 - pb)) / Trel)
    return np.array(out)


def site_res(site, dw, r2s, kex, pb):
    d = by_site[site]
    out = []
    for j, fq in enumerate(sorted(fields)):
        sel = d[d.f == fq]
        out.append((r2eff(site, fq, sel.nu.to_numpy(), dw, r2s[j], kex, pb) - sel.r2e.to_numpy()) / sel.err.to_numpy())
    return np.concatenate(out)


NF = len(fields)


def fit_group(group, starts):
    """One process (kex, pB) shared by the sites in group; returns (chi2, params)."""
    best = None
    for kex0, pb0, sgns in starts:
        p0 = [kex0, pb0]
        for s in group:
            d = by_site[s]
            top = d[d.f == TOP].sort_values("nu")
            rex = max(top.r2e.iloc[0] - top.r2e.iloc[-1], 0.2)
            p0.append(sgns.get(s, 1) * np.sqrt(rex * kex0 / (pb0 * (1 - pb0))))
            p0 += [d[d.f == fq].sort_values("nu").r2e.iloc[-1] for fq in sorted(fields)]
        lo = [10, 1e-4] + [-1e5, 0.1, 0.1] * len(group)
        hi = [3e4, 0.5] + [1e5, 60, 60] * len(group)
        p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)

        def fun(p):
            return np.concatenate([site_res(s, p[2 + 3 * i], p[3 + 3 * i:5 + 3 * i], p[0], p[1])
                                   for i, s in enumerate(group)])
        r = least_squares(fun, p0, bounds=(lo, hi), x_scale="jac", max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    return 2 * best.cost, best.x


GRID = [(k, q) for k in (250.0, 700.0, 2000.0) for q in (0.03, 0.1)]

# --- exchange test per site ---
exch, single = [], {}
for s in sites:
    d = by_site[s]
    r0 = least_squares(lambda p: site_res(s, 0.0, p, 0.0, 0.0), [7.0] * NF, x_scale="jac")
    c0 = 2 * r0.cost
    c1, p1 = min((fit_group([s], [(k, q, {s: sg})]) for k, q in GRID for sg in (1, -1)), key=lambda t: t[0])
    n = len(d)
    F = ((c0 - c1) / 3) / (c1 / (n - 3 - NF))
    pval = fdist.sf(F, 3, n - 3 - NF)
    print(f"{s}: chi2 noex {c0:.1f} ex {c1:.1f} p={pval:.2e}", flush=True)
    if pval < 1e-4:
        exch.append(s)
        single[s] = (c1, p1)

# --- bottom-up merging ---
groups = {(s,): single[s] for s in exch}
limit = chi2.ppf(1 - 1e-4, 2)
while len(groups) > 1:
    cands = []
    for a, b in itertools.combinations(groups, 2):
        g = a + b
        ka = np.exp(np.mean([np.log(groups[x][1][0]) for x in (a, b)]))
        pa = float(np.mean([groups[x][1][1] for x in (a, b)]))
        sg = {}
        for x in (a, b):
            for i, s in enumerate(x):
                sg[s] = np.sign(groups[x][1][2 + 3 * i]) or 1
        c, p = fit_group(list(g), [(groups[a][1][0], groups[a][1][1], sg), (groups[b][1][0], groups[b][1][1], sg),
                                   (ka, pa, sg)])
        cands.append((c - groups[a][0] - groups[b][0], a, b, c, p))
    dc, a, b, c, p = min(cands, key=lambda t: t[0])
    print(f"merge {a}+{b}: dchi2={dc:.1f}", flush=True)
    if dc > limit:
        break
    del groups[a], groups[b]
    groups[a + b] = (c, p)

# --- sign check per site within its group ---
mhz = fields[TOP]["n15_larmor_MHz"]
procs = []
for g, (c, p) in groups.items():
    for i, s in enumerate(g):
        sg = {t: np.sign(p[2 + 3 * j]) or 1 for j, t in enumerate(g)}
        sg[s] = -sg[s]
        c2, p2 = fit_group(list(g), [(p[0], p[1], sg)])
        if c2 < c:
            c, p = c2, p2
    procs.append(dict(kex_per_s=float(p[0]), pB=float(p[1]),
                      dw_ppm={s: float(abs(p[2 + 3 * i]) / (2 * np.pi * mhz)) for i, s in enumerate(g)}))
procs.sort(key=lambda d: -d["kex_per_s"])
Path(sys.argv[2]).write_text(json.dumps(dict(processes=procs), indent=2) + "\n")
print(f"noise={noise:.5f}")
print(json.dumps(dict(processes=procs), indent=2))
