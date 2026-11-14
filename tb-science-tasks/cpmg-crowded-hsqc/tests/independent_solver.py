"""Independent correct solver for cpmg-crowded-hsqc (authoring check; not run by
the verifier). Shares no code with solution/ and differs in structure:

Peak intensities
* peak picking first (10 sigma, noise from the replicate reference pair), on the mean
  reference plane after subtracting a quadratic baseline fitted to its weakest points; maxima are assigned to listed sites by optimal matching
  (Hungarian algorithm) inside the listing tolerance; a site without its own maximum
  (hidden in an overlap) is added at its listed position; other maxima are unassigned;
* shapes from one full-grid fit of the mean reference image (all peaks + quadratic
  baseline); each overlapped pair is then refitted against every plane at once (its
  amplitude ratio changes between planes), with all other peaks and baselines fixed;
* plane amplitudes from one full-plane linear solve (all shapes + quadratic baseline).
Dispersion analysis
* R2eff space with a noise level pooled from replicate pairs, scaled up per site by its own
  exchange-fit chi^2/dof when that exceeds 1 (overlapped peaks); eigendecomposition
  propagators including the CPMG-element power; exchange per site by F-test
  (p < 1e-4); processes found bottom-up by merging the cheapest pair of groups while the
  chi^2 cost stays below the 1 - 1e-4 quantile of chi^2(2).

Usage: python3 independent_solver.py <data_dir> <out.json>
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.stats import chi2, f as fdist

data = Path(sys.argv[1])
meta = json.loads((data / "experiment.json").read_text())
Trel = meta["constant_time_relaxation_s"]
carrier = meta["carrier_ppm"]
fields = {int(k): v for k, v in meta["fields"].items()}
shiftA = {s["site"]: s["major_state_n15_shift_ppm"] for s in meta["sites"]}
listedH = {s["site"]: s["h1_shift_ppm"] for s in meta["sites"]}
sites = list(shiftA)
TOP = max(fields)
ax = meta["axes"]
Hax = np.linspace(ax["h1_ppm"]["start_ppm"], ax["h1_ppm"]["end_ppm"], ax["h1_ppm"]["points"])
Nax = np.linspace(ax["n15_ppm"]["start_ppm"], ax["n15_ppm"]["end_ppm"], ax["n15_ppm"]["points"])
planes = pd.read_csv(data / "planes.csv")


def peak2d(n, h, cn, ch, wn, wh):
    return np.outer(1 / (1 + ((n - cn) / wn) ** 2), 1 / (1 + ((h - ch) / wh) ** 2))


def quad_basis(n, h):
    x = (h - h.mean()) / (h.max() - h.mean())
    y = (n - n.mean()) / (n.max() - n.mean())
    Y, X = np.meshgrid(y, x, indexing="ij")
    return np.column_stack([np.ones(Y.size), Y.ravel(), X.ravel(), (Y ** 2).ravel(), (X ** 2).ravel(), (Y * X).ravel()])


QB = quad_basis(Nax, Hax)
rows = []
for fq in sorted(fields):
    pl = planes[planes.field_1H_MHz == fq].sort_values("plane")
    cube = np.load(data / f"hsqc_planes_{fq}MHz.npy").astype(float) / pl.scans.to_numpy(float)[:, None, None]
    nus = pl.nu_cpmg_Hz.to_numpy()
    refk = np.where(nus == 0)[0]
    lowk = np.where((nus > 0) & (nus <= 100))[0]
    ref = cube[refk].mean(0)
    low = cube[lowk].mean(0)
    # baseline-subtracted reference for peak picking (quadratic fitted to the weakest 60 % of points)
    flat = ref.ravel()
    msk = flat < np.quantile(flat, 0.6)
    cb, *_ = np.linalg.lstsq(QB[msk], flat[msk], rcond=None)
    rb = ref - (QB @ cb).reshape(ref.shape)
    sd = np.std(cube[refk[0]] - cube[refk[1]]) / 2.0     # noise of the reference mean, from its replicate pair
    mx = (rb == maximum_filter(rb, size=5)) & (rb > 10 * sd)
    picks = np.array([(Nax[i], Hax[j]) for i, j in zip(*np.nonzero(mx))])
    cost = np.full((len(sites), len(picks)), 1e6)
    for a_, s in enumerate(sites):
        dn = (picks[:, 0] - shiftA[s]) / 0.15
        dh = (picks[:, 1] - listedH[s]) / 0.035
        ok = (np.abs(dn) < 1) & (np.abs(dh) < 1)
        cost[a_, ok] = (dn ** 2 + dh ** 2)[ok]
    ra, ca = linear_sum_assignment(cost)
    comps, used = [], set()
    for a_, c in zip(ra, ca):
        if cost[a_, c] < 1e6:
            comps.append([sites[a_], shiftA[sites[a_]], picks[c][1]])
            used.add(c)
    for s in sites:
        if s not in [c[0] for c in comps]:
            comps.append([s, shiftA[s], listedH[s]])
    for c in range(len(picks)):
        if c not in used and not any(abs(picks[c][0] - x[1]) < 0.3 and abs(picks[c][1] - x[2]) < 0.035 for x in comps):
            comps.append([None, picks[c][0], picks[c][1]])
    K = len(comps)
    lo, hi, p0 = [], [], []
    for s, cn, ch in comps:
        dn, dh = (0.08, 0.035) if s else (0.25, 0.05)
        p0 += [cn, ch, 0.2, 0.03]
        lo += [cn - dn, ch - dh, 0.02, 0.004]
        hi += [cn + dn, ch + dh, 0.8, 0.08]

    def shapes(p, n, h):
        return np.column_stack([peak2d(n, h, *p[4 * m:4 * m + 4]).ravel() for m in range(K)])

    # global shape fit on the reference image, full grid, quadratic baseline, amplitudes linear
    QBs = quad_basis(Nax[::2], Hax[::2])
    refs = ref[::2, ::2].ravel()

    def res_ref(p):          # every 2nd grid point in each dimension; overlaps are refitted at full resolution below
        X = np.hstack([shapes(p, Nax[::2], Hax[::2]), QBs])
        a, *_ = np.linalg.lstsq(X, refs, rcond=None)
        return (X @ a - refs) / sd
    p = least_squares(res_ref, np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9), bounds=(lo, hi),
                      x_scale="jac", max_nfev=25).x
    # overlapped pairs: refit their shapes against every plane at once (their amplitude ratio changes
    # from plane to plane), with all other peaks and each plane's baseline fixed at the current solve
    Yall = cube.reshape(len(pl), -1)
    wpl = np.sqrt(pl.scans.to_numpy(float))
    for _ in range(2):
        X = np.hstack([shapes(p, Nax, Hax), QB])
        Aall = np.linalg.lstsq(X, Yall.T, rcond=None)[0]
        for i, j in itertools.combinations(range(K), 2):
            if abs(p[4 * i] - p[4 * j]) < 0.5 and abs(p[4 * i + 1] - p[4 * j + 1]) < 0.06:
                grp = [i, j]
                jn = (Nax >= min(p[4 * i], p[4 * j]) - 0.9) & (Nax <= max(p[4 * i], p[4 * j]) + 0.9)
                jh = (Hax >= min(p[4 * i + 1], p[4 * j + 1]) - 0.12) & (Hax <= max(p[4 * i + 1], p[4 * j + 1]) + 0.12)
                sel = (jn[:, None] & jh[None, :]).ravel()
                oth = [m for m in range(K) if m not in grp] + list(range(K, K + 6))
                R = Yall[:, sel] - (X[sel][:, oth] @ Aall[oth]).T          # planes x points
                n_, h_ = Nax[jn], Hax[jh]

                def res_pair(q, R=R, n_=n_, h_=h_):
                    S = np.column_stack([peak2d(n_, h_, *q[0:4]).ravel(), peak2d(n_, h_, *q[4:8]).ravel()])
                    a = np.linalg.lstsq(S, R.T, rcond=None)[0]
                    return ((S @ a - R.T) * wpl[None, :]).ravel() / sd
                lo2 = lo[4 * i:4 * i + 4] + lo[4 * j:4 * j + 4]
                hi2 = hi[4 * i:4 * i + 4] + hi[4 * j:4 * j + 4]
                q0 = np.clip(np.concatenate([p[4 * i:4 * i + 4], p[4 * j:4 * j + 4]]), np.array(lo2) + 1e-9,
                             np.array(hi2) - 1e-9)
                q = least_squares(res_pair, q0, bounds=(lo2, hi2), x_scale="jac").x
                p[4 * i:4 * i + 4], p[4 * j:4 * j + 4] = q[:4], q[4:]
    X = np.hstack([shapes(p, Nax, Hax), QB])
    sol = np.linalg.lstsq(X, cube.reshape(len(pl), -1).T, rcond=None)[0]
    for m, c in enumerate(comps):
        if c[0]:
            for r, row in enumerate(pl.itertuples()):
                rows.append((c[0], fq, float(row.nu_cpmg_Hz), int(row.replicate), sol[m, r]))
    print(f"field {fq}: {len(picks)} maxima, {K} components", flush=True)
tab = pd.DataFrame(rows, columns=["site", "field_1H_MHz", "nu_cpmg_Hz", "replicate", "intensity"])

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
        # overlapped peaks have larger amplitude errors than the pooled estimate: scale this site's
        # errors by its own exchange-fit chi^2/dof when that exceeds 1, then refit
        scale = np.sqrt(max(c1 / (n - 3 - NF), 1.0))
        if scale > 1.0:
            by_site[s]["err"] = by_site[s]["err"] * scale
            c1, p1 = c1 / scale ** 2, p1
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
