"""Reference solution: global Lamm-equation analysis of all three cells.

1. Read the raw scans, remove integer fringe-count jumps, drop glitched scans.
2. Fit monomer <-> n-mer with finite kinetics, hydrodynamic non-ideality
   s(c) = s0 / (1 + ks c), a non-participating species and the buffer-mismatch
   signal (one or two redistributing components, each with its own s and D); time-invariant and per-scan (radial-invariant) offsets are
   eliminated by double-centring; meniscus and loading of every cell are fitted.
3. Choose n (2 to 5), and whether the non-participating species, the non-ideality
   term and a second buffer component are needed, by the Bayesian information criterion with the noise variance
   estimated from the best fit.
4. Report infinite-dilution s20,w values and write the results.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reffit as R  # noqa: E402

DATA = os.environ.get("AUC_DATA", "/app/data")
OUT = os.environ.get("AUC_OUT", "/app/output/results.json")
S_OLIG0 = {2: 3.4, 3: 4.2, 4: 5.0, 5: 5.6}


def start(n, agg, ks, s_agg=None, mic=False):
    x0 = [2.3, S_OLIG0[n], np.log10(8.0), -2.0]
    lb, ub = [1, 2, -1, -5], [4, 9, 3, 1]
    if agg:
        x0 += [s_agg, np.log10(2.5)]; lb += [S_OLIG0[n] * 0.9, -0.5]; ub += [40, 1]
        if ks:
            x0 += [0.03]; lb += [0.0]; ub += [0.3]
    x0 += [0.2, np.log10(5.0)]; lb += [0.0, -0.5]; ub += [1.5, 1.5]
    if mic:
        x0 += [1.0, np.log10(5.0)]; lb += [0.3, -0.5]; ub += [4.0, 1.5]
    if ks:
        x0 += [0.005]; lb += [0.0]; ub += [0.05]
    x0 += [4.0, 12.0, 34.0, 6.02, 6.04, 6.03]
    lb += [0.5] * 3 + [5.98] * 3; ub += [80] * 3 + [6.08] * 3
    return x0, lb, ub


def agg_start(data, n, ks, mic=False):
    """Coarse profile: residual at the starting point for several aggregate s values."""
    m = R.Model(data, n, True, use_buf=True, use_ks=ks, use_mic=mic, N=300, dt=20.0)
    grid = [6.0, 7.5, 9.0, 11.0, 14.0, 18.0, 24.0]
    cost = [float((m.residuals(np.array(start(n, True, ks, s, mic)[0])) ** 2).sum()) for s in grid]
    return grid[int(np.argmin(cost))]


def run_fit(data, n, agg, ks, s_agg=None, mic=False):
    m = R.Model(data, n, agg, koff=None, use_buf=True, use_ks=ks, use_mic=mic)
    x0, lb, ub = start(n, agg, ks, s_agg, mic)
    R._POOL_MODEL = m                       # workers fork after this, so they see the model
    with mp.Pool(2) as pool:
        x, chi2, r, dt = R.fit(m, x0, lb=lb, ub=ub, pool=pool, max_nfev=40)
    k = len(x0)
    print(f"n={n} aggregate={agg} ks={ks} second buffer component={mic}: chi2={chi2:.5f} N={r.fun.size} ({dt:.0f} s)", flush=True)
    return dict(m=m, x=x, chi2=chi2, N=r.fun.size, k=k)


def bic(f, var):
    return f["chi2"] / var + f["k"] * np.log(f["N"])


def main():
    data = R.Data(DATA, every=2, rstep=2)
    print("cleanup:", data.log, flush=True)
    fits = {}
    for n in (2, 3, 4, 5):
        s_agg = agg_start(data, n, True, True)
        print(f"n={n}: aggregate start {s_agg} S", flush=True)
        fits[(n, True, True, True)] = run_fit(data, n, True, True, s_agg, True)
    nbest = min((2, 3, 4, 5), key=lambda n: fits[(n, True, True, True)]["chi2"])
    s_best = fits[(nbest, True, True, True)]["x"][4]
    fits[(nbest, False, True, True)] = run_fit(data, nbest, False, True, None, True)
    fits[(nbest, True, False, True)] = run_fit(data, nbest, True, False, s_best, True)
    fits[(nbest, True, True, False)] = run_fit(data, nbest, True, True, s_best, False)
    best = min(fits.values(), key=lambda f: f["chi2"])
    var = best["chi2"] / best["N"]
    print("key = (n, aggregate, ks, second buffer component)", flush=True)
    for key, f in fits.items():
        print(key, f"chi2/var={f['chi2'] / var:.1f} BIC={bic(f, var):.1f}", flush=True)
    key = min(fits, key=lambda k: bic(fits[k], var))
    f = fits[key]
    m, x = f["m"], f["x"]
    n, agg = m.n, m.use_agg
    p = m.unpack(x)
    _, parts = m.residuals(x, return_parts=True)
    W = np.array(p["W"])
    if agg and m.use_ks:
        frac = float(p["fa"])
        load = W * R.M1 / (1.0 - frac)                       # mg/ml (molar * g/mol = g/L)
    elif agg:
        a_agg = np.array([q[0] for q in parts]) / R.FPM
        load = W * R.M1 + a_agg
        frac = float(np.mean(a_agg / load))
    else:
        load, frac = W * R.M1, 0.0
    out = {
        "stoichiometry": int(n),
        "s20w_monomer": float(R.s20w(x[0] * 1e-13) * 1e13),
        "s20w_oligomer": float(R.s20w(x[1] * 1e-13) * 1e13),
        "Kd_uM": float(10 ** x[2]),
        "koff_per_s": float(10 ** x[3]),
        "nonparticipating": {
            "present": bool(agg),
            "s20w": float(R.s20w(x[4] * 1e-13) * 1e13) if agg else None,
            "weight_fraction": frac,
        },
        "loading_mg_per_ml": {c: float(v) for c, v in zip("123", load)},
        "meniscus_cm": {c: float(v) for c, v in zip("123", x[-3:])},
    }
    print("selected", key, "ks =", p["ks"], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
