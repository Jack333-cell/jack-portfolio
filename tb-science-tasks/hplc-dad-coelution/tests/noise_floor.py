"""Error floor of the data: an analyst who knows exactly how every injection was made up
(baseline per injection, stray light, every elution profile at its true shift and load,
every spectrum) except the injected volumes, and fits only the amounts by least squares. What is left is detector noise,
lamp flicker and injection-volume scatter, i.e. what no method can remove.
Calibration as an analyst must do it: response factors from the standards (which carry
their own volume error), samples = mean of three injections.
usage: noise_floor.py NSEEDS OUT.json"""
import json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import make_sequence as g

NS = int(sys.argv[1])
COMPS = {"shipped": dict(assay_A_percent=98.63, B_percent=0.347, C_percent=0.212, D_percent=0.043),
         "H1": dict(assay_A_percent=99.41, B_percent=0.283, C_percent=0.251, D_percent=0.052),
         "H2": dict(assay_A_percent=97.86, B_percent=0.402, C_percent=0.168, D_percent=0.0),
         "H3": dict(assay_A_percent=100.37, B_percent=0.319, C_percent=0.236, D_percent=0.047)}
PLAN_STD = {"std_A_050": ("A", 0.2504), "std_A_100": ("A", 0.5011), "std_A_120": ("A", 0.6008),
            "std_B_low": ("B", 0.000502), "std_B_high": ("B", 0.002497), "std_C_low": ("C", 0.000498),
            "std_C_high": ("C", 0.002508), "std_D_low": ("D", 0.000503), "std_D_high": ("D", 0.002494)}


def run(seed, truth):
    rng = np.random.default_rng(seed)
    sample = {"A": g.NOMINAL_A * truth["assay_A_percent"] / 100, "B": g.NOMINAL_A * truth["B_percent"] / 100,
              "C": g.NOMINAL_A * truth["C_percent"] / 100, "D": g.NOMINAL_A * truth["D_percent"] / 100, **g.PLACEBO}
    plan = [("blank", {}), ("placebo", dict(g.PLACEBO)),
            ("sst", {"A": 0.5006, "B": 0.002502, "C": 0.002494, "D": 0.002511})] + \
           [(k, {c: v}) for k, (c, v) in PLAN_STD.items()] + [("s1", sample), ("s2", sample), ("s3", sample), ("blank_end", {})]
    amounts = {}
    for i, (name, comp) in enumerate(plan):
        shift = rng.normal(0, 0.003) + 0.0008 * i
        bs = 1.0 + rng.normal(0, 0.03)
        vol = 1.0 + rng.normal(0, 0.0015)
        cv = {k: v * vol for k, v in comp.items()}
        Y = g.inject(rng, cv, shift, bs, matrix=name in ("s1", "s2", "s3"))
        if name in ("blank", "blank_end", "placebo", "sst"):
            continue
        Y = Y - g.baseline(None, bs)
        Z = -np.log10(np.clip(10 ** (-Y) * (1 + g.STRAY) - g.STRAY, 1e-12, None))
        cols, names = [], []
        for k, c in comp.items():
            if c <= 0 and k != "D":
                continue
            # true profile at the true (volume-scaled) load for A; amount is the only unknown
            prof = g.a_profile(cv.get("A", 0.0), g.RT["A"], shift, g.MATRIX_TAIL if name in ("s1", "s2", "s3") else 1.0) if k == "A" else g.linear_profile(k, shift * g.RT[k] / g.RT["A"])
            cols.append(np.outer(prof, g.SPEC[k]).ravel()); names.append(k)
        M = np.stack(cols, 1)
        a, *_ = np.linalg.lstsq(M, Z.ravel(), rcond=None)
        amounts[name] = dict(zip(names, a))
    out = {}
    nom = g.NOMINAL_A
    # A: slope through the three standards (free intercept, as an analyst would)
    xs = [PLAN_STD[k][1] for k in ("std_A_050", "std_A_100", "std_A_120")]
    ys = [amounts[k]["A"] for k in ("std_A_050", "std_A_100", "std_A_120")]
    sl, ic = np.polyfit(xs, ys, 1)
    out["A"] = 100 * np.mean([(amounts[s]["A"] - ic) / sl for s in ("s1", "s2", "s3")]) / nom - truth["assay_A_percent"]
    for c in "BCD":
        lo, hi = f"std_{c}_low", f"std_{c}_high"
        w = np.array([PLAN_STD[lo][1], PLAN_STD[hi][1]]) ** 2
        rf = (w * np.array([amounts[lo][c] / PLAN_STD[lo][1], amounts[hi][c] / PLAN_STD[hi][1]])).sum() / w.sum()
        est = 100 * np.mean([amounts[s].get(c, 0.0) for s in ("s1", "s2", "s3")]) / rf / nom
        tv = truth[f"{c}_percent"]
        out[c] = est - tv
        out[c + "_rel"] = (est - tv) / tv if tv > 0 else float("nan")
    out["A_rel"] = out["A"] / truth["assay_A_percent"]
    return out


res = {}
for name, tr in COMPS.items():
    rows = [run(100000 + 1000 * list(COMPS).index(name) + i, tr) for i in range(NS)]
    res[name] = {k: [r[k] for r in rows] for k in rows[0]}
    s = {k: (float(np.std(v)), float(np.max(np.abs(v)))) for k, v in res[name].items() if not np.isnan(v).any()}
    print(name, {k: ("sd %.4g max %.4g" % v) for k, v in s.items()}, flush=True)
json.dump(res, open(sys.argv[2], "w"))
