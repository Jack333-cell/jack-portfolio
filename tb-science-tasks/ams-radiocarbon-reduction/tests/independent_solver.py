"""Independent reduction of the AMS wheel (written separately from solution/analyze.py).

python3 independent_solver.py DATA_DIR OUT_JSON
Uses the fractionation-invariant quantity Q = (14C/12C) / (13C/12C)^2 per cycle, a quadratic drift of
the standards' Q in time, a constant-contamination blank model fitted by a 1-D search, and the
conventional age with the Libby mean-life.
"""
import csv, json, os, re, sys
import numpy as np

def main(d, out):
    W = {int(r["position"]): r for r in csv.DictReader(open(os.path.join(d, "wheel.csv")))}
    m = re.search(r"F14C = ([\d.]+), delta13C = ([-\d.]+)", open(os.path.join(d, "standards.txt")).read())
    Fstd, dstd = float(m.group(1)), float(m.group(2)) / 1000
    rows = list(csv.DictReader(open(os.path.join(d, "cycles.csv"))))
    by = {}
    for r in rows:
        pos = int(r["position"]); I = float(r["I12_uA"]); dt = float(r["duration_s"])
        n12 = I * dt / 1.602176634e-19 * 1e-6
        r13 = float(r["I13_nA"]) * 1e-3 / I
        by.setdefault(pos, []).append((float(r["start_time_s"]), float(r["counts14"]), n12, r13))
    # per target: Q from summed counts and charge-weighted 13/12; time = mean
    Q, T, N = {}, {}, {}
    for pos, l in by.items():
        a = np.array(l)
        r14 = a[:, 1].sum() / a[:, 2].sum(); r13 = np.average(a[:, 3], weights=a[:, 2])
        Q[pos] = r14 / r13 ** 2; T[pos] = a[:, 0].mean(); N[pos] = a[:, 1].sum()
    # standards per cycle-block (pass) to follow drift: use per-pass Q of standards
    stdp = [p for p, w in W.items() if w["material"].startswith("OxII")]
    blocks = {}
    for r in rows:
        k = (int(r["pass"]), int(r["position"]))
        blocks.setdefault(k, []).append(r)
    ts, qs = [], []
    def qblock(rs):
        c = sum(float(r["counts14"]) for r in rs)
        n12 = sum(float(r["I12_uA"]) * float(r["duration_s"]) for r in rs) / 1.602176634e-19 * 1e-6
        r13 = sum(float(r["I13_nA"]) * float(r["duration_s"]) for r in rs) * 1e-3 / sum(float(r["I12_uA"]) * float(r["duration_s"]) for r in rs)
        return c / n12 / r13 ** 2, np.mean([float(r["start_time_s"]) for r in rs])
    for (p, pos), rs in blocks.items():
        if pos in stdp:
            q, t = qblock(rs); qs.append(q); ts.append(t)
    cf = np.polyfit(ts, qs, 2)
    F = {}
    for pos in W:
        vals, wts = [], []
        for (p, ps), rs in blocks.items():
            if ps == pos:
                q, t = qblock(rs); vals.append(q / np.polyval(cf, t) * Fstd)
                wts.append(sum(float(r["I12_uA"]) for r in rs))
        F[pos] = np.average(vals, weights=wts)
    bk = [p for p, w in W.items() if w["material"] == "blank"]
    mb = np.array([float(W[p]["mass_mg_C"]) for p in bk]); Fb = np.array([F[p] for p in bk])
    best = None
    for fm in np.linspace(0, 8e-4, 801):
        # for fixed fm, mc from weighted linear least squares on (Fb - fm) = mc / (m + mc) ~ mc / m
        y = Fb - fm
        mc = max(np.sum(y * (1 / mb) / (0.02 * Fb + 1e-4) ** 2) / np.sum((1 / mb) ** 2 / (0.02 * Fb + 1e-4) ** 2), 0)
        for _ in range(20):
            mc = max(np.sum(y * (1 / (mb + mc)) / (0.02 * Fb + 1e-4) ** 2) / np.sum((1 / (mb + mc)) ** 2 / (0.02 * Fb + 1e-4) ** 2), 0)
        c = np.sum(((fm + mc / (mb + mc) - Fb) / (0.02 * Fb + 1e-4)) ** 2)
        if best is None or c < best[0]:
            best = (c, fm, mc)
    _, fm, mc = best
    ms = np.array([float(W[p]["mass_mg_C"]) for p in stdp])
    k = np.mean(fm + (ms * Fstd + mc) / (ms + mc)) / Fstd
    res = {}
    for p, w in W.items():
        if w["target_id"].startswith("U"):
            mm = float(w["mass_mg_C"])
            f = ((F[p] * k - fm) * (mm + mc) - mc) / mm
            res[w["target_id"]] = {"F14C": float(f), "age_BP": float(-8033 * np.log(f))}
    json.dump(res, open(out, "w"), indent=2)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
