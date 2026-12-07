"""Positive control for the tolerances: augmented MCR-ALS (Tauler-type), structurally different from the
reference solution at every stage.

- Background is not subtracted: the gradient baseline is resolved as two extra MCR
  components (one hump/drift spectrum, one flat offset) shared by every injection, with
  free profiles; the blanks enter the augmented matrix as background-only blocks.
- Stray light: s is chosen so that the normalised area spectrum of A is the same at the
  50 % and 120 % loads (volume-independent; reference: rank-one criterion).
- Resolution: column-wise augmented data matrix of blanks, placebo, resolution solution,
  all standards and the samples; shared spectra, free elution profiles (no templates,
  no peak-shape model, no shifts). Constraints: non-negativity of compound profiles and
  spectra, correspondence (which compound may be in which injection, from the sequence
  sheet), local rank (each trace compound only within its retention window learnt from
  its own standard / placebo).
- Quantitation: profile areas; A by a straight line through the three A standards; B,
  C, D by least squares through the origin over both standards.
- D: the A standards are allowed to contain D in the resolution; the D they return is
  the leakage floor at that A load. D is present if the samples exceed the floor
  (interpolated at the sample's A load) by more than 0.02 % of nominal on average, half
  the lowest D level the instruction allows; the floor is subtracted from the amount.
usage: mcr_als_control.py DATA_DIR OUT_JSON
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls, minimize_scalar


def lin(Y, s):
    return -np.log10(np.clip(10 ** (-Y) * (1 + s) - s, 1e-12, None))


def main(ddir, outp):
    ddir = Path(ddir)
    seq = json.loads((ddir / "sequence.json").read_text())
    X = {}
    for e in seq["sequence"]:
        a = np.loadtxt(ddir / e["file"], delimiter=",", skiprows=1)
        X[e["file"][:-4]] = a[:, 1:]
        t = a[:, 0]
    ent = {e["file"][:-4]: e for e in seq["sequence"]}
    std = {k: e for k, e in ent.items() if e["type"] == "standard"}
    Ak = sorted((k for k in std if std[k]["compound"] == "A"), key=lambda k: std[k]["concentration_mg_per_mL"])

    # ---- stray light: normalised A area spectrum must not depend on the load
    aw = (t > 4.65) & (t < 5.9)
    edge = ((t > 4.45) & (t < 4.65)) | ((t > 5.9) & (t < 6.1))
    bm = np.mean([X[k] for k in X if ent[k]["type"] == "blank"], axis=0)

    def areaspec(Y):
        Y = Y - lin(bm, s_cur[0])
        # local straight-line background per wavelength from the window edges
        tt = t[edge]
        P = np.polyfit(tt, Y[edge], 1)
        base = np.outer(t[aw], P[0]) + P[1]
        S = (Y[aw] - base).sum(0)
        return S / np.linalg.norm(S)

    s_cur = [0.0]

    def mismatch(s):
        s_cur[0] = s
        a = areaspec(lin(X[Ak[0]], s)); b = areaspec(lin(X[Ak[-1]], s))
        return ((a - b) ** 2).sum()
    s = minimize_scalar(mismatch, bounds=(0, 3e-3), method="bounded", options={"xatol": 1e-7}).x
    Z = {k: lin(v, s) for k, v in X.items()}

    # ---- augmented matrix over the window holding C, X, A, D, B
    win = (t > 3.3) & (t < 5.85)
    tw = t[win]
    blocks = [k for k in ent]          # every injection
    comps = ["A", "B", "C", "D", "X", "bg1", "bg2"]
    K = len(comps)
    idx = {c: i for i, c in enumerate(comps)}

    def svd1(M):
        u, sv, vt = np.linalg.svd(M, full_matrices=False)
        p, S = u[:, 0] * sv[0], vt[0]
        if S.sum() < 0:
            p, S = -p, -S
        return p, S

    # retention windows (local rank) from each compound's own injections
    blank_mean = np.mean([Z[k] for k in ent if ent[k]["type"] == "blank"], axis=0)

    def apex(k, c):
        # only to place the retention window: the injection minus the mean blank
        M = (Z[k] - blank_mean)[win]
        p, _ = svd1(M - np.median(M, 0))
        return tw[np.argmax(p)]
    hi = {c: max((k for k in std if std[k]["compound"] == c), key=lambda k: std[k]["concentration_mg_per_mL"]) for c in "BCD"}
    rwin = {c: (apex(hi[c], c) - 0.08, apex(hi[c], c) + 0.45) for c in "BCD"}
    xa = apex("placebo", "X")
    rwin["X"] = (xa - 0.08, xa + 0.45)
    rwin["A"] = (apex(Ak[-1], "A") - 0.25, 9.9)

    # correspondence
    def allowed(k):
        e = ent[k]
        al = {"bg1", "bg2"}
        if e["type"] == "placebo":
            al |= {"X"}
        elif e["type"] == "system_suitability":
            al |= {"A", "B", "C", "D"}
        elif e["type"] == "standard":
            al |= {e["compound"]}
            if e["compound"] == "A":
                al |= {"D"}            # leakage floor for D (A standards contain no D)
        elif e["type"] == "sample":
            al |= {"A", "B", "C", "D", "X"}
        return al
    masks = {}
    for k in blocks:
        al = allowed(k)
        m = np.zeros((tw.size, K), bool)
        for c in al:
            if c in rwin:
                lo, hi_ = rwin[c]
                m[:, idx[c]] = (tw > lo) & (tw < hi_)
            else:
                m[:, idx[c]] = True
        masks[k] = m

    # ---- initial spectra
    S = np.zeros((K, Z[blocks[0]].shape[1]))
    S[idx["A"]] = svd1(Z[Ak[1]][win] - np.median(Z[Ak[1]][win], 0))[1]
    for c in "BCD":
        S[idx[c]] = svd1(Z[hi[c]][win] - np.median(Z[hi[c]][win], 0))[1]
    xm = (tw > rwin["X"][0]) & (tw < rwin["X"][1])
    S[idx["X"]] = svd1(Z["placebo"][win][xm] - np.median(Z["placebo"][win], 0))[1]
    bl = np.vstack([Z[k][win] for k in blocks if ent[k]["type"] == "blank"])
    u, sv, vt = np.linalg.svd(bl, full_matrices=False)
    S[idx["bg1"]], S[idx["bg2"]] = vt[0], vt[1]
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    nonneg = np.array([c not in ("bg1", "bg2") for c in comps])

    D = {k: Z[k][win] for k in blocks}

    def solveC(S):
        C = {}
        for k in blocks:
            m = masks[k]
            Ck = np.zeros((tw.size, K))
            # group rows by mask pattern
            pats, inv = np.unique(m, axis=0, return_inverse=True)
            for pi, pat in enumerate(pats):
                rows = np.where(inv.ravel() == pi)[0]
                cols = np.where(pat)[0]
                if cols.size == 0:
                    continue
                Ss = S[cols]
                sol = np.linalg.lstsq(Ss.T, D[k][rows].T, rcond=None)[0].T
                nn = nonneg[cols]
                bad = np.where((sol[:, nn] < 0).any(1))[0]
                if bad.size:
                    # non-negativity on compounds only: background columns enter as +/- pairs
                    Saug = np.vstack([Ss, -Ss[~nn]])
                    for r in bad:
                        x, _ = nnls(Saug.T, D[k][rows[r]])
                        y = x[:cols.size].copy()
                        y[~nn] -= x[cols.size:]
                        sol[r] = y
                Ck[np.ix_(rows, cols)] = sol
            C[k] = Ck
        return C

    def solveS(C):
        Cm = np.vstack([C[k] for k in blocks])
        Dm = np.vstack([D[k] for k in blocks])
        Sn = np.linalg.lstsq(Cm, Dm, rcond=None)[0]
        Sn[nonneg] = np.clip(Sn[nonneg], 0, None)
        return Sn, Cm, Dm

    prev = np.inf
    for it in range(200):
        C = solveC(S)
        S, Cm, Dm = solveS(C)
        nrm = np.linalg.norm(S, axis=1)
        S = S / nrm[:, None]
        C = solveC(S)
        res = sum(((D[k] - C[k] @ S) ** 2).sum() for k in blocks)
        if abs(prev - res) / res < 1e-7:
            break
        prev = res
    dt = t[1] - t[0]
    area = {k: C[k].sum(0) * dt for k in blocks}

    nom = seq["nominal_A_mg_per_mL"]
    xs = [std[k]["concentration_mg_per_mL"] for k in Ak]
    ys = [area[k][idx["A"]] for k in Ak]
    sl, ic = np.polyfit(xs, ys, 1)
    rf = {}
    for c in "BCD":
        ks = [k for k in std if std[k]["compound"] == c]
        cc = np.array([std[k]["concentration_mg_per_mL"] for k in ks])
        aa = np.array([area[k][idx[c]] for k in ks])
        rf[c] = (cc * aa).sum() / (cc * cc).sum()
    smp = [k for k in blocks if ent[k]["type"] == "sample"]
    cA = np.array([(area[k][idx["A"]] - ic) / sl for k in smp])
    # D leakage floor from the A standards, as a function of A load
    fl_x = np.array(xs)
    fl_y = np.array([area[k][idx["D"]] / rf["D"] for k in Ak])
    fp = np.polyfit(fl_x, fl_y, 1)
    floor = np.polyval(fp, cA)
    spread = max(np.std(fl_y - np.polyval(fp, fl_x), ddof=1) if len(fl_x) > 2 else 0, 1e-7)
    dS = np.array([area[k][idx["D"]] / rf["D"] for k in smp])
    dnet = dS - floor
    present = bool(100 * dnet.mean() / nom > 0.02)
    out = {
        "assay_A_percent": float(100 * cA.mean() / nom),
        "impurity_B_percent": float(100 * np.mean([area[k][idx["B"]] / rf["B"] for k in smp]) / nom),
        "impurity_C_percent": float(100 * np.mean([area[k][idx["C"]] / rf["C"] for k in smp]) / nom),
        "impurity_D_present": present,
        "impurity_D_percent": float(100 * dnet.mean() / nom) if present else 0.0,
    }
    print("stray %.2e iters %d D floor %s net %s spread %.2e" % (s, it, np.round(100 * fl_y / nom, 5), np.round(100 * dnet / nom, 5), 100 * spread / nom))
    print(json.dumps(out))
    Path(outp).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
