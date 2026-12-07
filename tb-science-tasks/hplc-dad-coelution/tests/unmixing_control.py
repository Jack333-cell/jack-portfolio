"""Negative control: the strategy of a frontier-agent run that scored 1 on the previous data:
per-time-point least squares on the
blank-subtracted spectra with pure spectra from standards/placebo via SVD, three SVD
components for A (absorbs the non-linear part), constant + linear-in-wavelength baseline;
impurity responses = profile summed within +-0.15 min of the apex in its high standard;
A response = summed A reconstruction; calibration as the instruction says; D present above
0.02 %. Stray light is not corrected; the extra A components absorb its effect.
usage: unmixing_control.py DATA OUT [NA]   (NA = number of A components, default 3)"""
import json, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); NA = int(sys.argv[3]) if len(sys.argv) > 3 else 3
seq = json.loads((d / "sequence.json").read_text())
X, ent = {}, {}
for e in seq["sequence"]:
    a = np.loadtxt(d / e["file"], delimiter=",", skiprows=1)
    k = e["file"][:-4]; X[k] = a[:, 1:]; ent[k] = e; t = a[:, 0]
wl = np.arange(210, 402, 2.0)
blank = np.mean([X[k] for k in X if ent[k]["type"] == "blank"], axis=0)
Y = {k: v - blank for k, v in X.items()}
std = {k: e for k, e in ent.items() if e["type"] == "standard"}
conc = {k: e.get("concentration_mg_per_mL") for k, e in std.items()}
by = {c: sorted([k for k in std if std[k]["compound"] == c], key=lambda k: conc[k]) for c in "ABCD"}
smp = [k for k in ent if ent[k]["type"] == "sample"]; nom = seq["nominal_A_mg_per_mL"]

def svd(M, n):
    M = M - np.median(M, 0)
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    return vt[:n]

def apex_win(k, lo, hi):
    m = (t > lo) & (t < hi)
    return m

SA = svd(Y[by["A"][1]][(t > 4.7) & (t < 5.6)], NA)
SB = svd(Y[by["B"][-1]][(t > 5.1) & (t < 5.5)], 1)
SC = svd(Y[by["C"][-1]][(t > 3.45) & (t < 3.75)], 1)
SD = svd(Y[by["D"][-1]][(t > 4.95) & (t < 5.3)], 1)
SX = svd(Y["placebo"][(t > 3.5) & (t < 3.8)], 1)
SYy = svd(Y["placebo"][(t > 7.5) & (t < 8.3)], 1)
base = np.vstack([np.ones(wl.size), (wl - 300) / 100])
names = ["A%d" % i for i in range(NA)] + ["B", "C", "D", "X", "Y"]
S = np.vstack([SA, SB, SC, SD, SX, SYy])
for i in range(NA, S.shape[0]):
    if S[i].sum() < 0: S[i] = -S[i]
Mfull = np.vstack([S, base])
pinv = np.linalg.pinv(Mfull.T)
coef = {k: (pinv @ Y[k].T).T for k in Y}
idx = {n: i for i, n in enumerate(names)}

def respA(k):
    c = coef[k][:, :NA]; m = (t > 4.6) & (t < 5.9)
    return (c[m] @ SA).sum()

def apex_t(c):
    p = coef[by[c][-1]][:, idx[c]]
    return t[np.argmax(p)]
tap = {c: apex_t(c) for c in "BCD"}

def resp(k, c):
    m = (t > tap[c] - 0.15) & (t < tap[c] + 0.15)
    return coef[k][m, idx[c]].sum()

xs = [conc[k] for k in by["A"]]; sl, ic = np.polyfit(xs, [respA(k) for k in by["A"]], 1)
cA = np.mean([(respA(k) - ic) / sl for k in smp])
out = {"assay_A_percent": 100 * cA / nom}
for c in "BCD":
    cs = np.array([conc[k] for k in by[c]]); rs = np.array([resp(k, c) for k in by[c]])
    rf = (cs * rs).sum() / (cs * cs).sum()
    out[c] = 100 * np.mean([resp(k, c) / rf for k in smp]) / nom
    out[c + "_Astd"] = [round(100 * resp(k, c) / rf / nom, 4) for k in by["A"]]
res = {"assay_A_percent": float(out["assay_A_percent"]), "impurity_B_percent": float(out["B"]), "impurity_C_percent": float(out["C"]),
       "impurity_D_present": bool(out["D"] > 0.02), "impurity_D_percent": float(out["D"]) if out["D"] > 0.02 else 0.0}
print(json.dumps(res), "D raw %.4f, D in A stds %s" % (out["D"], out["D_Astd"]))
Path(sys.argv[2]).write_text(json.dumps(res))
