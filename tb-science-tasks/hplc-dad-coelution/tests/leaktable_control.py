"""Negative control: the strategy of a frontier-agent run that scored 1 on the previous data:
mean blank subtracted;
pure spectra from apex-local windows of blank-subtracted standards (and the placebo);
per-time-point least squares with a constant baseline, dropping wavelengths whose measured
absorbance exceeds SAT (0.5 AU); D leak table: D coefficient vs A coefficient from the three
A standards, binned and interpolated, zero for small A, subtracted from the D trace; residual
D of the A standards interpolated at the sample's A level and subtracted; D present above
0.025 %. Calibration as instructed.
usage: leaktable_control.py DATA OUT"""
import json, sys
from pathlib import Path
import numpy as np
SAT = 0.5
d = Path(sys.argv[1])
seq = json.loads((d / "sequence.json").read_text())
X, ent = {}, {}
for e in seq["sequence"]:
    a = np.loadtxt(d / e["file"], delimiter=",", skiprows=1)
    k = e["file"][:-4]; X[k] = a[:, 1:]; ent[k] = e; t = a[:, 0]
blank = np.mean([X[k] for k in X if ent[k]["type"] == "blank"], axis=0)
Y = {k: v - blank for k, v in X.items()}
std = {k: e for k, e in ent.items() if e["type"] == "standard"}
conc = {k: e.get("concentration_mg_per_mL") for k, e in std.items()}
by = {c: sorted([k for k in std if std[k]["compound"] == c], key=lambda k: conc[k]) for c in "ABCD"}
smp = [k for k in ent if ent[k]["type"] == "sample"]; nom = seq["nominal_A_mg_per_mL"]
WIN = {"A": (4.7, 5.4), "B": (5.15, 5.45), "C": (3.45, 3.68), "D": (4.95, 5.25), "X": (3.5, 3.8), "Y": (7.5, 8.3)}

def apexspec(Z, lo, hi, w=0.08, sat=None):
    m = (t > lo) & (t < hi); i = np.argmax(np.where(m, Z.max(1), -np.inf)); ti = t[i]
    mm = (t > ti - w) & (t < ti + w)
    if sat is not None:
        mm &= Z.max(1) < sat
        if mm.sum() < 3:
            mm = (t > ti - 3 * w) & (t < ti + 3 * w) & (Z.max(1) < sat)
    s = Z[mm].mean(0); return s / np.linalg.norm(s), ti

S = {}
S["A"], _ = apexspec(Y[by["A"][0]], *WIN["A"], w=0.2, sat=1.0)
tap = {}
for c in "BCD":
    S[c], tap[c] = apexspec(Y[by[c][-1]], *WIN[c])
S["X"], _ = apexspec(Y["placebo"], *WIN["X"]); S["Y"], _ = apexspec(Y["placebo"], *WIN["Y"])
names = ["A", "B", "C", "D", "X", "Y"]
M = np.vstack([S[n] for n in names] + [np.ones(96) / np.sqrt(96)])

def unmix(k):
    Z = Y[k]; C = np.zeros((t.size, len(names)))
    for i in range(t.size):
        w = X[k][i] < SAT if X[k][i].max() > SAT else slice(None)
        Mi = M[:, w]
        if isinstance(w, np.ndarray) and w.sum() < 20:
            w = np.argsort(X[k][i])[:20]; Mi = M[:, w]
        C[i] = np.linalg.lstsq(Mi.T, Z[i, w], rcond=None)[0][:len(names)]
    return C
U = {k: unmix(k) for k in Y if ent[k]["type"] != "blank"}
iA, iD = names.index("A"), names.index("D")
# leak table D vs A from the A standards
pa = np.concatenate([U[k][:, iA] for k in by["A"]]); pd = np.concatenate([U[k][:, iD] for k in by["A"]])
amax = pa.max(); bins = np.linspace(0, amax, 40); cen, val = [0.0], [0.0]
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (pa >= lo) & (pa < hi)
    if m.sum() > 3 and hi > 0.05 * amax:
        cen.append(0.5 * (lo + hi)); val.append(np.median(pd[m]))
leak = lambda a: np.interp(a, cen, val)

def resp(k, c):
    p = U[k][:, names.index(c)].copy()
    if c == "D":
        p = p - leak(U[k][:, iA])
    m = (t > tap[c] - 0.15) & (t < tap[c] + 0.15)
    return p[m].sum()

def respA(k):
    m = (t > WIN["A"][0]) & (t < WIN["A"][1]); return U[k][m, iA].sum()
sl, ic = np.polyfit([conc[k] for k in by["A"]], [respA(k) for k in by["A"]], 1)
cA = [(respA(k) - ic) / sl for k in smp]
out = {}
for c in "BCD":
    cs = np.array([conc[k] for k in by[c]]); rs = np.array([resp(k, c) for k in by[c]])
    rf = (cs * rs).sum() / (cs * cs).sum()
    out[c] = [100 * resp(k, c) / rf / nom for k in smp]
    if c == "D":
        res_std = [100 * resp(k, c) / rf / nom for k in by["A"]]
        xa = [conc[k] for k in by["A"]]
        out[c] = [v - max(np.interp(a, xa, res_std), 0.0) for v, a in zip(out[c], cA)]
D = float(np.mean(out["D"]))
res = {"assay_A_percent": float(100 * np.mean(cA) / nom), "impurity_B_percent": float(np.mean(out["B"])),
       "impurity_C_percent": float(np.mean(out["C"])), "impurity_D_present": D > 0.025, "impurity_D_percent": D if D > 0.025 else 0.0}
print(json.dumps(res), "Draw %.4f" % D)
Path(sys.argv[2]).write_text(json.dumps(res))
