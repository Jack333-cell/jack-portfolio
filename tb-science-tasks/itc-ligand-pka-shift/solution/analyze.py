"""Reference analysis for itc-ligand-pka-shift.

usage: python3 analyze.py DATA_DIR OUT_JSON

1. Each run (titration or blank) is fitted in the time domain: the calibration-heater pulses (known
   heat) and the injections are convolved with a two-exponential instrument response; injections also
   pass a single-exponential mixing stage; the baseline is a cubic B-spline. Amplitudes and the spline
   are linear (variable projection); the four time constants / weights are fitted by least squares.
   The heater amplitude is the gain of the DP channel, so the injection heats come out in true ucal and
   their tails are attributed to the right injection however strongly consecutive peaks overlap.
2. All 20 x 19 injection heats (the 0.4 uL first injection is dropped) are fitted together with the
   overfilled-cell (displacement) model, ligand dimerisation (only monomer binds), a heat per injected
   volume, one active fraction per titration, and the linkage of binding to the ionisable ligand:
   Kd_obs(pH) = Kd_anion (1 + 10^(pKa_free - pH)) / (1 + 10^(pKa_bound - pH)) and
   dH_obs = dH_anion + theta_c dHp_bound - theta_f dHp_free + (theta_c - theta_f) dH_ion(buffer).
"""
import json, os, sys
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.signal import lfilter

DT = 0.1


def read_run(path):
    hdr, rows = {}, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                k, v = line[1:].split("=", 1)
                hdr[k.strip()] = v.strip()
            elif line[0].isdigit() or line[0] == "-":
                rows.append(line)
    data = np.array([[float(x) for x in r.split(",")] for r in rows])
    return hdr, data[:, 0], data[:, 1]


def flist(s):
    return [float(x) for x in s.split(",")]


def expfilt(x, tau):
    a = np.exp(-DT / tau)
    return lfilter([1 - a], [1, -a], x)


class RunFit:
    def __init__(self, hdr, t, y):
        self.hdr, self.t, self.y = hdr, t, y
        self.nt = int(round(t[-1] / DT)) + 1
        self.grid = np.arange(self.nt) * DT
        self.idx = np.round(t / DT).astype(int)
        E = float(hdr["calibration_pulse_ucal"])
        dur = float(hdr["calibration_pulse_duration_s"])
        heater = np.zeros(self.nt)
        for s in flist(hdr["calibration_pulse_starts_s"]):
            heater[(self.grid >= s) & (self.grid < s + dur)] = -E / dur
        self.heater = heater
        rate = float(hdr["injection_rate_uL_per_s"])
        self.starts = flist(hdr["injection_starts_s"])
        self.vols = flist(hdr["injection_volumes_uL"])
        self.rects = []
        for s, v in zip(self.starts, self.vols):
            r = np.zeros(self.nt)
            m = (self.grid >= s) & (self.grid < s + v / rate)
            r[m] = 1.0 / (m.sum() * DT)
            self.rects.append(r)
        # cubic B-spline baseline, knots every 200 s
        k = 3
        inner = np.linspace(t[0], t[-1], int(np.ceil((t[-1] - t[0]) / 200.0)) + 1)
        knots = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
        nb = len(knots) - k - 1
        self.B = np.column_stack([BSpline(knots, np.eye(nb)[i], k)(t) for i in range(nb)])

    def design(self, th):
        tau1, tau2, w1, tmix = th
        resp = lambda x: w1 * expfilt(x, tau1) + (1 - w1) * expfilt(x, tau2)
        cols = [resp(self.heater)[self.idx]]
        for r in self.rects:
            cols.append(resp(expfilt(r, tmix))[self.idx])
        return np.column_stack(cols + [self.B])

    def solve(self, th):
        X = self.design(th)
        beta, *_ = np.linalg.lstsq(X, self.y, rcond=None)
        return X, beta

    def resid(self, th):
        X, beta = self.solve(th)
        return self.y - X @ beta

    def fit(self):
        best = None
        for t1 in (25.0, 35.0, 45.0):
            for t2 in (3.0, 6.0):
                r = least_squares(self.resid, [t1, t2, 0.8, 3.0],
                                  bounds=([5.0, 0.5, 0.05, 0.2], [120.0, 20.0, 1.0, 20.0]),
                                  x_scale=[10, 1, 0.1, 1], diff_step=1e-4)
                if best is None or r.cost < best.cost:
                    best = r
        X, beta = self.solve(best.x)
        gain = beta[0]
        heats = beta[1:1 + len(self.rects)] / gain
        self.theta, self.gain = best.x, gain
        return heats


def equilibrium(Pt, Lt, Kd, Kdim):
    """Free monomer for arrays Pt, Lt (uM); vectorised bisection + Newton polish."""
    lo = np.zeros_like(Lt)
    hi = Lt.copy()
    f = lambda L: L + Pt * L / (Kd + L) + 2 * L * L / Kdim - Lt
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    L = 0.5 * (lo + hi)
    for _ in range(3):
        d = 1 + Pt * Kd / (Kd + L) ** 2 + 4 * L / Kdim
        L = np.clip(L - f(L) / d, 0, None)
    return L


def model_heats(run, Kd, dHobs, Kdim, dHdim, qm):
    """Heats (ucal) of injections 1..N of one run under the displacement model, for apparent Kd
    and observed binding enthalpy at the run's pH and buffer."""
    V0, Ls, vols = run["V0"], run["Ls"], np.array(run["vols"])
    P0 = run["P0"] * (run["n"] if run["kind"] == "titration" else 0.0)
    vcum = np.r_[0.0, np.cumsum(vols)]
    Pt = P0 * np.exp(-vcum / V0)
    Lt = Ls * (1 - np.exp(-vcum / V0))
    L = equilibrium(Pt, Lt, Kd, Kdim)
    h = dHobs * Pt * L / (Kd + L) + dHdim * L * L / Kdim
    Lsf = equilibrium(np.zeros(1), np.array([Ls]), Kd, Kdim)[0]
    hs = dHdim * Lsf * Lsf / Kdim
    q = (V0 * np.diff(h) + vols * (0.5 * (h[1:] + h[:-1]) - hs)) * 1e-3 + qm * vols
    return q[1:]


def linkage(pH, dHion, lKdA, dHA, pKf, pKc, dHpf, dHpc):
    """Apparent Kd and observed enthalpy for anion binding with ligand pKa pKf (free) / pKc (bound)."""
    tf = 1.0 / (1.0 + 10 ** (pH - pKf))
    tc = 1.0 / (1.0 + 10 ** (pH - pKc))
    Kd = np.exp(lKdA) * (1 + 10 ** (pKf - pH)) / (1 + 10 ** (pKc - pH))
    return Kd, dHA + tc * dHpc - tf * dHpf + (tc - tf) * dHion


def read_inputs(data_dir):
    buf = {}
    with open(os.path.join(data_dir, "buffers.csv")) as fh:
        next(fh)
        for line in fh:
            if line.strip():
                b, _, v = line.strip().split(",")
                buf[b] = float(v)
    rows = []
    with open(os.path.join(data_dir, "runs.csv")) as fh:
        next(fh)
        for line in fh:
            if line.strip():
                f, kind, b, pH = line.strip().split(",")
                rows.append((f, kind, b, float(pH)))
    return buf, rows


def integrate_runs(data_dir, rows):
    runs = []
    for f, kind, b, pH in rows:
        hdr, t, y = read_run(os.path.join(data_dir, f))
        rf = RunFit(hdr, t, y)
        q = rf.fit()
        runs.append(dict(kind=kind, buffer=b, pH=pH, q=q[1:], V0=float(hdr["cell_volume_uL"]),
                         Ls=float(hdr["syringe_ligand_uM"]), P0=float(hdr["cell_protein_uM"]),
                         vols=flist(hdr["injection_volumes_uL"]), n=1.0))
        print(f, "gain %.4f tau1 %.1f tau2 %.2f w1 %.3f tmix %.2f" % ((rf.gain,) + tuple(rf.theta)),
              file=sys.stderr)
    return runs


def global_fit(runs, buf):
    """All heats of all runs together. Parameters: ln Kd_anion, dH_anion, pKa_free, pKa_bound,
    protonation enthalpies (free, bound), ln Kdim, dH_dim, heat per uL, one active fraction per
    titration."""
    tit = [r for r in runs if r["kind"] == "titration"]
    nt = len(tit)

    def resid(p):
        out = []
        for r in runs:
            if r["kind"] == "titration":
                r["n"] = p[9 + tit.index(r)]
                Kd, dH = linkage(r["pH"], buf[r["buffer"]], *p[:6])
            else:
                Kd, dH = 1.0, 0.0
            out.append(model_heats(r, Kd, dH, np.exp(p[6]), p[7], p[8]) - r["q"])
        return np.concatenate(out)

    lo = [np.log(1e-3), -40, 4.0, 3.0, -30, -30, np.log(1.0), -50, -2] + [0.2] * nt
    hi = [np.log(1e3), 40, 10.0, 10.0, 30, 30, np.log(1e5), 50, 2] + [2.0] * nt
    best = None
    for pkf in (6.6, 7.0, 7.4):
        for dpk in (0.4, 1.2):
            for lkd in np.log([0.2, 0.8]):
                p0 = [lkd, -8.0, pkf, pkf - dpk, -6.0, -6.0, np.log(200.0), -5.0, 0.0] + [0.9] * nt
                r = least_squares(resid, p0, bounds=(lo, hi),
                                  x_scale=[0.3, 1, 0.2, 0.2, 1, 1, 0.5, 1, 0.02] + [0.05] * nt)
                if best is None or r.cost < best.cost:
                    best = r
    return best.x


def main(data_dir, out_json):
    buf, rows = read_inputs(data_dir)
    runs = integrate_runs(data_dir, rows)
    p = global_fit(runs, buf)
    print("fit:", np.round(p, 4).tolist(), file=sys.stderr)
    res = {"Kd_anion_uM": float(np.exp(p[0])), "dH_anion_kcal_per_mol": float(p[1]),
           "pKa_free": float(p[2]), "pKa_bound": float(p[3])}
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
