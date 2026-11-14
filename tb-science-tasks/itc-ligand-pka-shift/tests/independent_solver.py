"""Independent analysis for itc-ligand-pka-shift (structurally different from solution/analyze.py).

usage: python3 independent_solver.py DATA_DIR OUT_JSON

Peak integration: the gain and the slow time constant come from a fit of the heater pulses alone. In
the quiet part of every injection interval only the slow exponential tail is left; a spline baseline
and one tail amplitude per interval are fitted there by linear least squares, and each heat is the
integral of the baseline-subtracted signal over its interval corrected by tau1 times the tail carried
out of and into the interval.
Isotherm, in stages: the overfilled-cell enthalpy balance is integrated in sub-steps of each
injection. The ten blanks give the dimer constants and the heat per injected volume; every titration
is then fitted alone for an apparent Kd, an observed enthalpy and an active fraction; finally the
pH/buffer linkage model is fitted to the ten (ln Kd_obs, dH_obs) pairs weighted by their covariances,
the two-step route of Winiewska-Szajewska et al. (2022, Sci. Rep. 12:18964).
"""
import json, os, sys
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.signal import lfilter

DT = 0.1


def read_run(path):
    hdr, rows = {}, []
    for line in open(path):
        if line.startswith("#"):
            k, v = line[1:].split("=", 1)
            hdr[k.strip()] = v.strip()
        elif line.strip() and (line[0].isdigit() or line[0] == "-"):
            rows.append([float(x) for x in line.split(",")])
    a = np.array(rows)
    return hdr, a[:, 0], a[:, 1]


def fl(s):
    return [float(x) for x in s.split(",")]


def efilt(x, tau):
    a = np.exp(-DT / tau)
    return lfilter([1 - a], [1, -a], x)


def pulse_fit(hdr, t, y):
    starts = fl(hdr["calibration_pulse_starts_s"])
    dur = float(hdr["calibration_pulse_duration_s"])
    E = float(hdr["calibration_pulse_ucal"])
    tend = fl(hdr["injection_starts_s"])[0] - 5
    m = t <= tend
    tt, yy = t[m], y[m]
    g = np.arange(int(round(tend / DT)) + 1) * DT
    h = np.zeros(g.size)
    for s in starts:
        h[(g >= s) & (g < s + dur)] = -E / dur
    idx = np.round(tt / DT).astype(int)

    def cols(th):
        t1, t2, w = th
        c = (w * efilt(h, t1) + (1 - w) * efilt(h, t2))[idx]
        return np.column_stack([c, np.ones_like(tt), tt / 1000.0, (tt / 1000.0) ** 2])

    def res(th):
        X = cols(th)
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        return yy - X @ b

    best = min((least_squares(res, [t1, 4.0, 0.75], bounds=([5, 0.5, 0.05], [150, 25, 1.0]))
                for t1 in (20.0, 35.0, 50.0)), key=lambda r: r.cost)
    t1, t2, w = best.x
    if t2 > t1:
        t1, t2, w = t2, t1, 1 - w
    X = cols(best.x)
    b, *_ = np.linalg.lstsq(X, yy, rcond=None)
    return b[0], t1


def integrate(hdr, t, y, gain, tau1):
    """Heat of every injection (ucal).

    In the quiet part of every interval (from 40 s after an injection to the next one) only the slow
    tail of the response is left, so there y = B(t) + c_i exp(-(t - a_i) / tau1). B is a cubic B-spline
    (knots every 200 s); B and all c_i come from one linear least-squares fit to the quiet parts. The
    heat of injection i is the integral of y - B over its interval plus tau1 times the tail amplitude
    left at the end of the interval minus that inherited at its start.
    """
    starts = np.array(fl(hdr["injection_starts_s"]))
    ends = np.r_[starts[1:], t[-1] + 1]
    n = len(starts)
    pre = (t >= starts[0] - 150) & (t < starts[0])
    zones = [(t >= a + 40) & (t < b) for a, b in zip(starts, ends)]
    use = pre | np.any(zones, axis=0)
    k = 3
    inner = np.linspace(starts[0] - 150, t[-1], int(np.ceil((t[-1] - starts[0] + 150) / 200.0)) + 1)
    knots = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
    nb = len(knots) - k - 1
    Bfull = BSpline.design_matrix(np.clip(t, inner[0], inner[-1]), knots, k).toarray()
    tails = np.zeros((t.size, n))
    for i, (a, z) in enumerate(zip(starts, zones)):
        tails[z, i] = np.exp(-(t[z] - a) / tau1)
    X = np.column_stack([Bfull, tails])[use]
    coef, *_ = np.linalg.lstsq(X, y[use], rcond=None)
    r = y - Bfull @ coef[:nb]
    c = coef[nb:]
    left = c * np.exp(-(ends - starts) / tau1)          # tail amplitude at the end of each interval
    inherited = np.r_[0.0, left[:-1]]
    q = []
    for i, (a, b) in enumerate(zip(starts, ends)):
        m = (t >= a) & (t < b)
        q.append((r[m].sum() + tau1 * (left[i] - inherited[i])) / gain)
    return np.array(q)


def free_L(Pt, Lt, Kd, Kdim):
    lo, hi = np.zeros_like(Lt), Lt.copy()
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f = mid + Pt * mid / (Kd + mid) + 2 * mid * mid / Kdim - Lt
        hi, lo = np.where(f > 0, mid, hi), np.where(f > 0, lo, mid)
    return 0.5 * (lo + hi)


def heats(run, Kd, dHobs, n, Kdim, dHdim, qm, nsub=16):
    """Integrate the overfilled-cell enthalpy balance dQ = V0 dh + (h - h_syringe) dv in nsub
    sub-steps per injection (midpoint rule in v); the cell composition follows
    dPt/dv = -Pt/V0, dLt/dv = (Ls - Lt)/V0 from one sub-step to the next."""
    V0, Ls = run["V0"], run["Ls"]
    vols = np.array(run["vols"])
    Lsf = free_L(np.zeros(1), np.array([Ls]), Kd, Kdim)[0]
    hs = dHdim * Lsf * Lsf / Kdim
    # sub-step grid in cumulative injected volume (edges and midpoints)
    edges = [0.0]
    for v in vols:
        edges += list(edges[-1] + v * np.arange(1, nsub + 1) / nsub)
    edges = np.array(edges)
    mids = 0.5 * (edges[1:] + edges[:-1])

    def state(v):
        Pt = n * run["P0"] * np.exp(-v / V0)
        Lt = Ls + (0.0 - Ls) * np.exp(-v / V0)
        L = free_L(Pt, Lt, Kd, Kdim)
        return dHobs * Pt * L / (Kd + L) + dHdim * L * L / Kdim

    he, hm = state(edges), state(mids)
    dq = (V0 * np.diff(he) + (hm - hs) * np.diff(edges)) * 1e-3 + qm * np.diff(edges)
    q = dq.reshape(len(vols), nsub).sum(axis=1)
    return q[1:]


def linkage(pH, dHion, p):
    lKdA, dHA, pKf, pKc, dHpf, dHpc = p
    tf = 1.0 / (1.0 + 10 ** (pH - pKf))
    tc = 1.0 / (1.0 + 10 ** (pH - pKc))
    return (lKdA + np.log((1 + 10 ** (pKf - pH)) / (1 + 10 ** (pKc - pH))),
            dHA + tc * dHpc - tf * dHpf + (tc - tf) * dHion)


def main(d, out):
    buf = {}
    for line in open(os.path.join(d, "buffers.csv")).read().split("\n")[1:]:
        if line.strip():
            b, _, v = line.split(",")
            buf[b] = float(v)
    runs = []
    for line in open(os.path.join(d, "runs.csv")).read().split("\n")[1:]:
        if not line.strip():
            continue
        f, kind, b, pH = line.split(",")
        hdr, t, y = read_run(os.path.join(d, f))
        g, tau1 = pulse_fit(hdr, t, y)
        q = integrate(hdr, t, y, g, tau1)
        runs.append(dict(kind=kind, buffer=b, pH=float(pH), q=q[1:], V0=float(hdr["cell_volume_uL"]),
                         Ls=float(hdr["syringe_ligand_uM"]), P0=float(hdr["cell_protein_uM"]),
                         vols=fl(hdr["injection_volumes_uL"])))
    blanks = [r for r in runs if r["kind"] == "blank"]
    tits = [r for r in runs if r["kind"] == "titration"]

    # stage 0: blanks give the dimer constants and the heat per injected volume
    def rb(p):
        return np.concatenate([heats(r, 1.0, 0.0, 0.0, np.exp(p[0]), p[1], p[2]) - r["q"] for r in blanks])

    pb = min((least_squares(rb, [np.log(k0), -5, 0]) for k0 in (50.0, 300.0, 2000.0)), key=lambda r: r.cost).x
    Kdim, dHdim, qm = np.exp(pb[0]), pb[1], pb[2]

    # stage 1: every titration alone -> apparent ln Kd, observed dH (with their 2x2 covariance)
    obs = []
    for r in tits:
        def rt(p):
            return heats(r, np.exp(p[0]), p[1], p[2], Kdim, dHdim, qm) - r["q"]
        fits = [least_squares(rt, [np.log(k0), h0, 0.9]) for k0 in (0.3, 1.0, 3.0, 10.0) for h0 in (-10.0, 5.0)]
        best = min(fits, key=lambda x: x.cost)
        J = best.jac
        s2 = 2 * best.cost / max(1, len(best.fun) - 3)
        cov = (np.linalg.pinv(J.T @ J) * s2)[:2, :2]
        obs.append((r["pH"], buf[r["buffer"]], best.x[:2], np.linalg.cholesky(np.linalg.inv(cov)).T))

    # stage 2: linkage model fitted to the ten (ln Kd_obs, dH_obs) pairs, as in Winiewska-Szajewska
    # et al. (2022): ln Kd_obs = ln Kd_anion + ln[(1 + 10^(pKf - pH)) / (1 + 10^(pKc - pH))] and
    # dH_obs = dH_anion + theta_c dHp_c - theta_f dHp_f + (theta_c - theta_f) dH_ion
    def r2(p):
        return np.concatenate([W @ (np.array(linkage(pH, dHi, p)) - x) for pH, dHi, x, W in obs])

    starts = [[np.log(k0), -8.0, pkf, pkf - dpk, -6.0, -6.0]
              for k0 in (0.2, 0.8) for pkf in (6.6, 7.0, 7.4) for dpk in (0.4, 1.2)]
    p2 = min((least_squares(r2, s0, bounds=([-10, -40, 4, 3, -30, -30], [10, 40, 10, 10, 30, 30]))
              for s0 in starts), key=lambda r: r.cost).x
    res = {"Kd_anion_uM": float(np.exp(p2[0])), "dH_anion_kcal_per_mol": float(p2[1]),
           "pKa_free": float(p2[2]), "pKa_bound": float(p2[3])}
    print("blank fit Kdim %.1f dHdim %.3f qm %.4f; stage 2 %s" % (Kdim, dHdim, qm, np.round(p2, 3).tolist()),
          file=sys.stderr)
    json.dump(res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
