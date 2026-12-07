"""Generate raw interference-optics sedimentation-velocity scans for a reversibly
self-associating protein (monomer <-> n-mer, finite kinetics) with a small
non-participating aggregate. Writes environment/data/ and tests/truth.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lamm import hydro, simulate  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "environment", "data")

TRUTH = dict(
    M1=28350.0,          # g/mol, monomer from sequence
    vbar=0.7315,         # ml/g
    rho=1.01640,         # g/ml buffer at 20 C
    eta=0.011980,        # poise buffer at 20 C
    rho_w=0.998234, eta_w=0.010020,
    T=293.15,
    ff0_1=1.22, n=4, ff0_n=1.45,
    Kd=3.0e-6,           # M, B = A^n / Kd^(n-1)
    koff=2.0e-3,         # 1/s
    agg_mult=10, ff0_agg=1.9, agg_frac=0.025,
    ks=0.008,            # ml/mg, hydrodynamic non-ideality s(c) = s0 / (1 + ks c_total)
    rpm=50000.0, ramp_s=190.0,
    load_uM=[4.3, 12.6, 35.1],
    meniscus=[6.0183, 6.0412, 6.0297],
    bottom=[7.2010, 7.1985, 7.2030],
    fringes_per_mgml=3.31,
    # reference/sample buffer mismatch (glycerol/salt): slowly redistributing small solute
    buf_s=0.11e-13, buf_D=8.0e-6, buf_amp=[0.31, -0.22, 0.27],
    mic_s=1.6e-13, mic_D=6.0e-7, mic_amp=[0.036, -0.027, 0.045],   # detergent-micelle mismatch (fringes)
    # 0-based scan indices with integer fringe jumps, per cell; glitched scans
    jumps=[{}, {38: 1, 61: -1}, {9: 1, 17: -1, 24: 1, 33: 1, 52: -1, 70: 1}],
    glitches=[[103], [12], [87]],
    noise=0.0050,
)


def w2_func(rpm, ramp):
    w2max = (rpm * 2.0 * np.pi / 60.0) ** 2

    def f(t):
        # linear rpm ramp from 0 to rpm over `ramp` seconds
        x = min(1.0, max(t, 0.0) / ramp)
        return w2max * x * x
    return f, w2max


def w2t_integral(t, rpm, ramp):
    w2max = (rpm * 2.0 * np.pi / 60.0) ** 2
    t = np.asarray(t, float)
    return np.where(t < ramp, w2max * t ** 3 / (3 * ramp ** 2), w2max * (ramp / 3.0 + (t - ramp)))


def s20w(s, P):
    return s * (P["eta"] / P["eta_w"]) * (1 - P["vbar"] * P["rho_w"]) / (1 - P["vbar"] * P["rho"])


def main(seed=20261101, out=OUT, fine=True):
    P = TRUTH
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    s1, D1 = hydro(P["M1"], P["vbar"], P["rho"], P["eta"], P["ff0_1"], P["T"])
    sn, Dn = hydro(P["n"] * P["M1"], P["vbar"], P["rho"], P["eta"], P["ff0_n"], P["T"])
    sa, Da = hydro(P["agg_mult"] * P["M1"], P["vbar"], P["rho"], P["eta"], P["ff0_agg"], P["T"])
    f, w2max = w2_func(P["rpm"], P["ramp_s"])
    rgrid = np.round(np.arange(5.880, 7.2600, 0.0010), 4)
    # W [M] * M1 [g/mol] = g/L = mg/ml
    k_sig = P["M1"] * P["fringes_per_mgml"]
    sb, Db = P["buf_s"], P["buf_D"]
    truth_cells = []
    for c, cell in enumerate(["1", "2", "3"]):
        m, b = P["meniscus"][c], P["bottom"][c]
        W = P["load_uM"][c] * 1e-6
        # scan times: cells read sequentially, ~100 s cadence with jitter
        t0 = 420.0 + 31.0 * c
        ts = t0 + np.cumsum(np.r_[0, 98.0 + rng.uniform(-3, 6, 159)])
        Wr = W * (1 - P["agg_frac"])
        Wa = W * P["agg_frac"] / P["agg_mult"]       # aggregate molar conc (particles)
        r_c, cs = simulate(m, b, f, ts, np.array([Wr]), P["n"], P["Kd"], P["koff"],
                           s1, D1, sn, Dn, extra=[(Wa, sa, Da), (P["buf_amp"][c], sb, Db), (P["mic_amp"][c], P["mic_s"], P["mic_D"])],
                           N=3000 if fine else 1000, dt=1.0 if fine else 5.0,
                           react_sub=4 if fine else 2,
                           ks=P["ks"], M1w=P["M1"], wts=[P["agg_mult"] * P["M1"], 0.0, 0.0])
        mono_eq = cs[0] + cs[1] + cs[2] * P["agg_mult"]
        sig = mono_eq * k_sig + cs[3] + cs[4]  # buffer and micelle mismatch signals are in fringes already
        # scans with integer fringe-count jumps (steep boundaries) and glitched segments
        jumps = {int(k): int(v) for k, v in P["jumps"][c].items()}
        glitches = set(P["glitches"][c])
        log = dict(jumps={}, glitches=[])
        # time-invariant noise pattern (optics): smooth + pixel-level
        x = (rgrid - rgrid[0]) / (rgrid[-1] - rgrid[0])
        ti = (0.012 * np.sin(2 * np.pi * (3.1 * x + rng.uniform())) + 0.008 * np.sin(2 * np.pi * (11.7 * x + rng.uniform()))
              + rng.normal(0, 0.004, rgrid.size))
        files = []
        for k, t in enumerate(ts):
            y = np.interp(rgrid, r_c, sig[k], left=np.nan, right=np.nan)
            inside = (rgrid > m + 0.0005) & (rgrid < b - 0.0005)
            y = np.where(inside, y, 0.0)
            ri = rng.uniform(-0.6, 0.6)
            y = y + ti + ri + rng.normal(0, P["noise"], rgrid.size)
            if k in jumps:
                g = np.gradient(np.interp(rgrid, r_c, sig[k]))
                g[~((rgrid > m + 0.03) & (rgrid < b - 0.12))] = 0.0
                rj = rgrid[np.argmax(np.abs(g))] + rng.uniform(-0.004, 0.004)
                y[rgrid > rj] += jumps[k]
                log["jumps"][k + 1] = dict(r=float(rj), n=jumps[k])
            if k in glitches:
                r0 = rng.uniform(m + 0.15, b - 0.2)
                gsel = (rgrid > r0) & (rgrid < r0 + 0.07)
                y[gsel] = y[gsel][0] + np.cumsum(rng.normal(0, 0.08, gsel.sum()))
                log["glitches"].append(k + 1)
            # air above meniscus: drifting fringe garbage; meniscus artefact spike
            above = rgrid <= m
            y[above] = ri + np.cumsum(rng.normal(0, 0.02, above.sum()))[::-1] + rng.uniform(-0.4, 0.4)
            spike = np.abs(rgrid - m) < 0.006
            y[spike] += rng.uniform(0.8, 1.6) * np.sign(rng.uniform(-1, 1)) * np.exp(-((rgrid[spike] - m) / 0.002) ** 2)
            below = rgrid >= b
            y[below] = y[~below][-1] + np.cumsum(rng.normal(0, 0.05, below.sum()))
            temp = 20.0 + rng.normal(0, 0.02)
            w2t = float(w2t_integral(t, P["rpm"], P["ramp_s"]))
            rpm = int(P["rpm"]) if t > P["ramp_s"] else int(P["rpm"] * t / P["ramp_s"])
            name = f"{cell}{k + 1:05d}.IP"
            with open(os.path.join(out, f"cell{cell}", name) if False else os.path.join(out, name), "w") as fh:
                fh.write(f"SV run 2026-09-14 cell {cell} interference 655 nm\n")
                fh.write(f"I {cell} {temp:.1f} {rpm} {int(round(t))} {w2t:.5E} 655 0\n")
                for rr, yy in zip(rgrid, y):
                    fh.write(f"{rr:.4f} {yy:.5f}\n")
            files.append(name)
        truth_cells.append(dict(cell=cell, meniscus=m, bottom=b, load_uM=P["load_uM"][c], n_scans=len(ts),
                                buffer_amp=P["buf_amp"][c], micelle_amp=P["mic_amp"][c], **log))
    truth = dict(
        n=P["n"], Kd_uM=P["Kd"] * 1e6, koff=P["koff"], log10_koff=float(np.log10(P["koff"])),
        s20w_monomer=s20w(s1, P) * 1e13, s20w_oligomer=s20w(sn, P) * 1e13,
        s20w_aggregate=s20w(sa, P) * 1e13, aggregate_present=True,
        aggregate_fraction=P["agg_frac"], ks_ml_per_mg=P["ks"], micelle_s=P["mic_s"], micelle_D=P["mic_D"],
        ff0_monomer=P["ff0_1"], ff0_oligomer=P["ff0_n"],
        s_buffer=dict(monomer=s1 * 1e13, oligomer=sn * 1e13, aggregate=sa * 1e13),
        D=dict(monomer=D1, oligomer=Dn, aggregate=Da),
        cells=truth_cells, seed=seed,
    )
    return truth


if __name__ == "__main__":
    tr = main()
    with open(os.path.join(HERE, "truth.json"), "w") as fh:
        json.dump(tr, fh, indent=2)
    print(json.dumps(tr, indent=2))
