"""Generate list-mode runs of an electrical sensing zone (Coulter-principle) particle counter.

python3 generate_data.py SEED OUT_DIR [LOT] [TRUTH_JSON]
Writes method.txt and runs/{background,calibration,sample}.csv. Not run by the verifier;
tests/heldout/build.py imports it at image build.
"""
import json, os, sys
import numpy as np

APERTURE_UM = 100.0
METERED_ML = 0.500
THRESH_MV = 12.0
DEAD_US = 4.0
NOISE_MV = 0.4
BEAD_D = 5.00                  # um, certified modal diameter of the latex calibrant
BEAD_CV = 0.012

LOTS = {
    "shipped": dict(c0=1.83e8, dimer=0.0312, med=3.02, gsd=1.034, dil=1000.0, tau=27.6, k=1.312, debris=14.0,
                    t_an=31.4),
    "H1": dict(c0=2.12e8, dimer=0.0, med=2.86, gsd=1.031, dil=1000.0, tau=26.9, k=1.287, debris=18.5, t_an=29.6),
    "H2": dict(c0=1.31e8, dimer=0.0547, med=3.21, gsd=1.038, dil=1000.0, tau=28.4, k=1.335, debris=11.0, t_an=33.2),
    "H3": dict(c0=1.66e8, dimer=0.0198, med=2.94, gsd=1.033, dil=1000.0, tau=27.1, k=1.301, debris=16.2, t_an=30.5),
}

def random_lot(rng):
    u = lambda a, b: float(rng.uniform(a, b))
    return dict(c0=u(1.2e8, 2.2e8), dimer=0.0 if rng.random() < 0.25 else u(0.01, 0.06), med=u(2.8, 3.3),
                gsd=u(1.028, 1.040), dil=1000.0, tau=u(26.5, 28.8), k=u(1.27, 1.35), debris=u(10, 20), t_an=u(29, 34))

def vol(d):
    return np.pi / 6 * d ** 3

def edge_factor(rng, n):
    """Off-axis passages give larger pulses (inhomogeneous field near the aperture wall)."""
    u = np.sqrt(rng.random(n))               # radial position, uniform over the aperture area
    return 1 + 0.16 * u ** 6

def detect(arr_t, heights, tau, rng):
    """Merge overlapping sin^2 pulses, threshold, dead time. Returns (start, width, peak) per event."""
    order = np.argsort(arr_t); t = arr_t[order]; h = heights[order]
    n = len(t)
    ev = []
    i = 0
    grid = 0.1
    while i < n:
        j = i
        end = t[i] + tau
        while j + 1 < n and t[j + 1] < end:
            j += 1; end = max(end, t[j] + tau)
        if j == i:
            hh = h[i]
            if hh > THRESH_MV:
                w = tau * (1 - 2 / np.pi * np.arcsin(np.sqrt(THRESH_MV / hh)))
                s = t[i] + (tau - w) / 2
                ev.append((s, w, hh))
        else:
            tt = np.arange(t[i], end + grid, grid)
            sig = np.zeros_like(tt)
            for k in range(i, j + 1):
                x = (tt - t[k]) / tau
                m = (x >= 0) & (x <= 1)
                sig[m] += h[k] * np.sin(np.pi * x[m]) ** 2
            above = sig > THRESH_MV
            if above.any():
                d = np.diff(above.astype(int))
                starts = list(np.where(d == 1)[0] + 1); ends = list(np.where(d == -1)[0] + 1)
                if above[0]: starts = [0] + starts
                if above[-1]: ends = ends + [len(tt)]
                for a, b in zip(starts, ends):
                    ev.append((tt[a], (b - a) * grid, sig[a:b].max()))
        i = j + 1
    ev.sort()
    out, last_end = [], -1e9
    for s, w, p in ev:
        if s < last_end + DEAD_US:
            last_end = max(last_end, s + w)
            continue
        out.append((s, w, p)); last_end = s + w
    out = np.array(out)
    out[:, 1] += rng.normal(0, 0.15, len(out))
    out[:, 2] += rng.normal(0, NOISE_MV, len(out))
    return out

def run(rng, rate_obj, t_an, sizes_fn, tau, k, debris):
    n = rng.poisson(rate_obj * t_an)
    t = np.sort(rng.random(n)) * t_an * 1e6
    v = sizes_fn(n)
    h = k * v * edge_factor(rng, n)
    nd = rng.poisson(debris * t_an)
    td = rng.random(nd) * t_an * 1e6
    hd = THRESH_MV * (1 + rng.exponential(0.35, nd))
    return detect(np.r_[t, td], np.r_[h, hd], tau, rng)

def write_run(path, header, ev):
    with open(path, "w") as fh:
        for kk, vv in header.items():
            fh.write(f"# {kk} = {vv}\n")
        fh.write("t_start_us,width_us,peak_mV\n")
        for s, w, p in ev:
            fh.write(f"{s:.2f},{w:.2f},{p:.2f}\n")

def build(seed, lot):
    rng = np.random.default_rng(seed)
    L = lot
    flow = METERED_ML / L["t_an"]                         # mL/s through the aperture
    c_meas = L["c0"] / L["dil"]                           # objects per mL in the measured electrolyte
    mu, sg = np.log(L["med"]), np.log(L["gsd"])
    def sample_sizes(n):
        d1 = np.exp(mu + sg * rng.standard_normal(n))
        v = vol(d1)
        dm = rng.random(n) < L["dimer"]
        d2 = np.exp(mu + sg * rng.standard_normal(dm.sum()))
        v[dm] += vol(d2)
        return v
    common = {"aperture_um": APERTURE_UM, "metered_volume_mL": METERED_ML, "threshold_mV": THRESH_MV,
              "electrolyte": "0.9 % NaCl, 0.2 um filtered"}
    runs = {}
    ev = run(rng, 0.0, L["t_an"], sample_sizes, L["tau"], L["k"], L["debris"])
    runs["background"] = ({**common, "analysis_time_s": f"{L['t_an']:.2f}", "content": "electrolyte only"}, ev)
    bead_rate = 120.0
    t_cal = 20.0
    ev = run(rng, bead_rate, t_cal, lambda n: vol(BEAD_D * (1 + BEAD_CV * rng.standard_normal(n))),
             L["tau"], L["k"], L["debris"])
    runs["calibration"] = ({**common, "analysis_time_s": f"{t_cal:.2f}",
                            "content": f"latex calibrant, certified modal diameter {BEAD_D:.2f} um, dilute"}, ev)
    ev = run(rng, c_meas * flow, L["t_an"], sample_sizes, L["tau"], L["k"], L["debris"])
    runs["sample"] = ({**common, "analysis_time_s": f"{L['t_an']:.2f}",
                       "content": f"sample suspension diluted 1:{L['dil']:.0f} by volume in electrolyte"}, ev)
    truth = dict(concentration_per_mL=L["c0"], doublet_fraction=L["dimer"], median_diameter_um=L["med"])
    return runs, truth

def write(seed, out, lot_name, truth_path=None):
    lot = LOTS[lot_name] if lot_name in LOTS else random_lot(np.random.default_rng(seed + 55))
    runs, truth = build(seed, lot)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    with open(os.path.join(out, "method.txt"), "w") as fh:
        fh.write("\n".join([
            "# Electrical sensing zone counter, list-mode acquisition",
            f"aperture_diameter_um = {APERTURE_UM:.0f}",
            f"metered_volume_mL = {METERED_ML:.3f}",
            f"pulse_threshold_mV = {THRESH_MV:.1f}",
            "each event: start time of the threshold crossing (us), time above threshold (us), peak height (mV)",
            ""]))
    for name, (hdr, ev) in runs.items():
        write_run(os.path.join(out, "runs", f"{name}.csv"), hdr, ev)
    if truth_path:
        with open(truth_path, "w") as fh:
            json.dump(truth, fh, indent=2)
    return truth, lot

if __name__ == "__main__":
    seed, out = int(sys.argv[1]), sys.argv[2]
    lot = sys.argv[3] if len(sys.argv) > 3 else "shipped"
    tp = sys.argv[4] if len(sys.argv) > 4 else None
    print(json.dumps(write(seed, out, lot, tp)[0], indent=2))
