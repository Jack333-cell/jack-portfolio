"""Generate HPGe gamma spectra (ORTEC .Spe ASCII) for the effluent-assay task. Not run by the verifier.

Lot directory contents (same names as /app/data):
  CAL.Spe             mixed-nuclide standard, 1 L Marinelli beaker, water matrix
  cal_certificate.txt certified activities at the reference date
  BKG.Spe             Marinelli beaker filled with deionised water
  SAMPLE.Spe          liquid effluent sample
  sample_info.txt     volume and sampling date
  nuclear_data.json   decay schemes (copied from environment/data)
  peak_to_total.txt   volume-averaged peak-to-total ratios of the geometry

Detector physics in the data: Hypermet peak shape (Gaussian, low-energy exponential tail, step),
energy-dependent resolution, Compton continua with multiple-scattering plateau and backscatter peak,
true-coincidence summing (summing-out and summing-in, exact enumeration over decay paths with the
volume-averaged full-energy-peak and total efficiencies, isotropic emission), Pb x-rays and annihilation
line in the room background, gain/offset drift between spectra (headers carry an older calibration),
dead time (live < real), decay before and during counting, Poisson counting statistics.
"""
import datetime as dt
import itertools
import json
import os
import shutil
import sys

import numpy as np
from scipy.special import erfc, erfcx

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_SRC = os.environ.get("HPGE_DATA_SRC", os.path.join(HERE, "..", "environment", "data"))
NCH = 8192
LLD_KEV = 22.0
SQ2 = np.sqrt(2.0)
LN2 = np.log(2.0)


# ----------------------------------------------------------------------------- detector response
def efficiency(E):
    """Volume-averaged full-energy-peak efficiency, 1 L Marinelli on the endcap, 1 mm Cu absorber."""
    E = np.asarray(E, float)
    return 0.075 * (E / 200.0) ** -0.90 * np.exp(-(90.0 / E) ** 2.8)


def peak_to_total(E):
    E = np.asarray(E, float)
    return 1.0 / (1.0 + (E / 330.0) ** 1.15)


def total_efficiency(E):
    return efficiency(E) / peak_to_total(E)


def fwhm(E):
    E = np.asarray(E, float)
    return np.sqrt(0.62 ** 2 + 0.00168 * E + 2.4e-7 * E ** 2)


def tail_fraction(E):
    return 0.05 + 0.10 * np.exp(-np.asarray(E, float) / 500.0)


def tail_slope(E):
    return 1.0 + 0.0012 * np.asarray(E, float)        # keV


STEP = 3.0e-4          # step height / Gaussian peak height


def peak_density(x, N, sig, ft, tau):
    g = np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
    b = (x / sig + sig / tau) / SQ2
    t = np.where(b > 0, np.exp(-0.5 * (x / sig) ** 2) * erfcx(np.maximum(b, 0)),
                 np.exp(np.minimum(x / tau + sig ** 2 / (2 * tau ** 2), 700)) * erfc(np.minimum(b, 0)))
    t = t / (2 * tau)
    hg = (1 - ft) * N / (np.sqrt(2 * np.pi) * sig)
    return N * ((1 - ft) * g + ft * t) + STEP * hg * 0.5 * erfc(x / (SQ2 * sig))


_CD = {}


def compton_density(E0, grid):
    key = round(float(E0), 3)
    if key in _CD:
        return _CD[key]
    a = E0 / 511.0
    Tmax = E0 * 2 * a / (1 + 2 * a)
    s = np.clip(grid / E0, 0, 0.999999)
    kn = 2 + s ** 2 / (a ** 2 * (1 - s) ** 2) + s / (1 - s) * (s - 2 / a)
    kn = np.where(grid <= Tmax, np.maximum(kn, 0), 0.0)
    kn /= max(np.trapezoid(kn, grid), 1e-30)
    plat = np.where((grid > Tmax) & (grid < E0 - 3 * fwhm(E0)), 1.0, 0.0)
    plat = plat / np.trapezoid(plat, grid) if plat.any() else plat
    Eb = E0 / (1 + 2 * a)
    sb = max(0.04 * Eb, 3.0)
    back = np.exp(-0.5 * ((grid - Eb) / sb) ** 2)
    back /= max(np.trapezoid(back, grid), 1e-30)
    dens = 0.78 * kn + 0.15 * plat + 0.07 * back
    sig = fwhm(Tmax) / 2.3548 + 1.5
    k = np.exp(-0.5 * (np.arange(-30, 31) * (grid[1] - grid[0]) / sig) ** 2)
    dens = np.convolve(dens, k / k.sum(), mode="same")
    dens /= max(np.trapezoid(dens, grid), 1e-30)
    _CD[key] = dens
    return dens


# ----------------------------------------------------------------------------- decay paths
def load_nuclear_data(path=os.path.join(DATA_SRC, "nuclear_data.json")):
    return {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def decay_paths(nd):
    """List of (probability per decay, [(photon energy, photon emission probability per transition)])."""
    trans = nd["transitions"]
    out = {}
    for t in trans:
        out.setdefault(round(t["from_keV"], 3), []).append(t)
    paths = []

    def walk(level, prob, photons):
        ts = out.get(round(level, 3), [])
        if not ts:
            paths.append((prob, photons))
            return
        tot = sum(t["transition_per_100_decays"] for t in ts)
        for t in ts:
            b = t["transition_per_100_decays"] / tot
            pg = t["gamma_per_100_decays"] / t["transition_per_100_decays"]
            walk(t["to_keV"], prob * b, photons + [(t["gamma_keV"], pg)])

    for lev, f in nd["feeding_percent"].items():
        walk(float(lev), f / 100.0, [])
    return paths


def detector_response(nd):
    """Exact coincidence-summing response per decay: (peaks {energy: prob}, continua [(prob, E_partial,
    shift)]), with independent detection of each photon (isotropic emission, volume-averaged efficiencies)."""
    peaks, conts = {}, []
    for prob, photons in decay_paths(nd):
        opts = []
        for E, pg in photons:
            ep, et = float(efficiency(E)), float(total_efficiency(E))
            opts.append([("none", 1 - pg * et, E), ("fep", pg * ep, E), ("part", pg * (et - ep), E)])
        for combo in itertools.product(*opts):
            p = prob
            for o in combo:
                p *= o[1]
            if p <= 0:
                continue
            fep = sum(o[2] for o in combo if o[0] == "fep")
            parts = [o[2] for o in combo if o[0] == "part"]
            if not parts:
                if fep > 0:
                    k = round(fep, 3)
                    peaks[k] = peaks.get(k, 0.0) + p
            else:
                main = max(parts)
                shift = fep + sum(0.4 * e for e in parts if e != main)
                conts.append((p, main, shift))
    return peaks, conts


# ----------------------------------------------------------------------------- spectrum builder
class Spectrum:
    def __init__(self, cal):
        self.cal = cal
        ch = np.arange(NCH + 1) - 0.5
        self.edges = cal[0] + cal[1] * ch + cal[2] * ch ** 2
        self.mid = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.width = np.diff(self.edges)
        self.grid = np.arange(0.0, 3400.0, 0.5)
        self.cont = np.zeros_like(self.grid)
        self.mu = np.zeros(NCH)
        f = (np.arange(8) + 0.5) / 8
        self.fine = self.edges[:-1, None] + self.width[:, None] * f[None, :]

    def add_peak(self, E0, N, extra_fwhm=0.0):
        if N <= 0:
            return
        sig = np.sqrt(fwhm(E0) ** 2 + extra_fwhm ** 2) / 2.3548
        ft, tau = float(tail_fraction(E0)), float(tail_slope(E0))
        lo = np.searchsorted(self.mid, E0 - 12 * sig - 40 * tau)
        hi = np.searchsorted(self.mid, E0 + 8 * sig)
        x = self.fine[lo:hi] - E0
        self.mu[lo:hi] += peak_density(x, N, sig, ft, tau).mean(1) * self.width[lo:hi]
        hg = (1 - ft) * N / (np.sqrt(2 * np.pi) * sig)
        self.mu[:lo] += STEP * hg * self.width[:lo]

    def add_continuum(self, N, E_partial, shift=0.0):
        if N <= 0:
            return
        d = compton_density(E_partial, self.grid)
        self.cont += N * np.interp(self.grid - shift, self.grid, d, left=0.0, right=0.0)

    def add_single_line(self, E, Npeak, extra_fwhm=0.0):
        """Line without coincidences (room background): peak plus its own continuum."""
        self.add_peak(E, Npeak, extra_fwhm)
        self.add_continuum(Npeak * (1 / peak_to_total(E) - 1), E)

    def add_nuclide(self, response, decays):
        peaks, conts = response
        for E, p in peaks.items():
            self.add_peak(E, p * decays)
        for p, Ep, sh in conts:
            self.add_continuum(p * decays, Ep, sh)

    def add_flat(self, f):
        self.mu += f(self.mid) * self.width

    def expected(self):
        mu = self.mu + np.interp(self.mid, self.grid, self.cont) * self.width
        mu[self.mid < LLD_KEV] = 0.0
        return np.maximum(mu, 0.0)


def write_spe(path, spec_id, start, live, real, counts, header_cal, remark):
    lines = ["$SPEC_ID:", spec_id, "$SPEC_REM:", "DET# 1", "DETDESC# HPGe p-type coaxial, 60 % relative efficiency",
             remark, "$DATE_MEA:", start.strftime("%m/%d/%Y %H:%M:%S"), "$MEAS_TIM:", f"{live:.2f} {real:.2f}",
             "$DATA:", f"0 {NCH - 1}"]
    lines += [f"{int(c):8d}" for c in counts]
    lines += ["$ROI:", "0", "$PRESETS:", "Live Time", f"{int(round(live))}", "0",
              "$ENER_FIT:", f"{header_cal[0]:.6f} {header_cal[1]:.8f}",
              "$MCA_CAL:", "3", f"{header_cal[0]:.6E} {header_cal[1]:.6E} {header_cal[2]:.6E} keV"]
    with open(path, "w", newline="\r\n") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- lots
HEADER_CAL = (-0.42, 0.366270, 1.6e-8)
TRUE_CAL = (-0.31, 0.366300, 1.6e-8)
BKG_LINES = [
    (72.805, 0.0026), (74.969, 0.0043), (84.94, 0.0013), (87.3, 0.0005),
    (238.632, 0.0012), (295.224, 0.0024), (351.932, 0.0041), (583.187, 0.0016),
    (609.316, 0.0052), (911.204, 0.0011), (968.971, 0.0007), (1120.295, 0.0016),
    (1460.822, 0.0118), (1764.498, 0.0017), (2614.511, 0.0026),
    (661.657, 0.0010), (1173.228, 0.0011), (1332.492, 0.0010),      # Cs-137 and Co-60 in the shield
]
ANNIHILATION_RATE = 0.0061


def bkg_continuum(E):
    return 0.0045 * np.exp(-E / 110.0) + 0.0009 * np.exp(-E / 900.0) + 0.000035


def add_background(sp, live):
    for E, r in BKG_LINES:
        sp.add_single_line(E, r * live)
    sp.add_peak(511.0, ANNIHILATION_RATE * live, extra_fwhm=2.4)
    sp.add_flat(lambda E: bkg_continuum(E) * live)


def mean_decay_factor(lam, treal):
    x = lam * treal
    return (1 - np.exp(-x)) / x if x > 1e-12 else 1.0


DEFAULT = dict(
    cal_ref=dt.datetime(2026, 7, 1, 12, 0), cal_start=dt.datetime(2026, 8, 14, 9, 14),
    cal_live=20000.0, cal_dead=0.052, cal_drift=(0.06, 1.00012, 0.0),
    cal_act={"Am-241": 3100.0, "Cd-109": 21000.0, "Co-57": 900.0, "Ce-139": 1100.0, "Hg-203": 3600.0,
             "Sn-113": 2300.0, "Sr-85": 3000.0, "Cs-137": 1800.0, "Y-88": 3400.0, "Co-60": 1900.0},
    bkg_start=dt.datetime(2026, 8, 15, 16, 2), bkg_live=400000.0, bkg_dead=0.0012, bkg_drift=(-0.10, 1.00031, 0.0),
    sampling=dt.datetime(2026, 9, 1, 8, 30), smp_start=dt.datetime(2026, 9, 9, 13, 5), smp_live=80000.0,
    smp_dead=0.0060, smp_drift=(0.15, 1.00043, 0.0), volume_L=1.000,
    conc={"Mn-54": 9.24, "Co-60": 0.852, "Cs-134": 24.6, "Cs-137": 31.2},          # Bq/L at sampling
)
SAMPLE_NUCLIDES = ("Mn-54", "Co-60", "Cs-134", "Cs-137")


def make_lot(out, seed, **kw):
    P = dict(DEFAULT)
    P.update(kw)
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    ND = load_nuclear_data()
    resp = {n: detector_response(d) for n, d in ND.items()}
    lam = {n: LN2 / d["half_life_days"] for n, d in ND.items()}
    days = lambda a, b: (b - a).total_seconds() / 86400.0  # noqa: E731

    def spectrum(drift):
        return Spectrum((TRUE_CAL[0] + drift[0], TRUE_CAL[1] * drift[1], TRUE_CAL[2]))

    # calibration standard
    sp = spectrum(P["cal_drift"])
    live, real = P["cal_live"], P["cal_live"] / (1 - P["cal_dead"])
    t0 = days(P["cal_ref"], P["cal_start"])
    for n, A0 in P["cal_act"].items():
        A = A0 * np.exp(-lam[n] * t0) * mean_decay_factor(lam[n], real / 86400.0)
        sp.add_nuclide(resp[n], A * live)
    add_background(sp, live)
    write_spe(os.path.join(out, "CAL.Spe"), "Mixed gamma standard, 1 L Marinelli, water matrix", P["cal_start"],
              live, real, rng.poisson(sp.expected()), HEADER_CAL, "Geometry: 1 L Marinelli on endcap, 1 mm Cu absorber")
    with open(os.path.join(out, "cal_certificate.txt"), "w") as fh:
        fh.write("# Mixed-nuclide standard solution, 1.000 L in a Marinelli beaker of the sample type "
                 "(water matrix, same fill volume as the samples)\n")
        fh.write(f"# Reference date: {P['cal_ref']:%Y-%m-%d %H:%M} (UTC)\n")
        fh.write("# nuclide  activity_Bq  rel_std_unc_percent (k=1)\n")
        for n, a in P["cal_act"].items():
            fh.write(f"{n:8s} {a:10.1f} {1.2:5.1f}\n")

    # background
    sp = spectrum(P["bkg_drift"])
    live, real = P["bkg_live"], P["bkg_live"] / (1 - P["bkg_dead"])
    add_background(sp, live)
    write_spe(os.path.join(out, "BKG.Spe"), "Background, Marinelli with deionised water", P["bkg_start"], live, real,
              rng.poisson(sp.expected()), HEADER_CAL, "Geometry: 1 L Marinelli on endcap, 1 mm Cu absorber")

    # sample
    sp = spectrum(P["smp_drift"])
    live, real = P["smp_live"], P["smp_live"] / (1 - P["smp_dead"])
    ts = days(P["sampling"], P["smp_start"])
    for n in SAMPLE_NUCLIDES:
        c = P["conc"][n]
        if c <= 0:
            continue
        A = c * P["volume_L"] * np.exp(-lam[n] * ts) * mean_decay_factor(lam[n], real / 86400.0)
        sp.add_nuclide(resp[n], A * live)
    add_background(sp, live)
    write_spe(os.path.join(out, "SAMPLE.Spe"), "Liquid effluent sample", P["smp_start"], live, real,
              rng.poisson(sp.expected()), HEADER_CAL, "Geometry: 1 L Marinelli on endcap, 1 mm Cu absorber")
    with open(os.path.join(out, "sample_info.txt"), "w") as fh:
        fh.write(f"volume_L = {P['volume_L']:.3f}\n")
        fh.write(f"sampling_datetime_utc = {P['sampling']:%Y-%m-%d %H:%M}\n")
    for f in ("nuclear_data.json", "peak_to_total.txt"):
        src = os.path.join(DATA_SRC, f)
        if os.path.abspath(os.path.join(out, f)) != os.path.abspath(src):
            shutil.copy(src, os.path.join(out, f))
    return {n: float(max(P["conc"][n], 0.0)) for n in SAMPLE_NUCLIDES}


def write_peak_to_total(path=os.path.join(DATA_SRC, "peak_to_total.txt")):
    Es = [50, 60, 80, 100, 122, 150, 200, 250, 300, 400, 500, 600, 700, 800, 1000, 1200, 1400, 1600, 1800,
          2000, 2500, 3000]
    with open(path, "w") as fh:
        fh.write("# Volume-averaged peak-to-total ratio of the 1 L Marinelli geometry (water matrix, 1 mm Cu "
                 "absorber),\n# measured with single-line sources. Total = all counts above the 22 keV threshold.\n")
        fh.write("# energy_keV  peak_to_total\n")
        for E in Es:
            fh.write(f"{E:6d}  {float(peak_to_total(E)):.4f}\n")


# held-out lots used for grading (the verifier builds them into /grading at image build)
HELDOUT = {
    "H1": dict(seed=7411, conc={"Mn-54": 3.61, "Co-60": 0.0, "Cs-134": 71.8, "Cs-137": 12.4},
               sampling=dt.datetime(2026, 9, 14, 7, 50), smp_start=dt.datetime(2026, 9, 18, 10, 12),
               smp_live=86400.0, smp_dead=0.011, smp_drift=(-0.12, 0.99968, 0.0),
               cal_start=dt.datetime(2026, 9, 2, 8, 40), cal_drift=(0.02, 0.99981, 0.0),
               bkg_start=dt.datetime(2026, 9, 3, 15, 30), bkg_drift=(0.08, 1.00022, 0.0)),
    "H2": dict(seed=7412, conc={"Mn-54": 14.3, "Co-60": 2.37, "Cs-134": 6.48, "Cs-137": 55.1},
               sampling=dt.datetime(2026, 10, 2, 13, 15), smp_start=dt.datetime(2026, 10, 13, 9, 30),
               smp_live=72000.0, smp_dead=0.0042, smp_drift=(0.21, 1.00051, 0.0),
               cal_start=dt.datetime(2026, 9, 28, 9, 5), cal_drift=(-0.05, 1.00035, 0.0),
               bkg_start=dt.datetime(2026, 9, 29, 16, 45), bkg_drift=(0.11, 1.00012, 0.0)),
    "H3": dict(seed=7413, conc={"Mn-54": 6.05, "Co-60": 0.618, "Cs-134": 38.2, "Cs-137": 20.3},
               sampling=dt.datetime(2026, 10, 20, 9, 0), smp_start=dt.datetime(2026, 10, 23, 14, 40),
               smp_live=90000.0, smp_dead=0.0077, smp_drift=(-0.03, 0.99989, 0.0),
               cal_start=dt.datetime(2026, 10, 16, 8, 20), cal_drift=(0.09, 1.00008, 0.0),
               bkg_start=dt.datetime(2026, 10, 17, 15, 10), bkg_drift=(-0.14, 1.00027, 0.0)),
}


if __name__ == "__main__":
    write_peak_to_total()
    out = sys.argv[1] if len(sys.argv) > 1 else DATA_SRC
    print(json.dumps(make_lot(out, 20261107)))
