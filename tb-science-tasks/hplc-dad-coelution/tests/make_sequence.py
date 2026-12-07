"""Write the HPLC-DAD sequence files for hplc-dad-coelution (shipped and grading sequences).

Reversed-phase gradient run, diode-array detector 210-400 nm (2 nm), 4 Hz, 0-10 min.
Injections: blanks, placebo, a system-suitability (resolution) solution of A spiked with
B, C and D, A standards at 50/100/120 % of nominal, B/C/D standards at two levels, three
sample injections from one sample preparation. The composition of every solution is set
here, so the true values are known by construction; TRUTH holds the shipped sample.

Effects present in the data (none is spelled out in the instruction beyond the facts an
analyst would have on the sequence sheet):
  * column shape: Gaussian band convolved with a two-exponential tail, compound
    specific (the basic main component A tails more: its slow tail is a secondary,
    silanol interaction);
  * sample matrix: in the sample injections, salts from the formulation raise the ionic
    strength of the injected plug and suppress A's silanol tail (weight x MATRIX_TAIL);
    the neutral impurities and the excipient peaks are unaffected;
  * A is injected at a load where its isotherm is non-linear (Langmuir): its band
    sharpens at the front, tails and elutes earlier as the load rises; trace-level
    B, C, D are in the linear range;
  * detector stray light (absorbance compresses at high absorbance), white noise,
    per-spectrum lamp flicker;
  * gradient baseline (drift plus a hump) reproducible between injections to within
    a few percent;
  * small retention shifts between injections; injected volume varies by 0.15 % RSD;
  * placebo (excipient) peaks; one co-elutes with impurity C.
Usage: python make_sequence.py OUTDIR [SEED [TRUTH_JSON]]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import erfc, erfcx

WL = np.arange(210.0, 402.0, 2.0)
DT = 0.25 / 60.0                       # min, 4 Hz
T = np.round(np.arange(0.0, 10.0, DT), 6)

TRUTH = {
    "assay_A_percent": 98.63,          # % of label claim
    "B_percent": 0.347,                # % w/w relative to the A label claim
    "C_percent": 0.212,
    "D_percent": 0.043,
}
NOMINAL_A = 0.5000                     # mg/mL, sample solution at 100 % label claim
STRAY = 8.0e-4
NOISE = 3.0e-5
FLICKER = 1.0e-5

RT = {"A": 5.000, "D": 5.068, "B": 5.262, "C": 3.552, "X": 3.618, "Y": 7.83}
SIG = {"A": 0.0200, "D": 0.0202, "B": 0.0206, "C": 0.0170, "X": 0.0185, "Y": 0.024}
TAIL = {"A": (0.016, 0.105, 0.22), "D": (0.014, 0.075, 0.12), "B": (0.014, 0.072, 0.12),
        "C": (0.013, 0.070, 0.11), "X": (0.012, 0.060, 0.10), "Y": (0.015, 0.08, 0.10)}
B_LANGMUIR = 14.0                     # A overload strength per (mg/mL) injected
MATRIX_TAIL = 0.8                     # in the sample matrix, weight of A's slow (silanol) tail x this


def band(c, w, h):
    return h * np.exp(-0.5 * ((WL - c) / w) ** 2)


# absorbance per (mg/mL) at unit band area (AU min), i.e. mass absorptivity x detector constant
SPEC = {
    "A": band(232, 11.0, 0.2240) + band(276, 9.0, 0.0687) + band(252, 14, 0.0185),
    # D is a degradant sharing A's chromophore: bands shifted by about 0.6 nm, main band
    # slightly broader, plus a weak band near 314 nm (about 7 % of its spectrum is
    # orthogonal to A's)
    "D": band(232.6, 12.0, 0.2150) + band(276.6, 9.3, 0.0690) + band(252.5, 14, 0.0188) + band(314, 12, 0.0030),
    "B": band(246, 13.0, 0.0820) + band(305, 14.0, 0.0480),
    "C": band(221, 9.0, 0.1100) + band(268, 12.0, 0.0300) + band(340, 15, 0.0210),
    "X": band(214, 10.0, 0.0900) + band(258, 20.0, 0.0060),
    "Y": band(220, 15.0, 0.0700),
}
PLACEBO = {"X": 0.0310, "Y": 0.0450}     # mg/mL-equivalents in placebo and sample


def emg(t, t0, s, tau):
    z = (t - t0) / s
    a = (s / tau - z) / np.sqrt(2)
    out = np.empty_like(z)
    p = a >= 0
    out[p] = 0.5 / tau * np.exp(-0.5 * z[p] ** 2) * erfcx(a[p])
    q = ~p
    out[q] = 0.5 / tau * np.exp(np.minimum(0.5 * (s / tau) ** 2 - z[q] * s / tau, 700)) * erfc(a[q])
    return out


def kernel_tail(prof, tail):
    """convolve a profile on T with (1-w) exp(tau1) + w exp(tau2) (unit area)."""
    t1, t2, w = tail
    n = int(8 * t2 / DT)
    tk = np.arange(n) * DT
    k = (1 - w) * np.exp(-tk / t1) / t1 + w * np.exp(-tk / t2) / t2
    k /= k.sum()
    return np.convolve(prof, k)[: prof.size]


def plate_profile(bload, nx=600):
    """Langmuir plate model; returns (offset in units of the linear sd, unit-area profile)."""
    a = 4.0
    C = np.zeros(nx)
    q = np.zeros(nx)
    out = []
    nsteps = int(nx * (1 + a) * 1.6)
    for step in range(nsteps):
        Cn = np.r_[1.0 if step == 0 else 0.0, C[:-1]]
        M = Cn + q
        if bload > 0:
            B_ = 1 + a - bload * M
            Cc = (-B_ + np.sqrt(B_ * B_ + 4 * bload * M)) / (2 * bload)
        else:
            Cc = M / (1 + a)
        q = M - Cc
        C = Cc
        out.append(C[-1])
    out = np.array(out)
    steps = np.arange(out.size, dtype=float)
    lin_mean = nx * (1 + a)
    lin_sd = np.sqrt(nx) * (1 + a)            # plate model variance N(1+a)a/... approximate scale
    return (steps - lin_mean) / lin_sd, out / out.sum()


_PLATE_CACHE = {}


def a_profile(load_mgml, t0, shift, tail_factor=1.0):
    """elution profile of A (unit area on T, per min) at a given injected concentration."""
    bl = round(B_LANGMUIR * load_mgml, 4)
    if bl not in _PLATE_CACHE:
        x, p = plate_profile(bl)
        x0, p0 = plate_profile(0.0)
        mu0 = (x0 * p0).sum()
        sd0 = np.sqrt(((x0 - mu0) ** 2 * p0).sum())
        _PLATE_CACHE[bl] = ((x - mu0) / sd0, p / (x[1] - x[0]))
    x, p = _PLATE_CACHE[bl]
    tt = t0 + shift + x * SIG["A"]
    prof = np.interp(T, tt, p / SIG["A"], left=0, right=0)
    prof /= prof.sum() * DT
    t1, t2, w = TAIL["A"]
    return kernel_tail(prof, (t1, t2, w * tail_factor))


def linear_profile(k, shift):
    prof = emg(T, RT[k] + shift, SIG[k], 1e3)   # effectively Gaussian
    prof = np.exp(-0.5 * ((T - RT[k] - shift) / SIG[k]) ** 2)
    prof /= prof.sum() * DT
    return kernel_tail(prof, TAIL[k])


def baseline(rng, scale):
    tt = T
    drift = 2.2e-4 * tt + 0.9e-3 * np.exp(-0.5 * ((tt - 6.6) / 0.9) ** 2)
    shape = 1.0 + 0.6 * np.exp(-(WL - 210) / 25.0)
    return scale * np.outer(drift, shape) + 2.0e-4


def inject(rng, comp, shift, base_scale, matrix=False):
    """comp: dict name -> mg/mL. returns absorbance matrix (time x wavelength)."""
    Atrue = np.zeros((T.size, WL.size))
    for k, c in comp.items():
        if c <= 0:
            continue
        if k == "A":
            prof = a_profile(c, RT["A"], shift, MATRIX_TAIL if matrix else 1.0)
        else:
            prof = linear_profile(k, shift * RT[k] / RT["A"])
        Atrue += np.outer(c * prof, SPEC[k])
    A = -np.log10((10 ** (-Atrue) + STRAY) / (1 + STRAY))
    A += baseline(rng, base_scale)
    A += rng.normal(0, NOISE, A.shape) + rng.normal(0, FLICKER, (T.size, 1))
    return A


def write_sequence(outdir, seed=0, truth=TRUTH):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    seq = []
    sample = {"A": NOMINAL_A * truth["assay_A_percent"] / 100,
              "B": NOMINAL_A * truth["B_percent"] / 100,
              "C": NOMINAL_A * truth["C_percent"] / 100,
              "D": NOMINAL_A * truth["D_percent"] / 100, **PLACEBO}
    plan = [("blank", "blank", {}),
            ("placebo", "placebo", dict(PLACEBO)),
            ("sst_resolution", "system_suitability", {"A": 0.5006, "B": 0.002502, "C": 0.002494, "D": 0.002511}),
            ("std_A_050", "standard", {"A": 0.2504}),
            ("std_A_100", "standard", {"A": 0.5011}),
            ("std_A_120", "standard", {"A": 0.6008}),
            ("std_B_low", "standard", {"B": 0.000502}),
            ("std_B_high", "standard", {"B": 0.002497}),
            ("std_C_low", "standard", {"C": 0.000498}),
            ("std_C_high", "standard", {"C": 0.002508}),
            ("std_D_low", "standard", {"D": 0.000503}),
            ("std_D_high", "standard", {"D": 0.002494}),
            ("sample_1", "sample", sample),
            ("sample_2", "sample", sample),
            ("sample_3", "sample", sample),
            ("blank_end", "blank", {})]
    for i, (name, kind, comp) in enumerate(plan):
        shift = rng.normal(0, 0.003) + 0.0008 * i         # slow drift of retention over the sequence
        base_scale = 1.0 + rng.normal(0, 0.03)
        vol = 1.0 + rng.normal(0, 0.0015)                  # autosampler volume precision 0.15 % RSD
        A = inject(rng, {k: v * vol for k, v in comp.items()}, shift, base_scale, matrix=(kind == "sample"))
        with open(out / f"{name}.csv", "w") as f:
            f.write("time_min," + ",".join(f"A{int(w)}" for w in WL) + "\n")
            for tt, row in zip(T, A):
                f.write(f"{tt:.5f}," + ",".join(f"{v:.6f}" for v in row) + "\n")
        entry = {"injection": i + 1, "file": f"{name}.csv", "type": kind}
        if kind == "standard":
            (k, c), = comp.items()
            entry.update({"compound": k, "concentration_mg_per_mL": c})
        if kind == "system_suitability":
            entry.update({"concentrations_mg_per_mL": dict(comp)})
        seq.append(entry)
    sheet = {
        "injection_volume_uL": 5.0,
        "sample_solution": "one preparation, nominal 0.5000 mg/mL of A at 100 % of label claim",
        "nominal_A_mg_per_mL": NOMINAL_A,
        "placebo_solution": "excipients at the same concentration as in the sample solution, no A, B, C, D",
        "sequence": seq,
    }
    (out / "sequence.json").write_text(json.dumps(sheet, indent=2))
    return sheet


if __name__ == "__main__":
    od = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    truth = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else TRUTH
    write_sequence(od, seed, truth)
    if len(sys.argv) <= 3:
        Path(od).resolve().parent.joinpath("truth.json").write_text(json.dumps(TRUTH, indent=2))
