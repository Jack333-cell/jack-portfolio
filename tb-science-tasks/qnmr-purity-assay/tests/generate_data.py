"""Generate one qNMR lot: three preparations of a paracetamol lot with maleic acid as
internal standard in DMSO-d6, 400 MHz 1H, Bruker raw format (digitally filtered, int32),
plus an inversion-recovery series on preparation 1.

usage: python3 generate_data.py OUT_DIR SEED [TRUTH_JSON]

TRUTH_JSON (optional) overrides the lot composition and acquisition:
  {"paracetamol": w%, "chloroacetanilide": w%, "aminophenol": w%, "acetic_acid": w%,
   "D1": s, "T1_IS": s}
Not run by the verifier at test time; used by heldout/build.py and for calibration.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import firwin, fftconvolve

BF1 = 400.13
O1P = 6.175                       # carrier, ppm
O1 = O1P * BF1                    # Hz
SFO1 = BF1 + O1 * 1e-6
SW_H = 8223.684                   # Hz
TD = 65536                        # real points (32768 complex)
NPT = TD // 2
DW = 1.0 / SW_H
AQ = NPT * DW
GRPDLY = 68
OVS = 8
TD_IR = 32768
P_C13 = 0.0107                    # natural 13C abundance
ISO = -0.0013                     # 1H/13C isotope shift of a 13C-bound proton, ppm

M = {"paracetamol": 151.163, "maleic_acid": 116.072, "chloroacetanilide": 169.608,
     "aminophenol": 109.128, "acetic_acid": 60.052}
P_IS = 99.94                      # certified mass fraction of the maleic acid, %

DEFAULT = {"paracetamol": 98.21, "chloroacetanilide": 0.318, "aminophenol": 0.146,
           "acetic_acid": 0.212, "D1": 10.0, "T1_IS": 3.12}


def ab_lines(da, db, J):
    """AB quartet: (position ppm, relative intensity) for A half and B half (each sums to 1)."""
    dnu = (da - db) * BF1
    D = np.hypot(dnu, J)
    c = 0.5 * (da + db)
    s = J / D
    a = [(c + (D + J) / 2 / BF1, (1 - s) / 2), (c + (D - J) / 2 / BF1, (1 + s) / 2)]
    b = [(c - (D - J) / 2 / BF1, (1 + s) / 2), (c - (D + J) / 2 / BF1, (1 - s) / 2)]
    return Mult(a, da), Mult(b, db)


class Mult(list):
    """multiplet lines with the chemical shift of the group (centre of its 13C satellites)"""
    def __init__(self, lines, shift):
        super().__init__(lines)
        self.shift = shift


def doublet(d, J):
    return [(d + J / 2 / BF1, 0.5), (d - J / 2 / BF1, 0.5)]


def groups(rng):
    """Proton groups: name, compound, nH, lines(ppm, rel), J_CH (None = no 13C satellites),
    satellite multiplet half-splitting J_HH (0 = singlet), natural width Hz, T1 s."""
    sh = lambda s=0.0015: rng.normal(0, s)
    g = []
    # paracetamol
    pa, pb = ab_lines(7.3352 + sh(), 6.6843 + sh(), 8.92)
    g += [("P_NH", "paracetamol", 1, [(9.641 + sh(0.004), 1)], None, 0, 2.6, 1.6),
          ("P_OH", "paracetamol", 1, [(9.143 + sh(0.006), 1)], None, 0, 5.5, 1.4),
          ("P_H26", "paracetamol", 2, pa, 160.6, 8.92, 0.46, 1.95),
          ("P_H35", "paracetamol", 2, pb, 157.9, 8.92, 0.46, 2.30),
          ("P_CH3", "paracetamol", 3, [(1.9853 + sh(), 1)], 128.6, 0, 0.36, 0.95)]
    # maleic acid (internal standard)
    g += [("IS_CH", "maleic_acid", 2, [(6.2618 + sh(), 1)], 168.4, 12.3, 0.30, None),
          ("IS_COOH", "maleic_acid", 2, [(12.95 + sh(0.05), 1)], None, 0, 260.0, 1.0)]
    # 4'-chloroacetanilide (impurity J)
    ja, jb = ab_lines(7.6031 + sh(), 7.3378 + sh(), 8.85)
    g += [("J_NH", "chloroacetanilide", 1, [(10.038 + sh(0.004), 1)], None, 0, 2.8, 1.5),
          ("J_H26", "chloroacetanilide", 2, ja, 162.3, 8.85, 0.48, 2.05),
          ("J_H35", "chloroacetanilide", 2, jb, 164.9, 8.85, 0.48, 2.10),
          ("J_CH3", "chloroacetanilide", 3, [(2.0512 + sh(), 1)], 128.7, 0, 0.37, 1.00)]
    # 4-aminophenol (impurity K)
    ka, kb = ab_lines(6.4752 + sh(), 6.4183 + sh(), 8.66)
    g += [("K_OH", "aminophenol", 1, [(8.362 + sh(0.006), 1)], None, 0, 6.0, 1.5),
          ("K_H26", "aminophenol", 2, ka, 156.2, 8.66, 0.46, 2.40),
          ("K_H35", "aminophenol", 2, kb, 154.8, 8.66, 0.46, 2.45),
          ("K_NH2", "aminophenol", 2, [(4.381 + sh(0.01), 1)], None, 0, 14.0, 1.2)]
    # acetic acid (residual solvent)
    g += [("A_CH3", "acetic_acid", 3, [(1.9091 + sh(), 1)], 129.9, 0, 0.34, 2.20),
          ("A_COOH", "acetic_acid", 1, [(11.95 + sh(0.05), 1)], None, 0, 180.0, 1.0)]
    return g


def solvent_lines(rng):
    """DMSO-d5 quintet, water, broad probe/background features: (ppm, amp mmol-H, width Hz, T1)."""
    out = []
    d = 2.5000
    for k, w in zip(range(-2, 3), [1, 2, 3, 2, 1]):
        out.append((d + k * 1.92 / BF1, 52.0 * w / 9 * (1 - P_C13), 0.42, 3.4))
    for s in (-1, 1):
        for k, w in zip(range(-2, 3), [1, 2, 3, 2, 1]):
            out.append((d + ISO + s * 137.0 / 2 / BF1 + k * 1.92 / BF1, 52.0 * w / 9 * P_C13 / 2, 0.42, 3.4))
    out.append((3.331 + rng.normal(0, 0.01), rng.uniform(60, 120), rng.uniform(9, 13), 1.3))  # water
    for ppm, amp, wid in [(rng.uniform(0.5, 1.5), 10.0, 900.0), (rng.uniform(4.5, 5.5), 14.0, 1400.0),
                          (rng.uniform(8.5, 9.5), 8.0, 1100.0)]:
        out.append((ppm, amp * rng.uniform(0.7, 1.3), wid, 0.5))
    return out


def sat_factor(T1, TR):
    return 1.0 - np.exp(-TR / T1)


def build_lines(comp, masses, rng, grp, T1_IS, TR=None, ir_tau=None, ir_kappa=None, ir_TR=None):
    """List of (ppm, amplitude, natural width) for one spectrum. Amplitudes in umol-H x relaxation factor."""
    m_s, m_is = masses
    n = {k: m_s * comp[k] / 100 / M[k] * 1000 for k in ("paracetamol", "chloroacetanilide", "aminophenol", "acetic_acid")}
    n["maleic_acid"] = m_is * P_IS / 100 / M["maleic_acid"] * 1000      # umol
    lines = []

    def rfac(T1):
        if ir_tau is None:
            return sat_factor(T1, TR)
        mz0 = 1 - np.exp(-ir_TR / T1)
        return 1 - (1 + ir_kappa * mz0) * np.exp(-ir_tau / T1)

    for name, cpd, nh, mult, jch, jhh, lw, T1 in grp:
        if T1 is None:
            T1 = T1_IS
        amp = n[cpd] * nh * rfac(T1)
        if amp == 0:
            continue
        frac_main = 1 - P_C13 if jch else 1.0
        for p, r in mult:
            lines.append((p, amp * r * frac_main, lw))
        if jch:
            c = mult.shift if isinstance(mult, Mult) else sum(p * r for p, r in mult)
            pat = [(0.0, 1.0)] if jhh == 0 else [(+jhh / 2 / BF1, 0.5), (-jhh / 2 / BF1, 0.5)]
            for s in (-1, 1):
                for dp, r in pat:
                    lines.append((c + ISO + s * jch / 2 / BF1 + dp, amp * P_C13 / 2 * r, lw))
    return lines


def synth(lines, shim, phase, n_out, noise_sd, rng, extra_lines=()):
    """Digitally filtered, oversampled-then-decimated FID with group delay GRPDLY."""
    h, w0, w1, s1, fdel = shim["h"], shim["w0"], shim["w1"], shim["s1"], shim["fdel"]
    L = 2 * GRPDLY * OVS + 1
    fir = firwin(L, 0.115, window=("kaiser", 12.0))
    fir /= fir.sum()
    nov = (n_out + 2 * GRPDLY + 4) * OVS
    t = np.arange(nov) * DW / OVS - fdel * DW         # fractional extra delay -> small first-order phase
    t = np.where(t >= 0, t, -1.0)
    sig = np.zeros(nov, complex)
    pos = t >= 0
    tp = t[pos]
    acc = np.zeros(tp.size, complex)
    for ppm, amp, lw in lines:
        nu = (ppm - O1P) * BF1
        base = amp * np.exp(-2j * np.pi * nu * tp)
        acc += base * ((1 - h) * np.exp(-np.pi * (lw + w0) * tp) + h * np.exp(-np.pi * (lw + w1) * tp + 2j * np.pi * s1 * tp))
    for ppm, amp, lw in extra_lines:
        nu = (ppm - O1P) * BF1
        acc += amp * np.exp(-2j * np.pi * nu * tp - np.pi * lw * tp)
    sig[pos] = acc
    filt = fftconvolve(sig, fir, mode="full")[: nov]
    out = filt[::OVS][:n_out]
    out = out * np.exp(1j * phase)
    out = out + noise_sd * (rng.normal(size=n_out) + 1j * rng.normal(size=n_out))
    return out


def jcamp(par, title):
    lines = [f"##TITLE= Parameter file, {title}", "##JCAMPDX= 5.0", "##DATATYPE= Parameter Values",
             "##ORIGIN= Bruker BioSpin GmbH", "##OWNER= qc-lab"]
    for k, v in par.items():
        if isinstance(v, list):
            lines.append(f"##${k}= (0..{len(v)-1})")
            for i in range(0, len(v), 8):
                lines.append(" ".join(f"{x:g}" for x in v[i:i + 8]))
        elif isinstance(v, str):
            lines.append(f"##${k}= <{v}>")
        else:
            lines.append(f"##${k}= {v}")
    lines.append("##END=")
    return "\n".join(lines) + "\n"


def acq_params(ns, ds, d1, pulprog, td, rg, extra=None):
    d = [0.0] * 64
    d[1] = d1
    p = [0.0] * 64
    p[1] = 11.85
    p[2] = 23.70
    par = {"AQ_mod": 3, "BF1": BF1, "BYTORDA": 0, "D": d, "DE": 6.5, "DECIM": OVS, "DIGMOD": 1,
           "DS": ds, "DSPFVS": 23, "DTYPA": 0, "GRPDLY": GRPDLY, "NC": 0, "NS": ns, "NUC1": "1H",
           "O1": round(O1, 3), "P": p, "PULPROG": pulprog, "RG": rg, "SFO1": round(SFO1, 7),
           "SOLVENT": "DMSO", "SW": round(SW_H / SFO1, 4), "SW_h": SW_H, "TD": td, "TE": 298.0}
    if extra:
        par.update(extra)
    return par


def to_int32(fid, scale):
    arr = np.empty(2 * fid.size, dtype="<i4")
    arr[0::2] = np.round(fid.real * scale)
    arr[1::2] = np.round(fid.imag * scale)
    return arr


def generate(out, seed, truth=None):
    rng = np.random.default_rng(seed)
    cfg = dict(DEFAULT)
    if truth:
        cfg.update(truth)
    comp = {k: cfg[k] for k in ("paracetamol", "chloroacetanilide", "aminophenol", "acetic_acid")}
    D1, T1_IS = cfg["D1"], cfg["T1_IS"]
    TR = D1 + AQ
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grp = groups(rng)
    solv = solvent_lines(rng)
    ref_off = rng.normal(0, 0.003)                # lock/referencing offset, ppm
    grp = [(a, b, c, Mult([(p + ref_off, r) for p, r in m], (m.shift if isinstance(m, Mult) else m[0][0]) + ref_off),
            *rest) for a, b, c, m, *rest in grp]
    solv = [(p + ref_off, *rest) for p, *rest in solv]
    noise = 0.30                                   # per complex point, umol-H units
    preps = []
    for i in range(3):
        m_s = round(rng.uniform(18.0, 22.0), 3)
        m_is = round(rng.uniform(8.0, 11.0), 3)
        preps.append((f"prep{i+1}", m_s, m_is))
        shim = {"h": rng.uniform(0.018, 0.032), "w0": rng.uniform(0.35, 0.6), "w1": rng.uniform(7.0, 11.0),
                "s1": rng.uniform(2.0, 4.0) * rng.choice([-1, 1]), "fdel": rng.uniform(0.05, 0.4)}
        lines = build_lines(comp, (m_s, m_is), rng, grp, T1_IS, TR=TR)
        extra = [(p, a * sat_factor(t1, TR), w) for p, a, w, t1 in solv]
        fid = synth(lines, shim, rng.uniform(-np.pi, np.pi), NPT, noise, rng, extra)
        rg = 101
        d = out / f"prep{i+1}" / "10"
        d.mkdir(parents=True, exist_ok=True)
        to_int32(fid, 2 ** 29 / np.abs(fid).max()).tofile(d / "fid")
        (d / "acqus").write_text(jcamp(acq_params(64, 4, D1, "zg", TD, rg), f"prep{i+1}/10"))
        (d / "pulseprogram").write_text(";zg\n;single 90-degree pulse (p1, pl1), acquisition\n1 ze\n2 d1\n  p1 ph1\n  go=2 ph31\n  wr #0\nexit\nph1=0 2 2 0 1 3 3 1\nph31=0 2 2 0 1 3 3 1\n")
        if i == 0:
            ir_shim = shim
            ir_masses = (m_s, m_is)
    # inversion recovery on prep1 (t1ir: d1 - p2 - vd - p1 - acquire)
    vd = [0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    d1_ir, kappa = 30.0, rng.uniform(0.90, 0.96)
    aq_ir = (TD_IR // 2) * DW
    rows = []
    for tau in vd:
        lines = build_lines(comp, ir_masses, rng, grp, T1_IS, ir_tau=tau, ir_kappa=kappa, ir_TR=d1_ir + aq_ir)
        extra = [(p, a * (1 - (1 + kappa * (1 - np.exp(-(d1_ir + aq_ir) / t1))) * np.exp(-tau / t1)), w)
                 for p, a, w, t1 in solv]
        fid = synth(lines, ir_shim, rng.uniform(-np.pi, np.pi) * 0 + 0.7, TD_IR // 2, noise * np.sqrt(64 / 8), rng, extra)
        rows.append(fid)
    d = out / "prep1" / "11"
    d.mkdir(parents=True, exist_ok=True)
    sc = 2 ** 29 / max(np.abs(r).max() for r in rows)
    np.concatenate([to_int32(r, sc) for r in rows]).tofile(d / "ser")
    (d / "acqus").write_text(jcamp(acq_params(8, 4, d1_ir, "t1ir", TD_IR, 101), "prep1/11"))
    (d / "acqu2s").write_text(jcamp({"TD": len(vd), "FnMODE": 1, "NUC1": "off"}, "prep1/11 F1"))
    (d / "vdlist").write_text("\n".join(f"{v:g}s" for v in vd) + "\n")
    (d / "pulseprogram").write_text(";t1ir\n;inversion recovery: d1 - 180 - vd - 90 - acquire\n1 ze\n2 d1\n  p2 ph1\n  vd\n  p1 ph2\n  go=2 ph31\n  wr #0 if #0 ivd lo to 1 times td1\nexit\n")
    with open(out / "weighing.csv", "w") as f:
        f.write("preparation,sample_mg,maleic_acid_mg\n")
        for p, a, b in preps:
            f.write(f"{p},{a:.3f},{b:.3f}\n")
    return {"truth": comp, "D1": D1, "T1_IS": T1_IS, "preps": preps}


if __name__ == "__main__":
    truth = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
    info = generate(sys.argv[1], int(sys.argv[2]), truth)
    print(json.dumps(info))
