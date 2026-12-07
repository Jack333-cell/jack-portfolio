"""Generate one CW-EPR measurement set (Bruker BES3T .DSC/.DTA pairs).

Usage: python3 generate_data.py OUTDIR SEED CU_I CU_II TEMPO [TRUTH_JSON]
Concentrations in uM (CU_II = 0 means environment II absent).
Not run by the verifier at test time; tests/heldout/build.py imports it at
verifier-image build to produce the graded lots.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eprmodel as E  # noqa: E402

XMIN_G, NPTS, STEP_G = 2500.0, 4096, 0.2685  # G
FIELD_NOM = (XMIN_G + STEP_G * np.arange(NPTS)) / 10.0  # mT
CU_ISO = [(E.CU63_AB, 1.0), (1 - E.CU63_AB, E.CU65_RATIO)]
STD_UM = 998.0
FINE_CU = np.arange(238.0, 374.0, 0.01)       # evaluation grids (mT)
FINE_NARROW = np.arange(320.0, 352.0, 0.002)
TEMP_K = 80.0
NOISE = 0.115


def species(rng):
    j = lambda x, r: x * (1 + r * rng.standard_normal())  # noqa: E731
    cuI = dict(g=(2.0585, 2.0585, j(2.2710, 0.0004)), A=(45.0, 45.0, j(515.0, 0.004)), I=1.5,
               isotopes=CU_ISO, sres=0.55, sg=(0.0040, 0.0040, 0.0100), sA=(8.0, 8.0, 18.0))
    cuII = dict(g=(2.0480, 2.0480, j(2.2335, 0.0004)), A=(55.0, 55.0, j(560.0, 0.004)), I=1.5,
                isotopes=CU_ISO, sres=0.62, sg=(0.0050, 0.0050, 0.0120), sA=(10.0, 10.0, 22.0))
    std = dict(g=(2.0820, 2.0820, 2.3920), A=(30.0, 30.0, 410.0), I=1.5,
               isotopes=CU_ISO, sres=0.70, sg=(0.0060, 0.0060, 0.0140), sA=(10.0, 10.0, 25.0))
    tempo = dict(g=(2.0094, 2.0062, 2.0022), A=(17.5, 16.0, 94.5), I=1.0,
                 isotopes=[(1.0, 1.0)], sres=0.27)
    eprime = dict(g=(2.0006, 2.0006, 2.0006), A=(0, 0, 0), I=0.0, isotopes=[(1.0, 1.0)], sres=0.055)
    ph = dict(cuI=j(38.0, 0.08), cuII=j(55.0, 0.08), std=j(45.0, 0.08), tempo=j(3.1, 0.08), ep=0.008)
    return cuI, cuII, std, tempo, eprime, ph


def write_bes3t(path, y, meta):
    y.astype(">f8").tofile(path + ".DTA")
    P = meta["P_mW"] * 1e-3
    att = 10 * np.log10(200.0 / meta["P_mW"])
    lines = [
        "#DESC\t1.2 * DESCRIPTOR INFORMATION ***********************",
        "DSRC\tEXP", "BSEQ\tBIG", "IKKF\tREAL", "XTYP\tIDX", "YTYP\tNODATA", "ZTYP\tNODATA",
        "IRFMT\tD", f"XPTS\t{NPTS}", f"XMIN\t{XMIN_G:.6f}", f"XWID\t{STEP_G * (NPTS - 1):.6f}",
        f"TITL\t'{meta['title']}'", "IRNAM\t'Intensity'", "XNAM\t'Field'", "IRUNI\t''", "XUNI\t'G'",
        "#SPL\t1.2 * STANDARD PARAMETER LAYER",
        "OPER\txuser", f"DATE\t{meta['date']}", f"TIME\t{meta['time']}", "CMNT\t''", "SAMP\t''", "SFOR\t''",
        "STAG\tC", "EXPT\tCW", "OXS1\tIADC", "AXS1\tB0VL", "AXS2\tNONE", "AXS3\t",
        f"A1CT\t{(XMIN_G + STEP_G * (NPTS - 1) / 2) / 1e4:.6f}", f"A1SW\t{STEP_G * (NPTS - 1) / 1e4:.6f}",
        f"MWFQ\t{meta['nu_mhz'] * 1e6:.6e}", f"MWPW\t{P:.6e}", f"AVGS\t{meta['avgs']}",
        "RESO\ter4122shqe", f"SPTP\t{meta['sptp']:.5f}", f"RCAG\t{meta['rcag']:.2f}", "RCHM\t1",
        f"B0MA\t{meta['bm_mT'] * 1e-3:.6e}", "B0MF\t1.000000e+05", "RCPH\t0.0", "RCOF\t0.0",
        f"A1RS\t{NPTS}", f"RCTC\t{meta['sptp'] / 4:.5f}",
        "#DSL\t1.0 * DEVICE SPECIFIC LAYER",
        ".DVC\tacqStart, 1.0", "",
        ".DVC\tfieldCtrl, 1.0", f"CenterField\t{(XMIN_G + STEP_G * (NPTS - 1) / 2):.2f} G",
        f"SweepWidth\t{STEP_G * (NPTS - 1):.2f} G", "",
        ".DVC\tmwBridge, 1.0", f"MWFreq\t{meta['nu_mhz'] / 1e3:.6f} GHz", f"Power\t{meta['P_mW']:.5f} mW",
        f"PowerAtten\t{att:.2f} dB", "",
        ".DVC\trecorder, 1.0", f"NbScansAcc\t{meta['avgs']}", f"NbScansDone\t{meta['avgs']}",
        "ReplaceMode\tOff", "",
        ".DVC\tsignalChannel, 1.0", f"ConvTime\t{meta['sptp'] * 1e3:.2f} ms", "Harmonic\t1",
        "ModFreq\t100.00 kHz", f"ModAmp\t{meta['bm_mT'] * 10:.3f} G", f"Gain\t{meta['rcag']:.2f} dB",
        f"TimeConst\t{meta['sptp'] * 1e3 / 4:.2f} ms", "",
        ".DVC\ttempCtrl, 1.0", f"Temperature\t{TEMP_K:.2f} K", "",
        "*", "************************************************************",
    ]
    with open(path + ".DSC", "w") as f:
        f.write("\n".join(lines) + "\n")


def acquisition(proto_seed, extreme=False):
    """Acquisition schedule.  proto_seed None -> the shipped protocol settings;
    otherwise bridge reference power, receiver gains, scan counts and
    conversion times are redrawn (same files, same nominal attenuations,
    same total acquisition time per file).  extreme=True takes the ends of
    those ranges (reference power 150 or 240 mW, gain shifts of +-6 dB, the
    shortest or longest conversion time)."""
    files = [("std_cu", 25, 50.0, 4, 0.04096), ("std_cu_30dB", 30, 54.0, 1, 0.04096),
             ("std_cu_20dB", 20, 48.0, 1, 0.04096), ("std_cu_10dB", 10, 42.0, 1, 0.04096),
             ("blank", 20, 60.0, 4, 0.04096), ("sample", 20, 60.0, 8, 0.08192)]
    files += [(f"sample_{dB:02d}dB", dB, rc, 2, 0.04096)
              for dB, rc in ((35, 66.0), (30, 63.0), (25, 60.0), (15, 57.0), (10, 54.0), (5, 51.0))]
    if proto_seed is None:
        return 200.0, {f: (dB, rc, av, tc) for f, dB, rc, av, tc in files}
    r = np.random.default_rng(proto_seed)
    pmax = float(r.choice([150.0, 240.0])) if extreme else float(r.uniform(150.0, 240.0))
    out = {}
    for f, dB, rc, av, tc in files:
        shift = int(r.choice([-6, 6])) if extreme else int(r.integers(-6, 7))
        rc2 = float(np.clip(rc + shift, 30.0, 72.0))
        # same total acquisition time per file, split differently into scans x conversion time
        total = av * tc
        opts = [t for t in (0.02048, 0.04096, 0.08192, 0.16384) if 1 <= round(total / t) <= 32]
        tc2 = float(r.choice([opts[0], opts[-1]])) if extreme else float(r.choice(opts))
        av2 = int(round(total / tc2))
        out[f] = (dB, rc2, av2, tc2)
    return pmax, out


def make_lot(outdir, seed, cu_I, cu_II, tempo_uM, proto_seed=None, extreme=False,
             noise=1.0, background=1.0, saturation=1.0):
    """noise: factor on the detector noise; background: factor on the E' line,
    cavity signal and baseline; saturation: factor on P1/2 of the sample
    species (< 1 saturates them more).  The defaults give the shipped protocol
    and leave the random sequence unchanged."""
    rng = np.random.default_rng(seed)
    pmax, acq = acquisition(proto_seed, extreme)
    os.makedirs(outdir, exist_ok=True)
    cuI, cuII, std, tempo, ep, ph = species(rng)
    for k in ("cuI", "cuII", "tempo"):
        ph[k] *= saturation
    KCAL = 2.2e-2                       # instrument constant (ADC per uM at unit settings)
    cav_amp = 1.15e4 * background       # cavity background (uM-equivalent units)
    E_tube = {"std": rng.uniform(0.6, 1.6), "blank": rng.uniform(0.6, 1.6), "sample": rng.uniform(0.6, 1.6)}
    ep_scale = 2.6 * background
    off_std, off_smp = rng.normal(0, 0.08, 2)       # Hall-probe offsets (mT), per session
    nu0 = 9401.2 + rng.normal(0, 0.6)
    cav = dict(g=(2.015,) * 3, A=(0, 0, 0), I=0.0, isotopes=[(1.0, 1.0)], sres=27.0)

    def spectrum(tag, comps, P_mW, bm, rcag, avgs, sptp, tube, off, title, t):
        nu = nu0 + rng.normal(0, 0.25)
        B = FIELD_NOM
        sig = np.zeros(NPTS)
        for spd, conc, phs in comps:
            if conc <= 0:
                continue
            Fg = FINE_NARROW if spd["I"] == 1.0 else FINE_CU
            a = E.absorption(Fg, nu, spd, ngrid=800 if spd["I"] == 1.5 else 1200, offset=off)
            sig += conc * E.sat(P_mW, phs) * np.interp(B, Fg, E.modulate(Fg, a, bm), left=0, right=0)
        a = E.absorption(FINE_NARROW, nu, ep, ngrid=8, offset=off)
        sig += ep_scale * E_tube[tube] * E.sat(P_mW, ph["ep"]) * np.interp(B, FINE_NARROW, E.modulate(FINE_NARROW, a, bm))
        Bc = E.MT_PER_MHZ * nu / cav["g"][0] + off
        sc = cav["sres"]
        dcav = -(B - Bc) / sc ** 2 * np.exp(-0.5 * ((B - Bc) / sc) ** 2) / (sc * np.sqrt(2 * np.pi))
        sig += cav_amp * np.sqrt(P_mW) * (bm / 2) * dcav
        gain = 10 ** (rcag / 20.0)
        scale = KCAL * gain * avgs * (sptp / 0.04096)
        x = (B - B.mean()) / (B.max() - B.mean())
        base = background * KCAL * gain * avgs * (rng.normal(0, 0.6) + rng.normal(0, 0.4) * x + rng.normal(0, 0.25) * x ** 2
                                     + rng.normal(0, 0.2) * x ** 3)
        noise_v = rng.standard_normal(NPTS) * noise * NOISE * KCAL * gain * np.sqrt(avgs * sptp / 0.04096)
        y = scale * sig + base + noise_v
        meta = dict(title=title, date="11/02/26", time=t, nu_mhz=nu, P_mW=P_mW, avgs=avgs,
                    sptp=sptp, rcag=rcag, bm_mT=bm)
        write_bes3t(os.path.join(outdir, tag), y, meta)

    std_comps = [(std, STD_UM, ph["std"])]
    smp_comps = [(cuI, cu_I, ph["cuI"]), (cuII, cu_II, ph["cuII"]), (tempo, tempo_uM, ph["tempo"])]
    titles = {"std_cu": ("Cu(OTf)2 standard", "10:12:41"), "blank": ("solvent blank", "13:02:17"),
              "sample": ("reaction aliquot", "13:41:55")}
    for f, (dB, rc, av, tc) in acq.items():
        P = pmax * 10 ** (-dB / 10.0)
        if f.startswith("std_cu"):
            comps, bm, tube, off = std_comps, 1.0, "std", off_std
        elif f == "blank":
            comps, bm, tube, off = [], 0.6, "blank", off_smp
        else:
            comps, bm, tube, off = smp_comps, 0.6, "sample", off_smp
        if f in titles:
            title, t = titles[f]
        else:
            base = "Cu(OTf)2 standard" if f.startswith("std_cu") else "reaction aliquot"
            title, t = f"{base} {dB} dB", ("10:30:00" if f.startswith("std_cu") else "14:20:00")
        spectrum(f, comps, P, bm, rc, av, tc, tube, off, title, t)
    return dict(cu_I_uM=cu_I, cu_II_uM=cu_II, tempo_uM=tempo_uM)


if __name__ == "__main__":
    out, seed = sys.argv[1], int(sys.argv[2])
    tr = make_lot(out, seed, float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
    if len(sys.argv) > 6:
        with open(sys.argv[6], "w") as f:
            json.dump(tr, f, indent=2)
