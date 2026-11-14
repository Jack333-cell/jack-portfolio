"""EDXRF filter-analysis simulator (SDD + digital pulse processor, Rh tube).

Generates one analysis sequence: drift monitor, substrate blanks, thin-film
standards and sample filters, written as Amptek-style .mca files plus a run log
and a standards certificate.  All physics lives here; analysis code must not
import it.
"""
import os, csv, json, datetime
import numpy as np
from scipy.special import erfc

NCH = 4096
SI_KA, SI_KB = 1.7398, 1.8359
TAU_PPR = 0.30e-6      # unresolved pulse-pair time (s)
TAU_DEAD = 5.6e-6      # non-paralysable processing dead time (s)
THRESH = 0.90          # keV, low-level discriminator

def _k(a1, a2, b1, rb, b2=None, rb2=0.0):
    L = [(a1, 1.0), (a2, 0.507), (b1, rb)]
    if b2 is not None:
        L.append((b2, rb2))
    return L

LINES = {
    'P':  _k(2.0137, 2.0127, 2.1391, 0.050),
    'Cl': _k(2.6224, 2.6208, 2.8156, 0.105),
    'K':  _k(3.3138, 3.3111, 3.5896, 0.165),
    'Ca': _k(3.6917, 3.6881, 4.0127, 0.195),
    'Ti': _k(4.5109, 4.5049, 4.9318, 0.200),
    'V':  _k(4.9522, 4.9446, 5.4273, 0.201),
    'Cr': _k(5.4147, 5.4055, 5.9467, 0.202),
    'Mn': _k(5.8988, 5.8877, 6.4905, 0.204),
    'Fe': _k(6.4038, 6.3908, 7.0580, 0.206),
    'Co': _k(6.9303, 6.9153, 7.6494, 0.207),
    'Ni': _k(7.4782, 7.4609, 8.2647, 0.208),
    'Cu': _k(8.0478, 8.0278, 8.9053, 0.203),
    'Zn': _k(8.6389, 8.6158, 9.5720, 0.210),
    'Ga': _k(9.2517, 9.2248, 10.2642, 0.212, 10.3664, 0.004),
    'As': _k(10.5437, 10.5080, 11.7262, 0.225, 11.8643, 0.012),
    'Se': _k(11.2224, 11.1814, 12.4959, 0.230, 12.6520, 0.020),
    'Br': _k(11.9242, 11.8776, 13.2914, 0.235, 13.4695, 0.030),
    'Sr': _k(14.1650, 14.0979, 15.8357, 0.250, 16.0846, 0.045),
    'Cs': [(3.7950, 0.045), (4.2722, 0.11), (4.2865, 1.0), (4.6198, 0.57),
           (4.6494, 0.05), (4.7167, 0.08), (4.9358, 0.16), (5.2804, 0.085)],
    'Ba': [(3.9541, 0.045), (4.4513, 0.11), (4.4663, 1.0), (4.8275, 0.58),
           (4.8521, 0.05), (4.9262, 0.08), (5.1565, 0.17), (5.5311, 0.09)],
    'Pb': [(9.1845, 0.050), (10.4495, 0.112), (10.5515, 1.0), (11.3493, 0.012),
           (12.3067, 0.050), (12.6137, 0.48), (12.6226, 0.20), (12.7944, 0.08),
           (14.7644, 0.10), (15.0973, 0.012), (15.2163, 0.018)],
}
# counts / (s uA ng cm^-2), all lines of the element
SENS = {'P': .0015, 'Cl': .0045, 'K': .0085, 'Ca': .0125, 'Ti': .026, 'V': .031,
        'Cr': .036, 'Mn': .041, 'Fe': .046, 'Co': .051, 'Ni': .056, 'Cu': .060,
        'Zn': .064, 'Ga': .067, 'As': .073, 'Se': .075, 'Br': .077, 'Sr': .071,
        'Cs': .018, 'Ba': .021, 'Pb': .040}

# ---------------- detector response -----------------
def sigma_keV(E, extra2):
    s2 = 30.0**2 + 3.66 * 0.115 * E * 1000.0 + extra2
    return np.sqrt(s2) / 1000.0

def tail_frac(E):  return 0.018 + 0.045 * np.exp(-E / 2.2)
def tail_beta(E):  return 0.025 + 0.009 * E
def shelf_frac(E): return 0.0045 * (4.0 / E) ** 0.6
def esc_frac(E):   return np.where(E > 1.84, 0.055 * (E / 2.0) ** -2.1, 0.0)

def _gauss(x, E0, s):
    return np.exp(-0.5 * ((x - E0) / s) ** 2) / (np.sqrt(2 * np.pi) * s)

def line_shapes(x, E0, extra2):
    """Density (per keV) of a unit-area line at each E0 (array) on grid x."""
    E0 = np.atleast_1d(E0)[:, None]
    s = sigma_keV(E0, extra2)
    t, b, sh, fe = tail_frac(E0), tail_beta(E0), shelf_frac(E0), esc_frac(E0)
    d = x[None, :] - E0
    g = _gauss(x[None, :], E0, s)
    arg = d / b + s * s / (2 * b * b)
    arg = np.minimum(arg, 50.0)
    tl = 0.5 / b * np.exp(arg) * erfc((d / s + s / b) / np.sqrt(2))
    shelf = 0.5 * erfc(d / (np.sqrt(2) * s)) / E0 * (x[None, :] > 0)
    prim = (1 - t - sh) * g + t * tl + sh * shelf
    Ea, Eb = E0 - SI_KA, E0 - SI_KB
    esc = 0.88 * _gauss(x[None, :], Ea, sigma_keV(np.maximum(Ea, .1), extra2)) + \
          0.12 * _gauss(x[None, :], Eb, sigma_keV(np.maximum(Eb, .1), extra2))
    return (1 - fe) * prim + fe * esc

# ---------------- background -----------------
def continuum(x, kind):
    E = np.clip(x, 0.05, 34.99)
    win = np.exp(-(1.35 / E) ** 3)
    if kind == 'PTFE':
        c = 0.30 * E ** 1.30 * (1 - E / 35.0) ** 2.2 * win
        c += 0.55 * _gauss(x, 19.45, 0.20) + 0.12 * _gauss(x, 21.80, 0.24)
    else:  # polycarbonate (standards)
        c = 0.24 * E ** 1.25 * (1 - E / 35.0) ** 2.3 * win
        c += 0.62 * _gauss(x, 19.40, 0.21) + 0.14 * _gauss(x, 21.75, 0.25)
    c[x > 34.99] = 0.0
    return c   # cps per uA per keV

BG_LINES = {'PTFE': [(20.2161, 1.30), (20.0737, 0.66), (22.7236, 0.34), (2.6966, 0.40),
                     (6.4038, .26), (6.3908, .13), (7.0580, .054), (7.4782, .060),
                     (7.4609, .030), (8.2647, .012), (8.0478, .19), (8.0278, .096), (8.9053, .039)],
            'NUC':  [(20.2161, 1.45), (20.0737, 0.74), (22.7236, 0.38), (2.6966, 0.46),
                     (6.4038, .26), (6.3908, .13), (7.0580, .054), (7.4782, .060),
                     (7.4609, .030), (8.2647, .012), (8.0478, .19), (8.0278, .096), (8.9053, .039)]}

# ---------------- spectrum synthesis -----------------
def rate_spectrum(x, comp, sub, uA, drift, bgpoly, extra2):
    """Primary event rate per channel (cps) before pile-up."""
    g = x[1] - x[0]
    Es, As = [], []
    for el, ng in comp.items():
        if ng <= 0: continue
        L = LINES[el]; tot = sum(r for _, r in L)
        for E0, r in L:
            Es.append(E0); As.append(SENS[el] * ng * r / tot)
    for E0, a in BG_LINES[sub]:
        Es.append(E0); As.append(a * 0.01)  # cps/uA
    Es, As = np.array(Es), np.array(As)
    sh = line_shapes(x, Es, extra2)
    u = x / 20.0
    poly = bgpoly[0] + bgpoly[1] * u + bgpoly[2] * u * u
    lines_el = (As[:, None] * sh).sum(0)
    r = uA * drift * g * (lines_el + continuum(x, sub) * poly)
    r[x < THRESH] = 0.0
    return r

def pileup_spectrum(r, lam, d):
    """Compound-Poisson pile-up: each recorded event is 1+K photons, K ~ Poisson(lam).
    r is the photon rate per channel; each added photon shifts the summed event by
    d = offset/gain channels (Fourier shift).  Returns the normalised recorded
    spectrum."""
    n = len(r)
    s = r / r.sum()
    S = np.fft.rfft(s, 4 * n)
    ph = np.exp(-2j * np.pi * np.fft.rfftfreq(4 * n) * d)
    sh = np.fft.irfft(S * np.exp(lam * (S * ph - 1)), 4 * n)[:n]
    return np.maximum(sh, 0)

def simulate(rng, comp, sub, uA, drift, RT, bgpoly, cal):
    off, g = cal
    x = off + g * np.arange(NCH)
    R = 0.0
    for _ in range(4):
        r = rate_spectrum(x, comp, sub, uA, drift, bgpoly, 7.0 * R / 1000.0)
        R = r.sum()
    lam = R * TAU_PPR
    rec = R / (1 + lam)              # recorded-event rate
    LT = RT / (1 + rec * TAU_DEAD)
    mu = LT * rec * pileup_spectrum(r, lam, off / g)
    counts = rng.poisson(np.maximum(mu, 0))
    info = dict(R=R, LT=LT, RT=RT, extra2=7.0 * R / 1000.0)
    return counts, info

# ---------------- file writing -----------------
def write_mca(path, counts, desc, LT, RT, start, R, serial=27511):
    fast = int(R * RT / (1 + R * TAU_PPR))
    slow = int(counts.sum())
    with open(path, 'w', newline='\r\n') as f:
        f.write('<<PMCA SPECTRUM>>\nTAG - live_data\nDESCRIPTION - %s\nGAIN - 20\n'
                'THRESHOLD - 0\nLIVE_MODE - 0\nPRESET_TIME - %d\nLIVE_TIME - %.3f\n'
                'REAL_TIME - %.3f\nSTART_TIME - %s\nSERIAL_NUMBER - %d\n'
                % (desc, round(RT), LT, RT, start.strftime('%m/%d/%Y %H:%M:%S'), serial))
        f.write('<<CALIBRATION>>\nLABEL - keV\n0 -0.0200\n4095 40.9300\n<<DATA>>\n')
        f.write('\n'.join(str(int(c)) for c in counts))
        f.write('\n<<END>>\n<<DP5 CONFIGURATION>>\nRESC=Y;\nPURE=ON;\nPDMD=NORM;\n'
                'TPEA=4.800;\nTFLA=0.200;\nTHFA=18.50;\nTHSL=0.880;\nMCAC=4096;\n'
                'GAIN=20.000;\nPRET=OFF;\nPREL=OFF;\n<<DP5 CONFIGURATION END>>\n')
        f.write('<<DPP STATUS>>\nDevice Type: X-123SDD\nSerial Number: %d\n'
                'Fast Count: %d\nSlow Count: %d\nAccumulation Time: %.3f\n'
                'Real Time: %.3f\nDead Time: %.1f%%\nHV Volt: -112V\n'
                'Detector Temp: 221K\n<<DPP STATUS END>>\n'
                % (serial, fast, slow, RT, RT, 100 * (1 - LT / RT)))

STANDARDS = [
    ('STD-KCl', {'K': 9820, 'Cl': 8905}), ('STD-CaF2', {'Ca': 10210}),
    ('STD-Ti', {'Ti': 9640}), ('STD-V', {'V': 10480}), ('STD-Cr', {'Cr': 9930}),
    ('STD-Mn', {'Mn': 10320}), ('STD-Fe', {'Fe': 10110}), ('STD-Co', {'Co': 9710}),
    ('STD-Ni', {'Ni': 10390}), ('STD-Cu', {'Cu': 9830}), ('STD-Zn', {'Zn': 10560}),
    ('STD-GaP', {'Ga': 7215, 'P': 3205}), ('STD-GaAs', {'Ga': 8420, 'As': 9050}),
    ('STD-Se', {'Se': 10170}), ('STD-CsBr', {'Cs': 6055, 'Br': 3640}),
    ('STD-CsCl', {'Cs': 7310, 'Cl': 1950}), ('STD-SrF2', {'Sr': 7020}),
    ('STD-BaF2', {'Ba': 7790}), ('STD-Pb', {'Pb': 10290}),
]
QC_COMP = {'Ti': 410, 'Fe': 1520, 'Zn': 305, 'Pb': 395}
SAMPLE_ELEMENTS = ['K', 'Ca', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
                   'As', 'Se', 'Br', 'Sr', 'Ba', 'Pb']
GRADED = ['V', 'Co', 'As', 'Pb']

def random_filter(rng, kind, fixed=None):
    u = lambda a, b: float(rng.uniform(a, b))
    base = {
        'urban':   dict(K=(250, 450), Ca=(600, 1100), Ti=(50, 90), V=(7, 13), Cr=(4, 9),
                        Mn=(18, 35), Fe=(800, 1400), Co=(1.4, 2.6), Ni=(4, 8), Cu=(15, 35),
                        Zn=(90, 180), As=(3, 6), Se=(2, 4), Br=(10, 22), Sr=(4, 8),
                        Ba=(20, 40), Pb=(60, 130)),
        'dust':    dict(K=(700, 1100), Ca=(2000, 3200), Ti=(180, 280), V=(8, 14), Cr=(6, 12),
                        Mn=(45, 75), Fe=(2600, 3600), Co=(2.2, 3.8), Ni=(5, 9), Cu=(8, 16),
                        Zn=(30, 60), As=(2, 4), Se=(0.8, 2), Br=(5, 12), Sr=(14, 24),
                        Ba=(30, 55), Pb=(20, 45)),
        'smelter': dict(K=(300, 500), Ca=(500, 900), Ti=(30, 60), V=(3, 7), Cr=(5, 10),
                        Mn=(20, 40), Fe=(1000, 1500), Co=(0.9, 1.8), Ni=(4, 8), Cu=(60, 120),
                        Zn=(450, 800), As=(9, 16), Se=(4, 8), Br=(8, 15), Sr=(3, 6),
                        Ba=(15, 30), Pb=(300, 480)),
        'oil':     dict(K=(200, 350), Ca=(400, 700), Ti=(25, 45), V=(20, 35), Cr=(3, 6),
                        Mn=(10, 20), Fe=(450, 750), Co=(1.0, 2.0), Ni=(10, 18), Cu=(8, 16),
                        Zn=(40, 80), As=(1.5, 3), Se=(1, 2.5), Br=(22, 38), Sr=(5, 9),
                        Ba=(10, 20), Pb=(25, 50)),
    }[kind]
    comp = {el: round(u(*r), 3) for el, r in base.items()}
    if fixed:
        comp.update(fixed)
    return comp

def build_sequence(outdir, seed, filters, run_date=(2026, 10, 14, 8, 30)):
    """filters: list of (filter_id, kind, fixed_overrides)."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(outdir, 'spectra'), exist_ok=True)
    plan = [('QC-MON', 'qc', 'PTFE', 200, 150)]
    plan.append(('BLK-PC', 'blank', 'NUC', 20, 900))
    for sid, _ in STANDARDS:
        plan.append((sid, 'standard', 'NUC', 20, 450))
    plan += [('BLK-PTFE-1', 'blank', 'PTFE', 200, 900), ('BLK-PTFE-2', 'blank', 'PTFE', 200, 900)]
    plan.append(('QC-MON', 'qc', 'PTFE', 200, 150))
    for fid, _, _ in filters:
        plan.append((fid, 'sample', 'PTFE', 200, 300))
    plan.append(('QC-MON', 'qc', 'PTFE', 200, 150))
    total = sum(p[4] + 75 for p in plan)
    d_lin = float(rng.uniform(-0.040, -0.020))
    t0 = datetime.datetime(*run_date)
    comps = {fid: random_filter(rng, kind, fx) for fid, kind, fx in filters}
    stdmap = dict(STANDARDS)
    t = 0.0; rows = []; truth_info = []
    for pos, (sid, typ, sub, uA, RT) in enumerate(plan, 1):
        if typ == 'qc':
            comp = QC_COMP; mass = 2.6
        elif typ == 'blank':
            comp = {}; mass = 0.0
        elif typ == 'standard':
            comp = stdmap[sid]; mass = sum(comp.values()) / 1000.0
        else:
            comp = comps[sid]; mass = float(rng.uniform(40, 140))
        drift = (1 + d_lin * (t + RT / 2) / total) * (1 + rng.normal(0, 0.0004))
        bgpoly = [1.0 + 0.0022 * mass + rng.normal(0, 0.01),
                  rng.normal(0, 0.03) + 0.0004 * mass, rng.normal(0, 0.02)]
        cal = (-0.020 + rng.normal(0, 0.006), 0.010 * (1 + rng.normal(0, 0.0012)))
        counts, info = simulate(rng, comp, sub, uA, drift, RT, bgpoly, cal)
        start = t0 + datetime.timedelta(seconds=int(t))
        fname = 'S%02d_%s.mca' % (pos, sid.replace('-', '_'))
        write_mca(os.path.join(outdir, 'spectra', fname), counts, sid, info['LT'], RT, start, info['R'])
        rows.append(dict(position=pos, file='spectra/' + fname, sample_id=sid, type=typ,
                         substrate={'NUC': 'polycarbonate', 'PTFE': 'PTFE'}[sub],
                         tube_kV=35, tube_uA=uA, atmosphere='vacuum'))
        truth_info.append(dict(pos=pos, sid=sid, drift=drift, R=info['R'], LT=info['LT'],
                               cal=cal, bgpoly=bgpoly))
        t += RT + 75 + rng.uniform(-5, 5)
    with open(os.path.join(outdir, 'run_log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, 'standards_certificate.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['standard_id', 'element', 'areal_density_ng_per_cm2'])
        for sid, comp in STANDARDS:
            for el, v in comp.items():
                w.writerow([sid, el, '%.0f' % v])
    truth = {fid: {el: (round(comps[fid][el], 3) if comps[fid].get(el, 0) > 0 else 0.0)
                   for el in GRADED} for fid, _, _ in filters}
    return truth, dict(d_lin=d_lin, comps=comps, spectra=truth_info)
