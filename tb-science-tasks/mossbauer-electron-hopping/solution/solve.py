"""Reference solution: thermally activated Fe2+/Fe3+ electron hopping from a
variable-temperature series of raw 57Fe Mossbauer spectra of a thick absorber.

1. Window rates -> 14.4 keV rate S0, unattenuated background B, sample nonresonant
   transmission T_s.
2. Spectra folded about the mirror point found from the alpha-Fe foil.
3. Foil: polarisation-resolved transmission integral (B perpendicular to k: dm = 0
   lines absorb only the parallel polarisation, dm = +-1 lines the perpendicular
   one) with the known foil thickness -> velocity calibration and source eta.
4. Sample: one global transmission-integral model of all five temperatures.
   - static Fe2+ doublet;
   - hopping pool: two-state (Anderson/Blume) jump line shapes between an Fe2+ and
     an Fe3+ state with populations p2, p3; V_zz changes sign between the states,
     so the +-3/2 transition jumps between d2+Q2/2 and d3-Q3/2 (crossed pairing);
   - total relaxation rate k(T) = nu0 exp(-Ea / kB T), k23 = k p3, k32 = k p2;
   - a common centre shift per temperature (second-order Doppler), zero at 295 K;
   - recoil-free fraction f(T) from the Debye model with theta = 400 K (stated).
5. Report Fe3+/sum Fe = x_pool p3, x_pool, p3, Ea, k(295 K), mg Fe/cm^2.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

DATA = Path("/root/data")
OUT = Path("/root/results")

NA, M_FE = 6.02214076e23, 55.845
A57, SIGMA0, G0 = 0.02119, 2.56e-18, 0.097
MU_FE, RHO_FE, FOIL_CM, F_FOIL = 67.0, 7.874, 25.0e-4, 0.80
GS = 0.120
E_R, K_B = 1.956e-3, 8.617333e-5
THETA_F = 400.0
OMEGA_PER_MMS = 14412.5 * (1e-3 / 299792458.0) / 6.582119569e-16
FOIL_POS = np.array([-5.312, -3.076, -0.840, 0.840, 3.076, 5.312])
FOIL_W = np.array([3, 4, 1, 1, 4, 3]) / 16.0
FOIL_POL = np.array(["y", "x", "y", "y", "x", "y"])
TEMPS = (80, 200, 230, 260, 295)

# ---------- 1. window rates ----------
wr = pd.read_csv(DATA / "window_rates.csv").set_index("configuration")
rate = (wr["counts"] / wr["live_time_s"]).to_dict()
T_FOIL = np.exp(-MU_FE * RHO_FE * FOIL_CM)
S0 = (rate["open"] - rate["foil"]) / (1 - T_FOIL)
B = rate["open"] - S0
T_S = (rate["sample"] - B) / S0
FRAC_F = S0 * T_FOIL / (S0 * T_FOIL + B)
FRAC_S = S0 * T_S / (S0 * T_S + B)

# ---------- 2. folding ----------
raw = pd.read_csv(DATA / "spectra_raw.csv").sort_values("channel")
N = len(raw)
k = np.arange(N)
foil_raw = raw.foil_295K.to_numpy(float)


def hp(y):
    ext = np.concatenate([y[-150:], y, y[:150]])
    return y / median_filter(ext, 151)[150:-150] - 1


hf = hp(foil_raw)
best = None
for two_p in range(N):
    kp = (two_p - k) % N
    m = kp != k
    sc = np.mean((hf[m] - hf[kp[m]]) ** 2)
    if best is None or sc < best[0]:
        best = (sc, two_p)
TWO_P = best[1]
p_ = TWO_P / 2.0
inc = ((k - (p_ - 512)) % N) < 512
if not inc[256]:
    inc = ~inc
kp = (TWO_P - k) % N
sel = np.where(inc & (kp != k))[0]
sel = sel[np.argsort((sel - (p_ - 512)) % N)]


def fold(col):
    y = raw[col].to_numpy(float)
    return y[sel] + y[kp[sel]]


foil = fold("foil_295K")
samps = {T: fold(f"sample_{T}K") for T in TEMPS}
J = np.arange(len(sel), dtype=float)
JC = J.mean()
BASE = ((J - JC) / JC) ** 2

# ---------- transmission integral machinery ----------
DU = 0.004
UG = np.arange(-20.0, 20.0, DU)
_LK = np.exp(-np.pi * GS * np.abs(np.fft.rfftfreq(2 * UG.size, DU)))


def conv_source(trans, u):
    d = trans - 1.0
    c = np.fft.irfft(np.fft.rfft(d, 2 * UG.size) * _LK, 2 * UG.size)[: UG.size]
    return 1.0 + np.interp(u, UG, c)


def lor(e0, gam):
    hw = gam / 2
    return (hw / np.pi) / ((UG - e0) ** 2 + hw ** 2)


def two_state(ea, eb, ga, gb, pa, pb, kmm):
    kab, kba = kmm * pb, kmm * pa
    m11 = ga / 2 + 1j * (ea - UG) + kab
    m22 = gb / 2 + 1j * (eb - UG) + kba
    det = m11 * m22 - kba * kab
    return np.real((m22 * pa + kba * pb + kab * pa + m11 * pb) / det) / np.pi


# ---------- 3. foil ----------
T_FOIL_RES = F_FOIL * RHO_FE * FOIL_CM / M_FE * NA * A57 * SIGMA0
PI_G0_2 = np.pi * G0 / 2


def foil_trans():
    out = 0
    for m in ("x", "y"):
        tau = sum(2 * T_FOIL_RES * w * PI_G0_2 * lor(p, G0)
                  for p, w in zip(FOIL_POS[FOIL_POL == m], FOIL_W[FOIL_POL == m]))
        out = out + 0.5 * np.exp(-tau)
    return out


FT = foil_trans()


def foil_model(th):
    nb, q, ef, a, b = th
    return nb * (1 + q * BASE) * (1 - ef * (1 - conv_source(FT, a + b * J)))


fit_f = None
for vg in (6.0, 7.0, 8.0, 10.0):
    r = least_squares(lambda th: (foil_model(th) - foil) / np.sqrt(foil),
                      [np.percentile(foil, 95), 0, 0.3, -vg, 2 * vg / len(J)],
                      x_scale=[1e5, 1e-3, 0.1, 0.1, 1e-3])
    if fit_f is None or r.cost < fit_f.cost:
        fit_f = r
_, _, ETA_F, A_CAL, B_CAL = fit_f.x
ETA = ETA_F / FRAC_F
ETA_S = ETA * FRAC_S
U = A_CAL + B_CAL * J


# ---------- 4. global sample model ----------
def debye_f(T, th):
    x = np.linspace(1e-9, th / T, 4001)
    return np.exp(-(6 * E_R / (K_B * th)) * (0.25 + (T / th) ** 2 * np.trapz(x / np.expm1(x), x)))


FT_T = {T: debye_f(T, THETA_F) for T in TEMPS}
NAMES = (["nS", "nP", "p3", "lnnu0", "ea", "dS", "qS", "gS", "d2", "q2", "g2", "d3", "q3", "g3"]
         + [f"sh{T}" for T in TEMPS[:-1]] + [f"nb{T}" for T in TEMPS] + [f"q{T}" for T in TEMPS])
IX = {n: i for i, n in enumerate(NAMES)}


def tau_sample(th, T):
    P = lambda n: th[IX[n]]
    sh = 0.0 if T == 295 else P(f"sh{T}")
    scale = FT_T[T] * PI_G0_2          # n in units of resonant thickness (atoms * a * sigma0)
    tau = 0.5 * P("nS") * scale * (lor(P("dS") + sh - P("qS") / 2, P("gS")) + lor(P("dS") + sh + P("qS") / 2, P("gS")))
    kmm = np.exp(P("lnnu0") - P("ea") / (K_B * T)) / OMEGA_PER_MMS
    p3 = P("p3")
    for sa, sb in ((1, -1), (-1, 1)):
        tau = tau + 0.5 * P("nP") * scale * two_state(P("d2") + sh + sa * P("q2") / 2, P("d3") + sh + sb * P("q3") / 2,
                                                      P("g2"), P("g3"), 1 - p3, p3, kmm)
    return tau


def resid(th):
    out = []
    for T in TEMPS:
        y = samps[T]
        rt = conv_source(np.exp(-tau_sample(th, T)), U)
        m = th[IX[f"nb{T}"]] * (1 + th[IX[f"q{T}"]] * BASE) * (1 - ETA_S * (1 - rt))
        out.append((m - y) / np.sqrt(y))
    return np.concatenate(out)


lo = dict(nS=0.01, nP=0.01, p3=0.02, lnnu0=np.log(1e6), ea=0.005, dS=0.6, qS=1.0, gS=G0, d2=0.6, q2=0.3, g2=G0,
          d3=-0.3, q3=0.1, g3=G0)
hi = dict(nS=50, nP=50, p3=0.98, lnnu0=np.log(1e16), ea=1.0, dS=1.6, qS=3.6, gS=1.5, d2=1.6, q2=3.6, g2=1.5,
          d3=0.9, q3=2.0, g3=1.5)
LO = [lo.get(n, -0.3 if n.startswith("sh") else (0 if n.startswith("nb") else -0.05)) for n in NAMES]
HI = [hi.get(n, 0.3 if n.startswith("sh") else (1e9 if n.startswith("nb") else 0.05)) for n in NAMES]


def start(nS, nP, p3, nu0, ea, d2, q2, d3, q3):
    th = dict(nS=nS, nP=nP, p3=p3, lnnu0=np.log(nu0), ea=ea, dS=1.1, qS=2.7, gS=0.3, d2=d2, q2=q2, g2=0.3,
              d3=d3, q3=q3, g3=0.3)
    v = []
    for n in NAMES:
        if n in th:
            v.append(th[n])
        elif n.startswith("sh"):
            v.append(0.0)
        elif n.startswith("nb"):
            v.append(np.percentile(samps[int(n[2:])], 97))
        else:
            v.append(0.0)
    return np.array(v)


XS = np.array([0.1 if n in ("nS", "nP") else 1e4 if n.startswith("nb") else 1e-3 if n.startswith("q") and n[1:] in ("80", "200", "230", "260", "295")
               else 0.01 for n in NAMES])
fit = None
for s in (start(2, 3, 0.6, 1e12, 0.2, 1.05, 1.9, 0.4, 0.9), start(3, 2, 0.5, 1e11, 0.15, 1.1, 2.2, 0.45, 0.8),
          start(2, 3, 0.7, 1e13, 0.25, 1.0, 1.7, 0.35, 1.0)):
    r = least_squares(resid, s, bounds=(LO, HI), x_scale=XS, max_nfev=3000)
    if fit is None or r.cost < fit.cost:
        fit = r
th = fit.x
P = lambda n: th[IX[n]]
to_atoms = 1.0 / (A57 * SIGMA0)
nS, nP = P("nS") * to_atoms, P("nP") * to_atoms
x_pool = nP / (nS + nP)
res = dict(
    fe3_fraction=round(float(x_pool * P("p3")), 5),
    hopping_fraction=round(float(x_pool), 5),
    pool_fe3_fraction=round(float(P("p3")), 5),
    activation_energy_eV=round(float(P("ea")), 5),
    hop_rate_295K_per_s=float(f"{np.exp(P('lnnu0') - P('ea') / (K_B * 295.0)):.5g}"),
    fe_areal_density_mg_cm2=round(float((nS + nP) * M_FE / NA * 1e3), 4),
)
dof = sum(len(samps[T]) for T in TEMPS) - len(th)
print(f"fold 2p={TWO_P}  eta={ETA:.4f} eta_s={ETA_S:.4f}  foil chi2/dof={2*fit_f.cost/(len(J)-5):.3f}  "
      f"sample chi2/dof={2*fit.cost/dof:.3f}")
print({n: round(float(P(n)), 4) for n in NAMES[:14]})
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "hopping_results.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
