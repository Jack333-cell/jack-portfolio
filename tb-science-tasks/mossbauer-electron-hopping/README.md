# mossbauer-electron-hopping

## Difficulty

Thermally activated Fe²⁺⇌Fe³⁺ electron hopping (in ilvaite, mixed-valence silicates, glasses and battery cathodes) is measured by variable-temperature ⁵⁷Fe Mössbauer spectroscopy. Valence fluctuations on the nanosecond timescale relax and finally collapse the quadrupole doublets. Mineral physicists and solid-state chemists use it to obtain valence populations and hopping kinetics. The agent receives raw, unfolded scaler output (an α-Fe calibration foil and the sample at 80, 200, 230, 260 and 295 K) plus four off-resonance window rates. The instruction states experimental facts only. It does not give the line-shape theory, does not say how the two valence states' lines are connected, and never says the absorber is thick. Every one of the following must be right:

1. **Relaxation line shape.** Between 200 and 295 K the hopping rate passes through the hyperfine frequencies (0.25–10.5 mm/s equivalent). Only a stochastic two-state (Anderson/Blume) line shape, with detailed-balance rates $k_{2\to3} = k p_3$ and $k_{3\to2} = k p_2$, describes the spectra.
2. **Line pairing.** The instruction only says the EFG axes coincide in both states. In the data, $V_{zz}$ changes sign, so the ±3/2 line of Fe²⁺ exchanges with the low-velocity line of Fe³⁺. Default parallel pairing cannot reproduce the 295 K near-singlet (χ²/dof = 70) and gives nonsense kinetics.
3. **Thick absorber.** The total resonant thickness is about 5. The transmission integral is needed, with relaxation line shapes normalised to the natural-width cross-section.
4. **Calibration chain.**
   - Folding at an unrecorded drive phase.
   - A magnetised foil whose Δm=0 and Δm=±1 lines absorb orthogonal polarisations: thick-foil transmission is ½(e^{−τ∥}+e^{−τ⊥}).
   - Separating the 14.4 keV rate from an unattenuated background, which differs between foil and sample.
5. **Second-order Doppler shift.** It moves all lines by up to 0.12 mm/s between temperatures. Ignoring it pushes the pool Fe³⁺ fraction out of tolerance.
6. **Arrhenius link.** Ea and $k_{295}$ come from a global fit across temperatures, with $f(T)$ from the stated Debye temperature.

The data are **synthetic**, with known parameters. The generator below computes optical depths from the exact two-state resolvent with area-conserving normalisation. It then applies direct-quadrature source convolution, polarisation-resolved foil transmission, finite channel width, a source shift (+0.110 mm/s), an antisymmetric solid-angle baseline and Poisson noise (seed 20261020). The sample's nonresonant transmission (0.135) is consistent with 12 mg Fe/cm² plus a silicate matrix.

| true parameter | value |
|---|---|
| Fe³⁺/ΣFe (time-averaged) | 0.400 |
| hopping-site fraction | 0.600 |
| Fe³⁺ fraction of hopping sites $p_3$ | 2/3 |
| activation energy | 0.200 eV (prefactor 2.0 × 10¹² s⁻¹) |
| $k(295\,\mathrm{K}) = k_{2\to3}+k_{3\to2}$ | 7.660 × 10⁸ s⁻¹ |
| Fe areal density | 12.0 mg/cm² |
| static Fe²⁺: δ, $\Delta E_Q$, Γ (295 K) | 1.100, 2.700, 0.260 mm/s |
| hopping Fe²⁺ state ($V_{zz}>0$) | 1.050, 1.900, 0.280 mm/s |
| hopping Fe³⁺ state ($V_{zz}<0$) | 0.420, 0.900, 0.300 mm/s |
| θ_D (f, stated) / θ_M (SOD, not stated) | 400 K / 450 K |

<details><summary>Data generator (authoring source, not shipped to the agent)</summary>

```python
"""Synthetic raw 57Fe Mossbauer data: thick mixed-valence absorber with thermally
activated Fe2+/Fe3+ electron hopping, plus a magnetised alpha-Fe calibration foil.

Ground truth is fixed by construction (TRUTH below). Run:
    python3 generate_data.py <out_dir> [seed]

Physics
-------
* Transmission integral with area-conserving absorber lines:
      I(v) = B + S0*T_nr*[(1 - eta) + eta * (L_s * T_abs)(v)]
  B = window background (not attenuated), S0 = open-beam 14.4 keV rate, T_nr =
  nonresonant transmission of the absorber, eta = resonant fraction of the source
  line, L_s = unit-area source Lorentzian (FWHM GS).
* Optical depth tau(E) = sum_l t_l * pi*(G0/2) * S_l(E), S_l = unit-area line shape,
  t_l = f * n_l * a * sigma0 (n_l = atoms/cm^2 contributing to line l).
* Foil (B perpendicular to k): dm = 0 lines absorb only the polarisation parallel to
  B, dm = +-1 lines only the perpendicular one; T = (exp(-tau_par) + exp(-tau_perp))/2.
* Sample (fine random powder, isotropic): T = exp(-tau).
* Hopping pool: each nucleus jumps between an Fe2+ state (population p2) and an
  Fe3+ state (p3 = 1 - p2), total relaxation rate k = k23 + k32 = nu0 exp(-Ea/kT),
  k23 = k p3, k32 = k p2 (detailed balance). The EFG principal axes coincide in the
  two states and V_zz changes sign, so the +-3/2 transition jumps between
  delta2 + Q2/2 and delta3 - Q3/2, and the +-1/2 transition between delta2 - Q2/2
  and delta3 + Q3/2. Each transition (weight 1/2 in the powder) has the two-state
  (Anderson / Blume) line shape
      S(E) = (1/pi) Re[ 1^T M^-1 p ],  M = diag(g_j + i(E_j - E)) + K,
      K = [[k23, -k32], [-k23, k32]]  (rates in mm/s units, g_j = HWHM).
* All centre shifts at temperature T include the same second-order Doppler shift
  (Debye, Mossbauer temperature THETA_M); every iron has recoil-free fraction
  f(T) from the Debye model with THETA_F.
"""
import json
import sys
from pathlib import Path

import numpy as np

NA = 6.02214076e23
M_FE = 55.845
A57 = 0.02119
SIGMA0 = 2.56e-18
G0 = 0.097
MU_FE = 67.0
FOIL_UM, RHO_FE, F_FOIL = 25.0, 7.874, 0.80
FOIL_POS = np.array([-5.312, -3.076, -0.840, 0.840, 3.076, 5.312])
FOIL_W = np.array([3, 4, 1, 1, 4, 3]) / 16.0
FOIL_POL = np.array(["y", "x", "y", "y", "x", "y"])
E_R, K_B = 1.956e-3, 8.617333e-5
OMEGA_PER_MMS = 14412.5 * (1e-3 / 299792458.0) / 6.582119569e-16   # s^-1 per (mm/s)
K_OVER_MC = 1.380649e-23 / (56.935 * 1.66053907e-27 * 299792458.0) * 1e3   # mm/s per K
TEMPS = (80.0, 200.0, 230.0, 260.0, 295.0)

TRUTH = dict(
    fe_areal_density_mg_cm2=12.0,
    static_fe2=dict(frac=0.40, delta=1.100, deq=2.700, gamma=0.260),
    pool=dict(frac=0.60, p3=2.0 / 3.0,
              fe2=dict(delta=1.050, deq=1.900, gamma=0.280),     # V_zz > 0
              fe3=dict(delta=0.420, deq=0.900, gamma=0.300)),    # V_zz < 0
    nu0_per_s=2.0e12, ea_eV=0.200,
    theta_f=400.0, theta_m=450.0,
    source=dict(gamma=0.120, delta_src=0.110, eta=0.66),
    S0=24000.0, B=9500.0, T_sample=0.135,
)
V_MAX, C_OFF, NCH, GEOM = 7.20, 3.0, 1024, 0.012
E_GRID = np.arange(-14.0, 14.0, 0.0025)


def debye_f(T, th):
    x = np.linspace(1e-9, th / T, 4001)
    return float(np.exp(-(6 * E_R / (K_B * th)) * (0.25 + (T / th) ** 2 * np.trapz(x / np.expm1(x), x))))


def sod(T, th):
    x = np.linspace(1e-9, th / T, 4001)
    return float(-(9 * K_OVER_MC / 2) * (th / 8 + T * (T / th) ** 3 * np.trapz(x ** 3 / np.expm1(x), x)))


def rate(T, truth=TRUTH):
    return truth["nu0_per_s"] * np.exp(-truth["ea_eV"] / (K_B * T))


def drive_velocity(k):
    phi = ((np.asarray(k, float) + 0.5 - C_OFF) / NCH) % 1.0
    return -V_MAX * (4 * np.abs(phi - 0.5) - 1)


def source_position(k):
    phi = ((np.asarray(k, float) + 0.5 - C_OFF) / NCH) % 1.0
    u = np.where(phi < 0.5, phi, 1 - phi)
    x = (u * (2 * u - 1)) * 8
    return np.where(phi < 0.5, x, -x)


def lorentz_unit(E, e0, gam):
    hw = gam / 2
    return (hw / np.pi) / ((E - e0) ** 2 + hw ** 2)


def two_state_shape(E, ea, eb, ga, gb, pa, pb, k_mm):
    """Unit-area two-state jump line shape (states a, b; HWHM ga/2, gb/2)."""
    kab, kba = k_mm * pb, k_mm * pa
    m11 = ga / 2 + 1j * (ea - E) + kab
    m22 = gb / 2 + 1j * (eb - E) + kba
    m12, m21 = -kba, -kab
    det = m11 * m22 - m12 * m21
    # M^-1 p, then sum of components
    x1 = (m22 * pa - m12 * pb) / det
    x2 = (-m21 * pa + m11 * pb) / det
    return np.real(x1 + x2) / np.pi


def sample_tau(T, E=E_GRID, truth=TRUTH):
    n_fe = truth["fe_areal_density_mg_cm2"] * 1e-3 / M_FE * NA
    f = debye_f(T, truth["theta_f"])
    shift = sod(T, truth["theta_m"]) - sod(295.0, truth["theta_m"])
    scale = f * n_fe * A57 * SIGMA0 * np.pi * G0 / 2
    s = truth["static_fe2"]
    tau = 0.5 * s["frac"] * scale * (lorentz_unit(E, s["delta"] + shift - s["deq"] / 2, s["gamma"])
                                     + lorentz_unit(E, s["delta"] + shift + s["deq"] / 2, s["gamma"]))
    p = truth["pool"]
    a, b = p["fe2"], p["fe3"]
    k_mm = rate(T, truth) / OMEGA_PER_MMS
    for sa, sb in ((+1, -1), (-1, +1)):      # V_zz changes sign: crossed pairing
        ea = a["delta"] + shift + sa * a["deq"] / 2
        eb = b["delta"] + shift + sb * b["deq"] / 2
        tau += 0.5 * p["frac"] * scale * two_state_shape(E, ea, eb, a["gamma"], b["gamma"],
                                                        1 - p["p3"], p["p3"], k_mm)
    return tau


def foil_trans(E):
    n_fe = RHO_FE * FOIL_UM * 1e-4 / M_FE * NA
    tl = F_FOIL * n_fe * A57 * SIGMA0 * FOIL_W
    out = 0
    for m in ("x", "y"):
        tau = np.zeros_like(E)
        for p_, t_ in zip(FOIL_POS[FOIL_POL == m], tl[FOIL_POL == m]):
            tau += 2 * t_ * np.pi * G0 / 2 * lorentz_unit(E, p_, G0)
        out = out + 0.5 * np.exp(-tau)
    return out


def convolve_source(v, trans, gs):
    dE = E_GRID[1] - E_GRID[0]
    out = np.empty(len(v))
    for i, vv in enumerate(v):
        ls = lorentz_unit(E_GRID, vv, gs)
        out[i] = np.sum(ls * (trans - 1.0)) * dE + 1.0
    return out


def spectrum(trans, t_nr, n_base, rng, truth=TRUTH):
    src = truth["source"]
    k = np.arange(NCH)
    vel = np.mean([drive_velocity(k + s) for s in np.linspace(-0.4, 0.4, 5)], axis=0)
    rt = convolve_source(vel + src["delta_src"], trans, src["gamma"])
    eta = src["eta"]
    S0, B = truth["S0"], truth["B"]
    r = (B + S0 * t_nr * ((1 - eta) + eta * rt)) / (B + S0 * t_nr)
    geom = 1.0 / (1.0 + GEOM * source_position(k)) ** 2
    return rng.poisson(n_base * geom * r).astype(np.int64)


def simulate(seed=20261020, truth=TRUTH):
    rng = np.random.default_rng(seed)
    t_foil = np.exp(-MU_FE * RHO_FE * FOIL_UM * 1e-4)
    foil = spectrum(foil_trans(E_GRID), t_foil, 9.0e5, rng, truth)
    samp = {T: spectrum(np.exp(-sample_tau(T, truth=truth)), truth["T_sample"], 2.5e6, rng, truth)
            for T in TEMPS}
    S0, B = truth["S0"], truth["B"]
    base = [(name, 600, int(rng.poisson((S0 * tn + B) * 600)))
            for name, tn in (("open", 1.0), ("foil", t_foil), ("sample", truth["T_sample"]))]
    return foil, samp, base


def write(out_dir, seed=20261020):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    foil, samp, base = simulate(seed)
    cols = ["foil_295K"] + [f"sample_{int(T)}K" for T in TEMPS]
    with open(out / "spectra_raw.csv", "w") as fh:
        fh.write("channel," + ",".join(cols) + "\n")
        for k in range(NCH):
            fh.write(f"{k},{foil[k]}," + ",".join(str(samp[T][k]) for T in TEMPS) + "\n")
    with open(out / "window_rates.csv", "w") as fh:
        fh.write("configuration,live_time_s,counts\n")
        for name, sec, c in base:
            fh.write(f"{name},{sec},{c}\n")


GRADED = dict(
    fe3_fraction=TRUTH["pool"]["frac"] * TRUTH["pool"]["p3"],
    hopping_fraction=TRUTH["pool"]["frac"],
    pool_fe3_fraction=TRUTH["pool"]["p3"],
    activation_energy_eV=TRUTH["ea_eV"],
    hop_rate_295K_per_s=float(rate(295.0)),
    fe_areal_density_mg_cm2=TRUTH["fe_areal_density_mg_cm2"],
)

if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261020)
    print(json.dumps(GRADED))
    print({T: f"k={rate(T):.3g}/s = {rate(T) / OMEGA_PER_MMS:.3g} mm/s, f={debye_f(T, 400):.3f}" for T in TEMPS})
```

</details>

## Reference solution

`solution/solve.py`:

1. **Window rates.** The 14.4 keV rate $S_0$ and the background $B$ come from the open/foil pair with the foil's nonresonant transmission (0.267). Effective resonant fractions follow for foil and sample.
2. **Folding.** The mirror point is the one that maximises symmetry of the high-pass-filtered foil spectrum.
3. **Foil.** A polarisation-resolved transmission-integral fit with fixed foil thickness (9.21, 3:4:1) gives the velocity calibration and the source η (0.659).
4. **Global sample model.** One transmission-integral model is fitted to all five temperatures (2,560 points, 28 parameters, three starts). It contains:
   - a static Fe²⁺ doublet;
   - two exchange-coupled transitions per hopping iron, using the 2×2 resolvent $S(E)=\pi^{-1}\mathrm{Re}[\mathbf 1^T M^{-1}\mathbf p]$, with crossed pairing;
   - $k(T)=\nu_0 e^{-E_a/k_BT}$;
   - a common shift per temperature;
   - f(T) from Debye with θ = 400 K;
   - per-spectrum baseline and curvature.
5. **Reported values.** Fe³⁺ fraction = $x_{pool}\,p_3$, plus $x_{pool}$, $p_3$, Ea, $k(295)$ and areal density.

The key insight is that the 295 K near-singlet at 0.63 mm/s is the population-weighted mean of a +3/2 line at +2.00 mm/s (Fe²⁺) and −0.03 mm/s (Fe³⁺). Only an EFG sign change makes the two transitions converge.

## Verification

`tests/test_outputs.py` reads `/root/results/hopping_results.json`. Contract checks run first: the output must be a regular file (non-blocking open, no symlinks) containing a JSON object with no duplicate keys and exactly six keys. Values must be finite positive numbers, and the fractions must not exceed 1. Correctness checks then compare each value with the generating value, which is truth by construction. The oracle is an independent implementation: FFT convolution and its own resolvent code, versus quadrature in the generator. All 23 checks must pass for reward 1. `test.sh` writes 0 first, and a CTRF report goes to `/logs/verifier/ctrf.json`.

**Tolerances.**

| quantity | tolerance | rationale |
|---|---|---|
| Fe³⁺ fraction | ±0.02 absolute | site-population reproducibility in overlapping Mössbauer spectra |
| hopping fraction, pool Fe³⁺ fraction | ±0.04 absolute | each is a ratio of two fitted areas |
| Ea | ±10 % | typical spread of Arrhenius fits over a 200–295 K window |
| $k_{295}$ | ±25 % | relaxation rates from line shapes are rarely better than about 20 % |
| areal density | ±8 % | uncertainty in $\sigma_0$ and f |

Correct-method spread over 24 noise realisations (seeds 1–24):

| quantity | mean error | SD | max \|error\| | tolerance |
|---|---|---|---|---|
| Fe³⁺ fraction | −0.0001 | 0.0006 | 0.0010 | 0.02 |
| hopping fraction | −0.0002 | 0.0009 | 0.0018 | 0.04 |
| pool Fe³⁺ fraction | 0.0000 | 0.0012 | 0.0024 | 0.04 |
| Ea | +0.22 % | 0.61 % | 1.23 % | 10 % |
| $k_{295}$ | +0.54 % | 1.88 % | 4.76 % | 25 % |
| areal density | −0.16 % | 0.39 % | 0.78 % | 8 % |

All 24 realisations score reward 1.

Shortcut routes on the shipped data, scored by the verifier (all reward 0):

| route | χ²/dof | Fe³⁺ | x_pool | p₃ | Ea (eV) | k₂₉₅ (s⁻¹) | ρ_Fe | fails on |
|---|---|---|---|---|---|---|---|---|
| parallel line pairing (default) | 69.7 | 0.494 | 0.806 | 0.613 | 0.678 | 3.8 × 10⁻⁶ | 12.56 | all except ρ |
| scalar (unpolarised) foil model | 1.59 | 0.407 | 0.608 | 0.670 | 0.220 | 1.02 × 10⁹ | 18.64 | k, ρ |
| foil's effective η used for sample | 1.30 | 0.393 | 0.593 | 0.663 | 0.186 | 6.31 × 10⁸ | 7.09 | ρ |
| thin absorber (1 − τ) | 2.35 | 0.381 | 0.586 | 0.650 | 0.172 | 5.05 × 10⁸ | 10.28 | Ea, k |
| no second-order Doppler shift | 9.69 | 0.432 | 0.569 | 0.760 | 0.216 | 1.04 × 10⁹ | 11.97 | Fe³⁺, p₃, k |

**Runs performed.**

- Oracle → reward 1; nop → reward 0. The no-SOD answer → reward 0 (3 failed checks).
- The oracle was also run with networking disabled (`unshare -n`, DNS confirmed failing) on Python 3.12 with the pinned agent packages (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2). It took 13 s.
- The verifier was run with pytest 8.4.1 and pytest-json-ctrf 0.3.5.
- Docker was unavailable in the authoring workspace, so the Harbor `-a oracle` / `-a nop` runs and the roster runs must be repeated before submission.

**Data checksums (sha256).**
`spectra_raw.csv` d379d7a03a32a29420d68ada679daa3f2bdf24c845b1cb448843393cfc0fe710
`window_rates.csv` 425e29f21f13aeb41ea6a3396c3e6783246620c38a994fb5622f9f138f5b932b
