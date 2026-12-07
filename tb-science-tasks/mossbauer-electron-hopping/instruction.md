Determine the iron valence distribution, the electron-hopping kinetics and the areal density of iron in a powdered mixed-valence iron silicate from the raw variable-temperature $ ^{57} $Fe Mössbauer transmission data in `/root/data/`.

## Data

`/root/data/spectra_raw.csv` — 1024 rows, one per multichannel-scaler channel, columns:

- `channel` — channel number, 0 to 1023.
- `foil_295K` — raw counts with the α-Fe calibration foil in the beam, foil at 295 K (integer).
- `sample_80K`, `sample_200K`, `sample_230K`, `sample_260K`, `sample_295K` — raw counts with the silicate absorber in the beam, absorber held at 80, 200, 230, 260 and 295 K respectively (integer).

All six spectra were recorded with the same source (always at 295 K), drive settings, collimation, cryostat windows, detector and energy window, with the absorber in the same position. They are unfolded, uncorrected scaler output.

`/root/data/window_rates.csv` — counts recorded at 295 K in the same detector energy window and beam path, with the drive stopped at a velocity far from every resonance of the foil and the sample. Columns: `configuration` (`open` = no absorber, `foil`, `sample`), `live_time_s` (s), `counts` (integer).

## Experimental facts

- **Drive.** Constant-acceleration mode: the source velocity follows a symmetric triangular waveform whose period spans exactly the 1024 channels, and it is linear in channel number within each half-period. The amplitude of the waveform and its phase relative to channel 0 were not recorded, but they are the same for all six spectra. In the half-period that contains channel 256 the velocity increases with channel number. Positive velocity means the source moves towards the absorber. The source–detector distance varies slightly with source displacement over the drive cycle.
- **Source.** $ ^{57} $Co in Rh (cubic matrix), emitting a single unpolarised Lorentzian line of FWHM 0.120 mm/s. Its recoil-free fraction has not been measured.
- **Detector window.** Counts in the window are 14.41 keV γ-rays plus a background of higher-energy events. The background is not attenuated by the foil or by the sample. Dead time is negligible. The beam is well collimated, so cosine smearing is negligible.
- **Calibration foil.** Natural-abundance α-Fe, 25.0 µm thick, density 7.874 g/cm³, recoil-free fraction 0.80 at 295 K. During all measurements it was held between small permanent magnets, which saturate its magnetisation along a single in-plane direction across the whole beam spot; the magnetisation is perpendicular to the beam. Its six absorption lines have the natural linewidth. Relative to the α-Fe centroid, the line positions are −5.312, −3.076, −0.840, +0.840, +3.076 and +5.312 mm/s.
- **Sample.** A homogeneous powder layer of uniform thickness containing natural-abundance iron, with no magnetic ordering at any measurement temperature. The powder is randomly oriented with no texture. The iron occupies two kinds of site:
  - *Static sites* hold Fe²⁺ at all temperatures.
  - *Hopping sites* lie on chains along which electrons hop. At any instant an iron on a hopping site is either Fe²⁺ or Fe³⁺, and its valence changes by instantaneous jumps. The total valence-fluctuation rate of a hopping-site iron is defined as $ k = k_{2\to3} + k_{3\to2} $, where $ k_{2\to3} $ and $ k_{3\to2} $ are its transition rates. $ k $ follows the Arrhenius law with a single activation energy and a temperature-independent prefactor. The time-averaged proportion of Fe³⁺ among hopping-site iron is fixed by composition and does not depend on temperature.
- **Hyperfine interactions.** In the absence of hopping, every site and valence state gives a symmetric quadrupole doublet of two Lorentzian lines with equal area. The isomer shift, the magnitude of the quadrupole splitting and the intrinsic linewidth of each kind of iron are independent of temperature, except that every centre shift in the sample changes with temperature by the same second-order Doppler shift. On a hopping site, the principal axes of the electric-field gradient are the same in the Fe²⁺ and Fe³⁺ states, and both electric-field gradients are axially symmetric.
- **Recoil-free fraction of the sample.** It is the same for all iron in the sample and follows the Debye model of the Lamb–Mössbauer factor, with Debye temperature 400 K and free-atom recoil energy $ E_R = 1.956 $ meV.
- **Constants.** $ ^{57} $Fe natural abundance 0.02119. Maximum resonant cross-section $ \sigma_0 = 2.56 \times 10^{-18} $ cm², which is the peak value for a line of natural width. Natural linewidth $ \Gamma_0 = 0.097 $ mm/s (FWHM). γ-ray energy 14.4125 keV. Nonresonant mass attenuation coefficient of iron at 14.41 keV: 67.0 cm²/g. Molar mass of iron 55.845 g/mol. Avogadro constant 6.02214076 × 10²³ mol⁻¹. Boltzmann constant 8.617333 × 10⁻⁵ eV/K. Reduced Planck constant 6.582119569 × 10⁻¹⁶ eV s. Speed of light 299792458 m/s.

## What to report

Write a single JSON object to `/root/results/hopping_results.json` with exactly these six keys:

| key | type | unit | meaning |
|---|---|---|---|
| `fe3_fraction` | number | dimensionless | time-averaged number of Fe³⁺ divided by total Fe atoms in the sample |
| `hopping_fraction` | number | dimensionless | Fe atoms on hopping sites divided by total Fe atoms |
| `pool_fe3_fraction` | number | dimensionless | time-averaged fraction of hopping-site iron in the Fe³⁺ state |
| `activation_energy_eV` | number | eV | activation energy of $ k $ |
| `hop_rate_295K_per_s` | number | s⁻¹ | $ k = k_{2\to3} + k_{3\to2} $ at 295 K |
| `fe_areal_density_mg_cm2` | number | mg/cm² | mass of iron (all isotopes) per unit area of the sample layer |

All values must be finite, positive JSON numbers. The three fractions must not exceed 1. Any precision is accepted.

## Scoring

The outcome is pass or fail for the whole file. It passes only if all of the following hold, where relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $:

- `fe3_fraction` is within 0.02 (absolute) of the true value;
- `hopping_fraction` and `pool_fe3_fraction` are each within 0.04 (absolute) of the true values;
- `activation_energy_eV` has relative error ≤ 0.10;
- `hop_rate_295K_per_s` has relative error ≤ 0.25;
- `fe_areal_density_mg_cm2` has relative error ≤ 0.08.

Only the shipped data are used; there are no held-out inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
