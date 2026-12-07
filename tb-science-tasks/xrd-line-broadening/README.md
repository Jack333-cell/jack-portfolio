# xrd-line-broadening

Whole-powder-pattern modelling of nanocrystalline CeO₂: lattice parameter, lognormal crystallite-size distribution and dislocation density, outer cut-off radius and character from a Cu Kα Bragg–Brentano pattern, with the instrument characterised by a NIST SRM 660c LaB₆ standard.

## Difficulty

This is the analysis a powder diffractionist does when "size from XRD" must mean a real distribution and a real defect density (catalysis, ceramics, ball-milled metals). The data are **synthetic** (generator in `tests/generate_data.py`), which makes the truth exact.

A correct answer requires, all at once:

1. **Fourier-space line-profile synthesis.** Lognormal spheres give a "super-Lorentzian" size profile with no closed form in 2θ. Any Voigt/integral-breadth route (Scherrer, Williamson–Hall, Langford, Warren–Averbach with a Lorentzian size term) structurally fixes ⟨L⟩_V/⟨L⟩_A = 2, which for lognormal spheres forces σ = √ln(16/9) ≈ 0.76 whatever the data say, so it cannot recover the distribution width.
2. **Wilkens dislocation broadening with contrast-factor anisotropy**, including separate broadening for 333 and 511, which share d but not H². Treating them as one reflection moves q by −0.49.
3. **Instrument deconvolution from the standard, including axial divergence.** Zero error, Gaussian and Lorentzian widths versus angle, and the two Finger–Cox–Jephcoat geometry parameters must all be fitted to LaB₆. The FCJ kernel has an integrable singularity at the line position and skews low-angle lines to lower angles and high-angle lines to higher angles. Its centroid shift follows none of the zero (constant), displacement (cos θ) or lattice (tan θ) laws, so ignoring it moves a by −2.9×10⁻⁴, ten times the tolerance.
4. **Kα₁/Kα₂ doublet** (ignoring it gives ρ −61%) and **specimen displacement** (ignoring it shifts a by 9×10⁻⁴).
5. **Correlated nonlinear fits** (8 instrument parameters, then 7 sample parameters). ρ and R_e are almost perfectly anticorrelated (r = −0.98 across noise seeds), and q couples to both. A fit that drifts along that ridge gets ρ, R_e or q wrong, so all three are scored.

The instrument model (Voigt with Caglioti-type widths convolved with the FCJ kernel, zero error, displacement shift, Kα₂ ratio) and the sample model are both fully specified in the instruction, so the difficulty is implementing and fitting them correctly, not guessing conventions.

## Reference solution

`solution/solve.py`, two stages with Poisson-type weights; intensities and background are solved linearly at every step (variable projection).

- **LaB₆**: a fixed at 4.156826 Å; refine Z, the Voigt widths (U, V, W, X, Y) and the FCJ parameters S_L, H_L. Each line is synthesised in Fourier space as Voigt transform × FCJ-kernel transform × exact phase shift. The kernel is integrated in the axial offset h, where its density W/((1+h²) sin 2φ) is smooth; its cumulative is evaluated at 1/8-step bin edges and transformed with a long FFT.
- **CeO₂ (WPPM)**: for every reflection and wavelength, the profile is the inverse FFT of the instrument Voigt transform × FCJ transform × A_S(L) × A_D(L), with L = uλ/cosθ. A_S uses the closed lognormal-sphere form (Scardi & Leoni 2001). Wilkens f* is tabulated once. Sub-step peak positions are applied exactly as a Fourier phase factor. Refined: a, displacement, ln median, ln σ, ln ρ, ln R_e, q; multi-start over σ and R_e.

On the shipped data every quantity uses 12–37% of its tolerance (reduced χ² ≈ 1), in about 3 min.

## Verification

`tests/test_state.py` reads only `/root/results/ceo2_microstructure.json`. Contract checks first: a regular file (not a symlink; opened non-blocking, no size limit; pytest capped at 300 s), a JSON object with exactly the six keys and no repeated names, finite numbers (positive except q). Then one check per quantity; reward 1 only if all pass.

**Truth is by construction**: the expected values are the input parameters of `tests/generate_data.py`, stored in the verifier-only `tests/expected.json` (not reproduced here, so this README cannot serve as an answer key). The generator integrates A_S numerically, independent of the oracle's closed form (agreement 10⁻¹¹); f* was checked for continuity at η = 1 and its small-η limit. The generator's FCJ kernel (histogram in h) and the independent solver's (t² substitution in 2φ) agree to 3×10⁻⁵° in centroid and width, and its support ends exactly at the analytic 2φ_min.

**Calibration** (oracle on 20 further noise seeds):

| quantity | bias | σ | worst | tolerance |
|---|---|---|---|---|
| a | −1.5×10⁻⁶ | 4.1×10⁻⁶ | 9.2×10⁻⁶ | 3×10⁻⁵ |
| ⟨D⟩ | −0.7% | 0.5% | 1.4% | 5% |
| σ | +0.6% | 0.4% | 1.2% | 5% |
| ρ | −3.7% | 3.1% | 8.8% | 18% |
| R_e | +5.2% | 6.1% | 16.0% | 40% |
| q | −0.024 | 0.034 | 0.103 | ±0.20 |

Tolerances ≈ |bias| + 5σ; all 20 seeds pass.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier). No shared code; instrument from 17 individual LaB₆ line fits with S_L, H_L by Nelder–Mead on the summed cost, FCJ kernel by t² substitution in 2φ, A_S by quadrature, real-space profiles and convolutions (no FFT), Legendre background, raw-count weights, Levenberg–Marquardt. Verifier **reward 1**: a −1.2×10⁻⁵, ⟨D⟩ −1.0%, σ +1.0%, ρ +0.2%, R_e +3.1%, q −0.006.

**Rejected (score 0)**: axial divergence ignored (a −2.9×10⁻⁴); Kα₂ ignored (a, ρ −47%, R_e ×5.6); displacement ignored (a +9×10⁻⁴); one contrast factor for 333/511 (q −0.49); isotropic contrast (reports q = 0, outside ±0.20); any Voigt-based size model (σ); nop.

**Runs**: oracle → 1 and nop → 0 (pinned Python 3.11 env, no network); `task.toml` validates against the Harbor 0.24 schema.

**Frontier-model trials** (pass@1, terminus-2), earlier contract versions:

- *Round 1*: both 0. GPT 6 Sol converged to a wrong ρ–R_e–q solution (ρ −58%, q off by 0.39); Opus 5.5 used π/(360λ) instead of π cosθ/(180λ), doubling the Fourier lengths (⟨D⟩ +96%).
- *Rounds 2–3*: GPT 6 Sol 0, Opus 5.5 1. Scoring R_e did not stop Opus, so axial-divergence asymmetry was added and tolerances recalibrated as above.

### References

- Scardi & Leoni (2001) Acta Cryst. A57, 604; (2002) Acta Cryst. A58, 190 — lognormal-sphere coefficients, WPPM.
- Wilkens (1970) Phys. Status Solidi A 2, 359 — restrictedly random dislocations, f*(η).
- Ungár & Tichy (1999) Phys. Status Solidi A 171, 425 — cubic contrast factors, C = C_h00(1 − qH²).
- Finger, Cox & Jephcoat (1994) J. Appl. Cryst. 27, 892 — axial-divergence asymmetry.
- Warren & Averbach (1950) J. Appl. Phys. 21, 595.
- NIST SRM 660c certificate; Balzar et al. (2004) J. Appl. Cryst. 37, 911 (CeO₂ round robin).
