# coreshell-saxs-slit

Mean core radius, polydispersity, shell thickness and volume fraction of concentrated core–shell nanoparticles, from raw slit-collimated SAXS counts (sample, solvent, water standard, empty capillary) on an absolute scale.

## Difficulty

This is the routine analysis of a laboratory Kratky-type SAXS camera. The data are **synthetic** (generator in `tests/generate_data.py` with `tests/saxs.py`), so the truth is exact. The model is stated in words; no formulas for it are given. The counts are high, so a careful fit recovers every parameter to about 0.02 %. The difficulty is that the usual slips are **absorbed by the fitted parameters**: the fit still looks excellent, but one or more parameters are wrong.

1. **Number density.** $ n = \phi/\langle V_{outer}\rangle $ needs the number average of the outer volume. Using the volume at the mean radius changes the curve only slightly (0.6 % rms), so φ and p absorb it: φ −10 %, p −3.3 %.
2. **Schulz parameter.** With $ p = 1/\sqrt{z+1} $, the common slip $ z = 1/p^2 $ gives exactly the same curve but reports p 3.3 % high. The χ² is unchanged.
3. **Calibration chain.** Each measurement needs its own exposure and transmission. The empty capillary must be subtracted after both corrections. Leaving out the empty-capillary subtraction gives only a 0.9 % rms misfit, but φ comes out −5.7 %. Leaving out the transmissions gives φ +28 %.
4. **Slit smearing.** Along the line, $ u = (2\pi/\lambda)\,y/L $. A 4π factor, full lengths read as half lengths, or no smearing at all gives φ errors of 50–98 %.
5. **Decoupling, not LMA.** The local monodisperse approximation biases t by −4.4 %.
6. **Solvent fraction.** Only $ (1-\phi) $ of the solvent signal is subtracted. Subtracting it in full is visible at high q but stays within tolerance.

A model evaluation takes milliseconds.

## Reference solution

`solution/solve.py` works in three steps, in about 2 s:

- **Calibration.** It converts counts to rates per unit exposure and transmission, then subtracts the empty-capillary rate. It sets the absolute scale from the mean water level, 0.01632 cm⁻¹.
- **Model.** It builds the cross-section from a Schulz grid of core radii (trapezoid, ±7p), core–shell form factors, $ n = \phi/\langle V_{outer}\rangle $, and the decoupling approximation with the Kinning–Thomas Percus–Yevick S(q) at radius $ \bar R + t $. It smears the result over the trapezoidal profile, interpolating from a fine q grid.
- **Fit.** It fits $ \Sigma_{sample} - (1-\phi)\Sigma_{solvent} $ with weighted least squares from four starts. The fit has no free scale or background.

## Verification

`tests/test_outputs.py` reads `/root/results/nanoparticle_saxs.json`. Contract checks first: a regular JSON-object file (non-blocking open, no symlinks), no duplicate keys, exactly the four keys, finite positive values, φ < 1. Then one relative-tolerance check per quantity. All 15 checks must pass for reward 1. Truth is by construction: the expected values are the generator's inputs (R̄ 6.0 nm, p 0.25, t 2.0 nm, φ 0.15).

**Calibration.** The reference solution was run on 20 further noise realisations: the same expected counts with fresh Poisson noise.

| quantity | bias | σ | worst | tolerance |
|---|---|---|---|---|
| R̄ | +0.006 % | 0.001 % | 0.008 % | 0.5 % |
| p | −0.014 % | 0.003 % | 0.018 % | 1 % |
| t | −0.001 % | 0.001 % | 0.004 % | 0.5 % |
| φ | −0.013 % | 0.007 % | 0.025 % | 1.5 % |

Noise is negligible (|bias| + 5σ < 0.05 %). The tolerances leave room for any correct quadrature or smearing scheme while staying below the smallest absorbed slip (3.3 %). All 20 realisations score reward 1.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier). It shares no code with the reference and differs in structure:

- Schulz averages by Gauss–Legendre quadrature in cumulative probability (gamma quantiles);
- Percus–Yevick S(q) by a numerical Fourier transform of the Wertheim direct correlation function;
- piecewise Gauss–Legendre slit quadrature, evaluated directly with no interpolation grid;
- point-by-point solvent subtraction and a weighted water mean;
- log-parameters, with a differential-evolution start.

Verifier: **reward 1**. Errors: R̄ −0.004 %, p +0.024 %, t +0.005 %, φ +0.006 %.

**Rejected routes.** Same fitting machinery, scored by the verifier, all reward 0. The rms column is the relative misfit of the converged fit (correct fit: 0.09 %).

| route | R̄ | p | t | φ | rms misfit | failed checks |
|---|---|---|---|---|---|---|
| Schulz z = 1/p² | +0.01 % | +3.3 % | 0.0 % | −0.02 % | 0.09 % | 1 |
| n from volume at mean radius | −0.4 % | −3.3 % | −0.2 % | −10.1 % | 0.6 % | 2 |
| no empty-capillary subtraction | −0.2 % | −1.8 % | −0.2 % | −5.6 % | 0.9 % | 2 |
| no transmission correction | +2.3 % | +6.0 % | −0.5 % | +28 % | 1.8 % | 4 |
| local monodisperse approximation | −1.1 % | +3.8 % | −4.4 % | −5.2 % | 11 % | 4 |
| slit lengths read as full lengths | −1.1 % | −17 % | −13 % | −55 % | 45 % | 4 |
| slit conversion with 4π | +17 % | +5.5 % | −12 % | +98 % | 51 % | 4 |
| no slit smearing | +2.7 % | −18 % | −66 % | −86 % | 51 % | 4 |

Subtracting the full solvent signal instead of $ (1-\phi) $ of it passes, with all errors ≤ 0.26 %.

**Runs**: oracle → 1 (15/15) and nop → 0. The oracle was run with networking disabled (`unshare -n`) in an empty environment, on Python 3.12 with numpy 1.26.4, scipy 1.13.1 and pandas 2.2.2; it took 2 s. The math libraries are pinned to one thread. Harbor oracle/nop and roster runs are still to be done (no Docker in the authoring workspace).

**Data checksums (sha256)**:
`saxs_counts.csv` cd6791a0dd1f75a0487554e61c9ba02e54f1c051068e8fcf34ead2d96d438fcb  
`setup.json` 25764c67432131325bbc417e5097ee95c4458410f47959f7e278b8bc297bc17b  
