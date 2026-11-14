# cpmg-crowded-hsqc

From raw two-field 2D ¹H–¹⁵N constant-time CPMG planes of a crowded spectrum: which of 20 sites exchange, how many independent exchange processes there are, which sites belong to which, and each process's k_ex, p_B and per-site |Δδ|, with finite off-resonance refocusing pulses.

## Difficulty

This is a complete relaxation-dispersion analysis starting from crowded spectra. The data are **synthetic** (generator `tests/generate_data.py` with `tests/cpmg.py`), so the truth is exact.

The instruction gives only the conventions that pin the answer (process definition, k_ex, p_B, Δδ, equal R₂ in A and B), the acquisition facts an expert cannot infer (T, carrier, pulse lengths, R₁, axes) and the output contract. Everything a spectroscopist supplies is left to the solver: the constant-time CPMG pulse train and its finite off-resonance pulses, Bloch–McConnell propagation, scan normalisation, line shapes, baselines, overlap and impurity handling.

1. **Crowding and long tails.** The 20 site peaks are broad (¹H half widths 22–25 Hz, ¹⁵N 14–19 Hz). Every weak or non-exchanging site sits 2.5–3.5 half widths from a neighbour that belongs to a different process, so Lorentzian tails from neighbours with other dispersion behaviour run through each site's region.
2. **Plane-dependent baselines.** Each plane has its own quadratic baseline, so difference spectra do not cancel it.
3. **Local windows are biased.** The usual extraction (cluster windows, peak shapes plus a local constant or sloped background) absorbs neighbour tails and baseline curvature. With a constant background the structure comes out wrong on every seed. With a sloped background it is either wrong or leaves |Δδ| of N15 off by 0.16–0.25 ppm, beyond its 0.13 ppm tolerance, while the fit still looks acceptable (χ²/dof 1.36 on the shipped data). Only a whole-plane model with all peaks and the baseline is unbiased.
4. **Overlaps, impurities, scans.** Two overlapped pairs about 1.4 half widths apart (N9/N3, N4/N5), three unassigned peaks, and 16 vs 8 scans.
5. **Off-resonance physics and structure.** Long pulses with sites up to 12.6 ppm off the carrier give non-exchanging sites apparent dispersion. There are three processes (k_ex 1500, 420 and 250 s⁻¹) with weak members N7 (0.32 ppm) and N9 (0.26 ppm).

## Reference solution

The forward model is grounded in the Bloch–McConnell treatment of chemical exchange (McConnell, 1958), with the CPMG pulse train following Carr–Purcell (1954) and Meiboom–Gill (1958). The exact propagation used here is distinct from the closed-form Carver–Richards two-site approximation (Carver & Richards, 1972), whose assumptions are especially vulnerable for off-resonance conditions; Baldwin (2014) provides an exact two-site effective-rate treatment. The constant-time ¹⁵N CPMG design follows relaxation-compensated and improved protein relaxation-dispersion experiments (Loria et al., 1999; Hansen et al., 2008), with broader methodological context in Palmer et al. (2001).

`solution/solve.py` (about 3 min) calls `solution/extract.py`.

- **Extraction.** The planes are scan-normalised. A whole-plane model (all listed peaks + quadratic baseline) is fitted to the mean plane by variable projection. Residual maxima of that model become unassigned peaks. Overlapped groups are refitted against the full stack of planes with everything else fixed. Each plane is then solved linearly with all shapes plus its own baseline.
- **Dispersion.** An exact Bloch–McConnell model. Exchange is tested per site at Δχ² > 30. Processes come from clustering in k_ex, a weak-site subset search and merge-back, followed by a final global fit with a sign check.

## Verification

Model-selection and uncertainty checks are motivated by the parameter-correlation and faithful-estimation analysis of CPMG dispersion data by Kovrigin et al. (2006), and by studies of low-population excited states and multiple dynamic processes (Mulder et al., 2001; Tollinger et al., 2001). These references motivate cautious weak-site/process-count decisions; the numerical acceptance thresholds below remain benchmark-specific rather than values prescribed by those papers.

`tests/test_outputs.py` reads `/root/results/exchange_processes.json`.

- **Contract:** regular file, JSON with only `processes`, exact object keys, finite positive numbers, p_B < 0.5, known sites, no site listed twice.
- **Correctness:** exact exchanging set, exact grouping, k_ex and p_B per true process, |Δδ| per site.

All 24 checks must pass for reward 1. Truth is by construction.

**Calibration** (reproduce with `python3 tests/calibrate.py`). The reference `solution/solve.py` was run on 20 further realisations of the shipped system: same truth and expected intensities, with fresh noise, baselines and offsets from `generate_data.write(seed=9000 + s)`, seeds 9000–9019. The shipped data use seed 20261027. Threads were pinned to 1, and each result was scored by `tests/score.py`, which uses the verifier's truth and tolerances. Structure was correct on 20/20 and all scored reward 1:

| quantity | worst |bias| + 5σ | tolerance |
|---|---|---|
| k_ex P1 / P2 / P3 | 2.1 / 2.6 / 11.3 % | 12 % |
| p_B P1 / P2 / P3 | 2.8 / 1.2 / 7.0 % | 7.5 % |
| |Δδ| N3 / N5 | 0.071 / 0.098 ppm | 0.147 / 0.168 ppm |
| |Δδ| N7 / N9 (weak) | 0.051 / 0.026 ppm | 0.055 / 0.053 ppm |
| |Δδ| N15 | 0.061 ppm | 0.129 ppm |

|Δδ| tolerance is 0.03|Δδ| + 0.045 ppm. One rule per quantity keeps the number of processes unstated.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier; no shared code):

- peak picking on a baseline-subtracted reference with Hungarian matching;
- a full-grid shape fit of the reference image with a quadratic baseline;
- overlapped pairs refitted against every plane at once;
- noise from the replicate reference pair, and full-plane linear amplitudes;
- R₂,eff-space dispersion with per-site error scaling, F-tests and bottom-up merging of processes.

Verifier **reward 1** (k_ex −0.4 / −0.0 / −0.1 %, p_B −0.1 / −0.1 / −0.8 %, |Δδ| ≤ 0.014 ppm).

**Rejected routes** (reproduce with `python3 tests/rejected_routes.py`, all reward 0). Each route runs the reference dispersion analysis through `tests/solve_variants.py` and `tests/extract_variants.py`, authoring copies of the solution with switches; with no switch set they give the reference result. Settings:

- **Constant / sloped local background** (`EXTRACT_VARIANT=window` / `window_lin`): sites within 0.8 ppm ¹⁵N and 0.10 ppm ¹H share a window. Lorentzian shapes plus a local constant (or constant + linear) background are fitted to the scan-weighted mean plane, then amplitudes are solved per plane in each window. Run on the shipped data and seeds 9000–9003; two of those runs crashed and are not counted.
- **Carver–Richards** (`CPMG_VARIANT=cr`): reference extraction with the Carver–Richards closed form in place of the exact propagator. Run on the shipped data.



| route | result | failed checks |
|---|---|---|
| cluster windows, constant local background | wrong structure on 4/4 completed datasets | 8–10 |
| cluster windows, sloped local background | wrong output on 1/4; otherwise N15 |Δδ| off by 0.16–0.25 ppm (χ²/dof 1.36) | 1–24 |
| Carver–Richards (global extraction) | N14 and N8 added, 4 processes | 9 |

**Runs**: oracle → 1 (24/24) and nop → 0, on Python 3.12 with numpy 1.26.4, scipy 1.13.1 and pandas 2.2.2, with no network. Threads pinned to 1; the oracle took 3 min.

**Data checksums (sha256)**:
`hsqc_planes_600MHz.npy` 07742ef19c1ccacf29376e133f7d07b46f80cd8b36daae86ffd6944e43936e66  
`hsqc_planes_800MHz.npy` b152b3c336d40b2381177fab4aa5aba99c7ae5c48ec04222e78017b4689d5cb7  
`planes.csv` 9c2c258ad2310d3b124698fc7d5fee31b2c0602ccb1a34b8eda1dca6cdf87a47  
`experiment.json` 6abbc98470f0b036e4b0a1303c56e8664fb90538355820dbd3d0ce9139c8e7f7

## References

- Carr, H. Y.; Purcell, E. M. (1954). Effects of diffusion on free precession in nuclear magnetic resonance experiments. *Physical Review* 94, 630–638.
- Meiboom, S.; Gill, D. (1958). Modified spin-echo method for measuring nuclear relaxation times. *Review of Scientific Instruments* 29, 688–691.
- McConnell, H. M. (1958). Reaction rates by nuclear magnetic resonance. *Journal of Chemical Physics* 28, 430–431.
- Carver, J. P.; Richards, R. E. (1972). A general two-site solution for the chemical exchange produced dependence of T2 upon the Carr–Purcell pulse separation. *Journal of Magnetic Resonance* 6, 89–105.
- Baldwin, A. J. (2014). An exact solution for R2,eff in CPMG experiments in the case of two site chemical exchange. *Journal of Magnetic Resonance* 244, 114–124. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4067747)
- Loria, J. P.; Rance, M.; Palmer, A. G. (1999). A relaxation-compensated Carr–Purcell–Meiboom–Gill sequence for characterizing chemical exchange by NMR spectroscopy. *Journal of the American Chemical Society* 121, 2331–2332. [Source](https://www.scilit.net/publications/51e9299c42f68f1778d9454f8f653151)
- Hansen, D. F.; Vallurupalli, P.; Kay, L. E. (2008). An improved ¹⁵N relaxation dispersion experiment for the measurement of millisecond time-scale dynamics in proteins. *Journal of Physical Chemistry B* 112, 5898–5904. [PDF](https://pound.med.utoronto.ca/lek-publications/283.pdf)
- Palmer, A. G.; Kroenke, C. D.; Loria, J. P. (2001). Nuclear magnetic resonance methods for quantifying microsecond-to-millisecond motions in biological macromolecules. *Methods in Enzymology* 339, 204–238.
- Mulder, F. A. A.; Mittermaier, A.; Hon, B.; Dahlquist, F. W.; Kay, L. E. (2001). Studying excited states of proteins by NMR spectroscopy. *Nature Structural Biology* 8, 932–935.
- Tollinger, M.; Skrynnikov, N. R.; Mulder, F. A. A.; Forman-Kay, J. D.; Kay, L. E. (2001). Slow dynamics in folded and unfolded states of an SH3 domain. *Journal of the American Chemical Society* 123, 11341–11352. [PDF](https://pound.med.utoronto.ca/lek-publications/177.pdf)
- Kovrigin, E. L.; Kempf, J. G.; Grey, M. J.; Loria, J. P. (2006). Faithful estimation of dynamics parameters from CPMG relaxation dispersion measurements. *Journal of Magnetic Resonance* 180, 93–104. [Source](https://research.bidmc.org/michael-grey/publications/faithful-estimation-dynamics-parameters-cpmg-relaxation-dispersion-measurements)
- Morin, S. et al. (2014). relax: the analysis of biomolecular kinetics and thermodynamics using NMR relaxation dispersion data. *Bioinformatics* 30, 2219–2220.
- Helmus, J. J.; Jaroniec, C. P. (2013). Nmrglue: an open source Python package for the analysis of multidimensional NMR data. *Journal of Biomolecular NMR* 55, 355–367.
