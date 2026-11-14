# hy-rovib-deperturbation

Physical sciences / physics (molecular spectroscopy). From two raw IR spectra of the hydride H–Y (two isotopologues, cold and hot bands), the agent must recover the rovibrational constants of both isotopologues up to v = 3, r_e, the isotopic fraction and the temperature. Harbor format, schema 1.4; 33 tests, binary reward.

## Physical system and data sources

H–Y is HBr: isotopologue A is ¹H⁷⁹Br and B is ¹H⁸¹Br (AME2020 atomic masses, given in `MODEL.md`). The agent-facing files keep the neutral label H–Y and forbid literature constants.

| Element | Source |
|---|---|
| Ground state X ¹Σ⁺ of ¹H⁸¹Br | NIST Diatomic Spectral Database (SRD 114, Lovas et al.), HBr table: ω_e = Y₁₀ = 2648.9752, ω_e x_e = −Y₂₀ = 45.2175, ω_e y_e = Y₃₀ = −0.0029 cm⁻¹; B_e = Y₀₁ = 253 770.87 MHz; α_e = −Y₁₁ = 6993.5 MHz; γ_e = Y₂₁ = 26.10 MHz; D_e = −Y₀₂ = 10.365 MHz; β_e = −Y₁₂ = −119 kHz; H = Y₀₃ = 229 Hz. The model keeps these nine terms. |
| ¹H⁷⁹Br | Born–Oppenheimer mass scaling of the above. The resulting μ(¹H⁸¹Br) = 0.99542683 u and r_e = 1.414435 Å reproduce the SRD 114 values. |
| Bands | Local thermodynamic equilibrium at T = 736.4 K. Fundamental window: 1–0, hot band 2–1 (about 1.3 % of 1–0) and 3–2 (below noise). Overtone window: 2–0, hot band 3–1 (about 2 % of 2–0) and 4–2 (below noise). Each band has its own strength K and Herman–Wallis coefficient C; the hot-band strengths are near, but not at, the harmonic ratios. The overtone spectrum is recorded with a larger absorption column than the fundamental, so the 3–1 band is measurable. |
| Reference gas | H³⁵Cl/H³⁷Cl at natural abundance in a 296 K reference cell: the stronger 1–0 and 2–0 P-branch lines (P(1)–P(7)), 23 listed in `cal_lines.csv`. Positions from ω_e, ω_e x_e, ω_e y_e of Irikura, J. Phys. Chem. Ref. Data 36, 389 (2007) and Y₀₁, Y₁₁, Y₂₁, Y₀₂, Y₁₂, Y₀₃ of NIST SRD 114 (HCl table); H³⁷Cl by mass scaling. |
| Instrument and sample | f_A = 0.6274 (enriched; natural ⁷⁹Br is 0.5069), Voigt lines (Doppler from mass and temperature, Lorentz HWHM 0.041 cm⁻¹), wavenumber axis ν_rep = ν(1 + 8.4×10⁻⁶) + 0.0094 cm⁻¹, cubic baseline, 1.713 cm⁻¹ etalon fringe, Gaussian noise (σ = 0.0016), weak unassigned impurity lines. |

Recorded windows: 2272–2900 cm⁻¹ (fundamental; 1–0 P branch to J'' = 14, the full R branch, the 2–1 hot band and the HCl 1–0 P branch) and 4744–5660 cm⁻¹ (overtone; 2–0 P branch to J'' = 12, the full R branch, the 3–1 hot band and the HCl 2–0 P branch).

## Difficulty

This is the analysis a high-resolution spectroscopist does on a new FTIR or diode-laser data set of a hot sample, in a molecular-physics lab or when building line lists for atmospheric, combustion and astrophysical databases. `MODEL.md` defines only the conventions that fix the reported numbers: the term-value expansion, the energy zero, the bands present, the intensity law and the output contract. Line shape, baseline, calibration procedure, band assignment and the fitting strategy are standard practice, and the agent has to supply them.

Every stage is a judgement call, and an early mistake cascades:

| Stage | Trap | Consequence of the obvious shortcut |
|---|---|---|
| Calibration (b − 1 = 8.4 ppm) | Must be done from the co-recorded reference lines, which sit only at the top of each window | Band origins off by 0.03–0.05 cm⁻¹ |
| Line measurement | Isotope doublets 0.4 / 0.8 cm⁻¹ apart, impurities, etalon curving across fit windows, common Lorentz width | Lorentzian or linear-baseline fits bias areas, so f_A and T fail |
| Main-band constants | B₀, B₁, B₂ are three independent values; a B_v linear in v cannot fit them | Omitting γ_e leaves residuals of 0.01–0.03 cm⁻¹ and biases B_e, α_e and D₀ |
| Hot bands | The 2–1 and 3–1 lines are 50–80× weaker than the main lines, sit among them and among impurities, and some are blended with main lines | Without the 3–1 band, ω_e y_e and with it ω_e, ω_e x_e are undetermined; a hot line taking a blended main-band peak corrupts the whole fit |
| ω_e y_e | Fixed only by the v = 3 level, through G(1), G(2) and G(3) together | A small error in G(3) is amplified into ω_e, ω_e x_e and ω_e y_e |
| Intensities | Hot-band lower levels are populated by exp(−c₂E(1, J'')/T); the partition function is rovibrational | A rotational-only partition function or excluded hot lines bias T and f_A |

Literature values. The X constants are published HBr values, so an agent that recognises HBr and ignores the instruction could copy the 28 constant values and r_e. f_A and T exist only in these data, and the reward needs all 33 tests.

Expert time estimate: 8 hours.

## Reference solution

`solution/solve.sh` runs two stages on `/app/data` and reads nothing under `tests/`. It runs on one CPU in about 2 minutes and under 1 GB of memory.

Stage 1, `analyze_lines.py`, builds a line list and fits it:
- It fits the etalon period, then fits joint Voigt profiles in ±1 cm⁻¹ windows on a quadratic-plus-etalon baseline with a common Lorentz width; a second, low-threshold pass finds the weak lines.
- It calibrates the axis linearly from the reference lines.
- Starting constants come from the line list alone: isotope doublets, the band gap and the overtone spacing.
- The 1–0 and 2–0 bands of both isotopologues are assigned J by J with an isotopically combined (Born–Oppenheimer) model and robust outlier rejection.
- The 3–1 band is located by a grid over the v = 3 level offset (its lower level is known from 1–0). Hot lines are assigned only to peaks not taken by main-band lines, and all four bands are then fitted together.
- A line-area fit of all four bands gives T, f_A and the band constants.

Stage 2, `refine_global.py`, fits a complete model spectrum to both raw spectra by least squares. The baseline and reference-line areas are solved linearly at every step, and impurities are removed by iterative residual masking.

## Verification

`tests/test.sh` runs pytest with `--ctrf` in the separate, network-free verifier image and writes 1 to `/logs/verifier/reward.txt` only if all 33 tests pass. The tests run in this order:
- structure;
- a safe read: `O_NOFOLLOW`, regular file, not the answer key's inode;
- finiteness of every number;
- 28 constant tests (14 per isotopologue);
- r_e, f_A and T.

`tests/expected.json` holds the exact model values listed above; nothing in it comes from the solution.

Tolerances. Every tolerance is relative: |reported − true| ≤ tol × |true|. They were scored with the real verifier on the shipped data and on 8 further independent noise and impurity realizations of the same model, for two structurally different correct solvers:
- the full-profile oracle (`solve.sh`);
- the line-list solver (stage 1 alone).

The table gives, for each quantity, the largest fraction of its tolerance used over all 9 data sets and both isotopologues.

| Quantity | Relative tolerance | Absolute equivalent (¹H⁸¹Br) | Oracle worst (fraction) | Line-list worst (fraction) |
|---|---|---|---|---|
| nu0_fundamental | 2×10⁻⁷ | 5.1×10⁻⁴ cm⁻¹ | 0.23 | 0.19 |
| nu0_overtone | 1.2×10⁻⁷ | 6.0×10⁻⁴ cm⁻¹ | 0.26 | 0.27 |
| nu0_hot | 2×10⁻⁷ | 4.9×10⁻⁴ cm⁻¹ | 0.31 | 0.34 |
| B0 / B1 / B2 / B3 | 5×10⁻⁶ | 3.8–4.2×10⁻⁵ cm⁻¹ | 0.13 | 0.15 |
| B_e | 5×10⁻⁶ | 4.2×10⁻⁵ cm⁻¹ | 0.09 | 0.14 |
| D0 | 1×10⁻³ | 3.4×10⁻⁷ cm⁻¹ | 0.10 | 0.14 |
| alpha_e | 2.7×10⁻⁵ | 6.3×10⁻⁶ cm⁻¹ | 0.22 | 0.43 |
| gamma_e | 2×10⁻³ | 1.7×10⁻⁶ cm⁻¹ | 0.33 | 0.37 |
| omega_e | 2×10⁻⁶ | 5.3×10⁻³ cm⁻¹ | 0.35 | 0.32 |
| omega_e_x_e | 8×10⁻⁵ | 3.6×10⁻³ cm⁻¹ | 0.38 | 0.36 |
| omega_e_y_e | 0.3 | 8.7×10⁻⁴ cm⁻¹ | 0.35 | 0.31 |
| r_e_angstrom | 1.7×10⁻⁶ | 2.4×10⁻⁶ Å | 0.13 | 0.21 |
| fraction_A | 1.6×10⁻³ | 1.0×10⁻³ | 0.12 | 0.26 |
| T_rot_K | 2.7×10⁻³ | 2.0 K | 0.14 | 0.56 |

The new quantities (nu0_hot, B3, gamma_e, omega_e_y_e) and the two vibrational constants that now share their information with omega_e_y_e (omega_e, omega_e_x_e) have tolerances of about 2.5–3× the largest error of a correct analysis. With ω_e y_e in the model, ω_e and ω_e x_e depend on the weak 3–1 band, so their earlier tolerances (5×10⁻⁷, 1.1×10⁻⁵) would fail a correct analysis (worst 7.0×10⁻⁷ and 3.1×10⁻⁵). The other tolerances are unchanged. Both correct solvers pass on 9/9 data sets, using at most 0.38 (oracle) and 0.56 (line-list) of any tolerance. An analysis that ignores the hot bands (ω_e y_e = 0, ω_e and ω_e x_e from the 1–0 and 2–0 origins) misses ω_e by 3.1 and ω_e x_e by 3.6 tolerances and gets ω_e y_e wrong by 100 %.

| Check | Reward |
|---|---|
| Oracle, shipped data | 1 (33/33) |
| Oracle, 8 independent realizations | 1 on 8/8 |
| Line-list solver (stage 1 alone), all 9 data sets | 1 on 9/9 |
| No output (nop) | 0 |
| A required constant missing or given as a string, ω_e y_e = 0, NaN in an extra key, an Infinity value | 0 |
| T_rot off by 0.26 % (inside tolerance) / 0.4 % (outside) | 1 / 0 |
| Finite extra keys | 1 |
| Results file as a symbolic link or hard link to the answer key, a FIFO or a directory | 0 |
