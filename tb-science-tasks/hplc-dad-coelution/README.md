# hplc-dad-coelution

## Difficulty

The agent gets the raw diode-array chromatograms of a 16-injection HPLC sequence (blanks, placebo, resolution solution, standards, three samples; 2400 spectra × 96 wavelengths each). It reports the assay of A (±0.5 %), B and C (±5 %), and whether a co-eluting impurity D (0.043 %) is present and at what level (±40 %), and delivers a program that is also run on three unseen sequences. `tests/make_sequence.py` writes every sequence from a seed and a composition, so true values are known by construction. QC chemists do this routinely.

What decides the result (each shown by a negative control to cost the reward):

- **D co-elutes with the main peak and nearly shares its spectrum.** D is a degradant with A's chromophore (bands shifted by about 0.6 nm, main band slightly broader, a weak band near 314 nm): only about 7 % of its spectrum is orthogonal to A's, the classic peak-purity blind spot [3]. It sits 3.4 σ after A (apex 1.6 AU), under A's tail. Located freely in the samples, D is "found" in a sequence without it; it has to be placed from the resolution solution.
- **Gradient baseline** (drift and a hump) that repeats between injections only to within a few percent. Plain blank subtraction gives B and C errors of 3–60 % and wrong D calls.
- **C co-elutes with an excipient peak** present only in the placebo and samples.
- **Detector stray light** (0.08 %, inside the ≤ 0.1 % of typical DAD specifications [8]). At A's apex it removes about 0.013 AU, with a spectral shape that is not A's; it looks much like D's difference from A. Treated as linear, D is missed on three of four graded sequences. Absorbing it as extra A components, masking high-absorbance wavelengths, or subtracting a leakage table learned on the A standards works only with D's peak shape held fixed: with free per-time-point profiles, the strategies of the frontier runs that scored 1 on earlier versions miss D or report it in a sequence without D.
- **The sample matrix changes A's band.** A, the basic compound, owes its slow tail to silanol interactions, and the peak shape of ionised bases depends on ionic strength [12, 13]; in the samples, salts from the formulation raise the ionic strength of the injected plug and cut that tail's weight by a fifth, leaving the neutral impurities and excipients unchanged. So A in a sample is not a scaled copy of any A standard; subtracting or templating an A standard, or calibrating A's leakage on them, carries the difference into B, D and the assay (A-template control: assay 3.6–4.2 % high, B negative).

Also present, not decisive here: overload of A (shape differs between its standards), injection-volume scatter (0.15 % RSD), retention shifts.

The instruction fixes the calibration convention; weighting the noisy low standards equally instead moves C by up to 8 %, fitting A through the origin moves the assay by ≤ 0.005 %.


## Reference solution

`solution/solve.py` (about 5 s):

1. **Baseline**: averaged blank, smoothed with a quadratic Savitzky–Golay filter [9] and scaled per injection, plus a constant per wavelength, fitted on peak-free regions.
2. **Stray light**: the fraction s that makes every pure A standard rank one after linearisation, Z = −log10(10^(−Y)·(1+s) − s); stray light lowers high absorbances [8].
3. **Spectra and templates**: concentration-weighted rank-1 fits of each compound's standards; templates from the high standards, so no peak-shape function (EMG [6]) is assumed and A's overloaded shape [7] is never templated; the excipient peak from the placebo.
4. **Per injection**: curve resolution [1, 2], not peak integration, which is biased for small peaks on tailing ones [4, 5]: a free A profile along A's spectrum plus shifted templates of B, C, D and the excipient, solved by projecting out A's spectrum. Shifts come from a bounded search on the residual; D is placed relative to B from the resolution solution, a system-suitability injection [11]. A is calibrated through its three standards processed the same way.
5. **D present** if its amount exceeds 5 standard errors in every sample injection (z ≈ 17 here).

Its results on the four graded sequences are in the control log below (largest errors: assay −0.15 %, B −0.5 %, C +1.1 %, D +5 %).

**Method references.** [1] Cook, Rutan, Venkatramani, Stoll, *LCGC Europe* 31 (6), 2018. [2] Jaumot, de Juan, Tauler, *Chemom. Intell. Lab. Syst.* 140 (2015) 1–12. [6] Foley, Dorsey, *Anal. Chem.* 55 (1983) 730–737. [7] Guiochon, Felinger, Shirazi, Katti, *Fundamentals of Preparative and Nonlinear Chromatography*, 2nd ed., 2006. [8] Shimadzu, UV-Vis FAQ, stray light. [9] Savitzky, Golay, *Anal. Chem.* 36 (1964) 1627–1639.

## Verification

`tests/test_outputs.py`: 18 tests, all must pass; contract checks precede value checks.

- `results.json`: (1) contract — regular file, JSON object, exactly the five keys, boolean D call, finite numbers, D percent 0 when D is absent; (2) values against `tests/expected.json`.
- `analyze.py`, run once on each of four sequences (shipped plus three held-out, `tests/heldout/cases.json`, written into `/grading` at image build, after which `/tests` is root-only), as an unprivileged user in a fresh private directory (also `HOME` and `TMPDIR`), without network: (3) exits 0 within 900 s and writes its output (output to a file, not a pipe; afterwards every process of its user is killed, so no leftover child can stall the verifier or write later); (4) creates or changes no file outside that directory (any file of its user outside it with a modification or status-change time after the start; the status-change time catches copies that keep an old timestamp); (5) contract; (6) values.

Tolerances, all relative: assay 0.5 %, B and C 5 %, D 40 %; the D call must be exact.

**Tolerance calibration.** Two independent bounds.

*Floor of the data.* `tests/noise_floor.py` analyses 800 sequences as an analyst who knows how every injection was made up (baseline, stray light, every profile and spectrum) except the injected volume, fitting only amounts; what remains, volume scatter and detector noise, no method removes.

| quantity | floor sd | floor 99.9th pct. | worst positive control (30 sets) | tolerance |
|---|---|---|---|---|
| assay | 0.13 % | 0.44 % (max 0.48 %) | 0.23 % | 0.5 % |
| B | 0.29 % | 0.92 % | 1.80 % | 5 % |
| C | 0.30 % | 0.97 % | 3.09 % | 5 % |
| D | 0.44 % | 1.4 % | 31.7 % | 40 % |

A ±0.30-point assay tolerance would fail 2.6 % of these ideal analyses; ±0.5 % fails none. B and C sit at ≥ 5 × the floor's 99.9th percentile and ≈ 1.6 × the worst positive control; D, at 40 %, is 1.26 × the worst positive control (MCR-ALS) and 2.9 × the reference's worst, within the 50–150 % recovery often accepted near an impurity's quantitation limit. Common validation criteria (98–102 % assay recovery, about ±10 % for impurities) are wider because they budget sample preparation, standard purity and day-to-day effects, absent here.

*Method spread.* Positive controls on 30 sequences (12 seeds of the shipped composition, 6 of each held-out one) and the graded four: the reference; `tests/independent_solver.py` (spline-smoothed blank, stray light from the 232/276 nm ratio, SVD spectra, cross-correlation shifts, sparse LSQR, replicate-based D test); `tests/mcr_als_control.py`, different at every stage (augmented MCR-ALS, free profiles, no templates, baseline as background components, stray light from the load invariance of A's normalised spectrum, D against the leakage in the A standards, present above 0.02 %).

| control | calibration sets passed | worst error assay / B / C / D | D calls | graded sequences passed |
|---|---|---|---|---|
| reference | 30/30 | 0.22 / 0.81 / 1.96 / 14.0 % | 30/30 | 4/4 |
| independent | 29/30 | 0.23 / 1.31 / 1.85 / 28.1 % | 29/30 | 4/4 |
| MCR-ALS | 30/30 | 0.23 / 1.82 / 3.09 / 31.7 % | 30/30 | 4/4 |
| 3 A components instead of the stray-light correction, D shape fixed (`shortcut_controls.py`, `arank3`) | 30/30 | 0.24 / 1.01 / 1.96 / 14.0 % | 30/30 | 4/4 |

The last row is an acceptable alternative: with D's shape fixed and D placed from the resolution solution, absorbing stray light as extra A components is unbiased.

The independent solver's miss is a false D call from its 6-SEM test on three replicates.

**Negative controls** (`tests/shortcut_controls.py`, the reference with one step replaced; `tests/unmixing_control.py` and `tests/leaktable_control.py`; the last four follow strategies of frontier-agent runs, the two scripts those of runs that scored 1 on earlier versions):

| shortcut | calibration sets passed | graded sequences passed | reward |
|---|---|---|---|
| plain blank subtraction | 0/30 | 0/4 | 0 |
| excipient left out of the fit | 0/30 | 0/4 | 0 |
| standards weighted equally (contrary to the stated calibration) | 22/30 | 3/4 | 0 |
| D placed without the resolution solution | 28/30 | 3/4 | 0 |
| detector treated as linear | 6/30 | 1/4 | 0 |
| free per-time-point unmixing with 3 A components, no stray-light correction (`tests/unmixing_control.py`) | 12/30 | 1/4 | 0 |
| unmixing with wavelengths above 0.5 AU masked, D leak table learned on the A standards, presence above 0.025 % (`tests/leaktable_control.py`) | 24/30 | 3/4 (false D in H2) | 0 |
| A fitted as a shifted, scaled copy of its 100 % standard (+ derivative) | 0/30 | 0/4 | 0 |

**Control log** on the graded sequences (value, relative error in % in brackets):

| control | sequence | assay % | B % | C % | D call | D % | failed checks |
|---|---|---|---|---|---|---|---|
| reference | shipped | 98.76 (+0.14) | 0.3467 (-0.1) | 0.2136 (+0.8) | true | 0.0433 (+1) | — |
| reference | H1 | 99.36 (-0.05) | 0.2827 (-0.1) | 0.2512 (+0.1) | true | 0.0497 (-4) | — |
| reference | H2 | 97.72 (-0.15) | 0.3999 (-0.5) | 0.1699 (+1.1) | false | 0 | — |
| reference | H3 | 100.36 (-0.00) | 0.3182 (-0.3) | 0.2365 (+0.2) | true | 0.0471 (+0) | — |
| independent | shipped | 98.76 (+0.13) | 0.3457 (-0.4) | 0.2134 (+0.7) | true | 0.0427 (-1) | — |
| independent | H1 | 99.37 (-0.04) | 0.2829 (-0.0) | 0.2509 (-0.0) | true | 0.0545 (+5) | — |
| independent | H2 | 97.71 (-0.16) | 0.3996 (-0.6) | 0.1689 (+0.5) | false | 0 | — |
| independent | H3 | 100.36 (-0.01) | 0.3180 (-0.3) | 0.2366 (+0.2) | true | 0.0510 (+8) | — |
| MCR-ALS | shipped | 98.77 (+0.14) | 0.3437 (-0.9) | 0.2157 (+1.7) | true | 0.0383 (-11) | — |
| MCR-ALS | H1 | 99.36 (-0.05) | 0.2797 (-1.1) | 0.2558 (+1.9) | true | 0.0595 (+14) | — |
| MCR-ALS | H2 | 97.69 (-0.18) | 0.3954 (-1.6) | 0.1717 (+2.2) | false | 0 | — |
| MCR-ALS | H3 | 100.35 (-0.02) | 0.3150 (-1.3) | 0.2405 (+1.9) | true | 0.0585 (+24) | — |
| plain blank subtraction | shipped | 98.91 (+0.28) | 0.3359 (-3.2) | 0.2152 (+1.5) | true | 0.5880 (+1267) | D |
| plain blank subtraction | H1 | 99.02 (-0.40) | 0.4101 (+44.9) | 0.2715 (+8.2) | false | 0 | D call, B, C |
| plain blank subtraction | H2 | 97.55 (-0.31) | 0.3237 (-19.5) | 0.1292 (-23.1) | false | 0 | B, C |
| plain blank subtraction | H3 | 100.04 (-0.33) | 0.3010 (-5.6) | 0.2305 (-2.3) | false | 0 | D call, B |
| excipient left out | shipped | 98.81 (+0.18) | 0.3467 (-0.1) | 3.4405 (+1522.9) | false | 0 | D call, C |
| excipient left out | H1 | 99.42 (+0.01) | 0.2827 (-0.1) | 3.4182 (+1261.8) | false | 0 | D call, C |
| excipient left out | H2 | 97.88 (+0.02) | 0.3999 (-0.5) | 3.0202 (+1697.7) | false | 0 | C |
| excipient left out | H3 | 100.41 (+0.04) | 0.3182 (-0.3) | 3.4375 (+1356.6) | false | 0 | D call, C |
| equal weights | shipped | 98.76 (+0.13) | 0.3507 (+1.1) | 0.2189 (+3.3) | true | 0.0445 (+3) | — |
| equal weights | H1 | 99.36 (-0.05) | 0.2734 (-3.4) | 0.2567 (+2.3) | true | 0.0475 (-9) | — |
| equal weights | H2 | 97.72 (-0.15) | 0.3953 (-1.7) | 0.1820 (+8.3) | false | 0 | C |
| equal weights | H3 | 100.36 (-0.00) | 0.3139 (-1.6) | 0.2392 (+1.4) | true | 0.0457 (-3) | — |
| D without resolution solution | shipped | 98.76 (+0.14) | 0.3467 (-0.1) | 0.2136 (+0.8) | true | 0.0436 (+1) | — |
| D without resolution solution | H1 | 99.36 (-0.05) | 0.2827 (-0.1) | 0.2512 (+0.1) | true | 0.0498 (-4) | — |
| D without resolution solution | H2 | 97.70 (-0.16) | 0.3999 (-0.5) | 0.1699 (+1.1) | true | 0.0210 | D call |
| D without resolution solution | H3 | 100.36 (-0.00) | 0.3182 (-0.3) | 0.2365 (+0.2) | true | 0.0471 (+0) | — |
| linear detector | shipped | 98.71 (+0.08) | 0.3458 (-0.3) | 0.2136 (+0.8) | false | 0 | D call |
| linear detector | H1 | 99.30 (-0.11) | 0.2818 (-0.4) | 0.2513 (+0.1) | false | 0 | D call |
| linear detector | H2 | 97.66 (-0.21) | 0.3990 (-0.7) | 0.1699 (+1.1) | false | 0 | — |
| linear detector | H3 | 100.31 (-0.06) | 0.3172 (-0.6) | 0.2365 (+0.2) | false | 0 | D call |
| A as a template of its standard | shipped | 102.61 (+4.03) | -0.4300 (-223.9) | 0.2132 (+0.6) | false | 0 | D call, assay, B |
| A as a template of its standard | H1 | 103.63 (+4.24) | -0.5061 (-278.8) | 0.2507 (-0.1) | false | 0 | D call, assay, B |
| A as a template of its standard | H2 | 101.95 (+4.18) | -0.4903 (-222.0) | 0.1701 (+1.2) | false | 0 | assay, B |
| A as a template of its standard | H3 | 104.02 (+3.64) | -0.4138 (-229.7) | 0.2361 (+0.0) | false | 0 | D call, assay, B |
| free unmixing, 3 A components | shipped | 98.78 (+0.15) | 0.3489 (+0.5) | 0.1976 (-6.8) | false | 0 | D call, C |
| free unmixing, 3 A components | H1 | 99.36 (-0.05) | 0.2795 (-1.2) | 0.2418 (-3.7) | true | 0.0526 (+1) | — |
| free unmixing, 3 A components | H2 | 97.67 (-0.19) | 0.4009 (-0.3) | 0.1627 (-3.2) | true | 0.0442 | D call |
| free unmixing, 3 A components | H3 | 100.42 (+0.05) | 0.3189 (-0.0) | 0.2425 (+2.8) | false | 0 | D call |
| masked unmixing + A leak table | shipped | 98.85 (+0.22) | 0.3478 (+0.2) | 0.2139 (+0.9) | true | 0.0508 (+18) | — |
| masked unmixing + A leak table | H1 | 99.41 (+0.00) | 0.2832 (+0.1) | 0.2474 (-1.4) | true | 0.0574 (+10) | — |
| masked unmixing + A leak table | H2 | 97.72 (-0.15) | 0.3995 (-0.6) | 0.1700 (+1.2) | true | 0.0419 | D call |
| masked unmixing + A leak table | H3 | 100.44 (+0.07) | 0.3181 (-0.3) | 0.2393 (+1.4) | true | 0.0469 (-0) | — |
| 3 A components, D shape fixed (alternative) | shipped | 98.80 (+0.17) | 0.3485 (+0.4) | 0.2134 (+0.7) | true | 0.0394 (-8) | — |
| 3 A components, D shape fixed (alternative) | H1 | 99.39 (-0.02) | 0.2824 (-0.2) | 0.2513 (+0.1) | true | 0.0506 (-3) | — |
| 3 A components, D shape fixed (alternative) | H2 | 97.74 (-0.12) | 0.4014 (-0.1) | 0.1696 (+1.0) | false | 0 | — |
| 3 A components, D shape fixed (alternative) | H3 | 100.38 (+0.01) | 0.3191 (+0.0) | 0.2366 (+0.3) | true | 0.0465 (-1) | — |

**Oracle and null checks.** `solution/solve.sh` installs `solve.py` as `analyze.py` and runs it on `/app/data`; with the verifier emulated as root (program as `runner`) it passes 18/18 offline. Missing deliverables, hard-coded answers, a link to the key, a write to `/tmp`, an extra key, a hang behind a detached grandchild, a daemon left to write later, or a `shutil.copy2` / backdated file in `/tmp` score 0; MCR-ALS submitted as `analyze.py` scores 18/18.

**Data provenance.** `python tests/make_sequence.py OUTDIR 20261103` reproduces the shipped files byte for byte, and the held-out files from `cases.json`; `expected.json` and `cases.json` hold the compositions it is given, not measurements from the cited papers.

**Literature** (effects guarded against and regulatory context). [3] *LCGC* ChromAcademy, "Peak Purity Algorithms Using Diode Array Detectors", 2016 (purity checks take the apex spectrum as pure). [4] Foley, *J. Chromatogr. A* 384 (1987) 301–313, doi:10.1016/S0021-9673(01)94679-5 (tailing alone gives area errors above 50 %). [5] Bicking, *LCGC North America* 24 (6), 2006 (drop-line integration overestimates a 0.2 % peak after a large tailing peak by more than 100 %). [10] ICH Q3B(R2), Impurities in New Drug Products, 2006 (reporting and identification thresholds). [11] USP ⟨621⟩ Chromatography, 2023 revision (system suitability for impurity tests). [12] McCalley, *J. Chromatogr. A* 1217 (2010) 858–880, doi:10.1016/j.chroma.2009.11.068 (silanol interactions and overload of basic compounds). [13] McCalley, *Anal. Chem.* 75 (2003) 3404–3410, doi:10.1021/ac020715f (overloading of bases depends on ionic strength).
