# itc-proton-linkage

## Difficulty

The agent receives six raw isothermal titration calorimetry (ITC) traces: one protein titration and one ligand-into-buffer blank in each of phosphate, HEPES and Tris at pH 7.40. It must report Kd, the intrinsic binding enthalpy (buffer ionisation removed) and the number of protons taken up on binding, and deliver a program that does the same for three unseen protein variants. The instruction states the chemistry (1:1 binding, unknown inactive fraction, a non-binding ligand dimer, linkage through the buffer), the cell geometry and the output contract. It does not describe how to turn power traces into heats, because that is standard practice (Wiseman et al. 1989; Freire, Mayorga and Straume 1990; Keller et al. 2012, NITPIC).

The data are synthetic: a forward model of a power-compensation calorimeter with invented constants. People who do this work are biophysical chemists characterising protein–ligand binding in drug discovery and enzymology.

Unstated effects, each fatal alone (results on the four graded sets with the real tolerances):

| reduction | Kd | dH_bind (kcal/mol) | nH | reward |
|---|---|---|---|---|
| reference / independent solver (worst of 16 sets) | 1.3 % / 4.3 % | 0.021 / 0.054 | 0.003 / 0.009 | 1 / 1 |
| factory DP scale, heater pulses ignored | −14 to +4 % | −0.21 to +0.66 | to +0.07 | 0 |
| window integration, baseline between pre-injection levels | −1 to +7 % | +0.54 to +1.45 | to −0.09 | 0 |
| single-exponential instrument response | +5 to +8 % | +0.28 to +0.65 | to −0.05 | 0 |
| no displacement correction (overfilled cell) | −5.6 to −9.3 % | +0.01 to +0.05 | < 0.003 | 0 |
| blank subtracted point by point, dimer not modelled | +4 to +16 % | −0.16 to −0.41 | < 0.012 | 0 |
| blank subtracted as a constant (mean of last 5 blank heats) | −16 to −32 % | +0.87 to +1.25 | < 0.022 | 0 |

- **Instrument response.** Injections are spaced 110 s apart while the slow response time constant is 28–40 s, so 5–7 % of each peak is still coming out when the next injection starts. The response is two-exponential; a single exponential fitted to the heater pulses misattributes the tail.
- **Gain.** The factory DP scale is off by 5–12 % in either direction. Only the heater pulses set it.
- **Overfilled cell.** 38.4 µL is injected into 200 µL; ignoring displacement biases Kd.
- **Ligand dimerisation.** About half the syringe ligand is dimeric, so blank heats are large, endothermic and fall through the titration. In a titration the free ligand stays near zero until saturation, so the blank is not a valid point-by-point background; the dimer must be modelled jointly with binding.
- **Linkage.** dH_obs = dH_bind + nH·dH_ion; Kd must be shared across buffers and the stoichiometry factor kept free per titration.

## Reference solution

`solution/analyze.py` (about 190 lines, about 25 s per data set on one core).

1. **Per-run time-domain fit.** The trace is modelled as a cubic B-spline baseline (knots every 200 s) plus the three heater pulses and the 20 injections, each convolved with a two-exponential instrument response; injections also pass a single-exponential mixing stage. Pulse and injection amplitudes and the spline are linear and solved by least squares inside a nonlinear fit of the four time constants and weights (variable projection; Golub and Pereyra 1973). The convolution model of the calorimeter response follows Tian (1923). The heater amplitude is the DP gain, so the heats are in true µcal and the overlapping tails go to the right injection.
2. **Global isotherm fit.** All 6 × 19 heats (first 0.4 µL injection dropped, its volume kept) are fitted together. The model uses the exact overfilled-cell dilution (P = P0·e^(−v/V0), Lt = Ls·(1 − e^(−v/V0))) and the enthalpy balance dQ = V0·dh + (h − h_syringe)·dv with the trapezoid rule per injection. This is the continuous form of the displaced-volume correction in the standard single-site model (Wiseman et al. 1989; MicroCal ITC Data Analysis in Origin tutorial guide). It includes P + L ⇌ PL and 2L ⇌ D (only monomer binds; dimer dissociation measured by ITC dilution as in Burrows et al. 1994), a heat per injected µL, one active fraction per titration, and dH_obs = dH_bind + nH·dH_ion with the ionisation enthalpies from `buffers.csv` (Baker and Murphy 1996; Goldberg, Kishore and Lennen 2002).

Worst errors over 12 calibration sets and the 4 graded sets: Kd 1.3 %, dH_bind 0.021 kcal/mol, nH 0.003. Numerics use NumPy (Harris et al. 2020) and SciPy (Virtanen et al. 2020).

## Verification

`tests/test_outputs.py` has five tests:

1. **`test_results_json`** reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file inside `/app/output` that is not a link to the answer file, then checks exactly three finite numeric keys, a positive Kd and the tolerances. Files over 1 MiB are refused as a guard against special or runaway files; a valid output is about 100 bytes, so the cap leaves headroom of four orders of magnitude.
2. **`test_program[shipped|H1|H2|H3]`** work as follows:
   - **Interpreter check.** The analysis interpreter `/opt/analysis-env` must offer numpy, scipy, pandas and matplotlib at the stated versions and none of pytest, pytest-json-ctrf, pip or setuptools.
   - **Isolated run.** `analyze.py`, and any other `.py` files next to it, are copied into a fresh working directory. The program runs as the unprivileged user `runner` in its own session with the stated environment and a 900 s limit, on world-readable copies of the four graded sets in `/grading`.
   - **Write restriction.** After the run every `runner` process is killed. A `find -user runner -cnewer marker` over `/`, `/tmp`, `/var/tmp`, `/dev/shm` and `/run` must find nothing outside the working directory.
   - **Scoring.** The output JSON is read with the same file checks and scored with the same tolerances.

The graded sets are packed as `tests/cases/case_<set>.json` (each maps a relative path to the file text) and unpacked into `/grading` at image build by `tests/stage_cases.py`. That script checks that the shipped copy is byte-identical to `environment/data` (SHA-256 in `tests/shipped_sha256.txt`). The true values are in `tests/expected.json`; `/tests` is root-only and never in the agent image. The held-out sets differ in Kd, enthalpy, proton number, active fractions, concentrations, gains, response constants, baselines and noise. The reward is 1 only if all five tests pass.

**Independent expected values.** The truth is known by construction from `tests/generate_data.py` (`--all TASK_DIR` rebuilds every set), not from the reference. Its forward model integrates each injection in 0.005 µL sub-steps of displacement and mixing, computes the heat as the exact enthalpy change of the cell contents, and convolves it with the mixing stage and the two-exponential response on a 0.1 s grid. `tests/independent_solver.py` is a structurally different correct method:
- **Gain and time constant** come from the heater pulses alone (electrical calibration, as in Freire, Mayorga and Straume 1990).
- **Heats** come from fits to the quiet part of each interval (spline baseline plus one tail amplitude per interval), with a tail correction from the Tian (1923) equation. This differs from the peak-by-peak integration of NITPIC (Keller et al. 2012) and from the reference's whole-trace fit.
- **Isotherm** uses the enthalpy balance integrated in sub-steps. The blanks are fitted first, each titration alone, then a joint linkage fit with the ionisation enthalpies of Goldberg, Kishore and Lennen (2002) (Baker and Murphy 1996).

Its worst errors are Kd 4.3 %, dH 0.054, nH 0.009. Both solvers score reward 1 on all four graded sets.

**Tolerances.**
- **Kd ±7 %:** 1.6× the worst correct error.
- **dH_bind ±0.10 kcal/mol:** 1.85× the worst correct error.
- **nH ±0.03:** 3.4× the worst correct error. It is deliberately wider than 1.5× so the check is not finer than a three-buffer linkage study supports (Baker and Murphy 1996); no shortcut above passes because of it.

**Harness checks, run locally in an equivalent root container with the staged `/grading` layout.**
- **Oracle.** `solve.sh` passes all five tests in 103 s. The solution makes no network calls; the `docker run --network none` offline check and the Harbor oracle/nop runs still need to be repeated in Docker.
- **Nop.** With no outputs, all five tests fail.
- **Rejection.** A program that writes the shipped answer and also writes `/tmp/leak.txt` fails all four program tests.

**References.**
- Baker, B. M. and Murphy, K. P. (1996). Evaluation of linked protonation effects in protein binding reactions using isothermal titration calorimetry. *Biophys. J.* 71, 2049–2055.
- Burrows, S. D., Doyle, M. L., Murphy, K. P., et al. (1994). Determination of the monomer–dimer equilibrium of interleukin-8 reveals it is a monomer at physiological concentrations. *Biochemistry* 33, 12741–12745. doi:10.1021/bi00209a002
- Freire, E., Mayorga, O. L. and Straume, M. (1990). Isothermal titration calorimetry. *Anal. Chem.* 62, 950A–959A.
- Goldberg, R. N., Kishore, N. and Lennen, R. M. (2002). Thermodynamic quantities for the ionization reactions of buffers. *J. Phys. Chem. Ref. Data* 31, 231–370. Source of the values in `buffers.csv`: phosphate 3.6, HEPES 20.4 and Tris 47.45 kJ/mol, converted to 0.86, 4.88 and 11.34 kcal/mol.
- Golub, G. H. and Pereyra, V. (1973). The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. *SIAM J. Numer. Anal.* 10, 413–432.
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature* 585, 357–362.
- Keller, S., Vargas, C., Zhao, H., Piszczek, G., Brautigam, C. A. and Schuck, P. (2012). High-precision isothermal titration calorimetry with automated peak-shape analysis. *Anal. Chem.* 84, 5066–5073.
- MicroCal (Malvern Panalytical). *ITC Data Analysis in Origin: Tutorial Guide.*
- Tian, A. (1923). *J. Chim. Phys.* 20, 132.
- Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* 17, 261–272.
- Wiseman, T., Williston, S., Brandts, J. F. and Lin, L.-N. (1989). Rapid measurement of binding constants and heats of binding using a new titration calorimeter. *Anal. Biochem.* 179, 131–137.
