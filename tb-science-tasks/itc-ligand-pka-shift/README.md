# itc-ligand-pka-shift

## Difficulty

This task extends `itc-proton-linkage` from one pH to a pH series, following the experimental design of Winiewska-Szajewska et al. (2022). That study measured 5,6-dibromobenzotriazole, a ligand with a near-neutral pKa, binding to the catalytic subunit of human protein kinase CK2. It used ITC over pH 6.5–8.7 in buffers of different ionisation enthalpy. It found that binding lowers the ligand's pKa (from about 7.0 free to about 6.1 bound), so the complex keeps the anionic ligand and protons are released on binding at low pH.

The agent receives twenty raw ITC traces: a titration and a ligand-into-buffer blank at pH 6.5, 7.0, 7.5, 8.0 and 8.5, in two buffers per pH. It must report the dissociation constant and enthalpy of the anionic ligand's complex, and the pKa of the ligand free and bound. It also delivers a program that does the same for three unseen protein variants.

The instruction states:
- the chemistry: one ionisable ligand group with fast proton exchange, no protein group changing protonation, unknown protonation enthalpies, an unknown inactive protein fraction, and a non-binding ligand dimer;
- the cell geometry and the heater calibration;
- the output contract.

It does not describe how to turn power traces into heats or how to link pH and buffer to the observed constants. Both are standard practice: Wiseman et al. 1989; Freire, Mayorga and Straume 1990; Baker and Murphy 1996; Keller et al. 2012.

The data are synthetic: a forward model of a power-compensation calorimeter with invented constants. The buffer ionisation enthalpies and pKa values are those of Goldberg, Kishore and Lennen (2002). People who do this work are biophysical chemists characterising inhibitor binding, for example to protein kinases in drug discovery.

Unstated effects, each fatal alone. The table shows results on the four graded sets with the real tolerances; all shortcuts are computed on the reference heats except where the shortcut itself changes the integration.

| reduction | Kd_anion | dH_anion (kcal/mol) | pKa_free | pKa_bound | sets failed | reward |
|---|---|---|---|---|---|---|
| reference / independent solver (worst of 12 sets) | 0.8 % / 1.8 % | 0.023 / 0.036 | 0.005 / 0.014 | 0.022 / 0.041 | 0/4 / 0/4 | 1 / 1 |
| factory DP scale, heater pulses ignored | −10.4 % to +9.1 % | −0.62 to +0.12 | −0.13 to +0.46 | −0.42 to +0.84 | 4/4 | 0 |
| window integration, baseline between pre-injection levels | −1.1 % to +17.4 % | +0.82 to +1.44 | −0.09 to +0.05 | +0.06 to +0.20 | 4/4 | 0 |
| single-exponential instrument response | +1.2 % to +9.7 % | +0.38 to +0.53 | −0.04 to +0.05 | +0.07 to +0.19 | 4/4 | 0 |
| no displacement correction (overfilled cell) | −5.7 % to −4.9 % | −0.00 to +0.01 | −0.01 to +0.01 | −0.01 to +0.04 | 4/4 | 0 |
| blank subtracted point by point, dimer not modelled | +4.5 % to +10.7 % | −0.10 to −0.06 | +0.00 to +0.07 | −0.01 to +0.19 | 4/4 | 0 |
| buffer ionisation enthalpy left out of the linkage | +1.9 % to +39.2 % | −0.90 to −0.22 | −0.15 to +0.30 | −1.09 to −0.37 | 4/4 | 0 |

- **Linkage across pH and buffer.** The apparent Kd at each pH is Kd_anion·(1 + 10^(pKa_free − pH))/(1 + 10^(pKa_bound − pH)). The observed enthalpy is dH_anion + θ_bound·dHp_bound − θ_free·dHp_free + (θ_bound − θ_free)·dH_ion(buffer), where θ is the protonated fraction.
  - Dropping the buffer term misreads the protons released at low pH as intrinsic enthalpy. That puts both pKa values and the enthalpy far off.
  - The two buffers at each pH are what separate the protonation enthalpies from the proton count, as in Baker and Murphy (1996).
- **Instrument response.** Injections are spaced 110 s apart while the slow response time constant is 28–40 s, so 5–7 % of each peak is still coming out when the next injection starts. The response is two-exponential; a single exponential fitted to the heater pulses misattributes the tail.
- **Gain.** The factory DP scale is off by 5–12 % in either direction, differently in every run. Only the heater pulses set it.
- **Overfilled cell.** 38.4 µL is injected into 200 µL; ignoring displacement biases Kd.
- **Ligand dimerisation.** About half the syringe ligand is dimeric, so blank heats are large, endothermic and fall through the titration. In a titration the free ligand stays near zero until saturation, so the blank is not a valid point-by-point background; the dimer must be modelled jointly with binding.
  - Self-association of halogenated benzotriazoles is a documented source of ITC bias on CK2. Winiewska, Bugajska and Poznański (2017) found ITC affinities about 10-fold too weak when concentrated ligand (nano)aggregates decayed on injection.

## Reference solution

`solution/analyze.py` (about 230 lines; about 105 s per data set on one core, inside the 900 s limit).

1. **Per-run time-domain fit.** The trace is modelled as a cubic B-spline baseline (knots every 200 s) plus the three heater pulses and the 20 injections, each convolved with a two-exponential instrument response. Injections also pass a single-exponential mixing stage. Pulse and injection amplitudes and the spline are linear and solved by least squares inside a nonlinear fit of the four time constants and weights (variable projection; Golub and Pereyra 1973). The convolution model of the calorimeter response follows Tian (1923). The heater amplitude is the DP gain, so the heats are in true µcal and the overlapping tails go to the right injection.
2. **Global isotherm fit.** All 20 × 19 heats (first 0.4 µL injection dropped, its volume kept) are fitted together.
   - **Cell model.** The exact overfilled-cell dilution (P = P0·e^(−v/V0), Lt = Ls·(1 − e^(−v/V0))) and the enthalpy balance dQ = V0·dh + (h − h_syringe)·dv, with the trapezoid rule per injection. This is the continuous form of the displaced-volume correction in the standard single-site model (Wiseman et al. 1989; MicroCal ITC Data Analysis in Origin tutorial guide).
   - **Equilibria.** P + L ⇌ PL at the apparent Kd and 2L ⇌ D (only monomer binds; dimer dissociation measured by ITC dilution as in Burrows et al. 1994).
   - **Other terms.** A heat per injected µL and one active fraction per titration.
   - **Linkage model.** Six parameters: ln Kd_anion, dH_anion, pKa_free, pKa_bound and the two protonation enthalpies (Baker and Murphy 1996; Winiewska-Szajewska et al. 2022), with the ionisation enthalpies from `buffers.csv` (Goldberg, Kishore and Lennen 2002). Twelve starting points are used.

Worst errors over 12 sets (8 calibration sets and the 4 graded sets): Kd_anion 0.8 %, dH_anion 0.023 kcal/mol, pKa_free 0.005, pKa_bound 0.022. Numerics use NumPy (Harris et al. 2020) and SciPy (Virtanen et al. 2020).

## Verification

`tests/test_outputs.py` has five tests:

1. **`test_results_json`** reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file inside `/app/output` that is not a link to the answer file, then checks exactly four finite numeric keys, a positive Kd and the tolerances. Files over 1 MiB are refused as a guard against special or runaway files; a valid output is about 150 bytes, so the cap leaves headroom of almost four orders of magnitude.
2. **`test_program[shipped|H1|H2|H3]`** work as follows:
   - **Interpreter check.** The analysis interpreter `/opt/analysis-env` must offer numpy, scipy, pandas and matplotlib at the stated versions and none of pytest, pytest-json-ctrf, pip or setuptools.
   - **Isolated run.** `analyze.py`, and any other `.py` files next to it, are copied into a fresh working directory. The program runs as the unprivileged user `runner` in its own session with the stated environment and a 900 s limit, on world-readable copies of the four graded sets in `/grading`.
   - **Write restriction.** After the run every `runner` process is killed. A `find -user runner -cnewer marker` over `/`, `/tmp`, `/var/tmp`, `/dev/shm` and `/run` must find nothing outside the working directory.
   - **Scoring.** The output JSON is read with the same file checks and scored with the same tolerances.

The graded sets are packed as `tests/cases/case_<set>.json` (each maps a relative path to the file text) and unpacked into `/grading` at image build by `tests/stage_cases.py`. That script checks that the shipped copy is byte-identical to `environment/data` (SHA-256 in `tests/shipped_sha256.txt`). The true values are in `tests/expected.json`; `/tests` is root-only and never in the agent image. The held-out sets differ in all four reported quantities, the protonation enthalpies, active fractions, concentrations, gains, response constants, baselines and noise. The reward is 1 only if all five tests pass.

**Independent expected values.** The truth is known by construction from `tests/generate_data.py` (`--all TASK_DIR` rebuilds every set), not from the reference. Its forward model integrates each injection in 0.005 µL sub-steps of displacement and mixing, computes the heat as the exact enthalpy change of the cell contents at the run's apparent constants, and convolves it with the mixing stage and the two-exponential response on a 0.1 s grid.

`tests/independent_solver.py` is a structurally different correct method:
- **Gain and time constant** come from the heater pulses alone (electrical calibration, as in Freire, Mayorga and Straume 1990).
- **Heats** come from fits to the quiet part of each interval (spline baseline plus one tail amplitude per interval), with a tail correction from the Tian (1923) equation. This differs from the peak-by-peak integration of NITPIC (Keller et al. 2012) and from the reference's whole-trace fit.
- **Isotherm** uses the enthalpy balance integrated in sub-steps, fitted in stages:
  - the blanks first;
  - then each titration alone, for an apparent Kd and observed enthalpy;
  - then the pH/buffer linkage model, fitted to the ten (ln Kd_obs, dH_obs) pairs weighted by their covariances. This is the two-step route of Winiewska-Szajewska et al. (2022), whose Eq. 1 is for Kd and Eqs. 2–4 for ΔH.

Its worst errors over the same 12 sets are Kd_anion 1.8 %, dH_anion 0.036 kcal/mol, pKa_free 0.014, pKa_bound 0.041. Both solvers score reward 1 on all four graded sets.

**Tolerances.**
- **Kd_anion ±4 % (relative):** 2.3× the worst correct error.
- **dH_anion ±0.08 kcal/mol:** 2.2× the worst correct error.
- **pKa_free ±0.05:** 3.6× the worst correct error.
- **pKa_bound ±0.10:** 2.4× the worst correct error.

The pKa bounds are deliberately wider than 1.5× so the check is not finer than a pH-series ITC study supports. Winiewska-Szajewska et al. (2022) report ±0.16 and ±0.3 for the free and bound pKa from real data. No shortcut above passes because of these bounds.

**Harness checks, run locally in an equivalent root container with the staged `/grading` layout.**
- **Oracle.** `solve.sh` passes all five tests in 451 s (each program run about 110 s). The solution makes no network calls; the `docker run --network none` offline check and the Harbor oracle/nop runs still need to be repeated in Docker.
- **Nop.** With no outputs, all five tests fail.

**References.**
- Baker, B. M. and Murphy, K. P. (1996). Evaluation of linked protonation effects in protein binding reactions using isothermal titration calorimetry. *Biophys. J.* 71, 2049–2055.
- Burrows, S. D., Doyle, M. L., Murphy, K. P., et al. (1994). Determination of the monomer–dimer equilibrium of interleukin-8 reveals it is a monomer at physiological concentrations. *Biochemistry* 33, 12741–12745. doi:10.1021/bi00209a002
- Freire, E., Mayorga, O. L. and Straume, M. (1990). Isothermal titration calorimetry. *Anal. Chem.* 62, 950A–959A.
- Goldberg, R. N., Kishore, N. and Lennen, R. M. (2002). Thermodynamic quantities for the ionization reactions of buffers. *J. Phys. Chem. Ref. Data* 31, 231–370. doi:10.1063/1.1416902. Source of `buffers.csv`, as pKa and ionisation enthalpy in kJ/mol divided by 4.184:
  - phosphate 7.20 and 3.6;
  - Bis-Tris 6.48 and 28.4;
  - MOPS 7.18 and 21.1;
  - HEPES 7.56 and 20.4;
  - Tris 8.07 and 47.45;
  - Tricine 8.14 and 31.37.
- Golub, G. H. and Pereyra, V. (1973). The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. *SIAM J. Numer. Anal.* 10, 413–432.
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature* 585, 357–362.
- Keller, S., Vargas, C., Zhao, H., Piszczek, G., Brautigam, C. A. and Schuck, P. (2012). High-precision isothermal titration calorimetry with automated peak-shape analysis. *Anal. Chem.* 84, 5066–5073.
- MicroCal (Malvern Panalytical). *ITC Data Analysis in Origin: Tutorial Guide.*
- Tian, A. (1923). *J. Chim. Phys.* 20, 132.
- Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* 17, 261–272.
- Winiewska, M., Bugajska, E. and Poznański, J. (2017). ITC-derived binding affinity may be biased due to titrant (nano)-aggregation. Binding of halogenated benzotriazoles to the catalytic domain of human protein kinase CK2. *PLoS ONE* 12, e0173260. doi:10.1371/journal.pone.0173260
- Winiewska-Szajewska, M., Czapinska, H., Kaus-Drobek, M., Fricke, A., Mieczkowska, K., Dadlez, M., Bochtler, M. and Poznański, J. (2022). Competition between electrostatic interactions and halogen bonding in the protein–ligand system: structural and thermodynamic studies of 5,6-dibromobenzotriazole-hCK2α complexes. *Sci. Rep.* 12, 18964. doi:10.1038/s41598-022-23611-0
- Wiseman, T., Williston, S., Brandts, J. F. and Lin, L.-N. (1989). Rapid measurement of binding constants and heats of binding using a new titration calorimeter. *Anal. Biochem.* 179, 131–137.
