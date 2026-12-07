# spr-fragment-kinetics

## Difficulty

The agent receives the raw two-channel sensorgrams of a complete small-molecule kinetics run on a Biacore-class instrument: 16 solvent-correction cycles, 6 blanks, 5 control-compound injections and an 8-point concentration series of a fragment at each of two flow rates. It must report ka, kd and KD and deliver a program that does the same for three unseen runs. The instruction states the instrument layout (Fc1 reference upstream of Fc2), the chemistry (1:1, no binding to the reference; each recorded cycle ends before dissociation is complete and is followed by an unrecorded regeneration, so every cycle starts from a surface free of bound compound), that the sample DMSO content is not exactly that of the running buffer, that the surface activity may decline, that both flow cells are still settling from the regeneration when a cycle starts, and the output contract. How to process sensorgrams is standard practice and is not stated (Myszka 1999; Frostell-Karlsson et al. 2000; Myszka et al. 1998). The run follows the usual design for kinetics: a two-fold concentration series, blanks spaced through the run, and two flow rates to expose mass transport (Karlsson and Fält 1997).

People who do this work are biophysicists and medicinal chemists who characterise fragment hits in drug discovery.

Each of the following effects is needed, and leaving any one out fails the task (errors on the four graded sets, see Verification):

- **Excluded volume and DMSO mismatch (solvent correction).** The samples' DMSO content scatters by 0.04–0.06 % around 2.00 %, a bulk shift of about ±50–70 RU at roughly 1200 RU per 1 % DMSO (Cytiva, Biacore help: *Solvent correction*), while the fragment's binding signal is 10–50 RU. The protein on Fc2 excludes 6–10 % of the probed volume and the calibration curve is curved, so plain reference subtraction leaves an error of several RU in every cycle. The solvent-correction cycles define the curve; their design, 1.5–2.8 % DMSO around a 2 % running buffer and repeated at the start and end of the run, follows the standard procedure (Cytiva, *Solvent correction procedure*; Cytiva procedures CY15002 and CY15003). A straight-line curve is not good enough.
- **Matrix response (double referencing).** Every injection, buffer included, gives a −2.5 to −4 RU response on Fc2 with a 14–24 s onset and a 30–50 s recovery, shaped like slow binding. Only the blank cycles remove it.
- **Mass transport.** The transport-limitation number ka·Rmax/kt is 1.2–2.6 at 30 µL/min. A plain 1:1 Langmuir fit underestimates ka and kd by 30–50 %. The two flow rates make the two-compartment model identifiable (Myszka et al. 1998; Schuck and Minton 1996).
- **Activity loss.** The protein loses 1.2–1.8 % of its activity per 4-min cycle (40–55 % over the run). The control-compound plateaus measure this; a single global Rmax biases ka and KD.
- **Post-regeneration settling.** Each cycle starts while both surfaces are still relaxing after the regeneration: an exponential with a time constant of 40–80 s and an amplitude of 1–8 RU on Fc1 that differs from cycle to cycle. The protein layer on Fc2 settles 2.0–3.2 times as much, so reference subtraction leaves 1–18 RU of curved baseline that overlaps the dissociation phase. Fc1, which carries no binding, shows the settling directly, and the blank cycles give the Fc2/Fc1 ratio. A straight-line drift term cannot absorb it and biases ka and kd by up to 25 %.
- **Flow path.** The sample front reaches Fc2 about 0.15–0.7 s after Fc1 and is dispersed over about 0.3–1.3 s. Point-by-point subtraction of the unaligned Fc1 trace produces spikes at the injection edges. These must be modelled or excluded from the fit.

Expert time estimate: 6 hours.

## Reference solution

`solution/analyze.py` (about 225 lines, about 15 s per data set on one core).

1. **Timing and settling.** For each flow rate, all Fc1 traces are fitted together as a dispersed sample plug (front arrival time and first-order rise time shared, amplitude per cycle) plus an exponential settling term (time constant shared, amplitude per cycle) and a linear baseline per cycle. Settling and baseline are common to both cells and are also removed from Fc2.
2. **Solvent correction.** The plateau of Fc2 − Fc1 is plotted against the Fc1 plateau over the 16 solvent cycles and fitted with a quadratic (Frostell-Karlsson et al. 2000). The inter-cell delay is fitted on the solvent cycles after subtracting the cycle closest to zero bulk, which cancels the matrix response, and is scaled by 1/flow to the other flow rate. The bulk on Fc2 of each cycle is then predicted from its aligned Fc1 plug.
3. **Extra settling on Fc2.** Differences between blank cycles at the same flow rate cancel their matrix responses and leave (k − 1) times the difference of their Fc1 settling terms; k − 1 is the least-squares slope. That term is removed from every cycle, which is then re-zeroed on its pre-injection baseline.
4. **Double referencing.** The mean corrected blank trace at each flow rate is subtracted (Myszka 1999).
5. **Activity.** The log of the control-compound plateaus is fitted as a linear function of cycle number.
6. **Global kinetic fit.** The 16 analyte cycles are fitted with 1:1 binding and two-compartment mass transport. The transport coefficient scales as flow^(1/3) (Sjölander and Urbaniczky 1991). The model is driven by the measured concentration profile at Fc2, integrated with fixed-step RK4. Rmax per cycle comes from step 5. The Fc2/Fc1 settling ratio is refined as one further global parameter. An offset and a drift per cycle are solved linearly (variable projection; Golub and Pereyra 1973).

Over 12 calibration sets the worst errors are ka 1.2 %, kd 0.6 % and KD 1.5 %. Numerics use NumPy (Harris et al. 2020) and SciPy (Virtanen et al. 2020).

## Verification

`tests/test_outputs.py` has five tests:

1. **`test_results_json`** reads `/app/output/results.json` without following links (a regular file inside `/app/output`, under 1 MiB, not a link to the answer file), checks for exactly three finite, positive numeric keys, checks that `KD_nM` equals 10⁹ · kd/ka of the same output within 0.2 %, then compares each value with the truth.
2. **`test_program[shipped|H1|H2|H3]`** first check that the analysis interpreter `/opt/analysis-env` offers numpy, scipy, pandas and matplotlib and none of pytest, pytest-json-ctrf, pip or setuptools. `analyze.py` and any `.py` files next to it are then copied to a fresh directory and run as the unprivileged user `runner`, with the stated environment and a 900 s limit, on world-readable copies of the graded sets in `/grading`. Before each run the verifier lists, as `runner`, every path that user can write to outside the working directory (`find / -writable`; character devices and links excepted). On the container's own filesystem and in the standard temporary directories (`/tmp`, `/var/tmp`, `/dev/shm`, `/run/lock`, `/dev/mqueue`) it removes that write access for the duration of the run, so a write there, even to a file that would be deleted again, fails with a permission error; anything there whose permissions cannot be changed is snapshotted (times, size, directory entries) and compared after the run. Writable directories on separate mounts, which the harness uses for its own logs and may write to during the run, are left unchanged and are added to the ownership check below. Afterwards every `runner` process is killed, the snapshot is compared, the original permissions are restored, a `find -user runner -cnewer marker` over the container's filesystem, the temporary directories and those separate mounts must find nothing outside the working directory, and the output is scored like `results.json`.

The graded sets are packed as `tests/cases/case_<set>.json` and unpacked into `/grading` at image build by `tests/stage_cases.py`. That script also checks that the shipped copy is byte-identical to `environment/data` (SHA-256 in `tests/shipped_sha256.txt`). `/tests`, which holds the true values in `tests/expected.json`, is root-only and never in the agent image. The held-out sets differ in every rate constant, capacity, activity loss, transport coefficient, solvent curve, flow-path constant, matrix response, settling, DMSO scatter, drift and noise. The reward is 1 only if all five tests pass.

**Independent expected values.** The true values are the defining constants of each data set, stored in `tests/expected.json`. `tests/build_cases.py` (`--all TASK_DIR` rebuilds every set) integrates the two-compartment equations with RK4 at 0.01 s for each cycle and samples the result at 5 Hz. `tests/independent_solver.py` is a structurally different correct method:

- It uses no parametric plug shape. The concentration profile is the least-squares average of the bulk-normalised Fc1 traces, shifted by an inter-cell delay fitted on the solvent cycles.
- The solvent-correction curve is cubic.
- Each cycle is double-referenced with its nearest blank.
- Activity is interpolated linearly between control plateaus.
- The settling time constant comes from a grid search on the parts of the Fc1 traces without sample, and the Fc2/Fc1 ratio from blank pairs on those same parts, refined in the kinetic fit.
- The kinetic fit uses adaptive Runge–Kutta (`solve_ivp`) with a free transport coefficient per flow rate.

Its worst errors over the 12 calibration sets are ka 3.1 %, kd 1.3 % and KD 2.3 %; on the four graded sets they are ka 1.0 %, kd 0.8 % and KD 1.0 % (reference: 0.7 %, 0.7 %, 0.7 %). Both solvers score reward 1 on all four graded sets.

**KD consistency (±0.2 %).** KD is defined from the program's own ka and kd, so the only legitimate difference between the reported KD and 10⁹ · kd/ka is rounding of the printed numbers. Rounding each of the three values to 4 significant figures changes the ratio by at most 3 × 0.05 % = 0.15 %, and double-precision JSON output by about 10⁻¹⁶. A 0.2 % allowance accepts all such rounding. It is 30 times smaller than the 6 % accuracy band, so it cannot let an inconsistent set of constants pass: ka 1.05×, kd 0.95× and KD 1.05× the true values is 16 % inconsistent and fails.

**Tolerances (±6 % relative on ka, kd and KD).** The tolerances follow from what an SPR kinetic experiment can deliver, not from this task's noise. In a high-resolution study of a sulfonamide fragment binding carbonic anhydrase II, replicate experiments gave ka (4.8 ± 0.2) × 10⁴ M⁻¹ s⁻¹ and kd 0.0365 ± 0.0006 s⁻¹, a relative SD of about 4 % and 2 % (Day et al. 2002). ±6 % is 1.5–4 times that SD. The much wider spread between laboratories in multi-user studies, roughly ±50 % for ka and kd (Cannon et al. 2004; Papalia et al. 2006), reflects differences in surface preparation and instrument condition between experiments, not the reduction of one data set, so it is not used here. The noise floor here is far lower: across 10 replicate data sets of one interaction, differing in noise, drift and DMSO scatter, the reference's SD is 1.0 % (ka), 0.9 % (kd) and 0.3 % (KD). The worst error of a correct method (3.1 %) is about half the tolerance, which leaves room for other defensible reductions: Biacore-style point-by-point solvent correction with the injection edges excluded stays within 3.5 %.

Shortcuts on the four graded sets (range of |error| over the sets, tolerance 6 %). Every shortcut fails on at least one set; each changes only the named step of the reference.

| reduction | ka | kd | KD | sets failed |
|---|---|---|---|---|
| reference / independent solver | 0.0–0.7 % / 0.2–1.0 % | 0.1–0.7 % / 0.0–0.8 % | 0.0–0.7 % / 0.1–1.0 % | 0 / 0 |
| straight-line drift instead of settling | 3.0–25 % | 4.2–16 % | 0.3–10 % | 2 |
| same, Biacore-style (unaligned solvent correction, edges excluded) | 2.9–13 % | 2.9–6.6 % | 0.0–6.0 % | 2 |
| plain 1:1 Langmuir (no mass transport) | 35–45 % | 29–37 % | 7.0–26 % | 4 |
| no solvent correction (aligned Fc2 − Fc1) | 0.2 % to fit divergence | 18 % to fit divergence | 0.6–27 % | 4 |
| linear instead of curved solvent-correction curve | 1.3–25 % | 1.6–26 % | 0.4–3.0 % | 2 |
| no double referencing | 4.6–31 % | 12–41 % | 12–35 % | 4 |
| one global Rmax (activity loss ignored) | 3.5–10 % | 0.6–6.1 % | 2.7–9.8 % | 4 |
| point-by-point Fc2 − Fc1, no alignment (spikes kept) | 0.3 % to fit divergence | 13 % to fit divergence | 0.4–17 % | 4 |
| square injection pulse at the valve times | 3.6–34 % | 4.6–16 % | 1.0–27 % | 3 |
| Biacore-style with settling, global Rmax | 0.3–3.9 % | 2.2–5.4 % | 3.0–8.6 % | 2 |
| Biacore-style with settling and activity correction (a correct alternative) | 0.8–3.5 % | 0.6–2.3 % | 0.4–3.0 % | 0 |

**Harness checks.**

- **Oracle.** `solve.sh` followed by `tests/test.sh` gives reward 1 (all five tests, about 80 s).
- **Nop.** With no outputs, all five tests fail.
- **Rejection.** A program that writes the shipped answer and also writes `/tmp/leak.txt` fails all four program tests, and so does one that creates `/tmp/leak.txt` and deletes it again before exiting (the write is refused with a permission error). A `results.json` with ka at 1.05×, kd at 0.95× and KD at 1.05× the true values (each inside 6 %, but KD 16 % away from kd/ka) fails the consistency check.

The solution makes no network calls and reads only `/app/data`.

**References.**
- Cannon, M. J., Papalia, G. A., Navratilova, I., et al. (2004). Comparative analyses of a small molecule/enzyme interaction by multiple users of Biacore technology. *Anal. Biochem.* 330, 98–113.
- Cytiva. Biacore software help: *Solvent correction* and *Solvent correction procedure*. https://info.cytivalifesciences.com/Biacore-help-files_Solvent-correction.html and https://info.cytivalifesciences.com/Biacore-help-files_Solvent-correction-procedure.html
- Cytiva (2020). *Preparation of 4-point solvent correction and samples for binding assay in 2 % DMSO*, procedure CY15002, and *in 5 % DMSO*, procedure CY15003. Cytiva also publishes *Buffer and sample preparation for Biacore direct binding assay in 2 % DMSO* (8-point solvent correction from 1.5 % and 2.8 % DMSO stocks).
- Day, Y. S. N., Baird, C. L., Rich, R. L. and Myszka, D. G. (2002). Direct comparison of binding equilibrium, thermodynamic, and rate constants determined by surface- and solution-based biophysical methods. *Protein Sci.* 11, 1017–1025.
- Frostell-Karlsson, Å., Remaeus, A., Roos, H., Andersson, K., Borg, P., Hämäläinen, M. and Karlsson, R. (2000). Biosensor analysis of the interaction between immobilized human serum albumin and drug compounds for prediction of human serum albumin binding levels. *J. Med. Chem.* 43, 1986–1992.
- Golub, G. H. and Pereyra, V. (1973). The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. *SIAM J. Numer. Anal.* 10, 413–432.
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature* 585, 357–362.
- Karlsson, R. and Fält, A. (1997). Experimental design for kinetic analysis of protein–protein interactions with surface plasmon resonance biosensors. *J. Immunol. Methods* 200, 121–133.
- Myszka, D. G. (1999). Improving biosensor analysis. *J. Mol. Recognit.* 12, 279–284.
- Myszka, D. G., He, X., Dembo, M., Morton, T. A. and Goldstein, B. (1998). Extending the range of rate constants available from BIACORE: interpreting mass transport-influenced binding data. *Biophys. J.* 75, 583–594.
- Papalia, G. A., Leavitt, S., Bynum, M. A., et al. (2006). Comparative analysis of 10 small molecules binding to carbonic anhydrase II by different investigators using Biacore technology. *Anal. Biochem.* 359, 94–105.
- Schuck, P. and Minton, A. P. (1996). Analysis of mass transport-limited binding kinetics in evanescent wave biosensors. *Anal. Biochem.* 240, 262–272.
- Sjölander, S. and Urbaniczky, C. (1991). Integrated fluid handling system for biomolecular interaction analysis. *Anal. Chem.* 63, 2338–2345.
- Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* 17, 261–272.
