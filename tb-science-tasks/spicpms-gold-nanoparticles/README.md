# spicpms-gold-nanoparticles

## Difficulty

The agent receives one day of raw time-resolved single-particle ICP-MS records of 197Au: five ionic standards, a certified 60 nm reference suspension and a sample, each a list of ion counts per 100 µs dwell (600 000 dwells for the particle runs). It must report the particle number concentration, the number-weighted median diameter and the dissolved gold concentration of the undiluted sample, and deliver a program that does the same for three unseen days. The instruction states the measurement physics completely (Poisson particle and ion arrivals, Gaussian ion clouds, a log-normal particle-to-particle response factor, a non-paralyzable dead time, a common transport efficiency, gold in the dilution water) but not how to reduce the data.

The data are not from a real instrument: they are generated ion by ion by `tests/generate_data.py` with constants chosen for this task. This work is done by analytical chemists characterising engineered nanomaterials in consumer products and environmental waters.

The standard reduction (Pace et al. 2011; Laborda et al. 2014) thresholds the dwell series, sums each event and converts it with a transport efficiency from the reference particles. Here the sample is concentrated: 300–450 particles per second, so about a third of the ion clouds overlap. Small particles hidden under larger ones, merged events and undetected particles below the threshold bias every quantity, and their effects differ between the reference and the sample. The 60 nm reference particles also lose up to 30 % of their ions to dead time at the cloud peak. Each refinement an analyst would add fixes one symptom and leaves the others; the fit to the bulk of the data stays good throughout:

| reduction | concentration (%) | median diameter (%) | dissolved Au (%) | reward |
|---|---|---|---|---|
| reference (forward model) | ≤ 0.79 | ≤ 0.42 | ≤ 0.49 | 1 |
| independent solver | ≤ 0.74 | ≤ 0.48 | ≤ 0.16 | 1 |
| threshold and sum, no dead-time correction | −26.6 to −21.2 | +5.3 to +8.8 | +4.1 to +23.6 | 0 |
| threshold and sum, per-dwell dead time, ±2-dwell window | −16.6 to −11.2 | +2.7 to +5.8 | +9.7 to +30.7 | 0 |
| + Poisson-fit background, truncated log-normal fit | −18.1 to −15.1 | +4.2 to +5.8 | +2.5 to +5.5 | 0 |
| + Poisson coincidence correction of the count | +0.9 to +2.7 | +4.2 to +5.8 | +2.5 to +5.5 | 0 |

The last row is the most careful closed-form reduction: the count is right, but merged events and hidden small particles still push the median up by more than 4 % and leak into the dissolved background. Selecting isolated events only does not help (+2.9 to +8.1 % on the median over ten random days). Only a forward model of the whole record recovers all three.

## Reference solution

`solution/analyze.py` (about 230 lines, 3–4 minutes per day on one core):

1. Ionic standards: count rates corrected for the non-paralyzable dead time, $ r = r_o / (1 - r_o \tau) $ (Knoll 2010, ch. 4), are regressed on the added concentration to give the dissolved sensitivity and the blank rate (Pace et al. 2011).
2. A forward model of the dwell record places each particle's expected ions on 20 µs sub-bins as a Gaussian ion cloud (Olesik and Gray 2012; Hineman and Stephan 2014), adds the dissolved background, applies the dead time as $ r/(1 + r\tau) $ on the sub-bin rates and draws Poisson counts per dwell. At the true parameters it reproduces the generator's event and dwell statistics within their sampling noise.
3. Reference run: events are found with a Poisson detection threshold (Currie 1968; Laborda et al. 2014). $ K $, the spread of $ J $, the cloud width and the particle rate are fitted with Nelder–Mead (Nelder and Mead 1965), using common random numbers and a model record twice the run length, to the event-sum histogram, an event-shape statistic and the event count. The transport efficiency follows from the ionic sensitivity by the particle-size method (Pace et al. 2011).
4. Sample run: particle rate, log-normal median, geometric SD and background rate are fitted to the event-sum histogram, the event count and the low part of the dwell-count distribution. The low part separates the Poisson dissolved background from the extra dispersion of particles too small to be detected as events (Cornelis and Hassellöv 2014; Montaño et al. 2016).

## Verification

`tests/test_outputs.py` is the house verifier used in the ITC/ESZ tasks:

- **`test_results_json`** reads `/app/output/results.json` with `O_NOFOLLOW`, requires a regular file that is not a link to the answer file, then checks exactly the three keys, finite positive values and the tolerances.
- **`test_program[shipped|H1|H2|H3]`**:
  - checks that `/opt/analysis-env` holds only the four stated packages;
  - copies `analyze.py` (and sibling `.py` files) to a fresh directory;
  - runs it as user `runner` with the stated environment and a 900 s limit (four runs, at most 3600 s; `[verifier] timeout_sec = 4200`);
  - kills every `runner` process and requires that `find -user runner -cnewer marker` finds nothing outside the working directory;
  - scores the output with the same checks.

The graded days are packed in `tests/cases/case_<set>.json` and unpacked into `/grading` at image build by `tests/stage_cases.py`, which checks that the shipped copy is byte-identical to `environment/data` (SHA-256 in `tests/shipped_sha256.txt`). The true values are in `tests/expected.json`. `/tests` is root-only and never in the agent image.

**Independent expected values.** The truth is known by construction (`tests/generate_data.py --all TASK_DIR` rebuilds every set): the concentration and median come from the particles actually generated in the sample run, the dissolved value from the dissolved concentration used. `tests/independent_solver.py` differs in every fitted stage:
- weighted ionic regression;
- reference particles: only isolated events, with $ K $, the spread of $ J $ and the cloud width found by matching the mean and variance of their sums and their mean profile width to quadrature values (Gauss–Hermite over size and spread, Abramowitz and Stegun 1964, §25.4.46; dead time on a 2 µs grid);
- sample: the full dwell-count distribution, the quantity deconvolved by Cornelis and Hassellöv (2014), fitted with a forward model built on a 10 µs grid by FFT convolution (Press et al. 2007, ch. 13), with Nelder–Mead restarted from its best point until it stops improving (one graded day needed the restart).

**Tolerances.** Over 11 random days the reference's worst errors are 2.0 % (concentration), 0.46 % (median) and 1.44 % (dissolved). The independent solver, run on the four graded days, is within 0.74 %, 0.48 % and 0.16 %. The tolerances are about twice those: **concentration ±4.0 %**, **median ±1.5 %**, **dissolved ±3.0 %**. The median and dissolved tolerances are the discriminating ones: the best closed-form reduction misses the median by 2.8× its tolerance on every graded day.

**Choice of graded days.** Seeds 3 (shipped), 1, 5 and 8 were taken from the eleven days run with the reference. Every shortcut in the table fails on all four; on the twelve random days tried, the best closed-form reduction's median error was +4.2 % or more on every one.

**Checks run.** With the verifier files staged in the image layout (`/tests`, `/grading`, `/app`): the oracle passes all five tests and nop fails all five; a program that hard-codes the shipped answer and writes `/tmp/leak.txt` fails all four program tests.

## References

- Abramowitz, M. and Stegun, I.A. (1964) *Handbook of Mathematical Functions*, NBS Applied Mathematics Series 55.
- Cornelis, G. and Hassellöv, M. (2014) A signal deconvolution method to discriminate smaller nanoparticles in single particle ICP-MS. J. Anal. At. Spectrom. 29, 134–144.
- Currie, L.A. (1968) Limits for qualitative detection and quantitative determination. Anal. Chem. 40, 586–593.
- Hineman, A. and Stephan, C. (2014) Effect of dwell time on single particle inductively coupled plasma mass spectrometry data acquisition quality. J. Anal. At. Spectrom. 29, 1252–1257.
- Knoll, G.F. (2010) *Radiation Detection and Measurement*, 4th ed., Wiley.
- Laborda, F., Bolea, E. and Jiménez-Lamana, J. (2014) Single particle inductively coupled plasma mass spectrometry: a powerful tool for nanoanalysis. Anal. Chem. 86, 2270–2278.
- Montaño, M.D., Olesik, J.W., Barber, A.G., Challis, K. and Ranville, J.F. (2016) Single particle ICP-MS: advances toward routine analysis of nanomaterials. Anal. Bioanal. Chem. 408, 5053–5074.
- Nelder, J.A. and Mead, R. (1965) A simplex method for function minimization. Comput. J. 7, 308–313.
- Olesik, J.W. and Gray, P.J. (2012) Considerations for measurement of individual nanoparticles or microparticles by ICP-MS. J. Anal. At. Spectrom. 27, 1143–1155.
- Pace, H.E., Rogers, N.J., Jarolimek, C., Coleman, V.A., Higgins, C.P. and Ranville, J.F. (2011) Determining transport efficiency for the purpose of counting and sizing nanoparticles via single particle ICP-MS. Anal. Chem. 83, 9361–9369.
- Press, W.H., Teukolsky, S.A., Vetterling, W.T. and Flannery, B.P. (2007) *Numerical Recipes*, 3rd ed., Cambridge University Press.
