# esz-aggregate-count

## Difficulty

The agent receives three list-mode runs from an electrical sensing zone (Coulter-principle) counter with a 100 µm aperture: the particle-free electrolyte, a dilute latex calibrant and a polymer microsphere suspension that contains single spheres and doublets. Each event gives only the threshold-crossing time, the time above threshold and the peak height. The agent must report three quantities for the undiluted suspension: the object concentration, the doublet fraction and the median diameter of the individual spheres.

The instruction states the measurement and the composition of the suspension, not how to reduce the events, because that is standard practice (ISO 13319-1:2021). At the concentration measured, about 8 % of objects share the sensing zone with another (Wales and Wilson 1961; Pisani and Thomson 1971). Pulses that overlap merge into one event, and the merged height lies between one and two singlet heights. Two singlets that pass almost together look exactly like a doublet. Events that start within the electronics' dead time after another are lost.

Counting the events in the doublet window therefore overstates the doublet fraction by 0.01–0.03 absolute, even in a suspension that has no doublets at all. Correcting only the total count with a coincidence formula leaves that bias untouched. The instrument maker's guidance that coincidence matters for size distributions only above 30–40 % correction (Beckman Coulter, Coulter Principle Short Course, ch. 2) points the other way. Off-axis passages give larger pulses (Grover et al. 1969a), which skew a naive median. The fit to the bulk of the data stays good throughout, so none of these slips is signalled by a misfit.

| reduction | concentration | doublet fraction | median diameter | reward |
|---|---|---|---|---|
| reference / independent solver (worst of 20) | 1.6 % / 1.3 % | 0.0026 / 0.0046 | 0.08 % / 0.08 % | 1 / 1 |
| events per volume, doublet window | −3.9 to −5.6 % | +0.016 to +0.029 | +0.7 to +1.0 % | 0 |
| ISO count correction, doublet window | +2.1 to +5.4 % | +0.016 to +0.029 | +0.7 to +1.0 % | 0 |
| width filter of merged pulses, then window | +2.1 to +5.4 % | +0.011 to +0.024 | +0.6 to +1.0 % | 0 |
| hard-coded results / writes to /tmp | — | — | — | 0 / 0 |

## Reference solution

`solution/analyze.py` derives every instrument property from the data, following the electrical sensing zone principle (Coulter 1953, US Patent 2,656,508) and ISO 13319-1:2021.

**Calibration and instrument constants.**
- The calibrant's smoothed modal height gives the volume-to-height constant, using its certified modal diameter (ISO 13319-1:2021, microsphere calibration, cl. 8.11.2).
- The calibrant heights divided by their mode form the empirical response kernel, which carries the off-axis tail (Grover et al. 1969a, Biophys. J. 9, 1398, doi:10.1016/S0006-3495(69)86461-1; 1969b, Biophys. J. 9, 1415, doi:10.1016/S0006-3495(69)86462-3).
- The pulse duration comes from isolated events through $w = \tau[1 - (2/\pi)\arcsin\sqrt{h_t/h}]$ for sin² pulses.
- The dead time comes from the lower edge of the event-gap distribution.

**Model and fit.** A forward model of the pulse train has:
- Poisson arrivals of singlets and doublets with log-normal sphere diameters;
- debris drawn from the electrolyte run;
- summation of overlapping pulses, the threshold and the dead time (Wales and Wilson 1961, Rev. Sci. Instrum.; Pisani and Thomson 1971, J. Phys. E 4, 359; ISO 13319-1:2021, cl. 6.3, effect of coincident particle passage).

It is fitted to the sample's height histogram and total event count with common random numbers and a Nelder–Mead search. The doublet fraction, which may be zero, is then refined on a grid and the fit polished once more. The fitted arrival rate divided by the flow rate (metered volume / analysis time), times the dilution, gives the concentration. The program runs in about two minutes.

## Verification

`tests/heldout/build.py` runs at verifier-image build with the pinned interpreter.
- It rebuilds the shipped measurement and asserts that its SHA-256 digest equals that of `environment/data`.
- It then builds three held-out measurements of other suspensions on other days:

| lot | concentration (per mL) | doublet fraction | median diameter (µm) |
|---|---|---|---|
| H1 | 2.12 × 10⁸ | none | 2.86 |
| H2 | 1.31 × 10⁸ | 0.055 | 3.21 |
| H3 | 1.66 × 10⁸ | 0.020 | 2.94 |

- These lots have their own calibration constants, pulse durations and debris rates.
- Raw files go to `/grading/<lot>/data` (the shipped measurement also to `/app/data`), and the known concentration, doublet fraction and median diameter go to root-only `/grading/truth`.

`test_outputs.py` has five checks.
- `test_results_json` reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file inside `/app/output` that is not an answer file, exactly the three keys, finite numbers, and agreement with the shipped values.
- `test_program[lot]` runs the submitted `analyze.py` on each of the four measurements, reading the shipped one from `/app/data`:
  - Each run happens in a private working directory owned by user `runner`, with `HOME` and `TMPDIR` inside it, in its own session.
  - Output goes to verifier-owned files and the limit is 300 s. Afterwards the process group and every remaining `runner` process are killed.
  - Writes outside the directory are caught by comparing runner-owned paths before and after the run and by `find -user runner -cnewer marker`.
  - The output must pass the same value checks; `/app/data` is run twice, and both runs and `results.json` must agree within a relative 10⁻⁶ (the reference is seeded and gives identical output with one or many threads).

The program runs under `/opt/analysis-env`, a venv with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2. A fixture confirms that pytest, pytest-json-ctrf, pip and setuptools are absent.

Tolerances are about 1.5× the worst error of two structurally independent correct reductions over 20 measurements (4 of the shipped suspension, 3 per held-out suspension, 7 further suspensions):
- concentration 2.4 % (relative);
- doublet fraction 0.0068 (absolute);
- median diameter 0.12 % (relative).

The worst errors were 1.56 % / 0.0026 / 0.081 % for the reference and 1.27 % / 0.0046 / 0.082 % for `tests/independent_solver.py`. The independent solver differs in four ways:
- it calibrates on the median of the bulk of the bead peak;
- it fits a two-dimensional height × width histogram by Poisson deviance;
- it estimates the dead time and pulse duration differently;
- it uses other random-number streams.

Both pass all four graded measurements. The held-out measurements follow the same physics as the shipped one: volume-proportional pulses (Coulter 1953), coincident passage and dead-time losses (Wales and Wilson 1961; Pisani and Thomson 1971; ISO 13319-1:2021), and off-axis pulse enlargement for rigid spheres (Grover et al. 1969a, b). The instrument maker's account of coincidence and pulse editing is in Beckman Coulter, Coulter Principle Short Course, ch. 2.
