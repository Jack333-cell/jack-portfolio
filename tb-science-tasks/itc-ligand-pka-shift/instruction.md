# Ligand pKa shift on binding from a pH series of raw ITC traces

A protein binds a small-molecule ligand at a single site with 1:1 stoichiometry. The ligand carries one ionisable group whose pKa is close to neutral and changes when the ligand binds, so both the affinity and the heat of binding depend on pH, and through the protons exchanged with the buffer, the heat also depends on the buffer. Binding was measured by isothermal titration calorimetry at 25.0 °C at pH 6.5, 7.0, 7.5, 8.0 and 8.5, in two buffers of different ionisation enthalpy at each pH. Determine the dissociation constant and binding enthalpy of the anionic ligand and the pKa of the ligand when free and when bound, and write a program that does the same for further data sets.

## The data

Everything is in `/app/data`:

- `runs.csv` lists the twenty runs, one titration and one blank for each pH and buffer, with the columns `run_file` (path relative to `/app/data`), `kind` (`titration` or `blank`), `buffer` and `pH`.
- `buffers.csv` gives, for each buffer, its pKa and its ionisation enthalpy at 25 °C in kcal/mol (the enthalpy of releasing a proton from the buffer's acid form).
- `runs/*.csv` hold the raw traces. Each file starts with header lines of the form `# key = value`, followed by the column line `time_s,dp_ucal_per_s` and one row per second: the time since the start of the run and the differential power `DP`.

The header gives the buffer and its pH, the cell working volume, the total protein concentration in the cell before the first injection (`cell_protein_uM`, 0 for a blank), the ligand concentration in the syringe (`syringe_ligand_uM`), the start time and volume of every injection, the injection rate, and the calibration-heater pulses. All concentrations, volumes and pH values in the headers are exact.

## The chemistry

- The ligand exists as a neutral acid $ \mathrm{LH} $ and its anion $ \mathrm{L^-} $, both free and bound to the protein, and proton exchange between these forms and the buffer is fast. Its pKa is `pKa_free` when free and `pKa_bound` in the complex. No group of the protein changes its protonation on binding.
- `Kd_anion_uM` is the dissociation constant of $ \mathrm{PL^-} \rightleftharpoons \mathrm{P} + \mathrm{L^-} $, and `dH_anion_kcal_per_mol` is the enthalpy change of $ \mathrm{P} + \mathrm{L^-} \rightarrow \mathrm{PL^-} $, both for the deprotonated forms. Neither depends on pH or buffer. The protonation enthalpies of the free and the bound ligand are not known; they do not depend on pH or buffer.
- A fraction of the protein in each titration is inactive and does not bind ligand; that fraction is not known and can differ between titrations. The active protein binds one ligand per molecule.
- The ligand self-associates reversibly into dimers, which do not bind the protein. The dimerisation constant and enthalpy are not known; they do not depend on pH or buffer, and dimerisation exchanges no protons.
- The ionisation enthalpies in `buffers.csv` are exact, and all runs have the same ionic strength. Apart from binding, the protonation changes it causes, ligand dimerisation, and a heat proportional to the injected volume that is the same in every run, nothing produces heat.

## The instrument

- The calorimeter cell has a working volume of 200.0 µL and is filled to overflowing: during an injection, every volume element that enters pushes an equal volume out of the working volume, and that volume leaves with the composition the cell has at that moment. Mixing is complete and fast.
- In a titration the cell holds protein and the syringe holds ligand in the same buffer at the same pH; in a blank the cell holds buffer only and the syringe holds ligand. Each run has 20 injections: a first injection of 0.4 µL followed by 19 injections of 2.0 µL. The first injection is made to clear the syringe tip; ligand diffused out of the tip beforehand, so the amount of ligand it delivers is not known.
- `DP` is the differential feedback power of the instrument, in µcal/s on its factory scale. Up to the instrument's scale, the integral of `DP` over a process equals the heat absorbed in the sample cell, so heat released in the cell, by an exothermic process or by the calibration heater, gives negative `DP`. Before the first injection of every run the calibration heater released three pulses of heat into the sample cell; the header gives their start times, their duration and the heat released by each pulse (`calibration_pulse_ucal`).

## What to report

- `Kd_anion_uM`: the dissociation constant of the complex of the anionic ligand, in µM;
- `dH_anion_kcal_per_mol`: the enthalpy of binding of the anionic ligand, in kcal/mol;
- `pKa_free`: the pKa of the free ligand;
- `pKa_bound`: the pKa of the ligand bound to the protein.

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly the keys `Kd_anion_uM`, `dH_anion_kcal_per_mol`, `pKa_free` and `pKa_bound`, each a finite number, for the data in `/app/data`.
2. `/app/output/analyze.py`: a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a directory laid out like `/app/data` and writes a JSON object with the same four keys to `OUT_JSON`. Other `.py` files it imports may be placed next to it in `/app/output`; they are copied with it.

`analyze.py` must work on `/app/data` and on three further data sets for variants of the same protein with the same ligand, buffers and instrument. They have the same twenty runs, pH values, buffers, file names, formats, header keys, injection schedule, calibration pulses and sampling as `/app/data`. In them:

- `Kd_anion_uM` lies between 0.15 and 1.0, `dH_anion_kcal_per_mol` between −11 and −5, `pKa_free` between 6.6 and 7.4, and `pKa_bound` is lower than `pKa_free` by 0.6 to 1.5;
- the protonation enthalpy of the free ligand lies between −8 and −5 kcal/mol and that of the bound ligand between −8 and −3 kcal/mol;
- the total protein concentration lies between 22 and 28 µM, the active fraction of the protein between 0.80 and 0.97, and the syringe ligand concentration between 240 and 260 µM;
- the instrument's response, the scale of `DP` and the baseline differ from run to run, as they do between the runs in `/app/data`.

Each run of `analyze.py` has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds. It runs under Python 3.12 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 installed (with their own dependencies), as an unprivileged user, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1. Its working directory is a fresh directory that holds the copied program files; `HOME`, `TMPDIR` and `MPLCONFIGDIR` are set to its absolute path and `OUT_JSON` lies inside it. The program may write only inside that directory.

## Accuracy requirements

`results.json` and the output of `analyze.py` for each of the four data sets (`/app/data` and the three further sets) must each satisfy all of the following:

- `Kd_anion_uM` must be within 4 % (relative) of the true value;
- `dH_anion_kcal_per_mol` must be within 0.08 kcal/mol of the true value;
- `pKa_free` must be within 0.05 of the true value;
- `pKa_bound` must be within 0.10 of the true value.

`analyze.py` must also finish within the limits above and write nothing outside its working directory. The deliverables must satisfy every requirement.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
