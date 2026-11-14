# Binding thermodynamics and proton linkage from raw ITC traces

A protein binds a small-molecule ligand at a single site with 1:1 stoichiometry. The binding was measured by isothermal titration calorimetry at 25.0 °C in three buffers, phosphate, HEPES and Tris, all at pH 7.40 and the same ionic strength. Binding is linked to proton exchange with the solution, so the heat observed per mole of ligand bound depends on the buffer. Determine the dissociation constant, the intrinsic binding enthalpy and the number of protons taken up on binding, and write a program that does the same for further data sets.

## The data

Everything is in `/app/data`:

- `runs.csv` lists the six runs, one titration and one blank per buffer, with the columns `run_file` (path relative to `/app/data`), `kind` (`titration` or `blank`) and `buffer`.
- `buffers.csv` gives, for each buffer, its pH and its ionisation enthalpy at 25 °C in kcal/mol (the enthalpy of releasing a proton from the buffer's acid form).
- `runs/*.csv` hold the raw traces. Each file starts with header lines of the form `# key = value`, followed by the column line `time_s,dp_ucal_per_s` and one row per second: the time since the start of the run and the differential power `DP`.

The header gives the buffer, the cell working volume, the total protein concentration in the cell before the first injection (`cell_protein_uM`, 0 for a blank), the ligand concentration in the syringe (`syringe_ligand_uM`), the start time and volume of every injection, the injection rate, and the calibration-heater pulses. All concentrations and volumes in the headers are exact.

## The experiment and the instrument

- The calorimeter cell has a working volume of 200.0 µL and is filled to overflowing: during an injection, every volume element that enters pushes an equal volume out of the working volume, and that volume leaves with the composition the cell has at that moment. Mixing is complete and fast.
- In a titration the cell holds protein and the syringe holds ligand in the same buffer; in a blank the cell holds buffer only and the syringe holds ligand. Each run has 20 injections: a first injection of 0.4 µL followed by 19 injections of 2.0 µL. The first injection is made to clear the syringe tip; ligand diffused out of the tip beforehand, so the amount of ligand it delivers is not known.
- A fraction of the protein in each titration is inactive and does not bind ligand; that fraction is not known and can differ between the three titrations. The active protein binds one ligand per molecule.
- The ligand self-associates reversibly into dimers. The dimer does not bind the protein. The dimerisation constant and enthalpy are not known; they do not depend on the buffer.
- The dissociation constant is the same in the three buffers. The ionisation enthalpies in `buffers.csv` are exact. Apart from binding, the protonation it causes, ligand dimerisation, and a heat proportional to the injected volume that is the same in every run, nothing produces heat.
- `DP` is the differential feedback power of the instrument, in µcal/s on its factory scale. Up to the instrument's scale, the integral of `DP` over a process equals the heat absorbed in the sample cell, so heat released in the cell, by an exothermic process or by the calibration heater, gives negative `DP`. Before the first injection of every run the calibration heater released three pulses of heat into the sample cell; the header gives their start times, their duration and the heat released by each pulse (`calibration_pulse_ucal`).

## What to report

The three quantities, for this protein and ligand in these buffers:

- `Kd_uM`: the dissociation constant of the protein–ligand complex, in µM;
- `dH_bind_kcal_per_mol`: the intrinsic binding enthalpy, the enthalpy change per mole of ligand bound that would be observed in a buffer of zero ionisation enthalpy, in kcal/mol;
- `n_protons`: the number of protons taken up from the solution per ligand bound (negative if protons are released).

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly the keys `Kd_uM`, `dH_bind_kcal_per_mol` and `n_protons`, each a finite number, for the data in `/app/data`.
2. `/app/output/analyze.py`: a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a directory laid out like `/app/data` and writes a JSON object with the same three keys to `OUT_JSON`. Other `.py` files it imports may be placed next to it in `/app/output`; they are copied with it.

`analyze.py` must work on `/app/data` and on three further data sets for variants of the same protein with the same ligand, buffers and instrument. They have the same six runs, file names, formats, header keys, injection schedule, calibration pulses and sampling as `/app/data`. In them:

- `Kd_uM` lies between 0.4 and 4.0, `dH_bind_kcal_per_mol` between −11 and −4, and `n_protons` between −0.5 and 1.2;
- the total protein concentration lies between 22 and 28 µM, the active fraction of the protein between 0.80 and 0.97, and the syringe ligand concentration between 240 and 260 µM;
- the instrument's response, the scale of `DP` and the baseline differ from run to run, as they do between the runs in `/app/data`.

Each run of `analyze.py` has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds. It runs under Python 3.12 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 installed (with their own dependencies), as an unprivileged user, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1. Its working directory is a fresh directory that holds the copied program files; `HOME`, `TMPDIR` and `MPLCONFIGDIR` are set to its absolute path and `OUT_JSON` lies inside it. The program may write only inside that directory.

## Accuracy requirements

`results.json` and the output of `analyze.py` for each of the four data sets (`/app/data` and the three further sets) must each satisfy all of the following:

- `Kd_uM` must be within 7 % (relative) of the true value;
- `dH_bind_kcal_per_mol` must be within 0.10 kcal/mol of the true value;
- `n_protons` must be within 0.03 of the true value.

`analyze.py` must also finish within the limits above and write nothing outside its working directory. The deliverables must satisfy every requirement.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
