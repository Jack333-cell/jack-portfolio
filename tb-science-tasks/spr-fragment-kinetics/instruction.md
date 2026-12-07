# Binding kinetics of a fragment from raw surface plasmon resonance sensorgrams

A protein was immobilised on a carboxymethyl-dextran sensor chip and the binding of a small-molecule fragment (molecular weight 312.4 g/mol) was measured by surface plasmon resonance at 25.0 °C, in a running buffer that contains 2.00 % (v/v) DMSO. The fragment binds the protein at a single class of independent sites with 1:1 stoichiometry. Determine the association rate constant, the dissociation rate constant and the equilibrium dissociation constant of the interaction, and write a program that does the same for further data sets.

## The data

Everything is in `/app/data`:

- `cycles.csv` lists the 43 cycles in the order they were run, with the columns `cycle` (1 to 43), `file` (path relative to `/app/data`), `kind`, `flow_uL_per_min` and `sample_conc_uM`.
- `cycles/cycle_NN.csv` hold the raw sensorgrams. Each file starts with header lines of the form `# key = value`, followed by the column line `time_s,fc1_RU,fc2_RU` and one row every 0.2 s from 0.0 s to 240.0 s: the time since the start of the cycle and the responses of flow cells 1 and 2 in resonance units (RU), on the instrument's absolute scale.

The header gives the cycle number, the kind of cycle, the flow rate, the times at which the injection valve opened (`injection_start_s`, 30.0 s) and closed (`injection_stop_s`, 90.0 s), and the concentration of the injected compound (`sample_conc_uM`). Solvent cycles also carry `solvent_dmso_percent`. There are four kinds of cycle (`kind`):

- `solvent`: running buffer adjusted to a DMSO content between 1.50 % and 2.80 % (`solvent_dmso_percent`), with no compound; 8 at the start of the run and the same 8 at the end, all at 30 µL/min;
- `blank`: running buffer, with no compound;
- `analyte`: the fragment at `sample_conc_uM`; at each of the two flow rates, 30 and 90 µL/min, a two-fold series of 8 concentrations;
- `control`: a control compound (molecular weight 245.3 g/mol, a different small molecule that binds the same site of the protein) at 20.0 µM, injected at intervals to follow the binding activity of the surface.

## The experiment and the instrument

- The two flow cells are connected in series: the sample passes flow cell 1 first and flow cell 2 after it. Flow cell 1 is the reference surface, activated and deactivated in the same way as flow cell 2 but without protein. Flow cell 2 carries the protein.
- Neither the fragment nor the control compound interacts with the reference surface.
- The recorded sensorgram of each cycle ends at 240.0 s, before dissociation is complete. Every cycle is then followed by a regeneration injection and a stabilisation period, which are not recorded; after them no fragment or control compound remains bound, and the next cycle starts from a surface free of bound compound. Both flow cells are still settling from the regeneration when the recording of the next cycle starts, so neither baseline is steady at the start of a cycle.
- The concentrations in the headers are exact. The DMSO content of each `blank`, `analyte` and `control` sample was meant to be exactly 2.00 % but differs slightly from sample to sample; its actual value is not known. The DMSO contents of the `solvent` samples are exact.
- The binding activity of the immobilised protein can decline during the run.
- Apart from the binding of the fragment and of the control compound to the protein, the difference in refractive index between each sample and the running buffer, a response of the flow cell 2 surface to every injection that is the same for every sample, the settling of the baselines after regeneration, slow baseline drift and noise, nothing contributes to the responses.

## What to report

For the fragment binding to the protein under these conditions:

- `ka_per_M_per_s`: the association rate constant, in M⁻¹ s⁻¹;
- `kd_per_s`: the dissociation rate constant, in s⁻¹;
- `KD_nM`: the equilibrium dissociation constant, `kd_per_s / ka_per_M_per_s`, in nM.

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly the keys `ka_per_M_per_s`, `kd_per_s` and `KD_nM`, each a finite positive number, for the data in `/app/data`.
2. `/app/output/analyze.py`: a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a directory laid out like `/app/data` and writes a JSON object with the same three keys to `OUT_JSON`. Other `.py` files it imports may be placed next to it in `/app/output`; they are copied with it.

`analyze.py` must work on `/app/data` and on three further data sets measured with other fragments on fresh surfaces of the same protein, on the same instrument. They have the same 43 cycles in the same order, file names, formats, header keys, flow rates, injection times and sampling as `/app/data`. In them:

- `ka_per_M_per_s` lies between $ 1.5 \times 10^{5} $ and $ 8 \times 10^{5} $ and `kd_per_s` between 0.015 and 0.12;
- the analyte concentrations form a two-fold series of 8 whose highest concentration lies between 8 and 14 times the true `KD`;
- the amount of active protein, the rate at which its activity declines, the control compound's own binding constants, the DMSO content of the samples and the instrument's baselines, settling, drift, noise and flow-path characteristics differ from those in `/app/data`.

Each run of `analyze.py` has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds. It runs under Python 3.12 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 installed (with their own dependencies), as an unprivileged user, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1. Its working directory is a fresh directory that holds the copied program files; `HOME`, `TMPDIR` and `MPLCONFIGDIR` are set to its absolute path and `OUT_JSON` lies inside it. The program may write only inside that directory.

## Accuracy requirements

`results.json` and the output of `analyze.py` for each of the four data sets (`/app/data` and the three further sets) must each satisfy all of the following:

- `ka_per_M_per_s` must be within 6 % (relative) of the true value;
- `kd_per_s` must be within 6 % (relative) of the true value;
- `KD_nM` must be within 6 % (relative) of the true value;
- `KD_nM` must equal $ 10^{9} \, k_d / k_a $ to within 0.2 % (relative), where $ k_d $ and $ k_a $ are the `kd_per_s` and `ka_per_M_per_s` values of the same output.

`analyze.py` must also finish within the limits above and write nothing outside its working directory. The deliverables must satisfy every requirement.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
