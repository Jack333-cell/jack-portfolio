# Assay and related substances from HPLC-DAD runs

Determine the assay of the active ingredient A and the levels of its related substances B, C and D in a drug-product sample solution, and whether D is present in it, from the diode-array chromatograms in `/app/data`.

## Sequence

All injections in `/app/data` come from one reversed-phase gradient sequence run with one method, the same nominal injection volume and a diode-array detector. `sequence.json` lists them in injection order with their type:

- `blank`: diluent, at the start and at the end of the sequence;
- `placebo`: the excipients of the product at the same concentration as in the sample solution, without A, B, C or D;
- `system_suitability`: A spiked with B, C and D, at the concentrations listed;
- `standard`: a reference standard of one compound at the listed concentration (A at three levels; B, C and D at two levels each);
- `sample`: three injections of one sample solution, prepared at a nominal 0.5000 mg/mL of A (100 % of label claim).

The sample solution contains A and the excipients. It also contains B and C, and it may or may not contain D. It contains no other compound that absorbs between 210 and 400 nm. The standard concentrations in `sequence.json` are exact.

Calibrate each compound against its own standards by least squares on its response (the signal you attribute to that compound, however you measure it) against concentration: for A, a straight line with intercept through its three standards; for B, C and D, a straight line through the origin through both of its standards, so that the response factor is the sum over the two standards of concentration times response divided by the sum of their squared concentrations.

## Files

- `<injection>.csv`, one per injection: the column `time_min` (minutes after injection, 4 Hz), then `A210` … `A400`, the absorbance in AU recorded at 210 to 400 nm in 2 nm steps.
- `sequence.json`: the injection list with file names, types and standard concentrations, the nominal A concentration of the sample solution (`nominal_A_mg_per_mL`) and the nominal injection volume.

## Results

Deliver two files.

**`/app/output/results.json`**, the results for the sequence in `/app/data`: a JSON object with exactly these five keys:

- `assay_A_percent`: a number, the concentration of A in the sample solution as a percentage of `nominal_A_mg_per_mL` from `sequence.json`, that is $ 100 \times c_\mathrm{A} / c_\mathrm{nom} $;
- `impurity_B_percent`, `impurity_C_percent`: numbers, the concentration of that impurity in the sample solution, determined against its own reference standard, as a percentage of `nominal_A_mg_per_mL`, that is $ 100 \times c_\mathrm{X} / c_\mathrm{nom} $;
- `impurity_D_present`: `true` if D is present in the sample solution, otherwise `false`;
- `impurity_D_percent`: a number, the same quantity for D, or 0 if D is not present.

Example of the format:

```json
{
  "assay_A_percent": 0.0,
  "impurity_B_percent": 0.0,
  "impurity_C_percent": 0.0,
  "impurity_D_present": false,
  "impurity_D_percent": 0.0
}
```

**`/app/output/analyze.py`**, a single Python 3 file that performs the whole analysis. It is called as `python3 analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` has the same layout as `/app/data`, and it must write `OUT_JSON` in the format above. It must handle `/app/data` and also three further sequences of the same method:

- each has the same injections, standard concentrations, file names and columns as `/app/data`, with its own noise, baseline, retention and injection-volume variation;
- their sample solutions differ: assay 97–101 %, B and C 0.15–0.45 %, and D either absent or 0.04–0.06 %.

`analyze.py` must work under Python 3.11 with only the standard library and the packages of this environment (numpy 2.1.3, scipy 1.14.1, pandas 2.2.3, matplotlib 3.9.2), without network access, as an unprivileged user with 2 CPUs and 4 GB of memory, and must finish within 900 seconds per sequence. Its working directory, private to each sequence, starts with only `analyze.py` and an empty subdirectory named `tmp`; `HOME` is set to the absolute path of the working directory and `TMPDIR` to the absolute path of that `tmp` subdirectory. It may read `DATA_DIR` and must write only inside its working directory and to `OUT_JSON`.

`results.json`, and the output of `analyze.py` for `/app/data` and for each of the three further sequences, must each satisfy all of the following requirements simultaneously; a deliverable that misses any one of them does not satisfy the task.

- `impurity_D_present` states correctly whether D is present in the sample solution.
- `assay_A_percent` is within ±0.5 % of the true assay, relative: the reported value differs from the true value by at most 0.005 times the true value, $ |x_\mathrm{rep} - x_\mathrm{true}| \le 0.005 \, x_\mathrm{true} $.
- `impurity_B_percent` and `impurity_C_percent` are each within ±5 % of their true values, relative: each differs from its true value by at most 0.05 times that value, $ |x_\mathrm{rep} - x_\mathrm{true}| \le 0.05 \, x_\mathrm{true} $.
- If D is present, `impurity_D_percent` is within ±40 % of its true value, relative: it differs from the true value by at most 0.40 times that value, $ |x_\mathrm{rep} - x_\mathrm{true}| \le 0.40 \, x_\mathrm{true} $; if D is not present, `impurity_D_percent` is 0.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
