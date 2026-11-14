# qNMR purity assay of a paracetamol lot

A development lot of paracetamol is assayed by quantitative ¹H NMR with maleic acid as the internal standard. Three independent preparations were made: for each, a portion of the lot and a portion of maleic acid were weighed into a vial and dissolved together in DMSO-d₆. All spectra were recorded at 400 MHz and 298 K. The deliverable is the mass fraction of each of four compounds in the lot.

## Data

Everything is in `/app/data`:

- `weighing.csv`: one row per preparation with the mass of lot material (`sample_mg`) and of maleic acid (`maleic_acid_mg`), in mg. These are the true masses; no balance or buoyancy correction is needed.
- `prep1/10`, `prep2/10`, `prep3/10`: the quantitative 1D experiment of each preparation (pulse program `zg`, a single calibrated 90° pulse `p1` per scan), as Bruker TopSpin raw data: `acqus`, `fid`, `pulseprogram`.
- `prep1/11`: an inversion-recovery series on preparation 1 (pulse program `t1ir`: relaxation delay, 180° pulse `p2`, variable delay, 90° pulse, acquisition), as Bruker raw data: `acqus`, `acqu2s`, `ser`, `vdlist` (one variable delay per row of `ser`).

All acquisition parameters are those recorded in the `acqus` files. The raw data are digitally filtered, oversampled DQD acquisitions stored as little-endian 32-bit integers.

The solutions contain exactly these compounds, besides the solvent (DMSO-d₆ with its residual DMSO-d₅ and water):

| compound | formula | molar mass (g/mol) |
|---|---|---|
| paracetamol (4'-hydroxyacetanilide) | C₈H₉NO₂ | 151.163 |
| 4'-chloroacetanilide (impurity J) | C₈H₈ClNO | 169.608 |
| 4-aminophenol (impurity K) | C₆H₇NO | 109.128 |
| acetic acid | C₂H₄O₂ | 60.052 |
| maleic acid (internal standard) | C₄H₄O₄ | 116.072 |

The maleic acid is a certified reference material with a mass fraction of 99.94 %; it contributes nothing else to the spectra. The first four compounds come only from the lot. The mass fraction of a compound is its mass divided by the mass of lot material weighed, in percent. The lot value is the mean of the three preparations.

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly these four keys, each a number in percent (mass fraction in the lot of `/app/data`):
   - `paracetamol_mass_fraction_pct`
   - `chloroacetanilide_mass_fraction_pct`
   - `aminophenol_mass_fraction_pct`
   - `acetic_acid_mass_fraction_pct`

2. `/app/output/analyze.py`: a self-contained program, invoked as `python3 analyze.py DATA_DIR OUT_JSON`, that reads a data directory with the layout of `/app/data` and writes a JSON object with the same four keys to `OUT_JSON`.

Format of both JSON outputs:

- The four keys may appear in any order. No other keys are allowed, and none of the four may be missing.
- Each value is a plain JSON number (integer or decimal) in percent, at any precision. Each value must meet the stated accuracy requirements at its written precision, without additional rounding.
- All four keys are always reported. A compound that is absent or not detected is reported as the number `0`; `null`, an omitted key, a string, `NaN` or `Infinity` does not satisfy the task.

The file `results.json` and every output of `analyze.py` must satisfy all of the following requirements simultaneously; an output that misses any one of them does not satisfy the task:

- `paracetamol_mass_fraction_pct` within 0.05 percentage points of the true value;
- `chloroacetanilide_mass_fraction_pct` within 0.014 percentage points of the true value;
- `aminophenol_mass_fraction_pct` within 0.008 percentage points of the true value (the true value is 0 when the compound is absent);
- `acetic_acid_mass_fraction_pct` within 0.010 percentage points of the true value.

## Requirements for `analyze.py`

`analyze.py` must handle `/app/data` and three further lots measured with the same method. In those lots the sample and internal-standard masses, relaxation delay `D1` (between 7 s and 20 s), shim, receiver phase, chemical-shift referencing and relaxation times differ, and so does the composition: paracetamol 97–100 %, 4'-chloroacetanilide 0.10–0.50 %, 4-aminophenol either absent or 0.05–0.30 %, acetic acid 0.05–0.40 %. The directory layout, file formats, spectrometer frequency, spectral width and number of points are the same as in `/app/data`.

`analyze.py` must work under Python 3.11 with only the standard library and numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 (with their own dependencies) installed (no other packages, no network), on 2 CPUs and 4 GB of memory, and must finish each lot within 900 s. It runs as an unprivileged user in a fresh working directory that contains only a copy of the program and an empty subdirectory for temporary files. The environment variable `HOME` holds the absolute path of that working directory and `TMPDIR` the absolute path of the temporary-files subdirectory. It must not create or modify any file outside that working directory; `OUT_JSON` lies inside it.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
