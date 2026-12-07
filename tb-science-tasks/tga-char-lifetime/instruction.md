# Long-term thermal stability of an organic material from thermogravimetry

A dried organic material (lot information in `/app/data/lot_info.txt`) is to be held hot for long periods in an inert atmosphere. You need to predict how much mass it loses at 250 °C, where direct measurement would take days, and how much residue it leaves. Base the predictions on the thermogravimetric (TGA) runs of this lot in `/app/data`, and write a program that makes the same predictions for further lots.

## The material and the measurements

- The sample consists of moisture, mineral ash and organic matter. The moisture leaves completely below 150 °C, and the dry material loses no mass below 190 °C. The ash is inert; its content, on a dry basis, was determined separately by combustion and is given in `lot_info.txt`.
- The organic matter decomposes by a network of at most three first-order reactions, each with an Arrhenius rate constant. Each reaction consumes one solid species and forms gas, another solid species, or both, in a fixed mass ratio. Which reactions make up the network is not given; determine it from the data. The rates depend only on the sample temperature and the amounts of the solid species. In these runs they are not limited by heat or mass transfer, and they do not depend on sample mass, crucible or gas flow.
- The solid residue left once the organic matter has finished reacting (char) does not lose mass at any temperature up to 650 °C.
- All runs were made on one thermobalance in flowing nitrogen with the same open alumina crucible. Each run file has comment lines starting with `#`, followed by three comma-separated columns: `time_min` (time since the start of the run, min), `temperature_C` (thermocouple temperature, °C) and `mass_mg` (balance reading, mg). The balance was tared with the empty crucible at the start of each run; for sample runs, the sample mass as weighed is given in a comment line. The thermocouple sits close to the crucible but not in the sample.
- `/app/data/runs.csv` lists every run: `file` (in `/app/data/runs/`), `kind` and `program` (the temperature programme). There are three kinds:
  - `sample`: the material, ramped from 30 °C to 650 °C at 1, 2, 5, 10 and 20 K/min, plus two isothermal runs (dried at 110 °C, then heated at 20 K/min to 275 °C or 295 °C and held);
  - `blank`: the empty crucible, with each sample programme;
  - `curie`: three magnetic reference alloys in the crucible, in a magnetic field, ramped at each of the five heating rates. Each alloy's magnetic transition appears as a step in the apparent mass. `/app/data/curie_certificate.txt` gives each alloy's transition temperature, defined as the temperature at the midpoint of the step. The alloys sit in the crucible where the sample sits.

## What to predict

All masses are on a dry basis, in percent of the dry mass of the sample (the sample without its moisture: organic matter plus ash). Both scenarios start from dry material that has not reacted, and in both the temperature is that of the sample itself.

Scenario A: the material is held at exactly 250.0 °C from time zero.

- `t95_250C_h`: the time, in hours, at which the mass first falls to 95.0 %.
- `mass_24h_250C_percent`: the mass after 24 h.
- `residue_limit_250C_percent`: the mass the sample tends to as the holding time goes to infinity.

Scenario B: the material is heated from 30 °C to 600 °C at exactly 50 K/min.

- `residue_50Kmin_percent`: the mass on reaching 600 °C.

## Output

Write two files:

1. `/app/output/results.json`: a regular file (not a symbolic link) with the predictions for the lot in `/app/data`.
2. `/app/output/analyze.py`: a single self-contained Python program that makes the same predictions for another lot.
   - **Command line:** `python3 analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` is laid out exactly like `/app/data` and `OUT_JSON` is the path of the JSON file to write.
   - **Further lots:** they are of the same kind of material, measured with the same programmes on the same instrument type. Each lot has its own blank and Curie runs, and its own ash and moisture content. The thermal coupling between thermocouple and sample and the buoyancy of the crucible differ slightly between lots. For the further lots, `t95_250C_h` lies between 4 and 20 h, `mass_24h_250C_percent` between 50 % and 93 %, `residue_limit_250C_percent` between 10 % and 40 %, and `residue_50Kmin_percent` between 2.5 % and 16 %.
   - **Run conditions:** the program runs with no network access, as an unprivileged user. Its current directory, `HOME`, `TMPDIR` and `MPLCONFIGDIR` are all the absolute path of a private directory that contains only a copy of `analyze.py`. It runs under Python 3.11 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 (and their dependencies) installed, and with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to `1`.
   - **Time limit:** 900 seconds per lot, on 2 CPU cores with 4 GB (4096 MB) of memory.

Each result is a single JSON object with exactly the four keys `t95_250C_h`, `mass_24h_250C_percent`, `residue_limit_250C_percent` and `residue_50Kmin_percent`, each a finite positive number in the units above.

## Required accuracy

`/app/output/results.json` must predict the true values for the lot in `/app/data`. `analyze.py` must run on three further lots that are not shipped with the task and predict each lot's true values. Every value in all four results must lie within its relative tolerance of the true value:

- `t95_250C_h`: 3 %
- `mass_24h_250C_percent`: 2.5 %
- `residue_limit_250C_percent`: 8 %
- `residue_50Kmin_percent`: 6 %

Every result must contain all four keys, and every run of `analyze.py` must finish successfully within the time limit.

No internet access is needed; nothing outside `/app/data` is required. You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
