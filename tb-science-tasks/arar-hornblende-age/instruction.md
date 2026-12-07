# 40Ar/39Ar age of a hornblende from a complete analysis sequence

Determine, from the raw 40Ar/39Ar analysis sequence in `/app/data`, the irradiation parameter J at the position of the hornblende HB-7, its age and the 40Ar/36Ar ratio of the trapped argon it contains, and write a program that does the same for further sequences.

## The irradiation

- The hornblende, flux-monitor grains and two salts were irradiated together in a research reactor, in one can, stacked on its axis. `irradiation.json` gives the irradiation segments (start, end and relative reactor power, which is constant within a segment) and the heights of the monitor positions. The height of every irradiated package above the can floor is the column `height_mm` of `run_log.csv`.
- The neutron fluence, and with it J, varies with height along the axis and nowhere else; within the can, J is a polynomial of degree at most two in height. The proportions in which the reactor produces the argon isotopes from a given target element (K, Ca or Cl) are the same throughout the can; they are not known for this irradiation.
- The flux monitor is Fish Canyon sanidine (FCs). Four grains were analysed from each monitor height. The age of FCs in `constants.json` was calculated with the decay constant in the same file. A few of the monitor grains are older xenocrysts whose age is not that of FCs; they are not identified.
- The CaF2 salt contains Ca and no K or Cl. The K-glass contains K and no Ca or Cl, and no radiogenic argon. Apart from the argon produced in them by the irradiation, both salts contain only atmospheric argon. The FCs grains contain K and small amounts of Ca and Cl; their non-reactor argon is radiogenic argon of the FCs age and atmospheric argon.
- The hornblende contains K, Ca and Cl. Apart from the argon produced by the irradiation, its argon is radiogenic argon that accumulated since it crystallised at a single age, with no loss, and trapped argon of one uniform but unknown isotopic composition.

## The measurements

- Monitor grains and salt aliquots were fused with a laser, one analysis each. The hornblende was heated in a resistance furnace in 14 steps of increasing temperature; the gas of each step is one analysis.
- `run_log.csv` lists every analysis in the order measured, with the columns `analysis_id`, `file` (path relative to `/app/data`), `kind`, `material`, `height_mm` (empty if not irradiated), `extraction` (`laser`, `furnace` or `pipette`), `temperature_C` (furnace temperature; empty otherwise) and `inlet_time` (UTC, the moment the gas was admitted to the mass spectrometer).
- `kind` is one of `air` (atmospheric argon from the air pipette; `material` gives the number of pipette shots admitted together, 1, 4 or 16), `blank` (an extraction blank: with `extraction` `laser`, the extraction line processed as for a laser fusion without a sample; with `extraction` `furnace`, the furnace held at `temperature_C` as for a heating step, without a sample), `caf2`, `kglass`, `monitor` or `unknown` (a heating step of the hornblende).
- Each analysis file starts with header lines `# key = value`, followed by the column line `cycle,isotope,time_s,signal_fA` and one row per reading. `time_s` is the time since `inlet_time`. All analyses were made on one noble-gas mass spectrometer, which has a single Faraday collector and was operated statically, stepping through the isotopes `Ar40`, `Ar39`, `Ar38`, `Ar37`, `Ar36` in every cycle. Rows with `isotope` = `baseline` (cycle 0, negative times) are readings of the detector with no ion beam, taken before the inlet.
- Instrumental mass fractionation follows the exponential law: for isotopes $ i $ and $ j $, $ (i/j)_\mathrm{measured} = (i/j)_\mathrm{true} \times (m_i/m_j)^{\beta} $, with the isotope masses $ m $ in `constants.json`. $ \beta $ changes with time, and it also depends on the amount of argon admitted to the mass spectrometer: at any one time, $ \beta $ is a linear function of $ \ln I_\mathrm{Ar} $, where $ I_\mathrm{Ar} $ is the total ion current of all five argon isotopes at inlet time. The air pipette delivers argon of the atmospheric composition given in `constants.json`.
- `constants.json` also gives the total decay constant of 40K and the half-lives of 37Ar and 39Ar.

## What to report

- `J`: the irradiation parameter at the height of the hornblende, defined by $ t = \frac{1}{\lambda} \ln\left(1 + J \, {}^{40}\mathrm{Ar}^{*} / {}^{39}\mathrm{Ar}_\mathrm{K}\right) $, where $ t $ is the age, $ \lambda $ is the total decay constant of 40K, $ {}^{40}\mathrm{Ar}^{*} $ is radiogenic 40Ar and $ {}^{39}\mathrm{Ar}_\mathrm{K} $ is the 39Ar produced from K by the irradiation;
- `age_Ma`: the crystallisation age of the hornblende in Ma ($ 10^6 $ years, with $ \lambda $ per year);
- `trapped_40Ar_36Ar`: the 40Ar/36Ar ratio of the trapped argon in the hornblende.

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly the keys `J`, `age_Ma` and `trapped_40Ar_36Ar`, each a finite positive number, for the sequence in `/app/data`.
2. `/app/output/analyze.py`: a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a directory laid out like `/app/data` and writes a JSON object with the same three keys to `OUT_JSON`. Other `.py` files it imports may be placed next to it in `/app/output`; they are copied with it.

`analyze.py` must work on `/app/data` and on three further sequences from the same laboratory, each with its own irradiation. They have the same files and file formats, the same order of analysis kinds and materials, the same monitor heights and number of grains, and the same furnace temperatures for blanks and heating steps as `/app/data`. In them:

- the dates, the irradiation segments, the height of the hornblende (between 14 and 46 mm), J (between 0.0019 and 0.0034) and its variation with height (always a polynomial of degree at most two), the interference production ratios, the number and positions of the xenocrysts, the blanks, baselines, mass fractionation and noise differ;
- the hornblende is another sample of the same kind, with an age between 12 and 60 Ma, a trapped 40Ar/36Ar between 320 and 520, and its own K, Ca and Cl contents.

Each run of `analyze.py` has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds; the four runs are made one after another and each has its own 900-second limit. It runs under Python 3.12 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 installed (with their own dependencies), as an unprivileged user, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1. Its working directory is a fresh directory that holds the copied program files; `HOME`, `TMPDIR` and `MPLCONFIGDIR` are set to its absolute path and `OUT_JSON` lies inside it. The program may write only inside that directory.

## Accuracy requirements

`results.json` and the output of `analyze.py` for each of the four sequences (`/app/data` and the three further sequences) must each satisfy all of the following:

- `J` must be within 0.08 % (relative) of the true value;
- `age_Ma` must be within 0.30 % (relative) of the true value;
- `trapped_40Ar_36Ar` must be within 2.0 % (relative) of the true value.

`analyze.py` must also finish within the limits above and write nothing outside its working directory. The deliverables must satisfy every requirement.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
