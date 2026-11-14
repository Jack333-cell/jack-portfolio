# Gold nanoparticles and dissolved gold by single-particle ICP-MS

Determine, from the raw single-particle ICP-MS records in `/app/data`, the number concentration of gold nanoparticles, their number-weighted median diameter and the concentration of dissolved gold in an aqueous sample, and write a program that does the same for further measurement days.

## The data

- `method.json` gives the sample uptake rate (exact), the dwell time, the detector dead time, the density of gold, the certified size distribution of the reference nanoparticles, and the list of runs with their kind (`ionic_standard`, `reference` or `sample`) and, for ionic standards, the added dissolved gold concentration.
- `runs/*.csv` hold one run each. Each file starts with header lines `# key = value`, followed by the column line `counts` and one row per dwell: the number of 197Au ions counted in that dwell. The dwells follow each other without gaps. The header of the sample run gives its dilution, where 1:N means one volume of sample in N volumes of measured suspension; the dilution is exact.

## The measurement

- All runs were measured on the same day with the same instrument settings and the same uptake rate. Five ionic standards were made by adding dissolved gold to the same water, and the reference suspension and the sample were diluted with that water. The water contains a small, unknown amount of dissolved gold, which is therefore present at the same concentration in every run; the nominal standard concentrations are the amounts added.
- A fraction $ \eta $ of the sample taken up reaches the plasma, the same for dissolved gold and for particles; $ \eta $ is not known. Dissolved gold reaching the plasma gives ions that arrive at the detector at random times, as a Poisson process at a constant rate.
- Every particle that reaches the plasma does so at a random time, as a Poisson process at a constant rate in each run, independently of other particles. A particle of mass $ m $ produces a Poisson number of ions with mean $ K m J $ before detector losses. $ K $ is the number of ions counted per unit mass of gold reaching the plasma, the same for particles and for dissolved gold on a measurement day. $ J $ is a factor that varies from particle to particle, log-normally with mean 1 and a spread that is the same for all particles of a day. The arrival times of a particle's ions are independent and normally distributed about the particle's arrival time, with a standard deviation that is the same for all particles of a day. $ K $, the spread of $ J $ and this standard deviation are not known.
- The detector counts ions with a non-paralyzable dead time: after each counted ion it ignores every ion that arrives within the dead time, and ignored ions do not extend it.
- All particles are solid gold spheres. The reference suspension contains particles whose diameters have a normal number distribution with the certified mean and standard deviation in `method.json`, and no dissolved gold of its own. The sample contains gold spheres whose diameters have a log-normal number distribution, and dissolved gold.

## What to report

For the undiluted sample:

- `number_concentration_per_mL`: the number of gold particles per mL;
- `median_diameter_nm`: the number-weighted median diameter of the gold particles in nm;
- `dissolved_Au_ug_per_L`: the concentration of dissolved gold in µg/L, without the gold contributed by the dilution water.

## Deliverables

1. `/app/output/results.json`: a JSON object with exactly the keys `number_concentration_per_mL`, `median_diameter_nm` and `dissolved_Au_ug_per_L`, each a finite positive number, for the data in `/app/data`.
2. `/app/output/analyze.py`: a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a directory laid out like `/app/data` and writes a JSON object with the same three keys to `OUT_JSON`. Other `.py` files it imports may be placed next to it in `/app/output`; they are copied with it.

`analyze.py` must work on `/app/data` and on three further measurement days on the same instrument. They have the same files, file formats, header keys, standards, dwell time, dead time, run durations and reference material as `/app/data`. In them:

- the uptake rate, $ \eta $, $ K $, the spread of $ J $, the spread of the ion arrival times, the dissolved gold in the water and the dilution differ;
- the sample is another suspension of the same kind, with a median diameter between 32 and 45 nm, a geometric standard deviation of the diameters between 1.25 and 1.45, between 300 and 450 particles reaching the plasma per second during the sample run, and dissolved gold in the measured suspension between 0.03 and 0.15 µg/L.

Each run of `analyze.py` has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds; the four runs are made one after another and each has its own 900-second limit. It runs under Python 3.12 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 installed (with their own dependencies), as an unprivileged user, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1. Its working directory is a fresh directory that holds the copied program files; `HOME`, `TMPDIR` and `MPLCONFIGDIR` are set to its absolute path and `OUT_JSON` lies inside it. The program may write only inside that directory.

## Accuracy requirements

`results.json` and the output of `analyze.py` for each of the four measurement days (`/app/data` and the three further days) must each satisfy all of the following:

- `number_concentration_per_mL` must be within 4.0 % (relative) of the true value;
- `median_diameter_nm` must be within 1.5 % (relative) of the true value;
- `dissolved_Au_ug_per_L` must be within 3.0 % (relative) of the true value.

`analyze.py` must also finish within the limits above and write nothing outside its working directory. The deliverables must satisfy every requirement.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
