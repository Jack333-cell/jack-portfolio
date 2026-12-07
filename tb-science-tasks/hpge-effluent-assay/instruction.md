# Radionuclides in a liquid effluent sample by HPGe gamma spectrometry

A liquid effluent sample from a nuclear facility was measured by high-resolution gamma spectrometry to determine its activity concentrations of Mn-54, Co-60, Cs-134 and Cs-137. The detector is a p-type coaxial HPGe detector (60 % relative efficiency) in a lead shield. Samples, the calibration standard and the background are counted in 1 L Marinelli beakers that sit directly on the detector endcap, with a 1 mm copper absorber between beaker and endcap. In this close geometry true-coincidence summing is significant. It is described accurately with the volume-averaged full-energy-peak efficiency and the volume-averaged peak-to-total ratios of the geometry, assuming isotropic emission (no angular correlation between coincident photons). X-rays, conversion electrons and gamma transitions below 40 keV do not reach the detector through the absorber. No radionuclides other than Mn-54, Co-60, Cs-134 and Cs-137 are present in the samples at detectable levels.

## Data

`/app/data/` holds the measurement of one sample:

- `CAL.Spe`: spectrum of the calibration standard, a mixed-nuclide solution in a 1 L Marinelli beaker with the same fill volume and a water matrix like the samples;
- `cal_certificate.txt`: the certified activities of the standard at the reference date;
- `BKG.Spe`: background spectrum, the same beaker filled with deionised water;
- `SAMPLE.Spe`: spectrum of the sample;
- `sample_info.txt`: the sample volume and the sampling date and time (UTC);
- `nuclear_data.json`: decay data for every nuclide in the standard and the samples (half-lives, level feeding, gamma transitions with photon and total transition probabilities); the comments in the file explain the fields;
- `peak_to_total.txt`: the volume-averaged peak-to-total ratios of this geometry.

The spectra are in ORTEC `.Spe` ASCII format with 8192 channels. Dates in the files are UTC. The energy calibration written in the file headers is from an earlier calibration of the system and is not exact for these spectra.

## Output

Write two files:

1. `/app/output/results.json`, a regular file (not a symbolic link) with the results for the sample in `/app/data`;
2. `/app/output/analyze.py`, a single self-contained Python program that produces the same kind of results for another measurement of the same kind. It must accept the command line `python3 analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` holds the same seven files as `/app/data` and `OUT_JSON` is the path of the JSON file to write. The program must work on further measurements of the same detector and geometry, each with its own calibration and background spectra. In those measurements, activity concentrations at the sampling time lie in the ranges Mn-54 2–20 Bq/L, Co-60 either absent or 0.4–3 Bq/L, Cs-134 4–80 Bq/L and Cs-137 8–60 Bq/L; the sample is counted for 50 000–100 000 s live time between 1 and 14 days after sampling; and the gain and offset of the energy scale differ slightly between spectra. The program must work with no network access, as an unprivileged user, with its current directory, `HOME`, `TMPDIR` and `MPLCONFIGDIR` all set to the absolute path of an empty private directory, under Python 3.11 with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 (with their own dependencies) installed, and with the environment variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to `1`. It must finish within 900 seconds per measurement on 2 CPU cores with 4 GB (4096 MB) of memory.

Each result is a single JSON object with these keys:

- `Mn54_Bq_per_L`, `Co60_Bq_per_L`, `Cs134_Bq_per_L`, `Cs137_Bq_per_L`: activity concentration of the nuclide in the sample at the sampling date and time, in Bq/L (a finite number, not negative);
- `Co60_present`: `true` when Co-60 is present in the sample, otherwise `false`; when it is `false`, `Co60_Bq_per_L` is `0`.

In every further measurement, and in the sample in `/app/data`, Co-60 is either absent or present at 0.4 Bq/L or more. Every result must satisfy all of the following requirements simultaneously; a result that misses any one of them does not satisfy the task, and the task is satisfied only when `/app/output/results.json` and the result `/app/output/analyze.py` writes for every further measurement satisfy them.

- `Co60_present` equals the truth.
- `Mn54_Bq_per_L` is within 5.5 % of the true value.
- `Co60_Bq_per_L` is within 12 % of the true value when Co-60 is present.
- `Cs134_Bq_per_L` is within 2.2 % and `Cs137_Bq_per_L` within 2.6 % of the true value.

No internet access is needed; nothing outside `/app/data` is required. You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
