A laboratory measures trace metals in fine particulate matter (PM2.5) collected on PTFE membrane filters by energy-dispersive X-ray fluorescence. One complete analysis sequence from that laboratory is in `/app/data`. Determine the areal densities of vanadium, cobalt, arsenic and lead deposited on each sample filter, and write a program that does the same for further sequences from the same instrument.

## The instrument and the sequence

- Excitation is a rhodium-anode X-ray tube at 35 kV in a vacuum chamber. The detector is a silicon drift detector read out by a digital pulse processor with pile-up rejection enabled. Every spectrum has 4096 channels.
- `/app/data/run_log.csv` lists the measurements in acquisition order: position, spectrum file, sample ID, measurement type (`qc`, `blank`, `standard` or `sample`), filter substrate, tube voltage, tube current in microamperes and chamber atmosphere.
- `/app/data/spectra/` holds one file per measurement in the Amptek MCA text format. `LIVE_TIME` is the real time minus the pulse processor's dead time, in seconds. `START_TIME` is the time at which the acquisition began. The `<<CALIBRATION>>` block is the energy calibration entered when the instrument was installed and is the same in every file.
- `/app/data/standards_certificate.csv` gives the certified areal density, in ng/cm², of each element in each thin-film calibration standard. The certified values are exact. The standards are deposited on polycarbonate membranes.
- `QC-MON` is the same monitor film measured repeatedly during the sequence. `BLK-PC` is a clean polycarbonate membrane of the kind that carries the standards. `BLK-PTFE-1` and `BLK-PTFE-2` are unexposed filters from the same lot as the samples and carry no deposit.
- The sample deposits contain no elements other than K, Ca, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, As, Se, Br, Sr, Ba and Pb. The standard films and the sample deposits are thin enough that absorption and secondary fluorescence inside them are negligible.

## What to deliver

1. `/app/output/results.json` with the areal densities for every filter of type `sample` in `/app/data`.
2. `/app/output/analyze.py`, a program run as `python3 analyze.py DATA_DIR OUT_JSON` that reads a sequence directory laid out like `/app/data` and writes the same JSON structure to the file `OUT_JSON`. It must handle `/app/data` itself and other sequences that differ from it in the following ways:
   - the sample IDs, the composition of the sample deposits, the start times and the duration of the run differ;
   - each sequence has four sample filters, and the same measurement types, standards, certificate and tube settings as `/app/data`;
   - the true areal densities lie within 2–40 ng/cm² for V, 0.5–5 ng/cm² for Co and 15–500 ng/cm² for Pb; As is either absent (true value 0) or within 1–20 ng/cm².

The JSON file must have this structure, with areal densities in ng/cm²:

```json
{"filters": {"<sample ID>": {"V": 0.0, "Co": 0.0, "As": 0.0, "Pb": 0.0}}}
```

The object under `"filters"` has one entry per sample filter, keyed by its sample ID, and each entry has exactly these four keys with finite numbers as values. `results.json` and `analyze.py` must be regular files, not symlinks; the program must write `OUT_JSON` as a regular file.

## How `analyze.py` will be run

- `analyze.py` is copied alone to a separate location and run from there, so it must be self-contained and take all of its input from `DATA_DIR`: `/app`, including `/app/data`, `/app/output` and any helper module or data file saved there, is not readable while it runs.
- It is run as an unprivileged user with Python 3.12 and only these packages installed (with their own dependencies): numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2.
- The working directory, `HOME` and `TMPDIR` are all set to the absolute path of a private, initially empty working directory, and `OUT_JSON` lies inside that directory. The program may write only inside that directory; everything else, including `/tmp` and `/dev/shm`, is read-only to it.
- It has no network access, 2 CPU cores, 4 GB of memory and at most 900 seconds per sequence.
- Its environment contains only `HOME`, `TMPDIR`, `MPLCONFIGDIR` (all three the working directory), `PATH=/usr/bin:/bin`, `LANG=C.UTF-8` and `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, so the numerical libraries start single-threaded.

## Accuracy requirements

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task. For every sample filter, in `results.json` and in every output written by `analyze.py`, each reported value must lie within the following distance of the true areal density $ c $ of that element on that filter:

- V: $ \pm (0.55 + 0.008\,c) $ ng/cm²
- Co: $ \pm (0.70 + 0.008\,c) $ ng/cm²
- As: $ \pm (0.80 + 0.02\,c) $ ng/cm²
- Pb: $ \pm (1.5 + 0.008\,c) $ ng/cm²

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
