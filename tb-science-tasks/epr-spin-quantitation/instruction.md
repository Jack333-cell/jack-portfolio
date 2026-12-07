# Spin quantitation of a Cu/TEMPO oxidation aliquot from raw CW-EPR data

An aliquot was taken from a copper/TEMPO aerobic alcohol oxidation (2,2′-bipyridine-ligated copper catalyst, TEMPO co-catalyst, acetonitrile with 10 % toluene as glassing agent), transferred to a quartz EPR tube and frozen. You must determine the spin concentration, in the EPR tube, of copper(II) in each coordination environment and of the TEMPO radical.

## Data

`/app/data` holds one measurement set as Bruker BES3T file pairs (`.DSC` parameter file, `.DTA` data file). All spectra were recorded at X band in the same resonator at 80 K with first-harmonic field-modulation detection at 100 kHz.

- `std_cu`, `std_cu_30dB`, `std_cu_20dB`, `std_cu_10dB`: a copper(II) triflate standard, 998 µM in the same solvent mixture, recorded at four microwave powers.
- `blank`: a tube of the same type filled with the solvent mixture only.
- `sample`, `sample_35dB`, `sample_30dB`, `sample_25dB`, `sample_15dB`, `sample_10dB`, `sample_05dB`: the frozen reaction aliquot, recorded at seven microwave powers.

The standard, blank and sample tubes have the same inner diameter, fill height and solvent, so filling factor and resonator quality factor are the same for all three. The copper in the aliquot that is EPR-visible is in coordination environment I ($ g_\parallel \approx 2.27 $) and possibly also in environment II ($ g_\parallel \approx 2.23 $); each environment is one species. Between measurement sets, the parallel g value of each environment can differ by up to 0.004 and its parallel hyperfine coupling by up to 2 %; all line widths, the spectrum of the standard and the spectrum of TEMPO are the same in every set. The field axis of each measurement session (the standard spectra; the blank and sample spectra) can be offset from the axis given by `XMIN`, `XWID` and `XPTS` by up to 0.25 mT. TEMPO is the only organic radical in the aliquot. Any other signal in the sample spectra comes from the tube or the resonator.

Besides the spin signals of the sample or standard, every spectrum contains three further contributions: a baseline that is a polynomial of at most third degree in the magnetic field (different in each spectrum); a broad resonator background that has the same shape in every spectrum (it is the broad signal of the blank) and whose size is proportional to $ \sqrt{P} $ times the modulation amplitude, where $ P $ is the microwave power; and the narrow signal of the quartz tube, whose size differs from tube to tube. The spin signals of the standard and the sample lie entirely within the field sweep: in the first and last 2 mT of every spectrum they are below $ 10^{-4} $ of their maximum. Each resonance (each orientation and nuclear-spin state of a species) has a Gaussian line shape. The signal of each species, and of the tube, scales with microwave power as $ \sqrt{P}/\sqrt{1 + P/P_{1/2}} $, with its own half-saturation power $ P_{1/2} $.

Each `.DTA` file stores the recorded intensities as big-endian 64-bit floats, summed over the `AVGS` scans and not normalised for any acquisition setting. Per scan, the stored signal is proportional to the linear receiver gain $ 10^{\mathrm{RCAG}/20} $ (`RCAG` is in dB) and to the conversion time `SPTP` (s). The field axis is given by `XMIN`, `XWID` and `XPTS` in gauss. `MWFQ` is the microwave frequency (Hz), `MWPW` the microwave power (W) and `B0MA` the peak-to-peak modulation amplitude (T).

## Deliverables

1. `/app/output/results.json` containing the result for `/app/data`.
2. `/app/output/analyze.py`, a program run as `python3 analyze.py DATA_DIR OUT_JSON` that analyses the measurement set in `DATA_DIR` and writes the result to `OUT_JSON`. It must produce a correct result for `/app/data` and for other measurement sets recorded with the same protocol and the same file names; in those, the recorded microwave frequencies, microwave powers (each file name keeps its nominal attenuation), receiver gains, numbers of scans and conversion times (with the same total acquisition time as the spectrum of the same name in `/app/data`), tube and resonator signals and baselines (in some sets about twice as strong as usual), noise (up to 1.4 times the level in `/app/data`) the microwave power at which each species half-saturates (in some sets about 0.6 times its value in `/app/data`), and the copper parallel g values, hyperfine couplings and field-axis offsets (within the limits given above) differ, and the concentrations lie in the ranges given below.

The result is a JSON object with exactly these four keys:

- `cu_I_uM`: concentration of copper(II) in environment I (µM, number);
- `cu_II_uM`: concentration of copper(II) in environment II (µM, number; `0` if environment II is absent);
- `tempo_uM`: concentration of TEMPO (µM, number);
- `cu_II_present`: `true` if environment II is present, otherwise `false`.

The measurement sets the program must handle contain 400–650 µM copper(II) in environment I, either no environment II or 30–100 µM in environment II, and 60–160 µM TEMPO; the limits of each range are included.

`analyze.py` runs under Python 3 with only `numpy`, `scipy`, `pandas` and `matplotlib` (with their own dependencies) available, on 2 CPUs and 4 GB of memory, without network access, and must finish within 900 seconds per measurement set. It must not write anywhere except `OUT_JSON` and its working directory, and no other location is writable while it runs; `HOME` and `TMPDIR` are set to that working directory's absolute path. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are set to `1`, so the numerical libraries run single-threaded.

The deliverables must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task.

- `results.json` and the output of `analyze.py` for every measurement set are JSON objects with exactly the four keys above and values of the stated types.
- `cu_I_uM` is within ±0.5 % of the true concentration.
- `cu_II_present` is correct; if environment II is present, `cu_II_uM` is within ±1.5 µM of the true concentration, and if it is absent, `cu_II_uM` is `0`.
- `tempo_uM` is within ±0.5 % of the true concentration.
- Running `analyze.py` a second time on `/app/data` gives the same result: each number agrees with the first run to within one part in $ 10^{6} $, and `cu_II_present` is the same.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
