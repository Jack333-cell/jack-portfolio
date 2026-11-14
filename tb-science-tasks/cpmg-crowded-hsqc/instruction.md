Determine which ¹⁵N sites of a protein domain undergo conformational exchange, how many independent exchange processes there are and which sites belong to each, and the exchange rate, minor-state population and per-site chemical-shift differences of every process, from the raw two-field ¹H–¹⁵N constant-time CPMG relaxation-dispersion spectra in `/root/data/`.

## Data

`/root/data/hsqc_planes_600MHz.npy` and `/root/data/hsqc_planes_800MHz.npy` — NumPy arrays (float32) of shape (planes, ¹⁵N points, ¹H points), one 2D ¹H–¹⁵N spectrum per plane, for spectrometer fields of 600 and 800 MHz (¹H frequency).

`/root/data/planes.csv` — one row per plane, columns:

- `field_1H_MHz` — `600` or `800`, selecting the file.
- `plane` — index of the plane along the first array axis.
- `nu_cpmg_Hz` — CPMG frequency $ \nu_{CPMG} $ (Hz); `0` marks a reference spectrum recorded without the CPMG block.
- `replicate` — `1`, or `2` for a repeated measurement of the same condition.
- `scans` — number of scans accumulated in the plane.

`/root/data/experiment.json` — the constant-time relaxation period $ T $ (s), the ¹⁵N carrier position (ppm), and for each field the ¹H and ¹⁵N Larmor frequencies (MHz), the duration of the rectangular ¹⁵N 180° refocusing pulses (µs) and the longitudinal relaxation rate $ R_1 $ (s⁻¹). It gives the ¹H and ¹⁵N chemical-shift axes of the planes (each a uniform grid from `start_ppm` to `end_ppm` inclusive, with `points` points; the same for both fields). It also lists, for each of the sites `N1` to `N20`, the major-state ¹⁵N chemical shift and the ¹H chemical shift from the assignment table (ppm). Treat every value in it as exact.

## Facts about the sample and the measurement

- The ¹⁵N shift of each site is that of its peak centre; the listed ¹H shift is within 0.03 ppm of the peak centre. The spectra also contain peaks that belong to none of the listed sites.
- The domain undergoes one or more independent two-state conformational exchange processes. Each site either does not exchange at all or takes part in exactly one process. In a process, every member site interconverts between a major state A, whose peak is the one observed, and a minor state B. All sites of one process share that process's exchange rate $ k_{ex} = k_{AB} + k_{BA} $ and minor-state population $ p_B $, with $ k_{AB} = p_B k_{ex} $ and $ k_{BA} = p_A k_{ex} $. Each member site has its own shift difference $ \Delta\delta = \delta_B - \delta_A $, whose sign is not known. Different processes have different $ k_{ex} $ and $ p_B $. Which sites exchange, how many processes there are and which sites belong to which process must all be determined from the data.
- For a given site and field, the transverse relaxation rate $ R_2 $ is the same in A and B; it is not known and differs between sites and between fields.
- In the CPMG block, every 180° refocusing pulse is applied about the same axis, x (no phase alternation). At the start of the block the magnetisation lies along x, and a site's signal is the x component of its major-state magnetisation at the end of the block.

## What to report

Write a single JSON object to `/root/results/exchange_processes.json` with exactly one key, `processes`. Its value is a list with exactly one object per exchange process, in any order. Each object has exactly these three keys:

| key | type | unit | meaning |
|---|---|---|---|
| `kex_per_s` | number | s⁻¹ | exchange rate $ k_{ex} $ of the process |
| `pB` | number | dimensionless | minor-state population $ p_B $ of the process |
| `dw_ppm` | object | ppm | one entry per member site, key = site name (for example `"N3"`), value = $ \lvert \Delta\delta \rvert $ of that site |

A site that does not exchange appears in no process; every exchanging site appears in exactly one. All numbers must be finite, positive JSON numbers, and every `pB` must be below 0.5. The JSON numbers may use any precision. For example, `{"processes": [{"kex_per_s": 900.0, "pB": 0.05, "dw_ppm": {"N4": 1.1, "N8": 2.0}}]}` has the correct format (the values and grouping are not the answer).

## Accuracy requirements

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task. Relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $.

- the sites listed across all processes are exactly the sites that exchange;
- the sites are grouped into processes exactly as in the true system;
- for every process, `kex_per_s` has relative error ≤ 0.12 and `pB` has relative error ≤ 0.075;
- for every exchanging site, `dw_ppm` differs from the true $ \lvert \Delta\delta \rvert $ by at most $ 0.03\,\lvert \Delta\delta \rvert + 0.045 $ ppm.

The deliverable needs to handle only the shipped data, takes no additional inputs, and must be produced using at most 2 CPUs and 4 GB (4096 MB) of memory.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
