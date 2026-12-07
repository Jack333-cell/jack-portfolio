Determine which ¹⁵N sites of a protein domain undergo conformational exchange, how many independent exchange processes there are and which sites belong to each, and the exchange rate, minor-state population and per-site chemical-shift differences of every process, from the raw two-field ¹H–¹⁵N constant-time CPMG relaxation-dispersion spectra in `/root/data/`.

## Data

`/root/data/hsqc_planes_600MHz.npy` and `/root/data/hsqc_planes_800MHz.npy` — NumPy arrays (float32) of shape (planes, ¹⁵N points, ¹H points), one 2D ¹H–¹⁵N spectrum per plane, for spectrometer fields of 600 and 800 MHz (¹H frequency).

`/root/data/planes.csv` — one row per plane, columns:

- `field_1H_MHz` — `600` or `800`, selecting the file.
- `plane` — index of the plane along the first array axis.
- `nu_cpmg_Hz` — CPMG frequency $ \nu_{CPMG} $ (Hz); `0` marks a reference spectrum recorded without the CPMG block.
- `replicate` — `1`, or `2` for a repeated measurement of the same condition.
- `scans` — number of scans accumulated in the plane.

`/root/data/experiment.json` — the constant-time relaxation period $ T $ (s), the ¹⁵N carrier position (ppm), and for each field the ¹H and ¹⁵N Larmor frequencies (MHz), the duration of the ¹⁵N 180° pulse (µs) and the longitudinal relaxation rate $ R_1 $ (s⁻¹). It gives the ¹H and ¹⁵N chemical-shift axes of the planes (each a uniform grid from `start_ppm` to `end_ppm` inclusive, with `points` points; the same for both fields). It also lists, for each of the sites `N1` to `N10`, the major-state ¹⁵N chemical shift and the ¹H chemical shift from the assignment table (ppm). Treat every value in it as exact.

## Spectra

- **Peaks.** Each plane is the sum of its cross peaks, plus a constant offset that differs from plane to plane, plus independent Gaussian noise at every point. Each cross peak is the product of a Lorentzian line in ¹H and a Lorentzian line in ¹⁵N (as functions of the chemical shift in ppm) times an amplitude. Within one field, the centres and widths of a peak are the same in every plane; only its amplitude changes.
- **Positions.** The ¹⁵N centre of each site's peak is that site's listed major-state ¹⁵N shift. Its ¹H centre lies within 0.03 ppm of the listed ¹H shift.
- **Overlap and other peaks.** Peaks of different sites may overlap. The planes also contain peaks of unassigned species; the amplitude of each of them, per scan, is the same in every plane of a field. No unassigned peak is centred within 0.035 ppm (¹H) and 0.3 ppm (¹⁵N) of a listed site position.
- **Scans.** Every amplitude and the plane offset are proportional to the number of scans; the noise variance is proportional to it.
- **Intensity.** The amplitude of a site's peak per scan is that site's signal intensity in that plane.

## Experimental facts

- **Exchange processes.** The domain undergoes one or more independent two-state conformational exchange processes. Each site either does not exchange at all or takes part in exactly one process. In a process, every member site interconverts between a major state A (the observed signal) and a minor state B. All sites of one process share that process's exchange rate $ k_{ex} = k_{AB} + k_{BA} $ and minor-state population $ p_B $, with $ k_{AB} = p_B k_{ex} $ and $ k_{BA} = p_A k_{ex} $. Each member site has its own shift difference $ \Delta\delta = \delta_B - \delta_A $, whose sign is not known. Different processes have different $ k_{ex} $ and $ p_B $. Which sites exchange, how many processes there are and which sites belong to which process must all be determined from the data.
- **CPMG block.** The block has total duration $ T $ and contains $ N = 2\nu_{CPMG}T $ refocusing pulses with centre-to-centre spacing $ \tau_{cp} = 1/(2\nu_{CPMG}) $. Each refocusing pulse is a rectangular 180° pulse about the x axis with the duration given in `experiment.json`. It is flanked by free-precession periods of $ (\tau_{cp} - t_{180})/2 $, where $ t_{180} $ is the pulse duration. At the start of the block, the magnetisation of every state of a site lies along x with its equilibrium amplitude ($ p_A $ and $ p_B $ for an exchanging site, 1 for a site that does not exchange).
- **Offsets.** During the block, each state precesses at its own offset from the ¹⁵N carrier: (chemical shift − carrier) multiplied by the ¹⁵N Larmor frequency. During each pulse, this offset acts together with the radio-frequency field. This holds for every site, whether it exchanges or not.
- **Relaxation.** For a given site and field, the transverse relaxation rate $ R_2 $ is the same in A and B; it is not known and differs between sites and between fields. Longitudinal magnetisation of every state relaxes towards its equilibrium value at the rate $ R_1 $ given in `experiment.json`.
- **Signal.** A site's signal intensity is proportional to the x component of its major-state magnetisation at the end of the CPMG block. The proportionality constant is the same for the reference and the CPMG spectra of one site at one field, but differs between sites and fields.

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
- for every process, `kex_per_s` has relative error ≤ 0.12 and `pB` has relative error ≤ 0.06;
- for every exchanging site, `dw_ppm` differs from the true $ \lvert \Delta\delta \rvert $ by at most $ 0.05\,\lvert \Delta\delta \rvert + 0.05 $ ppm.

The deliverable needs to handle only the shipped data; it takes no additional inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
