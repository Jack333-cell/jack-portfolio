Determine which residues of a ¹⁵N-labelled protein report on ligand binding, how many independent binding sites there are and which residues report on each, and the dissociation constant, the dissociation rate constant and the per-residue ¹H and ¹⁵N shift changes of every site, from the raw ¹H–¹⁵N HSQC titration spectra in `/root/data/`.

## Data

`/root/data/hsqc_titration_planes.npy` — a NumPy array (float32) of shape (planes, ¹⁵N points, ¹H points), one 2D ¹H–¹⁵N HSQC spectrum per plane, recorded at 600 MHz (¹H frequency).

`/root/data/titration.csv` — one row per plane, columns:

- `plane` — index of the plane along the first array axis.
- `ligand_stock_added_uL` — total volume of ligand stock solution added to the sample before the plane was recorded (µL).
- `replicate` — `1`, or `2` for a repeated measurement of the same condition.
- `scans` — number of scans accumulated in the plane.

`/root/data/experiment.json` — the ¹H and ¹⁵N Larmor frequencies (MHz), the ¹H and ¹⁵N chemical-shift axes of the planes (each a uniform grid from `start_ppm` to `end_ppm` inclusive, with `points` points), the initial sample volume (µL), the initial protein concentration (µM), the ligand concentration of the stock solution (µM), and for each of the residues `R1` to `R20` the ¹H and ¹⁵N chemical shifts of its peak in the ligand-free protein from the assignment table (ppm). Treat every value in it as exact, except the assignment-table shifts, which are within 0.006 ppm (¹H) and 0.05 ppm (¹⁵N) of the peak centres.

## Facts about the sample and the measurement

- The ligand stock was added to the protein sample in steps; the added volume dilutes the protein, and the stock contains no protein. Each plane was recorded at equilibrium. The spectrometer settings are the same for all planes except the number of scans.
- The protein has one or more independent binding sites for the ligand. Each site binds one ligand molecule with its own dissociation constant $ K_d $ and dissociation rate constant $ k_{off} $, independently of the other sites, and all sites compete for the same pool of free ligand. The ligand binds nothing else.
- Each residue reports on at most one site. A reporting residue exchanges between a free state F, whose peak is listed in `experiment.json`, and a bound state B, with $ k_{FB} = k_{off} [L]_{free} / K_d $ and $ k_{BF} = k_{off} $. Its ¹H and ¹⁵N shifts change by $ \Delta\delta_H = \delta_{H,B} - \delta_{H,F} $ and $ \Delta\delta_N = \delta_{N,B} - \delta_{N,F} $ on binding; the signs are not known. Which residues report, how many sites there are and which residues report on which site must all be determined from the data.
- Exchange acts during both the ¹⁵N and the ¹H evolution periods; the magnetization transfers between them are instantaneous and do not change the state of a molecule. The planes were recorded with States quadrature in the ¹⁵N dimension, processed without apodization or truncation, and phased to pure absorption.
- For a given residue, the transverse relaxation rates in each dimension are the same in F and B; they are not known and differ between residues.
- The spectra also contain peaks that belong to none of the listed residues and do not change with ligand, apart from dilution.

## What to deliver

Deliver two files.

**`/root/results/binding_sites.json`**, the result for the titration in `/root/data`: a single JSON object with exactly one key, `binding_sites`. Its value is a list with exactly one object per binding site, in any order. Each object has exactly these three keys:

| key | type | unit | meaning |
|---|---|---|---|
| `Kd_uM` | number | µM | dissociation constant $ K_d $ of the site |
| `koff_per_s` | number | s⁻¹ | dissociation rate constant $ k_{off} $ of the site |
| `shift_changes_ppm` | object | ppm | one entry per reporting residue, key = residue name (for example `"R3"`), value = an object with exactly the keys `dH` ($ \Delta\delta_H $) and `dN` ($ \Delta\delta_N $), signed |

A residue that does not report on any site appears in no site; every reporting residue appears in exactly one. `Kd_uM` and `koff_per_s` must be finite positive numbers; `dH` and `dN` must be finite numbers. The JSON numbers may use any precision. For example, `{"binding_sites": [{"Kd_uM": 100.0, "koff_per_s": 500.0, "shift_changes_ppm": {"R4": {"dH": -0.05, "dN": 0.8}}}]}` has the correct format (the values and grouping are not the answer).

**`/root/results/analyze.py`**, a single Python 3 file that performs the whole analysis. It is called as `python3 /root/results/analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` holds the three files in the layout of `/root/data`, and it must write `OUT_JSON` in the format above. It must handle `/root/data` and also three further titrations of the same protein, each with a different ligand:

- each has the same `experiment.json` and `titration.csv` as `/root/data`, the same unassigned peaks and the same residue spectra in the ligand-free protein, with its own noise and baselines;
- each ligand has 1 to 3 independent sites with $ K_d $ between 20 and 1000 µM and $ k_{off} $ between 100 and 2000 s⁻¹, and the $ K_d $ values of any two of its sites differ by at least a factor of 3;
- any residue may report; every reporting residue has $ \lvert \Delta\delta_H \rvert \ge 0.015 $ ppm or $ \lvert \Delta\delta_N \rvert \ge 0.12 $ ppm, with $ \lvert \Delta\delta_H \rvert \le 0.25 $ ppm and $ \lvert \Delta\delta_N \rvert \le 2.5 $ ppm, and every site has at least two reporting residues with $ \lvert \Delta\delta_N \rvert \ge 0.5 $ ppm.

`analyze.py` must work under Python 3.12 with only the standard library and the packages of this environment (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2), without network access, as an unprivileged user with 2 CPUs and 4 GB of memory, and must finish within 3600 seconds per titration. Its working directory, private to each titration, starts with only `analyze.py` and an empty subdirectory for temporary files; `HOME` holds the absolute path of the working directory, `TMPDIR` the absolute path of that subdirectory, and `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are 1. It may read `DATA_DIR`, and when it exits no file it created or modified may remain outside its working directory, other than `OUT_JSON`.

## Accuracy requirements

`binding_sites.json`, and the output of `analyze.py` for `/root/data` and for each of the three further titrations, must each satisfy all of the following requirements simultaneously; a deliverable that misses any one of them does not satisfy the task. Relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $.

- the residues listed across all sites are exactly the reporting residues;
- the residues are grouped into sites exactly as in the true system;
- for every site, `Kd_uM` has relative error ≤ 0.01 and `koff_per_s` has relative error ≤ 0.02;
- for every reporting residue, `dH` differs from the true $ \Delta\delta_H $ by at most 0.002 ppm and `dN` differs from the true $ \Delta\delta_N $ by at most 0.015 ppm.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
