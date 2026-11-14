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

## What to report

Write a single JSON object to `/root/results/binding_sites.json` with exactly one key, `binding_sites`. Its value is a list with exactly one object per binding site, in any order. Each object has exactly these three keys:

| key | type | unit | meaning |
|---|---|---|---|
| `Kd_uM` | number | µM | dissociation constant $ K_d $ of the site |
| `koff_per_s` | number | s⁻¹ | dissociation rate constant $ k_{off} $ of the site |
| `shift_changes_ppm` | object | ppm | one entry per reporting residue, key = residue name (for example `"R3"`), value = an object with exactly the keys `dH` ($ \Delta\delta_H $) and `dN` ($ \Delta\delta_N $), signed |

A residue that does not report on any site appears in no site; every reporting residue appears in exactly one. `Kd_uM` and `koff_per_s` must be finite positive numbers; `dH` and `dN` must be finite numbers. The JSON numbers may use any precision. For example, `{"binding_sites": [{"Kd_uM": 100.0, "koff_per_s": 500.0, "shift_changes_ppm": {"R4": {"dH": -0.05, "dN": 0.8}}}]}` has the correct format (the values and grouping are not the answer).

## Accuracy requirements

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task. Relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $.

- the residues listed across all sites are exactly the reporting residues;
- the residues are grouped into sites exactly as in the true system;
- for every site, `Kd_uM` and `koff_per_s` each have relative error ≤ 0.05;
- for every reporting residue, `dH` differs from the true $ \Delta\delta_H $ by at most $ 0.03\,\lvert \Delta\delta_H \rvert + 0.006 $ ppm and `dN` differs from the true $ \Delta\delta_N $ by at most $ 0.03\,\lvert \Delta\delta_N \rvert + 0.04 $ ppm.

The deliverable needs to handle only the shipped data; it takes no additional inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
