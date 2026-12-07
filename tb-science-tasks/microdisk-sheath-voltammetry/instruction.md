Determine the formal potential, the standard heterogeneous rate constant and transfer coefficient, both diffusion coefficients, and the actual bulk concentration of a one-electron redox couple from the microdisk cyclic voltammograms in `/root/data/voltammograms.csv`.

## Data

`/root/data/voltammograms.csv` — one row per recorded point, columns:

- `scan_rate_V_s` — scan rate (V/s): 0.02, 0.2, 2, 20 or 200.
- `solution` — `analyte` (electrolyte plus analyte) or `blank` (the same electrolyte without analyte).
- `point` — index of the point within its voltammogram, starting at 0.
- `E_V` — electrode potential (V vs Ag/AgCl).
- `current_A` — measured current (A), IUPAC sign convention (anodic positive, cathodic negative).

There are 10 voltammograms: one analyte and one blank voltammogram at each of the five scan rates. Each starts at +0.500 V (point 0), sweeps linearly to −0.300 V and back to +0.500 V at the stated rate, and is sampled every 1 mV. Before every scan the solution was stirred and then left to rest, so each scan starts from a uniform, quiescent solution containing no reduced species.

## Experimental facts

- **Electrode.** A platinum microdisk of radius 5.00 µm (from electron microscopy) sealed in glass and polished flat, so the disk is flush with the end face of the glass. The glass around the disk is a solid cylinder coaxial with the disk, with outer radius 10.0 µm. Its end face is the polished plane that contains the disk, and its side wall runs parallel to the axis far back from the tip. The cell is large compared with every diffusion length in the experiment, and solution surrounds the tip on all sides.
- **Solution.** Acetonitrile with 0.10 M tetrabutylammonium hexafluorophosphate, deaerated, 25.0 °C. The analyte solution was made up at a nominal 1.00 mM of the oxidised form O, but the compound had partly decomposed in storage, so its actual concentration is not known. The decomposition products are electroinactive in the potential window. The reduced form R is initially absent.
- **Reaction.** $ \mathrm{O} + e^- \rightleftharpoons \mathrm{R} $ is a single electron-transfer step with Butler–Volmer kinetics. $ k^0 $ is the standard rate constant at the formal potential $ E^{0\prime} $, and $ \alpha $ is the cathodic transfer coefficient. Both species are soluble, neither adsorbs, and there is no coupled chemistry. The diffusion coefficients $ D_O $ and $ D_R $ need not be equal.
- **Transport and cell.** Transport is by diffusion only: the supporting electrolyte is in large excess, migration is negligible, and double-layer effects on the kinetics are negligible. With these nanoampere currents the ohmic drop is negligible. The background (charging) current in the analyte solution is identical to that in the blank.
- **Constants.** $ F = 96485.33212 $ C/mol, $ R = 8.314462618 $ J/(mol K).

## What to report

Write a single JSON object to `/root/results/microdisk_results.json` with exactly these six keys:

| key | type | unit | meaning |
|---|---|---|---|
| `E0_V` | number | V vs Ag/AgCl | formal potential $ E^{0\prime} $ |
| `k0_cm_s` | number | cm/s | standard heterogeneous rate constant $ k^0 $ |
| `alpha` | number | dimensionless | cathodic transfer coefficient $ \alpha $ |
| `D_O_cm2_s` | number | cm²/s | diffusion coefficient of O |
| `D_R_cm2_s` | number | cm²/s | diffusion coefficient of R |
| `conc_mM` | number | mM | actual bulk concentration of O in the analyte solution |

All values must be finite JSON numbers. All except `E0_V` must be positive, and `alpha` must lie between 0 and 1. The JSON numbers may use any precision.

## Accuracy requirements

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task. Relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $.

- `E0_V` is within 0.001 V of the true value;
- `k0_cm_s` has relative error ≤ 0.02;
- `alpha` is within 0.005 (absolute) of the true value;
- `D_O_cm2_s` and `conc_mM` each have relative error ≤ 0.01;
- `D_R_cm2_s` has relative error ≤ 0.02.

The deliverable needs to handle only the shipped data; it takes no additional inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
