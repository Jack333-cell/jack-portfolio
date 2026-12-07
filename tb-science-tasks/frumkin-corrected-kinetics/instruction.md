Determine the formal potential, the double-layer-corrected standard rate constant and transfer coefficient, and the diffusion coefficients of a one-electron redox couple from the cyclic voltammograms in `/root/data/voltammograms.csv`.

## Data

`/root/data/voltammograms.csv` — one row per recorded point, columns:

- `naf_M` — NaF concentration of the solution (mol/L): 0.01, 0.03, 0.1 or 0.5.
- `scan_rate_V_s` — scan rate (V/s): 0.05, 0.2, 1 or 5.
- `solution` — `analyte` (supporting electrolyte plus analyte) or `blank` (the same supporting electrolyte without analyte).
- `point` — index of the point within its voltammogram, starting at 0.
- `E_applied_V` — potential applied by the potentiostat between working and reference electrode (V vs SCE).
- `current_A` — measured current (A), IUPAC sign convention (anodic positive, cathodic negative).

There are 32 voltammograms: 4 electrolytes × 4 scan rates × 2 solutions. Each starts at −0.900 V (point 0), sweeps linearly to −1.350 V and back to −0.900 V at the stated rate, and is sampled every 1 mV. Each voltammogram uses a new drop. The drop is extruded at −0.900 V and then held at −0.900 V for 15.0 s in quiescent solution, and point 0 is recorded at the end of that hold. The start potential cannot be made more positive because the ligand of the complex is oxidised on mercury positive of about −0.85 V.

## Experimental facts

- **Electrode.** Hanging mercury drop, radius 0.400 mm, in a large cell; shielding of the drop by the capillary is negligible. Reference electrode SCE. Temperature 25.0 °C.
- **Solutions.** Deaerated aqueous NaF at the four concentrations. The analyte solutions also contain 0.200 mM of the complex $ \mathrm{[ML]^{2+}} $; $ \mathrm{[ML]^{+}} $ is initially absent.
- **Reaction.** $ \mathrm{[ML]^{2+} + e^- \rightleftharpoons [ML]^{+}} $ is a single outer-sphere electron-transfer step. Both species are soluble, neither adsorbs, and there is no coupled chemistry. Transport is by diffusion only: migration is negligible, and the analyte does not alter the double layer. The diffusion coefficients $ D_O $ (of $ \mathrm{[ML]^{2+}} $) and $ D_R $ (of $ \mathrm{[ML]^{+}} $) are not known and need not be equal.
- **Ohmic drop.** The uncompensated resistance between working and reference electrode, measured by impedance spectroscopy after the instrument's positive-feedback compensation, is 300 Ω (0.01 M), 110 Ω (0.03 M), 35 Ω (0.1 M) and 8 Ω (0.5 M). The potential of the drop differs from `E_applied_V` by the ohmic drop of the total current.
- **Double layer.** Neither Na⁺ nor F⁻ adsorbs specifically on mercury. The potential of zero charge is −0.472 V vs SCE in all four electrolytes. The compact (inner) layer has a capacitance of 20.0 µF/cm², independent of potential and electrolyte concentration. The relative permittivity of the solution is 78.36.
- **Kinetics to report.** $ k^0 $ and $ \alpha $ are the Butler–Volmer standard rate constant and cathodic transfer coefficient of the electron-transfer step after Frumkin correction for the diffuse double layer, with the reactants located at the outer Helmholtz plane. $ E^{0\prime} $, $ k^0 $ and $ \alpha $ defined this way are the same in all four electrolytes.
- **Constants.** F = 96485.33212 C/mol, R = 8.314462618 J/(mol K), vacuum permittivity 8.8541878128 × 10⁻¹² F/m.

## What to report

Write a single JSON object to `/root/results/kinetics.json` with exactly these five keys:

| key | type | unit | meaning |
|---|---|---|---|
| `E0_V_vs_SCE` | number | V vs SCE | formal potential $ E^{0\prime} $ |
| `k0_cm_s` | number | cm/s | double-layer-corrected standard rate constant $ k^0 $ |
| `alpha` | number | dimensionless | double-layer-corrected transfer coefficient $ \alpha $ |
| `D_O_cm2_s` | number | cm²/s | diffusion coefficient of $ \mathrm{[ML]^{2+}} $ |
| `D_R_cm2_s` | number | cm²/s | diffusion coefficient of $ \mathrm{[ML]^{+}} $ |

All values must be finite JSON numbers. All except `E0_V_vs_SCE` must be positive, and `alpha` must lie between 0 and 1. Any precision is accepted.

## Scoring

The outcome is pass or fail for the whole file. It passes only if all of the following hold, where relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $:

- `E0_V_vs_SCE` is within 0.005 V of the true value;
- `k0_cm_s` has relative error ≤ 0.25;
- `alpha` is within 0.04 (absolute) of the true value;
- `D_O_cm2_s` has relative error ≤ 0.06;
- `D_R_cm2_s` has relative error ≤ 0.10.

Only the shipped data are used; there are no held-out inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
