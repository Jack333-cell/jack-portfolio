# Rovibrational analysis of a hot H–Y diatomic: two isotopologues, hot bands and an uncalibrated spectrometer

Two high-resolution infrared absorption spectra of a heated gas cell containing the hydride diatomic H–Y were recorded with the same spectrometer in one session. Extract the molecular constants listed below from these spectra and write them to `/app/results.json`.

Use only the supplied data; do not use literature constants. The conventions that define every required value (isotopologue masses, bands present, term-value expansion, intensity law, physical constants) are in `/app/data/MODEL.md`.

## Input files

| File | Content |
|---|---|
| `/app/data/fundamental.csv` | columns `wavenumber_cm-1,absorbance`; region of the $ \Delta v = 1 $ bands ($ v = 1 \leftarrow 0 $ and the hot band $ v = 2 \leftarrow 1 $) |
| `/app/data/overtone.csv` | same format; region of the $ \Delta v = 2 $ bands ($ v = 2 \leftarrow 0 $ and the hot band $ v = 3 \leftarrow 1 $) |
| `/app/data/cal_lines.csv` | exact vacuum wavenumbers (cm⁻¹) of lines of a reference gas that was co-recorded with both spectra |
| `/app/data/MODEL.md` | model specification: what the spectra contain and the equations that define the required values |

## Required output: `/app/results.json`

```json
{
  "isotopologue_A": {
    "nu0_fundamental": 0.0, "nu0_overtone": 0.0, "nu0_hot": 0.0,
    "B0": 0.0, "B1": 0.0, "B2": 0.0, "B3": 0.0, "D0": 0.0,
    "omega_e": 0.0, "omega_e_x_e": 0.0, "omega_e_y_e": 0.0,
    "B_e": 0.0, "alpha_e": 0.0, "gamma_e": 0.0
  },
  "isotopologue_B": { "...": "same fourteen keys as isotopologue_A" },
  "r_e_angstrom": 0.0,
  "fraction_A": 0.0,
  "T_rot_K": 0.0
}
```

- `/app/results.json` holds one JSON object with five required keys: `isotopologue_A` and `isotopologue_B`, each a JSON object, and `r_e_angstrom`, `fraction_A` and `T_rot_K`, each a JSON number. Each isotopologue object holds the same fourteen keys, each a JSON number: `nu0_fundamental`, `nu0_overtone`, `nu0_hot`, `B0`, `B1`, `B2`, `B3`, `D0`, `omega_e`, `omega_e_x_e`, `omega_e_y_e`, `B_e`, `alpha_e` and `gamma_e`.
- `nu0_fundamental` is $ E(1, 0) $, `nu0_overtone` is $ E(2, 0) $ and `nu0_hot` is $ E(2, 0) - E(1, 0) $: band origins of the $ 1 \leftarrow 0 $, $ 2 \leftarrow 0 $ and $ 2 \leftarrow 1 $ bands in cm⁻¹, true vacuum wavenumbers.
- `B0` to `B3` are $ B_v $ for $ v = 0 $ to $ 3 $; `D0` is $ D_v $ for $ v = 0 $; `omega_e`, `omega_e_x_e`, `omega_e_y_e`, `B_e`, `alpha_e`, `gamma_e` are the equilibrium constants. All are in cm⁻¹, as defined in `MODEL.md`.
- `fraction_A` is $ f_A $, `T_rot_K` is $ T $ in kelvin, and `r_e_angstrom` is $ r_e $ in Å.
- `/app/results.json` must be a regular file (not a symbolic link).
- Every number anywhere in `/app/results.json` must be finite (no `NaN` or `Infinity`, including in any extra keys), and every required value must be a JSON number. Extra keys are allowed.

## Required accuracy

Every reported value must satisfy its relative tolerance, $ |\text{reported} - \text{true}| \le \text{tol} \times |\text{true}| $, where the true values are not supplied. Every required value in `/app/results.json` must meet its tolerance simultaneously; meeting only some values does not satisfy the complete-output requirement.

| Quantity | Relative tolerance |
|---|---|
| `nu0_fundamental` (each isotopologue) | $ 2\times10^{-7} $ |
| `nu0_overtone` (each isotopologue) | $ 1.2\times10^{-7} $ |
| `nu0_hot` (each isotopologue) | $ 2\times10^{-7} $ |
| `B0`, `B1`, `B2`, `B3`, `B_e` (each isotopologue) | $ 5\times10^{-6} $ |
| `D0` (each isotopologue) | $ 1\times10^{-3} $ |
| `alpha_e` (each isotopologue) | $ 2.7\times10^{-5} $ |
| `gamma_e` (each isotopologue) | $ 2\times10^{-3} $ |
| `omega_e` (each isotopologue) | $ 2\times10^{-6} $ |
| `omega_e_x_e` (each isotopologue) | $ 8\times10^{-5} $ |
| `omega_e_y_e` (each isotopologue) | $ 0.3 $ |
| `r_e_angstrom` | $ 1.7\times10^{-6} $ |
| `fraction_A` | $ 1.6\times10^{-3} $ |
| `T_rot_K` | $ 2.7\times10^{-3} $ |

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
