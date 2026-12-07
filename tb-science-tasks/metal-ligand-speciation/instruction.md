# Copper(II) speciation from laboratory-derived benchmark titration records

Identify the copper–ligand species formed in the titration records in `/app/data` and determine their formation constants, together with the ligand protonation constants, the ionic product of water in the medium, and the ligand stock concentration.
## Experimental design

Six titrations were represented one after another in the same thermostatted, stirred vessel, sealed under N₂, at 25.0 °C. All solutions, including the titrant, contain 0.10 M KNO₃. Each titration starts from the stock volumes listed in `run_sheet.json`, made up to 20.000 mL, and is titrated with NaOH from an automatic burette:

- `B`: nitric acid only;
- `R1`: ligand and nitric acid;
- `R2` to `R5`: copper(II), ligand and nitric acid at different copper and ligand concentrations.

`run_sheet.json` also gives the concentrations of the stock solutions. The copper and nitric acid stock concentrations on the sheet are exact, and the copper stock also contains the free nitric acid listed there. The NaOH concentration on the sheet is the nominal value of the reagent bottle. The titrant was stored without CO₂ protection: it contains carbonate from absorbed CO₂, and neither its hydroxide nor its carbonate concentration is known. The carbonate equilibria (CO₃²⁻, HCO₃⁻, H₂CO₃ in the closed vessel) are part of every titration's mass balance, and their protonation constants in this medium are not given.

After each addition the autotitrator logged the cell potential (mV) of a combined glass electrode at 1 Hz until its stability criterion was met, then made the next addition. During titrations `R1` to `R5`, a dip probe (1.000 cm path) recorded an absorbance spectrum from 300 to 900 nm every 5 s.

## Files

- `<run>_potentiometry.csv` (all six runs). Columns: `addition` (0 is the reading before the first addition), `time_s` (seconds since that addition), `titrant_volume_mL` (cumulative titrant volume delivered), `E_mV`.
- `<run>_spectra.csv` (`R1` to `R5`). Columns: `addition`, `time_s`, `titrant_volume_mL`, then `A300` … `A900`, the absorbances at 300 to 900 nm in 2 nm steps.
- `run_sheet.json`.

## Conventions

- The glass electrode responds as $ E = E_0 + s \log_{10}[\mathrm{H}] + j_\mathrm{H}[\mathrm{H}] + j_\mathrm{OH}[\mathrm{OH}] $, where the slope $ s $ and the junction coefficients $ j_\mathrm{H} $ and $ j_\mathrm{OH} $ are the same in all six titrations and $ E_0 $ may differ from one titration to the next. None of these is given.
- The only soluble copper species are copper–ligand species $ \mathrm{Cu}_p\mathrm{L}_q\mathrm{H}_r $ (with $ p \ge 1 $, $ q \ge 1 $) and free Cu²⁺; hydrolysis of free Cu²⁺ in solution and copper–carbonate complexes are negligible. The ligand does not absorb between 300 and 900 nm.
- All constants are concentration constants in this medium at 25.0 °C, with concentrations in mol L⁻¹.
- L is the fully deprotonated ligand. The ligand protonation constants are cumulative: $ \beta_{\mathrm{H}_n\mathrm{L}} = [\mathrm{H}_n\mathrm{L}] / ([\mathrm{L}][\mathrm{H}]^n) $ for $ n = 1, 2, 3 $.
- A copper–ligand species $ \mathrm{Cu}_p\mathrm{L}_q\mathrm{H}_r $ (with $ p \ge 1 $, $ q \ge 1 $) has the overall constant $ \beta_{pqr} = [\mathrm{Cu}_p\mathrm{L}_q\mathrm{H}_r] / ([\mathrm{Cu}]^p [\mathrm{L}]^q [\mathrm{H}]^r) $, where [Cu] is free Cu²⁺ and [H] is free H⁺. A negative $ r $ denotes a deprotonated or hydroxo species, so CuL(OH) is $ (p, q, r) = (1, 1, -1) $. Charges are omitted.
- $ \mathrm{p}K_\mathrm{w} = -\log_{10}([\mathrm{H}][\mathrm{OH}]) $ in this medium.

## Output

Write `/app/output/results.json` with this structure:

```json
{
  "copper_species": [
    {"p": 1, "q": 1, "r": 0, "log_beta": 0.0}
  ],
  "ligand_log_beta": {"HL": 0.0, "H2L": 0.0, "H3L": 0.0},
  "pKw": 0.0,
  "ligand_stock_mM": 0.0
}
```

The file is a JSON object containing these four keys:

- `copper_species`: a list with one object for each of the five soluble copper–ligand species that form in these titrations. Each object has the integer keys `p`, `q` and `r` and the number `log_beta`, its $ \log_{10} \beta_{pqr} $.
- `ligand_log_beta`: an object with the keys `HL`, `H2L` and `H3L`. Each value is a number, the cumulative $ \log_{10} \beta_{\mathrm{H}_n\mathrm{L}} $ for $ n = 1 $, 2 and 3 respectively.
- `pKw`: a number, $ \mathrm{p}K_\mathrm{w} $ of the medium.
- `ligand_stock_mM`: a number, the actual ligand concentration of the ligand stock solution in mmol L⁻¹.

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task.

- `copper_species` has exactly five entries, and their set of $ (p, q, r) $ is exactly the set of copper–ligand species formed in these titrations.
- Each listed $ \log_{10} \beta_{pqr} $ is within ±0.010 of its experimental reference value.
- Each ligand $ \log_{10} \beta_{\mathrm{H}_n\mathrm{L}} $ is within ±0.005 of its experimental reference value.
- `pKw` is within ±0.004 of its experimental reference value.
- `ligand_stock_mM` is within ±0.10 % of its experimental reference value.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
