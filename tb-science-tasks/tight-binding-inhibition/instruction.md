Determine the steady-state kinetic constants of a hydrolase, the inhibition constants and mechanism of an inhibitor, and the concentration of catalytically active enzyme in the assay, from the fluorescence progress curves and product calibration in `/root/data/`.

## Data

`/root/data/progress_curves.csv` — one row per fluorescence read, columns:

- `well` — well identifier (string).
- `replicate` — 1 or 2; each substrate/inhibitor combination was run in two wells.
- `substrate_uM` — total substrate concentration in the well at $ t = 0 $ (µM).
- `inhibitor_nM` — total inhibitor concentration in the well (nM).
- `time_s` — time after reaction start (s); reads every 20 s from 0 to 600 s.
- `rfu` — raw fluorescence (relative fluorescence units), unprocessed reader output.

There are 120 wells: 6 substrate levels (5, 10, 20, 40, 80, 160 µM) × 10 inhibitor levels (0 to 30 nM) × 2 replicates.

`/root/data/product_calibration.csv` — standards of pure fluorescent product prepared in reaction buffer containing substrate at each of the six assay substrate levels, without enzyme, read in the same plate type, volume and reader settings as the reactions. Columns: `substrate_uM` (µM), `product_uM` (µM), `replicate` (1–3), `rfu`.

## Assay facts

- Every well contains the same enzyme preparation at a nominal 20 nM, determined by protein assay. The fraction of catalytically competent active sites in this preparation has not been determined.
- Enzyme and inhibitor were pre-incubated together, without substrate, until binding reached equilibrium; reactions were started by adding substrate at $ t = 0 $. All concentrations given are final in-well concentrations, and the pre-incubation was at the same enzyme and inhibitor concentrations. The read at `time_s = 0` reflects the well at initiation.
- The inhibitor is slow-binding. In separate experiments, both the onset of inhibition after mixing enzyme with inhibitor and the recovery of activity after rapid dilution of the enzyme–inhibitor complex take minutes. Its association and dissociation rate constants have not been measured. Inhibitor binding to $ \mathrm{E} $ and to $ \mathrm{ES} $ each occurs in a single step, without detectable intermediates. Substrate binding to the enzyme is rapid relative to the 20 s read interval.
- Each catalytic turnover converts one substrate into one fluorescent product, irreversibly. The product does not inhibit the enzyme, and the enzyme loses no activity over the 600 s run.
- The data are as exported by the reader; no reads have been removed or corrected.

## What to report

Report constants for the scheme in which the inhibitor $ \mathrm{I} $ may bind free enzyme $ \mathrm{E} $ (equilibrium dissociation constant $ K_i $) and the enzyme–substrate complex $ \mathrm{ES} $ (equilibrium dissociation constant $ \alpha K_i $), the $ \mathrm{ESI} $ complex is catalytically inactive, and the uninhibited enzyme follows Michaelis–Menten kinetics with constants $ K_m $ and $ k_{cat} $. $ k_{cat} $ is the turnover number per catalytically active site.

Write a single JSON object to `/root/results/inhibition_constants.json` with exactly these six keys:

| key | type | unit | meaning |
|---|---|---|---|
| `km_uM` | number | µM | Michaelis constant $ K_m $ of the uninhibited enzyme |
| `kcat_per_s` | number | s⁻¹ | turnover number per active site $ k_{cat} $ |
| `ki_nM` | number | nM | dissociation constant $ K_i $ of the $ \mathrm{EI} $ complex |
| `alpha` | number | dimensionless | ratio of the $ \mathrm{ESI} $ dissociation constant to $ K_i $ |
| `active_enzyme_nM` | number | nM | concentration of catalytically active sites in each well |
| `mechanism` | string | — | one of `competitive`, `uncompetitive`, `noncompetitive`, `mixed` |

All numbers must be finite and positive; any precision is accepted. Mechanism labels are defined by the scheme above: `competitive` — the inhibitor binds only $ \mathrm{E} $; `uncompetitive` — it binds only $ \mathrm{ES} $; `noncompetitive` — it binds $ \mathrm{E} $ and $ \mathrm{ES} $ with equal affinity ($ \alpha = 1 $); `mixed` — it binds both with unequal affinity.

## Scoring

The outcome is pass or fail for the whole file. It passes only if all of the following hold, where relative error means $ |x_{\text{reported}} / x_{\text{true}} - 1| $:

- `km_uM`, `kcat_per_s` and `active_enzyme_nM` each have relative error ≤ 0.10;
- `ki_nM` has relative error ≤ 0.25;
- `alpha` has relative error ≤ 0.30;
- `mechanism` is exactly the correct label.

Only the shipped data are used; there are no held-out inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
