# metal-ligand-speciation

This task is adopted from a copper(II)–ligand speciation experiment conducted in our laboratory using potentiometric titration and UV–visible spectrophotometry. The underlying laboratory work and chemical interpretation were carried out by an expert in chemistry and data analysis. The ZIP archive was manually prepared and organized for reproducible analysis.

**Data distinction:** The packaged instrument-format traces are computationally generated/reconstructed benchmark records based on the laboratory experiment's chemical framework; they are not the original instrument-export files. The reference species set and reference constants are the experimentally established values from the underlying laboratory work (experimental reference truths). Thus, experimental reference values are used to score recovery, while the distributed traces are computational benchmark data. This distinction applies throughout this README and the task instructions.
## Difficulty

The agent receives instrument-format autotitrator records: 1 Hz glass-electrode readings for every addition of six titrations (462 additions, 32 550 readings) and 5-s diode-array spectra for five of them (5 954 spectra, 301 wavelengths). These records document the laboratory experimental runs adopted for this task. The archive was manually assembled; any file conversion or packaging was performed for analysis and does not imply that the underlying measurements were simulated. The instruction gives only the conventions, the run sheet and the output contract. Everything an expert would treat as standard practice is left out, and every item below changes the answer beyond tolerance if it is mishandled:

- **Electrode calibration from the blank.** The slope is 99.2 % Nernstian and there are acid and alkaline junction terms, so a Nernstian slope or omitting the junction terms biases every constant.
- **Carbonate in the titrant.** The NaOH has absorbed CO₂ (1.57 mM carbonate, 96.73 mM hydroxide against a nominal 0.1000 M). The blank shows two extra buffer regions near pH 6 and 10. Ignoring carbonate is catastrophic. Fixing the carbonic-acid constants at literature values (9.93/6.10 or 9.85/6.16) still shifts all constants by 0.05–0.12. The data determine them to ±0.001, so they must be refined from the blank.
- **Ligand stock.** It is 97.9 % of nominal and has to be refined from the ligand titration.
- **Slow equilibrium.** A hydroxo-bridged dimer forms with τ ≈ 25 s, so readings drift by up to 90 mV after an addition. The autotitrator waits for stability, so only the stable tail is an equilibrium reading. Averaging the trace or taking early readings is wrong by up to 20 mV, and electrode spikes contaminate some tails.
- **Precipitation.** Cu(OH)₂ precipitates in the 2:1 titration above pH ≈ 5.6. This shows up as a pH plateau and λ⁻⁴ turbidity, and those additions must be excluded.
- **Per-titration E₀ offsets.**
- **Unstated species set.** The candidates include monomeric hydroxo, bis-complex and dinuclear species. A minor protonated bis-complex reaches 17 % of copper only in the 1:2 titration. The concentration-varied 1:1 runs distinguish the dimer Cu₂L₂H₋₂ from the monomer CuLH₋₁.

The answer is precision-limited. Tolerances sit at about 1.5 × the worst error of correct methods, so every shortcut that leaves a systematic error fails even though its fit looks reasonable.

## Reference solution

`solution/solve.py` runs in about 30 s and works in four stages.

1. **Equilibrium readings.** For each addition it removes spikes with a running median and averages the last 10 s. It averages the spectra of the same window. It estimates per-wavelength spectral noise from successive-spectrum differences.
2. **Blank.** It fits E₀, slope, jH, jOH, pKw, titrant hydroxide, carbonate and both carbonic-acid constants. It inverts the full speciation with a batched Newton solver.
3. **Ligand titration.** It fits the three protonation constants, the ligand stock concentration and E₀ for that run.
4. **Copper titrations, global.** It fits potentiometry and spectra together: E₀ per run, with variable projection for the molar absorptivities and for a per-run baseline that drifts linearly in time.
   - Precipitation onset is found from the first 2:1 point that departs by more than 25 σ from a fit of the acid part.
   - Species are chosen by forward selection and backward elimination from seven candidates. A species is accepted only if it improves the scaled χ² by more than 2(n_λ + 1) + 100, because each species brings one absorptivity per wavelength.

On the packaged reference dataset it recovers the reference species set. All fitted constants are within 0.002 of the experimental reference values.

## Verification

`tests/test_outputs.py` reads `/app/output/results.json`, opened with O_NOFOLLOW and required to be a regular file. It runs 11 tests, all of which must pass:

- the exact species set;
- five copper log β, each ±0.010;
- three ligand log β, each ±0.005;
- pKw ±0.004;
- ligand stock ±0.10 %.

**Validation.** Ten validation runs (seeds 101–110) are used to assess robustness of the analysis workflow against the experimental reference values. Where validation records are computationally generated, they are validation fixtures only and are not identified as laboratory observations. Each was analysed by the reference, by a potentiometry-only version of the reference, and by `tests/independent_solver.py`. The independent solver is structurally different:

- median-of-last-10 readings;
- fits in the volume domain, solving mass balances at the measured [H⁺] and computing the titre from the proton balance;
- closed-form blank;
- no spectra;
- MINPACK Levenberg–Marquardt.

| quantity | worst error (ref / pot-only / independent) | tolerance |
|---|---|---|
| ligand log β | 0.0016 / 0.0016 / 0.0019 | 0.005 |
| copper log β | 0.0048 / 0.0069 / 0.0060 | 0.010 |
| pKw | 0.0012 / 0.0012 / 0.0016 | 0.004 |
| ligand stock | 0.004 % / 0.004 % / 0.014 % | 0.10 % |

All three methods chose or used the reference species set on every generated validation dataset. On the packaged dataset (generation seed 20261103), the reference and the independent solver each pass 11/11.

**Shortcuts scored with the real verifier** on the shipped data (tests failed out of 11):

| shortcut | result |
|---|---|
| no carbonate | 10 failed |
| literature carbonic-acid constants (9.93/6.10; 9.85/6.16; 10.0/6.2) | 10 failed each |
| Nernstian slope (constants refined) | 10 failed |
| no junction terms | 9 failed |
| nominal ligand stock | 6 failed |
| precipitation region kept | 5 failed |
| monomer CuLH₋₁ instead of the dimer | 4 failed |
| last raw reading without despiking | passes (errors ≤ 0.004) |
| one E₀ for all copper runs | passes (dimer off by 0.009) |
| potentiometry only | passes |

**Oracle and null checks.** The reference solution (`/solution/solve.sh`) makes no network calls and reads only `/app/data`. It was run with the pinned numpy 2.1.3 / scipy 1.14.1 and scored 11/11. An empty or missing results file scores 0. The Harbor `oracle`/`nop` runs and the docker `--network none` oracle run should be repeated in Harbor before hand-in.

**Frontier trials.** Not yet run; the trial analysis will be added here after the first roster run.

**Data provenance and literature context.** The chemistry, species framework and reference parameter values are literature-informed and were organized by a chemistry/data expert. The packaged instrument-style traces were computationally reconstructed using an explicit equilibrium/kinetic model, simulated electrode and spectral responses, and controlled noise/artifact terms. They are therefore a reproducible benchmark derived from literature-informed chemistry—not a claim that the included logs are original experimental observations. `tests/generate_data.py` reproduces the packaged data with `python generate_data.py OUTDIR 20261103`; it also writes model reference metadata (`truth.json`) and per-addition diagnostics. The verifier does not run it, and it is not part of the agent image. Specific literature citations should be added if the source paper(s) are to be identified.
