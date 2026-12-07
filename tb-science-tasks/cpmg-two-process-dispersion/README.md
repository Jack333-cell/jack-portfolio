# cpmg-two-process-dispersion

Which ¹⁵N sites exchange, how many independent exchange processes there are, which sites belong to which, and each process's k_ex, p_B and per-site |Δδ|, from raw two-field constant-time CPMG intensities with finite off-resonance refocusing pulses.

## Difficulty

Relaxation dispersion is how NMR spectroscopists map invisible minor conformers in proteins. A real domain often has several independent motions, plus many sites that do not exchange at all. The data are **synthetic** (generator `tests/generate_data.py` with `tests/cpmg.py`), so the truth is exact. Ten sites, two fields, 15 CPMG frequencies, raw intensities. The number of processes and the site membership are not stated; the answer is scored on that discrete structure as well as on the numbers.

1. **Off-resonance pseudo-dispersion.** The pulses are long (100–110 µs) and the sites sit up to 12.6 ppm (about 1 kHz) from the carrier. At non-exchanging sites far off resonance, the finite pulses alone give an apparent R₂,eff dispersion of about 2–2.6 s⁻¹ at 800 MHz, larger than that of the weakly exchanging site N7 (about 1.2 s⁻¹). Only a no-exchange model that contains offsets, B₁ and R₁ fits these sites; every textbook shortcut (Carver–Richards, ideal pulses, on-resonance propagation) or a dispersion-amplitude threshold declares a false exchanging site, **with χ²/dof ≈ 0.99**, so the fit gives no warning.
2. **Model selection.** The two processes (k_ex ≈ 1500 and 420 s⁻¹) must be separated and their number established by a significance test. One global process misfits strongly; three processes over-fit the inexact models (the off-resonance distortion of N1/N5 looks like a third process).
3. **Weak members.** N7 (|Δδ| 0.45 ppm) and N9 (0.30 ppm) have poorly determined single-site k_ex (and p_B at the bound); only a joint fit with the right partners places them.
4. **Ridge and signs.** k_ex, p_B and Δδ trade off within a process; Δδ signs are weakly observable through the off-resonance pulses.
5. **Field-specific R₂ and raw intensities**, as in a real analysis.

A model evaluation takes about 0.3 ms per site and field, so a careful analysis runs in seconds to minutes.

## Reference solution

`solution/solve.py` (about 15 s) uses the exact model from the instruction: a 7×7 augmented Bloch–McConnell generator with offsets, B₁, R₁, R₂ and exchange; free-precession propagators from one eigendecomposition; pulse by matrix exponential; CPMG element raised to N = 2ν_CPMG T.

1. **Per site:** exact no-exchange fit and two-site exchange fit (multi-start in k_ex, Δδ and sign). Noise per site and field from the exchange-fit residuals. Exchange accepted if Δχ² > 30.
2. **Structure:** sites with well-determined k_ex clustered in ln k_ex; global fits with 1, 2, 3 processes, each weak site tried in every process; an extra process or reassignment is kept only if Δχ² > 30.
3. **Final** global fit with sparse-Jacobian least squares and a per-site sign check.

## Verification

`tests/test_outputs.py` reads `/root/results/exchange_processes.json`. Contract check first: regular file (non-blocking open, no symlinks), JSON with no duplicate keys, only `processes`, a non-empty list of objects with exactly `kex_per_s`, `pB`, `dw_ppm`; finite positive numbers, p_B < 0.5, known site names, no site in two processes. Then: exact exchanging-site set; exact grouping; k_ex and p_B of each true process (matched by site set); |Δδ| of each exchanging site. All 14 checks must pass for reward 1. Truth is by construction (generator inputs).

**Calibration** (reference on 20 further noise realisations; the structure was recovered correctly in 20/20):

| quantity | bias | σ | worst | |bias| + 5σ | tolerance |
|---|---|---|---|---|---|
| k_ex fast / slow | −0.08 / +0.53 % | 0.76 / 2.26 % | 1.6 / 5.5 % | 3.9 / 11.8 % | 12 % |
| p_B fast / slow | −0.08 / −0.12 % | 0.71 / 1.15 % | 1.4 / 2.9 % | 3.7 / 5.9 % | 6 % |
| |Δδ| strongest need (N3) | +0.32 % | 0.82 % | 1.7 % | 0.151 ppm | 0.152 ppm |
| |Δδ| weak site N7 | +0.06 % | 2.67 % | 4.9 % | 0.060 ppm | 0.064 ppm |

The |Δδ| tolerance 0.03|Δδ| + 0.05 ppm covers |bias| + 5σ at every site; one rule for all processes keeps the number of processes unstated. All 20 realisations score reward 1.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier; no shared code): R₂,eff space with a pooled replicate noise level; eigendecomposition propagators including the CPMG-element power; exchange per site by F-test (p < 10⁻⁴); processes found **bottom-up** by merging the cheapest pair of groups while Δχ² stays below the 1 − 10⁻⁴ quantile of χ²(2). Verifier **reward 1**: k_ex +0.91 / +0.98 %, p_B +0.64 / −0.11 %, |Δδ| errors ≤ 0.026 ppm.

**Rejected routes** (same machinery, scored by the verifier, all reward 0):

| route | reported structure | χ²/dof | failed checks |
|---|---|---|---|
| Carver–Richards | N8 falsely exchanging; 3 processes | 0.99 | 8 |
| exact propagation, on resonance | N8 falsely exchanging; 3 processes | 0.99 | 6 |
| exact propagation, ideal pulses | N8 falsely exchanging; 3 processes | 0.99 | 6 |
| exact fits, exchange by R₂,eff range > 0.5 s⁻¹ | N4 falsely exchanging | 0.98 | 4 |
| one global process | all 7 together | 29.7 | 10 |

**Runs**: oracle → 1 (14/14), nop → 0, on Python 3.12 with numpy 1.26.4, scipy 1.13.1, pandas 2.2.2; math libraries pinned to one thread. Harbor oracle/nop and roster runs are still to be done (no Docker in the authoring workspace).

**Data checksums (sha256)**:
`cpmg_intensities.csv` d19b38a4072d957fcc145cc675d405ae2618402b149682622bfed39a29a35793  
`experiment.json` 9272085fc9ee70a3b674d28d2784727008f88c42267e3a096fa2d519664098d7  
