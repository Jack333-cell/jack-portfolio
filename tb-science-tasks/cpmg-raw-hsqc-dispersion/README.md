# cpmg-raw-hsqc-dispersion

From raw two-field 2D ¹H–¹⁵N constant-time CPMG planes: which sites of a protein domain exchange, how many independent exchange processes there are, which sites belong to which, and each process's k_ex, p_B and per-site |Δδ|, with finite off-resonance refocusing pulses.

## Difficulty

This is a complete relaxation-dispersion analysis as an NMR spectroscopist does it, starting from the spectra. The data are **synthetic** (generator `tests/generate_data.py` with `tests/cpmg.py`), so the truth is exact. The agent gets 38 raw planes (2 fields × 19; 480 × 384 points each) and the assignment table. The number of processes and the site membership are not stated, and the discrete structure is scored. Every stage has its own trap:

1. **Peak deconvolution.** Two pairs of sites overlap heavily: the weak P2 site N9 under the strong P1 site N3, and the non-exchanging N4 under the strong P1 site N5. An impurity sits next to the weak P1 site N7. Peak heights or box sums mix the partners' dispersions: N4 looks exchanging and N9 joins P1. Only a joint lineshape fit with shapes shared across planes separates them.
2. **Scans and offsets.** The reference planes have 16 scans and the CPMG planes 8. Ignoring this leaves a constant factor that R₂ almost absorbs (χ²/dof 1.25), but the structure comes out wrong.
3. **Off-resonance pseudo-dispersion.** With long pulses (100–110 µs) and sites up to 12.6 ppm off the carrier, the non-exchanging sites N4 and N8 show apparent dispersion. Carver–Richards, ideal-pulse or on-resonance models, or a dispersion-amplitude threshold, declare false exchanging sites. Only the exact no-exchange model with offsets, B₁ and R₁ fits them.
4. **Model selection.** There are two processes (k_ex 1500 and 420 s⁻¹). The weak members N7 (0.45 ppm) and N9 (0.30 ppm) are placed only by joint fits and significance tests.
5. **Ridge and signs.** k_ex, p_B and Δδ trade off; signs of Δδ are weakly observable.

## Reference solution

`solution/solve.sh` runs `solution/solve.py` (about 14 s), which first calls `solution/extract.py`.

- **Extraction.** Planes are divided by scans. On the scan-weighted mean plane, every listed site starts at its exact ¹⁵N and listed ¹H shift. Residual maxima above 12σ, outside the listing tolerance of every site, become unassigned components. Clustered components are fitted with Lorentzian products plus a constant (variable projection, full-grid shapes for the residual). Then each plane is solved linearly with the shapes fixed.
- **Dispersion.** An exact 7×7 Bloch–McConnell model (offsets, B₁, R₁, R₂, exchange). Per site: no-exchange vs exchange fits, accepted at Δχ² > 30, with noise from residuals. Sites are clustered in ln k_ex, with global fits for 1–3 processes, weak sites tried in every process, and extra structure kept only at Δχ² > 30. Final sparse-Jacobian global fit with a per-site sign check.

## Verification

`tests/test_outputs.py` reads `/root/results/exchange_processes.json`. Contract check: regular file (non-blocking open, no symlinks), JSON with no duplicate keys, only `processes`, a non-empty list of objects with exactly `kex_per_s`, `pB`, `dw_ppm`, finite positive numbers, p_B < 0.5, known sites, no site twice. Then: exact exchanging set, exact grouping, k_ex and p_B per true process (matched by site set), |Δδ| per site. All 14 checks must pass for reward 1. Truth is by construction (generator inputs).

**Calibration** (reference pipeline on 20 further noise realisations; structure correct 20/20):

| quantity | bias | σ | worst | |bias| + 5σ | tolerance |
|---|---|---|---|---|---|
| k_ex P1 / P2 | −0.27 / −0.56 % | 1.06 / 1.99 % | 2.3 / 4.2 % | 5.6 / 10.5 % | 12 % |
| p_B P1 / P2 | −0.14 / +0.32 % | 0.83 / 1.05 % | 1.5 / 2.6 % | 4.3 / 5.6 % | 6 % |
| |Δδ| N7 (tightest) | −0.48 % | 2.75 % | 7.2 % | 0.064 ppm | 0.073 ppm |
| |Δδ| N9 | −1.32 % | 3.05 % | 6.9 % | 0.050 ppm | 0.065 ppm |

The |Δδ| tolerance is 0.05|Δδ| + 0.05 ppm, a single rule so that the number of processes stays unstated. All 20 score reward 1.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier; no shared code):

- peak picking first, with Hungarian matching of maxima to listed sites and hidden partners added at listed positions;
- shapes from a nonlinear fit of the two reference planes only;
- dispersion in R₂,eff space with pooled replicate noise and eigendecomposition propagators;
- F-tests, and processes found bottom-up by merging groups.

Verifier **reward 1** (k_ex −1.9 / −0.6 %, p_B −1.9 / +0.2 %, |Δδ| ≤ 0.06 ppm).

**Rejected routes** (same machinery otherwise, scored by the verifier, all reward 0):

| route | reported grouping | χ²/dof | failed |
|---|---|---|---|
| peak heights (±2-point maximum) | {N1,N3,N4,N5,N7,N9} {N2,N6} | 2.76 | 11 |
| box sums | {N1,N3,N4,N5,N9} {N2,N6}; N7 lost | 2.20 | 9 |
| scans ignored | {N3,N5,N7} {N1} {N2,N6,N9} | 1.25 | 4 |
| Carver–Richards | N8 added to P1 | 1.31 | 7 |
| on-resonance / ideal pulses | N4, N8 added; 3 processes | 12–14 | 6–8 |
| R₂,eff-range threshold | N4 added; 3 processes | 1.09 | 5 |
| one global process | all seven together | 39.7 | 11 |

**Runs**: oracle → 1 (14/14), nop → 0, on Python 3.12 with numpy 1.26.4, scipy 1.13.1, pandas 2.2.2; math libraries pinned to one thread. Harbor oracle/nop and roster runs are still to be done (no Docker in the authoring workspace).

**Data checksums (sha256)**:
`hsqc_planes_600MHz.npy` f1265f90e0256caac85e576d75e9846925493a9595c5275a86276cc7f498e06a  
`hsqc_planes_800MHz.npy` 5e4133e6b7920dd929995614593eb0406dd9f825870562496d902f4558c298ea  
`planes.csv` 9c2c258ad2310d3b124698fc7d5fee31b2c0602ccb1a34b8eda1dca6cdf87a47  
`experiment.json` 819288bd7292e15b8689d724709833922971bacf36d43620a5e20aaec3c78fc4  
