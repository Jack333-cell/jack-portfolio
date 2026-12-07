# cpmg-three-process-hsqc

From raw two-field 2D ¹H–¹⁵N constant-time CPMG planes: which sites of a protein domain exchange, how many independent exchange processes there are, which sites belong to which, and each process's k_ex, p_B and per-site |Δδ|, with finite off-resonance refocusing pulses.

## Difficulty

This is a complete relaxation-dispersion analysis starting from the spectra. The data are **synthetic** (generator `tests/generate_data.py` with `tests/cpmg.py`), so the truth is exact. The agent gets 38 raw planes and the assignment table for 12 sites. The number of processes and the site membership are not stated, and the discrete structure is scored.

1. **Peak deconvolution.** Two pairs of sites overlap heavily (N9 under N3, the non-exchanging N4 under N5), and an impurity sits next to N7. Peak heights or box sums mix the partners' dispersions.
2. **Scans and offsets.** References have 16 scans and CPMG planes 8, with a constant offset in every plane.
3. **Off-resonance pseudo-dispersion.** With 100–110 µs pulses and sites up to 12.6 ppm off the carrier, the non-exchanging sites N4 and N8 show apparent dispersion. Only the exact no-exchange model fits them.
4. **Three processes, one of them slow** (k_ex 1500, 420 and 150 s⁻¹). Merging the slow process into another costs Δχ² ≥ 320.
5. **Weak members near the decision limit.** N7 (0.32 ppm) and N9 (0.26 ppm) belong to P1 and P2. The wrong placement of N9 costs only Δχ² ≈ 24, and of N7 ≈ 43. Giving either its own process **lowers** χ² by 1–5. Lowest-χ² or AIC-style choices therefore over-split; only a proper significance test keeps the true structure.

## Reference solution

`solution/solve.py` (about 35 s) first calls `solution/extract.py`.

- **Extraction.** Planes are divided by scans. Lorentzian-product shapes are fitted on the scan-weighted mean plane, with listed sites plus residual maxima outside the listing tolerance. Each plane is then solved linearly with the shapes fixed.
- **Dispersion.** Exact 7×7 Bloch–McConnell model with offsets, B₁, R₁, R₂ and exchange.
  - Per site: no-exchange vs exchange fit, accepted at Δχ² > 30.
  - Structure: k_ex clustering of well-determined sites, with global fits for 1–3 processes.
  - Every weak-site subset is tried as a new process; weak sites are re-placed.
  - Backward merging of any two processes whose merge costs Δχ² < 30.
  - Final global fit with a per-site sign check.

## Verification

`tests/test_outputs.py` reads `/root/results/exchange_processes.json`.

- **Contract:** a regular file, JSON with no duplicate keys, only `processes`, objects with exactly `kex_per_s`, `pB` and `dw_ppm`, finite positive numbers, p_B < 0.5, known sites, no site listed twice.
- **Correctness:** the exact exchanging set, the exact grouping, k_ex and p_B per true process (matched by site set), and |Δδ| per site.

All 18 checks must pass for reward 1. Truth is by construction (generator inputs).

**Calibration** (reference pipeline on 20 further noise realisations; structure correct 20/20, all reward 1):

| quantity | bias | σ | worst | |bias| + 5σ |
|---|---|---|---|---|
| k_ex P1 / P2 / P3 | −0.1 / −0.3 / −0.9 % | 0.7 / 2.3 / 7.8 % | 1.5 / 4.3 / 15.5 % | 3.7 / 11.5 / 39.7 % |
| p_B P1 / P2 / P3 | +0.1 / −0.0 / +1.8 % | 0.9 / 1.1 / 5.8 % | 2.3 / 2.0 / 12.1 % | 4.5 / 5.3 / 30.7 % |
| |Δδ| N7 / N9 | +0.3 / −0.3 % | 5.4 / 3.3 % | 12.9 / 6.8 % | 0.087 / 0.044 ppm |
| |Δδ| N11 / N12 | −1.1 / −0.8 % | 2.2 / 2.0 % | 3.9 / 4.1 % | 0.144 / 0.097 ppm |

The tolerances are a single rule for all processes, so the number of processes stays unstated: k_ex 40 %, p_B 32 %, |Δδ| 0.05|Δδ| + 0.09 ppm. These are set by the slow process P3, whose k_ex and p_B are correlated.

**Independent correct method** (`tests/independent_solver.py`, not run by the verifier; no shared code):

- peak picking with Hungarian matching, and shapes from the reference planes only;
- R₂,eff space with pooled replicate noise and eigendecomposition propagators;
- F-tests, and processes found bottom-up by merging while Δχ² stays below the 1 − 10⁻⁴ quantile of χ²(2).

Verifier **reward 1** (k_ex −2.0 / −0.7 / +14.2 %, p_B −1.9 / +0.3 / −8.8 %, |Δδ| ≤ 0.06 ppm).

**Rejected routes** (same machinery otherwise, scored by the verifier, all reward 0):

| route | reported grouping | failed |
|---|---|---|
| extra process accepted at Δχ² > 4 (AIC-like) | N7 split off: 4 processes | 18 |
| peak heights | {N1,N3,N5} {N9} {N2,N6} {N4,N11,N12} | 13 |
| box sums | {N1,N3,N5,N9} {N4} {N2,N6,N11,N12} | 13 |
| scans ignored | N1 split off from P1 | 4 |
| Carver–Richards | N8 added to P3 | 4 |

**Runs**: oracle → 1 (18/18), nop → 0, on Python 3.12 with numpy 1.26.4, scipy 1.13.1, pandas 2.2.2; threads pinned to 1. Harbor oracle/nop and roster runs are still to be done.

**Data checksums (sha256)**:
`hsqc_planes_600MHz.npy` 582160f5c03d501e18bc5570edb5ecb452b5cfa848732b85bd7b4958525ff3e0  
`hsqc_planes_800MHz.npy` 2f652d3f200b4de5c6340c0d7d16731403454447db25b258222dd7191ec7e31e  
`planes.csv` 9c2c258ad2310d3b124698fc7d5fee31b2c0602ccb1a34b8eda1dca6cdf87a47  
`experiment.json` 5af952d1b0223ec2a0dcf7d70f862d9cd12f3430f12aff9c20014c6660e6577f  
