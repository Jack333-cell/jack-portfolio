# Expert solution: sensitiser_ic50_shift_plate_effects

## Answer

```json
{"CTX11_IC50_single_uM": 4.041703957167141, "IC50_shift_log2": 1.7916256385675275, "followup_decision": "advance"}
```

Tolerances (absolute):
- CTX11_IC50_single_uM: 0.305 uM, so the accepted interval is 3.737–4.347;
- IC50_shift_log2: 0.110 log2, so the accepted interval is 1.682–1.902, entirely above the 1.0 advance cut-off;
- followup_decision: exact.

CTX-11 alone halves the viable-cell number at 4.04 uM. With 2 uM SN-404 it does so at 1.17 uM, a 3.5-fold shift, so the programme advances.

## Analysis of released files

Join `plate_reads.tsv` and `plate_map.tsv` by plate and well. The estimand is the absolute IC50 of each arm: the concentration the cells actually received at which viability is half that of the same plate's untreated wells. The shift is the log2 ratio of the two IC50s.

**Layout.** On every plate, columns 1 and 12 are medium-only blanks, columns 2–7 hold the CTX-11 series (rows A–H, low to high), and columns 8–11 hold the untreated wells (vehicle on P1/P2, SN-404 alone on P3/P4).

**D1. Blank floor.** The blanks have medians of 4,406 / 4,535 / 5,841 / 5,794 on P1–P4, about 9% of the untreated signal. Subtract each plate's blank median.

**D2. Untreated reference.**
- Untreated signal falls steadily down the plate, from 63,085 (row B) to 49,828 (row G).
- The edge rows A (43,296) and H (33,019) are lower still, from evaporation.
- The rows are the dose series, so a single plate-wide reference mis-scales each dose by a different amount.
- Normalise each treated well to the mean of the four untreated wells in its own plate and row. That also cancels the edge-row loss, because treated and untreated wells in rows A and H are depressed together.
- On P3/P4 the untreated wells received SN-404 alone, which matches "otherwise identically treated".

**D3. Plate gain.** P3/P4 untreated wells and blanks both read about 1.3x P1/P2. Viability is formed within each plate before pooling.

**D4. The delivered concentration of dilution row C.**
- `dilution_plate_log.tsv` gives each dilution-plate row's source stock and volumes. Delivered concentration = source_stock_uM x transfer_uL / final_volume_uL.
- Rows A, B and D–H agree with the recorded concentrations to rounding (0.68, 1.09, 2.80, 4.45, 7.15, 11.40, 18.25 uM).
- Row C was drawn from the 2 uM working stock (WS-C), while its neighbours A and B used the 10 uM stock (WS-B). The 34.8 uL volume is the one calculated for 10 uM. So row C delivered 2.0 x 34.8 / 200 = **0.348 uM**, against the 1.74 uM recorded in `plate_map.tsv`.
- The response data agree independently. At recorded concentrations, row C's viability (1.00 alone, 0.95 with SN-404) sits above the lower 1.09 uM row (0.90, 0.54) on all four plates and in both arms. Its raw signal is also higher (P1 52,848 vs 50,050; P3 64,170 vs 42,561).
- A leave-one-dose-out fit puts row C +0.41 off the curve; once it is set aside, every other dose is within 0.04. Placed at 0.348 uM, row C sits on the curve, with every leave-one-out residual within 0.05.

**D5. Fit and read-out.**
- A Hill curve is fitted per arm to every well's viability at the delivered concentrations, with the top fixed at 1 and the bottom free.
- The plateaus are about 0.27 (alone) and 0.08 (with SN-404). The absolute IC50 is therefore solved at viability 0.5, not the fitted midpoint.
- Result: IC50 alone 4.0417 uM; with SN-404 1.1674 uM; shift log2(4.0417 / 1.1674) = 1.7916; `advance`.

## Defensible alternatives

All pass (distance in tolerances).

| Decision point | Alternative | Result | Distance |
|---|---|---|---|
| D1 | blank mean | 4.041 / 1.792 | 0.00 |
| D1 | blank estimate ×0.9 / ×1.1 | — | 0.17 / 0.16 |
| D2 | row median | 4.064 / 1.805 | 0.12 |
| D2 | reference ×0.975 / ×1.025 (one standard error of a four-well mean) | — | 0.37 / 0.40 |
| D4 | recorded concentrations with row C excluded (found by leave-one-out residuals) | 4.038 / 1.793 | 0.01 |
| D4 | row C's concentration re-inferred from the curve | 4.038 / 1.793 | 0.01 |
| D4 | residual thresholds 0.10, 0.25 or 0.35 for that exclusion | identical | 0.01 |
| D4 | delivered concentrations with a Tukey-bisquare robust fit | 4.038 / 1.785 | 0.06 |
| D4 | also excluding edge dose rows A and/or H, including with a free-top fit | — | ≤ 0.25 |
| D5 | free top | 4.065 / 1.799 | 0.08 |
| D5 | bracketing interpolation in log concentration | 4.135 / 1.782 | 0.31 |
| D5 | straight-line interpolation in concentration | 4.189 / 1.725 | 0.61 |
| D5 | logistic on linear concentration | 4.119 / 1.764 | 0.25 |
| D5 | per-dose means | identical | 0.00 |

All 114 compatible pairs of these, stacked, also pass; the worst is 0.63 tolerances.

Two routes that ignore the log but let the data drive row C's weight to about zero are reported as judgement calls. Both pass:
- inverse-variance weight 0.002 at 1.74 uM: 4.039 / 1.790;
- Tukey bisquare at recorded concentrations: 3.984 / 1.769.

They are not stacked, because a blind robust fit can lose track of the outlier once other doses are removed.

## Wrong routes

All fail.

| Route | Result |
|---|---|
| Fit row C at its recorded 1.74 uM | shift 1.028, 6.95 tolerances out |
| Same, with interpolation | shift 0.867 → `do_not_advance` |
| Ignore the log and exclude 1.09 uM instead of row C | 3.846 uM, shift 0.744 → `do_not_advance` |
| Keep row C at 1.74 uM with a fixed weight of 0.2 | shift 1.580, 1.92 tolerances out |
| Keep row C at 1.74 uM with a fixed weight of 0.5 | shift 1.338, 4.12 tolerances out |
| Huber 0.08 | shift 1.592, 1.82 tolerances out |
| Huber with a free top | shift 0.946 → `do_not_advance` |
| No blank subtraction | 4.682 uM |
| Top-dose wells as the floor | 3.494 uM, shift 1.617 |
| Plate-wide control mean | 4.824 uM |
| Plate maximum | 3.242 uM |
| One reference pooled across plates | 3.760 uM, shift 2.098 |
| Fitted midpoint (relative EC50) | 2.910 uM |
| Two-point HTS rescaling | 3.431 uM |
| Bottom fixed at 0 | 5.051 uM |

All 75 compatible pairs of these single mistakes, stacked, also fail. That matters where errors partly cancel: no blank subtraction combined with the plate maximum gives 3.700 uM and shift 1.620, which still fails at 1.56 tolerances.

## Robustness and tolerance

`internal/robustness_checks/run_checks.py` writes `results.csv`: 235 rows, all as expected. They are 19 valid alternatives, 6 judgement calls, 114 stacked valid pairs, 21 single mistakes (including combination rows) and 75 stacked mistake pairs.

For each numeric field:
- A = the farthest valid route;
- M = the nearest mistake that keeps the right decision and is not already caught by the other field;
- the tolerance is sqrt(A x M), rounded to 0.005;
- the script asserts at least 1.49x headroom on both sides.

| Field | A | M | Tolerance | Headroom |
|---|---|---|---|---|
| IC50 | 0.161 (row median + straight-line interpolation) | 0.575 (no blank + row C at weight 0.2) | 0.305 uM | 1.90 / 1.88 |
| Shift | 0.069 (robust fit + edge row A excluded) | 0.171 (no blank + plate maximum) | 0.110 log2 | 1.60 / 1.56 |

Every valid route is within 0.63 tolerances, and every mistake is at least 1.56 out. No recorded or delivered dose lies in the IC50 band; the nearest are 2.79/2.80 and 4.45/4.46 uM. The fixed-seed simulator recreates all four data files byte for byte.
