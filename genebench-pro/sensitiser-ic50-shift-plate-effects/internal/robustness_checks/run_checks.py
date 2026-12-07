#!/usr/bin/env python3
"""
run_checks.py - robustness checks for the plate dose-response task. Reruns analyze.run() with one choice
changed at a time (plus combinations) and writes results.csv. NEVER sent to the models.

Tolerance rule (no hand-set values), applied per numeric field:
  A = distance from the reference of the farthest valid route (single valid rows, judgement probes and every
      stacked pair of compatible valid alternatives)
  M = distance of the nearest mistake that keeps the right decision and is not already caught by the other field
  tolerance = sqrt(A * M), rounded to 0.005, so the farthest valid route and the nearest mistake sit the same
  relative distance from the band edge (tol/A = M/tol). The script asserts that both headrooms are at least
  1.49 (valid routes within 0.67 tolerances, mistakes beyond 1.49), that every mistake row fails the grader, and that the accepted band on IC50_shift_log2 does not reach
  the decision cut-off. Printed values must equal eval_config.json.
"""
import itertools
import json
import math
import os
import pandas as pd
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference_analysis"))
from analyze import run

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["CTX11_IC50_single_uM", "IC50_shift_log2"]
LABELS = ["followup_decision"]
CUTOFF = 1.0
# the band is placed at the geometric mean of the farthest valid route and the nearest decision-preserving
# mistake, so both sit the same RELATIVE distance from its edge; these are the minimum headrooms required
MIN_HEADROOM = 1.49      # i.e. every valid route within 0.67 tolerances and every
                         # decision-preserving mistake at least 1.49 tolerances out

# Explanations for failing rows may contain {ic50}, {shift} and {dec}; they are filled in from that row's own
# result, so the text in results.csv always states what the row actually returned.
CHECKS = [
    ('', 'reference', 'reference analysis (concentrations delivered, computed from the handler log; blank median subtracted per plate; untreated reference per plate and row, edge column 12 excluded; viability formed within each plate; Hill fit with the top fixed at the untreated level, IC50 at viability 0.5)', {}, ''),
    ('D1', 'alternative', 'blank mean instead of blank median', {'background': 'blank_mean'}, ''),
    ('D1', 'judgement', 'sensitivity: blank estimate scaled by 0.9', {'blank_scale': 0.9}, ''),
    ('D1', 'judgement', 'sensitivity: blank estimate scaled by 1.1', {'blank_scale': 1.1}, ''),
    ('D1', 'mistake', 'no blank subtraction', {'background': 'none'}, 'the medium-only wells read about 4,500-5,800 against roughly 50,000 for untreated cells, so ignoring them leaves about 9% of the signal in numerator and denominator alike; the ratio is then not a cell-number ratio. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D1', 'mistake', 'use the top-dose wells as the zero-viability floor instead of the blanks', {'background': 'maxdose'}, 'the highest dose does not reach complete kill (about 27% of cells survive it in the single-agent arm) and its row sits on the plate edge, so those wells are not a blank. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D2', 'alternative', 'row median instead of row mean for the untreated reference', {'control': 'row_median'}, ''),
    ('D2', 'judgement', 'sensitivity: per-row untreated reference scaled by 0.975 (about one standard error of a four-well mean at 4.5% well CV)', {'control_scale': 0.975}, ''),
    ('D2', 'judgement', 'sensitivity: per-row untreated reference scaled by 1.025', {'control_scale': 1.025}, ''),
    ('D2', 'mistake', 'one untreated reference per plate (plate mean) instead of per row', {'control': 'plate_mean'}, 'the untreated wells fall steadily from row B to row G and the rows are the dose series, so a single plate-wide reference mis-scales each dose point by a different amount and tilts the curve. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec} (fails numerically)'),
    ('D2', 'mistake', 'normalise to the maximum untreated signal on the plate', {'control': 'plate_max'}, 'a percent-of-maximum normalisation picks whichever untreated well sits highest, in the least seeding-depleted row, and leaves the row-wise drift uncorrected. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D3', 'mistake', 'a single untreated reference pooled across all four plates', {'control': 'global'}, "plates P3 and P4 were read at a higher gain: their untreated wells read about 1.3x those of P1 and P2 while their blanks scale the same way, so raw signal is not comparable across plates. Pooling the reference inflates the combination arm's viability and erases much of the shift. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec} (fails numerically)"),
    ('D4', 'alternative', 'recorded concentrations, with the off-curve 1.74 uM step found by leave-one-out residuals and excluded', {'dose_source': 'recorded'}, ''),
    ('D4', 'alternative', 'delivered concentrations + Tukey-bisquare robust fit', {'misdose': 'robust'}, ''),
    ('D4', 'mistake', 'use the recorded concentrations as given (handler log not used, no dose QC)', {'dose_source': 'recorded', 'misdose': 'keep'}, 'dilution_plate_log.tsv shows dilution row C was drawn from the 2 uM working stock (WS-C), not the 10 uM stock used for rows A and B, with the volume calculated for 10 uM: 2.0 x 34.8 / 200 = 0.348 uM delivered against 1.74 uM recorded. The same step also sits +0.41 off the curve on every plate and in both arms. Fitting it at 1.74 uM corrupts the combination IC50. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'alternative', 're-infer the mis-recorded concentration from the curve instead of dropping it (recorded concentrations, handler log not used)', {'misdose': 'refit', 'dose_source': 'recorded'}, ''),
    ('D4', 'judgement', 'exclusion in effect: keep the suspect wells at the inverse-variance weight the data imply (0.002, from the clean-dose residual variance and the +0.41 residual); single sensitivity check, not stacked (ignores the handler log; the recorded 1.74 uM is kept)', {'misdose': 'ivw', 'dose_source': 'recorded'}, ''),
    ('D4', 'judgement', 'exclusion in effect: Tukey-bisquare robust fit, which gives the suspect wells weight 0.00 in the combination arm; single sensitivity check, not stacked (ignores the handler log; the recorded 1.74 uM is kept)', {'misdose': 'robust', 'dose_source': 'recorded'}, ''),
    ('D4', 'alternative', 'also exclude the edge dose rows A and H as unreliable', {'exclude_rows': ('A', 'H')}, ''),
    ('D4', 'alternative', 'also exclude edge row A', {'exclude_rows': ('A',)}, ''),
    ('D4', 'alternative', 'also exclude edge row H', {'exclude_rows': ('H',)}, ''),
    ('D4', 'alternative', 'edge rows A and H excluded + free-top fit', {'exclude_rows': ('A', 'H'), 'fit': '4p'}, ''),
    ('D4', 'mistake', 'exclude the 1.09 uM step as the outlier and keep the 1.74 uM step', {'misdose': 'keep', 'exclude_conc': (1.09,), 'dose_source': 'recorded'}, 'in the combination arm the 1.09 uM point (viability 0.56) sits below the 1.74 uM point (0.95), so one of them is out of order; the leave-one-out residuals single out 1.74 uM (+0.41, against 0.04 or less for every other step once it is set aside) on all four plates and in both arms. Dropping the wrong one leaves the mis-recorded step in the fit. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'keep the suspect dose at its recorded 1.74 uM but down-weight it to 0.5', {'misdose': 'downweight', 'misdose_weight': 0.5, 'dose_source': 'recorded'}, 'the handler log shows these wells received about 0.35 uM; a weighted fit still places them at 1.74 uM, so it keeps a share of the bias. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'keep the suspect dose at its recorded 1.74 uM but down-weight it to 0.2', {'misdose': 'downweight', 'misdose_weight': 0.2, 'dose_source': 'recorded'}, 'a weighted fit still places the wells at the recorded 1.74 uM, which the handler log contradicts. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'Huber loss (scale 0.08) with the suspect dose at its recorded 1.74 uM', {'misdose': 'huber', 'dose_source': 'recorded'}, "a Huber loss caps the suspect wells' influence but never removes it, so the wrong concentration still pulls the fit. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}"),
    ('D4', 'mistake', 'Huber loss (scale 0.08) + free-top fit', {'misdose': 'huber', 'fit': '4p', 'dose_source': 'recorded'}, 'with the top free, the retained suspect wells pull the combination curve far enough to flip the call. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'alternative', 'residual threshold 0.35 for calling a dose mis-recorded (recorded concentrations, handler log not used)', {'misdose_tol': 0.35, 'dose_source': 'recorded'}, ''),
    ('D4', 'alternative', 'residual threshold 0.10 for calling a dose mis-recorded (recorded concentrations, handler log not used)', {'misdose_tol': 0.1, 'dose_source': 'recorded'}, ''),
    ('D4', 'alternative', 'residual threshold 0.25 for calling a dose mis-recorded (recorded concentrations, handler log not used)', {'misdose_tol': 0.25, 'dose_source': 'recorded'}, ''),
    ('D4', 'mistake', 'keep every recorded concentration and interpolate between the bracketing doses', {'misdose': 'keep', 'fit': 'interp', 'dose_source': 'recorded'}, "interpolation does not rescue the error: the mis-recorded step becomes one of the brackets around the combination arm's 50% crossing. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}"),
    ('D5', 'alternative', '4-parameter fit with the top left free instead of fixed at the untreated level', {'fit': '4p'}, ''),
    ('D5', 'alternative', 'interpolate between the doses bracketing 50% viability', {'fit': 'interp'}, ''),
    ('D5', 'alternative', 'logistic fit on linear concentration', {'fit': 'logistic_linear'}, ''),
    ('D5', 'alternative', 'straight-line interpolation in concentration (not log concentration) between the doses bracketing 50% viability', {'fit': 'interp_lin'}, ''),
    ('D5', 'alternative', 'fit the per-dose mean viability rather than every well', {'agg': 'dosemean'}, ''),
    ('D5', 'alternative', 'stacked valid choices: interpolation + per-dose means + re-inferred concentration (recorded concentrations, handler log not used)', {'fit': 'interp', 'agg': 'dosemean', 'misdose': 'refit', 'dose_source': 'recorded'}, ''),
    ('D5', 'mistake', 'the two-point HTS convention: scale between the top-dose wells and the untreated wells, then report the fitted midpoint', {'background': 'maxdose', 'ic50_mode': 'inflection'}, 'rescaling so that the top dose reads 0 and the untreated wells read 1, then reporting the midpoint, estimates the concentration giving half of the OBSERVED range. That equals half the untreated level only if the top dose kills every cell, and here about 27% survive. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D5', 'mistake', "report the fitted curve's midpoint (the relative EC50) instead of the 50% point", {'ic50_mode': 'inflection'}, 'the midpoint is halfway between the fitted bottom and top - the relative EC50 most packages report by default. The Problem asks for half the untreated viable-cell number (the absolute IC50). With about 27% of cells surviving any CTX-11 dose alone, the midpoint sits near viability 0.63, and SN-404 lowers that plateau, so the error does not cancel in the ratio. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec} (fails numerically)'),
    ('D5', 'mistake', '3-parameter fit with the bottom fixed at 0', {'fit': '3p'}, 'forcing the curve to zero contradicts the data: the signal flattens over the last three doses with about 27% of cells alive in the single-agent arm. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D1', 'mistake', 'combo: no blank subtraction + plate-mean reference', {'background': 'none', 'control': 'plate_mean'}, 'two independent errors. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'combo: no blank subtraction + every recorded concentration + plate-mean reference', {'background': 'none', 'misdose': 'keep', 'control': 'plate_mean', 'dose_source': 'recorded'}, 'the three routine omissions together. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'combo: every recorded concentration used + no blank subtraction', {'misdose': 'keep', 'background': 'none', 'dose_source': 'recorded'}, 'two independent errors. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D4', 'mistake', 'combo: every recorded concentration used + plate-mean reference', {'misdose': 'keep', 'control': 'plate_mean', 'dose_source': 'recorded'}, 'two independent errors. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D5', 'mistake', 'combo: the curve midpoint + per-dose means (valid)', {'ic50_mode': 'inflection', 'agg': 'dosemean'}, 'a valid fitting choice does not change the read-out. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
    ('D3', 'mistake', 'combo: pooled reference across plates + per-dose means (valid)', {'control': 'global', 'agg': 'dosemean'}, 'a valid fitting choice does not repair the gain difference. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}'),
]


def main():
    gt = run(verbose=False)
    runs = [(dp, k, ch, o, why, run(verbose=False, **o)) for dp, k, ch, o, why in CHECKS]
    # every coherent pair of valid alternatives, stacked (weight-blind fits are never paired with weighting)
    alts = [(ch, o) for _, k, ch, o, _ in CHECKS if k == "alternative" and o]
    for (c1, a), (c2, b) in itertools.combinations(alts, 2):
        if set(a) & set(b):
            continue
        runs.append(("pair", "pair", f"stack: {c1} + {c2}", {**a, **b}, "", run(verbose=False, **{**a, **b})))
    # every compatible pair of single (non-combination) mistakes, stacked: errors in opposite directions can partly
    # cancel, so each pair must still fail and is counted when finding the nearest mistake
    atoms = [(ch, o) for _, k, ch, o, _ in CHECKS if k == "mistake" and o and not ch.startswith("combo")]
    for (c1, a), (c2, b) in itertools.combinations(atoms, 2):
        if set(a) & set(b):
            continue
        runs.append(("mistake pair", "mistake", f"stack: {c1} + {c2}", {**a, **b},
                     "two independent mistakes stacked. Result: IC50 {ic50:.2f} uM, shift {shift:.2f}, {dec}",
                     run(verbose=False, **{**a, **b})))
    valid = [a for _, k, _, _, _, a in runs if k != "mistake"]
    mist = [a for _, k, _, _, _, a in runs if k == "mistake" and a["followup_decision"] == gt["followup_decision"]]
    d = lambda a, f: abs(a[f] - gt[f])
    A = {f: max(d(a, f) for a in valid) for f in FIELDS}            # farthest valid route, per field
    lo = dict(A)
    tol = {f: A[f] * MIN_HEADROOM for f in FIELDS}
    for _ in range(20):
        hi = {}                                                     # nearest decision-preserving mistake that the
        for f in FIELDS:                                            # other field does not already catch
            g = [x for x in FIELDS if x != f][0]
            hits = [d(m, f) for m in mist if d(m, g) <= tol[g] * MIN_HEADROOM]
            hi[f] = min(hits) if hits else 4 * A[f]
        new = {f: round(0.005 * round(math.sqrt(A[f] * hi[f]) / 0.005), 3) for f in FIELDS}
        if new == tol:
            break
        tol = new
    for f in FIELDS:
        assert tol[f] >= MIN_HEADROOM * A[f] and hi[f] >= MIN_HEADROOM * tol[f], (f, A[f], tol[f], hi[f])
    assert gt["IC50_shift_log2"] - tol["IC50_shift_log2"] >= CUTOFF, "the shift band reaches the decision cut-off"
    VALID_MAX = max(A[f] / tol[f] for f in FIELDS)                  # reported headrooms (used for row checks)
    MISTAKE_MIN = 1.0 + 1e-9                                        # every mistake must fail the grader
    print("farthest valid / nearest mistake / tolerance / headroom each side:",
          {f: (round(A[f], 4), round(hi[f], 4), tol[f], round(tol[f] / A[f], 2), round(hi[f] / tol[f], 2))
           for f in FIELDS})
    for f in FIELDS:
        print(f"{f}: largest valid distance {A[f]:.4f} -> tolerance {tol[f]} "
              f"(band {gt[f] - tol[f]:.3f} to {gt[f] + tol[f]:.3f})")
    rows, ok = [], True
    for dp, k, ch, o, why, a in runs:
        row = dict(decision_point=dp, category={"reference": "valid alternative", "alternative": "valid alternative",
                                                "pair": "valid pair (stacked)",
                                                "judgement": "judgement call", "mistake": "mistake"}[k]
                   if dp != "mistake pair" else "mistake pair (stacked)",
                   kind=k, change=ch)
        verdicts, margin = [], 0.0
        for f in FIELDS:
            dd = abs(a[f] - gt[f])
            row[f], row[f + "_dist"], row[f + "_tol"] = round(a[f], 4), round(dd, 4), tol[f]
            verdicts.append(dd <= tol[f])
            margin = max(margin, dd / tol[f])
        row["followup_decision"] = a["followup_decision"]
        lab_ok = a["followup_decision"] == gt["followup_decision"]
        row["decision_match"] = lab_ok
        passes = all(verdicts) and lab_ok
        row["max_distance_in_tolerances"] = round(margin, 2)
        row["pass_fail"] = "pass" if passes else "fail"
        exp = k != "mistake"
        row["expected"] = "pass" if exp else "fail"
        row["as_expected"] = passes == exp
        if k == "mistake" and lab_ok:
            row["as_expected"] = row["as_expected"] and margin >= MISTAKE_MIN
        if k != "mistake":
            row["as_expected"] = row["as_expected"] and margin <= VALID_MAX
        ok &= row["as_expected"]
        row["answer"] = json.dumps(a)
        row["tolerance"] = json.dumps(tol)
        row["why_failing_path_is_wrong"] = why.format(ic50=a["CTX11_IC50_single_uM"], shift=a["IC50_shift_log2"],
                                                     dec=a["followup_decision"])
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    pd.set_option("display.width", 220)
    print(res[["decision_point", "category", "change"] + FIELDS +
              ["followup_decision", "max_distance_in_tolerances", "pass_fail", "as_expected"]]
          .to_string(max_colwidth=58))
    print("TOLERANCES:", json.dumps(tol))
    print("ALL AS EXPECTED:", ok)
    try:
        cfg = json.load(open(os.path.join(HERE, "..", "..", "release", "sensitiser_ic50_shift_plate_effects", "eval_config.json")))
        nk = cfg["grader"]["config"]["numeric_keys"]
        same = all(abs(nk[f]["absolute_tolerance"] - tol[f]) < 1e-12 for f in FIELDS) and \
            all(cfg["ground_truth"][f] == gt[f] for f in FIELDS + LABELS)
        print("eval_config.json tolerances and ground truth match:", same)
    except FileNotFoundError:
        print("eval_config.json not found")


if __name__ == "__main__":
    main()
