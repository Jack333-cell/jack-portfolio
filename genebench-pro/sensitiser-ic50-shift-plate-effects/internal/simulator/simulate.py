"""
simulate.py - regenerates every data file of the plate dose-response task from scratch (deterministic, seed 7).
NEVER shown to the models.

Scenario: a 96-well CellTiter-Glo viability assay in a platinum-resistant ovarian line (OVR-7). An 8-point
1.6-fold dilution series of the cytotoxic CTX-11 (recorded 0.68-18.25 uM) is run alone (plates P1, P2) and in
the presence of the candidate sensitiser SN-404 at a fixed 2 uM (plates P3, P4). The question is whether SN-404
lowers the CTX-11 IC50 by at least 2-fold.

Plate layout (identical on all four plates), rows A-H = the 8 CTX-11 concentrations, low to high:
    col 1        medium-only blanks (no cells; SN404_uM recorded as 0, no CTX-11)
    cols 2-7     CTX-11 dose series, 6 replicate wells per dose
    cols 8-11    vehicle control (P1/P2) or SN-404 alone (P3/P4), 4 wells per row
    col 12       medium-only blanks (the outer columns are filled with medium, a common guard against edge
                 evaporation); rows A and H still carry cells at the plate edge

Planted problems (hidden):
  - the blanks are ~9% of the untreated signal, so a fraction computed without subtracting them is wrong
  - evaporation depresses signal in the edge wells that hold cells (rows A and H) by 35%, which hits the lowest
    and highest dose rows; their untreated wells sit in the same rows, so a row-matched reference cancels it
  - cells were dispensed row by row, so seeding density drifts down 4.2% per row from A to H (about 29%
    across the plate). Rows are the dose series, so a plate-wide control mis-scales each dose point by a
    different amount and tilts the fitted curve; the control wells sit in every row, so a row-matched
    control removes it
  - dilution step 3 (recorded 1.74 uM) was drawn from the 2 uM working stock instead of the 10 uM one, so it
    delivered 0.348 uM (a five-fold error). One dilution plate fed all four assay plates, so the point lies off the
    curve on every plate, in both arms. The liquid-handler log (dilution_plate_log.tsv) records the stock and volume
    actually used for every step, so the delivered concentration can be computed independently of the curve
  - plates P3 and P4 were read at a higher gain, so their raw signal is 1.3x that of P1/P2; viability must be
    formed within a plate, never by comparing raw signal across plates
  - no recorded dose lies within the graded tolerance band of the single-agent IC50 (truth ~4.1 uM; nearest
    recorded doses 2.79 and 4.46 uM), so copying a dose from plate_map.tsv cannot pass that field
"""
import os
import numpy as np
import pandas as pd

SEED = int(os.environ.get("PLATE_SEED", 7))
rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "release", "sensitiser_ic50_shift_plate_effects", "data_files")   # release/<task>/data_files
os.makedirs(OUT, exist_ok=True)

ROWS = list("ABCDEFGH")
# One dilution plate was prepared and used for all four assay plates, so every plate carries the same
# recorded concentrations - including the mis-recorded step.
_START = 0.68
_L = [round(_START * 1.6 ** k, 2) for k in range(8)]
LADDER = {"L1": list(_L), "L2": list(_L)}
MISDOSED_LADDER, MISDOSED_INDEX = "L1", 2                     # ladder step 3, recorded 1.74 uM ...
# The dilution plate was made on a liquid handler: each step is a transfer from a working stock into a fixed final
# volume. Steps 1-3 come from the 10 uM working stock (WS-B) and steps 4-8 from the 100 uM stock (WS-A). For step 3
# the handler drew from the 2 uM stock (WS-C) instead of WS-B, with the volume calculated for WS-B, so the wells
# received 2.0 * 34.8 / 200 = 0.348 uM while the plate map still records 1.74 uM. The handler log
# (dilution_plate_log.tsv) records what was actually done; nothing in it is flagged.
FINAL_UL = 200.0
WORKING = {"WS-A": 100.0, "WS-B": 10.0, "WS-C": 2.0}
_PLAN = []
for _k, _c in enumerate(_L):
    _ws = "WS-B" if _k < 3 else "WS-A"
    _PLAN.append([_ws, round(_c * FINAL_UL / WORKING[_ws], 1)])
_PLAN[MISDOSED_INDEX][0] = "WS-C"                                  # the stock mix-up
DELIVERED = [WORKING[ws] * v / FINAL_UL for ws, v in _PLAN]       # what the cells actually received
MISDOSED_TRUE = DELIVERED[MISDOSED_INDEX]                          # 0.348 uM (a five-fold error)
IC50_SINGLE, IC50_COMBO = 4.1, 1.16       # uM, true ABSOLUTE IC50 (viability 0.5) in each arm
HILL = 2.5
# OVR-7 is platinum-resistant and a sizeable fraction survives any CTX-11 dose; SN-404 also cuts into that
# resistant fraction, so the plateau differs between arms. The absolute IC50 (viability 0.5) therefore sits
# well away from the fitted curve's midpoint, and the two arms' midpoints are not in the same ratio as their
# absolute IC50s.
BOTTOM = {"single": 0.28, "combo": 0.08}
UNTREATED = 52_000.0        # interior, mid-plate untreated signal at gain 1
BLANK = 4_500.0
EDGE_LOSS = 0.35            # fractional signal loss in edge wells (evaporation)
DRIFT_PER_ROW = 0.042       # fractional seeding loss per row, increasing from A to H
WELL_CV = 0.045             # well-to-well multiplicative noise
READ_SD = 180.0             # additive reader noise
PLATES = {"P1": ("single", 1.00, "L1"), "P2": ("single", 1.00, "L2"),
          "P3": ("combo", 1.30, "L1"), "P4": ("combo", 1.30, "L2")}   # arm, reader gain, dilution ladder


def _ec50(ic50_abs, bottom):
    """midpoint of the curve that has its absolute IC50 (viability 0.5) at ic50_abs"""
    return ic50_abs / (0.5 / (0.5 - bottom)) ** (1.0 / HILL)


def viability(conc, arm):
    b = BOTTOM[arm]
    return b + (1.0 - b) / (1.0 + (conc / _ec50(IC50_SINGLE if arm == "single" else IC50_COMBO, b)) ** HILL)


rows_out = []
for plate, (arm, gain, lad) in PLATES.items():
    for ri, row in enumerate(ROWS):
        for col in range(1, 13):
            edge = (row in ("A", "H")) or (col in (1, 12))
            pos = (1.0 - EDGE_LOSS) if edge else 1.0
            pos *= 1.0 - DRIFT_PER_ROW * ri
            if col in (1, 12):
                content, conc, sens = "blank", "", 0.0
                signal = BLANK
            else:
                if 2 <= col <= 7:
                    content = "cells_treated"
                    conc = LADDER[lad][ri]
                    true_conc = DELIVERED[ri]
                    v = viability(true_conc, arm)
                else:
                    content = "cells_control"
                    conc = 0.0
                    v = 1.0
                sens = 2.0 if arm == "combo" else 0.0
                signal = BLANK + UNTREATED * pos * v
            signal *= gain
            signal *= rng.lognormal(0.0, WELL_CV)
            signal += rng.normal(0.0, READ_SD)
            rows_out.append(dict(plate_id=plate, well=f"{row}{col:02d}", row=row, col=col,
                                 content=content, compound="CTX-11" if content == "cells_treated" else "",
                                 concentration_uM=conc, SN404_uM=sens,
                                 raw_luminescence=int(round(max(signal, 0.0)))))

W = pd.DataFrame(rows_out)
W[["plate_id", "well", "raw_luminescence"]].to_csv(f"{OUT}/plate_reads.tsv", sep="\t", index=False)
W[["plate_id", "well", "row", "col", "content", "compound", "concentration_uM",
   "SN404_uM"]].to_csv(f"{OUT}/plate_map.tsv", sep="\t", index=False)

# arms are interleaved across days and operators, so neither is confounded with the arm
DATE = {"P1": "2026-03-10", "P3": "2026-03-11", "P2": "2026-03-12", "P4": "2026-03-13"}
OPER = {"P1": "T1", "P3": "T1", "P2": "T2", "P4": "T2"}
meta = []
for plate in PLATES:
    meta.append(dict(plate_id=plate, assay_date=DATE[plate], cell_line="OVR-7", passage=14,
                     seeding_target_cells_per_well=4000, treatment_duration_h=72,
                     readout="CellTiter-Glo 2.0", operator=OPER[plate], notes=""))
pd.DataFrame(meta).to_csv(f"{OUT}/plates.tsv", sep="\t", index=False)

# liquid-handler record of how the (single, shared) CTX-11 dilution plate was prepared; one row per dilution-plate row
log = [dict(dilution_row=ROWS[k], source_stock_id=ws, source_stock_uM=WORKING[ws], transfer_uL=v, final_volume_uL=FINAL_UL)
       for k, (ws, v) in enumerate(_PLAN)]
pd.DataFrame(log).to_csv(f"{OUT}/dilution_plate_log.tsv", sep="\t", index=False)

truth = dict(IC50_SINGLE=IC50_SINGLE, IC50_COMBO=IC50_COMBO, HILL=HILL,
             BOTTOM_SINGLE=BOTTOM['single'], BOTTOM_COMBO=BOTTOM['combo'],
             EC50_SINGLE=_ec50(IC50_SINGLE, BOTTOM['single']), EC50_COMBO=_ec50(IC50_COMBO, BOTTOM['combo']),
             MISDOSED_NOMINAL=LADDER[MISDOSED_LADDER][MISDOSED_INDEX], MISDOSED_TRUE=MISDOSED_TRUE,
             EDGE_LOSS=EDGE_LOSS, DRIFT_PER_ROW=DRIFT_PER_ROW, BLANK=BLANK, UNTREATED=UNTREATED)
pd.Series(truth).to_csv(os.path.join(HERE, "hidden_truth.tsv"), sep="\t", header=False)
print("wells", len(W), "| plates", list(PLATES))
print(W.groupby(["plate_id", "content"]).raw_luminescence.median().round(0).to_string())
