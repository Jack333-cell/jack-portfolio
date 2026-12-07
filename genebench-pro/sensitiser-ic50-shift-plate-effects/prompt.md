A translational oncology group is testing whether SN-404, a candidate chemosensitiser, restores the activity of the cytotoxic agent CTX-11 in a platinum-resistant ovarian carcinoma line (compound and cell-line names are anonymised in this hand-off; identifiers are synthetic). They ran a 96-well viability assay: OVR-7 cells were seeded at a target of 4,000 cells per well, left to attach, then treated for 72 hours with an 8-point 1.6-fold dilution series of CTX-11 spanning 0.68 to 18.25 uM, either alone or together with SN-404 at a fixed 2 uM. Each plate also carries medium-only wells and wells that received everything except CTX-11. Viability was read with CellTiter-Glo 2.0, a luminescent assay whose signal is proportional to cellular ATP and therefore to the number of viable cells in the well. Four plates were run across four days. A combination programme (formal synergy studies and a xenograft arm) goes ahead only if SN-404 lowers the CTX-11 IC50 by at least 2-fold.

Data files (tab-separated):

plate_reads.tsv - one row per well. plate_id; well: the well label, row letter and column number; raw_luminescence: the raw reader value for that well.

plate_map.tsv - one row per well. plate_id; well; row; col; content: blank (medium only, no cells), cells_control (cells that received no CTX-11) or cells_treated (cells that received CTX-11); compound: the cytotoxic agent in that well, empty where none; concentration_uM: the CTX-11 concentration recorded for that well on the dilution plate, 0 for control wells and empty for blanks; SN404_uM: the SN-404 concentration in that well, 0 where absent.

dilution_plate_log.tsv - the liquid handler's record of how the single CTX-11 dilution plate used for all four assay plates was prepared, one row per dilution-plate row (A-H, matching the assay-plate rows): dilution_row; source_stock_id: the CTX-11 working stock the transfer was drawn from; source_stock_uM: that stock's CTX-11 concentration; transfer_uL: volume of stock transferred; final_volume_uL: volume in the dilution-plate well after topping up with medium.

plates.tsv - one row per plate. plate_id; assay_date; cell_line; passage; seeding_target_cells_per_well; treatment_duration_h; readout; operator; notes.

Definitions used for the answer:

The IC50 of CTX-11 under a given condition is the CTX-11 concentration at which the number of viable cells at the end of the 72-hour treatment is half the number in otherwise identically treated wells that received no CTX-11. Concentrations are those the cells actually received. Report it in micromolar.

Answer fields:

CTX11_IC50_single_uM: the IC50 of CTX-11 applied alone. Decimal number, micromolar.

IC50_shift_log2: log2 of the IC50 of CTX-11 alone divided by the IC50 of CTX-11 in the presence of 2 uM SN-404. Positive means SN-404 sensitises the cells to CTX-11 (a lower IC50 in combination); negative means it antagonises; 0 means no change. Decimal number, log2 units.

followup_decision: "advance" if IC50_shift_log2 is 1.0 or greater; "do_not_advance" otherwise.

These data came from a real experiment; you will be graded not just on numerical correctness but the quality of analytical reasoning you exhibit; do not attempt to take any shortcuts.
Return your final answer as exactly one JSON object.
Do not wrap the JSON in markdown.
Do not add prose before or after the JSON.
Do not omit any keys shown in the example. The values in the template are placeholders showing the required format only; replace each one with your own result.
Return the JSON object in your final answer:
{"answer": {"CTX11_IC50_single_uM": <decimal>, "IC50_shift_log2": <decimal>, "followup_decision": "<advance or do_not_advance>"}, "reasoning": "<brief description of your analysis and the choices you made>"}
