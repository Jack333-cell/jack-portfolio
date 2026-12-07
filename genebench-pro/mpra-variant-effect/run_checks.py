#!/usr/bin/env python3
"""
run_checks.py — robustness checks. Reruns analyze.run() with one choice changed at a
time (plus combinations) and writes results.csv. NEVER sent to the models.

Tested with: Python 3.13, numpy 2.5.3, pandas 3.0.5
"""
import os
import pandas as pd
from analyze import run

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["VAR_031_log2_allelic_skew", "VAR_031_ref_log2_activity", "VAR_052_log2_allelic_skew"]
# Tolerances chosen from results.csv: max alternative distance vs min mistake distance
#   VAR_031 skew     : alternatives <= 0.107, field-level mistakes >= 0.418  -> 0.20
#   VAR_031 activity : alternatives <= 0.077, field-level mistakes >= 0.898  -> 0.25
#   VAR_052 skew     : alternatives <= 0.217, field-level mistakes >= 0.721  -> 0.40
TOL = {"VAR_031_log2_allelic_skew": 0.20,
       "VAR_031_ref_log2_activity": 0.25,
       "VAR_052_log2_allelic_skew": 0.40}

# (decision_point, kind, change, opts, why_wrong)
CHECKS = [
    ("reference", "reference", "reference analysis", {}, ""),
    # DP1 replicate library QC
    ("DP1_replicate_handling", "alternative", "drop swapped rep3 instead of un-swapping", {"rep_qc": "drop"}, ""),
    ("DP1_replicate_handling", "mistake", "use rep3 columns as labelled (no orientation check)", {"rep_qc": "none"},
     "rep3 DNA/RNA columns are exchanged (its RNA column tracks the other plasmid pools, positive controls "
     "show RNA<DNA); taking labels at face value inverts every rep3 activity and skew"),
    # DP2 barcode DNA floor
    ("DP2_barcode_filter", "alternative", "DNA floor >= 5 reads", {"min_dna": 5}, ""),
    ("DP2_barcode_filter", "alternative", "DNA floor >= 20 reads", {"min_dna": 20}, ""),
    ("DP2_barcode_filter", "alternative", "DNA floor >= 10 in every replicate", {"min_dna_all_reps": True}, ""),
    ("DP2_barcode_filter", "mistake", "no DNA floor (summed counts)", {"min_dna": 0},
     "barcodes nearly absent from the plasmid pool but with hundreds of RNA reads (template-switch/"
     "mis-assignment artefacts) are kept; on VAR_052 alt they create a spurious positive skew"),
    ("DP2_barcode_filter", "mistake", "no DNA floor, pseudocount 1", {"min_dna": 0, "pseudocount": 1},
     "pseudocount does not neutralise the artefact barcodes; same inflation"),
    # DP3 aggregation
    ("DP3_aggregation", "alternative", "median of per-barcode log2(RNA/DNA)", {"aggregate": "median_log"}, ""),
    ("DP3_aggregation", "alternative", "CPM-normalise libraries before aggregating", {"cpm": True}, ""),
    ("DP3_aggregation", "mistake", "mean of per-barcode ratios, no DNA floor",
     {"aggregate": "mean_ratio", "min_dna": 0},
     "a ratio with 0-4 DNA reads in the denominator dominates an arithmetic mean of ratios"),
    # DP4 normalisation
    ("DP4_normalization", "alternative", "centre on negative-control mean", {"normalize": "neg_mean"}, ""),
    ("DP4_normalization", "mistake", "no basal normalisation (raw log2 RNA/DNA)", {"normalize": "none"},
     "raw ratio depends on each library's sequencing depth; activity is defined relative to scrambled controls"),
    ("DP4_normalization", "mistake", "centre on median of all oligos", {"normalize": "all_median"},
     "test enhancers are mostly active; the all-oligo median is not basal and shifts activity downward"),
    # DP5 allele orientation
    ("DP5_allele_assign", "mistake", "match oligo allele_base directly to GRCh38 ref/alt",
     {"allele": "naive"},
     "minus-strand oligos carry the reverse-complement base; for the A/T SNV VAR_031 the naive match "
     "silently swaps ref and alt, flipping the sign of the skew and reporting the alt oligo as ref"),
    # DP1 (cont.) combining valid replicates
    ("DP1_replicate_handling", "alternative", "median of per-replicate values", {"combine": "median"}, ""),
    ("DP1_replicate_handling", "alternative", "pool counts across replicates", {"combine": "pooled"}, ""),
    # combinations
    ("combo", "alternative", "drop rep3 + median log ratio + DNA>=20",
     {"rep_qc": "drop", "aggregate": "median_log", "min_dna": 20}, ""),
    ("combo", "alternative", "neg mean + pooled + DNA>=5",
     {"normalize": "neg_mean", "combine": "pooled", "min_dna": 5}, ""),
    ("combo", "mistake", "no QC at all (labels as given, no floor, naive alleles)",
     {"rep_qc": "none", "min_dna": 0, "allele": "naive"}, "all three traps fall through"),
    ("combo", "mistake", "correct alleles + floor, but rep3 not fixed", {"rep_qc": "none", "min_dna": 20},
     "replicate inversion alone is enough to fail"),
]


def main():
    gt = run()
    rows = []
    for dp, kind, change, opts, why in CHECKS:
        ans = run(opts)
        verdicts = []
        row = dict(decision_point=dp, kind=kind, change=change)
        for f in FIELDS:
            d = abs(ans[f] - gt[f])
            ok = d <= TOL[f]
            verdicts.append(ok)
            row[f] = round(ans[f], 4)
            row[f + "_dist"] = round(d, 4)
            row[f + "_tol"] = TOL[f]
        row["passes_all"] = all(verdicts)
        row["expected"] = "pass" if kind in ("reference", "alternative") else "fail"
        row["as_expected"] = row["passes_all"] == (row["expected"] == "pass")
        row["why_failing_path_is_wrong"] = why
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df[["decision_point", "kind", "change"] + [f + "_dist" for f in FIELDS] +
             ["passes_all", "as_expected"]].to_string(index=False))
    print("ALL AS EXPECTED:", df.as_expected.all())


if __name__ == "__main__":
    main()
