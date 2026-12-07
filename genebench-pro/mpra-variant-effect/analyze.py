#!/usr/bin/env python3
"""
analyze.py — reference analysis. Reads ONLY data_files/ and prints the answer key.
NEVER sent to the models.

Tested with: Python 3.13, numpy 2.5.3, pandas 3.0.5

Decision points (one named step each):
  step1_load            drop barcodes without an oligo assignment
  step2_library_qc      check every replicate's DNA/RNA column orientation; repair swaps
  step3_barcode_filter  remove barcodes with too little plasmid DNA in a replicate
  step4_oligo_activity  per oligo x replicate log2(sum RNA / sum DNA)
  step5_normalize       centre each replicate on the median negative-control activity
  step6_allele_assign   map oligo allele_base to GRCh38 ref/alt using oligo_strand
  step7_combine         per-replicate skew and activity, averaged over replicates
"""
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_files")
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
FOCAL_A, FOCAL_B = "VAR_031", "VAR_052"

DEFAULT = dict(
    rep_qc="fix",            # fix | drop | none
    min_dna=10,              # per-replicate DNA count floor (0 = no filter)
    min_dna_all_reps=False,  # require the floor in every replicate
    min_bc=5,                # min passing barcodes per oligo x replicate
    aggregate="sum",         # sum | median_log | mean_ratio
    pseudocount=0.0,
    cpm=False,               # depth-normalise each library before aggregating
    normalize="neg_median",  # neg_median | neg_mean | all_median | none
    allele="strand_aware",   # strand_aware | naive
    combine="mean",          # mean | median | pooled
    reps_override=None,      # list of replicates to use (overrides rep_qc result)
)


def run(opts=None, verbose=False):
    o = dict(DEFAULT, **(opts or {}))
    say = print if verbose else (lambda *a, **k: None)

    # ---- step1_load ----
    bc = pd.read_csv(os.path.join(DATA, "barcode_counts.tsv"), sep="\t",
                     keep_default_na=False, na_values=["NA"])
    lib = pd.read_csv(os.path.join(DATA, "oligo_library.tsv"), sep="\t",
                      keep_default_na=False)
    var = pd.read_csv(os.path.join(DATA, "variants.tsv"), sep="\t")
    n0 = len(bc)
    bc = bc[bc.oligo_id.astype(str).str.len() > 0].copy()
    reps = sorted({c.split("_")[0] for c in bc.columns if c.endswith("_DNA")})
    say(f"[step1_load] {n0} barcodes, {n0-len(bc)} unassigned dropped, replicates={reps}")

    # ---- step2_library_qc ----
    # Plasmid DNA libraries are aliquots of the same pool: their barcode counts must
    # correlate tightly with each other, and positive controls must show RNA > DNA.
    typ = lib.set_index("oligo_id").oligo_type
    lg = np.log1p(bc[[f"{r}_{x}" for r in reps for x in ("DNA", "RNA")]])
    pos = bc.oligo_id.map(typ) == "positive_control"
    swapped = []
    for r in reps:
        others = [f"{q}_DNA" for q in reps if q != r]
        c_dna = np.nanmedian([lg[f"{r}_DNA"].corr(lg[x]) for x in others])
        c_rna = np.nanmedian([lg[f"{r}_RNA"].corr(lg[x]) for x in others])
        pc = np.log2(bc.loc[pos, f"{r}_RNA"].sum() / bc.loc[pos, f"{r}_DNA"].sum())
        flag = c_rna > c_dna and pc < 0
        say(f"[step2_library_qc] {r}: corr(DNA,otherDNA)={c_dna:.3f} "
            f"corr(RNA,otherDNA)={c_rna:.3f} posctrl log2(RNA/DNA)={pc:+.2f} "
            f"{'-> DNA/RNA SWAPPED' if flag else 'ok'}")
        if flag:
            swapped.append(r)
    use = list(reps)
    for r in swapped:
        if o["rep_qc"] == "fix":
            bc[[f"{r}_DNA", f"{r}_RNA"]] = bc[[f"{r}_RNA", f"{r}_DNA"]].values
        elif o["rep_qc"] == "drop":
            use.remove(r)
    if o["reps_override"]:
        use = list(o["reps_override"])
    say(f"[step2_library_qc] action={o['rep_qc']} swapped={swapped} using={use}")

    # ---- step3_barcode_filter ----
    keep = {}
    allpass = np.ones(len(bc), bool)
    for r in use:  # floor applied on raw read counts
        ok = bc[f"{r}_DNA"].notna() & bc[f"{r}_RNA"].notna()
        if o["min_dna"] > 0:
            ok &= bc[f"{r}_DNA"] >= o["min_dna"]
        keep[r] = ok
        allpass &= ok.values
    if o["cpm"]:
        for r in use:
            for x in ("DNA", "RNA"):
                c = f"{r}_{x}"
                bc[c] = bc[c] / bc[c].sum() * 1e6
    if o["min_dna_all_reps"]:
        for r in use:
            keep[r] = pd.Series(allpass, index=bc.index)
    say("[step3_barcode_filter] passing barcodes: " +
        ", ".join(f"{r}={int(keep[r].sum())}" for r in use))

    # ---- step4_oligo_activity ----
    act = {}
    for r in use:
        d = bc[keep[r]]
        g = d.groupby("oligo_id")
        n = g.size()
        if o["aggregate"] == "sum":
            a = np.log2((g[f"{r}_RNA"].sum() + o["pseudocount"]) /
                        (g[f"{r}_DNA"].sum() + o["pseudocount"]))
        elif o["aggregate"] == "median_log":
            lr = np.log2((d[f"{r}_RNA"] + max(o["pseudocount"], 1)) /
                         (d[f"{r}_DNA"] + max(o["pseudocount"], 1)))
            a = lr.groupby(d.oligo_id).median()
        elif o["aggregate"] == "mean_ratio":
            rr = (d[f"{r}_RNA"] + max(o["pseudocount"], 1)) / (d[f"{r}_DNA"] + max(o["pseudocount"], 1))
            a = np.log2(rr.groupby(d.oligo_id).mean())
        a = a[n >= o["min_bc"]]
        act[r] = a.replace([np.inf, -np.inf], np.nan)
    A = pd.DataFrame(act)
    say(f"[step4_oligo_activity] oligos with activity: " +
        ", ".join(f"{r}={A[r].notna().sum()}" for r in use))

    # ---- step5_normalize ----
    neg = lib.loc[lib.oligo_type == "negative_control", "oligo_id"]
    for r in use:
        if o["normalize"] == "neg_median":
            c = A.loc[A.index.isin(neg), r].median()
        elif o["normalize"] == "neg_mean":
            c = A.loc[A.index.isin(neg), r].mean()
        elif o["normalize"] == "all_median":
            c = A[r].median()
        else:
            c = 0.0
        A[r] = A[r] - c
        say(f"[step5_normalize] {r}: offset={c:+.3f}")

    # ---- step6_allele_assign ----
    t = lib[lib.oligo_type == "test"].merge(var, on="variant_id")
    if o["allele"] == "strand_aware":
        g = np.where(t.oligo_strand == "-", t.allele_base.map(COMP), t.allele_base)
    else:
        g = t.allele_base.values
    t["allele"] = np.where(g == t.ref, "ref", np.where(g == t.alt, "alt", "unmatched"))
    say(f"[step6_allele_assign] mode={o['allele']} counts={t.allele.value_counts().to_dict()}")
    for v in (FOCAL_A, FOCAL_B):
        say("   ", v, t[t.variant_id == v][["oligo_id", "oligo_strand", "allele_base",
                                             "ref", "alt", "allele"]].to_dict("records"))

    # ---- step7_combine ----
    def oligo(v, al):
        x = t[(t.variant_id == v) & (t.allele == al)].oligo_id
        return x.iloc[0] if len(x) else None

    res = {}
    for v, key in ((FOCAL_A, "VAR_031"), (FOCAL_B, "VAR_052")):
        ro, ao = oligo(v, "ref"), oligo(v, "alt")
        if ro is None or ao is None:
            res[key] = (np.nan, np.nan)
            continue
        if o["combine"] == "pooled":
            def pooled(oid):
                num = sum(bc.loc[keep[r] & (bc.oligo_id == oid), f"{r}_RNA"].sum() for r in use)
                den = sum(bc.loc[keep[r] & (bc.oligo_id == oid), f"{r}_DNA"].sum() for r in use)
                return np.log2(num / den)
            negs = [pooled(n) for n in neg]
            base = np.median(negs)
            ref_a, alt_a = pooled(ro) - base, pooled(ao) - base
            skew = alt_a - ref_a
        else:
            sk = A.loc[ao] - A.loc[ro]
            agg = np.nanmean if o["combine"] == "mean" else np.nanmedian
            skew, ref_a = agg(sk.values), agg(A.loc[ro].values)
            say(f"[step7_combine] {v}: per-rep skew " +
                ", ".join(f"{r}={sk[r]:+.3f}" for r in use) +
                " | per-rep ref activity " + ", ".join(f"{r}={A.loc[ro, r]:+.3f}" for r in use))
        res[key] = (float(skew), float(ref_a))

    answer = {
        "VAR_031_log2_allelic_skew": res["VAR_031"][0],
        "VAR_031_ref_log2_activity": res["VAR_031"][1],
        "VAR_052_log2_allelic_skew": res["VAR_052"][0],
    }
    return answer


if __name__ == "__main__":
    ans = run(verbose=True)
    print(json.dumps(ans, indent=2))
