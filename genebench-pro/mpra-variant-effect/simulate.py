#!/usr/bin/env python3
"""
simulate.py — regenerates every file in data_files/ from scratch.
NEVER sent to the models.

Scenario: lentiviral-free episomal MPRA in HepG2 testing 60 non-coding SNVs
from a liver-trait GWAS locus set (ref + alt oligo each), 20 scrambled
negative-control oligos and 6 positive-control enhancers. 4 biological
replicate transfections; each replicate yields one plasmid-DNA and one
cDNA (RNA) barcode library. Barcode -> oligo association comes from a
separate subassembly run.

Tested with: Python 3.13, numpy 2.5.3, pandas 3.0.5
"""
import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ #
# HIDDEN SETTINGS (all ground-truth parameters live here)
# ------------------------------------------------------------------ #
SEED = 20261008
N_VARIANTS = 60
N_NEG = 20
N_POS = 6
BC_PER_OLIGO = (18, 32)            # barcodes per oligo (uniform int range)
N_UNMAPPED_BC = 140                # barcodes with no subassembly assignment
REPS = ["rep1", "rep2", "rep3", "rep4"]
DNA_DEPTH = {"rep1": 60.0, "rep2": 85.0, "rep3": 45.0, "rep4": 70.0}   # mean DNA reads / barcode
RNA_DEPTH = {"rep1": 40.0, "rep2": 30.0, "rep3": 55.0, "rep4": 25.0}   # mean RNA reads / barcode at log2 act 0
BC_ABUND_SD = 0.65                 # lognormal sd of plasmid barcode abundance (shared across reps)
BC_RNA_NOISE_SD = 0.30             # barcode-level expression noise (natural log)
REP_OLIGO_NOISE_SD = 0.10          # replicate x oligo noise (log2)
NB_SIZE_DNA = 40.0
NB_SIZE_RNA = 15.0
NEG_LOG2_ACT_SD = 0.25             # neg controls ~ basal (log2 0)
POS_LOG2_ACT = 3.2
TEST_REF_LOG2_MEAN, TEST_REF_LOG2_SD = 1.1, 0.8   # test oligos sit above basal
FRAC_TRUE_EFFECT = 0.25
EFFECT_SD = 0.9

# Planted problems
SWAPPED_REP = "rep3"               # DNA and RNA columns exchanged for this replicate
FOCAL_A = "VAR_031"                # minus-strand, strand-ambiguous A/T SNV
FOCAL_A_REF_LOG2 = 2.0             # true ref activity rel. to basal
FOCAL_A_SKEW = -1.20               # true log2(alt/ref)
FOCAL_B = "VAR_052"                # plus-strand G>A, near-null effect
FOCAL_B_REF_LOG2 = 1.5
FOCAL_B_SKEW = 0.15
ARTIFACT_PER_REP_FOCAL_B_ALT = 6   # low-DNA / high-RNA template-switch barcodes on VAR_052 alt
N_RANDOM_ARTIFACTS = 25            # same artefact sprinkled elsewhere
ARTIFACT_DNA = (0, 4)
ARTIFACT_RNA = (300, 800)
FRAC_DROPOUT_NA_REP4 = 0.02        # sequencing dropout written as NA in rep4

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_files")


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT, exist_ok=True)

    # ---------------- variants ---------------- #
    pairs_nonamb = [("C", "T"), ("G", "A"), ("A", "G"), ("T", "C"), ("C", "A"),
                    ("G", "T"), ("A", "C"), ("T", "G")]
    pairs_amb = [("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")]
    var_rows = []
    for i in range(1, N_VARIANTS + 1):
        vid = f"VAR_{i:03d}"
        if rng.random() < 0.2:
            ref, alt = pairs_amb[rng.integers(len(pairs_amb))]
        else:
            ref, alt = pairs_nonamb[rng.integers(len(pairs_nonamb))]
        strand = "-" if rng.random() < 0.45 else "+"
        chrom = rng.choice(["chr1", "chr2", "chr8", "chr11", "chr19"])
        pos = int(rng.integers(1_000_000, 200_000_000))
        ref_l2 = rng.normal(TEST_REF_LOG2_MEAN, TEST_REF_LOG2_SD)
        eff = rng.normal(0, EFFECT_SD) if rng.random() < FRAC_TRUE_EFFECT else 0.0
        if vid == FOCAL_A:
            ref, alt, strand, ref_l2, eff = "A", "T", "-", FOCAL_A_REF_LOG2, FOCAL_A_SKEW
        if vid == FOCAL_B:
            ref, alt, strand, ref_l2, eff = "G", "A", "+", FOCAL_B_REF_LOG2, FOCAL_B_SKEW
        var_rows.append(dict(variant_id=vid, chrom=chrom, pos=pos, ref=ref, alt=alt,
                             strand=strand, ref_l2=ref_l2, eff=eff))
    V = pd.DataFrame(var_rows)

    # ---------------- oligos ---------------- #
    olig = []
    k = 0
    order = rng.permutation(N_VARIANTS * 2 + N_NEG + N_POS)
    for _, r in V.iterrows():
        for allele, l2 in (("ref", r.ref_l2), ("alt", r.ref_l2 + r.eff)):
            g = r.ref if allele == "ref" else r.alt
            base = COMP[g] if r.strand == "-" else g
            olig.append(dict(variant_id=r.variant_id, oligo_type="test", oligo_strand=r.strand,
                             allele_base=base, true_l2=l2, true_allele=allele))
    for j in range(N_NEG):
        olig.append(dict(variant_id="", oligo_type="negative_control",
                         oligo_strand="+", allele_base="", true_l2=rng.normal(0, NEG_LOG2_ACT_SD),
                         true_allele=""))
    for j in range(N_POS):
        olig.append(dict(variant_id="", oligo_type="positive_control", oligo_strand="+",
                         allele_base="", true_l2=POS_LOG2_ACT + rng.normal(0, 0.3), true_allele=""))
    O = pd.DataFrame(olig)
    O["oligo_id"] = [f"OL{int(x)+1:04d}" for x in order]
    neg_i = O.oligo_type == "negative_control"
    O.loc[neg_i, "oligo_name"] = [f"SCR_{j+1:02d}" for j in range(neg_i.sum())]
    pos_i = O.oligo_type == "positive_control"
    O.loc[pos_i, "oligo_name"] = [f"POS_{n}" for n in ["ALB_enh", "APOA1_enh", "SERPINA1_enh",
                                                       "TTR_enh", "HNF4A_enh", "CMV_enh"]]
    t = O.oligo_type == "test"
    O.loc[t, "oligo_name"] = O.loc[t, "variant_id"] + "_" + O.loc[t, "allele_base"]

    # ---------------- barcodes ---------------- #
    bc_rows = []
    used = set()

    def new_bc():
        while True:
            s = "".join(rng.choice(list("ACGT"), 15))
            if s not in used:
                used.add(s)
                return s

    for _, o in O.iterrows():
        nb = int(rng.integers(BC_PER_OLIGO[0], BC_PER_OLIGO[1] + 1))
        for _ in range(nb):
            bc_rows.append(dict(barcode=new_bc(), oligo_id=o.oligo_id, true_l2=o.true_l2,
                                artifact_rep=None))
    # planted artefacts on VAR_052 alt
    b_alt = O[(O.variant_id == FOCAL_B) & (O.true_allele == "alt")].oligo_id.item()
    a_ids = O[O.variant_id == FOCAL_A].oligo_id.tolist()
    for rep in ["rep1", "rep2", "rep4"]:
        for _ in range(ARTIFACT_PER_REP_FOCAL_B_ALT):
            bc_rows.append(dict(barcode=new_bc(), oligo_id=b_alt, true_l2=np.nan, artifact_rep=rep))
    pool = O[(O.oligo_type == "test") & ~O.oligo_id.isin(a_ids + [b_alt])].oligo_id.values
    for _ in range(N_RANDOM_ARTIFACTS):
        bc_rows.append(dict(barcode=new_bc(), oligo_id=rng.choice(pool), true_l2=np.nan,
                            artifact_rep=rng.choice(["rep1", "rep2", "rep4"])))
    for _ in range(N_UNMAPPED_BC):
        bc_rows.append(dict(barcode=new_bc(), oligo_id="", true_l2=0.0, artifact_rep=None))
    B = pd.DataFrame(bc_rows)
    B = B.sample(frac=1.0, random_state=SEED % 2**31).reset_index(drop=True)

    nb = len(B)
    abund = rng.lognormal(0, BC_ABUND_SD, nb)
    bc_noise = rng.normal(0, BC_RNA_NOISE_SD, nb)
    rep_olig_noise = {rep: dict(zip(O.oligo_id, rng.normal(0, REP_OLIGO_NOISE_SD, len(O))))
                      for rep in REPS}

    def nb_draw(mu, size):
        p = size / (size + mu)
        return rng.negative_binomial(size, p)

    out = pd.DataFrame({"barcode": B.barcode, "oligo_id": B.oligo_id})
    for rep in REPS:
        mu_d = DNA_DEPTH[rep] * abund
        dna = nb_draw(mu_d, NB_SIZE_DNA)
        l2 = B.true_l2.fillna(0).values + np.array(
            [rep_olig_noise[rep].get(o, 0.0) for o in B.oligo_id])
        mu_r = RNA_DEPTH[rep] * abund * 2.0 ** l2 * np.exp(bc_noise)
        rna = nb_draw(mu_r, NB_SIZE_RNA)
        art = B.artifact_rep.notna().values
        # artefact barcodes: barely present in plasmid pool everywhere
        dna[art] = rng.integers(ARTIFACT_DNA[0], ARTIFACT_DNA[1] + 1, art.sum())
        rna[art] = rng.integers(0, 4, art.sum())
        hit = (B.artifact_rep == rep).values
        rna[hit] = rng.integers(ARTIFACT_RNA[0], ARTIFACT_RNA[1] + 1, hit.sum())
        if rep == SWAPPED_REP:
            dna, rna = rna, dna
        out[f"{rep}_DNA"] = dna.astype(float)
        out[f"{rep}_RNA"] = rna.astype(float)
    na = rng.random(nb) < FRAC_DROPOUT_NA_REP4
    out.loc[na, ["rep4_DNA", "rep4_RNA"]] = np.nan
    cols = ["barcode", "oligo_id"] + [f"{r}_{x}" for r in REPS for x in ("DNA", "RNA")]
    out = out[cols]
    for c in cols[2:]:
        out[c] = out[c].astype("Int64")
    out.to_csv(os.path.join(OUT, "barcode_counts.tsv"), sep="\t", index=False, na_rep="NA")

    O_out = O[["oligo_id", "oligo_name", "oligo_type", "variant_id", "oligo_strand", "allele_base"]]
    O_out = O_out.sort_values("oligo_id")
    O_out.to_csv(os.path.join(OUT, "oligo_library.tsv"), sep="\t", index=False)

    V[["variant_id", "chrom", "pos", "ref", "alt"]].to_csv(
        os.path.join(OUT, "variants.tsv"), sep="\t", index=False)

    ss = pd.DataFrame({
        "library_id": [f"L{i:02d}" for i in range(1, 9)],
        "replicate": [r for r in REPS for _ in (0, 1)],
        "library_type": ["DNA", "RNA"] * 4,
        "count_column": [f"{r}_{x}" for r in REPS for x in ("DNA", "RNA")],
        "transfection_date": ["2026-05-12"] * 2 + ["2026-05-14"] * 2 + ["2026-05-19"] * 2 + ["2026-05-21"] * 2,
        "cell_line": ["HepG2"] * 8,
        "i7_index": ["N701", "N702", "N703", "N704", "N705", "N706", "N707", "N710"],
        "notes": ["", "", "", "", "re-demultiplexed after index sheet correction", "", "",
                  "lane 2 partial failure"],
    })
    ss.to_csv(os.path.join(OUT, "sample_sheet.tsv"), sep="\t", index=False)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
