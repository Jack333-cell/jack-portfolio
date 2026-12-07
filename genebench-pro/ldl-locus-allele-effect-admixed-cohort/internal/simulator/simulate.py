"""Simulator for ldl_locus_allele_effect_admixed_cohort. Deterministic (SEED). Not shipped."""
import json, gzip
from pathlib import Path
import numpy as np, pandas as pd

SEED = 20261046
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "release" / "ldl_locus_allele_effect_admixed_cohort" / "data_files"
rng = np.random.default_rng(SEED)

U, M = 2000, 900
N_PAIRS, N_DUP, N_CONTAM, N_MISSPHENO = 70, 60, 30, 30
TRUE_BETA_G = 5.2                    # mg/dL per G copy, untreated scale (hidden parameter)
ANC_EFFECT, LAB_B_OFFSET, RX_REDUCTION = 12.0, 15.0, 0.30
CONTAM_MIX = 0.40
FG = (0.10, 0.75)                    # G allele freq, ancestry 1 / 2

q = np.where(rng.random(U) < 0.70, rng.beta(1, 25, U), rng.beta(6, 3, U))
idx = rng.permutation(U)
pair_idx = idx[:2 * N_PAIRS].reshape(N_PAIRS, 2)
q[pair_idx[:, 1]] = q[pair_idx[:, 0]]
o = 2 * N_PAIRS
dup_src = idx[o:o + N_DUP]; o += N_DUP
contam = idx[o:o + N_CONTAM]; o += N_CONTAM
misspheno = idx[o:o + N_MISSPHENO]

p1 = rng.uniform(0.10, 0.90, M)
p2 = np.clip(p1 + rng.normal(0, 0.15, M), 0.03, 0.97)
freq = (1 - q)[:, None] * p1 + q[:, None] * p2
fG = (1 - q) * FG[0] + q * FG[1]
geno = rng.binomial(2, freq).astype(int)
Gcp = rng.binomial(2, fG).astype(int)
for i, j in pair_idx:                      # full-sib pairs from shared (unobserved) parents
    f = np.append(freq[i], fG[i])
    par = rng.random((2, 2, f.size)) < f
    for k in (i, j):
        pick = rng.random((2, f.size)) < 0.5
        d = np.where(pick[0], par[0, 0], par[0, 1]).astype(int) + np.where(pick[1], par[1, 0], par[1, 1]).astype(int)
        geno[k] = d[:M]; Gcp[k] = d[M]

age = np.clip(np.round(rng.normal(55, 10, U)), 30, 80).astype(int)
male = (rng.random(U) < 0.48).astype(int)
batch = np.where(rng.random(U) < 0.5, 1, 2)
batch[pair_idx[:, 1]] = batch[pair_idx[:, 0]]

y0 = 130 + TRUE_BETA_G * Gcp + ANC_EFFECT * q + 0.35 * (age - 55) + 6 * male + rng.normal(0, 26, U)
rx = (rng.random(U) < 0.95 / (1 + np.exp(-((y0 - 140) / 5 + 0.04 * (age - 55))))).astype(int)   # prescribing driven by untreated LDL-C and age only; genotype acts through LDL-C
meas = y0 + np.where(batch == 2, LAB_B_OFFSET, 0.0)
r = np.clip(rng.normal(RX_REDUCTION, 0.05, U), 0.1, 0.5)
ldl = np.where(rx == 1, meas * (1 - r), meas)

tdose = 2 - Gcp                                        # counted allele = A, other = G
_ = rng.random(U)                                      # same draws as the retired v1 artefact, so downstream data are unchanged
cm = rng.random((N_CONTAM, M + 1)) < CONTAM_MIX        # contaminated (mixed-DNA) samples
geno[contam] = np.where(cm[:, :M], 1, geno[contam]); tdose[contam] = np.where(cm[:, M], 1, tdose[contam])

G = np.column_stack([geno, tdose]).astype(float)
dup_G = G[dup_src].copy()
flip = rng.random(dup_G.shape) < 0.002; dup_G[flip] = rng.integers(0, 3, flip.sum())
rows_G = np.vstack([G, dup_G]); src = np.concatenate([np.arange(U), dup_src])
is_dup = np.r_[np.zeros(U, bool), np.ones(N_DUP, bool)]
rows_G[rng.random(rows_G.shape) < 0.01] = np.nan
rows_G[:, -1] = np.where(np.isnan(rows_G[:, -1]), np.r_[G[:, -1], dup_G[:, -1]], rows_G[:, -1])   # target never missing
# --- v2: realistic wave-specific calling failure at the target (B2): het calls collapse into the G/G cluster,
#     some A/A calls drift to A/G, some calls fail; applied independently to every row (duplicate aliquots disagree). Separate RNG. ---
P_HET_COLLAPSE, P_HOMA_TO_HET, P_NA_B2 = 0.55, 0.20, 0.07
rg = np.random.default_rng(SEED + 7)
b2row = (batch[src] == 2) & ~np.isin(src, contam)
trueA = (2 - Gcp[src]).astype(float); u = rg.random(n_rows := len(src)); u2 = rg.random(n_rows)
call = trueA.copy()
call[b2row & (trueA == 1) & (u < P_HET_COLLAPSE)] = 0
call[b2row & (trueA == 2) & (u < P_HOMA_TO_HET)] = 1
call[b2row & (u2 < P_NA_B2)] = np.nan
rows_G[:, -1] = np.where(b2row, call, rows_G[:, -1])
n = len(src)
ldl_rows = np.round(ldl[src] + np.where(is_dup, rng.normal(0, 3, n), 0), 1)
ldl_rows[np.isin(src, misspheno)] = np.nan

order = rng.permutation(n)
rows_G, src, is_dup, ldl_rows = rows_G[order], src[order], is_dup[order], ldl_rows[order]
ids = np.array([f"S{v:05d}" for v in rng.permutation(90000)[:n] + 10000])

tpos = 437
var_order = list(range(M))[:tpos] + [M] + list(range(M))[tpos:]
names = [f"var_{k+1:04d}" for k in range(M + 1)]
gdf = pd.DataFrame(rows_G[:, var_order], columns=names); gdf.insert(0, "sample_id", ids)
import io
buf = io.StringIO(); gdf.to_csv(buf, sep="\t", index=False, na_rep="NA", float_format="%d")
with open(OUT / "genotype_calls.tsv.gz", "wb") as raw:
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode())

GRCH38 = [248956422,242193529,198295559,190214555,181538259,170805979,159345973,145138636,138394717,133797422,135086622,133275309,114364328,107043718,101991189,90338345,83257441,80373285,58617616,64444167,46709983,50818468]
cum = np.cumsum(GRCH38); rpos = np.sort(np.random.default_rng(SEED + 11).integers(1, cum[-1], M + 1))
ch_ = np.searchsorted(cum, rpos, side="right"); po_ = rpos - np.r_[0, cum][ch_]
alle = np.array(list("ACGT")); vi = []
for k in range(M + 1):
    if k == tpos: vi.append((names[k], int(ch_[k]) + 1, int(po_[k]), "A", "G"))
    else:
        a, b = rng.choice(4, 2, replace=False); vi.append((names[k], int(ch_[k]) + 1, int(po_[k]), alle[a], alle[b]))
pd.DataFrame(vi, columns=["variant_id", "chrom", "pos", "counted_allele", "other_allele"]).to_csv(OUT / "variant_info.tsv", sep="\t", index=False)
b_rows = batch[src]
pd.DataFrame({"sample_id": ids, "genotyping_batch": np.where(b_rows == 1, "B1", "B2")}).to_csv(OUT / "samples.tsv", sep="\t", index=False)
pd.DataFrame({"sample_id": ids, "assay_lab": np.where(b_rows == 1, "LabA", "LabB"), "ldl_c_mgdl": ldl_rows,
              "lipid_lowering_rx": rx[src], "age_years": age[src], "sex": np.where(male[src] == 1, "M", "F")}
             ).to_csv(OUT / "phenotypes.tsv", sep="\t", index=False, na_rep="NA")
(OUT / "cohort_notes.txt").write_text(f"""Cohort handoff notes

Study: adult cohort with a fasting LDL-cholesterol draw, genotyped on a genome-wide array in two laboratory/genotyping waves.

Files
- genotype_calls.tsv.gz : one row per sample_id, one column per variant. Values are copies (0/1/2) of the variant's COUNTED allele in variant_info.tsv; NA = no call.
- variant_info.tsv      : variant_id, chrom, pos, counted_allele, other_allele.
- samples.tsv           : sample_id, genotyping_batch (B1/B2).
- phenotypes.tsv        : sample_id, assay_lab, ldl_c_mgdl (LDL-C in mg/dL, as measured), lipid_lowering_rx (1 = on lipid-lowering medication at the time of the draw, 0 = not), age_years, sex (F/M). NA = missing.

Notes
- The variant of interest is {names[tpos]}.
- Lipid-lowering medication of the class used in this cohort lowers measured LDL-C by 30% on average.
""")
json.dump({"seed": SEED, "target_variant": names[tpos], "true_beta_G_per_copy": TRUE_BETA_G, "ancestry_effect": ANC_EFFECT,
           "lab_B_offset": LAB_B_OFFSET, "rx_reduction": RX_REDUCTION, "b2_target_failure": {"het_to_GG": P_HET_COLLAPSE, "AA_to_AG": P_HOMA_TO_HET, "no_call": P_NA_B2},
           "n_unique": U, "n_background_snps": M, "n_sib_pairs": N_PAIRS, "n_dup": N_DUP, "n_contaminated": N_CONTAM,
           "n_missing_pheno": N_MISSPHENO, "contam_mix": CONTAM_MIX, "freq_G_anc1_anc2": FG},
          open(HERE / "hidden_parameters.json", "w"), indent=2)
print("rows", n, "target", names[tpos])
