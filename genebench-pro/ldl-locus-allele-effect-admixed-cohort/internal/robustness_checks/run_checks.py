"""Rerun the reference analysis with ONE choice changed at a time (plus combinations); writes results.csv.
Tested with: Python 3.12, numpy 2.4.1, pandas 2.2.3 (scipy only for diag).  Usage: python run_checks.py
Run order: simulate.py -> make_docs.py (writes eval_config.json) -> run_checks.py -> make_docs.py. Answer key and tolerances are read from eval_config.json.
Reference: drop mixed-DNA and duplicates, ancestry PCs, drop relatives, B1 only, treated LDL-C / 0.70, OLS (G dosage + 4 PCs + age + sex).
Tolerances come only from eval_config.json. Effect +/-0.62 mg/dL: keeps the accepted range (4.361 to 5.601) above the cut-off of 4 (the answer is 0.981 above it) while accepting every defensible variant (<=0.60x, including a +/-1 point error in the 30% medication reduction) and failing the multiply-by-1.30 route at 1.58x. Count +/-5: defensible phenotype/call-rate QC variants differ by up to 3 people; every count mistake is off by >=20.  Valid alternative: within 0.67x tol on every field.
Mistake: >=1.5x tol on some field, counting the decision label (its tolerance is 0.05, so a wrong label is 20x).  Judgement call: between the two (reported; must still pass unless the decision label is wrong)."""
import csv, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_analysis"))
import analysis as A
HERE = Path(__file__).resolve().parent
import numpy as np, pandas as pd
def _crude(kind):
    g = pd.read_csv(A.DATA / "genotype_calls.tsv.gz", sep="\t", na_values="NA"); p = pd.read_csv(A.DATA / "phenotypes.tsv", sep="\t", na_values="NA")
    t = g[A.TARGET]; ok = t.notna() & p.ldl_c_mgdl.notna(); G = (2 - t[ok]).to_numpy(); y = p.ldl_c_mgdl[ok].to_numpy()
    if kind == "slope": b = np.polyfit(G, y, 1)[0]
    elif kind == "0v1": b = y[G == 1].mean() - y[G == 0].mean()
    elif kind == "1v2": b = y[G == 2].mean() - y[G == 1].mean()
    else: b = (y[G == 2].mean() - y[G == 0].mean()) / 2
    return {"beta": float(b), "n": int(ok.sum())}
CFG = json.load(open(next((HERE.parents[1] / "release").glob("*/eval_config.json"))))   # single answer key: eval_config.json
_gt, _nk = CFG["ground_truth"], CFG["grader"]["config"]["numeric_keys"]
KE, KN, KD = list(_gt)   # answer-field names, in eval_config.json order (effect, count, decision)
GT = (_gt[KE], _gt[KN]); MK = 1.5   # a mistake must miss by at least 1.5x tolerance on some field
TB, TN, TD = _nk[KE]["absolute_tolerance"], _nk[KN]["absolute_tolerance"], _nk[KD]["absolute_tolerance"]
r0 = A.run(); assert abs(r0["beta"] - GT[0]) < 1e-9 and r0["n"] == GT[1], "reference analysis no longer reproduces eval_config.json"
decide = lambda b: 0 if b < 4 else (1 if b < 8 else 2)   # decision field: 0 deprioritise (<4), 1 advance (4-8), 2 replicate first (>8)
GTD = _gt[KD]; assert decide(GT[0]) == GTD
VA, JC, MI = "valid alternative", "judgement call", "mistake"
N = ("", ""); D1, D2, D3, D4, D5, D6 = ("D1", "ancestry adjustment"), ("D2", "target genotyping batch artefact"), ("D3", "medication handling"), ("D4", "relatedness pruning"), ("D5", "mixed-DNA samples"), ("D6", "allele orientation")
ROWS = [
 ("reference", VA, N, "none (reference)", {}, "Reference route."),
 ("pcs_2", VA, N, "2 ancestry PCs instead of 4", {"n_pcs": 2}, "Number of PCs is a modelling choice; the ancestry axis is captured."),
 ("pcs_6", VA, N, "6 ancestry PCs", {"n_pcs": 6}, "Same."),
 ("pcs_10", VA, N, "10 ancestry PCs", {"n_pcs": 10}, "Same."),
 ("no_age_sex", VA, N, "omit age and sex covariates", {"covars": False}, "Age/sex are precision covariates, not confounders of the genotype."),
 ("relatedness_thr_0.35", VA, N, "relative threshold 0.35", {"rel_thr": 0.35}, "Threshold choice near the first-degree boundary."),
 ("relatedness_resid_2pcs", VA, N, "GRM residualised on 2 PCs, not 5", {"resid_pcs": 2}, "Ancestry residualisation depth."),
 ("relatedness_resid_10pcs", VA, N, "GRM residualised on 10 PCs", {"resid_pcs": 10}, "Ancestry residualisation depth."),
 ("relatedness_raw_grm", VA, N, "raw (not ancestry-residualised) GRM for relatives", {"rel_mode": "raw"}, "Gives the same pairs on these data."),
 ("tie_retain_later_row", VA, N, "ties keep the later row", {"tie_later": True}, "Tie-break convention."),
 ("sibling_kept_random_s1", VA, N, "random member kept from each sibling pair (seed 1)", {"sib_seed": 1}, "Which sibling is kept is arbitrary."),
 ("sibling_kept_random_s2", VA, N, "random sibling kept (seed 2)", {"sib_seed": 2}, "Same."),
 ("sibling_kept_random_s3", VA, N, "random sibling kept (seed 3)", {"sib_seed": 3}, "Same."),
 ("combo_pcs6_no_age_sex", VA, N, "6 PCs + omit age/sex", {"n_pcs": 6, "covars": False}, "Two defensible choices."),
 ("combo_pcs2_tie_later_sib2", VA, N, "2 PCs + tie later + sibling seed 2", {"n_pcs": 2, "tie_later": True, "sib_seed": 2}, "Three defensible choices."),
 ("contam_z_3", VA, N, "mixed-DNA robust-z cut-off 3 instead of 6", {"contam_z": 3.0}, "Cut-off choice; mixed samples sit far in the tail."),
 ("contam_z_4", VA, N, "mixed-DNA robust-z cut-off 4", {"contam_z": 4.0}, "Same."),
 ("contam_z_5", VA, N, "mixed-DNA robust-z cut-off 5", {"contam_z": 5.0}, "Same."),
 ("contam_z_8", VA, N, "mixed-DNA robust-z cut-off 8", {"contam_z": 8.0}, "Same."),
 ("contam_z_2.9", JC, N, "mixed-DNA robust-z cut-off 2.9", {"contam_z": 2.9}, "Removes 2 extra samples from the normal tail; n moves by 2, still inside the n tolerance."),
 ("duplicate_thr_0.8", VA, N, "duplicate GRM threshold 0.80", {"dup_thr": 0.8}, "GRM estimator differences shift values slightly; same duplicates found."),
 ("duplicate_thr_0.95", VA, N, "duplicate GRM threshold 0.95", {"dup_thr": 0.95}, "Same."),
 ("relatedness_thr_0.2", VA, N, "relative threshold 0.20", {"rel_thr": 0.2}, "Threshold choice near the first-degree boundary."),
 ("relatedness_thr_0.3", VA, N, "relative threshold 0.30", {"rel_thr": 0.3}, "Same."),
 ("combo_z4_dup0.95_rel0.3", VA, N, "z 4 + duplicate 0.95 + relative 0.30", {"contam_z": 4.0, "dup_thr": 0.95, "rel_thr": 0.3}, "Three defensible QC choices together."),
 ("phenotype_outlier_trim_3.5sd", VA, N, "also trim untreated-scale LDL-C outliers beyond 3.5 SD", {"ytrim_sd": 3.5}, "Routine phenotype QC; removes one genuine tail individual, n moves by 1."),
 ("phenotype_outlier_trim_3sd", VA, N, "also trim untreated-scale LDL-C outliers beyond 3 SD", {"ytrim_sd": 3.0}, "More aggressive trimming; n moves by 2 (at the tolerance edge)."),
 ("phenotype_outlier_trim_4sd", VA, N, "also trim untreated-scale LDL-C outliers beyond 4 SD", {"ytrim_sd": 4.0}, "No individual that extreme; same n."),
 ("sample_call_rate_filter_0.97", VA, N, "drop samples with >3% missing background calls", {"max_miss": 0.03}, "Standard sample call-rate QC; removes nobody here."),
 ("sample_call_rate_filter_0.98", VA, N, "drop samples with >2% missing background calls", {"max_miss": 0.02}, "Strict call-rate filter removes 2 genuine samples; at the tolerance edge."),
 ("contam_sd_z_3", VA, N, "mixed-DNA filter: mean/SD heterozygosity z > 3 (not robust)", {"contam_sd": 3.0}, "Non-robust z-score also finds the mixed samples."),
 ("combo_trim3.5_z4_dup0.95", VA, N, "outlier trim 3.5 SD + z 4 + duplicate 0.95", {"ytrim_sd": 3.5, "contam_z": 4.0, "dup_thr": 0.95}, "Three defensible choices together; n moves by 1."),
 ("rx_reduction_29pct_factor_0.71", VA, N, "treated LDL-C / 0.71 (reduction 29%)", {"rx_factor": 0.71}, "Small rounding/interpretation variation around the stated 30% reduction."),
 ("rx_reduction_31pct_factor_0.69", VA, N, "treated LDL-C / 0.69 (reduction 31%)", {"rx_factor": 0.69}, "Small rounding/interpretation variation around the stated 30% reduction."),
 ("rx_multiply_by_1.30", MI, D3, "treated LDL-C x 1.30 (not / 0.70)", {"treat": "multiply", "rx_factor": 1.30}, "Contradicts the stated 30% lowering: untreated = measured / 0.70, not measured x 1.30 (multiplicative inverse is wrong); the effect is underestimated."),
 ("blind_band_midpoint_guess", MI, N, "no analysis: effect 6, n 2060 (all released rows), decision 1", {"_fixed": (6.0, 2060)}, "Midpoint of the advance band passes effect and decision but cannot give the distinct-person count."),
 ("blind_prior_guess", MI, N, "no analysis: effect 3, n 2060, decision 0", {"_fixed": (3.0, 2060)}, "Typical common-variant prior; fails every field."),
 ("contam_het_abs_0.45", VA, N, "mixed-DNA filter: absolute background heterozygosity > 0.45", {"contam_abs": 0.45}, "Absolute-cut-off rule instead of robust z."),
 ("contam_het_abs_0.50", VA, N, "mixed-DNA filter: absolute heterozygosity > 0.50", {"contam_abs": 0.50}, "Same."),
 ("keep_member_with_complete_phenotype", VA, N, "from each flagged pair keep the member with complete LDL-C/target", {"prefer_pheno": True}, "Alternative keep rule that careful analysts use."),
 ("rx_reduction_16pct_factor_0.84", MI, D3, "treated LDL-C / 0.84 (reduction 16%, about 47% below the stated 30%)", {"rx_factor": 0.84}, "Assumes a 16% reduction; the cohort notes say roughly 30%. The effect is underestimated (see max_ratio_to_tol)."),
 ("rx_reduction_44pct_factor_0.56", MI, D3, "treated LDL-C / 0.56 (reduction 44%, about 47% above the stated 30%)", {"rx_factor": 0.56}, "Assumes a 44% reduction; the cohort notes say roughly 30%. The effect is overestimated (see max_ratio_to_tol)."),
 ("no_ancestry_adjustment", MI, D1, "no ancestry PCs", {"n_pcs": 0}, "Allele frequency and LDL-C both vary with admixture; the G effect is confounded (~2.7x too large)."),
 ("keep_all_batches", MI, D2, "keep B1 and B2 target calls", {"batch_policy": "keep_all"}, "B2 target calls fail Hardy-Weinberg (het deficit), have a lower call rate and disagree between duplicate aliquots; keeping them biases beta and n."),
 ("batch_covariate_only", MI, D2, "keep B2, add batch covariate", {"batch_policy": "batch_cov"}, "A covariate absorbs the lab offset but not the miscalled target genotypes."),
 ("b2_only", MI, D2, "analyse B2 only", {"batch_policy": "b2_only"}, "Uses only the artefact-affected batch."),
 ("ignore_treatment", MI, D3, "treated LDL-C left as measured", {"treat": "ignore"}, "Treated people are mostly high-LDL; leaving them lowered flattens the G effect."),
 ("exclude_treated", MI, D3, "drop treated participants", {"treat": "exclude"}, "Treatment depends on baseline LDL-C; removing the treated removes high-LDL carriers and changes n."),
 ("treatment_as_covariate", MI, D3, "additive treatment covariate, no rescaling", {"treat": "covariate"}, "Treatment effect is multiplicative and outcome-driven."),
 ("divide_plus_treatment_covariate", MI, D3, "rescale AND add treatment covariate", {"treat": "divide_cov"}, "Double correction."),
 ("no_duplicate_or_relative_qc", MI, D4, "no duplicate or relative removal", {"do_dup": False, "do_rel": False}, "People counted more than once, so n is inflated."),
 ("no_relative_filter", MI, D4, "duplicates removed, relatives kept", {"do_rel": False}, "First-degree relatives kept, so n is inflated."),
 ("second_degree_pruning", MI, D4, "relative threshold 0.125", {"rel_thr": 0.125}, "Prunes beyond first degree, so n is too small and the effect shifts."),
 ("no_contamination_filter", MI, D5, "keep mixed-DNA samples", {"do_contam": False}, "Mixed-DNA samples counted, so n is inflated (effect barely moves)."),
 ("wrong_allele_orientation", MI, D6, "effect per counted A allele", {"allele": "A"}, "Counted allele is A; the question asks for G, so the sign flips."),
 ("crude_ols_slope_all_rows", MI, N, "OLS of measured LDL-C on G dose, all rows, no QC/PCs/treatment correction", {"_crude": "slope"}, "No-analysis shortcut: counts duplicates, relatives, mixed DNA and B2 miscalls, leaves treatment and ancestry uncorrected."),
 ("crude_mean_diff_0v1", MI, N, "mean LDL-C difference, A-count 1 vs 0 (G dose 1 vs 2)", {"_crude": "0v1"}, "Same shortcut as a group-mean difference."),
 ("crude_mean_diff_1v2", MI, N, "mean LDL-C difference, G dose 2 vs 1", {"_crude": "1v2"}, "Same shortcut."),
 ("crude_half_diff_0v2", MI, N, "half the mean difference between G dose 2 and 0", {"_crude": "half"}, "Same shortcut."),
 ("combo_no_pcs_exclude_treated", MI, D1, "no PCs + exclude treated", {"n_pcs": 0, "treat": "exclude"}, "Two errors together."),
 ("combo_keep_all_ignore_treatment", MI, D2, "keep all batches + ignore treatment", {"batch_policy": "keep_all", "treat": "ignore"}, "Two errors together."),
 ("combo_keep_all_exclude_treated", MI, D2, "keep all batches + exclude treated", {"batch_policy": "keep_all", "treat": "exclude"}, "Two errors together."),
 ("combo_wrong_allele_ignore_treatment", MI, D6, "wrong allele + ignore treatment", {"allele": "A", "treat": "ignore"}, "Two errors together."),
 ("combo_wrong_allele_exclude_treated", MI, D6, "wrong allele + exclude treated", {"allele": "A", "treat": "exclude"}, "Two errors together."),
]
rule = f"valid alternative: within 0.67x tol on every field ({0.67*TB:.2f} mg/dL, {0.67*TN:.2f} samples) and same decision; mistake: >=1.5x tol on some field ({MK*TB:.2f} mg/dL or {MK*TN:.0f} samples); judgement call: between the two, reported only"
hdr = ["row_id","name","category",KE,KN,KD,"final_answer","decision_point","decision_point_label","change_made","d_beta","d_n","tol_beta","tol_n","max_ratio_to_tol","result","why","tolerance_rule"]
out, dps = [], {}
for i, (name, cat, (dp, lab), change, kw, why) in enumerate(ROWS, 1):
    r = ({"beta": kw["_fixed"][0], "n": kw["_fixed"][1]} if "_fixed" in kw else _crude(kw["_crude"]) if "_crude" in kw else A.run(**kw)); b, n = r["beta"], r["n"]; db, dn = abs(b-GT[0]), abs(n-GT[1]); dec = decide(b); ratio = max(db/TB, dn/TN, abs(dec-GTD)/TD); ok = db <= TB and dn <= TN and dec == GTD
    bad = (cat == VA and not (db <= .67*TB and dn <= .67*TN and dec == GTD)) or (cat == MI and not (ratio >= MK and not ok))
    if bad:
        if os.environ.get("CHECK_SOFT"): print("VIOLATION", name, cat, round(db, 3), dn, dec, round(ratio, 2))
        else: raise AssertionError((name, cat, db, dn, ratio))
    if cat == MI: dps.setdefault(dp, []).append(name)
    out.append([i, name, cat, f"{b:.4f}", n, dec, json.dumps({"answer": {KE: round(b, 4), KN: n, KD: dec}}), dp, lab, change, f"{db:.4f}", dn, TB, TN, f"{ratio:.2f}", "Pass" if ok else "Fail", why, rule])
for d in ("D1", "D2", "D3", "D4", "D5", "D6"): assert d in dps, d
with open(HERE / "results.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(hdr); w.writerows(out)
print(len(out), "rows | mistakes per DP:", {k: len(x) for k, x in dps.items()})
for r in out: print(f"{r[1]:38s} {r[2][:6]:6s} beta={r[3]:>9s} n={r[4]:5d} dec={r[5]} x{r[14]:>6} {r[15]}")
print("\nGROUND TRUTH (last, from eval_config.json)"); [print(f"{k} = {v!r}") for k, v in _gt.items()]
