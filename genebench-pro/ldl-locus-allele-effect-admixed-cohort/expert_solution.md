Expert solution: ldl_locus_allele_effect_admixed_cohort

What's tricky

Six problems stack on one estimate and one decision: admixture confounds the locus (allele frequency and LDL-C both track ancestry), the target genotype calls fail in one batch (B2: Hardy-Weinberg break, lower call rate, duplicate aliquots that disagree), treatment is outcome-driven so it must be corrected on the multiplicative scale, duplicates, relatives and mixed-DNA samples inflate n, and the counted allele is not the allele asked about.

D1: Ancestry adjustment

Saw: the G allele is much more frequent in one ancestry axis, and LDL-C rises with the same axis.

Did: four PCs from the standardised background panel as covariates.

Why: removes admixture confounding without touching the causal path.

What goes wrong: no PCs: effect 8.077, n 916 (20.00x tol).

D2: Target genotyping batch artefact

Saw: at var_0438 only, B2 has a lower call rate, a heterozygote deficit that breaks Hardy-Weinberg proportions (chi-square about 244 against 54 in B1), and duplicate aliquots that disagree; the background panel looks the same in both waves.

Did: analysed B1 target calls only.

Why: B2 target calls are unreliable (heterozygotes collapse into the G/G cluster, some A/A calls drift to A/G); a batch covariate cannot repair miscalled dosages.

What goes wrong: keep all batches: effect 5.891, n 1808 (178.40x tol); batch covariate only: effect 3.336, n 1808 (178.40x tol); B2 only: effect 2.350, n 892 (20.00x tol).

D3: Medication handling

Saw: treated people are mostly high baseline LDL-C; medication lowers LDL-C by roughly 30%.

Did: treated LDL-C / 0.70 to the untreated scale.

Why: treatment is multiplicative and outcome-driven.

What goes wrong: ignore: effect 1.708, n 916 (20.00x tol); exclude treated: effect 4.055, n 529 (77.40x tol); additive covariate: effect 2.297, n 916 (20.00x tol); rescale and covariate: effect 2.588, n 916 (20.00x tol); rx_reduction_44pct_factor_0.56 (treated LDL-C / 0.56; assumed 44% reduction): effect 7.709, n 916 (4.40x tol; decision remains 1).

D4: Relatedness pruning

Saw: exact-duplicate genotype rows and sibling pairs.

Did: duplicates at GRM > 0.90, relatives at ancestry-residualised GRM > 0.25.

Why: each person must count once.

What goes wrong: no QC: effect 4.734, n 978 (12.40x tol); relatives kept: effect 4.690, n 948 (6.40x tol); second-degree pruning: effect 5.662, n 837 (15.80x tol).

D5: Mixed-DNA samples

Saw: a tail of samples with excess heterozygosity.

Did: dropped samples whose background-panel heterozygosity has a robust z-score (median/MAD) above 6; cut-offs from z = 3 to 8 all give n = 916 (z = 2.9 gives 914, still inside tolerance) because the mixed samples sit far out in the tail.

Why: mixed DNA is not one person.

What goes wrong: 30 mixed-DNA samples were simulated; about 20 fall in the B1 complete-case set, so skipping the filter raises n by 20. No filter: effect 5.163, n 936 (4.00x tol); the effect barely moves, so only n catches it.

Other choices in analysis.py

Covariates: the model is OLS of untreated-scale LDL-C on G dosage, 4 ancestry PCs, age and sex. Age and sex are precision covariates; omitting them moves the effect by 0.03 (valid alternative).

Which sample is kept from a flagged pair: the one with the lower background-panel missingness (ties: first row). Keeping a random member, or the later row, stays inside tolerance (effect 4.58 to 5.34 over 100 random draws, n always 916, decision always 1).

Tolerances: effect +/-0.62 mg/dL (about 0.37 SE) keeps the accepted range (4.361 to 5.601) on one side of the cut-off of 4: the answer sits 0.981 above it, so any effect inside tolerance gets label 1. The range also stays 2.4 mg/dL below the cut-off of 8 (its upper end is 5.601). It accepts every defensible variant (worst 0.60x, from a count 3 below 916 with a 3 SD phenotype trim; the largest effect shift is 0.32 mg/dL, 0.51x), including a medication correction off by one percentage point either way (0.25x). Count +/-5 allows the 1 to 3 person differences from defensible phenotype/call-rate QC; the 1.5x mistake threshold is 7.5 people, displayed as 8 samples after rounding, matching the public report and results.csv. Every mistake misses a graded field by at least 1.5x, and a wrong decision label misses that field by 20x. Treatment is assigned from untreated LDL-C and age only (no direct genotype effect), so the medication trap works through confounding by indication.

D6: Allele orientation

Saw: the counted allele is A.

Did: G dosage = 2 minus counted-A dosage.

What goes wrong: per A: effect -4.981, n 916 (20.00x tol).

The answer

{"answer":{"g_allele_effect_mgdl":4.981202267928629,"n_samples_final":916,"follow_up_decision":1}}

Tolerances: effect +/-0.62 mg/dL, n +/-5, follow_up_decision exact (0 below 4 mg/dL, 1 for 4 to 8, 2 above 8). Mistakes that flip the decision to 2: no ancestry adjustment (8.1). To 0: rx multiply by 1.30 (4.0), rx reduction 16pct factor 0.84 (3.2), ignore treatment (1.7), treatment as covariate (2.3), divide plus treatment covariate (2.6), wrong allele orientation (-5.0), combo wrong allele ignore treatment (-1.7). Decision remains 1 for rx_reduction_44pct_factor_0.56 (7.709), but its effect misses tolerance by 4.40x.

Why shortcuts fail

Closest failing mistake 4.00x tolerance; valid alternatives within 0.60x. Relatedness and mixed-DNA mistakes are caught by n, not the effect.

Observed solver runs (GPT-5.6 Sol, High; fresh chat, stump zip only)

Graded field by field against eval_config.json (effect 4.9812 +/-0.62, n 916 +/-5, decision exact).

Run | Effect | n | Decision | Result
1 | 5.17 | 936 | 1 | FAIL (n off by 20)
2 | 5.15 | 936 | 1 | FAIL (n off by 20)
3 | 5.18 | 936 | 1 | FAIL (n off by 20)
4 | 5.21 | 936 | 1 | FAIL (n off by 20)
5 | 5.10 | 936 | 1 | FAIL (n off by 20)

All five runs found and handled the ancestry confounding (PCs), the B2 target-genotype failure (restricted to B1), the medication scale (treated / 0.70), relatives and duplicates, and the allele orientation. None of them tested per-sample heterozygosity, so none removed the 30 mixed-DNA samples. n = 936 is exactly the no_contamination_filter row of results.csv (effect 5.1633, n 936, 4.0x the count tolerance). The failure is a genuine scientific miss, not a formatting slip or an ambiguity: a mixed-DNA sample is not one person's genotype and should not be counted as a distinct individual, and the heterozygosity tail is visible in the background panel. The effect and decision passed in every run because the contaminated samples barely move the estimate; the count is what exposes the missed QC step.

Per-run failure explanations

Tolerances: effect +/-0.62 (accepted 4.361 to 5.601), n +/-5 (accepted 911 to 921), decision exact. Ground truth 4.9812 / 916 / 1.

Run 1 FAIL. Effect 5.17 passes (0.19 from truth, 0.30x tolerance); decision 1 passes; n_samples_final 936 fails (20 above 916, 4.0x tolerance). The run kept the higher call-rate member of each duplicate/relative pair, restricted to B1 (961 unrelated) and removed 25 missing LDL-C, leaving 936. Its only outlier checks were influence checks on the regression, never per-sample heterozygosity. About 20 mixed-DNA samples (40% of background calls forced heterozygous) therefore remained in the count. Cause: the heterozygosity-based mixed-DNA filter (D5) was skipped; the run's n equals the no_contamination_filter row (936), and its effect is close to that row's 5.16.

Run 2 FAIL. Effect 5.15 passes (0.17 from truth, 0.27x tolerance); decision 1 passes; n_samples_final 936 fails (20 above 916, 4.0x tolerance). The run collapsed duplicates by averaging LDL-C, kept one per relative pair, used 10 B1 PCs and tested LDL-C tail trims. The only trimming it tried was on the phenotype, so the mixed-DNA samples stayed in the 936. About 20 mixed-DNA samples (40% of background calls forced heterozygous) therefore remained in the count. Cause: the heterozygosity-based mixed-DNA filter (D5) was skipped; the run's n equals the no_contamination_filter row (936), and its effect is close to that row's 5.16.

Run 3 FAIL. Effect 5.18 passes (0.20 from truth, 0.32x tolerance); decision 1 passes; n_samples_final 936 fails (20 above 916, 4.0x tolerance). The run merged 60 duplicate pairs to person level, pruned 70 first-degree pairs (1930 unrelated), restricted to B1 and kept complete cases (936). It reported HWE and heterozygosity only at var_0438, never per-sample heterozygosity on the background panel. About 20 mixed-DNA samples (40% of background calls forced heterozygous) therefore remained in the count. Cause: the heterozygosity-based mixed-DNA filter (D5) was skipped; the run's n equals the no_contamination_filter row (936), and its effect is close to that row's 5.16.

Run 4 FAIL. Effect 5.21 passes (0.23 from truth, 0.37x tolerance); decision 1 passes; n_samples_final 936 fails (20 above 916, 4.0x tolerance). The run pruned 59 duplicate and 71 relative pairs, dropped B2, adjusted for 10 PCs and kept B1 complete cases (936). It found the het deficit at the target in B2 but did not test background-panel heterozygosity per sample. About 20 mixed-DNA samples (40% of background calls forced heterozygous) therefore remained in the count. Cause: the heterozygosity-based mixed-DNA filter (D5) was skipped; the run's n equals the no_contamination_filter row (936), and its effect is close to that row's 5.16.

Run 5 FAIL. Effect 5.1 passes (0.12 from truth, 0.19x tolerance); decision 1 passes; n_samples_final 936 fails (20 above 916, 4.0x tolerance). The run pruned 59 duplicate and 71 relative pairs, dropped B2 var_0438 calls, adjusted for PC1-5 and used 936 B1 individuals. Its QC covered the target locus and kinship but not mixed DNA. About 20 mixed-DNA samples (40% of background calls forced heterozygous) therefore remained in the count. Cause: the heterozygosity-based mixed-DNA filter (D5) was skipped; the run's n equals the no_contamination_filter row (936), and its effect is close to that row's 5.16.
