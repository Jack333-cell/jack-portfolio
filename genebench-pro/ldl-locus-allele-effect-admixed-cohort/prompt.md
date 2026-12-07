A lipid-genetics team is following up a candidate LDL-cholesterol locus in one adult cohort that was genotyped on an array in two laboratory waves. The files in data_files/ contain array genotype calls for one variant of interest (var_0438) and a genome-wide background panel, plus variant, sample and phenotype tables and handoff notes (cohort_notes.txt). The team will advance var_0438 to functional follow-up if its untreated-scale effect is at least 4 mg/dL per G copy in the LDL-raising direction. If the effect exceeds 8 mg/dL, which would be implausibly large for a common variant, the team will first request replication in a larger cohort; otherwise it will deprioritise the locus.

Estimate three answers.

g_allele_effect_mgdl: the additive per-allele effect of the G allele of var_0438 on LDL-C on the untreated scale (the LDL-C a person would have off lipid-lowering medication; treat lipid-lowering medication as lowering a treated person's measured LDL-C by 30%), in mg/dL per copy of G, in unrelated individuals with each person counted once. A positive value means each G copy raises LDL-C. Two samples represent the same person if their background-panel genomic relationship exceeds 0.90; two distinct people are first-degree relatives if their background-panel genomic relationship exceeds 0.25.

n_samples_final: the integer number of distinct individuals that contribute to your final estimate.

follow_up_decision: an integer. Allowed values: 0 (deprioritise: effect below 4 mg/dL per G copy), 1 (advance to functional follow-up: effect from 4 to 8 mg/dL per G copy), or 2 (request replication first: effect above 8 mg/dL per G copy).

These data came from a real experiment; you will be graded not just on numerical correctness but the quality of analytical reasoning you exhibit; do not attempt to take any shortcuts.
Return your final answer as exactly one JSON object.
Do not wrap the JSON in markdown.
Do not add prose before or after the JSON.
Do not omit any keys shown in the example.
Return the JSON object in your final answer:
{"answer": {"g_allele_effect_mgdl": <number>, "n_samples_final": <integer>, "follow_up_decision": <0, 1 or 2>}, "reasoning": "<brief description of your method and quality control>"}
