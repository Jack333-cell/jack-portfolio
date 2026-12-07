"""Reference analysis: per-G-copy effect on untreated LDL-C (mg/dL) + final sample count.
run(**opts) is reused by robustness_checks/check.py. Running this file writes results.json."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

import os
DATA = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "release" / "ldl_locus_allele_effect_admixed_cohort" / "data_files"))
TARGET = re.search(r"variant of interest is (\S+?)\.", (DATA / "cohort_notes.txt").read_text()).group(1)

def _std(B):
    f = np.nanmean(B, 0) / 2
    ok = (f > 0.02) & (f < 0.98)
    return np.nan_to_num((B[:, ok] - 2 * f[ok]) / np.sqrt(2 * f[ok] * (1 - f[ok])))

def _drop_pairs(keep, K_ids, K, thr, miss, rng=None, tie_later=False):
    ii, jj = np.where(np.triu(K > thr, 1))
    for a, b in zip(ii, jj):
        a, b = K_ids[a], K_ids[b]
        if keep[a] and keep[b]:
            drop_b = (rng.random() < 0.5) if rng is not None else ((miss[b] > miss[a]) if tie_later else (miss[b] >= miss[a]))
            keep[b if drop_b else a] = False

def run(contam_z=6.0, dup_thr=0.9, rel_thr=0.25, batch_policy="drop_b2", treat="divide", rx_factor=0.70,
        allele="G", n_pcs=4, contam_abs=None, prefer_pheno=False, contam_sd=None, max_miss=None, ytrim_sd=None, covars=True, do_contam=True, do_dup=True, do_rel=True, rel_mode="resid", diag=False, sib_seed=None, resid_pcs=5, tie_later=False):
    g = pd.read_csv(DATA / "genotype_calls.tsv.gz", sep="\t", na_values="NA").set_index("sample_id")
    s = pd.read_csv(DATA / "samples.tsv", sep="\t").set_index("sample_id").loc[g.index]
    p = pd.read_csv(DATA / "phenotypes.tsv", sep="\t", na_values="NA").set_index("sample_id").loc[g.index]
    vi = pd.read_csv(DATA / "variant_info.tsv", sep="\t").set_index("variant_id")
    B = g.drop(columns=[TARGET]).to_numpy(float)
    miss = np.isnan(B).mean(1)
    if prefer_pheno: miss = miss + 10.0 * (p["ldl_c_mgdl"].isna() | g[TARGET].isna()).to_numpy()   # keep the member with complete phenotype/target first
    keep = np.ones(len(g), bool)
    # 1. contaminated (mixed-DNA) samples: excess heterozygosity, robust z-score
    if do_contam:
        het = np.nanmean(B == 1, 1); med = np.median(het)
        keep &= (het > contam_abs) == False if contam_abs is not None else (het - med) / (1.4826 * np.median(np.abs(het - med))) < contam_z
    if contam_sd is not None:   # non-robust (mean/SD) heterozygosity z-score
        het = np.nanmean(B == 1, 1); keep &= (het - het.mean()) / het.std() < contam_sd
    if max_miss is not None: keep &= miss <= max_miss   # per-sample call-rate filter
    # 2. duplicate enrolments: raw GRM ~ 1
    if do_dup:
        ids = np.where(keep)[0]; X = _std(B[ids]); _drop_pairs(keep, ids, X @ X.T / X.shape[1], dup_thr, miss, None, tie_later)
    # 3. ancestry PCs on clean, de-duplicated samples
    pca_ids = np.where(keep)[0]; X = _std(B[pca_ids]); X = X - X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False); PC = U * S
    # 4. first-degree relatives: GRM after removing top-5 ancestry PCs
    if do_rel:
        if rel_mode == "raw": K = X @ X.T / X.shape[1]          # raw GRM, no PC residualisation
        else:
            P = U[:, :resid_pcs]; R = X - P @ (P.T @ X); K = R @ R.T / R.shape[1]; K /= np.mean(np.diag(K))
        _drop_pairs(keep, pca_ids, K, rel_thr, miss, np.random.default_rng(sib_seed) if sib_seed is not None else None, tie_later)
    dg = {}
    if diag:
        bb = (s["genotyping_batch"] == "B2").to_numpy(); tt = g[TARGET].to_numpy(float); kk = keep & ~np.isnan(tt)
        from scipy import stats
        pos = {k: i for i, k in enumerate(pca_ids)}; m_ = [i for i in np.where(kk)[0] if i in pos]
        pc1 = np.array([PC[pos[i], 0] for i in m_]); b_ = bb[m_]
        dg = {"het_B1": float((tt[kk & ~bb] == 1).mean()), "het_B2": float((tt[kk & bb] == 1).mean()),
              "n_B1": int((kk & ~bb).sum()), "n_B2": int((kk & bb).sum()),
              "pc1_mean_B1": float(pc1[~b_].mean()), "pc1_mean_B2": float(pc1[b_].mean()), "pc1_sd": float(pc1.std()),
              "pc1_p": float(stats.ttest_ind(pc1[~b_], pc1[b_]).pvalue)}
    # 5. target-SNP genotyping artefact: compare heterozygote fraction between batches
    b2 = (s["genotyping_batch"] == "B2").to_numpy()
    t = g[TARGET].to_numpy(float)
    if batch_policy == "drop_b2": keep &= ~b2
    elif batch_policy == "b2_only": keep &= b2
    # 6. phenotype: untreated-scale LDL-C
    y = p["ldl_c_mgdl"].to_numpy(float); rx = p["lipid_lowering_rx"].to_numpy(float)
    keep &= ~np.isnan(y) & ~np.isnan(t)
    if ytrim_sd is not None and treat in ("divide", "divide_cov"):   # phenotype outlier trimming on the untreated scale
        yy = np.where(rx == 1, y / rx_factor, y); mu, sd = np.nanmean(yy[keep]), np.nanstd(yy[keep]); keep &= np.abs(yy - mu) <= ytrim_sd * sd
    if treat in ("divide", "divide_cov"): y = np.where(rx == 1, y / rx_factor, y)
    elif treat == "multiply": y = np.where(rx == 1, y * rx_factor, y)
    elif treat == "exclude": keep &= rx == 0
    # 7. dosage of the G allele (counted allele is A)
    counted = vi.loc[TARGET, "counted_allele"]; assert counted == "A"
    dose = (2 - t) if allele == "G" else t
    # 8. association model
    pcdf = pd.DataFrame(PC[:, :n_pcs], index=g.index[pca_ids]).reindex(g.index)
    cols = [dose]
    if n_pcs: cols += [pcdf.to_numpy()[:, k] for k in range(n_pcs)]
    if covars: cols += [p["age_years"].to_numpy(float), (p["sex"] == "M").to_numpy(float)]
    if treat in ("covariate", "divide_cov"): cols.append(rx)
    if batch_policy == "batch_cov": cols.append(b2.astype(float))
    A = np.column_stack([np.ones(len(g))] + cols)
    m = keep & ~np.isnan(A).any(1)
    beta, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
    res = y[m] - A[m] @ beta; se = np.sqrt(res @ res / (m.sum() - A.shape[1]) * np.linalg.inv(A[m].T @ A[m])[1, 1])
    return {"beta": float(beta[1]), "se": float(se), "n": int(m.sum()), **({"diag": dg} if diag else {})}

