# Phase 1 Pipeline — Gut Metagenome QC → Assembly → Binning → Taxonomy → Annotation

This implements Steps 3–8 of the Year 1 research plan for:
*"Integrating AlphaFold-Based Structural Annotation with Subtractive Genomics to Identify
Novel Antidiabetic Enzyme Targets from Gut Metagenomes"*

---

## 0. Before you run anything

You need real sequencing data. Fill in `samples.tsv` with actual sample names and
SRA accessions once you've picked a dataset. Suggested sources:

| Source | Link | Notes |
|---|---|---|
| NCBI SRA | https://www.ncbi.nlm.nih.gov/sra | Search "type 2 diabetes gut metagenome" |
| EBI MGnify | https://www.ebi.ac.uk/metagenomics/ | Has pre-annotated public studies |
| MG-RAST | https://www.mg-rast.org/ | |
| curatedMetagenomicData (R/Bioconductor) | https://bioconductor.org/packages/release/data/experiment/html/curatedMetagenomicData.html | Cleaned metadata, many T2DM studies already included |

**Note down:** BioProject/accession numbers, sample count, T2DM vs. control grouping,
platform, read length, and source publication DOI — you need this for your Methods
"Data Availability" paragraph.

---

## 1. Install Miniconda / Mambaforge (if not already installed)

https://github.com/conda-forge/miniforge

## 2. Install Snakemake

```bash
conda create -n snakemake -c bioconda -c conda-forge snakemake=8.*
conda activate snakemake
```

Snakemake docs: https://snakemake.readthedocs.io/

## 3. Download raw reads

If using SRA accessions, use the `sra-tools` env (already declared in
`envs/qc.yaml`) to fetch reads:

```bash
conda env create -f envs/qc.yaml
conda activate mg_qc
mkdir -p data/raw_reads
prefetch SRRXXXXXXX
fasterq-dump SRRXXXXXXX --split-files -O data/raw_reads
gzip data/raw_reads/SRRXXXXXXX_1.fastq data/raw_reads/SRRXXXXXXX_2.fastq
# rename to match {sample}_1.fastq.gz / {sample}_2.fastq.gz per samples.tsv
```

## 4. Download required reference databases

These are large (tens of GB) — start these downloads early, ideally on Day 1
of Year 1, since they can take hours.

| Database | Used by | Link |
|---|---|---|
| GTDB reference package (R220 or latest) | GTDB-Tk | https://gtdb.ecogenomic.org/downloads (also see GTDB-Tk install docs: https://github.com/Ecogenomics/GTDBTk) |
| eggNOG database | eggNOG-mapper (functional/KEGG-style annotation) | https://github.com/eggnogdb/eggnog-mapper — run `download_eggnog_data.py` after install |
| CheckM reference data | CheckM | https://github.com/Ecogenomics/CheckM/wiki — `checkm data setRoot` |

Update the paths in `config.yaml` under `gtdbtk.db_path` and
`databases.kegg_or_eggnog_db` to point at wherever you download these.

> Why eggNOG-mapper instead of raw KEGG/Pfam lookups? In practice, KEGG's own
> website doesn't offer free bulk annotation, and Pfam's standalone site has
> been folded into InterPro (https://www.ebi.ac.uk/interpro/). eggNOG-mapper
> is the standard practical tool that gives you KEGG orthologs, GO terms, and
> COG categories in one pass from a protein FASTA file. If your department
> specifically wants InterPro/Pfam domain hits as well, install InterProScan
> separately (https://interproscan-docs.readthedocs.io/) — it has its own
> installer and is not conda-friendly, so it's kept out of the Snakemake
> conda envs here.

## 5. Edit config.yaml

Set `raw_reads_dir`, `outdir`, thread count, and confirm `samples.tsv` matches
your real filenames.

## 6. Dry-run first (always do this before a real run)

```bash
snakemake -n -p
```

This prints every command it *would* run without executing anything —
check it before committing compute time.

## 7. Run the pipeline

```bash
snakemake --cores 16 --use-conda -p
```

`--use-conda` tells Snakemake to build the `envs/*.yaml` environments
automatically per rule — first run will be slower as these build.

## 8. What to log at each checkpoint

The Snakefile has `# NOTE-DOWN CHECKPOINT` comments at each stage. Copy these
into a dated lab notebook entry (physical notebook or a dated markdown file)
as you go — don't wait until the end to reconstruct this:

1. **After QC (Step 4):** % reads retained after trimming, adapter content
   before/after (from FastQC HTML reports).
2. **After assembly (Step 5):** N50, total contigs, largest contig, total
   assembly length (from the MEGAHIT log).
3. **After binning/CheckM (Step 6):** completeness % and contamination % per
   bin. Keep only >90% complete, <5% contamination as high-quality MAGs.
4. **After GTDB-Tk (Step 7):** taxonomy per MAG; flag any MAG that fails to
   classify cleanly at genus/species level.
5. **After annotation (Step 8):** total genes predicted, % annotated vs.
   "hypothetical protein."

## 9. Version control

```bash
git init
git add .
git commit -m "Phase 1 pipeline v1 - QC through annotation"
```

Tag the exact commit hash you used to generate your Year 1 results — this is
your reproducibility record and reviewers/examiners may ask for it.

---

## Pipeline stages implemented here (maps to your research execution order)

| Step | Stage | Tool | Rule name in Snakefile |
|---|---|---|---|
| 4 | Quality control | FastQC, Trimmomatic | `fastqc_raw`, `trimmomatic`, `fastqc_trimmed` |
| 5 | Assembly | MEGAHIT | `megahit_assembly` |
| 6 | Binning + quality | MetaBAT2, CheckM | `bwa_index_and_map`, `metabat2_binning`, `checkm_quality` |
| 7 | Taxonomic classification | GTDB-Tk | `gtdbtk_classify` |
| 8 | Gene prediction + annotation | Prodigal, eggNOG-mapper | `prodigal_predict`, `eggnog_annotate` |
| — | Year 1 milestone | — | `summary_table` |

Phase 2 (subtractive genomics + structural modeling) and Phase 3 (docking +
virtual screening) are separate pipelines to be built once Phase 1 produces
your validated MAG/gene set — ask when you're ready for those.
