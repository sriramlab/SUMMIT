# Benchmarks

Runtime depends on panel size, annotations, context dimension, storage and CPU
configuration. This page gives measured runtimes with the commands that produced
them, and the accuracy of SUMMIT in simulations. For estimated genetic variance in
UK Biobank, see [Real-data results](Real-data-results.md).

## GWAS summary statistics

The benchmark data were synthetic, with 50,000 people, 20,000 variants on one
chromosome, ten covariates and six binary traits with 1% to 50% cases. About a
fifth of the variants had missing calls. Each program ran on four threads pinned
to four cores of an AMD EPYC 7501 server.

```bash
summit sumstats binary --geno data/syn --pheno data/bin.pheno --covar data/syn.covar \
  --threads 4 --out out/syn
regenie --step 2 --bed data/syn --phenoFile data/bin.pheno --covarFile data/syn.covar \
  --bt --ignore-pred --minMAC 1 --bsize 1000 --threads 4 --spa --out out/rg_spa
plink2 --bfile data/syn --pheno data/bin.pheno --covar data/syn.covar \
  --glm hide-covar --threads 4 --memory 8000 --out out/plink2
```

`summit sumstats binary` took about 12 s. This time includes the linear estimates of
every trait, the logistic score tests, the saddlepoint P values and the Firth fits.
regenie step 2 (version 4.1.2) with saddlepoint P values took 41 s, and plink2
`--glm`, which fits a logistic regression for every variant and trait, took 684 s.
regenie ran without step-1 predictions (`--ignore-pred`), which matches SUMMIT's test
for a sample of unrelated people. The linear estimates of `summit sumstats` equal
those of plink2 `--glm`. [`summit sumstats`](Summary-statistics.md#binary-traits)
describes the comparisons with other programs for binary traits.

## PGS synthetic benchmark

The PGS benchmark generates a BED file of 2,048 people and 4,096 variants. It
defines two traits, each analyzed in its own subset of the people, ten candidate
prior models per trait and five context columns, and runs on one CPU thread. It
times the product of the genotype covariance with one vector per trait and model,
the core operation of the PGS fit. Each process reads the genotypes once (setup),
runs one product to warm up, and then three timed products.

| Genotype storage | Setup, seconds | Median product, seconds | Process peak RSS, MiB |
|---|---:|---:|---:|
| `stream` | 0.1738 | 0.3730 | 222.4 |
| `compact` | 0.1780 | 0.3296 | 224.1 |
| `standardized` | 0.1708 | 0.1788 | 261.1 |

The storage modes are those of `summit pgs --genotype-storage` ([Polygenic
scores](Polygenic-scores.md)). These Linux measurements used the BLIS BLAS library
with POSIX threads, SNP blocks of 256, and 64 vectors per block product. Peak RSS
includes generating the synthetic BED file. Full-cohort fitting time and memory
require measurements on the intended sample, variant panel and candidate models.

Run each mode in a fresh process, from the root of a clone of the
[SUMMIT repository](https://github.com/sriramlab/SUMMIT).

```bash
python scripts/prediction/checkout.py benchmark --mode stream --rhs-columns 64 --threads 1
python scripts/prediction/checkout.py benchmark --mode compact --rhs-columns 64 --threads 1
python scripts/prediction/checkout.py benchmark --mode standardized --rhs-columns 64 --threads 1
```

`compact` and `standardized` read the genotypes once during setup, and `stream`
reads them for every product. Repeated products gave identical results.

## Batch h² timing

[Batch analyses](Batch-analyses.md#many-heritability-estimates) describes fits of many
traits in one run. The table gives the time to estimate h² of four protein GWAS from the
UK Biobank Pharma Proteomics Project, with 7,774,235 imputed SNPs, 59 annotation columns
of the baseline-LD model, the chromosome jackknife and four threads. The run time of
a fit from summary statistics does not depend on the GWAS sample size.

| Mode | Options | Total wall time, seconds | Per-trait part, seconds | Peak RSS, GB |
|---|---|---:|---:|---:|
| Regular | `summit fit --sumstats DIR --njack chr` | 689.8 | about 220 | 31.92 |
| Fast, text input | `--h2-batch-fast` | 724.8 | 254.5 | 32.03 |
| Fast, cached input | `--h2-batch-fast --h2-cache-dir CACHE`, cache built earlier | 532.4 | 6.43 | 31.93 |

The 480 stored estimates of h² and its components differed between modes by at most `2.7e-12`. Most of the time
of each run was spent on reading the LD scores and annotations and computing the terms that all traits share.
The per-trait part is the time after that.

## Accuracy in simulations

The SUMMIT preprint
([Jeong et al., bioRxiv (2026)](https://doi.org/10.64898/2026.10.20.760508))
compared heritability and genetic correlation estimates with cov-LDSC and
SumHer-LDAK in simulations from UK Biobank genotypes of participants of European,
South Asian and admixed African-European ancestry.

![Missing genome-wide LD with windowed LD scores, and mean squared error of heritability estimates relative to SUMMIT, across three ancestries.](assets/summit-preprint-h2-simulations.png)

Panel A shows how much of the genome-wide LD windowed LD scores miss, with
and without adjustment for principal components. Panels B and C show the mean
squared error of heritability estimates relative to SUMMIT for single-component
and MAF-LD architectures, and panel D the distribution of absolute relative bias
across simulation settings.

![False-positive rate and error of genetic correlation estimates in simulations across three ancestries.](assets/summit-preprint-rg-simulations.png)

Panel A shows the false-positive rate of genetic correlation tests under the
null, panels B and C the error of genome-wide rg estimates with partitioned
models. Panel D plots, for each replicate, the estimated genetic covariance
against the square root of the product of the two estimated h². The dashed line
marks the true rg of 0.3.

## LD-score runtime

![Runtime of genome-wide LD-score estimation by sample size, number of variants and number of annotation bins.](assets/summit-preprint-ldscore-runtime.png)

Genome-wide LD-score estimation time grows linearly with the number of samples,
variants and annotation bins. The times are those of the preprint.

The preprint figures on this page are Figures 1 and 3 and Supplementary Figure
S23 of [Jeong et al., bioRxiv (2026)](https://doi.org/10.64898/2026.10.20.760508),
reproduced under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/),
resized but otherwise unmodified. SUMMIT's estimates in them used LD scores without the
`V` column of SNP-variance weights. With this column, h² is slightly higher in admixed
cohorts ([Real-data results](Real-data-results.md#across-ancestries)).

## Measuring a new workload

Measure complete wall time through result writing and reload, peak RSS, and the
number of passes over the genotypes. Compare estimates at the same solver
tolerance or random-vector count. For PGS, include held-out scoring. For
randomized LD scores, try more than one seed and vector count before choosing
analysis settings.
