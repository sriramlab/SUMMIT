# `summit ldscore`

`summit ldscore` computes LD scores from genotypes. The LD score of a SNP is the
sum of its squared correlations with all SNPs, itself included, computed for each
SNP class when an annotation is given. By default SUMMIT computes genome-wide LD
scores, which sum over every SNP in the genome, with a randomized estimator.
Windowed LD scores sum over SNPs within a set distance. Compute the LD scores in
the GWAS sample itself, or in a reference panel of the same ancestry and SNP set
([below](#covariates-and-snp-variance-weights)).
[`summit fit`](Heritability-and-genetic-correlation.md) reads them.

| Keyword | Makes | Status |
|---|---|---|
| (none) | LD scores, genome-wide or windowed, one column per SNP class | validated |
| `relatives` | LD scores with the related pairs' share of each score ([below](#related-individuals-in-the-ld-sample)); `--step longrange` and `--step traces` make terms for standard errors ([below](#long-range-ld-and-jackknife-standard-errors)) | validated |
| `gxe` | the LD scores of a G×E model for one context column, or one set per column of the context table ([G×E models](GxE-models.md)) | validated |
| `binary` | the genotype terms that PCGC needs for a pair of traits, binary or quantitative ([Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md)) | experimental |
| `ancestry` | local-ancestry markers and their merge with the SNPs, with `--step markers` and `--step merge` ([Local ancestry](Local-ancestry.md)) | experimental |
| `admixed` | LD scores of an admixed GWAS sample, built from reference panels of its source populations and aggregate statistics of the cohort ([Admixed samples](Admixed-cohorts-without-in-sample-LD.md)) | experimental |

The three experimental keywords have been checked in simulations only.

## Genome-wide LD scores

```bash
summit ldscore --geno reference --covar covariates.tsv --out ld/reference \
  --nvecs 1000 --block-size 1000 --threads 8
```

`--geno` takes the prefix of PLINK 1 files (`reference.bed`, `.bim`, `.fam`) or a
`.pgen` path ([Input files](Input-files.md#genotypes)). `--nvecs` sets the number
of random vectors (default 1,000). More vectors reduce Monte Carlo error and
increase computation. `--seed` sets the random seed. Without it, SUMMIT draws a
seed and writes it to the log, and repeated runs give slightly different LD
scores. The random vectors also depend on the block size, `--block-size` (default
1,000 SNPs). To reproduce a run, give the logged seed and the same block size.

For LD scores by SNP class, add an annotation with one column per class
([Input files](Input-files.md#ld-scores-and-annotations)).

```bash
summit ldscore --geno reference --annot annotations.tsv --covar covariates.tsv \
  --seed 1 --out ld/partitioned --threads 8
```

Annotation values must be non-negative, because the genome-wide estimator weights
each SNP by the square root of its annotation value.

The outputs are `OUT.gw.ldscore.gz`, `OUT.gw.M` with the annotation masses (SNP
counts per annotation), `OUT.gw.log`, `OUT.gw.mc.tsv` with the random-vector error
by annotation, and the run record `OUT.run.json` ([Reports](Reports.md#run-records)).
`summit fit --ldscores OUT` finds `OUT.gw.ldscore.gz` from the prefix.

Keep every SNP of the genotype file. One that does not vary among the people of the
LD sample has no correlation with any other SNP. It keeps its row, counts in no LD
score and takes no part in a fit. Its own LD score is written as `nan`, or its `V` is
0 when the file has that column.

SUMMIT 1.1.0 and earlier counted such SNPs when LD scores were computed without
covariates or with `--snp-var-weights-off`, and the heritability fitted with those
files is too high. Compute the LD scores again if the genotype file has SNPs that do
not vary among the people of the LD sample. Files without such SNPs are not affected.

## Covariates and SNP-variance weights

With `--covar`, genome-wide LD scores are computed from genotypes adjusted for the
covariates, and the output gains a `V` column after `BP`. V is one minus the
adjusted R² of the SNP on the covariates, the share of its variance that the
covariates leave. It is close to 1 for a SNP that the covariates explain no better
than chance and 0 for a monomorphic SNP. Each LD score weights its partner SNPs by
their V. The file then begins

```text
CHR SNP BP V L2_0
1 sim_variant_000001 10583 0.991204 41.802113
```

With these weights, `summit fit` fits the variance-component model whose genetic
relationship matrix (GRM) is built from the standardized genotypes, with the
covariates as fixed effects. GCTA and RHE-mc fit the same model. Ordinary LD
scores rescale each SNP to unit variance after adjustment. This gives more weight
to SNPs that the covariates partly explain, and in admixed cohorts h² is then too
low. In simulations on UK Biobank genotypes of admixed African-European ancestry
with 10 principal components (PCs) as covariates, an h² of 0.5 was estimated at
about 0.48 without the weights.

For LD scores from the GWAS sample, use the GWAS covariates. In admixed cohorts,
compute the LD scores in the GWAS sample itself when its genotypes are available.
Otherwise they can be built from source panels and the summary statistics
([Admixed samples](Admixed-cohorts-without-in-sample-LD.md)). A reference panel
lacks the covariates of the GWAS sample. Compute PCs in the panel and give them with
`--covar`. Covariates such as age and sex explain almost none of the genotype
variance and can be left out. Absolute h² then depends on how closely the panel matches the GWAS
sample, whereas annotation enrichment depends on it much less
([Jeong et al., bioRxiv (2026)](https://doi.org/10.64898/2026.10.20.760508)).

Because V uses the adjusted R², it does not depend on the size of the LD-score
sample. LD scores from a random subset of the GWAS sample can therefore be used as
with ordinary LD scores. `--rand-samp` takes the subset as a fraction in (0, 1] or
as a count above 100. `--snp-var-weights-off` writes ordinary LD scores without V.
Windowed LD scores have no V column.

## Related individuals in the LD sample

LD scores computed in the people of a GWAS include the products of related pairs. With
`--pairs`, the table given to `summit sumstats --pairs` or `auto`, `summit ldscore` adds one `LD_REL_<column>` column per
LD-score column, after the LD scores. Each holds the related pairs' share of that LD
score, computed with the same people, covariates, annotation and V weights. `summit fit`
subtracts it for summary statistics that leave the related pairs out, and uses the LD
scores unchanged otherwise. LD scores from unrelated people need no `--pairs`
([Related individuals](Related-individuals.md#ld-scores)).

`summit ldscore relatives` is the form for summary statistics from other programs, whose related pairs are chosen with the
options of `summit sumstats relatives`. `--kinship-col` and `--kinship-min` select the listed pairs by a kinship column. By default
the listed pairs are joined into families, and every pair within a family counts as related. `--no-closure` uses only the listed
pairs. Both commands need the same pairs and options.

## Long-range LD and jackknife standard errors

In admixed and other structured samples, long-range LD links different jackknife
blocks, and jackknife standard errors are then too small. `--step longrange`
writes the share of the LD-score mass that comes from SNP pairs in different
blocks. `summit fit --long-range-se` takes its `--out` prefix and adds the
covariance between blocks to the standard errors of h² and rg.

```bash
summit ldscore --geno study --covar covariates.tsv --out ld/all
summit ldscore relatives --step longrange --geno study --covar covariates.tsv --out ld/all_longrange
summit fit --sumstats gwas/study.sumstats:height --ldscores ld/all \
  --long-range-se ld/all_longrange --out fit/height
```

The step uses the keyword `relatives` but needs no pairs file when the sample has
no relatives. Run it on the GWAS people with the GWAS covariates. It writes
`OUT.longrange.json`. `--step traces` writes, for every pair of jackknife blocks,
the traces of products of the blocks' parts of the genetic relationship matrix.
`summit fit --jk-traces` uses them to compute the exact jackknife standard error of
h². The traces are large and serve to verify the correction
([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)).
Both steps read PLINK 1 files only.

## Windowed LD scores

```bash
summit ldscore --geno reference --ld-wind-kb 1000 --out ld/reference.1mb --threads 8
```

`--ld-wind-kb` sets the distance limit in kilobases. Windowed estimation is
deterministic and does not use `--nvecs`. Annotation and covariate options work as
above. The outputs are `OUT.win.ldscore.gz`, `OUT.win.M`, `OUT.win.M_5_50` and
`OUT.win.log`. Give `summit fit` the full file name, such as
`--ldscores ld/reference.1mb.win.ldscore.gz`.

## Dosage input

Give an explicit `.pgen` path to `--geno`. SUMMIT reads stored REF dosages,
mean-imputes missing values and estimates LD in that dosage matrix. Hard calls and
imputed dosages can therefore yield different LD scores.

Genome-wide LD scores from PGEN use dense computation, mean imputation and
variances with N − 1 in the denominator. With covariates, a PGEN run reads the
dosages once more at the start to compute V. PGEN input does not support the
Mailman algorithm, imputation from Hardy-Weinberg frequencies, `--correct-skew`
or `--write-kmoments`
([Commands and options](Commands-and-options.md#ld-score-computation)). Windowed
PGEN runs use `--win-panel-cols` and `--win-cache-mb` to limit the genotype columns
decoded at a time and the cache.

## Choosing resources

`--threads` sets the number of CPU threads. `--block-size` sets the number of
variants per block, and smaller blocks reduce temporary memory. A different block
size gives other random vectors and therefore LD scores that differ within their
Monte Carlo error ([below](#monte-carlo-error)). `--memory-gib` sets
the memory budget in GiB for the genome-wide computation or the windowed LD. Give
an explicit budget on a cluster when the process cannot detect its scheduler
allocation.

## Monte Carlo error

`OUT.gw.mc.tsv` reports the root-mean-square (RMS) per-SNP Monte Carlo standard
error and its size relative to the RMS LD score. This measures random-vector error
conditional on the panel and excludes uncertainty from sampling the panel.

For per-SNP variances and approximate 95% intervals, add `--write-ld-mc-var`. This
needs at least two vectors and additional storage. The intervals are pointwise and
may extend below zero. [Methods](Methods.md#ld-score-monte-carlo-variance) gives the
variance formula.
