# `summit sumstats`

`summit sumstats` computes GWAS summary statistics of many traits in one pass over PLINK 1 genotype files
(`.bed`, `.bim`, `.fam`) or PLINK 2 files (`.pgen`, `.pvar`, `.psam`). It reads the genotypes as hard calls,
with each dosage rounded to the nearest genotype. For each trait it uses the people with a value for that trait
and for every covariate, and leaves out a covariate that is constant among them. The linear-regression estimates
equal those of plink2 `--glm`, with missing genotype calls left out variant by variant. The output is a
directory of aggregate statistics that [`summit fit`](Heritability-and-genetic-correlation.md) reads directly.
It also contains the overlapping covariance of every pair of traits, which is required for estimating genetic
correlation. On a synthetic benchmark it ran faster than plink2 and regenie
([Benchmarks](Benchmarks.md#gwas-summary-statistics)).

| Keyword | Output | Status |
|---|---|---|
| (none) | linear-regression statistics of every trait | validated |
| `binary` | in addition, logistic score tests of 0/1 traits ([below](#binary-traits)) | experimental |
| `gxe` | additive and interaction statistics for one context per model, a column of the context table such as age or a treatment, with the terms that `summit fit gxe` needs ([G×E models](GxE-models.md)) | validated |
| `quantile` | GWAS of 11 phenotypes derived from the ranks of one trait ([Quantile genetics](Quantile-genetics.md)) | validated |
| `longitudinal` | GWAS of the level of a trait and of its change within people, from a table of repeated readings ([Longitudinal traits](Longitudinal-traits.md)) | experimental |
| `survival` | the Cox score test of event times with censoring and late entry, and the statistics from which `summit fit survival` estimates their heritability ([Event times](Event-times.md)) | experimental |
| `genes` | tests of rare variants gene by gene, also after `binary` ([Rare variants](Rare-variants.md)) | experimental |
| `relatives` | the related pairs' part of the statistics of a GWAS made with another program ([Related individuals](Related-individuals.md#summary-statistics-from-other-programs)) | validated |
| `mixed` | statistics of BOLT-LMM, REGENIE and similar programs, scaled for `summit fit` ([Input files](Input-files.md#statistics-of-mixed-model-programs)) | experimental |
| `factor` | statistics of factors that several traits share, or of one trait given others, from the statistics of the traits ([Factor models](Factor-models.md)) | experimental |
| `ancestry` | effects estimated separately for the alleles inherited from each source population of an admixed sample ([Local ancestry](Local-ancestry.md)) | experimental |

`summit sumstats ancestry` reads phased PGEN files with local-ancestry calls, and `gxe` and `relatives` read
PLINK 1 files only ([Input files](Input-files.md#genotypes)). The keywords `ancestry`, `longitudinal` and
`survival` have been evaluated in simulations only, and `factor` in simulations and with published summary
statistics.

## Options

| Option | Meaning |
|---|---|
| `--geno PREFIX` | genotypes: PLINK 1 (`PREFIX.bed`, `.bim`, `.fam`) or PLINK 2 (`PREFIX.pgen`, `.pvar`, `.psam`); give the file name with its extension when both share the prefix. `@` stands for the chromosome number when each chromosome has its own files |
| `--pheno FILE` | phenotype table, `FID IID` (or `IID`) then one column per trait |
| `--trait NAME` | traits to analyze; repeat the option or separate names with commas (default every column) |
| `--covar FILE` | covariate table, `FID IID` (or `IID`) then one column per covariate |
| `--covariates NAME` | covariate columns to use (default every column) |
| `--categorical NAME` | covariate columns holding categories, coded as indicator columns |
| `--keep FILE` | people to analyze, `FID IID` or `IID` per line, with an optional header line |
| `--text` | also write one compressed table per trait |
| `--out PREFIX` | output prefix; the statistics go to `PREFIX.sumstats/` |
| `--threads`, `--memory-gib` | threads and memory budget (default every CPU the process may use and 90% of the available memory) |
| `--device NAME` | where the genotype products run, `cpu` (default), `cuda`, `cuda:0,1` or `auto` ([GPUs](Installation.md#gpus)) |
| `--loco PREFIX` | the predictors of `summit pgs loco`; each variant is also tested on the traits after subtraction of their prediction from the other chromosomes, which increases power, and the results are written to `OUT.loco.sumstats/` ([Whole-genome predictors](Whole-genome-predictors.md)) |
| `--pairs FILE`, `--pairs auto` | related pairs in the sample, listed in a table or found from the genotypes; the standard errors and P values account for them, and `summit fit` leaves them out ([Related individuals](Related-individuals.md)) |
| `--part K/N`, `--merge` | split the variants into N parts run separately, then join them ([below](#splitting-a-run-into-parts)) |

In the phenotype and covariate tables, `NA`, `N/A`, `na`, `nan`, `NaN`, `-9` and
empty fields are missing (`--missing-values` changes the list, and
[Input files](Input-files.md#covariates-contexts-and-phenotypes) describes the tables). `--help-all` lists
further settings, such as `--vif`, the largest variance inflation of a variant by
the covariates (default 50) before the variant is skipped.

## Examples

```bash
summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --out gwas/traits
summit sumstats binary --geno data/chr1-22 --pheno diseases.tsv --covar covar.tsv \
  --text --out gwas/diseases
summit report gwas/diseases.sumstats
```

`--dry-run` reads only the headers and line counts of the inputs, and prints the
traits, the block size, the threads and the memory the run would use.
[`summit report`](Reports.md) describes a finished output.

## Missing calls and covariates

The linear model leaves out the people without a genotype call at each variant.
When those people make up a whole category of a covariate, such as one genotyping
batch, the indicator of that category no longer varies. SUMMIT then leaves it out
for that variant, and the standard error counts the covariates that remain.

## Splitting a run into parts

On a cluster, a large GWAS can run as N separate jobs. `--part K/N` computes the K-th of N ranges of the
variants, in `.bim` order, and writes `PREFIX.part-K-of-N.sumstats` (K padded with zeros, as in
`gwas.part-03-of-10.sumstats`). When every part has finished, `summit sumstats --merge --out PREFIX` verifies
that all N parts exist and were computed from the same inputs and options, and joins them into
`PREFIX.sumstats`.

```bash
summit sumstats binary --geno data/chr1-22 --pheno diseases.tsv --covar covar.tsv \
  --part $SLURM_ARRAY_TASK_ID/10 --out gwas/diseases          # array indices 1 to 10
summit report gwas/diseases                                     # which parts are done, failed or missing
summit sumstats --merge --out gwas/diseases
```

The joined output is identical, to the last bit, to that of one run over every variant, provided the parts use
the same block size, number of threads and device. Each part also fits the null models of the binary traits,
which takes little time next to the variants. With related people, compute the table of pairs first ([`summit
relatives find`](Related-individuals.md)) and give it to every part, since `--pairs auto` would repeat the
search in each. `--merge` accepts no data options. It stops and reports the reason when a part is missing,
failed or was computed from other inputs.

## Running on GPUs

```bash
summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --device cuda --out gwas/traits
```

With `--device cuda` the products of the genotypes with traits and covariates run on the GPUs of the job, and
each block of variants is computed by one of them ([GPUs](Installation.md#gpus)). The statistics are those of
the CPU up to rounding. With the keyword `binary`, the saddlepoint P values of common variants also run on the
GPUs. Those of rarer variants and the Firth fits run on the CPU, and such a run should therefore have several
threads. SUMMIT chooses the number of variants per block from the free memory of the GPUs. For joined parts to
be identical to one run, use the same `--block` and the same kind of GPU for all of them.

## Binary traits

With the keyword `binary`, traits coded 0/1, or 1/2 as in PLINK (1 for controls, 2 for cases), are also analyzed
with a logistic score test that includes the covariates. This test replaces missing genotype calls by the mean.
When the normal P value is below 0.05, SUMMIT computes it again by a saddlepoint approximation. When P is below
1e-4 (`--firth-threshold`), it also computes a Firth-penalized odds ratio, refitting all covariates, with a
penalized likelihood-ratio test as in the R package logistf. `--firth approx` holds the covariate effects at the
null fit and runs faster. Variants with a minor-allele count below 5 among the people with the trait are not
tested with the logistic model. Traits with other values in the same table are analyzed with the linear model
only.

The linear estimates of a 0/1 trait, which are those of a linear-probability model, are also stored.
`summit fit` estimates h² and rg from them, on the observed 0/1 scale. For h² on the liability scale
with case-control ascertainment, use PCGC ([Binary traits](Binary-traits-and-PCGC.md)).

`summit sumstats binary` is experimental. It was compared with regenie step 2 on synthetic data of 50,000
people with six traits of 1% to 50% cases. Its score statistics agreed with regenie's to within 1.2e-5 in
z, and its saddlepoint P values to within 4e-5 in log10 P. Its Firth odds ratios agreed with those of
plink2 to within 0.003 standard errors on the log scale for six traits in a cohort of several hundred
thousand people. The SE of a Firth fit is the one for which BETA / SE gives the likelihood-ratio P value,
and it can therefore differ by about one percent from the SE of plink2. The calibration of the P values
under the null at low case fractions has not been evaluated in simulations.

## Output

`PREFIX.sumstats/` holds aggregate statistics only.

| File | Contents |
|---|---|
| `manifest.json` | the header (version, command, keywords, status, checksums of the genotype files, a checksum of the variant list, options) and, per trait, the model, N, cases and controls, covariate rank and covariates left out |
| `variants.tsv` | `CHR POS SNP A1 A2`, one row per variant in `.bim` order; A1, the fifth `.bim` column, is the effect allele |
| `beta.npy`, `se.npy`, `af.npy`, `n.npy` | linear-regression estimates, standard errors, A1 frequencies and sample sizes (traits × variants) |
| `overlap_c.npy`, `overlap_n.npy` | the overlapping covariance of every pair of traits and the number of people with both (traits × traits) |
| `related_c.npy` | with `--pairs`, the related pairs' part of the products of every pair of traits, which `summit fit` leaves out (traits × traits) |
| `overlap_left.npy` | in `PREFIX.loco.sumstats/` of a run with `--loco`, the overlapping covariances that remain after subtraction of the predictors, by chromosome |
| `logistic_z.npy`, `logistic_p.npy`, `logistic_u.npy`, `logistic_info.npy` | with `binary`, the score test: z, P value, score and the variance of the score (binary traits × variants) |
| `firth.tsv` | with `binary`, the Firth estimates |
| `text/TRAIT.tsv.zst` | with `--text`, one table per trait (`.tsv.gz` when the Python package zstandard is missing) |

With `--loco`, a second directory `PREFIX.loco.sumstats/` holds the same files for the tests after the
predictors. The logistic score tests and Firth estimates are then in the second directory only.

The log `PREFIX.log` and the run record `PREFIX.run.json`
([Reports](Reports.md#run-records)) sit next to the directory. Other commands read
one trait as `PREFIX.sumstats:TRAIT`, and `PREFIX:TRAIT` also works.
`summit fit --sumstats PREFIX.sumstats` without a trait name estimates h² of every
trait in it. The covariate rank of each trait, the number of covariate columns used
other than the intercept, enters `summit fit` as `COV_RANK`
([Input files](Input-files.md#gwas-summary-statistics)).

The text tables of linear traits have the columns `CHR POS SNP A1 A2 AF1 N BETA SE Z
P COV_RANK`, where AF1 is the A1 frequency. For a binary trait the table holds the
logistic results, with BETA and SE on the log odds-ratio scale, Z the score
statistic, P its calibrated P value, and FIRTH and P_FIRTH for the Firth fits. Where
no Firth fit was computed, BETA is the one-step estimate U/I with standard error
1/√I, where U is the score and I its variance. These logistic estimates are on the
log odds scale. For h² and rg, fit the linear estimates stored in the directory.

After a run with `--pairs` the tables also have the columns `REL_M` and `REL_F`, which `summit fit` uses to
leave the related pairs out of h². For rg after such a run, give `summit fit` the directory. The tables of
`PREFIX.loco.sumstats/` have these two columns and `LOCO`, which is `PAIRS` when the run accounted for related
people and `Y` when it did not. `summit fit` reads these columns and accounts for the predictors and the related
pairs.

## The stored overlapping covariance

[`summit fit`](Heritability-and-genetic-correlation.md#genetic-correlation) defines
the overlapping covariance. `summit sumstats` computes it for every pair of traits
from the residuals of each phenotype on its own covariates, over the people who
have both traits, and stores it with the number of those people. When two traits
come from the same output, `summit fit` uses the stored value and reads no
phenotype files. This is the default. `summit report PREFIX.sumstats` prints the
stored value and the number of people of each pair
([Reports](Reports.md#summary-statistics)).

## Other keywords

`summit sumstats gxe` reads the G×E LD scores that `summit ldscore gxe` computed on
the same people and contexts, given with `--ldscores`. The context table
(`--contexts`) has `FID IID` and one column per context
([Input files](Input-files.md#covariates-contexts-and-phenotypes)). By default the
command scores each trait against every context of the LD scores, and `--context`
limits it to the listed columns.

```bash
summit sumstats gxe --ldscores ref/cohort --geno cohort --contexts contexts.tsv \
  --covar covar.tsv --pheno pheno.tsv --out gxe/cohort
```

For each context and trait it writes the additive statistics `gxe/cohort.CONTEXT.TRAIT.gxe.gwas.tsv.gz`, the
interaction statistics `.gxe.gwis.tsv.gz` and the moments `.gxe.moments.json`. When one context is scored, the
names do not contain `CONTEXT`. `summit fit gxe --sumstats gxe/cohort.CONTEXT.TRAIT` fits one of them ([G×E
models](GxE-models.md)). The command never replaces existing files and refuses `--overwrite`.

`summit sumstats quantile` writes the 11 rank-based phenotypes of one trait and
their summary statistics in one run.

```bash
summit sumstats quantile --geno cohort --pheno pheno.tsv --trait ldl \
  --covar covar.tsv --out quantile/ldl
```

The rank-based phenotypes (`quantile/ldl.phenotypes.*`) are participant-level
files and stay with the data, whereas `quantile/ldl.sumstats` is aggregate.
