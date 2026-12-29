# `summit fit`

`summit fit` estimates SNP heritability (h², the share of phenotypic variance
explained by additive effects of the SNPs) and genetic correlation (rg) from GWAS
summary statistics and LD scores. The estimator is Haseman-Elston (HE) regression
written in terms of summary statistics and LD scores, with block-jackknife standard
errors ([Methods](Methods.md)). `summit fit` reads no participant data unless it is
given genotypes and phenotypes (`--geno`, `--pheno`), or phenotype tables with
`--pheno-rg` to compute the overlapping covariance. `summit fit quantile` also reads
the rank-based phenotype files of `summit sumstats quantile`. With keywords it fits
the other models in the table.

| Keyword | Estimates | Status | Guide |
|---|---|---|---|
| (none) | h² and rg | validated | this page |
| `relatives` | h² and rg keeping related people | validated | [Related individuals](Related-individuals.md) |
| `gxe` | G×E variance and residual variance that depends on the context, for one context column such as age or a treatment | validated | [G×E models](GxE-models.md) |
| `binary` | liability-scale h² by PCGC, from genotypes and 0/1 phenotypes; `--step cross` for a pair of traits, binary or quantitative | validated; `--step cross` experimental | [Binary traits](Binary-traits-and-PCGC.md) |
| `binary gxe` | liability-scale G×E by PCGC | experimental | [Generalized G×E PCGC](Generalized-GxE-PCGC.md) |
| `quantile` | genetic correlations among 11 phenotypes derived from the ranks of a trait | validated | [Quantile genetics](Quantile-genetics.md) |
| `longitudinal` | genetic variances of the level of a trait and of its change within people, and their correlation | experimental | [Longitudinal traits](Longitudinal-traits.md) |
| `survival` | heritability of event times under a liability-threshold model, under proportional hazards, and under a model fitted to the event times | experimental | [Event times](Event-times.md) |
| `genes` | variance and genetic correlations that rare variants explain gene by gene, from the output of `summit sumstats genes` | experimental | [Rare variants](Rare-variants.md) |
| `local` | h² and rg in every region of the genome, from summary statistics and the LD matrices of `summit ldmatrix local` | experimental | [Local genetic correlation](Local-genetic-correlation.md) |
| `factor` | factors behind the genetic covariance matrix of several traits | experimental | [Factor models](Factor-models.md) |
| `direct` | h² of direct genetic effects, from sibships | experimental | [Related individuals](Related-individuals.md) |
| `ancestry` | rg between the effects of alleles inherited from different source populations; `--step test` tests for variance tagged by local ancestry beyond the SNPs | experimental | [Local ancestry](Local-ancestry.md), [Admixed samples, details](SUMMIT-MIX-details.md) |

PCGC is phenotype-correlation genotype-correlation regression. The experimental models have been evaluated in
simulations only, except `factor`, which has also been evaluated with published summary statistics. SUMMIT refuses `gxe` with `relatives` or `ancestry`, whose models it does not define, and
`quantile` with `binary`, because ranks of a 0/1 trait are not defined.

## Inputs

`--ldscores` reads LD scores from [`summit ldscore`](LD-scores.md), as a file name or, for genome-wide LD
scores, as the `--out` prefix. `--sumstats` reads text tables with the columns `SNP A1 A2 N BETA SE` from a
least-squares GWAS ([Input files](Input-files.md#gwas-summary-statistics) describes which GWAS can be used), or
traits of a [`summit sumstats`](Summary-statistics.md) output named `PREFIX.sumstats:TRAIT`. With one input the
command estimates h², and with two it estimates both h² and rg.

For a 0/1 trait, use linear-probability estimates, which `summit sumstats` stores for every trait. The estimated
h² is then on the observed 0/1 scale. This value depends on the fraction of cases in the sample, and SUMMIT does
not convert it to the liability scale. The usual conversion assumes a normally distributed liability with a
threshold set by the population prevalence, and rescales the observed h² by the prevalence and the fraction of
cases. `summit fit binary` estimates liability-scale h² by PCGC. It starts from genotypes and 0/1 phenotypes, or
from moments saved by an earlier run, and cannot use summary statistics ([Binary
traits](Binary-traits-and-PCGC.md)).

## Heritability

```bash
summit fit --sumstats trait.sumstats.gz --ldscores ld/reference --out results/trait --threads 4
```

For partitioned heritability, add the annotation of the LD scores with `--annot annotations.tsv`. In
`--sumstats`, `--ldscores` and `--annot`, `@` stands for the chromosome number of chromosome-split files, for
example `--ldscores ld/chr@.gw.ldscore.gz` ([Input files](Input-files.md#ld-scores-and-annotations)). With a
directory of summary-statistic files, or a `summit sumstats` output without a trait name, the command estimates
h² of every trait. The results are written to `OUT.results.tsv`, with h², per-class h², enrichment and their
standard errors, and to the log `OUT.log`.

A GWAS that includes related individuals can be fitted without pruning to an unrelated set. Compute the summary
statistics with `summit sumstats --pairs`. The fit then leaves the related pairs out without any further option.
Statistics from another program first need a `REL_M` column. [Related individuals](Related-individuals.md)
describes both cases and the LD scores to use.

LD scores from `summit ldscore --covar` have a `V` column, and `summit fit` then
fits the model that
[`summit ldscore`](LD-scores.md#covariates-and-snp-variance-weights) describes. The
log reports `SNP-variance weights: on`. With `--snp-var-weights-off`, `summit fit`
stops with an error on a file with V, because its LD scores are valid only with
the weights. LD scores with V cannot be combined with `--weight-mode ldsc`,
`--rg-se-method robust`, `--rg-se-method kmoments` or `--rg-manifest-fast`
([Commands and options](Commands-and-options.md#heritability-and-rg-estimation-and-output)).

In admixed samples, local-ancestry dosages can be added to the genotypes as markers
with their own annotation class. The fit then separates SNP heritability from the
variance tagged only by local ancestry. Include global ancestry, computed from the
same local-ancestry calls, among the covariates of the GWAS and of `summit ldscore`
([Local ancestry](Local-ancestry.md)).

## Genetic correlation

```bash
summit fit --sumstats gwas/traits.sumstats:ldl gwas/traits.sumstats:crp \
  --ldscores ld/reference --out results/ldl.crp
```

The estimates of rg, the genetic covariance and both h², with their standard errors, are written to the table
`OUT.results.tsv` and to the log `OUT.log`. The table has one row with the columns of the table of `--matrix`
([below](#many-traits)).

Estimating rg requires the overlapping covariance of the two GWAS. For each trait, let r be the
residual of the phenotype on its covariates in the people with that trait. The overlapping
covariance is the sum of r1·r2 over the people in both GWAS, divided by the square root of the
product of each trait's residual sum of squares. For two GWAS with no people in common it is 0.
A count or proportion of overlapping participants cannot be used in its place. SUMMIT obtains
the value in one of four ways.

1. For two traits of the same `summit sumstats` output, `summit fit` uses the value stored with
   them, which `summit report` prints ([Reports](Reports.md#summary-statistics)). This is the
   default and requires no further input.
2. `--pheno-rg a.tsv,b.tsv`, with optional covariates `--pheno-rg-cov a.cov,b.cov`, computes the
   same value from participant-level phenotype tables with `FID IID` and the phenotype as the
   last column.
3. `--overlap-covariance-rg VALUE` supplies the value, for example 0 for studies with no
   participants in common.
4. Without any of these, SUMMIT estimates the value from the summary statistics.

A supplied or stored value is always more precise than the estimate from summary
statistics. For that estimate, SUMMIT fits a line of z1·z2 on the regression LD
score l, where z1 and z2 are the two traits' z-scores. l is the LD score of a
one-column file, or the file given with `--ldscores-reg`. The estimate is the value
of the line at a SNP's own LD term, which is 1, or the SNP's V with SNP-variance
weights. Causal variants are much denser than GWAS SNPs. At an LD score equal to a
SNP's own term, the genetic part of z1·z2 is therefore close to zero, and the
fitted line at that point estimates the overlapping covariance.

The line is fitted with the weights of LD score regression (LDSC), estimated once on the full
sample and reused in every jackknife replicate (`--overlap-covariance-weight-mode ldsc`, the
default). `--overlap-covariance-weight-mode score` uses 1/l weights. SUMMIT also
falls back to these weights when the iteration that sets the LDSC weights fails. The estimate
assumes the GWAS SNPs are a sparse set of tag SNPs, such as array SNPs, HapMap3
SNPs or an LD-pruned set. For dense imputed SNPs, supply the value with
`--pheno-rg` or `--overlap-covariance-rg`.

Partitioned rg with the overlapping covariance estimated from summary statistics
needs a one-column regression LD score. For disjoint annotations, sum the
partitioned LD scores into one column and pass that file with `--ldscores-reg`. For
overlapping annotations, compute total LD scores with `summit ldscore` without
`--annot`.

```bash
summit fit --sumstats trait1.sumstats.gz trait2.sumstats.gz --ldscores ld/partitioned \
  --annot annotations.tsv --ldscores-reg ld/total.gw.ldscore.gz --out results/pair
```

When N varies across SNPs, the correction for overlap assumes that the overlapping
covariance, scaled to each SNP's sample sizes, is the same for every SNP. Missing
genotype calls shared by both traits, with similar missing fractions, satisfy this
assumption. GWAS that combine different cohorts at different SNPs, or traits with
their own missing values, can violate it. The two N columns do not determine the
overlap at each SNP ([Methods](Methods.md)).

## Many traits

```bash
summit fit --sumstats gwas/traits.sumstats --ldscores ld/reference --matrix --out results/traits
```

`--matrix` estimates h² of each trait and rg of every pair. It reads one `summit sumstats` output, from which
`--trait` selects traits, or several `--sumstats` files. With `--matrix`, `--out` names a directory. It holds
the table `manifest.results.tsv`, with one row per pair. The columns `h2_trait1` and `h2_trait2` hold both h²,
`overlap_covariance` the overlapping covariance, `gamma_g_total` the genetic covariance and `rg_total` rg. Each
has its standard error in a column that ends in `_se`, and `gamma_g__NAME` and `rg__NAME` give the values of the
SNP class NAME. The directory also holds one log per pair and `batch.log`. Next to the directory,
`OUT.pairs.tsv` lists the pairs and `OUT.run.json` records the run ([Reports](Reports.md#run-records)).

`--write-model` adds `OUT.model.npz`, the genetic covariance matrix G of the traits
with its aligned jackknife replicates. The phenotypes are standardized, so the
diagonal of G holds the h² of each trait. SUMMIT then fits every pair on the SNPs that
all traits share, and also fits each trait with itself.
[`summit report`](Reports.md#functions-of-parameters) computes functions of the matrix, such
as a difference of two genetic correlations, with standard errors that account for the
overlap of the estimates.

```bash
summit fit --sumstats gwas/traits.sumstats --ldscores ld/reference --matrix --write-model --out results/traits
summit report results/traits.model.npz --function "d=G['ldl','hdl']-G['ldl','tg']"
```

[Batch analyses](Batch-analyses.md) covers large batches and annotation models.

## From genotypes

```bash
summit fit --geno cohort --pheno pheno.tsv --covar covar.tsv --out results/cohort
```

Given PLINK 1 genotypes and phenotypes, `summit fit` runs `summit ldscore` with the same covariates
(`OUT.ld.*`), then `summit sumstats` (`OUT.gwas.sumstats`), then h² of each trait (`OUT.results.tsv`). This form
accepts `--covar`, `--trait`, `--annot`, `--matrix` for genetic correlations, `--njack`, `--seed`, `--threads`,
`--memory-gib`, `--overwrite`, `--quiet` and the other [running
options](Commands-and-options.md#running-options). With `--pairs FILE` or `--pairs auto` it leaves related pairs
out ([Related individuals](Related-individuals.md)). It refuses `--keep`, because the LD scores use everyone in
`--geno`. It also refuses the options that other forms pass to their steps, such as `--overlap-covariance-rg`
([Options of the previous form](Commands-and-options.md#options-of-the-previous-form)). To use them, run `summit
ldscore`, `summit sumstats` and `summit fit` separately. `summit fit relatives` does not start from genotypes.
The command stops when outputs with the same prefix exist, unless `--overwrite` is given.

## Allele alignment

SUMMIT aligns alleles by default. It handles allele swaps and strand complements
and changes the second trait's effect sign when required. Invalid or incompatible
alleles are excluded.

The alleles of A/T and C/G SNPs do not show the strand. These SNPs are used when all traits come from one output
of `summit sumstats`, where every trait has the same alleles. They are excluded by default when the traits come
from different files. `--keep-ambiguous` uses them with the alleles as listed, and `--drop-ambiguous` always
excludes them. Use `--no-align-alleles` only after harmonizing the inputs independently.

## Standard errors

The default jackknife deletes one of 200 contiguous SNP blocks at a time. An
integer `--njack` sets another block count, and `--njack chr` deletes chromosomes.
With 200 blocks the standard error is far less variable than with 22 chromosomes.
In recently admixed cohorts, long-range admixture LD links neighboring blocks, and
block-jackknife standard errors can be too small. Chromosome deletion is less
affected, and `--long-range-se` corrects either design for the covariance between
blocks ([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)).

`summit fit` writes estimates and standard errors, without P values or confidence
intervals. For intervals and tests, use t quantiles with B − 1 degrees of freedom
for B jackknife blocks. These are 1.97 for 200 blocks and 2.08 for 22 chromosomes,
in place of 1.96. The default jackknife supports varying per-SNP N. The other
standard errors of rg that `--rg-se-method` offers, and the export of the normal
equations with `--write-normeq`, need constant per-SNP sample sizes
([Commands and options](Commands-and-options.md#heritability-and-rg-estimation-and-output)).

## Estimators and filtering

The default estimating equation is HE regression (`--weight-mode he`).
`--weight-mode ldsc` is a different estimator, an iterative weighted LD-score
regression with the intercept fixed at its value under no genetic effect and the
overlapping covariance obtained as above ([Methods](Methods.md)).

By default no SNP is dropped for a large χ². `--max-chisq X` drops SNPs with χ²
above X, and `--max-chisq auto` sets X to max(80, 0.001 N), with N the sample size
of the trait. `--chisq-action none` keeps those SNPs and only reports them in the
log. The log reports the retained SNP counts.

## Interpretation

With disjoint annotation classes, the components describe each class's
contribution. With overlapping annotations, a coefficient is conditional on the
other columns. Component rg values are ratios of those coefficient contributions
and differ from rg restricted to the SNPs carrying an annotation. Raw estimates can
be negative, and rg is undefined when an h² in its denominator is not positive.
Report such cases as they are, without setting them to zero or bounding the
correlation. Strongly collinear annotations can make the components
unidentifiable.
