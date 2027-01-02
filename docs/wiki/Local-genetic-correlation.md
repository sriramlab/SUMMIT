# Local heritability and genetic correlation

`summit fit local` estimates the heritability of each trait and the genetic covariance and correlation of each
pair of traits in every region of the genome. The genome-wide genetic correlation of [`summit
fit`](Heritability-and-genetic-correlation.md) averages over regions. Two traits with a genome-wide genetic
correlation near 0 can still share genetic effects, with the same sign in some regions and opposite signs in
others. The command uses GWAS summary statistics and the LD matrices of the regions. The status is experimental.
The method has been evaluated in simulations only.

`summit fit --annot` estimates heritability and genetic correlation for classes of SNPs. The SNPs of a class are
spread over the genome, and LD scores are sufficient because a class contains thousands of independent loci. A
region of 1 Mb contains only a few, and its estimates require the LD matrix of the region.

## Example

```bash
summit ldmatrix local --geno data/genome --covar covar.tsv --out ld/regions
summit sumstats --geno data/genome --pheno pheno.tsv --covar covar.tsv --out out/gwas
summit fit local --ld ld/regions --sumstats out/gwas.sumstats --out out/local
```

The first command divides every chromosome into regions and writes their LD. It has to be run once for a sample,
and its output can be used for all traits of the sample. The second command computes the GWAS of all traits in
the same people ([`summit sumstats`](Summary-statistics.md)). The third fits all regions and all pairs of traits
together.

## LD of the regions

`summit ldmatrix local` writes the directory `OUT.ldregions` with one file per region. By default, it places the
boundaries where the LD between the two sides is small, and the regions have a length of about 1 Mb
(`--region-size`). `--regions FILE` reads the regions from a table with the columns `CHR`, `START` and `END`
instead, for example published LD blocks. Because some LD remains across the boundaries, each file also stores
the correlations with the next region. For regions further away, it stores the correlations of the variants that
are in LD with variants of the region, which occur around some centromeres and between rare variants on the same
haplotype.

The LD should be computed in the people of the GWAS, with the covariates of the GWAS. The fit gives a warning
when the names of the covariates of a `summit sumstats` output differ from those of the LD. The estimates refer to
genotypes and traits after adjustment for these covariates. The same files can be used for a trait that was
measured in only some of these people. The fit then accounts for the difference in LD between the two sets of
people, which matters near very strong signals. With `--reference-ld`, the LD comes from other people, such as a
reference panel, and this difference is larger. The panel should have the same ancestry as the GWAS and at least
about 5,000 people.

The fit also gives a warning when the statistics of a trait do not fit the LD. This is the case when their fitted
noise variance is above 1.2 or when the total heritability is negative by more than three standard errors. The usual
causes are effects given for the other allele at some of the variants and an LD reference from a different
population.

With `--reference-ld`, A/T and C/G variants are excluded by default, because their alleles do not show whether
the GWAS and the panel report the same strand. They are about 7% of the variants of a typical genotyping array.
If the strongest signal of a region is at such a variant, the estimates lack the part of the signal that the
other variants do not tag, and the standard errors do not account for this loss. Use `--keep-ambiguous` when
both files are on the same strand. The same loss occurs for any causal variant that has no summary statistic.

All variants are used, including rare variants. The file of a region with p variants takes about 4p² bytes, and
the computation time grows with the number of people and with p². The genome can be divided into parts that run
at the same time, on one or several machines, and write to the same directory.

```bash
summit ldmatrix local --geno data/genome --covar covar.tsv --regions-only --out ld/cuts
summit ldmatrix local --geno data/genome --covar covar.tsv --regions ld/cuts.ldregions/regions.tsv \
  --part 3/20 --out ld/regions
```

When the regions have few variants, as with array data, a machine with many cores is used more efficiently by
several parts at a time with `--threads 4` each than by one run with all cores.

An interrupted run continues when the same command is given again. `--merge` in place of `--part` reports
whether all regions are complete.

## Estimates

The local genetic covariance of two traits is estimated by the sum of the products of their summary statistics over
independent directions of the region, less the amount that the noise and the small effects of linked regions
contribute on average ([Methods](Methods.md#local-heritability-and-genetic-correlation)). The local heritability is
the same quantity for a single trait. When the LD and the noise parameters are correct, these estimates are unbiased
for any number and any sizes of the effects in the region. They do not include the part of an effect that is not in LD
with the variants of the analysis, or that lies in directions with very small eigenvalues, which are not used. They are
not limited to possible values, and the estimate of a small heritability can be negative.

The noise of two traits is correlated when their GWAS have people in common. This correlation is estimated from all
regions, and the number of people in common does not have to be known. The noise of a single trait has variance 1 in
a linear regression with unrelated people, and the estimates use this value by default. Related people or population
structure can increase the noise variance of a published GWAS. With `--fitted-noise`, and always with
`--reference-ld`, the estimates use the noise variance that is estimated from all regions when it is above 1.

The noise parameters are estimated with a model that also describes the strong effects, which are subtracted from the
statistics of the regions in LD with them.

- **Strong effects.** A region can have several strong effects on a trait. Each is located at one variant, or
  distributed over several variants in LD when the data cannot distinguish them. The distributions of their
  number and size are estimated for each trait from all regions.
- **Small effects.** Every variant has a small effect on every trait. The variances of these effects and their
  covariances between traits are estimated from all regions. Each region also has its own values, which are
  shrunk toward those of the genome.

Because these parameters are estimated from all regions, the summary statistics should cover the whole genome.
All traits can be given at once. Adding a trait that is unrelated to the others does not change their results.

## Output

`OUT.local_rg.tsv` has one row for each region and pair of traits.

| Column | Meaning |
|---|---|
| `COV`, `SE` | genetic covariance in the region and its standard error |
| `P` | P value of the test for a genetic covariance in the region |
| `RG`, `RG_LOW`, `RG_HIGH` | genetic correlation in the region with a 95% confidence interval; `NA` unless the local heritabilities of both traits have P values below 0.05 divided by the number of regions and are above 0 by more than 1.96 standard errors |
| `COV_MODEL`, `SE_MODEL` | genetic covariance and its standard error under the model of strong and small effects |

`OUT.local_h2.tsv` has one row for each region and trait.

| Column | Meaning |
|---|---|
| `VARIANTS`, `DIRECTIONS` | number of variants in the region, and number of eigenvectors of their LD matrix that the fit uses |
| `H2`, `SE` | heritability explained by the region and its standard error |
| `P` | P value of the test for a heritability above 0 in the region |
| `H2_MODEL`, `SE_MODEL` | heritability and its standard error under the model of strong and small effects |
| `STRONG` | the part of `H2_MODEL` explained by strong effects |
| `SIGNALS` | expected number of strong effects |

`OUT.local.json` contains the parameters estimated from all regions (the noise, the small effects and the
distribution of the strong effects) and the sums of the heritabilities and covariances over the regions.
Heritabilities are proportions of the phenotypic variance, and covariances are in units of the product of the
phenotypic standard deviations of the two traits.

`P` tests whether the genetic covariance of the region is 0. It is also 0 when two traits share causal variants whose
contributions cancel. P values should be corrected for the number of regions and pairs tested, for example with the
Bonferroni correction. The estimate `RG` is a ratio and can lie outside the range from -1 to 1 when the data are
imprecise. The limits of its confidence interval are always within this range.

`COV_MODEL` and `H2_MODEL` also use the model of the effects within the region. Their errors are smaller when a few
variants explain most of the heritability. In a region without clear signals, they are close to the values expected
from the genome-wide parameters, because the small effects are shrunk toward them. The output has no P value for these
estimates.

Until version 1.8.2, `COV`, `SE`, `H2` and `RG` were the estimates under the model, `P` was a test based on them, and
`COV_ALL` contained the estimate without a model, with the fitted noise variance.

## Interpretation

**Shared causal variants.** Two different causal variants in LD, one for each trait, also produce a genetic
covariance. The signals of the two traits agree more closely when the confidence interval of `RG` is near 1 or
-1. Fine-mapping of the region can test whether the same variant explains both signals
([`summit finemap`](Fine-mapping.md)).

**Assortative mating.** When people choose partners who resemble them in some traits, the variants that affect
these traits become correlated, even across chromosomes. A variant that affects one trait then has a small
association with the other, and regions with effects on only one of the traits show a small covariance.
Statistics from `summit sumstats --loco` contain less of this covariance, because the predictors remove the
contribution of the other chromosomes ([Whole-genome predictors](Whole-genome-predictors.md)), but some of it
remains. Weak covariances of the same sign in most regions where one trait has strong signals may indicate
assortative mating. Population structure that the covariates do not capture has a similar effect.

**Input statistics.** The output of `summit sumstats` can be used directly, with or without `--pairs` and
`--loco`. Statistics from other programs can be given in the formats of [Input files](Input-files.md). A trait
without statistics for more than half of the variants of a region has no estimate there. When fewer are missing,
they are imputed from the LD with noise like that of the observed statistics
([Methods](Methods.md#local-heritability-and-genetic-correlation)).

**Standard errors under the model.** `SE_MODEL` describes the average error over regions with similar data. If a region
has an effect that is too weak to be detected, its `H2_MODEL` is often near 0 with a small standard error, because
most regions with similar data have no such effect.

**Signals near boundaries.** Two signals in strong LD on the two sides of a boundary may both be assigned to one of the
regions when the data cannot distinguish them.

## Resources

The fit uses `--threads` cores. The computation time grows with the number of traits, and the pairs of traits
add little to it. `--device cuda` runs the fits of the strong effects on a GPU ([GPUs](Installation.md#gpus)).

## Options

| Option | Meaning |
|---|---|
| `summit ldmatrix local` | |
| `--regions FILE` | regions with the columns `CHR`, `START` and `END`; by default, the boundaries are placed where the LD is small |
| `--region-size MB` | typical length of a region without `--regions` (default 1) |
| `--regions-only` | write the regions to `OUT.ldregions/regions.tsv` and stop |
| `--part K/N`, `--merge` | compute part K of N of the regions; report whether all regions are complete |
| `summit fit local` | |
| `--ld PREFIX` | the `--out` of `summit ldmatrix local` |
| `--sumstats FILE ...` | outputs of `summit sumstats`, or tables with one trait each |
| `--trait NAME` | traits to use (default all) |
| `--reference-ld` | the LD comes from other people than the summary statistics, such as a reference panel |
| `--fitted-noise` | use the noise variance of each trait that is estimated from all regions when it is above 1, instead of 1 (implied by `--reference-ld`) |
| `--keep-ambiguous` | with `--reference-ld`, use A/T and C/G variants with their alleles as listed (excluded by default) |
