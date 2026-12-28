# Rare variants

The keyword `genes` analyzes rare variants gene by gene, from exome or whole-genome sequences. It tests every
gene for an association with each trait, and it estimates how much of the variance of a trait the rare variants
of all genes explain and how the effects of the genes on two traits correlate. Most of the analysis uses a
person's burden in a gene, the number of minor alleles of the gene's rare variants that the person has. The
status is experimental. The method has been evaluated in simulations ([Evaluation](#evaluation)).

| Command | Output |
|---|---|
| `summit sumstats genes` | burden, SKAT and ACAT-V tests of every gene ([Tests](#tests)), and sums over pairs of people with different variants of a gene, in one pass over the genotypes |
| `summit sumstats binary genes` | the same, with logistic burden tests of 0/1 traits |
| `summit fit genes` | the variance that the burdens of rare variants explain and, with `--matrix`, the genetic correlation of every pair of traits |

## Example

```bash
summit sumstats genes --geno wes/chr@ --pheno pheno.tsv --covar covar.tsv \
  --annotations anno.txt --masks masks.txt --out genes/all
summit fit genes --sumstats genes/all.genes --matrix --out fits/all
summit report genes/all.genes
```

The two text files have the formats of the options `--anno-file` and `--mask-def` of REGENIE. `anno.txt` has one
row per variant and gene, with the class of the variant, and no header. `masks.txt` has one row per mask, the
name and the classes that it includes.

```text
1:55039839:C:T PCSK9 LoF
1:55039847:G:A PCSK9 missense
```

```text
LoF LoF
coding LoF,missense
```

A variant can be in several genes, with one class in each. Without `--masks`, every class is a mask by itself.
Any set of variants, such as the variants of an enhancer, can be used in place of a gene. A file with a list of
genes is not needed.

A set of variants is defined by a gene, a mask and a limit of the minor-allele frequency, and every combination
is analyzed. `--max-af` sets the limits, by default 0.01 and 0.001. The frequency is computed in the people
analyzed. A missing genotype call counts as no minor allele. The options for traits, covariates and people are
those of [`summit sumstats`](Summary-statistics.md#options).

## Tests

`summit report PREFIX.genes` prints the genes with the smallest P values of each trait.
`--text` writes one table per trait, `PREFIX.genes/text/TRAIT.tsv.zst` (or `.gz`), with one
row per set.

| Column | Meaning |
|---|---|
| `GENE`, `CHR`, `POS`, `MASK`, `MAX_AF` | the set, with the position of the gene's first annotated variant |
| `VARIANTS`, `SINGLETONS`, `ALLELES`, `CARRIERS` | number of variants carried by at least one person, of variants with a single minor allele, of minor alleles, and of people with one or more of them |
| `BETA`, `SE`, `Z`, `P` | regression of the trait on the burden, the number of minor alleles of the set that a person has. `BETA` is the effect of one minor allele, and the log odds ratio of a 0/1 trait with `binary` |
| `P_BURDEN` | burden test, calibrated to the distribution of the trait |
| `P_SKAT`, `P_ACATV` | tests in which the effects of the variants can differ in size and direction, calibrated in the same way |
| `P_GENE` | one P value for the gene from these three tests of all its sets (the Cauchy combination) |
| `BETA2_PAIRS`, `SE_PAIRS` | the square of the effect, estimated from pairs of people with different variants |

In SKAT and ACAT-V, the variants with at most 10 minor alleles are combined into one, the sum of their alleles.
All variants have the same weight per allele.

**Skewed and 0/1 traits.** Because few people carry the variants of a set, the usual P values of a skewed trait,
or of a disease with few cases, can be far too small. `P_BURDEN`, `P_SKAT`, `P_ACATV` and `P_GENE` are computed
from the distribution of the trait's own residuals with a saddlepoint approximation, and the trait does not have
to be transformed for them. For a quantitative trait, the column `P` is the usual P value of the regression. Use
`P_BURDEN` in its place when the trait is skewed. A few extreme values can still dominate the estimates of
effects and variances. With `binary`, `P` is that of the logistic model, with saddlepoint P values and Firth
estimates as in [`summit sumstats binary`](Summary-statistics.md#binary-traits).

The variance of a trait can differ between groups of people whose allele frequencies differ too, for example
when a disease is more common in one ancestry. To account for this difference, the tests group the people by the
variance of the trait that the covariates predict for them, and treat the carriers as a random draw within each
group. The covariates should therefore include the principal components of ancestry.

**Related people.** With `--pairs FILE` or `--pairs auto`, the tests account for relatives. The sums over pairs
of people exclude the listed pairs, and the estimates of `summit fit genes` therefore do not include the
resemblance of relatives that has other causes ([Related individuals](Related-individuals.md)).

**One variant or several.** A burden can be significant because one variant of the gene, or a common variant on
the same haplotype, has an effect. `BETA2_PAIRS` uses only pairs of people who have no variant of the gene in
common. When several variants share the effect, `BETA2_PAIRS` is near the square of `BETA`. When it is near
zero, with a standard error much smaller than the square of `BETA`, the association is due to one variant or its
haplotype. `BETA2_PAIRS` is blank when one variant has more than 99% of the alleles.

## Variance explained

`summit fit genes` writes `OUT.results.tsv`, one row per trait and mask. The estimates come from pairs of people
with different variants of the same gene. A gene is therefore included only when no single variant has more than
99% of its minor alleles.

| Column | Meaning |
|---|---|
| `N`, `GENES` | people with the trait, and genes included in the estimate |
| `ALLELES` | minor alleles of the mask per person |
| `WITH_PAIRS` | variance of the burdens of the included genes, as a share of that of all genes |
| `H2`, `SE`, `Z`, `P` | variance that the burdens explain, as a share of the variance of the trait after its covariates |
| `SE_JACKKNIFE` | a second standard error, from a jackknife over blocks of 25 neighboring genes |

`SE` describes how much the estimate would vary in other samples of people with the same genes. The jackknife
treats the genes as a sample too. The two standard errors are similar when many genes contribute. When
`SE_JACKKNIFE` is much larger, a few genes explain most of the variance, and the gene tests can identify them.

The variance is that of the burdens, the part that comes from the mean effect of a gene's minor alleles.
Differences between the effects of the variants of a gene add variance that is not included. The default limit
of the frequency is 0.001, because more frequent variants are correlated with common variants. `--max-af`
selects among the limits of the first step. A 0/1 trait is analyzed on the observed scale. SUMMIT does not
convert the result to the liability scale, because the usual conversion assumes small effects and fails for rare
variants with large ones.

With `--matrix`, `OUT.rg.tsv` has the covariance that the burdens explain (`GCOV`) and the genetic correlation
(`RG`) of every pair of traits, with standard errors of the same two kinds. The first step computes the
covariances for up to 100 traits. `--write-model` saves the matrix with its jackknife replicates for
[`summit report --function`](Reports.md#functions-of-parameters), for example to compare two masks.

A mask of synonymous variants is a useful control. Its variance should be near zero. A larger value indicates
that the rare variants are correlated with ancestry, relatedness or common variants in a way that the covariates
and `--pairs` do not remove. Common variants with strong effects near a gene can be added to the covariates.

## Large files

Genotypes can be PLINK 2 files with a compressed variant list (`.pvar.zst`). Rare variants in a `.pgen` file are
read as lists of carriers. Chromosomes can be run as separate jobs and fitted together, with one annotation file
for all of them.

```bash
summit sumstats genes --geno wes/chr21 --pheno pheno.tsv --covar covar.tsv \
  --annotations anno.txt --masks masks.txt --out genes/chr21     # and the others
summit fit genes --sumstats genes/chr@.genes --out fits/all
```

`PREFIX.genes` holds aggregates only. `summit report PREFIX.genes --release-check` counts the sets with few
carriers, which some data agreements do not allow to be shared.

## Evaluation

On synthetic data, the tests, the sums over pairs and the variances agree with direct computations from dense
matrices. In simulations of 30,000 people and 1,500 genes, the estimates of the variances and covariances were
unbiased, and their standard errors agreed with the variation between replicates, including when only one gene
in 100 had an effect. The tests were calibrated down to P values of 10⁻⁵ for normal and lognormal traits and for
0/1 traits with 10% and 1% cases. [Methods](Methods.md#rare-variants) gives the formulas.
