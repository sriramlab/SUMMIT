# Rare variants

The keyword `genes` analyses rare variants gene by gene, from exome or whole-genome
sequences. It tests every gene for an association with each trait, and it estimates how
much of the variance of a trait the rare variants of all genes explain and how the effects
of the genes on two traits correlate. The status is experimental.

| Command | Makes |
|---|---|
| `summit sumstats genes` | burden, SKAT and ACAT-V tests of every gene, and sums over pairs of people with different variants of a gene, in one pass over the genotypes |
| `summit sumstats binary genes` | the same, with logistic burden tests of the traits coded 0/1 |
| `summit fit genes` | the variance that the burdens of rare variants explain and, with `--matrix`, the genetic correlation of every pair of traits |

## Example

```bash
summit sumstats genes --geno wes/chr@ --pheno pheno.tsv --covar covar.tsv \
  --annotations anno.txt --masks masks.txt --out genes/all
summit fit genes --sumstats genes/all.genes --matrix --out fits/all
summit report genes/all.genes
```

The two text files have the formats of regenie's `--anno-file` and `--mask-def`.
`anno.txt` has one row per variant and gene, with the class of the variant, and no
header. `masks.txt` has one row per mask, the name and the classes that it includes.

```text
1:55039839:C:T PCSK9 LoF
1:55039847:G:A PCSK9 missense
```

```text
LoF LoF
coding LoF,missense
```

A variant can be in several genes, with one class in each. Without `--masks` every class
is a mask by itself. Any set of variants can take the place of a gene, such as the variants of an
enhancer. No file with a list of genes is needed.

A set of variants is a gene, a mask and a limit of the minor-allele frequency. `--max-af`
gives the limits, by default 0.01 and 0.001. The frequency is that among the people
analysed. A missing genotype call counts as no minor allele. The options for traits,
covariates and people are those of [`summit sumstats`](Summary-statistics.md#options).

## Tests

`summit report PREFIX.genes` prints the genes with the smallest P values of each trait.
`--text` writes one table per trait, `PREFIX.genes/text/TRAIT.tsv.zst` (or `.gz`), with one
row per set.

| Column | Meaning |
|---|---|
| `GENE`, `CHR`, `POS`, `MASK`, `MAX_AF` | the set, with the position of the gene's first annotated variant |
| `VARIANTS`, `SINGLETONS`, `ALLELES`, `CARRIERS` | variants that someone carries, those with one minor allele in all, minor alleles, and people with one or more |
| `BETA`, `SE`, `Z`, `P` | regression of the trait on the burden, the minor alleles of the set that a person has. `BETA` is the effect of one minor allele, and the log odds ratio of a 0/1 trait with `binary` |
| `P_BURDEN` | burden test, calibrated to the distribution of the trait |
| `P_SKAT`, `P_ACATV` | tests that let the effects of the variants differ in size and direction, calibrated in the same way |
| `P_GENE` | one P value for the gene from these three tests of all its sets (the Cauchy combination) |
| `BETA2_PAIRS`, `SE_PAIRS` | the square of the effect, estimated from pairs of people with different variants |

In SKAT and ACAT-V the variants with at most 10 minor alleles enter together, as the sum of their
alleles. All variants have the same weight per allele.

**Skewed and 0/1 traits.** Few people carry the variants of a set, so the usual P values of a skewed trait, or of a
disease with few cases, are far too small. `P_BURDEN`, `P_SKAT`, `P_ACATV` and `P_GENE` use the distribution of the
trait's own residuals instead (a saddlepoint approximation), so no transformation is needed for them. `P` of a quantitative
trait does not, and can be much smaller. A few extreme values can still
dominate the estimates of effects and variances. With `binary`, `P` is that of the logistic model, with
saddlepoint P values and Firth estimates as in
[`summit sumstats binary`](Summary-statistics.md#binary-traits).

The variance of a trait can differ between groups of people whose allele frequencies differ too, for example when a disease is more common in
one ancestry. The tests allow for this. They divide the people of a trait by the variance that the covariates predict, and take carriers for a random draw
within each group, so the covariates should include the ancestry components.

In versions 1.4.0 and 1.5.0, `P_BURDEN`, `P_SKAT`, `P_ACATV` and `P_GENE` had two faults. They could be several times too small when both the
prevalence of a 0/1 trait and the allele frequencies differed between ancestries. For 0/1 traits without covariates they were 1 for the genes whose carriers have the
disease more than twice as often as others, and with a few categorical covariates alone they did not go below a limit, 4 × 10⁻⁹ in one
example. Continuous covariates such as age or principal components prevented the second fault. Repeat gene tests of 0/1 traits made with
these versions. The estimates (`BETA`, `H2` and others) and `P` were not affected.

**Related people.** With `--pairs FILE` or `--pairs auto` the tests allow for relatives, and the sums over pairs of people leave the listed pairs out, so that
`summit fit genes` does not count what relatives share for other reasons ([Related individuals](Related-individuals.md)).

**One variant or several.** A burden can be significant because one variant of the
gene, or a common variant on the same haplotype, has an effect. `BETA2_PAIRS` uses only pairs of
people who have no variant of the gene in common. When several variants share the effect,
it is near the square of `BETA`. When it is near zero, with a standard error much smaller than the square of `BETA`,
one variant or its haplotype is behind the association. It is blank when one variant has more
than 99% of the alleles.

## Variance explained

`summit fit genes` writes `OUT.results.tsv`, one row per trait and mask.

| Column | Meaning |
|---|---|
| `N`, `GENES` | people with the trait, and genes that enter |
| `ALLELES` | minor alleles of the mask per person |
| `WITH_PAIRS` | share of the variation of the burdens that is in the genes that enter |
| `H2`, `SE`, `Z`, `P` | variance that the burdens explain, as a share of the variance of the trait after its covariates |
| `SE_JACKKNIFE` | a second standard error, from a jackknife over blocks of 25 neighbouring genes |

`SE` says how much the estimate would vary in other people with the same genes. The jackknife treats the genes as
a sample too. The two are close when many genes contribute. When `SE_JACKKNIFE` is much larger, a few genes
have most of the variance, and the gene tests show which.

The variance is that of the burdens, the part that comes from the mean effect of a gene's minor
alleles. Differences between the effects of the variants of a gene add variance that is not
included. The default limit of the frequency is 0.001, because more frequent variants are
correlated with common variants. `--max-af` chooses among the limits of the first step. A 0/1 trait
is analysed on the observed scale. The conversion to the liability scale assumes small effects
and fails for rare variants with large ones, so none is made.

With `--matrix`, `OUT.rg.tsv` has the covariance that the burdens explain (`GCOV`) and the
genetic correlation (`RG`) of every pair of traits, with standard errors of the same two kinds. The first step forms the covariances for up to 100
traits. `--write-model` keeps the matrix with its jackknife replicates for
[`summit report --function`](Reports.md#functions-of-parameters), for example to compare
two masks.

A mask of synonymous variants is a useful control. Its variance should be near zero, and a larger
value shows that rare variants carry information on ancestry, relatives or common
variants that the covariates and `--pairs` do not remove. Common variants with strong effects near a gene can be
added to the covariates.

## Large files

Genotypes can be PLINK 2 files with a compressed variant list (`.pvar.zst`). Rare variants in a
`.pgen` file are read as lists of carriers. Chromosomes can be run as separate jobs and
fitted together, with one annotation file for all of them:

```bash
summit sumstats genes --geno wes/chr21 --pheno pheno.tsv --covar covar.tsv \
  --annotations anno.txt --masks masks.txt --out genes/chr21     # and the others
summit fit genes --sumstats genes/chr@.genes --out fits/all
```

`PREFIX.genes` holds aggregates only. `summit report PREFIX.genes --release-check` counts the sets with few
carriers, which some data agreements do not allow to be shared.

## What has been checked

The tests, the sums over pairs and the variances equal direct computations with dense matrices on
synthetic data. In simulations of 30,000 people and 1,500 genes the variances and covariances were
unbiased, and their standard errors matched the spread between replicates, also when one gene in
100 had all the effects. The tests were calibrated down to P values of 10⁻⁵ for normal and lognormal traits
and for 0/1 traits with 10% and 1% cases. [Methods](Methods.md#rare-variants) gives the formulas.
