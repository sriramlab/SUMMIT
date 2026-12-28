# Local heritability and genetic correlation

`summit fit local` estimates, for every region of the genome, the heritability of each trait and the
genetic covariance and correlation of each pair of traits. The genome-wide genetic correlation of
[`summit fit`](Heritability-and-genetic-correlation.md) is an average. Two traits with a genome-wide
correlation near 0 can share effects in some regions with the same sign and in others with opposite signs,
and a high genome-wide correlation can come from the whole genome or from a few regions. The command works from
summary statistics and the LD of the regions. Its status is experimental. It has been checked in simulations.

It answers a different question than the genetic correlation of SNP classes, which
`summit fit --annot` estimates. A class has variants all over the genome, thousands of independent places, and LD
scores are enough to tell its heritability from noise. A region of 1 Mb has too few for this. It needs the full LD
matrix of the region.

## Example

```bash
summit ldmatrix local --geno data/genome --covar covar.tsv --out ld/regions
summit sumstats --geno data/genome --pheno pheno.tsv --covar covar.tsv --out out/gwas
summit fit local --ld ld/regions --sumstats out/gwas.sumstats --out out/local
```

The first command cuts every chromosome into regions and writes their LD. It has to be run once for a
sample, whatever the traits. The second is the GWAS of all traits in the same people
([`summit sumstats`](Summary-statistics.md)). The last fits all regions and all pairs of traits together.

## The LD of the regions

`summit ldmatrix local` writes the directory `OUT.ldregions` with one file per region. By default it places the
cuts where the LD between the two sides is small and makes regions of about 1 Mb (`--region-size`).
`--regions FILE` takes the regions from a table with the columns `CHR`, `START` and `END` instead, for example
published LD blocks. LD does not stop at a cut, so each file also has the correlations with
the next region, and for regions further away the LD of the variants that it reaches, as it does around some centromeres and between rare variants on the same haplotype.

The matrix should come from the people of the GWAS and use its covariates. A trait that only some of these people have can use the
same files. The fit adds the error that the difference between the two groups of people causes, which matters near very
strong signals. With `--reference-ld` the LD comes from other people, such as a reference panel. That
error is then larger. The panel should have the same ancestry as the GWAS and at least about 5,000 people.

With `--reference-ld`, A/T and C/G variants are left out by default, because their alleles do not show whether the GWAS and the panel report the same
strand. They are about 7% of the variants of a typical genotyping array. A region whose strongest signal is at such a variant then loses the part of the signal that
the other variants do not carry, and the standard error does not include this loss. Give `--keep-ambiguous` when both files are on the same strand. The same
holds for any causal variant without a statistic.

All variants are used, however rare. A region of p variants takes about 4p² bytes, and the time grows
with the number of people and with p². The genome can be split into parts that run side by side or on different machines and write into
the same directory:

```bash
summit ldmatrix local --geno data/genome --covar covar.tsv --regions-only --out ld/cuts
summit ldmatrix local --geno data/genome --covar covar.tsv --regions ld/cuts.ldregions/regions.tsv \
  --part 3/20 --out ld/regions
```

Parts also make better use of one machine with many cores when the regions are small, as with array data. Several parts at a time with
`--threads 4` each are then much faster than one run with all cores.

A run that stopped goes on where it was when the same command is given again. `--merge` in the place of `--part` reports whether all regions are there.

## The fit

The model has three parts, which are described in [Methods](Methods.md#local-heritability-and-genetic-correlation).

- **Strong effects.** Each region can have several, and each is at one variant or spread over variants in LD when
  the data cannot tell them apart. How many there are and how large is learned for each trait from the whole genome.
- **Small effects.** Every variant has one. Their variances and the covariances between traits are learned from the whole
  genome too, and each region has its own values, which stay close to those of the genome unless the
  region's data say otherwise.
- **Noise.** Traits measured in the same people share noise. It is also learned from the genome, so the numbers of people
  that the GWAS have in common need not be known.

Because the parameters come from the whole genome, give the command statistics of all chromosomes. All traits can be given
at once. A trait that has nothing to do with the others does not change their results.

## Output

`OUT.local_rg.tsv` has one row for each region and pair of traits.

| Column | Meaning |
|---|---|
| `COV`, `SE` | the genetic covariance of the region, and its standard error |
| `P` | P value for a genetic covariance in this region (below) |
| `RG`, `RG_LOW`, `RG_HIGH` | the genetic correlation in the region with a 95% interval; `NA` where the data do not show that both traits have heritability in the region |
| `COV_ALL`, `SE_ALL` | the covariance and its standard error from the products of the statistics alone, without a model of the effects |

`OUT.local_h2.tsv` has one row for each region and trait.

| Column | Meaning |
|---|---|
| `VARIANTS`, `DIRECTIONS` | variants of the region, and the independent directions of their LD that the fit uses |
| `H2`, `SE` | the heritability of the region and its standard error |
| `STRONG` | the part of it in strong effects |
| `SIGNALS` | expected number of strong effects |

`OUT.local.json` has what was learned from the genome (the noise, the small effects, the sizes of the strong
effects) and the sums over all regions. Heritabilities and covariances are shares of the variance of the traits. The covariance of a pair is in units of the product
of their standard deviations.

`COV` borrows from the genome where a region has little information. In a region without clear signals it is therefore close to
what the genome-wide covariance predicts, and so are its neighbours. `P` does not borrow. It
compares the region's own data with what unrelated effects of the same sizes would give, so a small `P` says
that this region has a covariance of its own. For many regions and pairs, correct it for the number of tests, for
example with Bonferroni's method. `COV_ALL` makes no assumption about the effects and is less precise where few variants matter. A `COV` that is far from it, compared with `SE_ALL`, points to a
region where the model may fail.

## Reading the results

**A covariance is not a shared variant.** Two different variants in LD, one for each trait, also give a covariance. The
closer the interval of `RG` is to 1 or -1, the better the signals of the two traits agree. To ask
whether one variant is behind both, fine-map the region
([`summit finemap`](Fine-mapping.md)).

**Assortative mating.** When people choose partners who resemble them in some traits, variants with effects on these traits become
correlated even between chromosomes. A variant of one trait then has a small association with the other, and
regions where only one of the traits has effects show a small covariance of the two. Statistics made with
`summit sumstats --loco` contain less of it, because the predictors
take out what the other chromosomes contribute ([Whole-genome predictors](Whole-genome-predictors.md)). Neither these nor the usual
statistics are free of it. A pattern of weak covariances of the same sign in most regions where one trait has strong signals is a reason to suspect it.
Population structure that the covariates miss acts in the same way.

**Summary statistics.** Those of `summit sumstats`, with or without `--pairs` and `--loco`, can be used
directly. The statistics of other programs work in the formats of [Input files](Input-files.md). A trait whose statistics are missing for more than half of
a region's variants has no result there. Fewer missing ones are filled in from the LD, with
noise like that of the others ([Methods](Methods.md)).

**Intervals in single regions.** The standard errors describe the average over regions with data like these. In a region with an effect too weak to
stand out, the heritability is often estimated near 0 with a small standard error, because most regions that look like it have none. Two signals in strong LD on the
two sides of a cut can be counted in one of the two regions when the data cannot tell them apart.

## Resources

The fit uses one core for each of `--threads`. Its time grows with the number of traits, and that for the
pairs is small. `--device cuda` runs the fits of the strong effects on a GPU ([GPUs](Installation.md#gpus)).

## Options

| Option | Meaning |
|---|---|
| `summit ldmatrix local` | |
| `--regions FILE` | regions with the columns `CHR`, `START` and `END`; the default is to cut where the LD is small |
| `--region-size MB` | typical length of a region without `--regions` (default 1) |
| `--regions-only` | write the cuts to `OUT.ldregions/regions.tsv` and stop |
| `--part K/N`, `--merge` | write one of N ranges of the regions; see whether all are there |
| `summit fit local` | |
| `--ld PREFIX` | the `--out` of `summit ldmatrix local` |
| `--sumstats FILE ...` | outputs of `summit sumstats`, or tables with one trait each |
| `--trait NAME` | the traits to use (default all) |
| `--reference-ld` | the LD comes from other people than the statistics |
| `--keep-ambiguous` | with `--reference-ld`, use A/T and C/G variants as their alleles are listed; the default leaves them out |
