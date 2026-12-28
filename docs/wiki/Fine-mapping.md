# `summit finemap`

`summit finemap` estimates which variants of a region cause its associations. It reports for each variant a
posterior inclusion probability (PIP), the probability that the variant has one of the large effects of the
region, and for each large effect a 95% credible set, the smallest set of variants that contains the variant
with the effect with probability 0.95. The model is the sum of single effects
([SuSiE](https://doi.org/10.1111/rssb.12388)). The status is experimental. The method has been evaluated in
simulations only.

## Example

```bash
summit ldmatrix --geno data/chr6 --region 6:25000000-27000000 \
  --pheno pheno.tsv --trait ldl --covar covar.tsv --out fm/region1
summit fit --sumstats out/gwas.sumstats:ldl --ldscores ld/baseline \
  --annot annot/baseline.@.annot.gz --write-jack --out h2/fit
summit finemap --ld fm/region1 --prior h2/fit.ldl.jack \
  --annot annot/baseline.@.annot.gz --out fm/region1
```

The first command writes the LD matrix of the region and the association statistics of the same people ([`summit
ldmatrix`](LD-matrices.md)), from the genotypes of chromosome 6, the phenotypes and the covariates. The second
is the heritability fit of the trait over the genome, which has to be run only once for all regions. It reads
the genome-wide GWAS of the same people ([`summit sumstats`](Summary-statistics.md)), here `out/gwas.sumstats`,
the LD scores of the SNP classes ([`summit ldscore`](LD-scores.md)), here `ld/baseline`, and the annotation
files that define the classes, one per chromosome, with `@` for the chromosome number ([Input
files](Input-files.md#ld-scores-and-annotations)). The last command fits the region.

## The heritability fit as a prior

`--prior` and `--annot` are optional. Without them every variant has the same prior probability of a large
effect. With them the fit uses the genome-wide heritability in two ways.

- Variants in SNP classes with more heritability have a higher prior probability of a large effect. The
  enrichments are estimated from the rest of the genome, because the jackknife blocks that overlap the region
  are left out, and they are shrunk toward 1 according to their uncertainty. The prior probability of a variant
  is at least 0.05 of the average. The column `PIP_FLAT` contains the PIPs under equal prior probabilities.
- Every variant also has a small effect, with the variance that the heritability predicts for it. One factor,
  estimated from the region, scales these variances. Without small effects in the model, many small effects can
  be fitted as a few large ones in a large GWAS. In simulations with 20,000 people and small effects at the
  predicted level, all 92 credible sets of the model with small effects contained a causal variant, and 88% of
  the sets of the model without them did. `--background off` leaves the small effects out.

The SNP classes have to be those of the LD scores of the fit. A fit with one class needs no `--annot`. Every
variant then has the same prior probability, and the small effects are included. A variant that `--annot` does
not list has the average prior probability, and the command prints a warning. Keep the log of the heritability
fit beside its `.jack` file, because the positions of the jackknife blocks are read from it.

## The people of the LD matrix

The LD matrix should come from the people of the GWAS. The statistics of
`summit ldmatrix --pheno` are used by default, and `--sumstats` replaces them with
others of the same people, such as a `summit sumstats` output. The command stops when
the sample sizes differ by more than 1%, or when the statistics disagree with those of
the matrix's own people.

Statistics made with `summit sumstats --pairs` ([Related individuals](Related-individuals.md)) or `--loco`
([Whole-genome predictors](Whole-genome-predictors.md)) work with the same matrix. They record the increase in
noise due to the relatives and the share of the trait's variance that the predictors remove, and the command
accounts for both. Because the predictors of `--loco` leave out the chromosome of the region, its signals are
not reduced, and the smaller noise gives smaller credible sets.

Use `--reference-ld` for a matrix from other people, for example a reference panel or the output of `summit
ldmatrix admixed --error-variance`. The region is then fitted twice. The second fit raises the residual variance
by the amount that errors in the matrix add, given the effects of the first fit, and small effects are left out.
If this amount is larger than the noise itself, the command reports a single effect, which does not use the LD
matrix.

## Diagnostics

The command also reports a single effect, with a message, when nearly identical variants have contradictory
statistics. This happens when the alleles of a variant are swapped or the matrix comes from other people. It
stops when the fitted residual variance exceeds 1.01. It warns when the strongest variant of a credible set lies
within 50 kb of the end of the region. It also warns when the variants explain more than 10% of the variance
together and more than four times what any of them explains alone. This can be due to many independent signals,
for example near the gene of a protein, to swapped alleles or to a matrix from other people. `OUT.finemap.json`
records these diagnostics, and `summit report OUT.finemap.json` prints them.

Missing genotype calls are replaced by the mean of the called genotypes, both in the LD matrix and in the
statistics. Near a signal with |z| of 50 or more, a few tenths of a percent of missing calls can therefore
produce a separate signal when they fall mostly on one haplotype. Before relying on a second or later signal at
such a locus, test its lead variant together with the other lead variants in the people who have every call, for
example with `plink2 --glm --condition-list`.

All variants of the matrix are used in the fit. The command warns when the strongest variant of
a credible set has fewer than 20 minor alleles, because the statistic of a variant with so few
carriers can be far from normal. For 0/1 traits it counts the minor alleles expected in the
smaller of the two groups, and effects are on the scale of the linear regression. It also warns
when variants of the matrix have no statistic in `--sumstats`, since their signals would be
attributed to the variants correlated with them. When some variants were measured in many fewer
people than their missing calls explain, the command reports a single effect.

## Output

| File | Contents |
|---|---|
| `OUT.pip.tsv` | one row per trait and variant, with the minor-allele count (`MAC`, empty with `--reference-ld`), `PIP`, `PIP_FLAT`, the number of its credible set (`SET`, 0 for none), and the posterior mean and standard deviation of its effect |
| `OUT.credible_sets.tsv` | one row per credible set, with its strongest variant, size, position, coverage, the smallest correlation between two members (`PURITY`) and the log10 Bayes factor of the effect |
| `OUT.finemap.json` | the model, and the diagnostics with their results |

`EFFECT` is in standard deviations of the trait per standard deviation of the genotype after adjustment for the
covariates. `BETA` is per copy of the counted allele, in the units of the summary statistics.

The model allows for more effects than a region needs. An effect that no variant supports spreads its
probability over the whole region, about one part in the number of variants for each. In a polygenic trait this
adds up to a small PIP at every variant, and the sum of the PIPs is close to the number of effects allowed. The
number of signals should therefore be taken from the credible sets and from `effects` in `OUT.finemap.json`,
which counts the effects that the data support.

## Options

| Option | Meaning |
|---|---|
| `--ld PREFIX` | the `--out` of `summit ldmatrix` |
| `--sumstats FILE` | statistics to use instead of those beside the matrix |
| `--trait NAME` | the traits to fit (default all) |
| `--reference-ld` | the matrix comes from other people than `--sumstats` |
| `--prior FILE` | `OUT.TRAIT.jack` of `summit fit --write-jack`; one per trait |
| `--annot FILE` | the SNP classes of the LD scores of `--prior` |
| `--effects L` | largest number of effects to start with (default 10), doubled up to 40 as long as the data support every effect |
| `--coverage`, `--purity` | probability of a credible set (default 0.95) and the smallest correlation between two of its members (default 0.5) |
| `--background off` | no small effects |
| `--device` | `cpu` (default), `cuda` or `auto` ([GPUs](Installation.md#gpus)) |
