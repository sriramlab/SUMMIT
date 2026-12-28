# Whole-genome predictors

Whole-genome predictors increase the power of a GWAS in the same people. `summit pgs loco` predicts every trait
from all variants together and saves the prediction of each chromosome separately. `summit sumstats --loco` then
tests the variants of a chromosome after subtracting from the trait what the other chromosomes predict, an
approach called leave one chromosome out (LOCO). This removes the variance that the predictors explain from the
noise of the tests. The status is experimental. The method has been evaluated in simulations only.

## Example

```bash
summit pgs loco --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --out pred/traits
summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv \
  --loco pred/traits --out gwas/traits
```

`pheno.tsv` has one column per trait and `covar.tsv` one per covariate, each after `FID IID`
([Input files](Input-files.md#covariates-contexts-and-phenotypes)). The second command writes two
outputs in one pass over the genotypes.

| Output | Contents | Use |
|---|---|---|
| `gwas/traits.loco.sumstats/` | tests of the traits after subtraction of the predictors, and the score tests of 0/1 traits | associations, clumping, fine-mapping |
| `gwas/traits.sumstats/` | the ordinary least-squares statistics | h² and rg with `summit fit` |

`summit fit` also reads `gwas/traits.loco.sumstats/`. The fit accounts for the variance that the predictors
removed and for the related pairs of `--pairs`, and its estimates have somewhat smaller standard errors than
those from `gwas/traits.sumstats/`. The two sets of estimates can differ. When the genetic values of different
chromosomes are correlated, as with assortative mating or population structure, the correlation adds to h². The
predictors remove a part of this contribution, which is larger for more accurate predictors. The estimates from
`gwas/traits.loco.sumstats/` are then lower and depend on the sample size
([Methods](Methods.md#whole-genome-predictors)). Report the estimates from `gwas/traits.sumstats/` unless this
difference is of interest.

[PCGC](Binary-traits-and-PCGC.md), the method for h² on the liability scale, does not read statistics computed
with predictors. Statistics that BOLT-LMM or REGENIE computed with their own predictors can be [scaled for
`summit fit`](Input-files.md#statistics-of-mixed-model-programs).

`summit sumstats gxe` accepts the same predictors for [G×E models](GxE-models.md#after-whole-genome-predictors).
The standard errors of G×E then fall by roughly the share of the trait's variance that the predictors explain.

## The predictors

Give both commands the same people, traits and covariates. The genotypes can differ. A few hundred thousand
common variants, such as those of an array, are sufficient for the predictors, which can then be used in the
tests of imputed or sequenced variants. `--variants FILE` reads a list of IDs, one per line. Without it, all
variants of `--geno` are used. Files with one chromosome each are given as `data/chr@`.

| Option | Meaning |
|---|---|
| `--geno`, `--pheno`, `--trait`, `--covar`, `--covariates`, `--categorical`, `--keep` | as in [`summit sumstats`](Summary-statistics.md#options) |
| `--variants FILE` | IDs of the variants to use |
| `--pairs FILE`, `--pairs auto` | related people ([below](#the-tests)) |
| `--device NAME` | device that computes the genotype products ([GPUs](Installation.md#gpus)) |
| `--passes N` | maximum number of passes over the genotypes (default 12). A fit stops earlier when its prediction does not improve further |
| `--block N` | number of variants updated together (default 1000) |
| `--seed N` | seed of the random signs with which the fit estimates each person's own contribution to their prediction (default 1) |

The memory grows with the number of people times the number of traits, and with the number of variants. The
command stops at the start if it would need more than `--memory-gib` or the free memory. Traits can then be
fitted in groups with `--trait`, one output each, and tested in the same groups.

`PREFIX.loco/` holds one value per person, trait and chromosome (`scores.npy`), the people (`people.tsv`) and
the record of the fit (`manifest.json`), with the heritability used for each trait and the share of its variance
that the variants predict without each person's own value. These are participant-level data, and SUMMIT makes
the directory readable by its owner only. `summit report PREFIX.loco` prints the aggregate values.

The fit is a Bayesian regression on all variants ([Methods](Methods.md#whole-genome-predictors)). Every trait is
fitted twice in the same passes, once with effects of similar size and once with effects of very different
sizes, and the two predictions are combined with the weights that predict the trait best. The combination is
suited to traits with many small effects and to traits with a few large ones. No cross-validation folds are
needed, because the fit estimates how much each person's own trait value contributes to their prediction and
subtracts that part.

## The tests

**Quantitative traits.** The tests of chromosome c regress the trait on the predictions of every trait in
`PREFIX.loco` from the other chromosomes, along with the covariates. A trait that is genetically correlated with
the one tested, and is measured in more people or is more heritable, therefore increases the power. Include all
such traits in `summit pgs loco`. A trait with fewer than 100 people for each trait in `PREFIX.loco` uses only
its own predictor. People who share the trait's most common value are not counted in this rule. `BETA` is on the
scale of the trait.

**0/1 traits.** With the keyword `binary`, the logistic model of the [score
test](Summary-statistics.md#binary-traits) has the predictor and its square as fixed terms. In the rule above,
the number of people is replaced by the number of cases, or of controls when they are fewer. The predictors
themselves are fitted to the 0/1 values.

**Chromosomes.** The names of PLINK 1 and PLINK 2 for the sex chromosomes are treated as the same (23 and X, 24
and Y, 26 and MT), and tests on X also leave out the predictions of the regions that X shares with Y (25, XY,
PAR1 and PAR2). SUMMIT writes a warning when a tested chromosome is not in `PREFIX.loco`. Its variants are then
tested after subtraction of the predictions of all chromosomes in `PREFIX.loco`.

**Related people.** With relatives in the sample, give `summit pgs loco` the option `--pairs`, as a table of the
related pairs or as `auto` to find them from the genotypes ([Related individuals](Related-individuals.md)). The
prediction of a person then does not use the trait values of the person's relatives, and
`summit sumstats --loco` corrects its tests for the same pairs and weights relatives for more power. Without
`--pairs`, the P values are too small, more so than in a GWAS without predictors, because a relative's trait
value introduces the effect of the tested variant into the prediction. In simulated families of two parents and
two children, the mean chi-square of variants without an effect was 1.47 without `--pairs` and 1.00 with it.

```bash
summit pgs loco --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --pairs auto --out pred/traits
summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --loco pred/traits --out gwas/traits
```

**Gain in power.** The gain in power for a variant on chromosome c is about `1 / (1 - R²)` in its chi-square
statistic, where R² is the share of the variance that the other chromosomes predict.
`summit report PREFIX.loco.sumstats` prints the smallest and largest share among the traits, and `manifest.json`
contains the share for every trait and chromosome.

The gain is small for a trait measured in few people, unless a few variants explain much of its variance. With
some thousands of people and a polygenic trait, R² is below 0.02. With a few hundred people, use the ordinary
tests, because the predictors then add almost no power, and in simulations the mean chi-square of variants
without an effect was up to 0.7% too high.
