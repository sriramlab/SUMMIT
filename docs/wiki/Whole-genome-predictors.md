# Whole-genome predictors

Whole-genome predictors give a GWAS more power in the same people. `summit pgs loco` predicts every trait
from all variants at once and keeps the prediction of each chromosome apart. `summit sumstats --loco` then
tests the variants of a chromosome on the trait less what the other chromosomes predict, an approach called
leave one chromosome out (LOCO). The variance that the predictors explain is no longer noise in the tests.
The status is experimental.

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
| `gwas/traits.loco.sumstats/` | tests on the traits less the predictors, and the score tests of 0/1 traits | associations, clumping, fine-mapping |
| `gwas/traits.sumstats/` | the ordinary least-squares statistics | h² and rg with `summit fit` |

`summit fit` also reads `gwas/traits.loco.sumstats/`. It allows for the variance that the predictors took out and for the related
pairs of `--pairs`, and its estimates have somewhat smaller standard errors than those from `gwas/traits.sumstats/`. The two can
differ. When the genetic values of different chromosomes are correlated, as with assortative mating or population structure, the
correlation adds to h². The predictors take part of this out, and better predictors take out more. The estimates from
`gwas/traits.loco.sumstats/` are then lower and depend on the size of the sample ([Methods](Methods.md#whole-genome-predictors)).
Report the estimates from `gwas/traits.sumstats/` unless this difference is the question.

[PCGC](Binary-traits-and-PCGC.md), the method for h² on the liability scale, does not read statistics made with predictors. The
statistics that BOLT-LMM or REGENIE made with predictors of their own can be
[scaled for `summit fit`](Input-files.md#statistics-of-mixed-model-programs).

`summit sumstats gxe` takes the same predictors for [G×E models](GxE-models.md#after-whole-genome-predictors). The standard errors of
G×E then fall by roughly the share of the trait's variance that the predictors explain.

## The predictors

Give both commands the same people, traits and covariates. The genotypes can differ. A few hundred thousand
common variants, such as those of an array, are enough for the predictors, which can then serve the tests of
imputed or sequenced variants. `--variants FILE` takes a list of IDs, one per line. All variants of `--geno` are
used without it. Files with one chromosome each are given as `data/chr@`.

| Option | Meaning |
|---|---|
| `--geno`, `--pheno`, `--trait`, `--covar`, `--covariates`, `--categorical`, `--keep` | as in [`summit sumstats`](Summary-statistics.md#options) |
| `--variants FILE` | IDs of the variants to use |
| `--pairs FILE`, `--pairs auto` | related people ([below](#the-tests)) |
| `--device NAME` | where the genotype products run ([GPUs](Installation.md#gpus)) |
| `--passes N` | most passes over the genotypes (default 12). A fit stops earlier, when its prediction no longer improves |
| `--block N` | variants updated together (default 1000) |
| `--seed N` | seed of the random signs with which the fit measures each person's own contribution to their prediction (default 1) |

The memory grows with people times traits, and with the number of variants. The command stops at the start when it would need more
than `--memory-gib` or the free memory. Traits can then be fitted in groups with `--trait`, one output each, and tested in the same groups.

`PREFIX.loco/` holds one value per person, trait and chromosome (`scores.npy`), the people (`people.tsv`) and
the record of the fit (`manifest.json`), with the heritability used for each trait and the share of its variance
that the variants predict once each person's own value is taken out. These are participant-level data, and SUMMIT makes the
directory readable by its owner only. `summit report PREFIX.loco` prints the aggregate figures.

The fit is a Bayesian regression on all variants ([Methods](Methods.md#whole-genome-predictors)). Every trait is fitted twice in the same
passes, once with effects of similar size and once with effects of very different sizes, and the two predictions are combined with
the weights that predict the trait best. This suits traits with many small effects and traits with a few large ones.
No cross-validation folds are needed, because the fit measures how
much each person's own trait value contributes to their prediction and takes that part out.

## The tests

**Quantitative traits.** The tests of chromosome c regress the trait on the predictions of every trait in `PREFIX.loco` from
the other chromosomes, along with the covariates. A trait that is genetically correlated with the one tested, and
is measured in more people or is more heritable, thus adds to the power. Give `summit pgs loco` all such traits. A trait
with fewer than 100 people for each trait in `PREFIX.loco` uses only its own predictor. People who share the trait's most common value do
not count in this rule. `BETA` keeps the scale of the trait.

**0/1 traits.** With the keyword `binary`, the logistic model of the [score test](Summary-statistics.md#binary-traits) has the
predictor and its square as fixed terms. The number of cases, or of controls when they are fewer, takes the place of the number of
people in the rule above. The predictors themselves are fitted to the 0/1 values.

**Chromosomes.** The names of PLINK 1 and PLINK 2 for the sex chromosomes are taken as the same (23 and X, 24 and Y, 26 and MT),
and tests on X also leave out the regions that X shares with Y (25, XY, PAR1 and PAR2). A warning names a tested chromosome that
is not in `PREFIX.loco`. Its variants are tested less the predictions of all chromosomes there.

**Related people.** With relatives in the sample, give `summit pgs loco` the option `--pairs`, as a table of the related pairs or
as `auto` to find them from the genotypes ([Related individuals](Related-individuals.md)). The prediction of a person then leaves
out the trait values of the person's relatives, and `summit sumstats --loco` corrects its tests for the same pairs and weights
relatives for more power. Without `--pairs` the P values are too small, more so than in a GWAS without predictors, because a
relative's trait value carries the effect of the tested variant into the prediction. In simulated families of two parents and two
children, the mean chi-square of variants without an effect was 1.47 without `--pairs` and 1.00 with it.

```bash
summit pgs loco --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --pairs auto --out pred/traits
summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --loco pred/traits --out gwas/traits
```

**What to expect.** The gain in power for a variant on chromosome c is about `1 / (1 - R²)` in its chi-square
statistic, where R² is the share of the variance that the other chromosomes predict. `summit report PREFIX.loco.sumstats` prints
the smallest and largest share among the traits, and `manifest.json` has that of every trait and chromosome.

A trait measured in few people gains little, unless a few variants explain much of it. With some thousands of people and a polygenic trait,
R² is below 0.02. With a few hundred, use the ordinary tests. The predictors then add almost nothing, and in simulations the mean
chi-square of variants without an effect was up to 0.7% too high.
