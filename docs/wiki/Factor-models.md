# Factor models of genetic covariance

`summit fit factor` describes the genetic covariance matrix of several traits by a small number of factors. A
factor is a genetic component that several traits share. `summit sumstats factor` computes association
statistics for each factor from the summary statistics of the traits, and also those of one trait given others.
Neither command reads genotypes. The status is experimental. The method has been evaluated in simulations and
with the summary statistics of [five published analyses](#five-published-analyses).

The models are those of [Genomic SEM](https://doi.org/10.1038/s41562-019-0566-x). For each variant, SUMMIT also
reports whether its association with a factor remains when any single trait is left out.

## Example

```bash
summit sumstats --geno data/genome --pheno pheno.tsv --covar covar.tsv --out out/gwas
summit ldscore --geno data/genome --covar covar.tsv --out ld/genome
summit fit --matrix --write-model --sumstats out/gwas.sumstats --ldscores ld/genome --out out/matrix
summit fit factor --model out/matrix --factor lipid=ldl,apob,tg --factor size=bmi,waist,tg --out out/f
summit sumstats factor --model out/f --sumstats out/gwas.sumstats --out out/f_gwas
```

The third command estimates the genetic covariance matrix of all traits and saves it with its jackknife
replicates ([many traits](Heritability-and-genetic-correlation.md#many-traits)). The fourth fits two factors to
this matrix, and the fifth computes their association statistics. In both commands, `--model` names the output
of the command before. `summit fit factor` also accepts `--sumstats` and `--ldscores` in place of `--model` and
then estimates the matrix first.

The traits can come from different GWAS. All commands of the example accept several inputs after `--sumstats`,
which can be outputs of `summit sumstats` with all their traits, single traits of an output, and text tables.

```bash
summit fit factor --sumstats out/a.sumstats:ldl out/b.sumstats tg=tables/tg.txt.gz --ldscores ld/genome \
  --factor lipid=ldl,apob,tg --out out/lipid
```

A text table without `TRAIT=` has the name of its file as its trait name, without the extension.

If the GWAS have people in common, the noise of their statistics is correlated. By default, this correlation is
estimated from the summary statistics ([rg](Heritability-and-genetic-correlation.md#genetic-correlation)). When
its standard error is large, the P values of the factors are approximate, and the log reports standard errors
above 0.03. If the GWAS have no people in common, `--no-overlap` sets the correlation to 0 when the matrix is
estimated. Do not use it for two files computed from the same people.

## Model

The genetic value of each trait is modeled as a weighted sum of the factors and a component that is specific to
the trait. The weights are the loadings of the trait. The specific components of different traits are
uncorrelated, and the factors can be correlated with each other ([Methods](Methods.md#factor-models)).

- **Named factors.** `--factor NAME=TRAIT,...` lists the traits that load on a factor. The option is repeated
  for each factor, and a trait can load on several. `--uncorrelated` sets the correlations between the factors
  to 0.
- **Exploratory factors.** With `--factors N`, all traits load on all N factors. The factors are then rotated to
  give each trait large loadings on only a few of them. They are called `F1`, `F2` and so on.
- **Number of factors.** `--factors 1-4` compares the models with one to four factors and writes only the table
  of their fit. `GAIN` is the decrease in the prediction error when a factor is added, measured in blocks of the
  genome that were not used in the fit. One more factor is supported when `GAIN` is larger than twice its
  standard error `GAIN_SE`. `IMPROPER` lists the traits whose specific variance is estimated below 0. This
  occurs when the model has too many factors, or when two traits are nearly the same.
- **Two measures of one trait.** `--same TRAIT,TRAIT` allows two traits, such as systolic and diastolic blood
  pressure, to share a genetic component in addition to the factors. Without it, such a pair can form a factor
  of its own.

At least three traits are required, and traits that are on no named factor are not used. A trait is refused when
its heritability is less than 2 standard errors above 0, because its loadings are then undefined. The log
contains a warning when the heritability is less than 4 standard errors above 0.

## Output of the fit

| File | Contents |
|---|---|
| `OUT.factor.tsv` | heritability, loadings and specific component of each trait |
| `OUT.factor_rg.tsv` | genetic correlations between the factors |
| `OUT.factor_fit.tsv` | test of fit, residual genetic correlations and, with a range, the comparison of the numbers of factors |
| `OUT.factor_residuals.tsv` | genetic correlation of each pair of traits, its value under the model, and the difference with its standard error |
| `OUT.model.npz` | the model, for `summit sumstats factor` and [`summit report`](Reports.md) |

Loadings are standardized. If a factor is uncorrelated with the others, the loading of a trait on it is their
genetic correlation. `SPECIFIC` is the share of the heritability that no factor explains. Exploratory loadings
have no standard errors, because their values depend on the rotation.

In `OUT.factor_fit.tsv`, `CHI2` and `P` are the test of fit, `RESIDUAL_RMS` is the root mean square of the
residual genetic correlations, and `RESIDUAL_LARGEST` is the largest of them, for the traits in `RESIDUAL_PAIR`.
In large samples, the test also rejects models that differ little from the data. The residual genetic
correlations show how large the differences are and should be reported with the test.

`LARGEST_BLOCK` is the largest share that one jackknife block contributes to the variance of the heritability
estimate of a trait. When it is above about 0.1 with 200 blocks, the trait may have a locus with a very strong
effect, as LDL cholesterol does. The standard errors are then approximate, and the test of fit rejects too
often.

The fit takes seconds on one core. The association statistics of three factors from 13 traits and 450,000
variants take less than a minute.

## Association statistics of the factors

`OUT.sumstats` has the format of an output of [`summit sumstats`](Summary-statistics.md) with the factors as its
traits, and all commands that read summary statistics accept it. `--text` also writes one text table per factor.
The effects are per copy of `A1`, in units of the genetic standard deviation of the factor. If all inputs are
text tables, whose scale is not known, the effects are per standard deviation of the genotype. The tables have
three additional columns.

| Column | Meaning |
|---|---|
| `P_WITHOUT_ONE` | the largest P value for the factor when each trait is left out in turn, and 1 if the other traits do not determine the factor |
| `WITHOUT` | the trait whose omission gives this P value |
| `P_HETEROGENEITY` | P value of the test that the effects on the traits are proportional to their loadings |

`OUT.hits.tsv` lists the lead variant of each region with P < 5 × 10⁻⁸, together with the statistic of every
trait at this variant (`Z_TRAIT`) and the largest absolute statistic of the trait within 500 kb (`MAX_Z_TRAIT`).

The statistic of a factor is a weighted sum over all traits of the model. The weights depend on the loadings and
on the precision of the GWAS, and traits that do not load on the factor usually have small weights.
`summit fit --sumstats OUT.sumstats:FACTOR` estimates the heritability of this weighted sum, and the genetic
correlation of the factor with another trait is estimated as for traits of different GWAS.

**Association with a factor.** A variant with a strong effect on a single trait is also associated with the
factors of that trait, because the statistic of a factor is a sum over the traits. Such a variant has a large
`P_WITHOUT_ONE`. A small `P_WITHOUT_ONE` shows that at least two traits are associated with the variant, and we
recommend requiring `P_WITHOUT_ONE` < 5 × 10⁻⁸ for variants that are reported as associated with a factor. A
threshold corrected only for the number of regions in `OUT.hits.tsv` is too lenient, because these regions were
selected with a statistic that uses mostly the same traits ([Methods](Methods.md#factor-models)). Traits of a
`--same` pair are left out together.

![Statistics of two variants in four GWAS of atherosclerotic diseases, for their factor, and for the factor without coronary artery disease.](assets/factor-two-regions.png)

The two variants in this example have similar statistics for a factor of four atherosclerotic diseases
([data](#larger-gwas-of-the-other-diseases)). The left one is associated with all four diseases, and its
association with the factor remains without coronary artery disease. The right one is associated with coronary
artery disease only, and its association with the factor disappears without this GWAS.

**Heterogeneity.** A small `P_HETEROGENEITY` shows that the effects of the variant on the traits differ from
those of a variant that acts through the factors only. The test assumes that the LD is the same in all cohorts.

**Files.** `--sumstats` accepts the same inputs as in the [example](#example). The variants of the first input
are used, and the others are matched to them by name and alleles. A/T and C/G variants of different files are
excluded unless `--keep-ambiguous` is given. The correlation of the noise between GWAS with people in common is
read from the outputs of `summit sumstats` or, for text tables, from the model file. A variant without
statistics for some of the traits uses the others. If these do not determine a factor, the variant has no
statistic for it. When `--sumstats` contains both outputs of `summit sumstats` and text tables, variants that
are only in the text tables are left out. When a text table contains a variant name several times, only the row
with the largest N is used.

## One trait given others

```bash
summit sumstats factor --model out/matrix --adjust rest=waist,bmi --sumstats out/gwas.sumstats --out out/rest
```

Here `--model` names the genetic covariance matrix. `--adjust NAME=TRAIT,OTHER,...` computes the association
statistics of the part of a trait's genetic value that a linear regression on the genetic values of the other
traits does not explain. With two traits, this is
[GWAS-by-subtraction](https://doi.org/10.1038/s41588-020-00754-2). The log reports the regression coefficients
with their standard errors and the share of the heritability that remains.

The regression removes the average relation between the traits. A variant that affects only another trait is
associated with the remaining part, with the opposite sign when the genetic correlation is positive. The
statistics of the individual traits in `OUT.hits.tsv` show such variants.

## Interpretation

**Shared causal variants.** `P_WITHOUT_ONE` can also be small when two different causal variants in LD each
affect one trait. For lead variants of interest, the statistics of the factor without a trait
(`--leave-out TRAIT`) can be fine-mapped and compared with those of the trait
([`summit finemap`](Fine-mapping.md)).

**Assortative mating.** Assortative mating across traits causes genetic correlations between them, and therefore
factors, even when no variant affects more than one trait. A variant that affects one trait then also has a
small association with the others. Population structure that the covariates do not capture has a similar effect.

**Dependence on the data.** When the model does not hold exactly, the loadings depend on the sample sizes of the
traits, because entries of the matrix with smaller standard errors have more weight. The weights of the traits
in the association statistics also depend on the sample sizes and on the number of variants. They are recorded
in `OUT.sumstats/manifest.json` and printed by [`summit report`](Reports.md).

## Five published analyses

We repeated five published factor GWAS with public summary statistics and counted the regions in which no second
trait clearly supports the association with the factor. A region is counted as unsupported when `P_WITHOUT_ONE`
of its lead variant is above 0.05 divided by the number of regions. This threshold is more lenient than the
recommended one. A variant that acts through the factor can also be unsupported, because the GWAS of the other
traits may be too small to show its effect. The last column is the share of unsupported regions expected for
this reason alone. We computed it by simulating, for each region, a variant that acts only through the factor
and has the same factor statistic.

| Factor | Traits | Regions | Unsupported | Unsupported, expected |
|---|---|---|---|---|
| [Neuroticism](https://doi.org/10.1038/s41562-019-0566-x) | 12 questionnaire items | 73 | 0% | 0% |
| [Cognitive ability](https://doi.org/10.1038/s41562-020-00936-2) | 7 tests | 52 | 10% | 0% |
| [Metabolic syndrome](https://doi.org/10.1038/s41588-024-01933-1) | 7 traits | 991 | 14% | 3% |
| [Psychiatric disorders](https://doi.org/10.1038/s41562-019-0566-x) | 5 disorders | 125 | 50% | 32% |
| [Atherosclerotic disease](https://doi.org/10.1161/jaha.126.050689) | 4 diseases | 127 | 81% | 40% |

![The GWAS with the largest weight in each factor statistic, and the observed and expected shares of unsupported regions.](assets/factor-five-analyses.png)

The weight of a GWAS in the figure is its coefficient in the factor statistic, written as a weighted sum of z
statistics, as a percentage of the sum of all coefficients. The share of unsupported regions is large when one
GWAS has much more weight than the others. All unsupported regions of the psychiatric factor depend on
schizophrenia, and all those of the atherosclerotic factor depend on coronary artery disease. Over all variants,
the statistic of the psychiatric factor has a correlation of 0.91 with that of schizophrenia, and the statistic
of the atherosclerotic factor has a correlation of 0.88 with that of coronary artery disease.

The test of heterogeneity at P < 5 × 10⁻⁸ identifies none of the 63 unsupported regions of the psychiatric
factor and 4 of the 103 of the atherosclerotic factor, because its power also depends on the smaller GWAS. A
variant without significant heterogeneity can therefore still be associated with one trait only. For factors of
traits with very different sample sizes, `P_WITHOUT_ONE` should be reported for every region.

### Larger GWAS of the other diseases

An unsupported region may act on one disease only, or the GWAS of the other diseases may be too small. To
distinguish the two, we tested the regions of the last two factors again with larger GWAS of the other diseases.
For the psychiatric factor, these were GWAS of [bipolar disorder](https://doi.org/10.1038/s41586-024-08468-9),
[depression](https://doi.org/10.1016/j.cell.2024.12.002) and
[anxiety](https://doi.org/10.6084/m9.figshare.31389910), and we kept the loadings of the first analysis. The
lead variants of 113 of the 125 regions are present in all of these GWAS. For the atherosclerotic factor, we
used a GWAS of [peripheral vascular disease](https://doi.org/10.1126/science.adj1182) with 42,552 cases in place
of one with 7,307 cases. We used the published loadings of this factor, because the first analysis estimated a
loading above 1 for peripheral artery disease.

![Effects of the regions on the other diseases, relative to the effects expected through the factor.](assets/factor-larger-gwas.png)

In the figure, a region that acts on one disease only is near 0%, and a region that acts through the factor is
near 100%.

| Factor | Regions | Same direction | Relative effect (95% CI) | Supported | Supported, expected |
|---|---|---|---|---|---|
| Psychiatric disorders | 113 | 110 | 82% (75% to 90%) | 58% | 88% |
| Atherosclerotic disease | 127 | 120 | 45% (38% to 52%) | 27% | 92% |

The relative effect is the average effect on the other diseases, divided by the effect expected if the regions
act through the factor. The last two columns are the observed and expected shares of regions with clear support
of a second disease. Nearly all psychiatric regions affect the other disorders in the same direction, and 21 of
the 58 that were unsupported now have support. For these, the first GWAS were too small. The atherosclerotic
regions affect the other diseases less than half as strongly as the factor predicts, and only 19 of the 103 that
were unsupported now have support. Their association with the factor mainly reflects their effect on coronary
artery disease.

These averages depend on the loadings. When the loadings are estimated with the larger GWAS, the relative
effects are 65% and 42%. The loading of schizophrenia then decreases from 0.77 to 0.49, and depression and
anxiety have the largest loadings.

### Comparison with the published statistics

The published statistics are available for three of the factors. We counted the regions in both sets of
statistics with the same variants and the same rule, which requires 1 Mb between lead variants.

| Factor | Correlation of the statistics | Regions, published | Regions, SUMMIT |
|---|---|---|---|
| Cognitive ability | 0.99 | 26 | 47 |
| Metabolic syndrome | 0.93 | 758 | 774 |
| Psychiatric disorders | 0.96 | 104 | 113 |

Of the 104 regions in the published psychiatric statistics, 60% are unsupported. For cognitive ability, none of
the 26 published regions is unsupported. The number of published regions is smaller because Genomic SEM
estimates the loadings again with every variant, and its standard errors then include the uncertainty of the
scale of the factor. The scale is determined by the first trait in the list. With the matrix pattern test first,
which was measured in 11,356 people, Genomic SEM reproduces the published statistics from the same input files.
With verbal-numerical reasoning first, it finds 42 of the 47 regions. The test of SUMMIT does not include the
uncertainty of the scale, because a variant without an effect on the factor has no effect on any scale.

Our analyses differ from the published ones in several respects. We used HapMap3 variants outside the MHC, one
common factor in every analysis, and lead variants that are more than 500 kb apart and have statistics for all
traits. The published model of metabolic syndrome has three factors below a common one, which we replaced by
additional covariances (`--same`) within three pairs of traits. For peripheral artery disease and several traits
of metabolic syndrome, we used other public GWAS than the published analysis. For the psychiatric disorders, we
used the files of the Psychiatric Genomics Consortium, which may differ from the published inputs. With the
published loadings of the atherosclerotic factor, 84% of the regions are unsupported and 51% are expected to be.

## Options

| Option | Meaning |
|---|---|
| `summit fit factor` | |
| `--model PREFIX` | the genetic covariance matrix, as the `--out` of `summit fit --matrix --write-model` |
| `--sumstats FILE ...`, `--ldscores PATH` | in place of `--model`, summary statistics and LD scores to estimate the matrix from |
| `--no-overlap` | with `--sumstats`, the GWAS of different outputs or files have no people in common |
| `--trait NAME` | traits to use (default all) |
| `--factor NAME=TRAIT,...` | a factor and the traits that load on it; repeat for each factor |
| `--factors N`, `--factors N-M` | number of exploratory factors; a range compares the numbers |
| `--uncorrelated` | with `--factor`, no genetic correlation between the factors |
| `--same TRAIT,TRAIT` | two traits that share more than the factors; repeat for each pair |
| `summit sumstats factor` | |
| `--model PREFIX` | the factor model, as the `--out` of `summit fit factor`. With `--adjust`, the genetic covariance matrix |
| `--adjust NAME=TRAIT,OTHER,...` | compute the statistics of a trait given others in place of those of factors |
| `--sumstats FILE ...` | summary statistics of the traits, as outputs of `summit sumstats` or as `TRAIT=FILE` |
| `--leave-out TRAIT` | compute the statistics of the factors without this trait |
| `--keep-ambiguous` | use A/T and C/G variants of different files with their alleles as listed (excluded by default) |
| `--text` | also write a text table for each factor |
