# Factor models of genetic covariance

`summit fit factor` describes the genetic covariance matrix of several traits by a small number of factors,
which are genetic components that several traits share. `summit sumstats factor` then computes association
statistics for each factor from the summary statistics of the traits. It can also compute the statistics of one
trait given others. Neither command reads genotypes. The status is experimental. The method has been evaluated
in simulations and with the summary statistics of [five published analyses](#five-published-analyses).

These commands are not yet part of a numbered version and need an
[installation from source](Installation.md#install-from-source).

The approach is that of [Genomic SEM](https://doi.org/10.1038/s41562-019-0566-x). For each variant, SUMMIT also
reports whether its association with a factor remains when any single trait is left out.

## Example

```bash
summit sumstats --geno data/genome --pheno pheno.tsv --covar covar.tsv --out out/gwas
summit ldscore --geno data/genome --covar covar.tsv --out ld/genome
summit fit --matrix --write-model --sumstats out/gwas.sumstats --ldscores ld/genome --out out/matrix
summit fit factor --model out/matrix.model.npz --factor lipid=ldl,apob,tg --factor size=bmi,waist,tg --out out/f
summit sumstats factor --factor out/f --sumstats out/gwas.sumstats --out out/f_gwas
```

The third command estimates the genetic covariance matrix of all traits and saves it with its jackknife
replicates ([many traits](Heritability-and-genetic-correlation.md#many-traits)). The fourth fits two factors to
this matrix, and the fifth computes their association statistics. `summit fit factor` also accepts `--sumstats`
and `--ldscores` in place of `--model` and then estimates the matrix first.

The traits can come from different GWAS. The noise of traits from different files is correlated when the GWAS
have people in common. By default, this correlation is estimated from the summary statistics
([rg](Heritability-and-genetic-correlation.md#genetic-correlation)). The P values of the factors are approximate
when its standard error is large, and the log reports standard errors above 0.03. If the GWAS have no people in
common, give `--no-overlap` when the matrix is estimated, which sets the correlation to 0. This option is wrong
for two files made from the same people.

## Model

The genetic value of each trait is modeled as a weighted sum of the factors and a component that is specific to
the trait. The weights are the loadings. The specific components of different traits are uncorrelated, and the
factors can be correlated with each other ([Methods](Methods.md#factor-models)).

- **Named factors.** `--factor NAME=TRAIT,...` lists the traits that load on a factor. The option is repeated for
  each factor, and a trait can load on several. `--uncorrelated` sets the correlations between the factors to 0.
- **Exploratory factors.** With `--factors N`, all traits load on all N factors. The factors are then rotated so
  that each trait has large loadings on few of them. They are called `F1`, `F2` and so on.
- **Number of factors.** `--factors 1-4` compares the models with one to four factors and writes only the table
  of their fit. The column `GAIN` is the decrease in prediction error for blocks of the genome that were not used
  in the fit. One more factor is supported when `GAIN` exceeds twice its standard error `GAIN_SE`. The column
  `IMPROPER` lists the traits whose specific variance is estimated below 0. This occurs when the model has too
  many factors, or when two traits are nearly the same (`--same`).
- **Two measures of one trait.** `--same TRAIT,TRAIT` allows two traits to share more than the factors, as
  systolic and diastolic blood pressure do. Without it, such a pair can form a factor of its own.

At least three traits are required, and traits that are on no named factor are not used. A trait is refused when
its heritability is less than 2 standard errors above 0, because its loadings are then undefined, and a warning
is given below 4 standard errors.

## Output of the fit

| File | Contents |
|---|---|
| `OUT.factor.tsv` | heritability, loadings and specific component of each trait |
| `OUT.factor_rg.tsv` | genetic correlations between the factors |
| `OUT.factor_fit.tsv` | test of fit, residual genetic correlations and, with a range, the comparison of the numbers of factors |
| `OUT.factor_residuals.tsv` | genetic correlation of each pair of traits, its value under the model, and the difference with its standard error |
| `OUT.model.npz` | the model, for `summit sumstats factor` and [`summit report`](Reports.md) |

Loadings are standardized. The loading of a trait on a factor that is uncorrelated with the others is the
genetic correlation of the trait with the factor, and `SPECIFIC` is the share of the heritability that no factor
explains. Exploratory loadings have no standard errors, because their values depend on the rotation.

`LARGEST_BLOCK` is the largest share that one jackknife block contributes to the variance of the heritability
estimate. When it is above about 0.1 with 200 blocks, the trait may have a locus with a very strong effect. The
standard errors are then approximate, and the P value of the test of fit is too often small. This occurs for
traits such as LDL cholesterol. In large samples, the test also rejects models that differ little from the data.
The residual genetic correlations show the size of the misfit, and they should be reported with the test.

The fit uses one core and takes seconds. The association statistics of three factors from 13 traits and
450,000 variants take less than a minute.

## Association statistics of the factors

`OUT.sumstats` is an output of [`summit sumstats`](Summary-statistics.md) with the factors as its traits, and
all commands that read summary statistics accept it. `--text` also writes one text table per factor. The effects
are per copy of `A1`, in units of the genetic standard deviation of the factor. If all inputs are text tables,
whose scale is not known, the effects are per standard deviation of the genotype. The tables have three
additional columns.

| Column | Meaning |
|---|---|
| `P_WITHOUT_ONE` | the largest P value for the factor when each trait is left out in turn, and 1 if the other traits do not determine the factor |
| `WITHOUT` | the trait whose omission gives this P value |
| `P_HETEROGENEITY` | P value of the test that the effects on the traits are proportional to their loadings |

`OUT.hits.tsv` lists the lead variant of each region with P < 5 × 10⁻⁸, together with the statistic of every
trait at this variant (`Z_TRAIT`) and the largest absolute statistic of the trait within 500 kb (`MAX_Z_TRAIT`).

**Association with a factor.** A variant with a strong effect on a single trait is also associated with the
factors of that trait, because the statistic of a factor is a weighted sum over its traits. Such a variant has a
large `P_WITHOUT_ONE`. A small `P_WITHOUT_ONE` shows that at least two traits are associated with the variant,
and we recommend requiring `P_WITHOUT_ONE` < 5 × 10⁻⁸ for variants that are reported as associated with a
factor. A correction for only the number of regions in `OUT.hits.tsv` is too lenient, because these regions
were selected with a statistic that uses mostly the same traits
([Methods](Methods.md#factor-models)). Traits of a `--same` pair are left out together.

**Heterogeneity.** A small `P_HETEROGENEITY` shows that the effects of the variant on the traits differ from
those expected if it acted through the factors only. The test assumes that the LD is the same in all cohorts.

**Files.** `--sumstats` accepts one output of `summit sumstats` or several, and text tables as `TRAIT=FILE`. The
variants of the first file are used, and the others are matched to them by name and alleles. A/T and C/G
variants of different files are excluded unless `--keep-ambiguous` is given. The correlation of the noise
between GWAS with people in common is read from the outputs of `summit sumstats` or, for text tables, from the
model file. A variant without statistics for some of the traits uses the others. If these do not determine a
factor, the variant has no statistic for it. When `--sumstats` contains both outputs of `summit sumstats` and
text tables, variants that are only in the text tables are left out. When a text table contains a variant name
several times, only the row with the largest N is used.

## Five published analyses

We repeated five published factor GWAS with public summary statistics and counted the regions in which no second
trait clearly supports the association with the factor. A region is counted as unsupported when `P_WITHOUT_ONE`
of its lead variant is above 0.05 divided by the number of regions. This can also happen to a variant that acts
through the factor, because the GWAS of the other traits may be too small to show its effect. The last column is
the share of unsupported regions expected for this reason alone. We computed it by simulating, for each region,
a variant that acts only through the factor and has the same factor statistic.

| Factor | Traits | Regions | Unsupported | Expected |
|---|---|---|---|---|
| [Neuroticism](https://doi.org/10.1038/s41562-019-0566-x) | 12 questionnaire items | 73 | 0% | 0% |
| [Cognitive ability](https://doi.org/10.1038/s41562-020-00936-2) | 7 tests | 52 | 10% | 0% |
| [Metabolic syndrome](https://doi.org/10.1038/s41588-024-01933-1) | 7 traits | 991 | 14% | 5% |
| [Psychiatric disorders](https://doi.org/10.1038/s41562-019-0566-x) | 5 disorders | 125 | 50% | 29% |
| [Atherosclerotic disease](https://doi.org/10.1161/jaha.126.050689) | 4 diseases | 127 | 81% | 34% |

The share is large when one GWAS has much more power than the others. All unsupported regions of the psychiatric
factor depend on schizophrenia, and all those of the atherosclerotic factor depend on coronary artery disease.
These regions are associated with that disease, and the data do not show whether they act through the factor.
The test of heterogeneity at P < 5 × 10⁻⁸ identifies none of the 63 unsupported regions of the psychiatric
factor and 4 of the 103 of the atherosclerotic factor, because it also depends on the power of the smaller GWAS.
A variant without significant heterogeneity can therefore still be associated with one trait only. For factors
of traits with very different sample sizes, `P_WITHOUT_ONE` should be reported for every region.

The results are not exact repetitions of the published ones. We used HapMap3 variants outside the MHC, one
common factor in every analysis, and lead variants that are more than 500 kb apart and have statistics for all
traits. For metabolic syndrome, the published model has three factors below a common one, which we replaced by
additional covariances (`--same`) within three pairs of traits, and each trait was left out by itself. For
peripheral artery disease and several traits of metabolic syndrome, we used another public GWAS than the
published analysis, and for the psychiatric disorders the files of the Psychiatric Genomics Consortium, which
may differ from the published inputs. With the published loadings, the expected share for the atherosclerotic
factor is 48% and the unsupported share 84%. For cognitive ability, the published factor GWAS is available. Its
statistics have a correlation of 0.99 with ours, and none of its 26 regions is unsupported. We find more regions
because our statistics are larger at strong loci.

## One trait given others

```bash
summit sumstats factor --model out/matrix.model.npz --adjust rest=waist,bmi --sumstats out/gwas.sumstats --out out/rest
```

`--adjust NAME=TRAIT,OTHER,...` computes the association statistics of the part of a trait's genetic value that
a linear regression on the genetic values of the other traits does not explain. With two traits, this is
[GWAS-by-subtraction](https://doi.org/10.1038/s41588-020-00754-2). The log reports the regression coefficients
with their standard errors and the share of the heritability that remains.

The regression removes the average relation between the traits. A variant with an effect on another trait only
is associated with the remaining part, with the opposite sign when the genetic correlation is positive. Such
variants can be recognized by the statistics of the individual traits in `OUT.hits.tsv`.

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

## Options

| Option | Meaning |
|---|---|
| `summit fit factor` | |
| `--model FILE` | the genetic covariance matrix from `summit fit --matrix --write-model` |
| `--sumstats FILE ...`, `--ldscores PATH` | in place of `--model`, summary statistics and LD scores to estimate the matrix from |
| `--no-overlap` | with `--sumstats`, the GWAS of different outputs or files have no people in common |
| `--trait NAME` | traits to use (default all) |
| `--factor NAME=TRAIT,...` | a factor and the traits that load on it; repeat for each factor |
| `--factors N`, `--factors N-M` | number of exploratory factors; a range compares the numbers |
| `--uncorrelated` | with `--factor`, no genetic correlation between the factors |
| `--same TRAIT,TRAIT` | two traits that share more than the factors; repeat for each pair |
| `summit sumstats factor` | |
| `--factor PREFIX` | the `--out` of `summit fit factor` |
| `--model FILE`, `--adjust NAME=TRAIT,OTHER,...` | in place of `--factor`, the statistics of a trait given others |
| `--sumstats FILE ...` | summary statistics of the traits, as outputs of `summit sumstats` or as `TRAIT=FILE` |
| `--leave-out TRAIT` | compute the statistics of the factors without this trait |
| `--keep-ambiguous` | use A/T and C/G variants of different files with their alleles as listed (excluded by default) |
| `--text` | also write a text table for each factor |
