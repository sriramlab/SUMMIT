# Binary traits

The keyword `binary` analyzes traits coded 0 for controls and 1 for cases,
in two kinds of analysis. The first is a GWAS of each 0/1 trait, with a
logistic score test for association and linear-probability estimates for
heritability and genetic correlation on the observed 0/1 scale. The second
is PCGC (phenotype-correlation genotype-correlation regression), which
estimates SNP heritability on the liability scale from individual genotypes.
The liability is a latent normal variable, and a person is a case when it
exceeds the threshold set by the population prevalence K. PCGC accounts for
case–control sampling and for each person's disease risk given covariates.

| Command | Makes | Status |
|---|---|---|
| `summit sumstats binary` | GWAS of 0/1 traits: score tests, saddlepoint P values, Firth estimates and linear-probability estimates | experimental |
| `summit fit binary` | liability-scale SNP heritability by PCGC, from genotypes or from saved moments | validated |
| `summit fit binary gxe` | liability-scale G×E variance components by PCGC | experimental |
| `summit ldscore binary` | joint reference and trait moments for a pair of traits | experimental |
| `summit fit binary --step cross` | liability-scale genetic covariance of the pair | experimental |

[Home](Home.md#keywords-options-and-status) explains the status words. The
logistic GWAS was compared with regenie on synthetic data and has not been
checked on real data. The G×E and cross-trait PCGC analyses have been checked
in simulations only.

## GWAS of 0/1 traits

`summit sumstats binary` computes the summary statistics of every trait in a
phenotype table in one pass over PLINK 1 genotypes. Each 0/1 trait gets a
logistic score test, with saddlepoint P values and Firth-penalized estimates
for the strongest associations. Every trait, including a 0/1 trait, also gets
the least-squares estimates of a quantitative trait. For a 0/1 trait these
are linear-probability estimates.
[Summary statistics](Summary-statistics.md#binary-traits) describes the
tests, their options and defaults, the output columns and what has been
compared, and [Benchmarks](Benchmarks.md) compares the speed with plink2 and
regenie.

```bash
summit sumstats binary --geno data/chr1-22 --pheno diseases.tsv \
  --covar covar.tsv --out gwas/diseases
summit fit --sumstats gwas/diseases.sumstats:t2d --ldscores ld/ref --out fits/t2d
```

`diseases.tsv` has `FID`, `IID` and one 0/1 column per disease, and
`covar.tsv` has `FID`, `IID` and the covariates. The second command estimates
SNP heritability from the linear-probability estimates of the trait `t2d`
([Heritability and genetic correlation](Heritability-and-genetic-correlation.md)).
This heritability is on the observed 0/1 scale. It depends on the fraction of
cases in the sample, and `summit fit` has no option to convert it to the
liability scale. PCGC, below, estimates the liability-scale heritability
directly.

## Liability-scale heritability by PCGC

PCGC needs individual genotypes and 0/1 phenotypes. It computes two sets of
moments together. The reference moments are LD scores of the study genotypes,
weighted by each person's risk. The trait moments are products of the
genotypes with each person's case–control residual. Ordinary GWAS estimates
and ordinary LD scores cannot replace them.

### Inputs

| Input | Option | Contents |
|---|---|---|
| genotypes | `--geno` | a BED or biallelic diploid PGEN prefix ([Input files](Input-files.md#genotypes)) |
| people | `--pheno` | a table with `FID`, `IID`, a column named `Y` holding 0 for controls and 1 for cases, and the columns of the risk model |
| risk model | `--binary-covariates` or `--binary-risk-column` | numeric columns of the `--pheno` table that predict disease risk, or one column of supplied population risks |
| prevalence | `--binary-prevalence` | the population prevalence K |
| population scale | `--binary-scale` | the population mean and inverse SD of each SNP ([below](#the-population-genotype-scale)) |
| annotation | `--annot` (optional) | `SNP` and nonnegative weight columns, which may overlap |

The sample case fraction P is computed from Y. Each `--pheno` table holds
one trait. A second disease needs its own table and its own run. The
table selects the analyzed people. IDs and SNPs must be unique, and missing
phenotypes, risks or selected covariates are rejected. Encode categorical
covariates numerically and omit an intercept column, because the risk model
includes one.

The annotation table has every genotype SNP exactly once. Its columns `CHR`,
`BP`, `POS` and `CM`, when present, are read as positions and not as
weights. An annotation file in the layout of `summit ldscore`
([Input files](Input-files.md#ld-scores-and-annotations)) therefore works
unchanged, and a file with no weight column besides these is refused.
Without `--annot`, SUMMIT fits one component over all SNPs.

### The population genotype scale

PCGC standardizes each SNP by its mean and SD in the population that the
prevalence describes. A case–control sample overrepresents cases, and its
own allele frequencies differ from those of the population. `--binary-scale`
reads a table with exactly the columns `SNP A1 A2 MEAN INV_SD`, one row per
genotype SNP. Rows are matched to the genotypes by `SNP`. A1 must be the
allele that the genotype reader counts, which is A1 of the `.bim` file for
BED and REF for PGEN, and A2 the other allele. For a population frequency f
of A1, `MEAN` is 2f and `INV_SD` is 1/√(2f(1 − f)).

No SUMMIT command writes this table. Compute the frequencies in a sample that
represents the population without selection on the disease. This can be the
whole cohort from which the cases and controls were drawn, or a reference
panel of the same ancestry. With plink2 and the study's `.bim` file, two
steps make the table.

```bash
plink2 --bfile population --freq --out population
```

```python
import numpy as np
import pandas as pd

bim = pd.read_csv("study.bim", sep=r"\s+", header=None, names=["CHR", "SNP", "CM", "BP", "A1", "A2"])
freq = pd.read_csv("population.afreq", sep="\t").set_index("ID").loc[bim.SNP]
same = (freq.ALT.to_numpy() == bim.A1.to_numpy()) & (freq.REF.to_numpy() == bim.A2.to_numpy())
swap = (freq.REF.to_numpy() == bim.A1.to_numpy()) & (freq.ALT.to_numpy() == bim.A2.to_numpy())
assert (same | swap).all(), "allele codes differ between the frequency file and the genotypes"
f = np.where(same, freq.ALT_FREQS, 1 - freq.ALT_FREQS)          # population frequency of A1
varies = (f > 0) & (f < 1)
sd = np.sqrt(np.where(varies, 2 * f * (1 - f), 1))
pd.DataFrame({"SNP": bim.SNP, "A1": bim.A1, "A2": bim.A2, "MEAN": 2 * f,
              "INV_SD": 1 / sd}).to_csv("population_scale.tsv", sep="\t", index=False)
```

Keep every SNP in the table. A SNP that does not vary in the population sample
has `MEAN` 0 or 2 and cannot be standardized. SUMMIT ignores its `INV_SD`,
gives it weight 0 in every annotation, and keeps its row. The estimates are
those of the other SNPs. The number of such SNPs is
`variants_without_population_variation` in the diagnostics.

For PGEN input, read the SNPs and alleles from the study's `.pvar` file in
place of the `.bim` file, with `REF` as A1 and `ALT` as A2.

```python
bim = pd.read_csv("study.pvar", sep="\t", comment="#", header=None,
                  usecols=[2, 3, 4], names=["SNP", "A1", "A2"])
```

`population.afreq` and `population_scale.tsv` hold one row per SNP and no
participant data. `summit pgs --step scale` writes a different kind of scale,
estimated from the people it reads, and PCGC refuses it.

### From genotypes

```bash
summit fit binary --geno study --pheno people.tsv \
  --binary-prevalence 0.1 --binary-scale population_scale.tsv \
  --binary-covariates AGE,RISK_FACTOR --nvecs 256 --threads 4 \
  --out results/trait
```

One command runs two steps. The first fits a population probit model of
disease risk that accounts for case–control sampling, and computes the
reference and trait moments. It writes
`results/trait.moments.binary.ldscores.npz` and
`results/trait.moments.binary.sumstats.npz`. The second step fits them and
writes `results/trait.binary.json`. This file holds the conditional and
marginal component estimates and SEs, the totals, and diagnostics of the
risk model and the reference. The covariate predictor is the linear predictor
of the probit risk model, and V_cov is its population variance. Conditional
estimates take the liability variance given the covariate predictor as 1.
Marginal estimates divide the conditional ones by 1 + V_cov.

The marginal total, `marginal_total` with `marginal_total_standard_error`, is
the SNP heritability as a share of the total liability variance of the
population. Report it when comparing with liability-scale estimates that do
not condition on covariates. The conditional total, `conditional_total` with
`conditional_total_standard_error`, is the share of the liability variance
that the covariates leave. The annotation components are in
`marginal_components` and `conditional_components`, with SEs in
`marginal_standard_errors` and `conditional_standard_errors`. V_cov is in
`risk.covariate_variance`. Without risk covariates V_cov is 0, and the two
kinds of estimate agree.

For supplied population risks, replace `--binary-covariates` with
`--binary-risk-column RISK`. SUMMIT then estimates V_cov from the probit
transforms of the risks, weighting cases and controls back to their
population shares. `--binary-covariate-variance` supplies a known population
value of V_cov instead. Changes to risks, prevalence, genotype scale or
sample selection require new moments.
`--binary-output-format combined` writes the two moment files as one file,
`results/trait.moments.binary.npz`.

`summit fit binary`, with or without `gxe` or `--step cross`, never replaces
existing files, and neither does `summit ldscore binary`. A run that stops
part way therefore cannot leave old and new files mixed. These steps refuse
`--overwrite`. Give each preparation and each fit a new `--out`, or remove
the old files.

### From saved moments

```bash
summit fit binary --sumstats results/trait.moments --njack 100 \
  --out results/trait_100_blocks
```

`--sumstats` takes the prefix of the moment files and finds either the two
separate files or the combined one. It also accepts the trait file
`results/trait.moments.binary.sumstats.npz` with the reference file in
`--ldscores`. Fitting needs no genotypes. The trait file records its
reference by content, and both files can be renamed or moved. The fit
compares their sample, risk, scale, annotation, variant and allele
definitions and the checksums of their arrays, and it rejects a mismatched
pair.

### Estimators

`--method` selects the estimator. Use the same method for the moments and the
fit. The risk sensitivity d_i of person i is the change in that person's
probability of being a sampled case per unit of liability, divided by the SD
of their case status
([PCGC methods](PCGC-methods.md#risk-adjustment-and-estimating-equations)).

| `--method` | What it does | When to use it |
|---|---|---|
| `pcgc` (default) | weights each person by the risk sensitivity, in the trait moments and in a reference computed from the study genotypes | most analyses, with risk covariates that the SNPs cannot change |
| `liability` | gives every person the population risk K and converts with one scalar factor | no risk covariates |
| `pcgc-basis` | replaces the risk sensitivity by a supplied combination of columns, `--binary-basis-columns` with coefficients `--binary-basis-coefficients` | risks that a few columns reproduce exactly, for example a few risk strata |
| `pcgc-inverse` | weights the responses by the inverse risk sensitivity and uses an unweighted genotype reference | a reference that does not depend on the disease, with weak risk covariates |
| `pcgc-ld` | computes the reference from an independent sample of the population, `--binary-reference-geno` | a study whose own genotypes cannot give the reference, when risk weights and genotypes are independent |

`pcgc-basis` gives the same moments as `pcgc` when its columns reproduce the
risk sensitivity exactly. Binning a continuous risk into groups does not do
so and changes the estimate. `pcgc-ld` assumes that the risk weights and the
genotypes are independent in the sample, and case–control selection can
break this. `pcgc-inverse` can be unstable when continuous risk factors are
strong. [PCGC methods](PCGC-methods.md) gives the estimating equations of
each method.

### Standard errors and interpretation

All methods report SNP-block jackknife SEs for the annotation components and
totals. Binary fits use 200 contiguous SNP blocks by default, and `--njack`
sets another number of at least two and at most the number of SNPs. Order
the genotypes by chromosome and position, with blocks large enough to contain
local LD. A block's size is the number of its SNPs that have weight in some
annotation. The jackknife holds the risk fit, prevalence, population scales and
reference probes fixed. Its SEs therefore exclude the uncertainty in those
quantities.

The jackknife also treats the blocks' estimating equations as independent.
Blocks covary because every block uses the same people, with the same risk
weights and the same case–control selection. The omitted covariance can have
either sign and grows with ĥ·N/M, where ĥ is the estimated heritability, N
the sample size and M the number of SNPs. In simulated rare diseases
(K = 0.02, N/M = 32) the jackknife understated the variance of a null
additive-by-context covariance by half and overstated the variance of the
additive component by about a quarter. At array scale (N/M = 0.75) the
jackknife was calibrated in simulations. For N/M of about 8 or more, the
G×E fit can add the omitted covariance
([standard errors](Generalized-GxE-PCGC.md#standard-errors)). The additive
command does not apply this correction. For additive estimates with the
correction, use the G×E preparation with a context basis of the intercept
alone, which gives the additive model
([Generalized G×E PCGC](Generalized-GxE-PCGC.md#computation-and-python-api)).

Negative moment estimates are kept. With overlapping annotations, components
are conditional contributions and differ from the heritability of each
annotation's SNP set alone. The additive model assumes sampling that depends
on case status only, risk covariates that the SNPs cannot change, and a
population genotype scale, with genotypes not projected on covariates. The
assumption on covariates excludes, for example, body mass index as a risk
covariate for type 2 diabetes. Ancestry principal components (PCs) describe
population structure. Added to `--binary-covariates`, they adjust the risks
for it, and the genotypes stay unprojected. The G×E fit can also project the
genotypes on PCs
([covariate adjustment](Generalized-GxE-PCGC.md#covariate-adjustment)).

### Computation

The reference uses random vectors, set by `--nvecs` (default 256). Fewer
vectors lower numerical precision. `--block-size` (default 256) sets how many
SNPs are read and processed together. It changes only the computation and
has no relation to the jackknife blocks. Study-specific moments take two
passes over the genotypes, and `pcgc-ld` takes one study pass and two
reference passes. `--memory-gib` (default 1) budgets the reference
workspace, and the rest of the process needs additional memory. More
annotations increase both memory and computation.

## G×E on the liability scale

`summit fit binary gxe` estimates the covariance of additive and
context-dependent SNP effects for a 0/1 trait. It needs the context columns
(`--binary-context-columns`) and the scale of the liability.
`--binary-unit-liability` sets the liability variance given the covariates
and contexts to 1. `--binary-liability-sd-column` instead gives a known
liability SD for each person, and it needs supplied risks in
`--binary-risk-column`
([Model and scale](Generalized-GxE-PCGC.md#model-and-scale)). All PCGC
methods except `liability` are available. The status is experimental,
checked in simulations only.

```bash
summit fit binary gxe --geno study --pheno people.tsv \
  --binary-prevalence 0.05 --binary-scale population_scale.tsv \
  --binary-context-columns E1,E2 --binary-unit-liability \
  --binary-covariates AGE,PC1,PC2 --nvecs 256 --threads 2 --out results/disease_gxe
```

[Generalized G×E PCGC](Generalized-GxE-PCGC.md) describes the model,
genotype-PC adjustment, the optional correction of the standard errors
(`--binary-crossblock-blocks`) and the interpretation.

## Cross-trait PCGC

The keyword `binary` also covers pairs of traits. `summit ldscore binary`
prepares a pair jointly, for binary–binary, binary–quantitative or
quantitative–quantitative pairs with full, partial or no sample overlap.
Quantitative traits use the same PCGC preparation, and their pairs therefore
also run under `binary`.
`summit fit binary --step cross` then fits the within-trait and cross-trait
genetic covariance without genotypes. Both steps are experimental and have
been checked in simulations only, with at most 8,192 SNPs and 32,768 people
per trait.

```bash
summit ldscore binary --config pair.json --nvecs 256 --threads 2 --out results/pair
summit fit binary --step cross --sumstats results/pair \
  --population-metrics population.json --threads 2 --out results/pair_fit
```

A pair needs a configuration file. Its preparation is therefore the separate
command `summit ldscore binary`, which writes `results/pair.cross.sumstats.npz`
and `results/pair.cross.ldscores.npz`. The fit takes their prefix, or the
two file names in `--sumstats` and `--ldscores`. `--config` names a JSON file
that lists the genotypes, the population scale and one entry per trait.

```json
{
  "genotype": "study",
  "population_scale": "population_scale.tsv",
  "traits": [
    {"name": "disease", "kind": "binary", "table": "disease.tsv", "contexts": [],
     "selection": "outcome_independent", "risk_covariates": ["AGE"], "unit_liability": true},
    {"name": "biomarker", "kind": "quantitative", "table": "biomarker.tsv", "contexts": [],
     "selection": "outcome_independent", "population_sd": 1.0, "fixed_effects": ["AGE"]}
  ]
}
```

`genotype` is a genotype prefix, or a `.bed` or `.pgen` file name, and paths
are relative to the JSON file. Each trait table has `FID IID Y` and its
covariate and context columns. With `"contexts": []` each trait has the
additive model only. The fit writes `results/pair_fit.cross.json`. Its pairs
of traits are keyed `0:0`, `0:1` and `1:1` by the positions of the traits in
the list. For each pair it holds the genetic covariance matrix Ω of their
effects across contexts, with one entry for an additive model. It also holds
the joint covariance of all estimates. The fit reports genetic correlations
and heritabilities only with `--population-metrics`. Its JSON file gives the
population second moments of the genotypes and of their products with any
contexts, and the total variance of each trait.
[Population summaries](Generalized-cross-trait-PCGC.md#population-summaries)
shows this file for an additive pair and explains how to fill it.
[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md) defines Ω,
lists every field of the JSON file and the population moments, and gives the
supported sampling designs and the limits of the standard errors.
