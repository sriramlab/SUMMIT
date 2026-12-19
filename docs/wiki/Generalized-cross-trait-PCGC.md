# Generalized cross-trait PCGC

This analysis estimates the genetic covariance of two traits, and how it
depends on contexts, for continuous–continuous, binary–continuous and
binary–binary pairs. A context is a measured variable of each person, such
as an exposure, that can change genetic effects. `summit ldscore binary`
prepares the pair jointly from genotypes and writes separate reference and
trait files. `summit fit binary --step cross` fits them without genotypes.
The two traits can have different context bases, fixed effects, risks and
cohorts.

The analysis is experimental and has been checked in simulations only, with
at most 8,192 SNPs and 32,768 people per trait. Its point estimates agree
with direct calculations from the full genetic relationship matrices.
Intervals were calibrated in most simulated designs. Intervals of
within-trait binary components are too narrow when ĥ·N/M ≥ 1, and the fit
marks them ([calibration flags](#calibration-flags)). Here ĥ is the
liability heritability, N the number of people and M the number of SNPs. The
genome-wide array setting, about 448,000 SNPs with long-range LD, has not
been simulated.

## Estimand

For trait t, X holds the genotypes, with alleles aligned across traits.
Each SNP is scaled by its population mean and SD. φ_ti is the context basis of
person i for trait t, with Q_t entries, the first of which is 1. The genetic
value of person i for trait t and the covariance of the effects of SNP j on
traits A and B are

```math
g_{ti}=\sum_j X_{ij}\phi_{ti}^{T}\beta_{tj},\qquad
\operatorname{Cov}(\beta_{Aj},\beta_{Bj})
=\sum_a A_{ja}\Omega_{AB,a}/M_a,\quad M_a=\sum_j A_{ja}.
```

A_ja ≥ 0 is the weight of SNP j in annotation a, and annotations may
overlap. Overlapping components describe a joint model and need kernels that
differ enough to separate them. Each cross-trait Ω_AB,a is a Q_A × Q_B
matrix. It need not be symmetric, and reversing the traits transposes it.
Within-trait matrices Ω_AA,a are symmetric.

The effect covariance surface φ_Aᵀ Ω_AB,a φ_B is the covariance of the
effects of one SNP on the two traits, for a person with context bases φ_A
and φ_B. It equals the genetic covariance of the two traits in that person
when genotypes have unit variance given the contexts. More generally the
genetic covariance in a population is

```math
C_{g,AB}=\sum_a\langle\Omega_{AB,a},H_{AB,a}\rangle,\qquad
H_{AB,a}=\sum_j A_{ja}\operatorname{Cov}_{\mathrm{pop}}
  (X_{ij}\phi_{Ai},X_{ij}\phi_{Bi})/M_a,
```

where ⟨U, V⟩ is the sum of the products of matching entries of U and V.
H_AB,a is a Q_A × Q_B matrix of population moments, and the covariance in it
removes the population mean of each feature X_ij φ_ti. When genotypes and
contexts are independent in the population, these means are zero and
H_AB,a equals E_pop[φ_A φ_Bᵀ] for every annotation. SUMMIT does not compute
H. You supply it with `--population-metrics`
([population summaries](#population-summaries)).

The genetic variance of trait A is V_g,A = C_g,AA, which uses H_AA. The
genetic correlation is C_g,AB / √(V_g,A V_g,B). Heritability divides a
genetic variance by the total phenotype or liability variance of the trait in
the population. A covariance divided by the total SDs of the two traits is a
standardized covariance and differs from a genetic correlation. Decide
whether the total variance includes the variance due to the fixed effects.
Unit liability variance given the covariates and contexts does not give unit
total liability variance when those effects differ between people.

## Supported sampling and scales

| Design | Support |
|---|---|
| Cohort membership unrelated to the outcomes, with no, partial or full overlap | supported, given contexts and covariates unaffected by genotype |
| Case–control sampling of a binary trait on its own status alone, with cohorts that were disjoint before selection | supported by the first-order PCGC model, with fitted risks whose design includes the contexts |
| Ascertained trait cohorts that overlap | unsupported; refused only when declared (an `own_case_status` trait overlapping another cohort) |
| Controls restricted by several diagnoses | unsupported and not detected |
| A quantitative sample selected on a diagnosis | unsupported; refused only when declared (`own_case_status` on a quantitative trait) |
| Samples restricted to people whose illness was diagnosed, measured or treated | unsupported without a separate target and selection model; not detected |

SUMMIT checks the declared `selection` labels and the overlap of cohorts
only. It cannot recognize an undeclared ascertainment, a restricted control
group or exclusions based on treatment in the supplied tables. A design
listed as unsupported can therefore run without error when it is not
declared. The fit records the label `selection_law_declared_not_verified`,
and the analyst attests to the sampling design.

The binary model comes from differentiating the joint latent distribution of
the selected sample at zero correlation between different people. It assumes
correctly specified population risks and normal liabilities given the
declared covariates and contexts. Selection on two diagnoses jointly does not
in general give a product of the marginal PCGC sensitivities.

Binary traits need an explicit conditional liability scale, either unit total
variance or known positive SDs on a common liability unit. Disease risks do
not estimate a liability variance that differs between people. Supplied
heterogeneous SDs therefore need supplied population risks. Fitted probit
risks assume unit conditional liability variance.

A fitted probit risk design always contains every context column, and SUMMIT
adds the context columns not already spanned by the intercept and the risk
covariates. The score equations of the fit then make the risk-weighted
contexts orthogonal to the binary responses. Case–control sampling
(`own_case_status`) requires these fitted risks. In simulations of
retrospective case–control studies of a rare disease, supplied risks, even
the true population risks, rejected null within-trait context covariances in
8.1% to 9.2% of replicates at the 5% level. Fitted risks gave 4.3% to 4.8%.
The excess acts like variation of the sample shared by all SNP blocks. The
block jackknife omits it, and fitting the risk model removes it. Centering
the responses of supplied risks on the risk-weighted contexts removed only
part of it. Supplied risks in that design are therefore refused unless the
trait sets `"allow_uncalibrated_supplied_risks": true`. The fit then marks
that trait's within-trait intervals uncalibrated. This also applies to
heterogeneous liability SDs, which need supplied risks. When sampling does
not depend on the outcomes, supplied risks are supported and should come
from a model that includes the contexts.

Quantitative outcomes are divided by a supplied, fixed population SD. Use 1
to keep their original units. SUMMIT does not estimate or apply a sample
phenotype SD. The fixed effects of a quantitative trait include an
intercept, and by default the context columns also enter as main effects. An
omitted context main effect stays in the residual and is correlated with the
context-weighted kernels. Set `context_main_effects` to false only when the
contexts are known to have no mean effect.

The residuals of different people must be uncorrelated after the declared
mean model. Correlation within households, for example, needs an additional
model, and the overlap correction does not remove it.

Every analyzed person needs finite contexts, phenotype, covariates and risk
inputs. People without a row are treated as not sampled. The analysis is
valid only when their absence follows the declared selection. Choose context
centers, scales and categorical encodings before preparation.

## Prepare matched files

Use the genotype and population-scale formats in
[Binary traits](Binary-traits-and-PCGC.md#inputs). Each trait table has
unique string `FID IID`, a `Y` column, and its context and covariate columns.
Binary Y is 0/1. Tables may have different people and row orders, and
overlap is found by matching both identifiers.

A pair needs a configuration file. Its preparation is therefore a separate
command, `summit ldscore binary --config`. The configuration can contain these fields.

```json
{
  "genotype": "study",
  "population_scale": "population_scale.tsv",
  "annotations": "annotations.tsv",
  "genome_build": "GRCh37",
  "traits": [
    {
      "name": "disease",
      "kind": "binary",
      "table": "disease.tsv",
      "contexts": ["E"],
      "selection": "outcome_independent",
      "risk_column": "RISK",
      "unit_liability": true
    },
    {
      "name": "biomarker",
      "kind": "quantitative",
      "table": "biomarker.tsv",
      "contexts": ["E", "E2"],
      "selection": "outcome_independent",
      "population_sd": 1.0,
      "fixed_effects": ["AGE", "PC1", "PC2"]
    }
  ]
}
```

`genotype` is a genotype prefix, or a `.bed` or `.pgen` file name. Paths are
relative to the configuration file. SUMMIT adds a context intercept, and
`"contexts": []` therefore gives the additive model. For a fitted binary risk model,
omit `risk_column` and give `risk_covariates`, or neither. The context
columns always enter that fit. Replace `unit_liability` with
`"liability_sd_column": "SD"` for known heterogeneous SDs.

`selection` is `outcome_independent` or `own_case_status`. For
`own_case_status`, use fitted risks and supply either the population
`prevalence` or `sampling_odds`, the ratio of the case and control inclusion
probabilities. A `risk_column` in this design also needs
`"allow_uncalibrated_supplied_risks": true`. Outcome-independent sampling
fixes the ratio at one and refuses a `prevalence`. A quantitative trait
accepts `"context_main_effects": false` to leave its context columns out of
the fixed effects.

The optional `genotype_adjustment` has a `table` with unique `FID IID` and
`columns` that list ancestry principal components. SUMMIT projects the
genotypes on them before any multiplication by risks or contexts. These
columns also enter fitted binary risk models. Supplied risks must already
account for them. For a quantitative trait, the projection on its fixed
effects follows the multiplication by contexts. Binary weighted features
receive no further least-squares projection.

```bash
summit ldscore binary --config pair.json \
  --nvecs 256 --block-size 256 --probe-tile 32 --context-tile 4 \
  --memory-gib 8 --threads 2 --out results/pair
```

`--nvecs` sets the random vectors of the reference (default 256).
`--block-size` sets the SNPs read together (default 256), `--probe-tile` the
random vectors processed together (default 32) and `--context-tile` the
largest number of context products in one piece of the reference (default
4). These three limit the workspace and change no estimate.

The command writes `results/pair.cross.ldscores.npz`, the reference moments,
and `results/pair.cross.sumstats.npz`, the trait scores and their pair
products. Both record checksums of their inputs. They hold no participant
rows or identifiers, and they are written readable by their owner only. The
input phenotype, context, risk, SD and PC tables are participant-level.
Preparation includes every within-trait term and, by default, every
cross-trait pair. A `pairs` list in the configuration, such as
`[["disease", "biomarker"]]`, restricts the cross-trait pairs. List each pair
in the order of the trait definitions.

## Fit without genotypes

```bash
summit fit binary --step cross --sumstats results/pair \
  --njack 200 --confidence 0.95 \
  --memory-gib 8 --threads 2 --out results/pair_fit
```

`--sumstats` takes the prefix of the two prepared files, or the full name of
`results/pair.cross.sumstats.npz` with the reference file in `--ldscores`.
The fit writes `results/pair_fit.cross.json`. Like the preparation, it never
replaces existing files and refuses `--overwrite`. Give each fit a new
`--out`. Pair keys such as `0:1` give the
positions of the traits in the configuration, counted from zero. Within-trait
and cross-trait coefficients have one joint covariance matrix. `--confidence`
sets the level of the intervals. Fits keep signed estimates, negative
variance components and correlations outside [−1, 1]. Normal equations that
are singular or not positive stop the fit, and weaker conditioning is
reported as a diagnostic.

### Population summaries

`--population-metrics FILE` gives the population moments H of the
[Estimand](#estimand) and the total variances of the traits. From them the
fit adds genetic variances, heritabilities, genetic covariances and genetic
correlations for the target population, under the field `population`.
Without this file the fit reports neither heritabilities nor genetic
correlations. For an additive pair, such as the pair on
[Binary traits](Binary-traits-and-PCGC.md#cross-trait-pcgc), H is 1 for
every pair of traits, and the file is

```json
{
  "schema": "summit.pcgc.cross_population_metrics.v1",
  "reference_identity": "81a0dad6...",
  "target_population": "cohort of the study",
  "centering": "population_feature_means_removed",
  "kernel_second_moments": {"0:0": [[[1.0]]], "0:1": [[[1.0]]], "1:1": [[[1.0]]]},
  "total_variances": [1.0, 1.0]
}
```

`reference_identity` is the 64-character value that preparation prints and
that the fit writes as `reference_identity`. The example shortens it.
`kernel_second_moments` gives H for every prepared pair, with an array of
annotations × contexts of the left trait × contexts of the right trait. The
contexts include the intercept, and the [Estimand](#estimand) gives H when
genotypes and contexts are independent. `total_variances` gives the total phenotype or
liability variance of each trait, in the order of the traits, on the scales
of preparation. For a binary trait with `unit_liability`, this is 1 + V_cov,
where V_cov is the population variance of the probit predictor of its risk
model. The single-trait fit of the same disease and risk model reports V_cov
as `risk.covariate_variance`
([Binary traits](Binary-traits-and-PCGC.md#from-genotypes)), and V_cov is 0
without risk covariates or contexts. Preparation divides a quantitative
phenotype by its `population_sd`, and its total variance is then 1 when
`population_sd` is the population SD. The genetic correlations do not depend
on `total_variances`. `schema` and `centering` take exactly the values
shown. The fit treats these quantities as fixed, and its SEs exclude their
uncertainty. It records a checksum of the file.

### Python API

The Python API provides `binary_trait`, `quantitative_trait`,
`prepare_cross_gxe`, `prepare_cross_from_source`, `fit_cross_gxe`,
`derived_covariance` and `evaluate_cross_contexts`, in the modules
`summit.pcgc.cross_gxe_model`, `cross_gxe`, `cross_gxe_io` and
`cross_gxe_fit`. `quantitative_trait(fixed_effects=None)` projects an
intercept. Pass an n × 0 array for no fixed effects. Its
`context_main_effects` and the `allow_uncalibrated_supplied_risks` of
`binary_trait` match the configuration fields. The context evaluator reports
an effect covariance surface and the matching genetic-variance
denominators. A denominator that is not positive gives an undefined
correlation, and a variance interval that reaches zero makes the correlation
unreliable. SUMMIT does not clip a correlation or project the fitted joint
effect covariance to a positive semidefinite matrix.

Single-trait PCGC files cannot be combined into these inputs. Their products
can lose signs, and they lack the joint correction for overlapping people.
The single-trait analysis is described in
[Generalized G×E PCGC](Generalized-GxE-PCGC.md).

## Reference calculation and overlap

The reference uses random vectors shared by all SNPs and two complete passes
over the genotypes. It covers the full genome. The options `--block-size`, `--probe-tile` and
`--context-tile` limit the workspace without making it local to
chromosomes. Genotype reads
are shared across contexts and pairs.

The corrections for terms of each person with themselves are exact, given
the supplied designs. For quantitative traits, projection on the fixed
effects spreads residual covariance beyond a person's own terms. The
estimating equations remove the whole projected space of such terms. This
allows any residual covariance between the two traits within a person, under
the supported sampling model, including different projections for the two
traits. Designs with high leverage, which make this correction unstable, are
refused before the genotypes are read. With ℓ_A and ℓ_B the leverages of a
person in the two designs, the diagonal 1 − ℓ_A − ℓ_B must exceed 10⁻⁴ times
its largest value. The condition number of the overlap system must stay below
10⁸.

Jackknife blocks are assigned only at the fit. Deleting a block of target
SNPs reuses the saved moments, rescales the annotation weights of the
remaining targets, and keeps the reference SNPs and all global corrections
fixed. No genotype pass or new reference is needed.

## Uncertainty and validation limits

The fit reports the covariance from paired SNP-block deletions and adds a
delta-method approximation of the error from the random vectors of the
reference. Shared people and shared random vectors are kept when
within-trait and cross-trait coefficients are combined. Correlation SEs use
the joint covariance and both variance denominators.

The block jackknife captures the variation of responses and SNP effects when
blocks are approximately independent and no block dominates. It does not
split the uncertainty into parts from people, effects and nuisance models.
Adding separate estimates of those parts can count variation twice. The
output reports how concentrated the annotation weights are across blocks and
flags fits with fewer than 30 blocks. The delete-block replicates keep the
realized reference. Their spread therefore already contains part of the
reference error. The reference term then adds it in full. This double counting is
conservative and was 0.1% to 0.2% of the reported variance in simulations.

### Calibration flags

Within-trait binary intervals are too narrow when the outcome is rare or the
signal per SNP is strong. The cause is that the variance of a binary
response given the liability changes with the liability, by about
δ = (η² − 1)/2 at the threshold η = Φ⁻¹(K). The parts of the estimating
equation that combine signal and noise then covary between SNP blocks b and
b′, in proportion to 2δ times the genetic signal of each block. The
delete-block jackknife assumes independent blocks and omits this covariance.
The covariance is positive when K < Φ(−1) ≈ 0.16, and the intervals are then
too narrow. It grows with N/M and is negligible at array scale. In phenotypes
simulated on UK Biobank genotypes (N = 337,845, M = 448,562, K = 0.02), the
single-trait jackknife was calibrated.

One simulation had two binary traits with K = 0.02, N = 32,768, M = 1,024
and an additive genetic variance of 0.36. The reported variance of the
additive within-trait component was 0.32 times its variance across
replicates, with 72.8% coverage. A null within-trait context covariance had a variance ratio
of 0.44 and 80.3% coverage. Cross-trait components were affected only
mildly, with variance ratios of 0.87 to 0.95.

The output therefore includes `calibration` and `component_calibration`.
Within-trait binary components are marked `uncalibrated` when ĥ·N/M ≥ 1.
Here ĥ is the liability genetic variance implied by the fitted Ω and the mean
second moment of the contexts, and N is that trait's sample size. With LD,
M overstates the number of independent SNPs, and the screen then misses some
affected fits. Supplied risks kept under case–control sampling are also
marked. Every interval reports the flag of its contrast. Genetic variances,
heritabilities and correlations that use a flagged component inherit the
flag, and cross-trait covariances do not. `not_flagged` means only that no
known deficit applies. No variance correction is applied. The single-trait
G×E fit offers a correction for this covariance
(`--binary-crossblock-blocks`,
[standard errors](Generalized-GxE-PCGC.md#standard-errors)). Cross-trait fits
do not offer it. The Python function `fit_cross_gxe` adds a covariance of the
within-trait binary components given with `participant_covariance=`, and
SUMMIT computes no such term.

### Intervals

Intervals use a Student t approximation, with Welch–Satterthwaite degrees of
freedom from the SNP-block and reference variance estimates. This accounts
for estimating the variance from finitely many blocks and random vectors. It
is not exact under arbitrary LD, unequal blocks or fitted risks. The
reference term is a first-order delta approximation, and it does not correct
the bias from inverting a matrix estimated with finitely many random
vectors. The fit also reports the reference error after multiplication by the
inverse normal matrix and an estimate of that inversion bias for each pair.
When the inverse error is large, prepare again with more random vectors and
compare the two fits.

The external prevalence, the genotype scale, supplied liability SDs and the
population moments are treated as fixed. The influence of fitted risks and
estimated moments is not computed in general. A correctly specified risk
model can change both the estimate and its sampling covariance, and its
effect need not add a positive variance.

### Simulations

Every simulation compared all components and the correlation denominators
with their known values. Exact calculations from the full genotype matrices
checked all combinations of trait types, partial overlap, different
projections and different bases. Larger simulations redrew Gaussian SNP
effects and residuals on fixed genotypes, with independent SNPs or short LD
groups. The table gives the coverage of nominal 95% intervals and the
rejection rate of true null components at the 5% level.

| Design | N per trait | M | Result |
|---|---:|---:|---|
| continuous pairs, 8 blocks | 512 | 512 | Student intervals 94.3–96.1%; normal intervals 89.6–93.3% |
| rare binary outcomes, 128 blocks | 32,768 | 1,024–8,192 | 91.6–95.3% |
| continuous, mixed and binary pairs, LD groups of four SNPs, two annotations | 8,192 | 4,096 | 94–96% |
| rare binary outcomes, additive genetic variances 0.36 and 0.30 | 32,768 | 4,096 | within-trait components down to 87.9%; cross-trait 94.2–95.2% |
| shared contexts, strong genetic covariance, residual correlation 0.8 | | | coefficients 94–96%; rare-outcome correlations often had weak or undefined denominators |
| eight annotations, no cross-trait covariance | | | null rejection 4.5–6.3% |
| a biomarker and a binary threshold of it | | | components 93.8–95.4%; correlation at its boundary value 1, 96.9% |
| eight annotations with different Ω | 32,768 | 4,096–8,192 | components 93.6–95.4%; correlations 94.5–95.1% |
| retrospective case–control, fitted risks with contexts, 128 blocks | 2,048 per cohort | 256 | null rejection 4.8% (rare) and 4.5% (common); coverage 93.8–95.8% |
| the same with supplied true risks | 2,048 per cohort | 256 | null rejection 8.7% (rare) and 5.3% (common) |
| random vectors redrawn, binary pairs, 32 and 128 vectors | 2,048 | 512 | reported reference variance 0.94–1.03 times the observed |

Blank sizes were not recorded with the results. Unless stated, the binary
simulations used supplied risks and exact references. They did not check arbitrary prevalence, effect size, LD or
nuisance estimation. In the retrospective case–control design, the
calibration flag marks the rare-disease within-trait components (ĥ·N/M about
1.0 to 1.2), although their fitted-risk intervals were calibrated. The flag
follows the derivation for unascertained samples and is conservative there.
The genome-wide array setting has not been simulated. There the effective
number of independent SNPs is much smaller than M, which raises the effective
ĥ·N/M.

## Computation

Memory grows with the number of people, contexts, annotations and pairs.
Preparation checks its plan against `--memory-gib` and stops before reading
genotypes when the plan does not fit. Fitting checks its own plan in the same
way. One timing used eight physical cores, 337,845 people, eight
annotations, one binary and one quantitative trait with two contexts each,
ten genotype PCs and 256 random vectors. Preparation and fitting took 165.2 s
for 1,024 SNPs and 320.5 s for 2,048 SNPs. The largest resident memory was
42.9 GiB, and the plan for 448,562 SNPs reserved 73.6 GiB. From these runs,
448,562 SNPs would take about 19 hours, and no genome-wide run has been
made. Most of the time went to the reference products, the features and the
exact overlap corrections, and little to reading genotypes. There is no
checkpoint and resume for this analysis. Before a genome-wide run, time a run
on a few thousand SNPs with the full cohort and the intended number of random
vectors.

## Reference

The derivation uses the first-order PCGC approach of Weissbrod, Flint and
Rosset.

- Weissbrod O, Flint J, Rosset S. Estimating SNP-based heritability and
  genetic correlation in case-control studies directly and with summary
  statistics. *Am J Hum Genet* 103, 89–99 (2018).
  [doi:10.1016/j.ajhg.2018.06.002](https://doi.org/10.1016/j.ajhg.2018.06.002)

The approximations of [Cross-trait response
covariance](Cross-trait-response-covariance.md), for quantitative traits
measured in a different cohort from the reference, belong to a separate
analysis.
