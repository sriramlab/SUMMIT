# Generalized G×E PCGC

`summit fit binary gxe` estimates by PCGC the covariance of additive and
context-dependent SNP effects for a binary trait, accounting for case–control
sampling. A context is a measured variable of each person, such as an
exposure, that can change genetic effects. A context basis `[1, E1, E2]`
gives six parameters per annotation, namely the additive variance, two
interaction variances and their three covariances. Continuous exposures,
categorical variables encoded numerically, and supplied nonlinear basis
columns use the same interface. The analysis is experimental and has been
checked in simulations only.

For quantitative traits, the same covariance model with the basis
`[1, E1, ..., EK]` is SUMMIT-GxE
([G×E models](GxE-models.md#summit-gxe-many-exposures)). This page describes
its binary-trait form on the liability scale. For the covariance between two
traits, see [Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md),
which needs a joint preparation of the pair.

## Model and scale

X holds the genotypes of the analyzed people, each SNP scaled by its
population mean and SD. φ_i is the context vector of person i, with Q
entries, the first of which is 1. The genetic value of person i and the
prior covariance of the effects of SNP j are

```math
g_i=\sum_j X_{ij}\phi_i^T\beta_j,\qquad
\mathrm{Cov}(\beta_j)=\sum_a A_{ja}\Omega_a/M_a,
\qquad M_a=\sum_j A_{ja}.
```

β_j holds the Q effects of SNP j, A_ja ≥ 0 is the weight of SNP j in
annotation a, and Ω_a is the symmetric Q × Q effect-covariance matrix of
annotation a. Annotation sets may overlap. Overlapping annotation
coefficients then describe their joint model and need kernels that differ
enough to separate them. The total Ω is the sum of Ω_a over annotations.

Its first entry, ω_00, is the variance of the additive effects. The entries
ω_0k are the covariances of the additive effects with the response to
context k, and the block Ω_EE holds the variances and covariances of the
responses. With exposures standardized as in SUMMIT-GxE, the amplification
of exposure k is ω_0k/ω_00, and the effect heterogeneity is
Ω_EE − ω_0E ω_0Eᵀ/ω_00. These are the response variances and covariances
that the additive effects do not explain.

The binary outcome follows a liability threshold. Specify either unit total
liability variance conditional on covariates and contexts, or known positive
conditional liability SDs on a common scale. Disease risks alone cannot
identify an arbitrary liability-variance function. Under the unit-variance
model, changes in genetic variance are accompanied by changes in residual
variance that keep their sum equal to one.

PCGC uses the first-order relationship between the binary covariance and the
liability covariance of two different people. It requires correctly specified
disease risks, sampling on case status, contexts unaffected by genotype, and
a population genotype scale. Higher-order correlations, fitted nuisance
parameters, and the finite number of random vectors in the reference can
affect estimates in finite samples.

## Inputs

Use the genotype, population-scale, and sample-table formats described in
[Binary traits](Binary-traits-and-PCGC.md#inputs). The sample table
(`--pheno`) must include `FID IID Y E1 E2`, with Y coded 0/1, plus any risk
covariates. Context columns are used as supplied, and SUMMIT adds an
intercept. Choose the exposure centers, scales and categorical reference
levels before preparation.

Provide the population prevalence with `--binary-prevalence`. A fitted probit
risk model includes the context columns, `--binary-covariates` and
`--binary-genotype-covariates`. Alternatively, `--binary-risk-column RISK`
supplies individual population risks. Logistic GWAS estimates and their SEs
cannot replace these inputs.

Use `--binary-unit-liability` for the unit conditional variance model.
For known heterogeneous SDs, use `--binary-risk-column RISK` together with
`--binary-liability-sd-column SD`.

## Prepare reference and trait moments

```bash
summit fit binary gxe --geno study --pheno people.tsv \
  --binary-scale population_scale.tsv --binary-prevalence 0.05 \
  --binary-context-columns E1,E2 --binary-unit-liability \
  --binary-covariates AGE,PC1,PC2 \
  --binary-genotype-covariates PC1,PC2 \
  --nvecs 256 --threads 2 \
  --out results/disease_gxe
```

One command runs two steps. The first computes the reference and trait
moments, and the second fits them. The reference moments are the directional
LD scores of PCGC. For each target SNP and each pair of context columns, they
hold the LD of the SNP with every annotation's kernel, weighted by the risk
sensitivities and the two contexts. SUMMIT computes them from `--nvecs`
random vectors (default 256). `--binary-genotype-covariates PC1,PC2` projects
the genotypes on these ancestry principal components
([covariate adjustment](#covariate-adjustment)). The method is `pcgc` unless
`--method` names another ([estimators](#estimators)).

Preparation writes two NumPy archives with the prefix
`results/disease_gxe.moments`, and the fit writes
`results/disease_gxe.binary.json`.

| File | Contents |
|---|---|
| `results/disease_gxe.moments.binary.ldscores.npz` | the directional reference moments summed within blocks of SNPs, the annotations, and any arrays of reference uncertainty |
| `results/disease_gxe.moments.binary.sumstats.npz` | per-SNP products of the trait scores for each context pair, population moments of the contexts, and any summaries for the optional standard errors |

Both the reference moments and the trait score products (`rhs_rows`) have
the terms of each person with themselves removed. The files keep the context
and annotation dimensions. They record the variant order, alleles, context
names, and the sample, risk, genotype-scale and liability-scale definitions.
They hold no rows or identifiers of participants.

The terms of each person with themselves are removed per SNP in the analyzed
people. PCGC therefore never scales a reference matrix of such terms by
sample size. The correction of those terms used for transferred quantitative
fits ([Methods](Methods.md#reference-transfer-and-fitting)) is not needed
here. `pcgc-ld` likewise forms its context factor from the study's own
contexts.

Add `--annot annotations.tsv` for partitioned estimates, in the layout of
[Binary traits](Binary-traits-and-PCGC.md#inputs). Changes to risks,
prevalence, genotype scaling, context coding or sample selection require new
preparation. `summit fit binary gxe` never replaces existing files and
refuses `--overwrite`
([Binary traits](Binary-traits-and-PCGC.md#from-genotypes)). Choose a new
output prefix for each preparation and each fit.

## Fit the saved moments

```bash
summit fit binary gxe --sumstats results/disease_gxe.moments \
  --njack 100 --out results/disease_gxe_100_blocks
```

`--sumstats` takes the prefix of the two archives, or of the combined file
written with `--binary-output-format combined`. Use the same `--method` as
for the moments. Fitting writes `results/disease_gxe_100_blocks.binary.json`
and needs no genotypes. The archives can be refitted with other `--njack`
values, each with a new output prefix. Preparation sums the reference moments
within 200 contiguous blocks of SNPs, or the number given by
`--binary-ld-blocks`, so their size does not grow with the number of SNPs. A
fit uses these blocks or, with a smaller `--njack`, groups of consecutive
ones. Files written by earlier versions hold the moments of every SNP and
still work with any `--njack`. The
[input guide](Input-files.md#files-used-for-inference) compares the file
formats across workflows.

### Matching reference and summary files

The summary file records a fingerprint of the reference it was made with.
Fitting checks the stored sample, risk, scaling, context, annotation and
variant definitions, including alleles and any genome-build label. It also
checks the reference array contents and both files' checksums. A mismatch
stops the fit.

Use the reference written with the summary. The fit needs that exact
reference file, because the random vectors differ between runs and the saved
sampling calculations can depend on them. Matching SNP names or dimensions
are not enough. You can move or rename the files, because matching uses their
contents. The risk-weighted reference of `pcgc` is specific to the disease
and the analyzed sample.

## Covariate adjustment

`--binary-genotype-covariates` names columns of the `--pheno` table, usually
ancestry principal components (PCs). SUMMIT removes these PC directions from
X before the context and risk weighting, and the PCs also enter fitted risks.
The binary response and the weighted context features receive no further
least-squares projection on covariates. Add PC-by-context columns to the risk
covariates when the mean model requires them, because SUMMIT does not create
those columns.

## Estimators

The estimators are those of additive PCGC except `liability`, chosen with
`--method` ([Binary traits](Binary-traits-and-PCGC.md#estimators)). Use `pcgc`
for the primary analysis. Its features are
`F_q = diag(d/s) diag(phi_q) X`, where φ_q holds each person's value of
context column q, d is the risk sensitivity
([PCGC methods](PCGC-methods.md#risk-adjustment-and-estimating-equations))
and s is the conditional liability SD. Trait scores use the same features.
Ordinary directional LD scores of a quantitative trait cannot be reused for
this fit.

The risk-sensitivity basis of `pcgc-basis` and the context basis have
separate roles. `pcgc-ld` reads the independent reference sample from
`--binary-reference-geno` and needs `--binary-ld-factorization`. This flag
declares that risk weights, contexts and genotypes factorize in pairs of
people, a stronger assumption than for additive `pcgc-ld`. With
genotype-PC adjustment, `pcgc-ld` also needs a table of the same PCs for the
reference people, given with `--binary-reference-covariates`.

## Estimates and uncertainty

`omega` in the output contains one matrix per annotation, and `omega_total`
is their sum. For context vectors x and w, `x.T @ omega_total @ w` is the
genetic covariance between the two contexts under the model above, when the
genotypes have unit variance. Estimates keep their sign, and fitted matrices
can have negative eigenvalues. Inspect the conditioning and eigenvalue
diagnostics before interpreting single components.

`population_heritability` is the total SNP heritability, including G×E and
its covariances with additive effects. Its numerator averages the genetic
kernel diagonal over the population, using the actual adjusted genotype
diagonals. Its denominator is the marginal liability variance. When
conditional genotype variances are one, the numerator reduces to

```math
V_g=\sum_a\mathrm{tr}\{\Omega_a E_{\mathrm{pop}}[\phi\phi^T]\}.
```

Population moments of the contexts use inverse ascertainment weights by
default. The Python API also accepts supplied population moments.
Context-specific heritability needs the liability variance in that context.

### Standard errors

Fits report SNP-block jackknife SEs. The jackknife treats SNP blocks as
independent. That holds for SNP effects and LD, but every block's estimating
equation is a sum over the same participants. Several terms of each
participant make block equations covary.

- threshold noise whose variance depends on the genetic value (positive for
  rare diseases, negative near a prevalence of 0.5);
- each participant's own genetic signal, which enters every block;
- selection on case status, which correlates blocks' genetic values within
  cases and within controls;
- risk and context weights shared by all blocks.

Their share grows with N/M, the number of people per SNP. The variance ratio
below is the reported variance of an estimate divided by its variance across
simulated replicates. In a simulated rare disease (K = 0.02, h² = 0.36), the
jackknife alone gave 82% coverage for a null additive-by-context covariance
at N/M = 32. Its variance ratio was 0.65 at N/M = 8 and 0.83 at N/M = 2. At
array scale the jackknife was calibrated. This held at N/M = 0.75 with
simulated genotypes and with phenotypes simulated on UK Biobank genotypes
(N = 337,845, M = 448,562). Near K = 0.5 the jackknife was slightly
conservative.

An optional correction adds the covariance that the jackknife omits. For N/M
of about 8 or more, add `--binary-crossblock-blocks 200` to the preparation.
In its first genotype pass, preparation then computes each participant's
contribution to each SNP block's estimating equation. It stores only sums of
products of these contributions over all analyzed people, as the arrays
`crossblock_*` of `OUT.moments.binary.sumstats.npz`. Their dimensions are
SNP blocks and model components, and they hold no per-person values. From
them the fit adds the covariance between different blocks' contributions from
the same participants. The part within a block is already in the jackknife
and is not added again.

The correction was evaluated in simulations of 22 designs, with prevalence
0.02 to 0.5, one to three context columns, N/M from 8 to 128, fitted and
supplied risks, case–control sampling, LD and overlapping annotations. The
corrected variance ratio was 0.89 to 1.14 (mean 1.00), and null components
were rejected in 4% to 7% of replicates at the 5% level. The jackknife alone
gave ratios of 0.44 to 1.26 and up to 19% rejection. In a few designs with a
rare disease, few SNPs and 32 blocks, coverage of 95% intervals for variance
components stayed between 90.8% and 94%. There the estimate and its SE are
skewed together, which affects any normal interval. At array scale the
correction did not help. On UK Biobank genotypes it inflated the variance of
a null covariance by about 22%, where the jackknife was already right. The
correction is therefore an option for analyses with large N/M. Like the
jackknife, it needs blocks larger than local LD. Quantitative SUMMIT-GxE fits
add a between-block term by default
([Multiple environments](Multiple-environments.md#outputs-and-standard-errors)). That term is
derived for quantitative traits and is not applied to PCGC fits.

The correction needs the same SNP blocks at preparation and fit. Set
`--binary-crossblock-blocks` to the intended jackknife block count, usually
the binary default of 200. Without `--njack`, the fit uses the prepared
blocks. With a different `--njack`, the fit reports the jackknife alone and
records that in the output. With fitted risks (`--binary-covariates` or the
context columns), the correction includes the uncertainty of the probit risk
fit. Supplied risks, prevalence, genotype scaling, liability SDs, genotype
adjustment, the random vectors and the population metric used for
`population_heritability` are treated as fixed.

The fit writes these fields.

| Field | Meaning |
|---|---|
| `standard_errors`, `covariance` | the primary result, with the correction when `crossblock_status` is `applied` |
| `snp_block_standard_errors`, `snp_block_covariance` | the SNP-block jackknife alone |
| `person_crossblock_covariance`, `risk_fit_covariance` | the two added terms |
| `uncertainty_method` | the jackknife alone, or the jackknife plus the cross-block term |
| `uncertainty_calibration_status` | the range of designs in which the primary result was calibrated in simulations |
| `crossblock_status` | `applied`, or why the correction was not applied |

In very small samples the between-block estimate can be noisy enough to give
a variance that is not positive. The fit then keeps the jackknife and reports
`not_applied_nonpositive_calibrated_variance`.

### Sampling standard errors

`--binary-sampling-partners N` adds a second kind of SE, from the sampling of
participants. It covers a fitted risk model of the same study, estimated
population moments and the random vectors of the reference. It uses N
partners drawn at random for each person, at least two. `--binary-architecture-probes` also
models the variation of Gaussian SNP effects. Outputs include component SEs,
their full covariance, normal intervals and score confidence sets. A score set
can be unbounded. Counts such as 128 partners and 32 probes are starting
values. Assess the simulation precision for the study size and model.

These SEs are experimental. Without architecture probes they treat the
genome as fixed and omit the variation of SNP effects. They are then much too
small for the effect covariance Ω, with variance ratios of 0.10 to 0.72 for
the additive component in simulations. With architecture probes their
variance ratios were 0.94 to 1.03 at N = 8,192, with coverage similar to the
cross-block correction. Preparation is then far slower, about five minutes on
one thread with 64 partners at N = 32,768, compared with seconds for the
jackknife and the correction. Supplied prevalence, genotype scaling,
liability SDs, genotype adjustment and supplied risks are treated as fixed.

When the cross-block correction is applied, the sampling result is reported
separately under `individual_sampling`. Otherwise `snp_block_standard_errors`
keeps the jackknife and `standard_errors` reports the sampling result.

## Computation and Python API

Study-specific preparation reads the genotypes twice. With `pcgc-ld`,
preparation uses one study pass and two reference passes, with a second study
pass when sampling SEs are requested. Memory and work grow with the number of
contexts and annotations. `--memory-gib` budgets the workspace only, and the
process needs additional memory. `--threads` sets the threads of preparation
and fitting. The cross-block correction adds O(N) memory and no genotype
pass. In a benchmark with N = 20,000, M = 4,000, three context columns, two
annotations and 64 random vectors, it raised preparation time from 24.7 to
31.0 s and the workspace from 677 to 759 MB.

`summit.context.binary` exposes `prepare_gxe_moments`,
`prepare_gxe_external`, `fit_gxe`, `evaluate_contexts` and
`plan_gxe_reference`. File-backed preparation is available through
`summit.pcgc.gxe_io.prepare_gxe_from_source`. In Python the moments hold a
row for every SNP unless `ld_blocks` gives the number of blocks, or the block
of each SNP, to sum them in.
`summit.pcgc.split_io.write_split_artifact` and `load_split_artifact` save
and reload the separate files.

A context basis of the intercept alone gives the additive model of
[Binary traits](Binary-traits-and-PCGC.md#liability-scale-heritability-by-pcgc)
with the unit liability scale. The command line needs at least one context
column besides the intercept, and this model therefore runs in Python. The example below fits it with
the cross-block correction, from the same files as the command-line example.

```python
import numpy as np
from summit.prediction.genotype import FileGenotypeSource
from summit.pcgc.cli import population_scale, sample_table, selected_columns, annotation_table
from summit.sumstats.binary import fit_binary_risk
from summit.pcgc.crossblock import contiguous_blocks
from summit.pcgc.gxe_io import prepare_gxe_from_source
from summit.pcgc.gxe import fit_gxe

with FileGenotypeSource("study") as source:
    scale = population_scale("population_scale.tsv", source)
    rows, table = sample_table("people.tsv", source)
    covariates = selected_columns(table, "AGE")
    risk = fit_binary_risk(table.Y.to_numpy(float), 0.1, covariates)
    annotations, names = annotation_table(None, source)      # one component over all SNPs
    artifact = prepare_gxe_from_source(
        source, scale, rows, risk, annotations, np.ones((len(rows), 1)),
        annotation_names=names, context_names=["intercept"], liability_sd=1.0,
        probes=256, seed=1, crossblock_blocks=200, risk_covariates=covariates, threads=2)
fit = fit_gxe(artifact.moments, block_ids=contiguous_blocks(len(annotations), 200), threads=2)
print(fit["omega_total"], fit["standard_errors"], fit["crossblock_status"])
```

`fit_binary_risk` takes the 0/1 phenotypes, the prevalence and the risk
covariates. `prepare_gxe_from_source` also accepts `genotype_covariates=` for
genotype-PC adjustment. The blocks given to `fit_gxe` must be those of
`crossblock_blocks`, which `contiguous_blocks` reproduces. Quantitative G×E
summaries and binary contextual summaries have separate formats.
