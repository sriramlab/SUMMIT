# Contextual Python API

`summit.context` holds in-memory functions for G×E models with several
contexts. They code continuous and categorical contexts, fit the model for
SNP classes, scan phenotype transformations and learn a context direction.
They hold every genotype and kernel matrix in memory and suit small problems.
Every function on this page is imported from `summit.context`. For cohorts,
[SUMMIT-GxE](Multiple-environments.md#running-summit-gxe) reads BED files in blocks.

## Which function to use

| Task | Functions | Page |
|---|---|---|
| SUMMIT-GxE in a cohort | `run_reference`, `run_trait_batch`, `fit_generalized_gxe_variant_model_v1` | [Multiple environments](Multiple-environments.md#running-summit-gxe) |
| Joint and single-context fits compared with paired standard errors | `fit_transferred_chromosome_models` | [Chromosome LD](Chromosome-LD-and-annotation-prediction.md#fitting-with-standard-errors) |
| A small problem in memory | `build_context_reference`, `build_context_trait_summary`, `fit_context_model` | this page |
| The same, with contexts coded in a reference cohort | `fit_multienvironment_model` | this page |
| The same, one Ω per class of a disjoint SNP partition | `fit_annotation_context_model` | this page |
| Two traits | cross-trait functions | [Cross-trait response models](Cross-trait-analysis.md) |

Code names the model family `multienvironment`, `context`, `contextual` and
`generalized_gxe`. All fit the model of
[Methods](Methods.md#model-of-genetic-effects-across-contexts).

## A small example

The example simulates one exposure and fits the model with intercept and
exposure as the basis. The genotype matrix is already centered and scaled.

```python
import numpy as np
from summit.context import (
    ContextComponentIndex, ContextPairIndex, array_sha256, build_context_reference,
    build_context_trait_summary, canonical_sha256, fit_context_model,
    rank_revealing_projector,
)

rng = np.random.default_rng(1)
n, m = 400, 120
genotype = rng.normal(size=(n, m))
genotype -= genotype.mean(axis=0)
genotype /= genotype.std(axis=0, ddof=1)
exposure = rng.normal(size=n)
basis = np.column_stack([np.ones(n), exposure])  # (1, exposure)
fixed = np.column_stack([np.ones(n), exposure])  # intercept and main effect
phenotype = rng.normal(size=n)

projector = rank_revealing_projector(fixed)
components = ContextComponentIndex(("all",), ContextPairIndex(basis.shape[1]))
blocks = tuple(f"block{j * 10 // m}" for j in range(m))  # 10 contiguous SNP blocks
common = dict(
    genotype=genotype, basis=basis, projector=projector,
    annotations=np.ones((m, 1)), component_index=components, loo_groups=blocks,
    basis_hash=array_sha256(basis), fixed_effect_hash=array_sha256(fixed),
    variant_hash=canonical_sha256({"variants": list(range(m))}),
)
reference = build_context_reference(**common)
summary = build_context_trait_summary(
    **common, phenotype=phenotype,
    residual_basis=np.column_stack([np.ones(n), exposure**2]),
    residual_names=("residual:constant", "residual:exposure_squared"),
)
fit = fit_context_model(reference, summary)
print(fit.raw_omegas[0])  # the 2 x 2 matrix Omega of the single SNP class
print(fit.standard_errors)
```

`rank_revealing_projector` projects out the fixed effects. `components` lists
the genetic coefficients, the diagonal entries of Ω first and then the
off-diagonal ones, for each SNP class. `loo_groups` gives each SNP the label of
its jackknife block. The three hashes identify the basis, the fixed effects and
the SNPs. The reference and the trait summary must carry the same hashes,
and the fit refuses them otherwise. The residual basis gives the residual
variance as a constant plus a term in the squared exposure.
`fit.standard_errors` holds the jackknife standard errors of the genetic
coefficients, in the order of `components.entries`, followed by those of the
residual coefficients. These fits use the jackknife alone, without the
between-block term of SUMMIT-GxE. A rank-deficient model raises
`ContextRankError`, and `project_psd=True` adds a positive-semidefinite
projection as a separate output.

When the reference and the trait's people differ, the fit adapts the
reference's cross-products to the trait's people, as described in
[Transferring the reference](Multiple-environments.md#transferring-the-reference-to-the-traits-people).
The dense builders record the context moments this needs, and fits record the
choices as `same_person_transport` and `different_person_transport`.

## Context coding

`calibrate_multienvironment_basis` computes the coding of the contexts in a
reference cohort, the mean and scale of each continuous context and the
frequencies of each categorical context. `apply_multienvironment_calibration`
applies the same coding to study data and rejects categories that the
reference did not have. `FixedEffectInteractionSpec` adds chosen products of
contexts and covariates to the fixed-effect design.

A preset holds the coded basis, the fixed-effect columns, the residual basis
and the coding. For a model of categories alone,
`build_categorical_context_preset` uses one indicator column per category as
the genetic basis, and the intercept and all but one indicator as fixed
effects. `build_binary_context_preset` does the same for two categories.
`preset.without_individual_data()` returns a copy that keeps the coding, the
category counts and the context metric and drops the per-person rows. Fitted
summaries can still be interpreted with this copy.

For two categories with genetic variances v0 and v1 and genetic covariance
c01, the fit reports three quantities. These are the genetic correlation
`c01/sqrt(v0*v1)`, half the log
ratio of the genetic variances `0.5*log(v1/v0)`, and the genetic variance of
category 1 not shared with category 0, `v1 - c01²/v0`. Each is reported only
where it is defined, for example where both variances are positive.
`binary_context_boundary_test(fit, hypothesis, preset=preset)` tests a
genetic correlation of 1 (`"rho=1"`), no unshared genetic variance
(`"tau2=0"`) or equal genetic variances (`"equal_variances"`). It is
experimental. Its P values come from resampling the jackknife replicates, and
their calibration under the null has not been checked.

## SNP classes and context surfaces

`build_disjoint_annotation_partition` puts each SNP in exactly one class, and
`build_maf_ld_partition` builds classes from given MAF and LD-score cut-offs.
Partitions built by group keep the per-block sums that the jackknife needs. A
jackknife block that holds every SNP of a class is an error.

`fit_annotation_context_model` estimates one Ω per class.
`derive_annotation_total` sums them into the total Ω, and
`derive_annotation_contrast` estimates differences between classes with their
joint uncertainty. With overlapping annotations each coefficient is a
contribution conditional on the other annotations, and the total Ω is the
clearer summary.

`fit_multienvironment_model` fits the full context covariance matrix with the
coding of a reference cohort. `derive_context_contrast` evaluates a difference
of genetic variances, or a genetic covariance, between chosen context values.
`derive_covariance_modes` computes the eigenvalues of Ω in the context metric,
`ΦᵀΦ/N` of the coded basis Φ in the reference cohort, and reports repeated
eigenvalues as subspaces.

## Phenotype transformations

A transformation scan asks whether the context dependence of genetic effects
changes when the phenotype is transformed, for example by a logarithm.
`PhenotypeTransformSpec` defines identity, logarithmic and Box–Cox
transformations. `build_context_transform_summary` computes the trait
statistics of all of them in one pass over the genotypes, and
`fit_context_transform_scan` fits each against one reference.

Each transformation is applied before the fixed effects are projected out and
the phenotype is normalized. Define the transformations and their valid ranges
before looking at the results. `simultaneous_trajectory_bands` gives
confidence bands that cover the whole sequence of transformations at once.
`classify_scale_trajectory` uses the bands of the amplification and of the
effect heterogeneity to classify a scan. It needs equivalence margins, the
largest changes the user treats as negligible. Both are experimental. A difference that is not significant does
not show that a transformation removes the context dependence.

## Learning a context direction

`optimize_context_direction` searches for the direction in context space along
which G×E is largest. It fits a model of four components, the additive
variance, the G×E variance along the direction, the residual variance and the
N×E variance along the direction, without additive–interaction covariance.
`objective` chooses what the direction maximizes, the fitted G×E coefficient
(`"interaction_coefficient"`), its contribution to the trait variance
(`"interaction_trace_contribution"`) or the improvement of the moment fit
(`"he_moment_gain"`, the default).

`crossfit_context_direction` learns the direction on one half of the SNP
blocks and evaluates it on the other half, then swaps the halves. The
difference between the two halves describes how variable the learned
direction is. It gives no calibrated test after the selection.

## Limits

The in-memory functions allocate feature and kernel matrices of size people ×
SNPs and people × people, which are too large for cohorts. Boundary tests,
transformation bands and learned directions need their own validation before
scientific use.
