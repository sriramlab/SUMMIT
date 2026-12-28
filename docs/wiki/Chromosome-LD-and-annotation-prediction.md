# Chromosome LD and annotation-dependent prediction

This page describes two Python interfaces. The first fits G×E models with
several contexts (SUMMIT-GxE, [G×E
models](GxE-models.md#summit-gxe-many-exposures)) from moments computed one
chromosome at a time. The second fits polygenic scores with a prior whose SNP
variances depend on annotations ([Annotation-dependent
prediction](#annotation-dependent-prediction)).

The chromosome estimator computes LD between pairs of SNPs within each chromosome and combines the moments of all
chromosomes in a single genome-wide fit. It estimates one covariance matrix of genetic effects across contexts per
annotation. The reference moments, computed from genotypes, and each trait's moments use the same people, genotype
scaling, context basis and fixed effects. A shared reference can be transferred to one trait's own moments with
`transferred_chromosome_equations` ([below](#transferring-a-shared-reference-to-a-trait)).

## Normalization and approximation

For annotation weights A[j,k], define M[k] as their sum over all chromosomes. A chromosome contributes

```text
K[c,k,qr] = sum_{j in c} A[j,k] F[q,j] F[r,j]' / M[k]
```

with the symmetric second orientation included when q != r, and `F[q] = (I - UU') diag(phi[q]) G`. Here G is the
centered and scaled genotype matrix, phi[q] the q-th context column and U an orthonormal basis of the fixed
effects ([Methods](Methods.md#model-of-genetic-effects-across-contexts)). Because the masses M[k] are sums over
all chromosomes, each chromosome contributes its share of the genome-wide variance. An annotation that is absent
on a chromosome contributes zero there.

Joint estimation includes one shared set of residual coefficients. The approximation sets to zero the products
of kernel entries between SNPs on different chromosomes, after the projection on the fixed effects. It is
plausible because LD is mostly local, but population structure, relatedness and dependence between genotypes and
contexts can affect its accuracy. Before using the chromosome estimate, compare it with a genome-wide reference
fit in the intended cohort.

## Preparing and combining chromosome summaries

`GeneralizedGxENativeBEDExecutor` (module `summit.ldscore.generalized_gxe_native`) can read a chromosome from a
merged BED using `variant_start` and `annotations.shape[0]`, or from a chromosome BED with `variant_start=0`. It
makes two passes over this interval. Before running it, check that the SNPs belong to the chromosome and that
the reference and the traits have the same sample and SNP identifiers.

When the executor is given the traits' `phenotypes`, residualized on the covariates and scaled, and a
`residual_basis`, it computes the trait moments in the same passes. Add
`publish_component_kernel_diagonal=True`, because the reduction below requires each person's kernel diagonals.
These diagonals are individual-level data. Set `num_traits` and `num_residual_components` of
`GeneralizedGxEPlanInputs` (module `summit.ldscore.generalized_gxe_variant`) to match. Sharing this reference
across traits requires identical sample and design definitions.

`reduce_chromosome_result` reduces the reference and trait moments. `write_chromosome_moments` saves them with
checksums and a record of their inputs to a new file.
`joint_chromosome_equations(..., expected_chromosomes=range(1, 23))` verifies before assembly that no chromosome
contribution is missing, duplicated or incompatible. The first column of the residual basis must be the constant
one.

`combine_chromosome_annotations(chunk, weights, names)` converts these summaries to the annotations
`A_new = A @ weights`, including nonnegative overlapping combinations. A column of ones combines disjoint bins
that cover all SNPs into an unpartitioned model. The fit recomputes annotation masses from the combined moments.
Overall and partitioned estimates can therefore be computed from the same genotype passes.

SNP-block deletion removes the deleted block's SNPs from the scored SNPs, but their LD with the remaining SNPs
is still included. In the Gram matrix of a deletion, which is the matrix of reference moments, the rows are
therefore divided by the retained annotation masses and the columns by the full masses
([Methods](Methods.md#generalized-per-snp-reference-ld-scores)). The random-vector summaries of all reference
SNPs are held fixed. This jackknife is approximate, because it does not include the variation of the random
vectors or cross-chromosome LD. When the moments record the SNPs of each block (`block_variant_counts` of
`ChromosomeMoments`, which `reduce_chromosome_result` stores), the jackknife weights each block by them, as
`summit fit` does for heritability and genetic correlation. Without these counts, every block has the same
weight.

## Transferring a shared reference to a trait

`transferred_chromosome_equations` uses the trait's own score, trace and
residual moments and transfers the reference's genetic Gram matrix T_R to the
trait's people ([Methods](Methods.md#reference-transfer-and-fitting)). For a
trait measured in some of the reference's people the transferred matrix is

```text
T_S = D_S + kron(1, H_S) + s (T_R - D_R - kron(1, H_R)) + kron(L, X_S - s X_R).
```

The subscript R stands for the reference's people and S for the trait's. D is the same-person part, the terms
that pair each person with themselves. H contains the terms that the projection on the covariates adds to pairs
of different people (Π in Methods), and 1 is the K x K matrix of ones for K annotations. X contains the products
of contexts summed over pairs of different people, after the projection (Ξ in Methods), and s =
X_S[0,0]/X_R[0,0]. L contains the LD values of the retained blocks, divided by the retained masses on the row
side and the full masses on the column side. For a trait measured in other people, the transferred matrix
depends on the reference's Gram matrix only through L, and T_S = D_S + kron(1, H_S) + kron(L, X_S).

For a trait measured in some of the reference's people, one call computes the
same-person and the different-person part.

```python
from summit.ldscore.generalized_gxe_chromosome import (
    prepare_chromosome_transport, transferred_chromosome_equations)

transport = prepare_chromosome_transport(reference_chunks, diagonals, phi,
                                         fixed_basis=fixed)                 # once per reference
terms = transport.for_study(rows, fixed_rows)                               # once per trait
equations = transferred_chromosome_equations(
    reference_chunks, trait_chunks, **terms, deleted_blocks=deleted, **moments)
```

`reference_chunks` and `trait_chunks` are the reduced chromosome results of the reference and the trait, and
`deleted` lists the jackknife blocks to delete. `diagonals` maps each chromosome to its `C x N_R` matrix of
kernel diagonals, with one row per component (a pair of context columns in one annotation) and one column per
person of the reference. The executor returns the diagonals as `component_kernel_diagonal`, divided by the
chromosome's own annotation masses. Before the call, multiply the rows of each annotation by the ratio of its
mass on the chromosome to its genome-wide mass, and use rows of zeros for an annotation that is absent on the
chromosome. `phi` is the reference basis and `rows` are the trait's people as reference sample indices. `fixed`
and `fixed_rows` are the orthonormal covariate bases of the reference and of the trait's people, from which the
projection terms are computed. Without them (`for_study(rows)`), the fit corrects only for the trait's contexts,
the `composition_corrected` form of [Multiple
environments](Multiple-environments.md#transferring-the-reference-to-the-traits-people), and warns. `moments`
are the reference and trait residual moments, `residual_names` and `expected_chromosomes`.
`own_row_transported_equations` combines the last two steps for a single system. The genome-wide D_R and D_S are
computed from the summed diagonals and therefore include cross-chromosome products.

The two parts can also be passed separately.

- Same-person part. Give `study_same_person` with its `same_person_transport` label, or
  `reference_kernel_diagonal` with `study_rows` for the exact own-row term. Without per-person diagonals, give
  the context moments of both cohorts, `reference_fourth_moments` and `study_fourth_moments`.
- Different-person part. Give each chromosome's raw intercept same-person entries, either
  `reference_same_person_intercepts` (a mapping built with `chromosome_same_person_intercept`) or the chunks'
  `same_person_intercept`. Add `reference_second_moments`, `study_second_moments` and the fourth moments. For
  the projection terms also give `reference_projection` and `study_projection`
  (`summit.context.spec.context_projection_moments(basis, fixed_basis, rows)` of each group).
  `reduce_chromosome_result` stores `same_person_intercept` (K x K, a sum over people), and
  `combine_chromosome_annotations` combines it. `MaskedTraitBatch` (module
  `summit.ldscore.generalized_gxe_masked_batch`) stores each trait's `context_second_moments` and
  `context_fourth_moments` in the `common` record of the trait.

Without these inputs, a part is scaled by sample size alone, and SUMMIT warns when the two sample sizes differ.
This scaling is biased when missingness depends on the contexts. It can be requested with
`same_person_transport="scaled_legacy"` or `different_person_transport="scaled_legacy"`. Without the projection
moments, the different-person part has the `composition_corrected` form, and SUMMIT warns when the trait's
people are not the reference's. The returned equations record both choices.

Deletions reuse the full same-person term of the trait's people. Each deleted system is the fit on the SNPs
outside the deleted block, with the retained SNPs on its rows and every SNP on its columns. The system is
therefore not symmetric, and its residual rows contain the full traces
([Methods](Methods.md#fits-on-some-of-the-snps)). The option `deletion_normalization` changes this for
comparisons. `"full_source"` averages the matrix with its transpose, which overstates the jackknife variance
with several annotations. `"retained"` divides both sides by the retained masses, which biases every replicate.
Keep the default, `"target_source"`. The fit records the choice in `uncertainty["deletion_normalization"]`.

### Fitting with standard errors

`fit_transferred_chromosome_models` computes the full system and one system per
deleted jackknife block once, and then solves each requested model with these
systems.

```python
from summit.ldscore.generalized_gxe_chromosome import (
    chromosome_paired_contrast, fit_transferred_chromosome_models)

fits = fit_transferred_chromosome_models(
    reference_chunks, trait_chunks, transport=transport, study_rows=rows, study_fixed_basis=fixed_rows,
    models={"full": all_coefficients, "single_age": kept_for_age}, **moments)
amplification = lambda om: om.sum(axis=0)[0, 1] / om.sum(axis=0)[0, 0]
fits["full"].derived(amplification)            # estimate, jackknife and added variance
chromosome_paired_contrast(fits["full"], amplification, fits["single_age"], amplification)
```

Each value of `models` is an index array of the coefficients in the model. Here `all_coefficients` contains
every coefficient and `kept_for_age` those of the baseline and an age context. A restricted model solves
`T[keep, keep]`. Coefficient vectors and covariances are returned on the full coefficient axis. Without
`transport`, pass the same-person and different-person inputs listed above in `moments`. Summaries of the
reference (D_R, intercept entries, reference context moments) and the trait's own context moments are sufficient
for this.

By default the standard errors add the between-block signal covariance to the jackknife
([Methods](Methods.md#between-block-signal-covariance)). This term is evaluated once, at the estimate of the
model with every genetic component. All models use the same term, and paired contrasts include the cross term.
`standard_errors="jackknife"` uses the jackknife alone. The N×E coefficients, which are the residual terms other
than the constant, have no standard error here, because their variance requires sums over people that the
chromosome estimator does not compute. The standard errors also do not include the error of the random vectors.
The fit of [Multiple environments](Multiple-environments.md#outputs-and-standard-errors) includes both.

## Annotation-dependent prediction

The [prediction API](PGS-API.md) accepts `AnnotationDesign` and `AnnotationPrior`, which let the prior variance of each
SNP's effects depend on its annotations.

```python
from summit.prediction import AnnotationDesign, AnnotationPrior

design = AnnotationDesign(
    weights=annotations,              # M by K, nonnegative; overlap allowed
    names=annotation_names,
    variant_identity=scale.variant_identity,  # genotype scale of the training SNPs
)
prior = AnnotationPrior(design, covariances)  # K by Q by Q, each PSD
candidate = prior.candidate(
    "annotated", residual_variances,
    {"source": "discovery-only covariance estimates"},
)
```

`annotations` has one row per training SNP, in their order, and one column per annotation. `scale` is the
[genotype scale](PGS-API.md#genotype-scale) of these SNPs. `covariances` contains one Q x Q covariance matrix of
the context effects per annotation, each positive semidefinite (PSD), and `residual_variances` one residual
variance per training person. The first and last arguments of `candidate` are its name and a record of its
source.

The prior covariance of SNP j is `Lambda[j] = sum_k A[j,k] Omega[k] / M[k]`, written Λ_j/M on [Mixture
priors](Mixture-priors.md). Homogeneous and annotated candidates can share genotype reads and run in the same
batch. Annotation designs must match the ordered training SNPs and alleles. A build that uses BLIS requires the
checksum of matrix products to be enabled for these fits
([Installation](Installation.md#optional-blis-build-linux)).

Planning, checkpoints, model saving and scoring use the regular [prediction
API](PGS-API.md). The fitted weights are based on the supplied per-SNP priors,
and scoring with saved weights does not require the annotations.

For `summit pgs`, write a design with `write_annotation_design(path, design)`. The candidate then has its `id`,
`operation: "annotation"`, `annotation_design` (a path relative to the fit specification), `covariances` (K by Q by Q)
and a nonempty `provenance`, a description of where the covariances came from. The usual context and
residual specifications still apply. Candidate construction does not estimate the annotation covariances or select
tuning parameters. Estimate the covariances on the training people only, for example with a partitioned fit of the
chromosome estimator above, and choose among candidates on separate tuning people.

With overlap, Omega[k] is a conditional covariance contribution. The covariance of a set J of variants is
`sum_{j in J} Lambda[j]`. PSD components are a sufficient and interpretable restriction, but they exclude
negative conditional contributions. For example, a PSD prior with one annotation of all SNPs and one of coding
SNPs can only add variance to the coding SNPs. Start with disjoint coding and noncoding bins if both enrichment
and depletion should be possible. Larger overlapping models require shrinkage, tests of identifiability and
adequate information per component.