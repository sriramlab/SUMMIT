# Chromosome LD and annotation-dependent prediction

This page covers two Python interfaces. The first fits G×E models with several contexts (SUMMIT-GxE,
[G×E models](GxE-models.md#summit-gxe-many-exposures)) one chromosome at a time. The second gives polygenic scores a
prior whose SNP variances depend on annotations ([Annotation-dependent prediction](#annotation-dependent-prediction)).

The chromosome estimator computes LD between pairs of SNPs within each chromosome and combines the moments of all
chromosomes in a single genome-wide fit. It estimates one covariance matrix of genetic effects across contexts per
annotation. The reference moments, computed from genotypes, and each trait's moments use the same people, genotype
scaling, context basis and fixed effects. A shared reference can be transferred to one trait's own moments with
`transferred_chromosome_equations` (see below).

## Normalization and approximation

For annotation weights A[j,k], define M[k] as their sum over all chromosomes. A chromosome contributes

```text
K[c,k,qr] = sum_{j in c} A[j,k] F[q,j] F[r,j]' / M[k]
```

with the symmetric second orientation included when q != r, and `F[q] = (I - UU') diag(phi[q]) G`. Here G is the
centered and scaled genotype matrix, phi[q] the q-th context column and U an orthonormal basis of the fixed effects
([Methods](Methods.md#model-of-genetic-effects-across-contexts)). Global annotation masses give each chromosome its
share of the genome-wide variance. An annotation absent on one chromosome contributes zero there.

Joint estimation includes one shared set of residual coefficients. The approximation sets to zero the products of
kernel entries between SNPs on different chromosomes, after the projection on the fixed effects. Local LD makes this
plausible, but population structure, relatedness and dependence between genotypes and contexts can affect its
accuracy. Compare the chromosome estimate with a genome-wide reference fit in the intended cohort before relying on it.

## Preparing and combining chromosome summaries

`GeneralizedGxENativeBEDExecutor` (module `summit.ldscore.generalized_gxe_native`) can read a chromosome from a merged
BED using `variant_start` and `annotations.shape[0]`, or from a chromosome BED with `variant_start=0`. It makes two
passes over that interval. Before it runs, check that the SNPs belong to the chromosome and that the reference and the
traits share the same sample and SNP identifiers.

Supplying the traits' `phenotypes`, after the covariates are regressed out and scaled, and a `residual_basis`
computes trait summaries in the same passes. Set `num_traits` and `num_residual_components` of
`GeneralizedGxEPlanInputs` (module `summit.ldscore.generalized_gxe_variant`) to match. Sharing this reference across
traits requires identical sample and design definitions.

`reduce_chromosome_result` reduces the reference and trait moments. `write_chromosome_moments` saves them with
checksums and a record of their inputs to a new file. `joint_chromosome_equations(..., expected_chromosomes=range(1,
23))` checks for missing, duplicate and incompatible chromosome contributions before assembly. The first column of the
residual basis must be the constant one.

`combine_chromosome_annotations(chunk, weights, names)` reuses these summaries for `A_new = A @ weights`, including
nonnegative overlapping combinations. An all-one column combines disjoint bins covering the panel into an
unpartitioned model. The fit recomputes annotation masses from the combined moments, allowing overall and partitioned
estimates from the same genotype passes.

SNP-block deletion removes the deleted block's SNPs from the scored SNPs. Their LD with the remaining SNPs stays, so
the deleted Gram divides its rows by the retained annotation masses and its columns by the full masses
([Methods](Methods.md#generalized-per-snp-reference-ld-scores)). The random-vector summaries of all reference SNPs stay
fixed. This is an approximate jackknife. It leaves out the
variation of the random vectors and cross-chromosome LD. When the moments record the SNPs of each block
(`block_variant_counts` of `ChromosomeMoments`), the jackknife weights each block by them, as the h2 and rg fits do;
moments written without them give every block the same weight.

## Transferring a shared reference to a trait

`transferred_chromosome_equations` keeps the trait's own score, trace and residual moments and transfers the reference
genetic Gram to the trait's people ([Methods](Methods.md#reference-transfer-and-fitting)) as
`T_S = D_S + kron(1, H_S) + s (T_R - D_R - kron(1, H_R)) + kron(L, X_S - s X_R)`. The symbols follow Methods, with H
the projection terms, 1 the K x K matrix of ones and L the retained blocks' LD values divided by the retained masses
on the row side and the full masses on the column side.

For a reference whose per-person component diagonals were saved, one call does both parts.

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
`deleted` lists the jackknife blocks to delete. `diagonals` maps each chromosome to its `C x N_R` component diagonal,
normalized by the genome-wide annotation masses. The reference writes it as `global_kernel_diagonal` in its auxiliary
file `reference_aux.npz`. `phi` is the reference basis and `rows` are the trait's people as reference sample indices.
`fixed` and `fixed_rows` are the orthonormal covariate bases of the reference and of the trait's people, which give
the projection terms; without them (`for_study(rows)`) the fit keeps the composition correction alone and warns.
`moments` are the reference and trait residual moments, `residual_names` and `expected_chromosomes`.
`own_row_transported_equations` wraps the last two steps for a single system. The genome-wide D_R and D_S use the
summed diagonals. They therefore include cross-chromosome products.

The pieces can also be passed separately.

- Same-person part. Give `study_same_person` with its `same_person_transport` label, or `reference_kernel_diagonal`
  with `study_rows` for the exact own-row term. Without per-person diagonals, give the context moments of both
  cohorts, `reference_fourth_moments` and `study_fourth_moments`.
- Different-person part. Give each chromosome's raw intercept same-person entries, either
  `reference_same_person_intercepts` (a mapping built with `chromosome_same_person_intercept`) or the chunks'
  `same_person_intercept`. Add `reference_second_moments`, `study_second_moments` and the fourth moments.
  For the projection terms also give `reference_projection` and `study_projection`
  (`summit.context.spec.context_projection_moments(basis, fixed_basis, rows)` of each group).
  `reduce_chromosome_result` stores `same_person_intercept` (K x K, a sum over people), and
  `combine_chromosome_annotations` carries it. `MaskedTraitBatch` (module
  `summit.ldscore.generalized_gxe_masked_batch`) stores each trait's `context_second_moments` and
  `context_fourth_moments` in the `common` record of the trait.

Without these inputs a part is scaled by sample size alone, and SUMMIT warns when the two sample sizes differ. That
scaling is biased when missingness depends on the contexts. Without the projection moments the different-person part
keeps the composition correction alone, and SUMMIT warns when the trait's people are not the reference's. Pass `same_person_transport="scaled_legacy"` or
`different_person_transport="scaled_legacy"` to request it on purpose. The returned equations record both choices.
Deletions reuse the full study same-person term. The correction drops the deleted blocks' LD values and divides by
the retained masses on the row side and the full masses on the column side. Each deleted system is the fit on the
SNPs outside the deleted block, with the retained SNPs on its rows and every SNP on its columns, so it is not
symmetric, and its residual rows keep the full traces
([Methods](Methods.md#fits-on-some-of-the-snps)). `deletion_normalization="full_source"` averages the two
orientations, as fits on 19 and 20 December 2026 did, and `"retained"` reproduces fits made before 19 December 2026,
which used the retained masses on both sides. The fit records the choice in `uncertainty["deletion_normalization"]`.

### Fitting with standard errors

`fit_transferred_chromosome_models` builds the full system and one system per deleted jackknife block once, then
solves each requested model on them.

```python
from summit.ldscore.generalized_gxe_chromosome import (
    chromosome_paired_contrast, fit_transferred_chromosome_models)

fits = fit_transferred_chromosome_models(
    reference_chunks, trait_chunks, transport=transport, study_rows=rows,
    models={"full": all_coefficients, "single_age": kept_for_age}, **moments)
amplification = lambda om: om.sum(axis=0)[0, 1] / om.sum(axis=0)[0, 0]
fits["full"].derived(amplification)            # estimate, jackknife and added variance
chromosome_paired_contrast(fits["full"], amplification, fits["single_age"], amplification)
```

Each value of `models` is an index array of the coefficients that the model keeps. Here `all_coefficients` keeps every
coefficient and `kept_for_age` those of the baseline and an age context. A restricted model solves `T[keep, keep]`.
Coefficient vectors and covariances are returned on the full coefficient axis. Without `transport`, pass the
same-person and different-person inputs listed above in `moments`. A reference given only as summaries (D_R, intercept
entries, reference context moments) and the trait's own context moments are enough.

By default the standard errors add the between-block signal covariance to the jackknife
([Methods](Methods.md#between-block-signal-covariance)). It is evaluated once, at the estimate of the model that keeps
every genetic component. All models share it, and paired contrasts include the cross term.
`standard_errors="jackknife"` keeps the jackknife alone.

## Annotation-dependent prediction

The prediction interface accepts `AnnotationDesign` and `AnnotationPrior`, which let the prior variance of each SNP's
effects depend on its annotations.

```python
from summit.prediction import AnnotationDesign, AnnotationPrior

design = AnnotationDesign(
    weights=annotations,              # M by K, nonnegative; overlap allowed
    names=annotation_names,
    variant_identity=trait.scale.variant_identity,
)
prior = AnnotationPrior(design, covariances)  # K by Q by Q, each PSD
candidate = prior.candidate(
    "annotated", residual_variances,
    {"source": "discovery-only covariance estimates"},
)
```

The prior covariance of SNP j is `Lambda[j] = sum_k A[j,k] Omega[k] / M[k]`, written Λ_j/M on
[Mixture priors](Mixture-priors.md). Homogeneous and annotated candidates can share genotype
reads and run in the same batch. Annotation designs must match the ordered training SNPs and alleles. A build that
uses BLIS needs its matrix-product checksum turned on for these fits ([Installation](Installation.md#optional-blis-build-linux)).

Planning, checkpoints, model saving and scoring use the regular [prediction API](PGS-API.md). The fitted weights use the
supplied per-SNP priors. Scoring saved weights requires no annotation input.

For `summit pgs`, write a design with `write_annotation_design(path, design)`. The candidate then has its `id`,
`operation: "annotation"`, `annotation_design` (a path relative to the fit specification), `covariances` (K by Q by Q)
and a nonempty `provenance`, a description of where the covariances came from. The usual context and
residual specifications still apply. Candidate construction does not estimate the annotation covariances or select
hyperparameters. Estimate the covariances on the training people only, for example with a partitioned fit of the
chromosome estimator above, and choose among candidates on separate tuning people.

With overlap, Omega[k] is a conditional covariance contribution. The covariance of a set J of variants is
`sum_{j in J} Lambda[j]`. Requiring PSD components is a sufficient, interpretable restriction, but it excludes negative
conditional increments. In particular, an all-SNP-plus-coding PSD prior only adds coding variance. Start with disjoint
coding and noncoding bins if both enrichment and depletion should be possible. Larger overlapping models need
shrinkage, identifiability checks and adequate information per component.
