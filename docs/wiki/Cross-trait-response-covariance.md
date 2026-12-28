# Cross-trait response covariance

This page contains the equations of the [cross-trait response
model](Cross-trait-analysis.md). The model estimates the covariance between the
genetic responses of two traits to contexts. For example, it can estimate the
covariance between one trait's age response and another trait's response to
body mass index (BMI), or compare a response correlation with the baseline
genetic correlation. The cross-trait covariance matrix is not symmetric in
general, and its transpose describes the reversed trait pair.

## Model

For trait X, the effect of SNP j at context values c is
`beta_j^X(c) = phi(c)^T b_j^X`, where `phi(c) = (1, c_1, ..., c_K)` is the
context basis of Q = K + 1 columns. For a SNP of annotation k,
`Cov(b_j^X, b_j^Y) = Omega_XY,k / M_k`, where `M_k`, the mass of annotation k,
is the sum of its SNP weights. With traits X and Y measured in `N_X` and `N_Y`
people,

```text
F_a^X        = P_X D_a^X G_X
K_k,ab^XY    = F_a^X A_k (F_b^Y)^T / M_k
E[y_X y_Y^T] = sum_k sum_ab Omega_XY,k[a,b] K_k,ab^XY
               + P_X diag_overlap(phi^T Psi_XY phi) P_Y
```

- `G_X` contains the scaled genotypes of trait X's people, one column per SNP.
- `D_a^X` is the diagonal matrix of basis column a, for a = 0, ..., Q − 1, in
  those people.
- `P_X` projects out trait X's fixed effects within its people.
- `A_k` is the diagonal matrix of the SNP weights of annotation k.
- `y_X` is trait X's phenotype after projection and normalization.
- `Psi_XY` is the Q × Q residual covariance across the basis, and
  `phi^T Psi_XY phi` is its value for each person.
- `diag_overlap(v)` is the `N_X × N_Y` matrix with `v_i` at the row and column
  of person i when i is measured for both traits, and 0 elsewhere.

The fit estimates all Q² ordered genetic coefficients of each annotation. The
residual covariance applies only to people measured for both traits. Only the
symmetric part of `Psi_XY` affects the model, through products of pairs of
basis columns. Redundant residual terms, such as a binary exposure and its
square, are reduced to an identifiable set. Genetic estimates can be negative,
and `Omega_XY` is neither symmetrized nor projected to a positive semidefinite
matrix.

## Reference assumptions

The kernels are computed from a reference, a cohort with genotypes and
contexts, and adapted to the people measured for the two traits. The
reference and the traits must use the same SNPs, genotype scaling, context
definitions and fixed effects. The reference is a chromosome reference, and
LD between chromosomes is omitted. The context moments of the traits' people
are computed in each trait's people and in the people measured for both.

The moments between different people are adapted by one of four modes, set by
`mode` of `chromosome_gram`.

| Mode | Different-person moments | Assumption |
|---|---|---|
| `factorized` (default) | each SNP block's genome-wide LD term times the context moments of the traits' people | LD between SNPs does not depend on the contexts |
| `factorized_plus_residual` | as `factorized`, plus the part of the reference's moments that the factorized form does not include, scaled to the number of pairs of people | the traits' people have the reference's dependence between genotypes and contexts |
| `legacy_transport` | the reference's ordered moments, scaled to the number of pairs of people | the traits' people are a random subset of the reference |
| `legacy_transport_exact` | as `legacy_transport`, with the ordered moments corrected by Z summaries | as `legacy_transport` |

The reference saves its moments summed over the two orders of each pair of
basis columns. The last two modes reconstruct the ordered moments approximately
from these sums. The Z summaries described below correct part of the
approximation error. A mode that uses more of the reference's moments also
includes more of its sampling and random-vector noise.

The same-person moments use each person's kernel diagonals stored with the
reference, restricted to the people measured for both traits. The diagonals
were computed with the reference's fixed-effect projection, and they
approximate the study's when the two projections differ. [Cross-trait response
models](Cross-trait-analysis.md#cohorts) describes the mode used by the fits of
the single traits.

### Additional Z summaries

Z summaries are per-SNP sums `Z[j,a,f] = sum_i G_ij phi_ia U_if` over the
reference's people, where `U` is the orthonormal basis of the fixed effects.
Only the mode `legacy_transport_exact` requires them. `summit reference zpass`
computes them from genotypes for one chromosome of a chromosome reference
stored as a folder with a manifest (`MANIFEST.json`) and one subfolder per
chromosome. SUMMIT has no command that writes this folder.
`summit reference zpass --help` lists the inputs.

For a single annotation, including a weighted one, Z summaries correct the
reconstructed ordered moments exactly. For pairs of different annotations, the
moments are not corrected. The correction does not remove the assumptions of
the mode, the sampling error of the reference or the random-vector error.

## Fitting and uncertainty

`fit_cross_trait(plan)` fits a pair of traits from a `CrossTraitMomentPlan`.
It solves the full system and every jackknife deletion with
`solve_cross_trait_normal_equations`, which also solves a single assembled
system ([small example](Cross-trait-analysis.md#a-small-example)). Results
include the rank, the condition number, the smallest eigenvalue of the normal
matrix, the relative residual of the solve and the same values for each
deletion.

The jackknife deletes one SNP block at a time (`CrossTraitMomentPlan(..., deletion_method="target_moments")`,
the default). Each deletion removes the block's SNPs from the trait statistics, while the reference's LD of
those SNPs with all others stays fixed. The coefficients of each deletion refer to the full genome. The part of
the same-person moments that is removed with a block is proportional to the block's share of each annotation's
SNPs, and no moments are recomputed from genotypes.

`derived_uncertainty` and `write_cross_trait_fit` propagate the joint jackknife
covariance of `Omega_XX`, `Omega_YY` and `Omega_XY` into the derived
correlations and their differences by the delta method, the default
(`method="delta"` and `uncertainty_method="delta"`). These standard errors
include the uncertainty of the centering, of the baseline projection and of
both variances in the denominators. The value `"jackknife"` instead recomputes
each derived quantity in every deletion. Both methods require the same SNP
blocks in the within-trait and cross-trait fits. The fits do not add the
between-block term of
[SUMMIT-GxE](Multiple-environments.md#outputs-and-standard-errors).

Standard errors are conditional on the reference and the mode. They do not include the sampling variation of the
reference cohort, the error of the random vectors or the uncertainty of the mode's assumptions. Correlations and
their intervals are unreliable when a genetic variance in the denominator is small, and undefined when it is not
positive. Raw correlations outside [−1, 1] are reported with a flag.

## Derived quantities

Baseline covariance and correlation use context value 0, the mean of the cohort
that coded the contexts. Centered baseline estimates use the mean context of
each trait as the baseline. Write `a_X = Omega_XX[0,1:] / Omega_XX[0,0]` for
trait X's amplification in this centered basis, as in [G×E
models](GxE-models.md#summit-gxe-many-exposures). The orthogonal responses are
the responses after removal of each trait's genetic association with its
centered baseline, and their cross-trait covariance is

```text
H_XY = Omega_XY[1:,1:] - a_X Omega_XY[0,1:]
       - Omega_XY[1:,0] a_Y^T + a_X Omega_XY[0,0] a_Y^T.
```

For X = Y, `H_XX` is the effect heterogeneity S of trait X. With
`Sigma_c`, the K × K covariance matrix of the contexts, the aggregate
orthogonal-response covariance is `tr(Sigma_c H_XY)`, and its correlation
divides it by the square root of `tr(Sigma_c H_XX) tr(Sigma_c H_YY)`. The
outputs include the full response block and the H matrices, the response
correlation of each context and the differences between response and baseline
correlations, with paired uncertainty.

The genetic correlation of the two traits at context values c is
`phi(c)^T Omega_XY phi(c)` divided by the square root of
`(phi(c)^T Omega_XX phi(c)) (phi(c)^T Omega_YY phi(c))`. The model describes
genetic covariance across people at one time, and causal or longitudinal
interpretations require further assumptions.