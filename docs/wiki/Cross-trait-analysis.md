# Cross-trait response models

The cross-trait response model extends
[SUMMIT-GxE](GxE-models.md#summit-gxe-many-exposures) to two traits. In
SUMMIT-GxE the effect of SNP j on a trait at context values c is
`phi(c)^T b_j`, where `phi(c) = (1, c_1, ..., c_K)` is the context basis and
`b_j` contains the SNP's additive effect and its response to each context. The
cross-trait model estimates `Omega_XY`, the covariance between the coefficients
of trait X and those of trait Y. Together with the matrices `Omega_XX` and
`Omega_YY` of the single traits, `Omega_XY` determines the baseline genetic
correlation, which is the correlation of the additive effects, and the response
correlations, which are the correlations of the two traits' responses to each
context. [Cross-trait response covariance](Cross-trait-response-covariance.md)
contains the equations. Additive genetic correlation without contexts is
estimated with `summit fit --sumstats A B` ([Heritability and genetic
correlation](Heritability-and-genetic-correlation.md)).

For the basis `(1, age, BMI)`, with BMI the body mass index, `Omega_XY` is a 3
× 3 matrix of nine ordered entries. Trait X's age response can covary with
trait Y's BMI response differently from X's BMI response with Y's age response,
and `Omega_XY` is therefore not symmetric in general. Reversing the trait pair
transposes the matrix. Each SNP class has its own matrix.

The status is experimental. The model is fitted in Python, because no command
fits it. The test suite compares the moments and the solver with direct
in-memory calculations on small simulated data. The calibration of the standard
errors has not been evaluated for general sampling designs.

## A small example

The functions below compute the moments of the model with every matrix in
memory and are suitable only for small problems. The example simulates two
traits with shared baseline and age effects, measured in overlapping sets of
people.

```python
import numpy as np
from summit.context.cross_trait_oracle import dense_cross_trait_moments
from summit.context import (
    assemble_cross_trait_normal_equations, cross_trait_derived,
    solve_cross_trait_normal_equations,
)

rng = np.random.default_rng(2)
n, m, q = 600, 200, 2
genotype = rng.normal(size=(n, m))
genotype = (genotype - genotype.mean(0)) / genotype.std(0, ddof=1)
age = rng.normal(size=n)
basis = np.column_stack([np.ones(n), age])  # phi = (1, age)
rows = {"X": np.arange(0, 450), "Y": np.arange(150, n)}  # people measured for each trait
shared = rng.normal(size=(m, 2)) * [0.6, 0.3]  # effects common to X and Y
pheno = {}
for t in "XY":
    r = rows[t]
    effects = shared + rng.normal(size=(m, 2)) * 0.3
    genetic = (genotype[r] * (effects[:, 0] + np.outer(age[r], effects[:, 1]))).sum(1)
    pheno[t] = genetic / np.sqrt(m) + rng.normal(size=len(r))

residual_basis = np.column_stack([np.ones(n), age, age**2])

def omega(a, b):
    moments = dense_cross_trait_moments(
        genotype, basis, rows_x=rows[a], rows_y=rows[b],
        fixed_x=np.linalg.qr(basis[rows[a]])[0], fixed_y=np.linalg.qr(basis[rows[b]])[0],
        phenotype_x=pheno[a], phenotype_y=pheno[b], residual_basis=residual_basis)
    keep = ("genetic_gram", "genetic_rhs", "genetic_residual", "residual_gram", "residual_rhs")
    equations = assemble_cross_trait_normal_equations(
        **{k: moments[k] for k in keep}, num_basis=q, annotation_masses=[m])
    solve = solve_cross_trait_normal_equations(equations)
    return solve.coefficients[: q * q].reshape(q, q)  # Omega_ab, row-major

om_xy, om_xx, om_yy = omega("X", "Y"), omega("X", "X"), omega("Y", "Y")
out = cross_trait_derived(
    om_xy, om_xx, om_yy,
    mean_x=age[rows["X"]].mean(keepdims=True), mean_y=age[rows["Y"]].mean(keepdims=True),
    context_covariance=np.atleast_2d(np.var(age, ddof=1)))
print(out["baseline_rg"], out["response_rg"], out["orthogonal_rg"])
```

`rows` contains each trait's people as indices into the genotype rows.
`fixed_x` and `fixed_y` are orthonormal bases of each trait's fixed effects in
its own people, here the intercept and age. `residual_basis` models the
residual covariance as a function of the contexts in the people measured for
both traits. The solution contains the genetic coefficients first, `Omega_XY`
in row-major order, and then the residual terms. The inputs of
`cross_trait_derived` are the three matrices, each trait's mean context and one
context covariance matrix, and the function returns the derived quantities
described below. This example does not compute standard errors.

## Cohorts

In a cohort, the moments are computed from a chromosome reference ([Chromosome
LD](Chromosome-LD-and-annotation-prediction.md)) and one pass over the study
genotypes. The table lists the functions of each step. This page does not
contain a complete example for a cohort.

| Step | Function | Module | Description |
|---|---|---|---|
| Trait statistics | `MaskedTraitBatch`, `CrossTraitBatch` | `summit.ldscore.generalized_gxe_masked_batch`, `summit.ldscore.generalized_gxe_cross_trait_batch` | per-SNP statistics of each trait in its own people, and the products needed for each requested pair, in one pass over the study genotypes |
| Reference moments of a pair | `chromosome_gram(reference, diagonal, phi, rows_x, rows_y, global_masses=..., mode=...)` | `summit.context.cross_trait_gram` | adapts one chromosome's reference moments to the people of the two traits, under one reference mode |
| Fit | `CrossTraitMomentPlan(records, ...)`, then `fit_cross_trait(plan)` | `summit.context` | fits `Omega_XY` and its jackknife replicates over SNP blocks |
| Derived quantities | `cross_trait_derived`, `derived_uncertainty` | `summit.context` | correlations, their differences and their standard errors |
| Output | `write_cross_trait_fit(path, fit, ...)` | `summit.context` | writes the fit with derived quantities and their uncertainty |

With several chromosomes, `CrossTraitMomentPlan` requires `full_same_person`,
the same-person matrix computed from each person's kernel diagonals summed over
chromosomes. The sum of the same-person matrices of the single chromosomes
cannot replace it, because that sum omits the products of diagonals from
different chromosomes. The fit does not accept ordinary GWAS summary
statistics.

`mode` of `chromosome_gram` sets how the reference's moments between different
people are adapted to the two traits' people. The default is `factorized`, and
[Reference
assumptions](Cross-trait-response-covariance.md#reference-assumptions)
describes the four modes. A comparison of the modes shows how much the
estimates depend on the reference assumptions. The mode does not change the
estimated quantity.

Within a cross-trait analysis, each trait's own fit (X with X) uses the same
mode as the cross-trait fit. By default, all of `Omega_XX`, `Omega_YY` and
`Omega_XY` are therefore estimated with `factorized`. The separate within-trait
chromosome fit `fit_transferred_chromosome_models` instead corrects the
different-person moments for the trait's context distribution, which is the
`factorized_plus_residual` treatment ([Chromosome
LD](Chromosome-LD-and-annotation-prediction.md#transferring-a-shared-reference-to-a-trait)).

## Uncertainty and interpretation

`baseline_rg` is the correlation of the additive effects at context value 0,
the mean of the cohort that coded the contexts. `centered_baseline_rg` is the
correlation at each trait's own mean context. The orthogonal responses are the
responses of a trait after removal of their genetic association with the
centered baseline. Report the exposure units and the context covariance matrix
with the results.

The jackknife deletes one SNP block at a time from the trait statistics while
holding the reference fixed, and pairs the blocks of the X, Y and XY fits.
`derived_uncertainty(..., method="delta")`, the default, propagates the joint
covariance of `Omega_XX`, `Omega_YY` and `Omega_XY` into the derived quantities
by the delta method. `method="jackknife"` recomputes each derived quantity in
every replicate. Both methods include the covariance among the three estimates.
A difference, such as response correlation minus baseline correlation, requires
these paired standard errors, because the confidence intervals of the two
correlations do not include their covariance. The cross-trait fits use the
jackknife alone, without the between-block term of SUMMIT-GxE.

The aggregate orthogonal-response correlation measures the response that the
two traits share after removing each trait's genetic association with its
baseline, weighted by the context covariance matrix. This correlation
summarizes all contexts together and cannot be interpreted as the direction of
an intervention.

[Fitting and
uncertainty](Cross-trait-response-covariance.md#fitting-and-uncertainty) lists
the sources of error that the standard errors do not include. For two binary
traits, use [cross-trait PCGC](Binary-traits-and-PCGC.md#cross-trait-pcgc)
(`summit ldscore binary`, then `summit fit binary --step cross`). The
assumptions of cross-trait PCGC about ascertainment and sample overlap are
described on that page.