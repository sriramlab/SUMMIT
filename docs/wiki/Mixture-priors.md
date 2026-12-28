# Mixture priors for polygenic scores

The model of [`summit pgs`](Polygenic-scores.md#the-model) has, for each SNP
j, a vector b_j of Q context coefficients. The first is the baseline
coefficient and the others are the responses to the contexts. The default
prior is normal, b_j ~ N(0, Λ_j/M), where M is the number of SNPs. Without SNP
classes Λ_j equals the candidate covariance Λ for every SNP. With classes, Λ_j
= M Σ_k A_jk Λ_k / M_k, where A_jk is the weight of SNP j in class k, Λ_k the
covariance of class k and M_k = Σ_j A_jk ([Chromosome LD and annotation
prediction](Chromosome-LD-and-annotation-prediction.md#annotation-dependent-prediction)).
With a mixture prior, the covariance of each SNP is still Λ_j/M, but most SNPs
have small effects and a few have large ones. The mixture prior is fitted by
`fit_mixture_prediction` in Python or by the mixture solver of `summit pgs`.

## The mixture

```math
b_j \sim p\,N\!\left(0,\tfrac{1-f}{p}\,\Lambda_j/M\right)+(1-p)\,N\!\left(0,\tfrac{f}{1-p}\,\Lambda_j/M\right).
```

Here p is the probability of the large component and f the share of the total
variance in the small component. The covariance of b_j stays Λ_j/M, and both
components scale the whole Q × Q covariance together. The probability p lies
strictly between 0 and 1. The share f lies between 0 and 1, and with f = 0 the
small component is a point mass at zero. The choice p = f = 0.5 is equivalent
to the normal prior.

## Separate sparsity for baseline and response

`SeparateSparsitySpec(baseline=MixtureSpec(...), response=MixtureSpec(...), coupling=0)`
defines separate mixture indicators for the baseline and the response.
Partition Λ_j in the same way as Ω for
[`summit pgs`](Polygenic-scores.md#candidate-priors), with baseline variance
ω_00,j, amplification a_j and residual response S_j. The amplification part is
A_j = ω_00,j (1, a_jᵀ)ᵀ(1, a_jᵀ), D_j places S_j in the context block, and Λ_j
= A_j + D_j. The prior has four normal components with covariances (s_u A_j +
s_v D_j)/M. Here s_u takes the two values (1 − f)/p and f/(1 − p) of the
baseline `MixtureSpec`, and s_v those of the response `MixtureSpec`. The
covariance of b_j stays Λ_j/M.

The first coefficient defines the baseline. With the context recipe of
`fit_contexts`, the baseline is a person whose context columns are all zero,
at the discovery means. A zero baseline variance (ω_00,j = 0) and a prior with
S_j = 0, pure amplification
([Methods](Methods.md#amplification-and-residual-response)), are allowed.

By default the two indicators are independent, and the four components have
the products of their probabilities. `coupling` in (−1, 1) moves the joint
probabilities toward the largest positive or negative dependence that the two
marginal probabilities allow. The marginal probabilities, and therefore the
covariance, stay the same. Zero means independence. The coupling is a fraction
of that largest dependence and is not a correlation. SUMMIT does not estimate
it, and it is chosen on a calibration sample like p and f.

## Shrinking residual-response directions

`shrink_orthogonal_covariance(covariance, factors, environment_metric=H)`
shrinks a prior covariance along chosen directions before the prior is built.
H is the covariance of the context columns other than the baseline
([`summit pgs`](Polygenic-scores.md#context-recipe-and-prior)). The function
orders the eigen-directions of H^(1/2) S H^(1/2) by decreasing eigenvalue,
multiplies them by the Q − 1 `factors`, each between 0 and 1, and transforms
back. The baseline variance and the amplification stay the same. Directions
with equal eigenvalues need equal factors, since their individual directions
are not defined. `covariance` can be one Q × Q matrix or a stack of them, one
per SNP class. Estimate H, the directions and the prior covariances in the
discovery people.

## Python

The example continues the [PGS API example](PGS-API.md#example), which defines
`traits`, `source`, `omega` and `H`, and runs inside its first `with` block.

```python
from summit.prediction import (
    MixtureSpec, SeparateSparsitySpec, MixtureSolverSpec,
    fit_mixture_prediction, plan_mixture_prediction, shrink_orthogonal_covariance,
)

options = dict(storage="stream", block_size=128, threads=8, memory_bytes=16 * 2**30)
plan = plan_mixture_prediction(traits, source, **options)
mixtures = {
    ("trait1", "full"): MixtureSpec(probability=0.01, small_variance_fraction=0.1),
    ("trait1", "half"): SeparateSparsitySpec(
        baseline=MixtureSpec(0.01, 0.1), response=MixtureSpec(0.1, 0.2), coupling=0.3),
}
models = fit_mixture_prediction(
    traits, source, output="mixture_models", mixtures=mixtures,
    solver=MixtureSolverSpec(rtol=1e-7, max_sweeps=100),
    checkpoint="mixture_checkpoint.npz", **options)
shrunk = shrink_orthogonal_covariance(omega, [1.0, 0.5, 0.0], environment_metric=H)
```

`mixtures` maps each (trait ID, candidate ID) to one mixture, and every
candidate needs one. `MixtureSpec(probability, small_variance_fraction)` holds
p and f. The fit writes ordinary model directories, which can be scored with
[`summit pgs`](Polygenic-scores.md#score-new-people) and `score_prediction`.
Residual variances may differ between people, fixed covariates may be
collinear, Λ may be singular, and traits may have different people. Q is at
most 32, and `storage` is `stream`, `compact` or `packed`.

## Command line

In the [fit specification](Polygenic-scores.md#fit) of `summit pgs`, set the
solver to the mixture solver.

```json
{
  "solver": {"kind": "mixture", "rtol": 1e-7, "max_sweeps": 100}
}
```

Then add a `mixture` field to every candidate. `probability` is p and
`small_variance_fraction` is f.

```json
{
  "mixture": {"probability": 0.01, "small_variance_fraction": 0.1}
}
```

For separate sparsity, the candidate field holds both mixtures and the
optional coupling.

```json
{
  "mixture": {
    "kind": "separate_sparsity",
    "baseline": {"probability": 0.01, "small_variance_fraction": 0.1},
    "response": {"probability": 0.1, "small_variance_fraction": 0.2},
    "coupling": 0.3
  }
}
```

The steps `--step plan`, `fit` and `score` and the options `--checkpoint` and
`--resume` work as for normal priors. The normal solver refuses candidates
with a `mixture` field. The fit does not choose among several mixtures.
Compare them on a calibration sample with `select_and_calibrate` ([PGS
API](PGS-API.md#calibration-and-evaluation)).

## Computation and convergence

The fit approximates the posterior by a distribution that is independent
across SNPs and joint over the Q coefficients of each SNP, by variational
Bayes. It updates the SNPs block by block and keeps the genotype
cross-products within each block in memory. Candidates with the same residual
variances share these cross-products.

No genome-wide LD matrix is formed. The stored cross-products take memory
proportional to M × `block_size` × Q² for each group of traits with the same
residual variances. The planner adds the posterior and fixed-effect caches.
Compact storage adds a cache of N × M bytes for hard calls, and streaming
avoids it. Run the planner on the real traits and candidates before choosing
these settings. Time a short run with the full candidate list before the full
fit.

The fit compares its updates and the orthogonality of the fixed effects with
residuals recomputed independently. The saved model records
`method="mixture_vb_fixed_point"`, the convergence error and its threshold.
The result is a fixed point of the variational updates. It may not be the
exact posterior or a global optimum, and another program with a different
update order, starting point or stopping rule can give different weights.

Checkpoints save the weights, the residuals and the history of the objective
after each complete sweep over the SNPs. The residuals are recomputed from
the genotypes after the first sweep and every `residual_refresh` sweeps
(default 5), and an appreciable numerical drift stops the fit. Resuming needs
the same inputs, solver settings and SUMMIT version. Rebuilding the caches
after a restart takes another pass over the genotypes. Existing model
directories are never overwritten. [Installation](Installation.md) gives the
build requirements of the compiled extension.

The Python function also accepts `initial_weights`, one finite array per
candidate, to start a new fit. Use either `initial_weights` or a checkpoint.

## Comparing with other PGS software

Before comparing with another program, match the people, the SNPs, the counted
alleles and the genotype variance used to standardize, either the sample or
the Hardy–Weinberg variance. Also match the phenotype units, the fixed
covariates, the residual variance, the total genetic variance and the mixture
settings. In some programs, the prior variance of a SNP's effect per allele is
proportional to v_j^α, where v_j is the variance of its allele count. On
standardized genotypes, this corresponds to covariance weights proportional to
v_j^(1+α), which can be given by an `AnnotationDesign` with one class
([Chromosome LD and annotation
prediction](Chromosome-LD-and-annotation-prediction.md#annotation-dependent-prediction)).
Express the prior and the residual variance in the variance units of the
phenotype after the covariates, without assuming unit variance.
