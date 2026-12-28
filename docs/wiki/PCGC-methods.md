# PCGC methods

PCGC (phenotype-correlation genotype-correlation regression) estimates
liability-scale genetic variance from case–control data. This page contains the
estimating equations of additive PCGC. [Binary
traits](Binary-traits-and-PCGC.md#liability-scale-heritability-by-pcgc)
describes the inputs and commands, and [Generalized G×E
PCGC](Generalized-GxE-PCGC.md) describes context-dependent SNP effects. For the
covariance between two traits, including binary–quantitative pairs, see
[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md).

## Risk adjustment and estimating equations

Let K be the population prevalence and P the fraction of cases in the
analyzed sample. Sampling is assumed to depend on case status alone. Person
i has case status y_i (1 for a case, 0 for a control) and population risk
k_i, the probability of being a case in the population given the covariates.
SUMMIT computes

```
a   = K (1-P) / [P (1-K)]
p_i = k_i / [k_i + a (1-k_i)]
z_i = (y_i-p_i) / sqrt[p_i (1-p_i)]
d_i = normal_pdf(normal_quantile(k_i)) sqrt[p_i (1-p_i)] / [k_i (1-k_i)]
```

Here a is the ratio of the sampling probabilities of a control and a case,
p_i is the probability that person i is a case in the sample, z_i the
standardized case–control residual and d_i the risk sensitivity. d_i is the
derivative of p_i with respect to the liability, divided by √(p_i(1 − p_i)).

X is the N × M matrix of genotypes, each SNP scaled by its population mean and
standard deviation (SD). A_ja ≥ 0 is the weight of SNP j in annotation a, and
M_a = Σ_j A_ja. The genetic relationship matrix of annotation a is
`G_a = X diag(A_a) X.T / M_a`, and θ_a is the liability-scale genetic variance
of annotation a. To first order in the liability correlation of two different
people i and j,

```
E[z_i z_j] = d_i d_j sum_a theta_a G_a(i,j).
```

The liability variance that remains after the covariates, genetic variance
included, is fixed at one. The environmental variance is not fixed to one on
its own.

The default estimator, `pcgc`, uses `B_a = diag(d) G_a diag(d)` and the
response `v = d*z`. Its equations are

```
H_ab = trace(B_a B_b) - dot(diag(B_a), diag(B_b))
b_a  = sum_j A_ja [(X_j.T v)^2 - sum_i X_ij^2 v_i^2] / M_a
H theta = b
```

The subtractions remove the terms of each person with themselves. The equations
estimate the genetic components directly, without a separate residual-variance
parameter. Estimates are unconstrained. SUMMIT computes the traces in H from
`--nvecs` random vectors instead of from the full matrices. The fit fails when
H is singular or its symmetric part is not positive definite. With too few
random vectors, this can occur even when the exact matrix is positive definite.

Population risks can be supplied, or fitted by a probit likelihood with an
intercept that accounts for case–control sampling. Covariates must have full
rank and must not separate cases from controls perfectly. The trait moments
must be computed from the genotypes. Logistic GWAS estimates and their standard
errors cannot be used in these equations.

The covariate predictor of person i is the probit linear predictor, η_i =
Φ⁻¹(k_i). In the liability model, it is independent of the genetic value and
has population variance V_cov. The conditional estimates θ refer to a liability
variance of one given the covariate predictor. The marginal estimates
`theta/(1+V_cov)` express the same components as shares of the total liability
variance. With supplied risks, a known population V_cov can be given with
`--binary-covariate-variance`. Otherwise SUMMIT estimates V_cov from the risks,
with cases and controls weighted to their population shares. The field `risk`
of `OUT.binary.json` records the prevalence, the source of the risks and V_cov
(`covariate_variance`) with the estimates.

The jackknife holds the risk fit and the prevalence fixed. It also omits the
covariance between SNP blocks that arises because every block uses the same
people. Write ĥ for the estimated heritability, N for the sample size and M for
the number of SNPs. The omitted covariance grows with ĥ·N/M, and its effect on
the standard errors is described under [Binary
traits](Binary-traits-and-PCGC.md#standard-errors-and-interpretation).

## Estimators (`--method`)

[Binary traits](Binary-traits-and-PCGC.md#estimators) describes when to use
each estimator. The estimators differ in the features of the reference and in
the response.

| Method | Reference features and response | Limit |
|---|---|---|
| `liability` | features X, response z, with every k_i equal to K, and one scalar conversion of the Haseman–Elston regression of z_i z_j | individual risks equal to the prevalence |
| `pcgc` | features diag(d) X, response d*z | first-order liability approximation, and unprojected genotypes on the population scale |
| `pcgc-inverse` | features X, response z/d | different weighting of pairs of people, and possibly heavy-tailed noise |
| `pcgc-basis` | features diag(φ_q) X for each basis column φ_q, combined with d = Φc | the basis must reproduce d exactly |
| `pcgc-ld` | LD of an independent population sample, with a risk factor | risk weights independent of genotypes, and a matched reference |

For `pcgc-basis`, Φ is the N × Q matrix of the columns named by
`--binary-basis-columns`, φ_q its column q, and c the coefficients of
`--binary-basis-coefficients`. The basis reproduces d exactly when
d = Φc holds for every person. Forming d = Φc before the calculation then
gives the same result as combining the basis kernels afterward. The kernel of
an off-diagonal basis pair includes both orientations, and its coefficient is
therefore c_q c_r without a factor of two. Study-specific preparation
computes the reference moments and the trait moments in two genotype passes.

## Population LD approximation

For an independent population reference of n_ref people with scaled
genotypes X, `pcgc-ld` computes

```text
L_pop(j,b) = sum_k A_kb [(X_j.T X_k)^2 - sum_i X_ij^2 X_ik^2] / [n_ref (n_ref - 1)].
```

It then approximates the study's normal matrix by

```text
H_ab ≈ [(sum_i d_i^2)^2 - sum_i d_i^4] sum_j A_ja L_pop(j,b) / (M_a M_b).
```

The bracket equals the sum of d_i² d_j² over pairs of different people. The
approximation assumes that the risk weights d are independent of the
genotypes in the study and that the reference matches the study population.
Case–control selection can make risk weights and genotypes dependent. Study
and reference must have disjoint samples and the same SNPs, alleles and
population genotype scale.

The additive methods use genotypes that are not projected on covariates. In
general, projecting the d-weighted genotypes is not equivalent to weighting the
projected genotypes. In addition, projecting binary residuals whose variance
differs between people creates correlated noise between people. Risk covariates
are assumed to be unaffected by genotype. The G×E fit can project the genotypes
on ancestry principal components before context and risk weighting, as its
[covariate-adjustment section](Generalized-GxE-PCGC.md#covariate-adjustment)
describes.

## SNP-block standard errors

The jackknife deletes target SNPs, the SNPs whose trait moments enter the
right-hand side. Source SNPs are the SNPs of the reference kernels, and they
are held fixed. With F = diag(d) X, the features of `pcgc`, the reference
moment of target SNP j with the annotation-b kernel is

```text
U_jb = sum_k A_kb [(F_j.T F_k)^2 - sum_i F_ij^2 F_ik^2],
```

which SUMMIT computes with the random vectors. Let `rhs_j` be the trait
moment of SNP j, the bracket in `b_a` above. For retained target SNPs T, the
equations are

```text
H_ab(T) = sum_(j in T) A_ja U_jb / [M_a(T) M_b(full)]
b_a(T)  = sum_(j in T) A_ja rhs_j / M_a(T)
H(T) theta(T) = b(T).
```

Because the source kernels and source annotation masses M_b are held fixed,
each replicate estimates the component parameters of the full genome. The
matrix H(T) can be asymmetric, and the equations are solved without
symmetrizing it.

By default SUMMIT divides the SNPs, in the order of the genotype file, into
200 contiguous blocks. For J blocks and replicate mean theta_bar, the
coefficient covariance is

```text
Cov_JK(theta) = (J-1)/J * sum_b (theta_-b - theta_bar)(theta_-b - theta_bar).T.
```

Order the SNPs by chromosome and position, with blocks large enough to contain
local LD. `--njack` selects another number of blocks, at least two and at most
the number of SNPs. Both conditional and marginal standard errors are reported.

These deletions hold the people, the case fraction, the prevalence, the risks,
the population scales and the random vectors fixed. The standard errors
therefore exclude the uncertainty in these quantities. With overlapping
annotations, coefficients describe conditional contributions. Negative moment
estimates are reported without truncation.

## Limits of inverse weighting

Let C be a risk covariate. Without genetic effects,
`Var(z/d | C, sampled) = 1/d(C)^2`. With strong continuous risk factors,
inverse weighting can be unstable or have infinite variance. Suppose that C is
normal in the population, with risk predictor `eta = gamma*C - t`, where t is
the liability threshold. The integrand of the second moment in the lower tail
is then proportional to

```text
exp[((gamma^2-1)*C^2 - 2*gamma*t*C + t^2)/2] / |gamma*C-t|.
```

With both tails, the second moment is infinite for `gamma^2 >= 1`. This result
is specific to this normal model. Inverse weights are not clipped, because
clipping changes the estimating equation.

## Cross-trait Python API

`summit.pcgc.cross.prepare_pair` accepts one genotype file that covers all
cohorts, each cohort's sample rows and its risk model. A quantitative
response must use a known population residual scale. `fit_pair` estimates
the genetic covariance and correlation. The correlation is undefined if
either estimated genetic variance is not positive. The derivation follows
the first-order approach of Weissbrod, Flint and Rosset (2018).

The method assumes that each cohort's inclusion probability depends only on its
own case status. Shared controls that are selected by joint eligibility may not
satisfy this assumption. Shared people must be identified individually, because
the same-person correction depends on the product of their two responses, which
cannot be derived from an overlap count or an ordinary phenotype covariance.

For trait t with basis column φ_t, the features are F_t = diag(φ_t) X. Without
projection, `F_1.T F_2 = X.T diag(phi_1*phi_2) X` is symmetric. Write L_(uv,rs)
for the reference moment of the generalized symmetric representation between
the products of basis columns u, v and r, s, where column 0 is φ_1 and column 1
is φ_2. The ordered rectangular reference moment is then
`L_(01,01)/2 - L_(00,11)`. Within-trait and cross-trait moments are computed in
the same two genotype passes. Standard errors use paired SNP-block deletions
and the joint delta method.

The status of this Python interface is experimental. The method has been
evaluated in simulations only. The command-line cross-trait analysis,
`summit fit binary --step cross`, uses the separate joint preparation of
[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md).

## References

The liability approximation follows Golan, Lander and Rosset (2014).
SUMMIT's full-genome moments and target-SNP deletion equations differ from
the normalization, LD windows and resampling used by
[PCGC-s](https://github.com/omerwe/PCGCs) and
[S-PCGC](https://github.com/omerwe/S-PCGC), and their summary files are not
interchangeable.

- Golan D, Lander ES, Rosset S. Measuring missing heritability: inferring the
  contribution of common variants. *Proc Natl Acad Sci USA* 111, E5272–E5281
  (2014). [doi:10.1073/pnas.1419064111](https://doi.org/10.1073/pnas.1419064111)
- Weissbrod O, Flint J, Rosset S. Estimating SNP-based heritability and
  genetic correlation in case-control studies directly and with summary
  statistics. *Am J Hum Genet* 103, 89–99 (2018).
  [doi:10.1016/j.ajhg.2018.06.002](https://doi.org/10.1016/j.ajhg.2018.06.002)
