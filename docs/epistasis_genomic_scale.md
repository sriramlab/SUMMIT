# Continuous scale inference with genomic covariance

An interaction between SNPs can appear or disappear when the phenotype is
transformed. `summit epistasis --step scale-test`
([Test of the phenotype scale](wiki/Epistasis.md#test-of-the-phenotype-scale))
asks whether some Box-Cox power of a positive phenotype removes a supplied
interaction. It assumes independent people. This page describes a second
version of the test, for people whose phenotypes are correlated through
polygenic effects, such as related people. It runs from Python only, with the
module `summit.epistasis.scale_polygenic`, and is experimental.

The tested features must be defined from genotypes alone, such as the product
of two allele counts. A score whose weights were learned from phenotypes is
not a valid feature here. The training phenotypes are genetically correlated
with those of the tested people, and the test would have to condition on
them. For such scores use the conditional polygenic procedure of
[`summit epistasis`](wiki/Epistasis.md#independently-trained-trans-scores),
which has no scale test.

## Model and pointwise inference

The people are split into two disjoint parts. Part A estimates the variance
components, and part B estimates and tests the interaction coefficients.
Choose the split, the features, the covariates and the tested groups of
coefficients before looking at the phenotypes.

Write g_lambda(Y) for the Box-Cox transform of the phenotype Y with power
lambda. C holds the covariates and the genetic main effects, F the interaction
features and e the residual. For a power lambda that removes the interaction,
the model is

```text
g_lambda(Y) = C alpha_lambda + F beta_lambda + e_lambda,
Cov(e_lambda | genotypes, covariates) = sum_k theta_k(lambda) K_k,
```

with theta nonnegative. The kernels K_k describe the additive polygenic
effects, one kernel for each supplied context along which they may change, the
dominance effects, and the residual variance, one kernel for each supplied
column of residual variances. No kernel describes shared environment. The
model needs to hold only at the power that
removes the interaction. With Gaussian errors the test below is exact when the
covariance is known. Otherwise a central limit theorem must hold for each
fitted coefficient. A large sample does not guarantee this when a few people
carry most of the information on a coefficient.

On part B let P_C project out C, and set R = P_C F, H = R'R and W = R H^{-1}.
All columns of F stay in the model, even when only one group of them is
tested. The estimate and its covariance are

```text
beta_hat_B(lambda) = W' g_lambda(Y_B),
V_B(lambda) = sum_k theta_k(lambda) G_k,  G_k = W' K_BB,k W.
```

For an identifiable group J of coefficients, beta_J' V_JJ^{-1} beta_J follows
a chi-square distribution with |J| degrees of freedom when beta_J = 0 and the
covariance is known. The coefficients of other groups may differ from zero. W
uses no phenotype of part A, and genetic covariance between A and B therefore
leaves this distribution unchanged.

Part A gives theta, after the projection P_A that removes both C_A and all of
F_A. The estimator is a Haseman-Elston regression with nonnegative
coefficients. It uses the moments m_k = y_A' P_A K_AA,k P_A y_A of the
transformed phenotype y_A and a randomized estimate of T_kl = tr(P_A K_k P_A
K_l) from the genotypes. With D_kk = sqrt(T_kk), h = D^{-1} T D^{-1},
b = D^{-1} m and eta = D theta, it solves

```text
eta_hat = argmin_{eta >= 0} (eta' h eta / 2 - b' eta).
```

The moments and this solution are computed again at each power, because
variance components of the untransformed phenotype do not carry over to a
transformed one. A and B use the same phenotype unit.

With an estimated covariance the test is asymptotic. For a group of fixed size
it is enough that

```text
|| V_JJ^{-1/2} (Vhat_JJ - V_JJ) V_JJ^{-1/2} || -> 0 in probability
```

and that the standardized coefficient is asymptotically normal. By Slutsky's
theorem, theta_hat_A and beta_hat_B need not be independent. The condition
concerns the covariance of the tested coefficients, and it is stronger than
convergence of each variance component. It also needs enough random vectors in
the estimate of T. Features carried by few people, variance components that
the data barely identify, a wrong model and a small part A can all break it. A
variance component estimated as zero is no evidence that the corresponding
genetic effects are absent.

## Continuous union null

The null hypothesis states that one power in the declared interval sets all
coefficients in J to zero. If the P value p(lambda) is valid at that power,
the largest P value over the interval, sup_lambda p(lambda), gives a
conservative test. The model does not have to hold at other powers. The
largest P value among sampled powers is only a lower bound of this supremum
and cannot justify a rejection.

The search reports this lower bound (`p_sup_lower`) and an upper bound that
covers every power between the sampled ones (`p_upper`). It rejects only when
the upper bound is below the significance level. A power with a P value above
the level ends the search without a rejection. A search that ends with the two
bounds on either side of the level is reported as unresolved.

The upper bound over an interval with center c and radius r uses the
derivatives of the Box-Cox transform in lambda up to order d. The remainder
for person i satisfies

```text
|R_i| <= r^(d+1) |t_i|^(d+2)
          exp(max(0, c t_i + r |t_i|)) / ((d+1)! (d+2)),
```

where t_i is log(Y_i) minus the mean log phenotype of part A. Write
y_A^(j)(c) for the j-th derivative of the transformed phenotype at c. For
kernel k, the triangle inequality in its seminorm and ||K_k|| <= tr(K_k) give

```text
delta_k <= sum_{j=1}^d r^j/j! ||K_k^(1/2) P_A y_A^(j)(c)||
             + sqrt(tr(K_k)) ||R_A||,
|m_k(lambda)-m_k(c)| <= 2 sqrt(m_k(c)) delta_k + delta_k^2.
```

The constrained objective is strongly convex, and therefore

```text
||eta_hat(lambda)-eta_hat(c)|| <= ||b(lambda)-b(c)|| / lambda_min(h) = E,
```

where lambda_min(h) is the smallest eigenvalue of h. The bound follows from
adding the variational inequalities of the two problems. It holds also when
different components are zero at the two powers. Since each G_k is positive
semidefinite,

```text
-E S <= Vhat(lambda)-Vhat(c) <= E S,   S = sum_k G_k / D_kk.
```

An interval gets an upper bound below 1 only when Vhat_JJ(c) - E S_JJ is
positive definite, with a margin for rounding. For a direction d_J fixed at
the center, the Taylor coefficients of W' y_B bound the change A of the
numerator, and the variance is at most d_J' (Vhat(c) + E S) d_J. Hence

```text
Wald(lambda) >= max(0, |d_J' beta_hat(c)|-A)^2
                / [d_J' (Vhat(c)+E S) d_J].
```

The direction Vhat(c)^{-1} beta_hat(c), the best one at the center, gives the
bound of the joint test. The bounds allow for rounding in double precision
without formal interval arithmetic.

With `contrast_mode="omnibus_sparse"`, each power combines the joint P value
p_full with p_sparse, the smallest single-coefficient P value after Bonferroni
correction, as min(1, 2 min(p_full, p_sparse)). This can gain power when few
coefficients differ from zero and loses power otherwise. The two are combined
at each power before the supremum is taken. The default is the joint test,
`"omnibus"`.

## Computation and interpretation

`prepare_polygenic_scale` computes the matrix W, all G_k in one pass over the
genotypes of part B, and the estimate of T in part A.
`boxcox_polygenic_scale_test` then tests one phenotype and can be called again
for others with the same people and design. No matrix with one row and column
per person is formed.

In the example, `source_a` and `source_b` are two separate readers of the same
PLINK 1 genotypes, each opened with
`summit.prediction.genotype.FileGenotypeSource("cohort")`. `rows_a` and
`rows_b` are the row indices of the two parts, in increasing order, and
`variants` the indices of the SNPs of the kernels. The arrays `features`,
`fixed`, `contexts`, `noise` and `phenotype` have one row per person of the
genotype file. `fixed` includes an intercept, the covariates and the main
effects. `contexts` starts with a column of ones, followed by any contexts
along which the additive effects may change. `noise` holds nonnegative columns
of residual variances, here a column of ones. `threads` is the number of
threads.

```python
from summit.epistasis.polygenic import PolygenicKernels, fit_kernel_scales
from summit.epistasis.scale_polygenic import boxcox_polygenic_scale_test, prepare_polygenic_scale
from summit.epistasis.scale_workflow import protected_scale_products

nn, tn, _ = protected_scale_products(threads)  # matrix products A B and A' B
scales = fit_kernel_scales(source_a, rows_a, variants, threads=threads)
kernels = [PolygenicKernels(source, rows, variants, scales, contexts[rows], noise[rows], threads=threads)
           for source, rows in ((source_a, rows_a), (source_b, rows_b))]
geometry = prepare_polygenic_scale(*kernels, features[rows_a], features[rows_b],
                                   fixed[rows_a], fixed[rows_b], nn=nn, tn=tn)
result = boxcox_polygenic_scale_test(geometry, phenotype[rows_a], phenotype[rows_b],
                                     bounds=(-2, 2), alpha=0.05)
print(result["tests"]["joint"])  # p_upper, p_sup_lower and status
```

`groups` maps names to lists of zero-based feature indices and replaces the
joint test of all features. `alpha` is the level of each test, with any
multiplicity correction included.

A rejection means that no Box-Cox power in the interval removes the
interaction under the model above. It does not cover other monotone
transformations and gives no causal interpretation. When the interaction was
found in the same people, the test is exploratory.

The test suite compares the calculations with dense matrices. Simulations have
examined the rejection rate only at significance levels near 5%. The
calibration at genome-wide thresholds, and with the covariance of real
phenotypes, has not been established.
