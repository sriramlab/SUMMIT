# Independent-pilot calibration of the regional scale test

An interaction between SNPs can appear or disappear when the phenotype is
transformed. `summit epistasis --step scale-test` asks whether some Box-Cox
power in a declared interval makes a supplied block of q interaction
coefficients zero, given the additive, dominance, covariate and other
interaction terms of the model
([Test of the phenotype scale](wiki/Epistasis.md#test-of-the-phenotype-scale)).
It assumes independent people. It reports the largest P value over the
interval, which is conservative.

`--step scale-test-honest` tests the same null hypothesis in a sample split in
two. The pilot part chooses a set of plausible powers and the contrast to
test. The other part, the confirmation sample, tests that contrast over this
set. This page gives the construction, the reason why the test is valid, and
its limits. The step is experimental.

## Construction and validity

Let A denote the pilot data and B the confirmation data, which must be
independent of A. The features must be fixed without using the phenotypes of
either part, or learned in a third sample. Both parts must target the same
population regression and code the features and covariates in the same way.
Disjoint sample IDs do not make the parts independent when they contain
relatives, share random effects or were selected on the outcome.

For each power lambda, the P value of a block is that of a Wald test with
HC3 heteroskedasticity-consistent covariance, called pointwise below. On A,
the powers that the test of the full block at level gamma does not reject form

```text
C_A = {lambda : p_A,full(lambda) >= gamma}.
```

SUMMIT keeps an outer approximation of this set. It discards an interval of
powers only when the upper bound of the P value over the whole interval is
below gamma. Intervals that remain undecided are kept, and the set can have
several separate pieces. Let lambda0 be a power that makes the block zero.
When the pointwise HC3 test is valid at lambda0, P(lambda0 not in C_A) <=
gamma + o(1).

At the power with the largest pilot P value, the anchor, SUMMIT estimates d,
the derivative of the coefficient vector with respect to the power. This is
the direction in which the coefficients move when the scale changes. When
q > 1 and a Wald test of d in the pilot has P < 0.01, the tested contrast L
has q − 1 rows with L d = 0, which removes this direction. Otherwise L keeps
all q coefficients. The threshold 0.01 affects power and not the validity of
the test, since either choice of L is fixed given A.

For each lambda in C_A, B fits the transformed outcome and computes

```text
eta_B(lambda) = L beta_B(lambda),
W_B(lambda) = eta_B' [L V_B(lambda) L']^-1 eta_B,
p_B(lambda) = chi2_rank(L).sf(W_B(lambda)),
```

where V_B is the HC3 covariance of the coefficients and chi2_r.sf the upper
tail of the chi-square distribution with r degrees of freedom. At a power that
makes the block zero, L beta(lambda0) = 0 for every L chosen in the pilot.
This holds whether or not d is well estimated, and also when lambda0 lies at
an end of the interval. The model keeps every original effect. The removed
direction is still adjusted for and is only left out of the test.

The reported P value `p_upper` is an upper bound of

```text
p_honest = min(1, gamma + sup_{lambda in C_A} p_B(lambda)),
```

with sup(empty) = 0. For alpha > gamma, the probability of a false rejection
is at most

```text
P(lambda0 not in C_A)
  + P(p_B(lambda0) <= alpha-gamma, lambda0 in C_A)
<= gamma + (alpha-gamma) + o(1) = alpha + o(1).
```

The second term follows by conditioning on A. The pilot may therefore choose
the set of powers, the anchor and the contrast in any way, as long as the
confirmation phenotypes play no part in these choices. The argument needs no
bound on a Taylor remainder for the population coefficients, and no
correction of the degrees of freedom for an estimated power.

This is the approach of
[Berger and Boos (1994)](https://doi.org/10.1080/01621459.1994.10476836) to
nuisance parameters, which maximizes the P value over a confidence set. Here
the confidence set and the contrast come from an independent pilot.

## Power and limits

Suppose that the coefficients cross zero at one power inside the interval.
With a pilot of size m and a confirmation sample of size n, the pilot
estimates this power and the direction d with errors of order m^-1/2. Along
the contrast L, the coefficients then vary over C_A only by an amount of order
1/m. When sqrt(n)/m tends to zero, the supremum behaves like the P value of a
single chi-square test with q − 1 degrees of freedom. The test then rejects a
true null hypothesis at a rate near alpha − gamma. Gamma may be made smaller in larger samples if the
pilot test stays accurate that far in the tail.

The same holds when the power lies at an end of the interval, because the
direction comes from independent data. The construction differs from
minimizing the q-dimensional statistic of B over lambda and comparing the
minimum with q − 1 degrees of freedom. At an end of the interval that
comparison rejects too often.

Power is lower when the pilot is small, when the data barely determine the
power, when C_A is wide or has several pieces, and when the search ends before
the bounds are tight. The rejection rate under the null can be below alpha. A
contrast chosen in the pilot can miss some alternatives. When C_A is empty,
the pilot itself rejects every power, and the reported P value is gamma.

HC3 is asymptotic. It is sensitive to dependence between people, to high
leverage and to features carried by few people. The argument above assumes
that both parts have the same population regression. The same ancestry label
does not guarantee this for two different populations. The test has no
polygenic covariance term. For people related through polygenic effects, see
[Continuous scale inference with genomic covariance](epistasis_genomic_scale.md).
The calibration at genome-wide significance thresholds has not been
established.

## Public workflow

The input is a NumPy NPZ file with these arrays, all with one row per person
in the same order.

| Array | Contents |
|---|---|
| `features` | N × p interaction features, such as products of two allele counts |
| `fixed_effects` | N × k covariates, additive and dominance terms, with an intercept |
| `phenotype` | N positive raw measurements |
| `sample_ids` | N unique IDs |
| `pilot_mask` | N Boolean values, true for the pilot, fixed before the analysis |

The file is participant-level. Code the features in the same way for everyone.
Features whose weights were learned from the phenotypes of the pilot need a
third independent sample, because the mask separates only two.

```bash
summit epistasis --step scale-test-honest arrays.npz --out result.json \
  --groups groups.json --lambda-min -2 --lambda-max 2 --alpha 0.000625 \
  --gamma 0.0000625 --max-pilot-evaluations 257 --max-evaluations 257 \
  --threads 1 --memory-gib 8
```

`groups.json` maps names to lists of zero-based feature indices, and without
it all features are tested jointly. `--alpha` is the level of each test with
its multiplicity correction included, here 0.05/80 for 80 tests, and `--gamma`
(default alpha/10) is spent within it. `--max-pilot-evaluations` and
`--max-evaluations` cap the number of powers computed in the pilot and in the
confirmation sample. Larger values can tighten the bounds and leave the null
hypothesis unchanged.

For each test, the output gives the pilot set of powers
(`pilot_confidence_set`), the anchor, the P value of the direction
(`pilot_direction_p`), the contrast, the bounds `p_upper` and `p_sup_lower`
and a status. A test rejects when `p_upper` is below alpha. The output also
holds SHA-256 digests of the ordered pilot and confirmation IDs, and no
individual ID. The step does not overwrite an existing output.

The Python function is
`summit.epistasis.scale_honest.boxcox_honest_scale_test`.

## Optional pilot-score hybrid

A block can have few nonzero coefficients. `--contrast-mode hybrid` then adds
a single contrast learned in the pilot to the joint test of the block. The
joint test keeps all q coefficients in this mode.

Let b and V be the estimates of the block and their HC3 covariance in the
pilot, at the anchor. Each b_j is shrunk toward zero by sqrt(2 log(q)) times
its pilot standard error (soft thresholding), which gives b_s. When every
coefficient shrinks to zero, b_s = b. The direction of the score is
V^-1 b_s. When the pilot test of d has P < 0.01, the component along V^-1 d is
removed, so that the resulting direction l satisfies l'd = 0. The sign of l
makes l'b nonnegative. The confirmation sample then tests l'beta with a
one-sided test in this direction, which uses the replication of the sign seen
in the pilot. All original coefficients stay in the model.

At each power, the joint P value p_o and the score P value p_s are combined
by Bonferroni correction, and the reported bound covers

```text
min(1, gamma + sup_{lambda in C_A} min(1, 2 min(p_o(lambda),p_s(lambda)))).
```

Given the pilot, both contrasts are fixed. At a power that makes the block
zero, the combined P value is valid by Bonferroni, without independence of its
two parts, and the argument above applies again. The two are combined at each
power before the supremum is taken, which is never more conservative than
combining the two suprema, because

```text
sup_lambda min(p_o(lambda),p_s(lambda))
    <= min(sup_lambda p_o(lambda),sup_lambda p_s(lambda)).
```

The joint test keeps the full block for the following reason. Suppose that
beta(lambda) = a(lambda) b with a(lambda) > 0. No power makes the block zero,
yet removing the derivative of beta would remove the whole signal. A block of
one coefficient has no added score and no Bonferroni factor, and neither has a
block for which the pilot gives no usable score. The hybrid is not always more
powerful than the joint test alone. Choose the mode, the split and the
thresholds before the analysis.

At each evaluated power, the output reports how concentrated the information
on a coefficient is. With IF_i the influence of person i on the coefficient,
it gives (sum_i IF_i^2)^2/sum_i IF_i^4, an effective number of people, and
max_i IF_i^2/sum_i IF_i^2, the largest share of one person. Values below 100
or above 0.1 set a flag. A flag means that a few people carry most of the
information despite a large N. Treat a rejection with a flag as uncertain. The
flags do not change the P values, remove people or guarantee calibration, and
they depend on how the features are coded. A test that does not reject does
not show that the genetic effects are additive on some scale.
