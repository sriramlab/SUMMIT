# Methods

This page derives the estimators and standard errors of SUMMIT for
quantitative traits. It describes what each reported estimate measures and
under which assumptions. Commands and examples are in the analysis guides,
listed on [Home](Home.md).

Binary traits use PCGC (phenotype-correlation–genotype-correlation regression),
which is described in [Binary traits](Binary-traits-and-PCGC.md) and
[PCGC methods](PCGC-methods.md). PCGC requires individual-level case–control
data, and the summary statistics of an ordinary logistic GWAS cannot replace
them. Models of gene-by-environment interaction (G×E) for two traits are
described in
[Cross-trait response covariance](Cross-trait-response-covariance.md), and
pairs of binary and quantitative traits with different context sets in
[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md).

## Notation

The table lists the symbols that the sections on heritability (h²), genetic correlation (rg) and G×E share.
Symbols used in a single section are defined in that section. The sections on kinship, rare variants, local
heritability, factor models, whole-genome predictors, repeated readings, event times and polygenic scores define
their own symbols and use some of these letters with other meanings.

| Symbol | Meaning |
|---|---|
| i, i' | people |
| j, j' | SNPs |
| k, l | annotations (SNP classes) |
| n, N | number of people in the GWAS of a trait; number of people in a G×E analysis |
| M | number of SNPs |
| `A_jk`, `M_k` | weight of SNP j in annotation k; mass of annotation k, `M_k = Σ_j A_jk` |
| `n_j`, `N_max` | GWAS sample size of SNP j; the largest `n_j` in the file |
| p, c | number of GWAS covariates besides the intercept (the rank of their matrix); the value of p that SUMMIT uses |
| `L_jk`, `L_j` | LD score of SNP j with the SNPs of annotation k; total LD score `Σ_k L_jk` |
| `V_j` | share of SNP j's variance left after adjustment for the covariates |
| X, `x_j` | genotype matrix, centered and scaled; its column for SNP j |
| `x̃_j`, ỹ, `N_eff` | SNP j and the phenotype after projection on the GWAS covariates, scaled to sum of squares `N_eff = n - p - 1` |
| y | phenotype |
| P | projection that removes the fixed effects |
| `n_F`, `r_P` | number of fixed-effect columns (the rank of their matrix), the intercept and contexts included; rank of P, `r_P = N - n_F` |
| Φ, `φ_i`, Q | context basis, one row per person, whose first column is 1; its row for person i; its number of columns |
| q, r | columns of the context basis, numbered from 0 |
| t, t' | pairs of basis columns (q, r) with q ≤ r, `Q(Q + 1)/2` in all |
| `Ω_k`, `ψ_h` | covariance of SNP effects across the basis for annotation k; coefficient of residual basis column h |
| `H_i` | leverage of person i in the fixed effects |
| T, D, O | matrix of the traces of products of two kernels (the kernel Gram matrix); its same-person and different-person parts |
| Γ | sums of the LD scores over target SNPs, from which T is formed |
| `N_R`, `N_S` | number of people in the reference and in the study |
| b, b' | jackknife blocks of SNPs, `n_B` in all |
| v | random vectors, `n_v` in all |
| θ | estimated coefficients |
| ⊗, ⊙ | Kronecker product; elementwise product |

## h² and rg from summary statistics

SUMMIT estimates h² by Haseman-Elston (HE) regression, which regresses the
products of two people's phenotypes on their genetic similarity. The moments of
this regression are sums of squared GWAS statistics, and the products of
kernels that it requires are sums of LD scores. No individual-level data of the
trait are used.

For the marginal linear-regression coefficient `β̂_j` of SNP j, with standard
error `se_j`, SUMMIT reconstructs a score statistic, the partial correlation of
the SNP and the phenotype times the square root of a sample size.

```text
z*_j = sqrt(N_max - c - 1) * β̂_j
       / sqrt(β̂_j² + (n_j - c - 2) * se_j²)
```

SUMMIT reads c from `--cov-rank`, from a `COV_RANK` or `P_EFF` column (outputs of `summit sumstats` contain
`COV_RANK`), or for rg from the `--pheno-rg-cov` files, and uses 0 when none is given. With c = p and statistics
from ordinary least squares (OLS), the reconstruction reproduces HE regression on the projected genotypes and
phenotype exactly. With c = 0, h² and the genetic covariance are both multiplied by about `(n - p - 1)/(n - 1)`.
The two factors cancel in rg. h² and rg use the same c for each trait.

Write `N* = N_max - c - 1` and `n*_j = n_j - c - 1`. Under the
linear-regression null, the variance of `z*_j` is `d_j = N*/n*_j`. SUMMIT
subtracts it to form the response `q_j`, and the design `C_jk` scales the LD
scores.

```text
q_j  = z*_j² - d_j
C_jk = N* L_jk / M_k
```

Under the LD-score model, in which the effect of SNP j has the variance
`Σ_k A_jk θ_k / M_k`, the expectation of `q_j` is `Σ_k C_jk θ_k`. The
coefficient `θ_k` is the part of h² that annotation k contributes.

By default (`--weight-mode he`), the HE equations use the annotation columns as
estimating instruments, `Σ_j A_jk (q_j - Σ_l C_jl θ_l) = 0` for every
annotation k. Where the equations also contain the residual variance, the
squared score enters as `1 + q_j`, which has mean 1 without a genetic signal.
Because the signal is kept on the scale of `N*`, traits with different SNP
sample sizes can share the reference calculations without an average-N
approximation.

`--weight-mode ldsc` instead solves

```text
θ = argmin_θ ||W^(1/2) (q - C θ)||²,
```

where W is the diagonal matrix of inverse working variances. The working
variance of SNP j is `d_j + N* h² L_j/M`, with h² the current estimate of the
total heritability. It is updated iteratively, and floors are applied only to
the weights. This is the weighting of LD score regression. Dividing each
equation by `d_j` gives the same fit as regressing `(n*_j/N*) z*_j² - 1`, the
squared score on the scale of SNP j's own sample size minus one, on
`n*_j L_jk/M_k` with the matching weights.

For two traits, write `d12_j = sqrt(d1_j d2_j)` and ρ for the overlapping
covariance of the two GWAS, the covariance of their z-scores that comes from
people in both studies ([Genetic
correlation](Heritability-and-genetic-correlation.md#genetic-correlation)). The
response for the genetic covariance is `q12_j = z1*_j z2*_j - ρ d12_j`, with
design `sqrt(N1* N2*) L_jk/M_k`. rg is each genetic covariance divided by the
square root of the product of the two traits' h² estimates. ρ is supplied or
estimated in a separate step. This step uses `d12_j` as its intercept column
and is repeated in every jackknife replicate. For two traits of one
`summit sumstats` output, the supplied value is the overlapping covariance
stored with them. All refits keep the same per-SNP sample scales.

This model assumes that ρ, on the scale of each SNP's own sample
size, is constant across SNPs. Shared genotype missingness with comparable
missing fractions in both traits and their overlap satisfies this assumption
to the usual large-sample approximation. Different contributing cohorts or
trait-specific missingness can violate it. The two N columns alone do not
determine SNP-specific overlap. For studies without shared people, ρ = 0.

The subtraction of `d_j` follows from the distribution of an OLS partial
correlation. It is exact for OLS statistics and only approximate for logistic
or meta-analysis statistics. The estimates also rest on the LD-score model
above, in which the variance of a SNP's effect depends on its annotations
alone.

Working-variance floors change only the regression weights, and h² and rg are
left unconstrained. For overlapping annotations, each component estimate is
the contribution of one annotation's coefficient. The heritability of the SNPs
in an annotation also includes the coefficients of the annotations that
overlap it.

### SNP-variance weights

LD scores computed with covariates contain a V column by default, and
`summit fit` then uses the weights below
([LD scores](LD-scores.md#covariates-and-snp-variance-weights)). Write `x̃_j`
for SNP j's genotypes after projection on the covariates, rescaled to sum of
squares `N_eff = n - p - 1`, which is unit variance on `N_eff` degrees of
freedom. Partial correlations use `x̃_j`, and the ordinary kernel is therefore
`Σ_j x̃_j x̃_jᵀ / M`, with every projected SNP at full weight. The genetic
relationship matrix (GRM) of the genotypes before adjustment, projected on the
covariates as in GCTA or RHE-mc, is `P X Xᵀ P / M`. On the scale of the
standardized genotypes, `P x_j = sqrt(V_j) x̃_j`, with

```text
V_j = (1 - R²_j)(n - 1) / (n - p - 1),
```

where `R²_j` is the squared multiple correlation of SNP j with the p
covariates. `V_j` is one minus the adjusted R². For an infinitesimal
model on the unadjusted genotypes, the ordinary fit targets approximately
`h² (1 - Σ_j λ_j R²_j)`, with weights `λ_j` that depend on LD. This target is
below h² when the covariates explain part of the genotype variance, as in
admixed cohorts.

With V, the LD scores weight partner SNPs by `A_j'k V_j'`, and the fit uses
`A_jk V_j` as instruments. This is HE regression with the kernels
`P X_k X_kᵀ P`, where `X_k` holds the genotypes of annotation k's SNPs, each
scaled by the square root of its weight. The solution is `θ_k = τ_k A^v_k`,
where `A^v_k = Σ_j A_jk V_j` and `τ_k` is the per-SNP effect variance of the
unadjusted genotypes. The equations are solved for the residual variance `θ_e`
as well, and `θ_k` and `θ_e` are in units of the variance of the adjusted
phenotype. SUMMIT reports

```text
σ²_k = τ_k M_k,   V_y = Σ_l σ²_l + θ_e,   h²_k = σ²_k / V_y
```

with the unweighted masses `M_k`. It also reports the h² of the SNPs in each
annotation, which includes the contributions of overlapping annotations, the
enrichment and τ. For rg, the genetic covariance of annotation k on the same
scale is `τ_12,k M_k / sqrt(V_y1 V_y2)`, where `τ_12,k` is the per-SNP effect
covariance of the two traits. The conversion is applied in every jackknife
replicate.

## Related individuals

Write ỹ for the phenotype and `x̃_j` for SNP j, both projected on the GWAS
covariates and scaled to sum of squares `N_eff = n - p - 1`, and
`K = Σ_j x̃_j x̃_jᵀ / M` for the GRM of the projected genotypes. With a set 𝓡 of
related pairs, the model is

```text
E[ỹ ỹᵀ | X] = σ²_g K + σ²_e I + Δ,     Δ_ii' unrestricted for (i,i') in 𝓡, zero elsewhere.
```

Δ contains any covariance between relatives beyond the kernel, for example from
untagged variants, household environment or indirect genetic effects. Let `K_𝓡`
equal K on the related pairs and 0 elsewhere, and `K_u = K - K_𝓡`. Removing the
pairs of 𝓡 from the HE quadratic form gives

```text
ỹᵀ K_u ỹ = ỹᵀ K ỹ - Σ_{(i,i') in 𝓡, ordered} K_ii' ỹ_i ỹ_i',
E[ỹᵀ K_u ỹ - ỹᵀ ỹ] = σ²_g {tr(K_u²) - N_eff}.
```

The estimator of `σ²_g` from these moments is unbiased for every Δ. It equals the
method-of-moments estimate in the two-kernel model `σ²_g K + σ²_r K_𝓡 + σ²_e I`.

The removed term is a sum over SNPs. The part subtracted from the moment
`z*_j²` is

```text
REL_M_j = N_eff⁻¹ Σ_{(i,i') in 𝓡, ordered} x̃_ij x̃_i'j ỹ_i ỹ_i'.
```

With c = p, `z*_j² = (x̃_jᵀ ỹ)² / N_eff` for OLS statistics. The h² response
`1 + q_j - REL_M_j` then gives `(N*/M) Σ_j (z*_j² - REL_M_j) = ỹᵀ K_u ỹ`
exactly. With c = 0 the correction has a relative error of order `p/n²`, by which the
derivative of `z*_j²` with respect to `(x̃_jᵀ ỹ)²` differs from `1/N_eff`. Because the
correction is per SNP, annotation sums and every jackknife deletion use it
unchanged. `c_rel = mean_j REL_M_j` is the mean related-pair term per SNP, on
the scale of `z*_j²`.

With LD scores from an unrelated sample of the same ancestry composition, the
trace needs no change. SUMMIT's in-sample LD scores satisfy
`N_eff + N_eff² Σ_j L_j / M² = tr(K²)`, and the related pairs are part of this
trace. Their contribution to each LD score is

```text
LD_REL_jk = N_eff⁻² Σ_{(i,i') in 𝓡, ordered} x̃_ij x̃_i'j Σ_j' A_j'k x̃_ij' x̃_i'j',
```

with `A_j'k V_j'` in place of `A_j'k` for V-weighted LD scores, and
`L_jk - LD_REL_jk` reconstructs the traces without the pairs exactly.

For rg, the cross-trait moment is `z*_1j z*_2j = (x̃_jᵀ ỹ_1)(x̃_jᵀ ỹ_2) / N_eff`
when both traits use one sample. The related pairs' part

```text
REL_M12_j = N_eff⁻¹ Σ_{(i,i') in 𝓡, ordered} x̃_ij x̃_i'j ỹ_1i ỹ_2i'
```

is therefore subtracted from the response of the genetic covariance. The overlapping
covariance concerns each person's own pair of phenotypes and keeps its usual
meaning.

By default SUMMIT uses one value per phenotype in place of the per-SNP column,
and `--per-snp` writes the per-SNP values as well
([Related individuals](Related-individuals.md)). The value is

```text
REL_M = Σ_j V_j REL_M_j / Σ_j V_j,
```

over all SNPs, or over the SNPs of each class of a partitioning annotation,
and SUMMIT sets `REL_M_j` to that value for every SNP (the class's value with
an annotation, and `REL_M12` likewise). The single-component estimate, and
each class of the annotation used, depend on `REL_M` only through
`Σ_j V_j A_jk REL_M_j`. They are therefore unchanged when the LD scores'
`V_j` are those of the GWAS sample. Only the jackknife changes, because each
deleted block then removes a share of the total proportional to its SNPs' `V_j`
in place of its own related-pair part. In the simulations described on
[Related individuals](Related-individuals.md), this changed the standard errors
of h² and the genetic covariance by less than 0.1% on average. The totals of
all phenotypes are computed in one genotype pass,

```text
Σ_j V_j A_jk REL_M_j = (2 / N_eff) Σ_{(i,i') in 𝓡, unordered} ỹ_i ỹ_i' Σ_j V_j A_jk x̃_ij x̃_i'j,
```

accumulated for every complete-case sample, the people with no missing value
of the phenotype and the covariates. Each sample keeps its own covariate
basis, mean imputation, projection, `N_eff` and `V` weights, and the values
therefore equal those from the per-SNP column.

`summit sumstats --pairs` computes the same values during the GWAS, one for
every two traits, and `summit fit` reads them from the GWAS output. The sums
are over the listed pairs alone and over all SNPs of the GWAS.

### Tests with related people

The standard error of an ordinary single-variant test does not account for related people in the sample. SUMMIT
corrects it by one factor per trait. In this section, let `r` be the residuals of a trait after its k covariates
Z among n people, P the projection off the covariates, and S the matrix with the relatedness (twice the kinship)
of the listed pairs and zeros elsewhere. The genotypes `x` of a variant without an effect are random given the
family tree, with the covariance `s_x² (I + S)`, where `s_x²` is the variance of the genotype. The trait is held
fixed. Then

```text
E[r'x] = 0,     Var(r'x) = s_x² r'(I + S) r.
```

The ordinary test assumes the variance `s_x² r'r` and estimates `s_x²` by
`x'Px / (n - k)`, whose expectation is `s_x² tr(P(I + S)) / (n - k)`. Its
squared statistic is therefore too large by

```text
κ = [r'(I + S) r / r'r] · (n - k) / tr(P(I + S)),
```

which is one number per trait and requires a single sum over the listed pairs. SUMMIT multiplies the standard
errors by `√κ`. The correction makes no assumption about why relatives are alike or about the distribution of
the trait. κ is close to `1 + Σ S_ij r_i r_j / Σ r_i²`, the sum over ordered pairs, and is 1 when relatives are
not alike in the trait.

The score tests of 0/1 traits and of rare variants use the saddlepoint approximation.
With related people, the cumulant generating function of the contribution of one allele to the score accounts
for the relatives who carry the same allele ([Rare variants](#rare-variants)). For common variants the squared
statistic is again divided by κ. The likelihood-ratio statistic of a Firth regression is reduced by the same
factor as the squared score of the same variant.

### Kinship from the genotypes

`summit relatives find` and `--pairs auto` compare all pairs of people on
common variants (minor-allele frequency 0.1 or more), at most one from each of 32,768 equal
stretches of the genome. In this section i and k are two people. Let `x_ij` be the genotype
of person i at variant j less 1, and `e_ij` its expectation given the ancestry of the person, a
linear function of the principal components of ancestry. The kinship is that of
[PC-Relate](https://doi.org/10.1016/j.ajhg.2015.11.022),

```text
φ_ik = Σ_j (x_ij - e_ij)(x_kj - e_kj) / Σ_j √[(1 - e_ij²)(1 - e_kj²)],
```

with sums over the variants. All pairs are first compared with the denominator
`√[Σ_j (1 - e_ij²) Σ_j (1 - e_kj²)]`, which is much faster to compute and is close to the denominator above when
the expected genotypes of both people are similar. The two people are themselves part of the regression that
estimates `e`, which biases their expected genotypes toward their own genotypes. To correct for this, with Q the
projection matrix of that regression, the kinship listed is
`(φ_ik + Q_ik / 2) / ((1 - Q_ii)(1 - Q_kk) + Q_ik²)`, with the denominator of φ divided by
`√[(1 - Q_ii / 2)(1 - Q_kk / 2)]`. The correction matters only when few people share an ancestry. The principal
components are computed in up to 2,000 people without close relatives among them. Only components with an
eigenvalue above that expected of genotypes without structure are used, and they are extended to all people
through the loadings of the variants.

For two unrelated people the standard deviation of φ is `1 / (2 √M_e)`, where
`M_e = (Σ h_j)² / (ℓ Σ h_j²)`, `h_j` is the heterozygosity of variant j and `ℓ` the mean LD score of
the variants among themselves. The smallest kinship listed is the larger of 0.0442 (the usual lower limit of the
third degree) and the value that chance alone would reach in one pair in ten samples of unrelated people of this
size. The standard deviation also determines when the comparison of a pair stops early. A pair is dropped when
its kinship from the variants compared so far is three standard deviations below the smallest kinship listed,
and most pairs of unrelated people are dropped after the first 2,048 variants. A pair whose kinship equals the
smallest kinship listed is lost in this way with a probability of about 0.001 at each of up to four such
comparisons, and a pair with a much larger kinship practically never.

A pair must also have a KING-robust kinship of at least half the smallest kinship listed, or of at least the
smallest kinship listed less four standard deviations of the KING-robust estimator when this value is lower.
KING-robust uses the genotypes of the two people alone. SUMMIT does not define the pairs by KING-robust, because
it overstates the kinship of people whose parents differ in ancestry. The requirement protects against an error
of φ, which is too large for two people of the same uncommon ancestry when the components do not capture that
ancestry.

## LD-score Monte Carlo variance

SUMMIT estimates each LD score `L_jk` from `n_v` independent random vectors.
The estimate is the average over the vectors of a contribution `Y_jkv` of
vector v, minus a finite-sample null term that is the same for every vector.
The conditional variance estimate is

```text
Var_MC(L̂_jk) = [Σ_v Y_jkv² - (Σ_v Y_jkv)² / n_v] / [n_v (n_v - 1)].
```

The null term does not enter this variance. `--write-ld-mc-var` writes these
per-SNP variances, and `OUT.gw.mc.tsv` gives their sum for each annotation
(`integrated_mc_variance`) and the root-mean-square standard error
(`rms_mc_se`) ([LD scores](LD-scores.md#monte-carlo-error)). The variance does
not include the covariance between SNPs, the sampling of the reference panel
or imputation uncertainty.

## Model of genetic effects across contexts

This section describes the model of SUMMIT-GxE, the joint fit of several
contexts ([G×E models](GxE-models.md#summit-gxe-many-exposures)). The sections
up to [Classic one-environment transfer](#classic-one-environment-transfer) use
it.

Each person i has a context vector `φ_i`, the ith row of the N × Q basis Φ.
Its first entry is 1, and the others are coded contexts, for example
standardized exposures. The genetic value of person i and the effect
covariance are

```math
g_i=\sum_j X_{ij}\,\phi_i^T b_j,\qquad
\mathrm{Cov}(b_j)=\sum_k A_{jk}\,\Omega_k/M_k ,
```

where `b_j` holds the Q effects of SNP j across the basis. The residual
covariance is diagonal, `Σ_h ψ_h diag(δ_h)`, where each column `δ_h` of the
residual basis is a function of the contexts, usually a product `φ_iq φ_ir`.
The column of ones gives the residual variance, and the others give residual
variance that changes with the contexts, called N×E (noise by environment).
Let U be an orthonormal basis of the `n_F` columns of the fixed-effect design
(covariates, contexts and their products) and `P = I - U Uᵀ`. The features of
basis column q are

```math
F_q = P\,\mathrm{diag}(\phi_q)X,
```

where `φ_q` is column q of Φ. Every context uses the same genotype scale.
Contexts multiply the genotypes before projection, and projecting X first
would define a different model. With `A_k = diag(A_·k)`, the kernels are

```math
K_{k,qq}=F_q A_k F_q^T/M_k,
\qquad
K_{k,qr}=(F_q A_k F_r^T+F_r A_k F_q^T)/M_k,\quad q<r,
```

and the expected cross-product of the projected phenotype is

```math
E[P y y^T P]=\sum_k\sum_{q\le r}\Omega_{k,qr}K_{k,qr}+\sum_h\psi_h\,P\,\mathrm{diag}(\delta_h)P .
```

Each coefficient is one entry of `Ω_k`, and the factor 2 of an off-diagonal
entry is part of its kernel. A component (k, t) pairs annotation k with
context pair t. The pair (0, 0) is called the intercept pair and is written 0
in subscripts. The method-of-moments equations match `yᵀ P K_(k,t) P y` and
the residual moments `yᵀ P diag(δ_h) P y` to their expectations, for the
genetic and residual coefficients jointly. Their genetic block T has the entries
`T_(k,t),(l,t') = tr(K_(k,t) K_(l,t'))`.

The one-context model of `summit ldscore gxe` (Q = 2, `φ_i = (1, e_i)`) also
rescales each projected feature column to squared norm `r_P = rank(P)`. Its
option `--gxe-kernel-mode raw_projected` keeps the norms after projection.
SUMMIT-GxE keeps the norms after projection for every context.

## Generalized per-SNP reference LD scores

Let `f_qj` be column j of `F_q`, the feature of SNP j for basis column q, and
`R_qr(j,j') = f_qjᵀ f_rj' / r_P`. A context pair t = (q, r) has the
orientations `O(t) = {(q,r), (r,q)}`, or the single orientation (q, q) when
q = r. The directional score from target pair t of SNP j to annotation l and
source pair t' is

```math
L_{j,t\to(l,t')}=
\sum_{j'} A_{j'l}\sum_{(q,r)\in O(t)}\sum_{(q',r')\in O(t')}
R_{rq'}(j,j')R_{qr'}(j,j').
```

For components (k, t) and (l, t'), sum the target SNPs as
`Γ_(k,t),(l,t') = Σ_j A_jk L_{j,t→(l,t')}`. The reference kernel Gram entry is

```math
T_{(k,t),(l,t')}=\frac{r_P^2}{M_k M_l}
       \frac{\Gamma_{(k,t),(l,t')}+\Gamma_{(l,t'),(k,t)}}{2}.
```

SUMMIT estimates these scores with `n_v` random vectors over the SNPs in two
passes over the reference genotypes. Vector v has independent random signs
`w_jv`, one per SNP. The first pass forms each person's sums over the source
SNPs of annotation l,

```math
z_{lv}(i)=\sum_j\sqrt{A_{jl}}\,x_{ij}\,w_{jv}.
```

The expectation of `w_jv w_j'v` is 1 for j = j' and 0 otherwise. The expectation
of the product of `f_rjᵀ diag(φ_q') z_lv` and `f_qjᵀ diag(φ_r') z_lv` is
therefore `Σ_j' A_j'l (f_rjᵀ f_q'j')(f_qjᵀ f_r'j')`, one term of the directional
score times `r_P²`. The second pass computes these products for every SNP j,
averages them over the vectors and adds up the orientations.

The second pass also computes each person's kernel diagonal
`γ_(k,t)(i) = K_(k,t)(i,i)` for every component, and `D = Σ_i γ(i) γ(i)ᵀ` is the
exact same-person part of T. The per-SNP scores do not depend on the jackknife
blocks. As the second pass computes the scores of each SNP, it adds them,
weighted by the SNP's annotations, to the sums Γ of its block. Each sum adds its
SNPs in the order of the `.bim` file, so the result does not depend on how the
genotypes are divided among threads. The reference keeps only these sums unless
the per-SNP scores are requested, so the run never holds the scores of every
SNP, context pair and component at once.

The fit deletes one block at a time, reusing the full same-person matrix. A
deletion removes the block's SNPs as targets, while the LD scores of the SNPs
that remain still count every source SNP. The deleted Gram therefore divides
its rows by the annotation masses of the SNPs that remain and its columns by
the full masses, and a replicate is solved as the fit on the SNPs outside the
deleted block ([Fits on some of the SNPs](#fits-on-some-of-the-snps)).

The largest product of the second pass, of the genotypes with the first-pass
sums, runs in single precision by default. The genotypes are centered and
scaled in double precision and then rounded, the product runs over blocks of
people, and the blocks are summed in double precision. Every block is compared
with a double-precision checksum of its columns, and a column that does not
agree is computed again in double precision.

**Same-person control variate.** Write `Y_v` for the matrix Γ computed from
vector v alone. Γ is the mean of the `Y_v`. When the number of people is small
compared with the effective number of independent SNPs, much of the
random-vector error of an entry comes from the terms that pair each person with
themselves. For target component u = (k, t) and source component u' = (l, t'),
`Y_v[u,u']` contains `(M_k / r_P²) Σ_i γ_u(i) μ_t'(i) z_lv(i)²`, where `γ_u(i)`
is the person's kernel diagonal and `μ_t'(i) = φ_iq' φ_ir'` for t' = (q', r'),
doubled when q' ≠ r'. The mean of `z_lv(i)²` over the vectors is known exactly.
It is the person's squared-genotype mass `s_l(i) = Σ_j A_jl x_ij²`. The
deviation from that mean,

```math
c_v[u,u']=\frac{M_k}{r_P^2}\sum_i \gamma_u(i)\,\mu_{t'}(i)\,\big(z_{lv}(i)^2-s_l(i)\big),
```

has expectation zero, so any multiple of it can be subtracted from `Y_v`
without changing the expectation of Γ. With coefficient 1 the corrected matrix
estimates the different-person terms from the vectors and adds the exact mean
of the same-person terms. That coefficient is close to the best one only when
the number of people N is small compared with the effective number of SNPs
`M_e` of the source annotation. The different-person terms contain the same
products of SNP pairs as `c_v`, and without LD the best coefficient of the
intercept-pair entries is about `1 + 2N/M_e`. For some G×E entries of a large
sample the best coefficient is below 1, and coefficient 1 could make them
noisier than no correction. SUMMIT uses a separate coefficient for each entry,
the least-squares slope of `Y` on `c` over the other `n_v - 1` vectors,

```math
\beta_{(-v)}[u,u']=\frac{\sum_{v'\ne v}\big(c_{v'}-\bar c_{(-v)}\big)\big(Y_{v'}-\bar Y_{(-v)}\big)}{\sum_{v'\ne v}\big(c_{v'}-\bar c_{(-v)}\big)^2},
\qquad Y_v\to Y_v-\beta_{(-v)}\,c_v ,
```

where every Y and c is the entry [u, u'] and the bars are means over the
vectors other than v. The vectors are independent, so the coefficient of
vector v does not depend on `c_v`, and the subtracted term still has
expectation zero. Fitting the coefficient costs about `1/n_v` of the variance
that the correction removes, and the random-vector variance below can still be
computed from the corrected `Y_v`.

Sums over part of the target SNPs, such as the jackknife blocks, receive a
share of the mean correction. For fixed t and u', let `c̄` be the vector over
the target annotations of the mean of `β_(-v) c_v`, and `η = (AᵀA)⁺ c̄`, with ⁺
the pseudoinverse. SNP j receives the share `Σ_k A_jk η_k`, and the shares
weighted by annotation k then add up to its `c̄`. When every SNP has one 0/1
annotation, a block receives the part of `c̄` that corresponds to its SNPs'
share of the annotation's mass. With continuous or overlapping annotations the
split is approximate, and a block's share can be off by a few percent of a
correction that is itself a few percent of the entry. In the jackknife this is
a small error of the block sums.

The correction is on by default (`same_person_control_variate`) when the `Y_v`
are kept. It is off for composable references, whose annotation columns can be
combined into new references ([Multiple
environments](Multiple-environments.md#reusing-annotation-columns)), because
columns corrected separately would differ from those of a reference built at
once. The build record of a reference states whether the correction was used
and summarizes the coefficients.

The gain was measured in simulations on array genotypes of chromosomes 17 to
22 (65,405 SNPs) with nine correlated contexts, four SNP classes by minor
allele frequency and LD, and 128 random vectors. A study of 32,500 people was
fitted to references of 2,000 and of 20,000 other people, and to a reference of
its own. The medians of the coefficients of the intercept-pair entries were 1.1,
1.5 and 1.9 in samples of 2,000, 20,000 and 32,500 people, rising with `N/M_e` as
above. The table gives the standard deviation of an estimate over random
vectors, in units of the standard deviation over simulated traits of the
estimate from the study's own reference.

| Reference | h², without → with | G×E variance, without → with |
|---|---|---|
| 2,000 other people | 0.44–0.55 → 0.15–0.18 | 0.09–0.11 → 0.03 |
| 20,000 other people | 0.05 → 0.02 | 0.010 → 0.004 |
| the study itself (32,500) | 0.05 → 0.02 | 0.08–0.11 → 0.02 |

A coefficient of 1 achieves most of this gain with 2,000 people. With 20,000
people it reduces the standard deviation by a factor of 1.3 to 1.5, and the
fitted coefficients reduce it by a factor of 2.4 to 2.8. The random vectors
matter more for the G×E variance in the study's own reference because that fit
uses all entries of Γ, whereas a fit to a reference of other people uses only
those of the intercept pair ([Covariate projection](#covariate-projection)).

**Error left by the random vectors.** The jackknife over SNP blocks does not
include this error, because every replicate uses the same vectors. The matrix
without vector v is `Γ - (Y_v - Γ)/(n_v - 1)`, and the T that enters the normal
equations is linear in Γ up to a constant. The fit solves its normal equations
once per deleted vector, giving `θ_(v)`, and the random-vector variance of each
coefficient is the delete-one jackknife `(n_v - 1)/n_v Σ_v (θ_(v) - θ̄)²`, with
`θ̄` the mean of the `θ_(v)`. In simulations over random-vector seeds this
jackknife overstated the variance across seeds by 4% to 8%. The random-vector
error grows with the fourth moment of the standardized exposures, which the
reference records. In the names of options and output fields, the random
vectors are called probes.

## Reference transfer and fitting

SUMMIT computes the Gram matrix T once in a reference of `N_R` people with
genotypes and contexts, and reuses it for a study of `N_S` people, the people
measured for a trait. The study provides only trait statistics. It may be a
subset of the reference or a separate group of people with the same ancestry,
and it may have its own covariates. Write D for the same-person part of T, the
terms that pair each person with themselves, and `O = T - D` for the
different-person part. Both depend on the contexts and covariates of the people
included, and SUMMIT forms both for the study's people. Subscripts R and S mark
quantities of the reference and of the study. The adaptation of T to the study
is called the transfer, or transport in the names of options and output fields.

### Covariate projection

Traits and features are residualized on the `n_F` columns of fixed effects,
which include the context basis. With `u_i` the row of person i in U, the
person's leverage is `H_i = |u_i|²`, the ith diagonal entry of `U Uᵀ`. For a context pair
t = (q, r), write `μ_t(i) = φ_iq φ_ir` when q = r and `μ_t(i) = 2 φ_iq φ_ir`
otherwise, and `A_t = P diag(μ_t) P`. With genotypes standardized in the group
of people, the projected kernel of two different people i ≠ i' has mean
`A_t[i,i']` over genotypes for every annotation. The products of these means,
summed over pairs of different people, are the projection term

```math
\Pi[t,t']=\sum_{i\ne i'}A_t[i,i']\,A_{t'}[i,i'].
```

Π does not grow with the number of people. For the intercept pair it is
`n_F - Σ_i H_i²`, about `n_F`, and for G×E pairs it is larger when the context
products have heavy tails (squared or quantile-based contexts). The rest of the
different-person part comes from LD and grows as N². When the genotype
similarity of two people does not depend on their contexts or covariates, its
expectation is a sum over SNP blocks b of the LD scalar matrix `ℓ_b` (one row
and one column per annotation) times the matrix Ξ of context exposures of the
people (one row and one column per context pair). Both are defined
[below](#different-person-part). For a study of other people
SUMMIT therefore forms the different-person part from the study's projection
terms and exposures and the reference's LD scalars,

```math
T_S=D_S+\mathbf{1}\otimes\Pi_S+\sum_b \ell_b\otimes\Xi_S,
```

where **1** is the matrix of ones with one row and one column per annotation.
This is the factorized form. The reference's Gram enters only
through `ℓ_b`, which uses its intercept-pair entries. Its other
different-person entries would add only the reference's departure from this
form, which consists of the chance fluctuation of its pairs of people around
their expectation and of the random-vector noise. This departure is informative
about the study's own fluctuation only through the pairs of people that the
reference and the study share. It is kept, weighted by the share of pairs s,
for the reference fitted to itself and for a study within the reference (fitted
with `study_rows`). This is the projection-corrected form,

```math
T_S=D_S+\mathbf{1}\otimes\Pi_S+\sum_b \ell_b\otimes\Xi_S
+s\,\Big(T_R-D_R-\mathbf{1}\otimes\Pi_R-\sum_b \ell_b\otimes\Xi_R\Big),
\qquad s=\frac{\Xi_S[0,0]}{\Xi_R[0,0]},
```

which is the reference's own Gram when the study is the reference. Scaling
`Π_R` with the LD-driven part would overstate it in a study larger than the
reference and understate it in a smaller one, and Π also differs between groups
of people with different covariates. In simulations with kernels computed
exactly, a reference of 150 people was transferred to a study of 500 other
people with other covariates. The error of the study's different-person part was
0.9 to 2.7 times its size without the projection terms, 0.09 to 0.31 times with
the projection-corrected form, and 0.02 to 0.06 times with the factorized form.

The departure of a reference of a few thousand people is mostly random-vector
noise, whose relative size grows with the number of SNPs and falls as
`N_R^(3/2)`. The factorized form keeps only the noise of the intercept-pair
entries, which is the smallest. That noise changes mainly the overall scale of
the LD part, which changes h² and the G×E variance in nearly the same
proportion and leaves their ratio, amplification and heterogeneity
([defined below](#amplification-and-residual-response)) almost unchanged.

The projection-corrected form can be requested for a study of other people with
`different_person_transport="projection_corrected"`. It can help when the
covariates or exposures depend on the genotypes, for example when genotype
principal components are among the covariates, because samples of the same
population and design may then share a part of the departure. This form also
includes the reference's own fluctuation and random-vector noise. In the
simulations on chromosomes 17 to 22
[described above](#generalized-per-snp-reference-ld-scores), no shared part was
detected. References of 20,000 people built without the control variate
departed from the factorized form by 1.5%, and the two forms gave estimates
within 0.11 standard deviations of each other. References of 2,000 people
departed by 46%, and only the factorized form was usable. With the control
variate the departures were 0.9% and 20% to 24%. With seven times as many SNPs,
as in a genome-wide array analysis, a reference of 20,000 people without the
control variate departs by about 10%, and the projection-corrected form then
needs on the order of 100,000 people. The random-vector term of the standard
errors includes this noise. When the standard errors are larger under
`projection_corrected`, the factorized form is the better choice.

Each group of people contributes three projection moments, which are Π, the
projected same-person moments `E[t,t'] = Σ_i A_t[i,i] A_t'[i,i]`, and the
leverage-weighted second moments `Φ2ᴾ = Σ_i (1 - H_i) φ_i φ_iᵀ`. With
`S_t = Uᵀ diag(μ_t) U`,

```math
A_t[i,i]=\mu_t(i)(1-2H_i)+u_i^{\mathsf T}S_t u_i,\qquad
\operatorname{tr}(A_tA_{t'})=\sum_i\mu_t(i)\mu_{t'}(i)(1-2H_i)+\operatorname{tr}(S_tS_{t'}),
```

and Π is the trace minus E. With `n_t = Q(Q + 1)/2` context pairs this costs
`4 N n_F² n_t` operations. The reference build computes the moments from its
basis and covariates, and the trait pass, the pass over the genotypes that
computes a trait's statistics, from the trait's people and covariates. The
moments are sums over people and pairs of people.

The transfer assumes that the covariates are unrelated to the genotypes. This
does not hold for genotype principal components computed in the same people.
Each component removes a direction of large genotype similarity and lowers the
study's Gram by more than the formula accounts for. If the components'
eigenvalues are at the noise edge of the genotype similarity matrix, the error
in the LD part is about 1.4% with 20 components in a study of 20,000 people and
0.5% in 50,000 (for 60,000 effectively independent SNPs). In a simulation with
500 people and three in-sample components, the formula overstated the study's
Gram by 12%. For a study small enough for this error to matter, a reference can
be built from the study's own people, which is exact.

### Same-person part

Person i's kernel diagonal `γ_(k,t)(i)` has mean `A_t[i,i]` over genotypes.
Write `γ_(k,t)(i) = A_t[i,i] χ_k(i)`, where `χ_k(i)`, with mean 1, is the
person's relative squared-genotype mass for annotation k. For each group of people,
write `Φ4[t,t'] = Σ_i μ_t(i) μ_t'(i)` for the context fourth moments and
`Φ2 = Σ_i φ_i φ_iᵀ` for the second moments. A fit uses the first of the four
terms below whose inputs are available.

1. **Exact own rows.** With each person's stored diagonals γ (composable
   references) and the study's people given as indices `I_S` into the
   reference's people, `D_S = γ[:, I_S] γ[:, I_S]ᵀ`.
2. **Projection-moment difference.** With the projected same-person moments of
   both groups,

   ```math
   D_S\approx\nu D_R+\eta\otimes(E_S-\nu E_R),\qquad \nu=E_S[0,0]/E_R[0,0],
   ```

   where `η[k,l] = D_R[(k,0),(l,0)] / E_R[0,0]` uses the intercept pair.
   Components are ordered by annotation and then by context pair, and the
   annotation factor η therefore comes first in the Kronecker product. The form
   is exact when the study is the reference and corrects differences in context
   composition and covariates otherwise. It neglects the weak dependence of χ on
   the contexts.
3. **Fourth-moment difference.** For references and trait summaries without
   projection moments, the same form with Φ4 in place of E and `ν = N_S/N_R`.
   Because the first basis column is 1, `Φ4_R[0,0] = N_R`. This form ignores
   the shrinkage of the diagonals by about `1 - 2H_i`.
4. **Sample-size scaling.** `D_S = ν D_R` with `ν = N_S/N_R`, used only when none
   of the inputs above is available.

The exact term uses diagonals computed with the reference's projection. When
the covariates are few relative to N, these differ little from the study's.

### Different-person part

The LD-driven part of a study of other people is `Σ_b ℓ_b ⊗ Ξ_S` in the
factorized form. The projection-corrected form can be written as
`s (O_R - 1⊗Π_R) + Δ_O`, the scaled reference part plus a correction for the
study's context composition,

```math
\Delta_O=\sum_b \ell_b\otimes(\Xi_S-s\,\Xi_R).
```

The modes `factorized` and `factorized_plus_residual` of the
[cross-trait model](Cross-trait-response-covariance.md#reference-assumptions)
are the same two forms for two traits.

- `Ξ[t,t']` is the sum, over pairs of different people, of the weights with
  which their LD-driven genotype similarity enters the kernels of context pairs
  t and t' after the projection. It assumes that the genotype similarity of two
  people does not depend on their contexts or covariates. Summing over the
  orientations (q, r) of pair t and (q', r') of pair t',

  ```math
  \Xi[t,t']=\sum_{(q,r),(q',r')}\Big(\Phi_2^{P}[q,q']\,\Phi_2^{P}[r,r']
  +\operatorname{tr}(A_uA_v)-2\sum_i A_u[i,i]\,A_v[i,i]\Big),
  ```

  where u and v are the products `φ_q ⊙ φ_q'` and `φ_r ⊙ φ_r'` of basis columns
  and `A_u = P diag(u) P`. The first term is the leading one.
  The projection scales the LD-driven fluctuation of the kernel entry of people
  i and i' by about `(1 - H_i)(1 - H_i')`, from which `Φ2ᴾ` follows, and the
  other two terms, of relative order 1/N, complete the expectation. For the
  intercept pair `Ξ[0,0] = r_P² + r_P - 2 Σ_i (1 - H_i)²`, which is N(N - 1)
  without fixed effects.
- `ℓ_b[k,l]` is the LD scalar of block b for the intercept pair, the average
  different-person product of the kernels of annotations k and l that comes from
  block b's target SNPs. Let `Γ^(b)` be the sum of Γ over these SNPs, and
  `D_raw[k,l] = D[(k,0),(l,0)] M_k M_l` the same-person matrix of the reference
  before the division by the masses. Then

  ```math
  \ell_b[k,l]=\frac{r_P^2\,\Gamma^{(b)}_{(k,0),(l,0)}-\pi_b[k]\,\big(D_{\mathrm{raw}}[k,l]+\Pi_R[0,0]\,M_kM_l\big)}
  {\Xi_R[0,0]\,m_k m_l},\qquad \pi_b[k]=\frac{M^{(b)}_k}{\sum_{b'} M^{(b')}_k}.
  ```

  `M^(b)_k` is the mass of annotation k in block b, and `π_b[k]` the share of
  the annotation's mass that the block holds. The same-person matrix and the
  projection term have no block of their own and are divided among the blocks by
  this share. For [chromosome references](Chromosome-LD-and-annotation-prediction.md),
  the sum over blocks, the same-person matrix and the projection term are per
  chromosome. `m_k` is the mass of annotation k among the SNPs used, `M_k` in the
  full fit. In a jackknife deletion the row annotation k uses the mass of the
  SNPs that remain and the column annotation l its full mass.

`Δ_O` is exactly zero when the study is the reference (`Ξ_S = Ξ_R`, s = 1), and
the transferred Gram is then the reference's. A basis with only the constant
column gives `Ξ_S = s Ξ_R` and therefore no correction. References and trait
summaries without projection moments use Φ2 and Φ4 in Ξ, `N_R(N_R - 1)` in place
of `Ξ_R[0,0]`, no Π terms and `s = N_S(N_S - 1)/(N_R(N_R - 1))`.

### Which terms a fit uses, and the jackknife

With the projection moments of both groups of people, a fit uses the factorized
form of the different-person part for a study of other people. It uses the
projection-corrected form for a study given by `study_rows` and for the
reference itself, which it recognizes by equal numbers of people and projection
moments that agree to 1e-9 of their largest entry. A trait summary computed in
another run is therefore recognized too. Without projection moments the fit
uses the simpler terms above. It warns (`SamePersonTransportWarning`,
`DifferentPersonTransportWarning`) when it uses the sample-size-scaled terms
with `N_S ≠ N_R`, or `Δ_O` without the projection terms for a study that is not
the reference, unless the caller requested that term. Fits record the choices
in two fields.

| Field | Value | Term |
|---|---|---|
| `same_person_transport` | `own_rows_exact` | 1, exact own rows |
| | `projection_moment_difference` | 2, projection-moment difference |
| | `fourth_moment_difference` | 3, fourth-moment difference |
| | `scaled_legacy` | 4, sample-size scaling |
| `different_person_transport` | `factorized` | factorized form |
| | `projection_corrected` | projection-corrected form |
| | `composition_corrected` | `s O_R + Δ_O`, without projection terms |
| | `scaled_legacy` | `s O_R` |

Jackknife deletions reuse the study's full same-person term and the full
reference `D_R`. The projection terms do not depend on the SNPs and are the
same in every deletion. For the LD-driven part each deletion drops the deleted
blocks' `ℓ_b`, divides the numerators that remain by `m_k M_l`, and treats rows
and columns as the deleted Gram does
([next section](#fits-on-some-of-the-snps)).

All inputs are sums over people (D, Φ2, Φ4, the projection moments and the block
sums `Γ^(b)`), and a reference written in summary mode, which holds no values
of individual people, contains them
([Multiple environments](Multiple-environments.md#reusing-annotation-columns)).
The products of genetic with residual kernels and of residual kernels with each
other are computed in the study. Traits are projected and normalized in the
same way as the features, and the small normal equations estimate genetic and
residual coefficients jointly.

### Fits on some of the SNPs

A fit can use the statistics of some of the target SNPs only, called the kept
SNPs, for example because the trait's GWAS lacks the others. It uses the moments
`yᵀ K_c^kept y`, whose kernels average over the kept SNPs of component c, while
every reference SNP may have an effect. Their expectation is
`Σ_c' θ_c' tr(K_c^kept K_c')`, and the genetic block of the normal matrix
therefore has the kept SNPs on its rows and every SNP on its columns,

```math
T^{\mathrm{kept}}_{(k,t),(l,t')}=r_P^2\left(\frac{\Gamma^{\mathrm{kept}}_{(k,t),(l,t')}}{m_k M_l}
+\frac{1}{2}\left(\frac{\Gamma_{(l,t'),(k,t)}}{M_l M_k}-\frac{\Gamma_{(k,t),(l,t')}}{M_k M_l}\right)\right).
```

`Γ^kept` sums the kept SNPs' scores, `m_k` is the mass of the kept SNPs and
`M_l` the full mass. Without random-vector noise the full Γ is symmetric, and
its antisymmetric part, in the inner brackets, is noise. With this part added,
the rows contain the noise of the symmetrized full Gram, and the matrix equals
that Gram when every SNP is kept. Averaging the matrix with its transpose
instead would be correct only when the kept SNPs have the same LD as the
others. When the SNPs left out differ systematically, as rare SNPs do,
averaging shifts the estimates. In the genetic–residual block the genetic rows
use the traces of the kept SNPs, and the residual rows use the traces of the
full kernels where they are available, because the residual moments do not
involve the target SNPs. The LD scalars of the different-person part follow the
same rule, and the standard-error terms use the inverse of this matrix.

**Jackknife replicates.** The replicate without block b is the fit on the SNPs
outside block b, and SUMMIT solves it in the same way, with the block's rows
removed and the residual rows of the full system. A replicate then estimates
the same coefficients as the full fit, even when the block holds more of one
annotation than of another. With `M_T` target SNPs in the fit, `m_b` of them in
block b, the full estimate θ̂ and the replicate `θ̂_(b)`, the jackknife
covariance is

```math
\sum_b\frac{w_b^2}{1-w_b}(p_b-\bar p)(p_b-\bar p)^T,\qquad
w_b=\frac{m_b}{M_T},\qquad p_b=\frac{M_T\hat\theta-(M_T-m_b)\hat\theta_{(b)}}{m_b},\qquad \bar p=\sum_b w_b p_b.
```

With blocks of equal size this is `(n_B - 1)/n_B` times the sum of squares of the
replicates around their mean. Blocks whose sizes differ by at most one SNP get equal weights.
`fit.manifest["jackknife_weighting"]` records which weights were used.

The argument `deletion_normalization` selects how a replicate is normalized, and
fits record it as `deleted_gram_normalization`. The replicates just described
are `"target_source"`, the default of `fit_generalized_gxe_variant_model_v1` and
`fit_transferred_chromosome_models`. With `"full_source"` the matrix of a
replicate is averaged with its transpose. The one-context `summit fit gxe` and
the in-memory functions of the [Contextual Python API](Contextual-Python-API.md)
use this form. Averaging offsets each replicate by an amount that varies with
the deleted block's share of each annotation's mass, and the offsets add to the
jackknife variance of class-specific coefficients, about in proportion to their
squared z-scores divided by the number of blocks. They are zero for a single
annotation. In simulations with kernels computed exactly and 14 to 28 blocks,
averaging overstated the variance by about 1% for disjoint classes and by 18%
to 41% for a base class with an overlapping, clustered annotation, and the
default had no such excess. With `"retained"` both sides of the matrix are
divided by the masses of the SNPs that remain. Each replicate then drifts in
proportion to the size of its deleted block, which distorts the standard errors
when the blocks have unequal sizes, and the transfer to the study leaves out
the projection terms. We recommend the default.

**Sums over the kept SNPs.** Because a reference does not store the scores of
every SNP, the block sums over the kept SNPs are computed from a compact
approximation called the variant layer. Write `𝓛_j` for the matrix of SNP j's
directional scores `L_{j,t→(l,t')}`, with one row per target pair t and one
column per source component (l, t'), and `𝓛_j^diff` for its part from different
people, without the SNP's share of D and Π. For each SNP the layer stores
`ℓ_jl`, the entry of `𝓛_j^diff` for the target pair (0, 0) and the source
component (l, (0, 0)). For each chromosome, annotation k and stratum s of minor
allele frequency it stores the ratio matrices

```math
\hat\Xi_s[l]=\frac{\sum_{j\in s}A_{jk}\,\mathcal{L}^{\mathrm{diff}}_j[\cdot,l]}{\sum_{j\in s}A_{jk}\,\ell_{jl}},
```

from sums that the second pass forms. Under the factorized form of the previous
section `Ξ̂_s[l]` equals `Ξ/Ξ[0,0]`. The approximation to SNP j's weighted
scores `A_jk 𝓛_j` is `𝓕_j = A_jk (ℓ_j ⊗ Ξ̂_s + D̄_k)`, with `D̄_k` the share per
unit of annotation weight of the same-person part D and, for references with
projection moments, of the projection term `1⊗Π`. Summed over a stratum, `𝓕_j`
gives the stratum's total exactly. Where a stratum's LD scores nearly cancel
(`|Σ_j A_jk ℓ_jl| < 0.5 Σ_j A_jk |ℓ_jl|`, as between SNP classes in little LD
with each other), the ratio would amplify noise. The stratum's total, less the
SNPs' own intercept entries, is then divided among the SNPs by annotation weight
instead.

These approximations correct the exact sum of each block for the SNPs left out.
For annotation k of block b, let `Γ_k^(b)` be the exact block sum, m the
annotation's mass in the block and d the mass of the dropped SNPs. Then

```math
\Gamma_k^{(b),\mathrm{kept}}=\Gamma_k^{(b)}-\sum_{j\in b\ \mathrm{dropped}}\mathcal{F}_j
-\frac{d}{m}\Bigl(\Gamma_k^{(b)}-\sum_{j\in b}\mathcal{F}_j\Bigr).
```

A block that loses all its SNPs of a class loses exactly its rows. The error is
the sum over the dropped SNPs of `A_jk 𝓛_j - 𝓕_j` less the block's mean of this
difference, so it is never larger than that of subtracting the `𝓕_j` alone when
the differences are independent. Dropping SNPs in several steps gives the same
result as dropping them at once. In simulations on synthetic genotypes with
realistic LD, the kept block sums were several times closer to the exact ones
than those from multiplying each block's sum by the share of its mass that is
kept, which does not depend on which SNPs were left out.

### Between-block signal covariance

The delete-one-block jackknife treats the genetic moments of different SNP
blocks as independent, which does not hold for a quantitative trait. Write
`g_i^(b)` for the part of person i's genetic value `g_i` from the SNPs of block
b. The phenotype contains the genetic values of every block. The moment
`yᵀ K_t^(b) y` of block b, with `K_t^(b)` the kernel of pair t built from block
b's SNPs, therefore contains products of `g_i^(b)` with the genetic values of
every other block. The product for a pair of blocks appears in the moments of
both blocks, and deleting block b removes only the copy in block b's own kernel.
Summed over blocks, these products form the covariance across people between
each context and the squared genetic value, `Σ_i φ_iq g_i²`. This has the form
of a covariance between additive and context-specific effects, and the jackknife
therefore understates the variance of these covariances and of the amplification
([Amplification and residual response](#amplification-and-residual-response)).
G×E variances are barely affected, because centered contexts are uncorrelated
with a block's own genetic values. The estimate of the additive variance `ω_00`
is affected. With one annotation its variance increases by about
`4 ω_00² / N_S`, which was 6–8% of that variance in simulations with
`N_S = 6,000`.

To leading order, the between-block covariance of the genetic moments is

```text
Σ_bb[(k,t),(l,t')] = 4 Σ_{k',l'} G[k,k',l,l'] Σ_i w_t^(k')(i) w_t'^(l')(i)
G[k,k',l,l']       = Σ_{b ≠ b'} ℓ̃_b[k,k'] ℓ̃_b'[l,l']
w_t^(k)(i)         = φ_iq ζ_r^(k)(i) + φ_ir ζ_q^(k)(i)    for t = (q,r), q ≠ r
w_t^(k)(i)         = φ_iq ζ_q^(k)(i)                       for t = (q,q)
ζ^(k)(i)           = φ_iᵀ Ω_k Σ_φ,    Σ_φ = Σ_i φ_i φ_iᵀ / N_S
```

where `ζ_q^(k)(i)` is entry q of the row vector `ζ^(k)(i)`. It is the mean over
people i' of `φ_iᵀ Ω_k φ_i'`, the genetic covariance of i and i' per unit of
genotype similarity, times `φ_i'q`. `ℓ̃_b[k,l] = (N_S - 1) ℓ_b[k,l]` is block
b's different-person trace of the intercept pair between annotations k and l,
divided by the study size. The `ℓ_b` are the LD scalars of the
[transfer](#different-person-part), which exclude each person paired with
themselves. The sum over people needs only the study's context second and fourth
moments and the `Ω_k`. The corrected covariance of the coefficients θ̂ is

```text
Var(θ̂) = Σ_jack + n_B/(n_B - 1) A⁻¹ [Σ_bb 0; 0 0] A⁻¹,
```

where `Σ_jack` is the jackknife covariance and A the normal matrix of the
genetic and residual coefficients, genetic ones first. For the genetic
coefficients the added term is `n_B/(n_B - 1) S_g⁻¹ Σ_bb S_g⁻¹`, where
`S_g = A_gg - A_gr A_rr⁻¹ A_rg` comes from the genetic (g) and residual (r) blocks
of A by eliminating the residual coefficients.

As an example, take one annotation, centered contexts and
`Ω = diag(ω_00, 0, ...)`, and write `Σ_c` for the covariance matrix of the
contexts. The added variance of the amplification `ω_0q/ω_00` in context q is
then `(1 - Σ_b f_b²) [Σ_c⁻¹]_qq / N_S`, with `f_b` the blocks' shares of the
additive trace. The added variance does not depend on M, LD or heritability.
The jackknife's own variance decreases as heritability increases, and the share
of the variance that the jackknife misses grows with h².

Derived quantities use the delta method. The variance of a derived quantity
is its jackknife variance over the deletion replicates plus `∇ᵀ Σ_add ∇`,
where ∇ is its gradient with respect to θ and `Σ_add` the added covariance.
When several nested models are fitted to one trait, `Σ_bb` is evaluated once
at the estimate of the most general model and shared by all of them. The variance
of a difference between models 1 and 2 subtracts twice their cross term
`n_B/(n_B - 1) A_1⁻¹ [Σ_bb 0; 0 0] A_2⁻¹`, with `A_1` and `A_2` their normal matrices.

All inputs are sums over people that a fit already has (the LD scalars,
annotation masses, normal matrix, coefficients and the study's context second
and fourth moments). The term therefore needs no genotype pass and no extra
parameter. It is the default (`standard_errors="crossblock"`) for
`fit_generalized_gxe_variant_model_v1` and `fit_transferred_chromosome_models`
([Outputs and standard errors](Multiple-environments.md#outputs-and-standard-errors)),
and `standard_errors="jackknife"` keeps the jackknife alone. Fits record the
method and a `crossblock_status`. Trait summaries without context moments fall
back to the jackknife with a `CrossBlockSignalUnavailableWarning`.

In simulations from UK Biobank array genotypes with nine correlated contexts,
the jackknife z-scores of a null amplification had a standard deviation of
1.065 (6.4% rejected at the 5% level), and 1.020 (5.4%) with the added term.
At h² = 0.45, the ratio of the empirical standard deviation to the
root-mean-square standard error was 1.00 with the added term.

The one-context model (`summit fit gxe`) also adds the term (`--crossblock-se`,
default `auto`). The LD scalars of the blocks come from its reference and the
moments from the sums of powers of the context e. Its G×E kernel is
`diag(e) K diag(e) / m₂`, with K the kernel of the G component and
`m₂ = Σ_i e_i² / N`, so the covariance matrix of annotation a is
`Ω_a = diag(σ²_G:a, σ²_GxE:a / m₂)` in terms of the two variance components.
h², rg and cross-trait fits use the block jackknife alone.
`summit fit relatives --long-range-se` adds a related term for h²
([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)),
and binary G×E PCGC adds one when `--binary-crossblock-blocks` is given at
preparation ([Generalized G×E PCGC](Generalized-GxE-PCGC.md)).

### Person-level variance

Let y be the projected phenotype, scaled to `yᵀy = r_P`. Number the moments of
the fit by m, and write moment m as `yᵀ K_m y`. For a genetic component `K_m` is
its kernel, and for a residual basis column h it is `diag(δ_h)`. A moment is the
sum of a same-person and a different-person part,
`Σ_i K_m(i,i) y_i² + Σ_{i≠i'} K_m(i,i') y_i y_i'`. The residual moments,
including those of N×E, have only the first part. The covariance of two moments
then has a same-person part, a cross term between the same-person part of one
and the different-person part of the other, and a part from pairs of people. The
SNP-block jackknife estimates the last, because deleting SNPs changes it, and
the between-block term adds the products across blocks. The jackknife misses the
first two, because they come from the sampling of people and hardly change when
SNPs are deleted. For the N×E coefficients they make up most of the variance,
and a jackknife standard error is about 0.6 of the true one.

The person-level term estimates these two parts with a sandwich estimator, a sum
over people of squared contributions. Let `f_i` hold the residual basis columns
and a constant for person i, `f_i = (δ_1(i), ..., δ_H(i), 1)`, let `ε_i` be the
residual of `y_i²` regressed on `f_i`, and let `K_c y` be the phenotype smoothed by
the kernel of genetic component c. The trait pass forms `K_c y` by projecting its
per-SNP scores back onto the people, and stores three sums,

```text
S_ff = Σ_i f_i f_iᵀ ε_i²,     Y_fc = Σ_i f_i ε_i y_i (K_c y)_i,     W_fh = Σ_i f_i ε_i δ_h(i) y_i².
```

The fit approximates the kernel diagonals by combinations of the residual basis
columns, `K_c(i,i) ≈ Σ_h λ_hc δ_h(i)` with `λ = A_hh⁻¹ A_hc` from the
residual-residual and residual-genetic blocks of its normal matrix A. The
different-person contributions are then `X = 2 Y_fc - 2 W_fh λ`. Order the
moments as the genetic ones, the residual ones and `yᵀy`. The covariance of the moments is

```text
S = L S_ff Lᵀ + L X Eᵀ + E Xᵀ Lᵀ,     L = [λᵀ 0; I 0; 0 1],     E = [I; 0; 0],
```

where the rows of L and E are those of the three groups of moments. With
`J = [A⁻¹, -θ/r_P]`, whose last column accounts for the scaling to `yᵀy = r_P`,
the covariance that is added to the coefficients is `J S Jᵀ`. The cross term
is negative for h² and the intercept-by-exposure residual terms, whose standard
errors can decrease when the term is added. The one-context model instead
computes `Y_fc` from the per-SNP scores of two weighted copies of the
phenotype, with the values `ε_i y_i` and `e_i² ε_i y_i`.

In simulations with up to ten basis columns, heavy-tailed noise and noise that
depends on a variable outside the model, the ratio of the root-mean-square
standard error to the empirical standard deviation of the N×E coefficients rose
from 0.40–0.90 to 0.74–1.02, and that of the residual variance to 0.87–1.02. It
did not change for G×E.

The terms of the standard errors add up to the variance of a coefficient as
follows. To first order a coefficient is the quadratic form `yᵀ C y`, with
`C = Σ_m J_m K_m - (θ/r_P) I`, where `J_m` are the entries of the coefficient's
row of `A⁻¹` and θ is its value. Split C and the covariance matrix V of the
phenotype into their diagonal parts (`c_i`, `v_i`) and off-diagonal parts
(`C_o`, `V_o`), where `V_o` holds the genetic covariances between people. The
variance has six parts, written here for normally distributed phenotypes.

| Part | Estimated by |
|---|---|
| same person, `2 Σ_i c_i² v_i²` | person-level term |
| same person with different people, `8 Σ_i c_i v_i (C_o V_o)_ii` | person-level term |
| products of different people within a SNP block | jackknife |
| products of different people between SNP blocks | between-block term |
| squared phenotypes of two people, `2 Σ_{i≠i'} c_i c_i' V_ii'²` | normalization term |
| squared phenotypes with products of different people, `4 Σ_i c_i (V_o C_o V_o)_ii` | normalization term |

The between-block term leaves out what LD across block boundaries adds, which
vanishes for long blocks. No part is counted twice. In simulations the mean of
each term matched its exact part to about 1%.

### Normalization term

The normalization term covers the last two rows of the table above,
`2 Σ_{i≠i'} c_i c_i' V_ii'²` and `4 Σ_i c_i (V_o C_o V_o)_ii`. They come from
the correlation of the squared phenotypes of people who are genetically similar,
of pairs of people in the first and of triples in the second. For a genetic
coefficient the weights `c_i` average to `-θ/r_P`, so these parts are the
variance that comes from scaling the phenotype by its realized `yᵀy`. Genetic
similarity between people raises `yᵀy` together with the genetic moments, which
reduces the variation of the estimate, while the jackknife holds `yᵀy` fixed.
The term is negative, grows with h² and with `N / M_e`, where
`M_e = N² / tr(K_o²)` and `K_o` is the off-diagonal part of the additive
kernel, and is largest for h², the residual variance and the
intercept-by-exposure residual terms.

In this section a, b and c number annotations, and m runs over the moments, the
genetic components, the residual columns and `yᵀy`. The fit computes the
covariance of the moments. Let `B_m = Σ_i K_m(i,i) φ_i φ_iᵀ` (Q × Q), with `K_m`
the projected kernel of moment m and `φ_i` the context basis of person i. Every
residual column is a product of two context columns, `κ_qr φ_q φ_r` (κ is 1 on
the diagonal and 2 off it), so `B_m[q,r] = A[m, h(q,r)] / κ_qr` is read from the
column h(q,r) of the normal matrix A that belongs to this product. For `yᵀy` the
traces of the residual kernels give `Φ2ᴾ = Σ_i P_ii φ_i φ_iᵀ`, the context
second moments weighted by the diagonal of the covariate projection P. The
residual basis drops products that are combinations of others (`φ_1²` of a
binary exposure is a combination of 1 and `φ_1`), and the context fourth moments
then express the product through the columns that remain. Let `K_a` be the
kernel of annotation a for the intercept pair. Write `ℓ_ab` for the mean of
`K_a(i,i') K_b(i,i')` over pairs of different people, and `λ3_abc` for the mean
of `K_a(i,i') K_b(i',i'') K_c(i'',i)` over triples of different people. The
moments then have the covariance

```math
\Delta_{mm'} = 2\sum_{ab}\ell_{ab}\,\mathrm{tr}(\Omega_a B_m \Omega_b B_{m'})
        + \tau_{mm'} + \tau_{m'm},\qquad
\tau_{mm'} = 2\sum_{ac}\lambda_{3,a\,k(m')\,c}\,
          \big\langle E_{t(m')},\ \Phi_2^P\,\Omega_c B_m \Omega_a\,\Phi_2^P\big\rangle,
```

where `τ_mm'` is zero unless m' is a genetic component, of annotation k(m') and
context pair t(m'), `⟨·,·⟩` is the sum of the elementwise products of two
matrices, and `E_t` has ones at the entries (q, r) and (r, q) of pair t and
zeros elsewhere. The covariance of the coefficients is `J Δ Jᵀ` with
`J = [A⁻¹, -θ/r_P]`, as for the person-level term. `Φ2ᴾ` appears on both sides
because the kernel of the moment is projected on both sides. The study supplies
A, θ, the traces of the residual kernels and the fourth moments. The reference
supplies ℓ, from the LD scalars of the [transfer](#different-person-part), and
λ3.

λ3 is a property of the LD in the population, like an LD score. The counts of
pairs and triples of people are exact factors of the sums from which it is
computed. λ3 does not depend on the sample size, and one reference can be used
for studies of any size from the same population, including traits measured on
different numbers of people. The reference estimates it in the first pass over
the genotypes. For each chromosome u, with genotypes `X^u`, it keeps the matrix
`Z^u` of the sums `z_lv(i)` over the SNPs of that chromosome, one column per
random vector and annotation, and forms the products `Z^uᵀ Z^u`. The entries
that pair a vector with itself are set to zero in every pair of annotations,
which removes the bias of the squared vector entries. From these products the
reference stores unbiased estimates of `tr(K^u_a K^u_b K^u_c)` and
`tr(K^u_a K^u_b)`, where `K^u_a` is the part of `K_a` from chromosome u, with
the exact `tr(K^u_a)`. The terms in which a person repeats are removed with
every diagonal entry replaced by the chromosome mean, which leaves a relative
error of about 6/N. Triples of SNPs on different chromosomes have no LD in a
sample of one ancestry, and leaving them out removes only their noise.
Splitting chromosomes in halves or quarters would also remove real three-person
terms, 3% and 9% of them in simulations. With 128 random vectors and 32
chromosomes the relative standard deviation of λ3 was 2.4%. An estimate from
sums over the whole genome costs no more and keeps LD between chromosomes, but
in the same simulations its relative standard deviation was 7.6% to 8.7%, three
to five times larger, because the terms between chromosomes, mostly ones in
which a person repeats, add their noise and no signal.

The noise of λ3 depends on the number of random vectors `n_v` and on the LD, and
not on N or M. To first order its relative variance is `18 / (n_v n_LD)`, with
`n_LD = (Σ_u tr C_u³)² / Σ_u tr C_u⁶` the effective number of LD blocks that
contribute to the cubic traces and `C_u = X^uᵀ X^u`. Long-range LD raises this
variance. The parts of higher order fall as `1/n_v²` and `1/n_v³`. The
reference also stores, for each random vector, the three-person sums recomputed
without it. All `n_v` deletions together cost two extra `n_v × n_v` matrix
products per triple of annotations. The term is linear in λ3, so the fit passes
these delete-one-vector values of λ3 through it, computes the jackknife spread
of each coefficient's variance, and warns when the noise changes a standard
error by more than 1%. This jackknife overstates the noise, because an estimate
of λ3 contains products over three vectors and the delete-one jackknife counts
the noise of such products up to three times. In simulations the jackknife
standard error was within 2% to 11% of the spread over independent vectors when
a few LD blocks dominated the cubic traces, where the noise is largest, and 20%
to 45% above it when many blocks shared them.

A fit on some of the target SNPs ([Fits on some of the
SNPs](#fits-on-some-of-the-snps)) needs a different λ3. The second kernel of the
triple, `K_b`, is that of the moment and has the kept SNPs only, while the other
two belong to the covariance of the phenotype and have all SNPs. Because the
three-person sum is linear in `K_b`, whole chromosomes can be kept or dropped
exactly. The sum of a chromosome that loses some SNPs is multiplied by the
share of its annotation mass that the kept SNPs carry, and the kept mass
replaces `M_b`. This assumes that the kept SNPs of a chromosome are
representative of it. The random-vector noise of λ3 then comes mostly from the
kept chromosomes, and the fit multiplies the relative standard error of λ3 of
all SNPs by `√(Σ_u s_u² |S_u| Σ_u |S_u|) / Σ_u s_u |S_u|`, for the kept share
`s_u` and three-person sum `S_u` of chromosome u. The factor is 1 when every
chromosome keeps the same share and `√(1/f)` when a fraction f of the sums is
kept in whole chromosomes. In simulations where the dropped SNPs followed MAF
or LD score, the error of the term was at most 2.3% of the variance of a
coefficient, and 4.5% when all the dropped SNPs lay in wide blocks of weak LD.
The kept SNPs are not representative when their LD differs from that of all
SNPs. The fit compares `ℓ` with the kept SNPs on one side against `ℓ` of all
SNPs, entry by entry for the entries that carry the LD, and warns when they
differ by more than 5%, because λ3 of the kept SNPs can then be off by about
three times as much. In simulations, ratios of `ℓ` from 0.94 to 1.09
corresponded to ratios of λ3 from 0.81 to 1.23.

**Degrees of freedom and a lower bound.** The degrees of freedom of a standard
error describe the noise of the jackknife. They are
`(n_eff - 1) min(1, v_total/v_jack)²`, at least 1, with `v_total` the variance
reported, `v_jack` its jackknife part and `n_eff = 1 / Σ_b w_b²` the effective
number of blocks, from the weights `w_b` of the
[jackknife](#fits-on-some-of-the-snps). When an added term is negative and has
little noise, the noise of the jackknife is larger relative to the total.
Positive added terms have noise of their own that is not estimated, and they do
not raise the degrees of freedom. Each estimate is the sum of a statistic over
pairs of people, whose variance `v_off` the jackknife and the between-block
term estimate, and a weighted sum of squared phenotypes, whose variance
`v_diag` is the same-person part plus the first part of the normalization term.
Its variance cannot be below `(√v_off - √v_diag)²`, and the fit raises a
reported variance to that bound when the estimated terms fall below it. The
increase is added to the normalization term, and the covariance of the
coefficients and a model file written from the fit give the same standard
errors. The random-vector variance is independent of both parts and is added
after the bound. A raised variance is the smallest consistent with the two
parts, and the fit lists the coefficients whose variance was raised. Without
the person-level aggregates there is no bound, and when the added terms make a
variance negative, the standard error is left blank with a warning. In
simulations the bound applied in up to 1.4% of replicates with Gaussian
contexts and 3.2% with skewed ones.

**High leverage.** The covariate projection alone also correlates the squared
phenotypes of different people, because the covariance `P diag(v) P` of
projected residuals with variances `v_i` has entries between different people.
This part does not involve LD and affects the N×E coefficients, and none of the
terms above estimates it. Its share of the variance of the N×E moment of
residual column h is about
`ρ_h = 1 - Σ_i δ_h(i)² (1 - H_i)² / tr(P diag(δ_h) P diag(δ_h))`, roughly the
leverage `H_i` of people in the fixed effects averaged with weights `δ_h(i)²`.
It is close to `n_F / N`, about 10⁻⁴ in a biobank, and grows when people with
high leverage have large values of `δ_h`, as with context products among the
covariates of a small sample. The trait pass stores
`Σ_i δ_h(i) δ_h'(i) (1 - H_i)²` for this. Above 0.01 the fit warns that the N×E
standard errors are too small, their variances by up to `2 max_h ρ_h`, and
above 0.05 it marks them as unreliable in
`manifest["uncertainty"]["projection_guard"]` (the person-level term is also
too small there).

The normalization term is optional. `normalization_term="off"` (the default)
leaves it out, which keeps the standard errors of h², the residual variance and
the intercept-by-exposure residual terms somewhat conservative at biobank
scale. The term requires the reference's third moments (the sums from which λ3
is computed), which a reference contains only when it is built with
`third_moments=True`. These sums are formed within chromosomes and leave out LD
between chromosomes, which admixed samples have. The term is therefore meant
for samples of one ancestry. It is not available when
[listed pairs of related people](#listed-pairs-of-related-people) are left out,
because λ3 describes unrelated people. `"auto"` adds the term when the
reference has third moments and otherwise warns and leaves it out, and `"on"`
requires it. The fit records it in `manifest["uncertainty"]["normalization"]`
and returns it as `raw_normalization_covariance`, and the effective degrees of
freedom as `raw_degrees_of_freedom`.

In simulations with variances computed exactly from the genotypes, the term
matched the two parts it estimates to within 1% to 3% of the exact variance for
the coefficients of the intercept pair, with a relative error of 4% to 7% over
all coefficients and their covariances. In simulations with 6,000 people and
2,000 SNPs (`N / M_e ≈ 6.7`, h² = 0.25), the term was −17% of the variance of h²
and −16% of that of the residual variance. The ratio of the root-mean-square
standard error to the empirical standard deviation fell from 1.07 to 0.99 for h²
and from 1.06 to 0.98 for the residual variance, and did not change for G×E.
With the degrees of freedom above, the coverage of nominal 95% t intervals was
93% to 95%.

The term is derived for Gaussian SNP effects. The jackknife measures the spread
of the realized effects under any distribution, and with sparse or heavy-tailed
effects the normalization removes a further part of the jackknife variance that
the term does not contain. The standard errors then stay too large. In
simulations where a fraction π of SNPs had effects, the reported variance over
the empirical variance was 0.97 to 1.03 for π = 1, 1.10 to 1.27 for π = 0.2
(excess kurtosis 12), and 1.20 to 1.90 for π = 0.05 (excess kurtosis 57).

### Listed pairs of related people

Relatives resemble each other through more than the SNPs analyzed, and a shared environment can act through a
context that they have in common. With `--pairs` (or `pairs=` in the workflow for several contexts), a fit
leaves the listed pairs of relatives out of the moments. For any two moments m and m', with the kernels `K_m` of
the genetic components and `P diag(δ_h) P` of the residual columns,

```text
yᵀK_m y       becomes   yᵀK_m y - Σ K_m(i, i') y_i y_i',
tr(K_m K_m')  becomes   tr(K_m K_m') - Σ K_m(i, i') K_m'(i, i'),
```

with sums over the listed pairs (i, i') in both orders. The residual kernels are included because the projection P
makes `P diag(δ_h) P` slightly different from zero between two people. No assumption is made about the products
`y_i y_i'` that are left out. The genotype similarity of the two people of a pair is computed in the pass over
the genotypes. The similarity is averaged over all SNPs and used for every annotation, because relatives share
the same proportion of the genome in all annotations.

The [person-level](#person-level-variance) sums treat each person's contributions as independent of those of
others. With pairs, each sum also contains the products of the contributions of the two people of a pair, as in
a sandwich estimator with families as clusters. The estimates of such an estimator are slightly too small with
few families. In simulations of sib pairs who shared a context and the response to it, the standard error of the
N×E variance of that context was 10% too small with 1,000 pairs and 4% with 4,000. The sums over people in the
[between-block](#between-block-signal-covariance) term also include the products over pairs weighted by the
squared relatedness, the correlation of the squared genetic values of two relatives.

When a trait was measured in exactly the reference's people, the trait's pass over the genotypes computes all of
these sums. When it was measured in other people, or in some of the reference's, the products `tr(K_m K_m')` of
the fit come from the reference, and the related pairs among the reference's people have to be left out of them.
`summit ldscore gxe --pairs` and `run_reference(pairs=...)` compute that part in one more pass over the
genotypes.

### Random-vector variance

The reference estimates its Gram with `n_v` random vectors, and every jackknife
replicate uses the same vectors. The fit estimates the variance that the
vectors add from the matrices `Y_v` saved with the reference, by the
delete-one-vector jackknife of
[Generalized per-SNP reference LD scores](#generalized-per-snp-reference-ld-scores),
and adds that covariance to the others. Part of this variance also reaches the
SNP-block jackknife, and adding it in full counts that part twice. In
simulations this double counting, which makes the standard errors slightly
conservative, raised the variance by at most 2.5% with 64 vectors and 0.9% with 128.

### Classic one-environment transfer

The one-context model of `summit fit gxe` has a G kernel, the pair (0, 0), and a
G×E kernel, the pair (1, 1), with no kernel for their covariance, the pair (0,
1). Its residual variance depends on the context through the N×E term of [G×E
models](GxE-models.md). When the statistics of a trait are computed in a study
other than the reference (`summit sumstats gxe` with
`--gxe-population-reference`), the fit uses the decomposition of [Reference
transfer and fitting](#reference-transfer-and-fitting) with the basis (1, e).
Each cohort, the reference and the study, centers its context e and scales it to
unit standard deviation, projects out the intercept, covariates and context, and
rescales every projected column to squared norm `r_P`. For genotypes independent
of e, the interaction column is then about `x_ij e_i / sqrt(m₂)` with
`m₂ = Σ_i e_i² / N`. The scale of e therefore cancels in the terms below. Here
`K_0(i,i')` is the similarity of two people's genotypes, which does not depend
on the context, and `χ(i)`, with mean 1, is person i's relative squared-genotype
mass after projection.

- Kernel diagonals are `K_G(i,i) ≈ (r_P/N) χ(i)` and
  `K_GxE(i,i) ≈ (r_P/N) χ(i) e_i²/m₂`. They give `μ(i) = (r_P/N)(1, e_i²/m₂)`
  and `Φ4 = (r_P/N)² [[N, Σe²/m₂], [Σe²/m₂, Σe⁴/m₂²]]`.
- Different-person entries are `K_G(i,i') ≈ K_0(i,i')` and
  `K_GxE(i,i') ≈ K_0(i,i') e_i e_i'/m₂`. They give
  `Ξ = [[N(N-1), ((Σe)² - Σe²)/m₂], [·, ((Σe²)² - Σe⁴)/m₂²]]`, where · is the
  symmetric entry.

Σe, Σe² and Σe⁴ are the cohort's sums of the first, second and fourth powers of
its context. A cohort's composition enters only through N, `r_P` and the
normalized fourth moment `N Σe⁴ / (Σe²)²`. With `ν = N_S/N_R` and
`s = N_S(N_S - 1)/(N_R(N_R - 1))`, the fit uses
`D_S = ν D_R + (Φ4_S - ν Φ4_R) ⊗ η`, with `η = D_R[G,G] / Φ4_R[0,0]`, and
`O_S = s O_R + (Ξ_S - s Ξ_R) ⊗ ℓ̄`. Here `ℓ̄` sums the reference's LD scalars of
the G kernels over the jackknife blocks that are kept, divided by the masses of
the kept SNPs on its rows and the full masses on its columns, averaged with its
transpose. The one-context model orders its components by kernel, G for every
annotation and then G×E for every annotation. The context factor therefore comes
first in its Kronecker products.

Because each cohort re-standardizes its context, the different-person correction
is of order N against entries of order N², and it is negligible in practice. The
change in the normalized fourth moment enters through the same-person entry of
the G×E kernel with itself. Without this correction the G×E variance would be
multiplied by a wrong factor when the distribution of the context differs
between the cohorts, while an estimate of zero G×E variance would stay unbiased.
This model stores no per-person kernel diagonals and therefore has no exact
own-row term. With unnormalized columns (`raw_projected`), `μ = (1, e²)` and the
different-person factors are `(1, e_i e_i')`. These are the generalized formulas
restricted to the pairs (0, 0) and (1, 1).

## Repeated readings

`summit sumstats longitudinal` computes three phenotypes per person from the readings of a trait
([Longitudinal traits](Longitudinal-traits.md)). In this section, reading t of person i is taken at time `a_it`,
`s_it` is the time since the person's first reading, and `b_i` is the time of the first reading less its mean
over people. The model of a reading is

```math
y_{it}=\mu_{it}+(g_{i}^{L}+r_{i}^{L})+s_{it}\,(g_{i}^{C}+r_{i}^{C})+b_i\,(g_{i}^{S}+r_{i}^{S})+c_{it}+e_{it}.
```

The three g are the genetic values of the level, the change and the start, and the
r are the parts of a person's level, change and start that genotypes do not explain. `c_it` is a
stationary process with covariance `κ exp(-|lag|/τ)`, under which readings close in time resemble each other.
`e_it` is independent noise with one variance per source. The mean μ holds each person-level covariate times 1,
s and b, a natural cubic spline of time with four degrees of freedom, `s²`, `b²`, `bs`, the sources and the
covariates of the readings.

Let `F_i` be the n_i × 3 matrix of the functions (1, s, b) at the person's readings. The
covariance of the readings of person i around their mean is `V_i = F_i D F_iᵀ + R_i`,
with D the 3 × 3 covariance of level, change and start between people, genetic or not,
and `R_i` that of c and e. The terms of the start let the variance of the level
differ between people who were first read at different times. SUMMIT alternates between estimating D, κ, τ and
the noise variances by maximum likelihood and estimating the mean by generalized least squares given these
parameters. Because the process c has a tridiagonal inverse covariance, the computing time of the likelihood and
its gradient is proportional to the number of readings. Every variance is at least 0.0001 of the variance of the
readings. The phenotypes are computed from

```math
u_i=F_i^TV_i^{-1}(y_i-\mu_i),\qquad M_i=F_i^TV_i^{-1}F_i,\qquad p_i=\bar M^{-1}u_i,
```

with M̄ the mean of `M_i` over people. The three entries of `p_i` are the phenotypes. At the maximum of the
likelihood their covariance is M̄⁻¹. A SNP with effects β on level, change and start and genotype x changes the
expected `p_i` by `M̄⁻¹ M_i β x`, which averages to βx over people. A GWAS of the three phenotypes therefore
estimates β, and HE regression of every pair, each phenotype with itself included, estimates the genetic
covariance matrix G of the three functions. This information comes from pairs of different people. An error in V
reduces precision but does not bias the matrix, provided that the times of the readings do not depend on the
trait. When the times depend on readings already recorded, the scores `u_i` stay centered for small genetic
effects if V is correct. For this reason time is counted from the first reading and the model includes serial
correlation.

`summit fit longitudinal` multiplies each genetic covariance by the residual standard
deviations of the two phenotypes, which brings the matrix G to the units of the trait. The denominators of
`h2_level` and `h2_change` are estimated from the readings and are `D_LL + κ` and `D_CC + 2κ(1 - exp(-f/τ))/f²`,
with f the mean follow-up of the people read at two or more times. The jackknife replicates of G are those of
the pair fits. The standard errors of the functions of G account for the errors of the GWAS statistics and of
the LD scores and treat the denominators as known.

## Event times

`summit sumstats survival` and `summit fit survival` ([Event times](Event-times.md)) analyze the time until an
event. This section defines its own symbols. Person i is followed from the entry time `l_i` to the exit time
`X_i`. The status `d_i` is 1 if the event occurs at `X_i` and 0 if follow-up ends without it. The vector `z_i`
contains the covariates. A person whose event occurred at or before entry is never at risk.

**Null model and residual.** The null model is the Cox model without genotypes, with the hazard
`λ_k(t) exp(z_i'γ)` for a person in group k. The groups are the levels of the covariates given with `--strata`,
divided further into the risk groups described below, and each group has its own baseline hazard `λ_k`. We
estimate γ by maximum partial likelihood, where person i belongs to the risk set of an event at time t if
`l_i < t ≤ X_i`. Tied event times are treated by Efron's method. Let `Λ_k` be the estimated cumulative baseline
hazard of group k. The cumulative hazard and the residual of a person in group k are

```math
H_i=\exp(z_i'\hat\gamma)\,\{\Lambda_k(X_i)-\Lambda_k(l_i)\},\qquad r_i=d_i-H_i ,
```

and both are 0 for a person who is never at risk. The residuals sum to zero in every group and are orthogonal to
the covariates. If no one with a certain value of a covariate has the event, for example no one of one sex, the
estimate of its effect is infinite. The hazard of these people is then 0, and the model is that of the other
people.

**Score test.** Let `x_i` be the allele count of person i at a variant, with missing genotypes set to the mean.
The score and its variance are

```math
U=\sum_i x_i r_i,\qquad I=x'Wx-x'WZ\,(Z'WZ)^{-1}Z'Wx,\qquad W=\mathrm{diag}(H_i),
```

where the columns of Z are the intercept and the covariates. The statistic is `U/√I`, and `U/I` estimates the
log hazard ratio per allele. I is the information of a Poisson model with means `H_i`. It is slightly larger
than the information of the partial likelihood, which also accounts for differences in the allele frequency
between the risk sets.

**P values in the tails.** For a variant with few carriers, `U/√I` has heavier tails than a normal distribution,
because a carrier with an early event has a large residual and a small `H_i`. If the normal P value is below
0.05, SUMMIT therefore uses another estimate of the variance of the score and a saddlepoint approximation to its
distribution. The variance of the residual of person i given the covariates is estimated by

```math
w_i=b_i^{\rho}\,\frac{\sum_{i'\in k}r_{i'}^2}{\sum_{i'\in k}b_{i'}^{\rho}},\qquad
b_i=\exp(z_i'\hat\gamma),\qquad \rho=\max\left(0,\;1-\frac{p}{\chi^2}\right),
```

where the sums are over the people at risk in the group of person i, p is the number of covariates, and `χ²` is
the likelihood-ratio statistic of the covariates in the null model. The exponent ρ reduces the differences
between people when there are few events, because the estimated effects of the covariates are then too large on
average. The variance of the score is

```math
V=(1-R^2)\,\frac{n-1}{n-p_x-1}\,\sum_i w_i\,(x_i-\bar x_w)^2,
```

where `x̄_w` is the mean of the allele count weighted by w, and `R²` is the share of the variance of the allele
count that the `p_x` covariates of the linear model explain among the n people with a genotype. We assume that
the variance of a residual depends only on the covariates and the group.

The shape of the distribution of U is that obtained when the alleles are assigned to people at random. For a
variant with mean allele count m and with `n_0`, `n_1` and `n_2` carriers of 0, 1 and 2 alleles, its cumulant
generating function is

```math
K(u)=n_0K_0(-mu)+n_1K_0((1-m)u)+n_2K_0((2-m)u),\qquad K_0(u)=\log\frac1N\sum_i e^{u r_i},
```

where N is the number of people of the trait. `K_0` is the function used by
[SPACox](https://doi.org/10.1016/j.ajhg.2020.06.003). It is estimated from all people and does not depend on the
covariates of the carriers. The P value of a rare variant that is more frequent among people with a low risk is
therefore too small, and that of one that is more frequent among people with a high risk is too large. The P
value is the probability of a score at least `|U|/√V` standard deviations from zero in either direction,
computed with the saddlepoint formula of Barndorff-Nielsen. When the skewness and kurtosis of the score change
the normal P value by less than 2%, an Edgeworth expansion is used instead. `K_0` is computed from a histogram
of the residuals with about 2,300 cells, which are narrowest in the tails.

**The residual as a trait.** SUMMIT also computes linear-regression statistics of r for all people of the trait.
`summit fit` estimates the heritability `h_r²` of the residual from these statistics.

**Model of the heritability.** We assume that the hazard of person i is `λ_0(t) exp(c_i + g_i + f_i)`, where
`c_i` is the effect of the covariates, `g_i` is the genetic value with variance `σ_g²`, and `f_i` contains all
other lasting differences in risk and has variance `σ_f²`. The variables `g_i` and `f_i` are normal and
independent of each other and of the covariates. This is the model of
[Korsgaard et al.](https://doi.org/10.1186/1297-9686-30-3-241) Let `Λ_0` be the cumulative baseline hazard,
`T_i` the event time, and `v = σ_g² + σ_f²`. Then

```math
\log\Lambda_0(T_i)=-(c_i+g_i+f_i)+\varepsilon_i,
```

where `ε_i` is the logarithm of a unit exponential variable, with variance π²/6. The risk share s and the
heritability `h²` are

```math
s=\frac{v}{v+\pi^2/6},\qquad h^2=\frac{\sigma_g^2}{v+\pi^2/6}.
```

**Conversion.** Consider the people with the same covariates, and let `L(a) = E[exp(-a e^y)]` for a normal
variable y with mean 0 and variance v. The proportion of them who are free of the event at time t is `S = L(a)`,
where a is their cumulative baseline hazard `Λ_0(t) e^c`. If their genetic values increase by a small amount δ,
the logarithm of the hazard among those who are free of the event increases by `δ B(S; v)`, where

```math
B(S;v)=1+\frac{aL''(a)}{L'(a)}-\frac{aL'(a)}{L(a)},\qquad a=L^{-1}(S).
```

B is 1 when v = 0 and is smaller otherwise, because people at high risk have the event early. As v increases,
`√v B` approaches `τ + φ(τ)/Φ(τ)` with `τ = Φ⁻¹(S)`, which is the effect of the liability on the log hazard in
the liability-threshold model. Here φ and Φ are the density and the distribution function of the standard normal
distribution. Because g is normal, the covariance of `r_i` with `g_i` is `σ_g²` times the expected value of
`d_i B(S_i; v)`, where `S_i` is the proportion free of the event at `T_i` among people with the covariates of
person i. Let `G(v)` be the sum of `B(S_i; v)` over the events and `σ_r²` the variance of the residual after
adjustment for the covariates. The genetic values explain the variance `σ_g² {G(v)/N}²` of the residual, and
therefore

```math
h^2=h_r^2\,A(s),\qquad A(s)=\frac{\sigma_r^2\,N^2}{(v+\pi^2/6)\,G(v)^2}.
```

`h2_liability` is `h_r² A(1)`. `h2_hazards` is the smallest s for which `h_r² A(s) = s`, which is the
heritability when `σ_f² = 0`, and `log_hazard_variance` is the corresponding `σ_g² = (π²/6) s/(1 - s)`. If no s
below 1 satisfies the equation, `h2_hazards` is 1 and `log_hazard_variance` is missing. If `h_r²` is negative,
both are minus the values for `-h_r²`.

**Proportion free of the event.** `S_i` is the proportion who are free of the event at entry, multiplied by the
proportion of these who remain free until `T_i`. The first proportion is estimated by logistic regression of the
indicator of an event before entry on the covariates and on a natural cubic spline of the entry time with five
knots, and it is 1 if the trait has no entry times. If no one with a certain value of a covariate had an earlier
event, the covariates are replaced by `z_i'γ̂` in this regression. The second proportion is computed from the
cumulative hazard of the null model, as the average of its values immediately before and after the increase of
the baseline hazard at `T_i`.

**Earlier events.** The proportion of people with an event before entry that is expected from the null model is
the mean of `1 - exp(-exp(z_i'γ̂) Λ_k(l_i))`. Here `Λ_k` contains only the event times at which at least 100
people of group k are at risk. The proportion is computed under the assumption that the hazard at each age was
the same in earlier years as during follow-up, and it does not include events at ages at which fewer than 100
people were followed.

**Risk groups.** The conversion requires that the null model describes the hazard for each value of the
covariates at every time. A Cox model with a single baseline hazard does not meet this requirement when the
hazards are not proportional, as in the liability-threshold model. SUMMIT therefore fits the null model twice.
After the first fit, the people at risk are divided at the quantiles of `z_i'γ̂` into the number of groups given
with `--risk-groups`, or into fewer groups if a group in a stratum would have fewer than 300 events on average.
People whose estimated hazard is 0 are not counted in the quantiles. Each group has its own baseline hazard in
the second fit, from which all results are computed.

**Risk share.** We divide the events of a trait at the tertiles of their times. For each third j, a person is at
risk only between the limits of that third, and only an event within them is counted. The residuals of the null
model fitted to these data have the heritability `h_j²` and the conversion `A_j(s)`. At the true s,
`h_1² A_1(s)`, `h_2² A_2(s)` and `h_3² A_3(s)` estimate the same `h²`. Let θ be the vector of the three
estimates `h_j²`, C its jackknife covariance matrix, `q(s)` the vector with the elements `1/A_j(s)`, and `ω²`
the jackknife variance of `h_r²`. We estimate s and `h²` by minimizing

```math
J(s,h^2)=\min_{\eta\ge0}\,\{\theta-\eta\,q(s)\}'\,C^{-1}\{\theta-\eta\,q(s)\}
 +\frac{\{h_r^2-h^2/A(s)\}^2}{\omega^2}
```

subject to `h² ≤ s`, because the variants cannot explain more than all lasting differences in risk. The first
term measures the disagreement of the thirds and depends only on s. The second term determines `h²` from the
analysis of all events, which is more precise. Here η is the heritability of the thirds and is chosen separately
for each s. Because the inverse of an estimated covariance matrix is too large on average, `C⁻¹` is multiplied
by `(B - 5)/(B - 1)`, where B is the effective number of jackknife blocks. The minimum is found on a grid of s.
The 95% confidence interval of s contains the values for which the minimum of J over `h²` exceeds its overall
minimum by at most 3.84, and the interval of `h²` is defined in the same way.

`test_hazards` is the minimum of J for `h² = s` minus the overall minimum, and `test_liability` is the minimum
for s = 1 minus the overall minimum. Both hypotheses are on the boundary of the parameter space. The statistics
are therefore compared with a distribution that is 0 with probability 1/2 and chi-square with one degree of
freedom otherwise. `test_fit` is the overall minimum of J. It is compared with a chi-square distribution whose
degrees of freedom are 1, plus 1 if the minimum is at `h² = s`, plus 1 if it is at s = 1. The risk share is not
estimated if `h_r²` is not positive, if the minimum over η is at 0 for every s, or if B is less than 10.

In simulations that used the jackknife covariances of real traits, the intervals of s and `h²` contained the
true value in 93% to 99% of replicates. At a significance level of 5%, `test_fit` rejected 4% to 5% of true
models, and `test_hazards` and `test_liability` rejected 3% to 4%. The results were similar when the jackknife
blocks were the 22 chromosomes or 10 blocks of equal size.

**Standard errors.** The traits derived from one event-time trait are analyzed with the same SNPs and jackknife
blocks. The standard errors of `h2_residual`, `h2_liability`, `h2_hazards`, `log_hazard_variance` and the
genetic correlations between the thirds are from the delete-one-block jackknife. They treat `G(v)` and `σ_r²` as
known.

## Rare variants

`summit sumstats genes` and `summit fit genes` ([Rare variants](Rare-variants.md)) define a set as the variants
of a gene that are in a mask (a list of variant classes, such as loss of function) and below a limit on the
minor-allele frequency. For a trait `y` let `P` be the projection off the `K` covariates, the intercept among
them, for its `n` people, `r = P y` the residuals, `s² = r'r / (n - K)` their variance, and `x_j` the
minor-allele counts of variant j. The burden is `b = Σ_j x_j`.

**Tests.** The score of a variant is `U_j = x_j'r / s`, with variance `V_jj`, where `V = X'PX`. The burden test uses
`Σ_j U_j`, SKAT uses `Q = Σ_j U_j²`, and ACAT-V combines the P values of the `U_j` with weights `V_jj`. In
SKAT and ACAT-V the variants with at most 10 minor alleles are first replaced by the sum of their alleles.

The score of a rare variant is a sum of the residuals of a few carriers, and it is far from normally distributed
unless the trait is normally distributed. Without an effect the carriers are a random draw of people, and with
`n_c` people who have `c` alleles the cumulant generating function of `x_j'r` is

```text
K(z) = Σ_c n_c log( mean_i exp(c z r_i) )
```

The saddlepoint approximation of Barndorff-Nielsen computes the P value of the score from `K(z)`, as the
probability of a score of at least this size in either direction. The approximation is used where the score is
more than 1.5 standard deviations from zero. The score, `U_j` or the sum of the burden test, is then replaced by
the value that has the same P value under a normal distribution. The probability of a score of at least u on one
side is limited to `exp(K(z) - z u)`, an upper bound that holds at every z ≥ 0. The bound matters for a 0/1
trait, because the score of a few carriers has a largest possible value in the direction of the more common
trait value. Beyond this value the approximation alone gives a probability that is far too large.

**Strata.** The variance of a trait can depend on the covariates, as it does for every 0/1 trait that the
covariates predict. When allele frequencies depend on the same covariates, as with ancestry, carriers are not a
random draw of all people. The people of each trait are therefore divided into strata in which the covariates
predict nearly the same variance, within a factor of 1.25, by a regression of `r_i²` on the covariates. Carriers
are treated as a random draw within each stratum. `K(z)` is the sum over the strata, each with its own numbers
of carriers, and the residuals are centered within each stratum. A stratum has at least 200 people. With
`--pairs`, people connected by relatives of the second degree or closer are assigned to one stratum by their
mean variance, because the members of a family have similar ancestry.

**Related people.** With `--pairs`, people who have copies of an allele from one ancestor form a cluster F, and
the clusters of a rare variant are a Poisson process given the number of alleles observed. A relative k of a
carrier i is in the cluster of an allele of i with probability `S_ik`, the relatedness. Relatives join
independently of each other, as is the case for siblings when i is their parent or one of them. Where both
parents of i are among the people, an allele of i comes from one of them, and the relatives on that parent's
side join with probability `2 S_ik` and those on the other side do not. The terms below are divided by the
number of people `|F|` of the cluster, because a cluster is counted once for each of its members. With `E_i` the
expectation over the cluster of an allele of person i, the cumulant generating function of the contribution of
one allele to the score is

```text
K(z) = (1/n) Σ_i { E_i[ Π_F η exp(z r_k) / |F| ] - E_i[ 1 / |F| ] } - log η,     (1/n) Σ_i E_i[ Π_F η exp(z r_k) ] = 1,
```

where the products are over the people of the cluster, and η is the solution of the second equation, which holds
the number of alleles at the number observed. Each stratum has its own η, and relatives in other strata do not
join. The curvature of `K(z)` at 0 is the variance of the score for a given number of alleles and for relatives
within a stratum. The variance `Σ_i r_i (r_i + Σ_k S_ik r_k) / n` can be larger, when relatives are in different
strata or when the residuals of people with many relatives differ from those of the others, and `z²/2` times the
difference is added to `K(z)`. The P value of a common variant is then that of its squared statistic divided by
the κ of [Tests with related people](#tests-with-related-people).

The clusters are exact for sibships and for parents with their children, and without relatives `K(z)` is
`log mean_i exp(z r_i)`. The clusters are approximate for a twin with other relatives and for three generations.
The number of people with two alleles is the observed one, which also accounts for children of related parents,
who often have two. In simulated families, which included children of cousins and of an uncle and his niece, P
values below 10⁻⁴ of skewed and 0/1 traits were less than three times as frequent as expected, also with a trait
frequency of 0.5% and with parents and children whose traits have different variances. P values below 10⁻⁵ were
up to four times as frequent as expected for skewed traits and fewer than five alleles.

Without effects `Q` is distributed as `Σ_k λ_k χ²₁`, where the `λ_k` are the eigenvalues of `V`. When `Q` is more than
one standard deviation above its mean, its P value is

```text
Pr(Q > q) = 1/(2πi) ∫ exp(L(z) - z q) / z dz,     L(z) = -1/2 Σ_k log(1 - 2 λ_k z)
```

along a path through the saddle point of the integrand that opens to the right. On this path the trapezoid rule
converges exponentially, with a relative error below 10⁻⁹ for P values of any size. Otherwise the P value is
that of the scaled chi-square with the same mean and variance.

**Effect from pairs of people.** Let every minor allele of the set have the effect `m`. For two different people i and k,

```text
E[b_i b_k r_i r_k] = b_i b_k ( m² (Pb)_i (Pb)_k + s² P_ik ),
```

where the variance of the noise is taken to be `s²`, from which it differs by the small share that one gene explains.

Summed over the ordered pairs of people who have no variant of the gene in common, this gives the unbiased estimate

```text
m̂² = Σ b_i b_k (r_i r_k - s² P_ik) / C,     C = Σ b_i (Pb)_i b_k (Pb)_k
```

The variance of the trait among carriers does not affect the estimate, because the sums do not include the
product of a person with themselves. They also leave out pairs of people with the same variant, who share the
haplotype around it and are more often distant relatives. With `--pairs` the listed pairs are left out of both
sums as well. When the effects of the variants differ, `m²` is the mean product of the effects of two different
variants, weighted by their pairs of carriers.

**Variance explained.** The burden of gene g explains `m_g² V_g / (n - K)` of the variance, with `V_g = b_g'P b_g`, and

```text
ĥ² = Σ_g m̂_g² V_g / (s² (n - K))
```

The estimate is unbiased for any distribution of the effects over genes, including one in which genes with fewer
carriers have larger effects, because each gene has its own denominator `C_g`. Genes with `C_g < 0.02 V_g²`, in which
one variant has more than 99% of the alleles, are left out. For two traits the products of the residual of one person
for the first trait and of the other person for the second give the covariance in the same way, with the denominators
`√(C₁C₂)` and `√(V₁V₂)` of the two traits.

**Standard errors.** The standard errors treat the genes and their effects as fixed and describe the sampling of
people. With `h_tu` the covariance that the burdens explain for the traits t and u (the variance when t = u),
`ρ_tu` the correlation of the residuals of the two traits in one person, and `N = Σ_g V_g² / (C_g (n - K)²)`,

```text
Cov(ĥ_tu, ĥ_vw) = N (ρ_tv ρ_uw + ρ_tw ρ_uv)
                  + (h_tv ρ_uw + h_tw ρ_uv + h_uv ρ_tw + h_uw ρ_tv) / (n - K)
```

A product `r_i r_k` contains the noise of person i times that of person k, and the noise of one times the effect of
the gene on the other. The first term is the variance from the former products, and the second that from the latter.
The variance of one estimate is thus `2N + 4 h²/(n - K)`, and that of a genetic correlation follows by the delta
method. A second standard error, `SE_JACKKNIFE`, comes from a jackknife over blocks of 25 neighboring genes. The
jackknife treats the genes as a sample as well. The model file of `--write-model` contains the replicates of the
jackknife.

If the effects of all genes have a mean other than zero, and some people have more rare alleles over the whole genome than
others by more than chance, the estimate also contains a part of the square of that mean. The covariates should
therefore include the ancestry components and the sequencing batches.

## Local heritability and genetic correlation

`summit fit local` ([Local heritability and genetic correlation](Local-genetic-correlation.md)) estimates the
heritability of each trait and the genetic covariance of each pair of traits in one region at a time. The noise,
the average variances and covariances of the small effects, and the distribution of the strong effects are
estimated from all regions.

**Model.** Consider a region of p variants with LD matrix `R = V Λ V'`, where the columns `v_k` of `V` are the
eigenvectors and the diagonal matrix `Λ` contains the eigenvalues `λ_k`. Let `z_i` be the vector of the summary
statistics of trait i at these variants, defined as `√n` times the partial correlations with the trait given the
covariates, where n is the sample size less the number of covariates and the intercept. Eigenvectors with `λ_k`
below 0.1 are not used. The statistics along the remaining eigenvectors (directions), scaled to a noise variance
of 1, are `u_i = Λ^(-1/2) V' z_i`, and we model them as

```text
u_i = S'β_i + b_i + e_i,     S = V Λ^(1/2)
Cov(b_ik, b_jk) = λ_k σ_ij,     Cov(e_ik, e_jk) = c_ij + o_k s_ij
```

independently across directions k. Here `β_i` is the vector of strong effects, `b_i` contains the contributions
of the small effects of all variants in the region, and `e_i` contains the noise and the contributions of small
effects outside the region. The parameter `σ_ij` is the covariance per variant of the small effects of traits i
and j in this region, `s_ij` is its average over the genome, and `c_ij` is the covariance of the noise, which
differs from 0 when the two GWAS have people in common. The factor `o_k = |R_out v_k|²/λ_k`, where `R_out` is
the LD of the variants outside the region with those in the region, determines how much the small effects
outside the region contribute to `u_ik`.

The local genetic covariance of traits i and j is the covariance of their genetic values from the variants of
the region. In units of the summary statistics, it is `β_i'Rβ_j + σ_ij p`, because the eigenvalues of `R` sum to
p. Division by the square root of the product of the two effective sample sizes gives it in units of the product
of the phenotypic standard deviations.

**Covariates.** The model is that of the genotypes and traits after both are adjusted for the covariates of the
GWAS. Let `X` be the genotypes of the region, `α` their effects on the trait `y`, and `Q` the projection that
removes the covariates. If `y` is the sum of `Xα`, the covariate effects and a residual `ε`, then `Qy = QXα + Qε`.
The covariate effects are removed whether or not the covariates are correlated with the genotypes, and the
statistics satisfy the model above, where `R` is the correlation matrix of `QX` and also determines the covariance
of the noise. The LD and the GWAS therefore need the same covariates. The estimates refer to adjusted genotypes and
traits. A local heritability is the variance of `QXα` as a share of the variance of `Qy`, and a local covariance is
defined in the same way. With LD scores computed with covariates, [`summit fit`](LD-scores.md#covariates-and-snp-variance-weights)
reports shares that refer to the variance of the genotypes before the adjustment, which is larger when covariates
such as principal components explain part of the genotypes. A covariate that is itself heritable changes the effects
`α` of each trait that is adjusted for it. They are then effects given the covariate, and they include an association
that the adjustment creates when the covariate and the trait share causes that are not in the model.

**Strong effects.** We model `β_i` as a sum of single effects ([SuSiE](https://doi.org/10.1111/rssb.12388)).
Each single effect is absent or located at one variant, and all variants have the same prior probability. The
size of an effect is normally distributed with mean 0 and one of nine variances from 20 to about 30,000, on the
scale where the noise of a statistic has variance 1. The probabilities of the nine variances, and the
probabilities that a region has a first effect, a second effect and so on up to the eighth, are estimated for
each trait by maximum likelihood over all regions. No parameter of the strong effects is estimated from a single
region. The fit starts with 8 effects and doubles their number, up to 64, as long as each of them is more likely
to exist than not.

**Noise and small effects.** Let `m_i` be the posterior mean of `S'β_i`, `P_i` the posterior covariance matrix
of `β_i`, and `x_i = u_i - m_i` the statistics after the fitted strong effects are subtracted. The fitted
effects also absorb some of the noise and of the small effects. Let `D_i` be the diagonal matrix of the
variances of `b_ik + e_ik`, and let `J_i = S'P_i S D_i^(-1)`, which is the derivative of `m_i` with respect to
`u_i`. The degrees of freedom of the fit are `d_i = tr J_i`. For a pair of traits, write `L` for the diagonal
matrix of the values `λ_k + o_k`. The products `x_ik x_jk`, summed over the directions, lack a part of what the
two traits have in common around the strong effects, because each fit has taken some of it. They lack
`c_ij (d_i + d_j - t_ij)` of the noise, where `t_ij = tr(J_i J_j')`, and
`s_ij (tr(L J_i) + tr(L J_j) - tr(J_i L J_j'))` of the small effects. In direction k, we take this to be the
share `φ_k` of the noise and the share `ψ_k` of the small effects,

```text
φ_k = (1 - t_ij / (d_i + d_j)) (J_i,kk + J_j,kk)
ψ_k = (1 - tr(J_i L J_j') / (tr(L J_i) + tr(L J_j))) (J_i,kk + J_j,kk)
```

where a share below 0 is set to 0. When no share is set to 0, the two sums are exact if the fits are linear in
the statistics. The absorbed part `φ_k c_ij + ψ_k (λ_k + o_k) s_ij` is added to each product `x_ik x_jk`, with the
parameters of the previous round. For a single trait, the corresponding term is the posterior variance of
`S'β_i`. The expected value of the result is a linear function of `λ_k + o_k` with intercept `c_ij` and slope
`s_ij`. We estimate both by weighted least squares over the directions of all regions.

The covariance `σ_ij` of a single region is estimated from its own directions given `c_ij` and `s_ij`. The
product `x_ik x_jk` contains `(1 - ψ_k) λ_k σ_ij`, and the weighted sum of the products less their noise is
divided by the sum of the weights times `(1 - ψ_k) λ_k`. The estimates are then shrunk. For each pair of traits,
the distribution of the regional values is modeled as a mixture of normal distributions with a common center and
estimated from all regions by the EM algorithm. A few regions that differ strongly from the others can therefore
keep values close to their own estimates, while the other regions are shrunk toward the center. The center is
also estimated by maximum likelihood. With this choice, shrinkage barely changes the sum over regions of the
values divided by their sampling variances.

The fits of the strong effects and the parameters are updated in turn until the parameters converge. Regions whose
strong effects still change with those of the regions in LD with them are then refitted until they converge, in at
most 30 passes. The log lists the regions that have not converged. The estimates `h_ij` below and their tests use
only `c_ij` and `s_ij` from this model, and the strong effects of a region only to correct the statistics of the
regions in LD with it.

**Estimates.** Let M be the number of directions of a region, and let

```text
f_ij = c_ij + s_ij Σ_k o_k / M
```

be the covariance per direction of the noise and the small effects outside the region, which we treat as equal in
all directions. We estimate the local genetic covariance, in units of the summary statistics, by

```text
h_ij = u_i'u_j - M f_ij
```

and the local heritability of trait i by `h_ii`. For given `c_ij` and `s_ij`, the expected value of `h_ij` is the
local genetic covariance from the M directions, whatever the number, sizes and positions of the effects in the region.
We do not truncate the estimates. In `f_ii`, the noise variance `c_ii` is set to 1, its value in a linear regression
with unrelated people. With `--fitted-noise` or `--reference-ld`, the estimate of `c_ii` is used when it is above 1.
The estimated variance can be slightly below 1 when causal variants are not among the variants of the analysis, and it
would then increase the local heritabilities. The covariance `c_ij` of two traits is always the estimated one.

**Standard errors.** For given effects in the region and normally distributed noise,

```text
Var(h_ij) = M (f_ii f_jj + f_ij²) + η_ii f_jj + η_jj f_ii + 2 η_ij f_ij
```

where `η_ij` is the expected value of `h_ij`. The covariances of the errors of `h_ii`, `h_jj` and `h_ij` have the same
form. We replace `η_ij` by the estimates, with negative variances set to 0 and the covariance limited to the range
that the two variances allow. The parameters `c_ij` and `s_ij` are treated as known. Their errors are the same in all
regions. They are small compared with the standard error of a single region, but they accumulate in a sum over the
genome.

**P value.** The null hypothesis is `η_ij = 0`. It holds when the two traits have causal variants that are not in LD, and
also when they share causal variants whose contributions cancel. Two different causal variants in LD, one for each
trait, have a covariance and do not satisfy it. The statistic `u_i'u_j` is a sum of M products of two normally
distributed variables, and its tails are heavier than those of a normal distribution. Under the null hypothesis,

```text
log E[exp(t u_i'u_j)] = -(M/2) log δ(t) + t² (η_ii f_jj + η_jj f_ii) / (2 δ(t)),     δ(t) = (1 - t f_ij)² - t² f_ii f_jj
```

The two-sided P value is computed from this function with the saddlepoint approximation of
[Barndorff-Nielsen](https://doi.org/10.1093/biomet/73.2.307). The function depends on the two local variances. When
the noise of the traits is correlated, the errors of `h_ii` and `h_jj` are correlated with the error of `h_ij`. With
these estimates, the P values of covariances with the opposite sign to `f_ij` would be too small. We therefore use the
parts of `h_ii` and `h_jj` that are uncorrelated with `h_ij` under the null hypothesis. For trait i, this part is the
solution of

```text
η_ii = h_ii - 2 f_ij (M f_ii + η_ii) h_ij / (M (f_ii f_jj + f_ij²) + η_ii f_jj + η_jj f_ii)
```

with negative values set to 0. The equations of the two traits are solved iteratively.

For a local heritability, `u_i'u_i / f_ii` has a chi-square distribution with M degrees of freedom when `η_ii = 0`,
which gives its P value.

**Estimates under the model.** The columns `COV_MODEL` and `H2_MODEL` use the model within the region as well. The
covariance of the strong effects is estimated by

```text
g_ij = m_i'u_j + m_j'u_i - m_i'm_j - Σ_k (φ_k c_ij + ψ_k o_k s_ij)
```

The error of `g_ij` contains the errors of the two fits only as a product. The shrinkage of a single fit
therefore does not bias `g_ij` to first order. The covariance of the region is `g_ij` plus `σ_ij` times the part
of p that the two fits do not absorb, which is p minus the sum over k of `ψ_k λ_k`. For the heritability of
trait i, we use `2m_i'u_i - m_i'm_i` minus the posterior variance of `S'β_i` for the strong effects and add
`σ_ii p`. Because `σ_ij` is shrunk toward the values of the other regions, these estimates are not unbiased in a single
region.

For a fit that depends only on the statistics of its own trait, Stein's identity gives

```text
Var(m_i'e_j - c_ij d_i) = c_jj E[|m_i|²] + c_ij² E[tr J_i²]
Cov(m_i'e_j, m_j'e_i)   = c_ij E[m_i'm_j] + c_ii c_jj E[tr(J_i J_j)]
```

and the product of the errors of the two fits adds another `c_ii c_jj tr(J_i J_j)`. In a region without a clear
signal, `J_i` is near 0 and `tr J_i²` can be much smaller than its expectation, and we therefore also add
`c_ij² d_i`. The small effects outside the region are included in the terms with `m_i` and `m_j` as additional
noise with covariance `o_k s_ij`. The variance of the covariance also includes the sampling
variance of the estimate of `σ_ij` and the variance of the contribution of normally distributed small effects
around its expectation `σ_ij p`. The variance of a heritability further includes the posterior variance of
`|S'β_i|²` that is due to effects whose existence is uncertain.

**Confidence interval of the correlation.** Let `v` be the vector of the two local variances and the local
covariance of a pair of traits, `v̂` its estimate from `h_ii`, `h_jj` and `h_ij`, and `W` the covariance matrix of
the estimation errors. The 95% confidence interval contains every correlation `ρ` for which some pair of variances
satisfies `(v̂ - v)'W^(-1)(v̂ - v) ≤ 3.84`, the 95% quantile of the chi-square distribution with one degree of
freedom. The correlation is reported when the P values of both local heritabilities are below 0.05 divided by the
number of regions and the same condition excludes a variance of 0 for both traits. Its estimate `h_ij / √(h_ii
h_jj)` can lie outside the range from -1 to 1, while the interval is limited to this range. If no correlation in
this range satisfies the condition, both limits are set to -1 or to 1.

**Signals near boundaries.** The strong effects of a region also contribute to the statistics of the regions in
LD with it, and we subtract these contributions using the stored LD between the regions. In the first round, the
other regions have not been fitted yet, and the same signal can appear on both sides of a boundary. Before the
second round, we therefore compare the effects whose fitted statistics are correlated across a boundary (r²
above 0.1) in a joint model of the regions. The effect that explains the most is kept. Each other effect is kept
if it is more likely to exist than not, given what it explains beyond the effects already kept, its prior
probability, the estimated distribution of effect sizes and the number of variants at which it may be located.
The sizes of the effects that are kept are then estimated jointly. Two signals with r² above 0.95 across a
boundary are treated as one signal. It is assigned to the region in which the effects of all traits at that
location explain the most in total. A variant with effects on two traits is then assigned to the same region for
both, which allows their covariance to be estimated.

Subtracting the effects of other regions can substantially increase the statistics of a region only when the
stored LD does not match the LD in the people of the GWAS. If the largest statistic of a trait increases to more
than twice the largest value in these regions, the region is fitted without the others, and the log reports it.

**LD from other people.** When the LD comes from N people and the summary statistics from n, the difference `Δ`
between the two LD matrices adds the error `Δβ_i` to the statistics. For two vectors a and b,

```text
Cov(a'Δβ_i, b'Δβ_j) = κ [(a'Rb)(β_i'Rβ_j) + (a'Rβ_j)(b'Rβ_i)]
```

where `κ = 1/n - 1/N` if the n people are among the N and `κ = 1/n + 1/N` if the two samples have no people in
common. The first term is noise in all directions of the region and is added to `c_ij`. The error of `h_ij` that `Δ`
causes is `β_i'Δβ_j` when the local genetic covariance refers to the LD of the people of the GWAS. For two traits of
the same people, the first term already gives `h_ij` twice the variance of this error, and we add nothing else.
Relative to the LD of the population, the error is larger by the sampling of the LD in the GWAS itself. This part is
not in the standard errors, and it matters only when a region explains a large share of the variance. The second
term acts along the strong effects themselves and is added to the variances of their estimates under the model. The
strong effects of other regions, when subtracted from the statistics of a region, leave an error of the same form,
with `β_i'Rβ_j` computed in their own region.

The eigenvalues `λ̂_k` and eigenvectors `v̂_k` of the LD matrix of a reference panel differ from those of the
population. The variance `v̂_k'Rv̂_k` of a statistic along `v̂_k`, with `R` the LD matrix of the population, is
smaller than `λ̂_k` for the largest eigenvalues and larger for the smallest. Let
`θ_k(t) = Σ_l λ̂_l/(λ̂_l - λ̂_k - ιtλ̂_k/√N)`, where `ι` is the imaginary unit and the sum is over all
eigenvalues of the region, including those below 0.1. With `θ_k = 2θ_k(1) - θ_k(2)`, which extrapolates to t =
0, and `q_k = 1/(1 - θ_k/N)`, we use

```text
v̂_k'Rv̂_k                = λ̂_k |q_k|²
v̂_k'R²v̂_k / v̂_k'Rv̂_k    = p/N + λ̂_k (2 Re q_k - 1)
```

The first equation is the result of [Ledoit and Péché](https://doi.org/10.1007/s00440-010-0298-3), and the
second follows from the same resolvent. With `--reference-ld`, the fit replaces `λ_k` by `v̂_k'Rv̂_k`. The
second quantity exceeds the first because the eigenvectors of the panel are not those of the population. This
difference gives the additional variance that the small effects of the region contribute along `v̂_k`, and it is
added to `o_k`. The factor `o_k` itself is `|R_out v̂_k|²/v̂_k'Rv̂_k`. The panel gives `|R_out v̂_k|²/λ̂_k`,
which sampling increases by at most `1/N` for each variant outside the region. We subtract this amount and
multiply the result by `|q_k|²`. The statistics are not exactly independent across the directions `v̂_k`, and
the standard errors do not account for this. In simulated regions of 2,000 to 3,500 variants, the standard
errors were too small by 2% to 4% with the LD of 5,000 people and by 20% with the LD of 500 people.

**Missing statistics.** A missing statistic is replaced by its expectation given the statistics of the other
variants in the region, plus a random draw of the remaining noise. Let the subscripts `obs` and `mis` denote the
variants with and without statistics, and let `C` be the matrix of the noise covariances `c_ij` of the traits.
Then

```text
z_mis = R_mis,obs R_obs,obs^(-1) z_obs + e
Cov(e) = (R_mis,mis - R_mis,obs R_obs,obs^(-1) R_obs,mis) ⊗ C
```

and the noise of a trait has covariance `R`, as it would without missing statistics. Without the random draw,
the noise would be smaller in the directions with small eigenvalues, and the estimated heritability would be too
high. The observed statistics are not changed, and the draws use a fixed seed. The matrix `C` comes from a
preliminary fit to all regions that accounts for the missing statistics. We add 0.003 to the diagonal of `R`
before the inversion.

When two traits lack statistics at different variants, they share less noise than `C` in the directions with
small eigenvalues, and the contributions of small effects are also reduced there. We estimate both reductions by
simulation. In each region, 100 simulated sets of noise and of small effects are imputed with the missing
variants of each trait. The mean products for two traits, computed within classes of `λ_k + o_k`, give the
proportion of `c_ij` and the proportion of `λ_k σ_ij + o_k s_ij` that the two traits share, and the model
multiplies the two terms by these proportions. A strong effect at a variant without a statistic is observed only
through the variants in LD with it. The estimate does not include the remainder, and the standard error does not
account for this loss.

**Boundaries of the regions.** `summit ldmatrix local` chooses the boundaries on a chromosome by dynamic
programming, which minimizes the total cost of the boundaries and regions. The cost of a boundary is the sum of
r² between the variants on its two sides, divided by the median of this sum over all possible positions. Pairs
of variants more than 2 Mb apart are included only if they are in LD by the criterion given below. The cost of a
region is half its squared length in units of `--region-size`. Regions are between 0.4 and 10 times this size
and contain at most 20,000 variants. Regions longer than 3 times this size are rare and occur where strong LD
extends over a long stretch, as around some centromeres. A gap without variants adds at most 0.05 units to the
length of a region.

**LD between regions.** The LD between adjacent regions is stored in full. For regions further apart, we store
only the LD of the variants that are in LD with at least one variant of the other region. We compute this LD for
all regions within 5 Mb of each other, and at larger distances as long as the regions in between are also in LD.
Two distant variants are considered to be in LD if r² is above 0.01 and if a correlation of this size is
expected by chance in fewer than one in e²⁰ pairs of variants. The second criterion is evaluated in 10,000 of
the people with [Bennett's inequality](https://doi.org/10.1080/01621459.1962.10482149). For common variants, it
is weaker than the first in samples of more than 4,000 people. Rare variants can reach r² of 0.01 when a few
people happen to carry both, and the second criterion excludes most of these pairs.

## Factor models

`summit fit factor` and `summit sumstats factor` ([Factor models](Factor-models.md)) describe the genetic
covariance matrix of several traits by factors and compute association statistics for the factors.

**Model of the matrix.** Let `G` be the genetic covariance matrix of K standardized traits. The model is

```text
G = L F L' + Ψ
```

where the K × m matrix `L` contains the loadings of the traits on m factors, `F` contains the correlations
between the factors, whose genetic variances are 1, and `Ψ` contains the genetic variances that are specific to
single traits. `Ψ` is diagonal except for the entries of the pairs in `--same`. We estimate the parameters by
least squares over the entries on and above the diagonal of `Ĝ`, the estimate of `G`, and weight each entry by
the inverse of its jackknife variance. The specific variances are not constrained to be positive.

For exploratory factors, `F` is the identity matrix in the fit, and m(m - 1)/2 loadings are set to 0, which
fixes the rotation without restricting `L L'`. The loadings are then rotated by the direct oblimin criterion.

**Standard errors.** The model is fitted again without each jackknife block, with the weights recomputed from
the other blocks. The delete-one values of all reported quantities give their standard errors. The exploratory
loadings of each of these fits are rotated to be as close as possible to those of the full fit.

**Test of fit.** Let `r` be the vector of the weighted residuals of the entries of `Ĝ`. If the model holds,
`r'r` is distributed as a weighted sum of chi-square variables with one degree of freedom. The weights are the
eigenvalues of the covariance matrix of `r`, which we estimate from the jackknife blocks after projection on the
residuals of the model. We refer `r'r` to a scaled chi-square distribution with the same mean and variance
([Satterthwaite](https://doi.org/10.2307/3002019)). Its degrees of freedom are the column `EFFECTIVE_DF`. The
estimate of the sum of the squared eigenvalues is corrected for the finite number of blocks.

**Number of factors.** For each block, we compare the matrix estimated from this block alone with the model
fitted to the other blocks. The prediction error is the sum of the squared differences of their entries, divided
by the jackknife variances. `GAIN` is the mean decrease of the prediction error when a factor is added, and its
standard error is computed from the variation of the decrease among the blocks.

**Statistics of a factor.** For a variant, let `b` be the vector of its estimated effects on the K standardized
traits and `N` the covariance matrix of their errors. The errors of two traits are correlated when their GWAS
have people in common. We write `b = L f + d + e`, where `f` contains the effects of the variant on the factors,
`d` its effects on single traits, and `e` the errors. Over the variants, `d` has the covariance matrix `Ψ/M_e`,
where `1/M_e` is the mean share of the genetic variances explained by one variant. We estimate it from the mean
chi-square statistic of the traits. The estimate of `f` is `W'b` with

```text
W = O⁻¹ L (L' O⁻¹ L)⁻¹,     O = N + Ψ/M_e
```

where `N` is computed for a typical variant, and negative specific variances are replaced by 0. Because `W'L` is
the identity matrix, the statistic of a factor does not respond to effects that act through the other factors.
The same `W` is used for all variants with statistics for the same traits. Apart from the additional error
described below, the statistics of a factor are therefore those of a GWAS of the weighted sum of the traits.
Heritabilities and genetic correlations estimated from them refer to this sum.

The error variance of the statistic is `W'N W`, computed with the standard errors of the variant. Errors in the
loadings of the traits on the other factors add a term. For factor g, it is
`Σ_hl f_h f_l w_g' Cov(L_h, L_l) w_g` over the factors h and l other than g, where `w_g` is column g of `W`,
`L_h` is column h of `L`, and the covariance is that of the jackknife. The effects `f_h` are the estimates of
the same variant, reduced so that their squares do not contain their own error variance. This term is negligible
except for variants with strong effects on the other factors. In simulations with a standard error of 0.02 for
each loading, 20% of the tests of one factor had P values below 0.05 without this term when the effect on the
other factor was 100 standard errors, and 5% had such P values with it.

After whole-genome predictors, `N` differs between chromosomes, and with `--pairs` it includes the covariance
between related people.

**P value without one trait.** For each trait, `W` is computed again without the trait, and the largest of the
resulting P values is reported. A pair in `--same` is left out together. If the variant affects at most one
trait directly, the statistic without this trait has mean 0 when the variant has no effect on the factor. The
largest P value is at least the P value of this statistic. For any size of the effect on the single trait, the
probability that it is below a threshold is therefore at most the threshold. When the remaining traits do not
determine a factor, its P value without the trait is 1. The bound on the probability holds for all variants
together. Among variants selected because the P value of the factor is below 5 × 10⁻⁸, errors that increased the
statistic of the factor have often also increased the statistic without the trait. In simulations of variants
with an effect on one of 4 or 10 traits, the proportion of the selected variants with a P value without one
trait below 0.0002 was about 1 to 11 times this value. None of the 5 million selected variants had a P value
without one trait below 5 × 10⁻⁸.

**Heterogeneity.** The test statistic is the squared distance of `b` from the nearest vector of the form `L f`,

```text
Q = min_f (b - L f)' (N + V_f)⁻¹ (b - L f)
```

where `V_f` is the covariance matrix of the errors in `L f` that come from the errors in the loadings. It is
omitted for variants for which it is below 0.1% of the error variance of every trait. `Q` is compared with a
chi-square distribution with K - m degrees of freedom.

**One trait given others.** Let `G_xx` be the genetic covariance matrix of the other traits and `g_xy` their
genetic covariances with the trait. The regression coefficients are `γ = G_xx⁻¹ g_xy`, and the remaining genetic
variance is `σ² = g_yy - γ'g_xy`, where `g_yy` is the genetic variance of the trait. The estimated effect of a
variant is `(b_y - γ'b_x)/σ`, where `b_y` and `b_x` are its effects on the trait and on the other traits. This
is the factor model in which each other trait has its own factor and the remaining part of the trait is one more
factor, without specific variances. The standard errors include the term for the errors in `γ`, as above. In
simulations of variants with effects of 10 to 100 standard errors on another trait, 4% to 5% of the P values
were below 0.05. For effects of 40 or more standard errors, about 0.25% were below 0.001.

## Whole-genome predictors

`summit pgs loco` ([Whole-genome predictors](Whole-genome-predictors.md)) fits, for every trait `y` scaled to
variance 1 after adjustment for its covariates `Z`,

```text
y = Z α + X b + ε,     ε ~ N(0, σ²),     b_j ~ Σ_k π_k N(0, v_k w_j)
```

where `X` contains the standardized genotypes of `M` variants, `b_j` is the effect of variant j, and `N(0, v)`
is a normal distribution with variance v. An effect belongs to the kth of several normal distributions with
probability `π_k`. `w_j` is proportional to `[2 p_j (1 - p_j)]^0.7` for a variant of frequency `p_j`, with
mean 1. The variance of an effect per allele is then proportional to `[2p(1-p)]^-0.3`. The predictions are used
leaving one chromosome out (LOCO).

**Two priors.** Every trait is fitted with two sets of `π` and `v`. In the first, all effects come from one normal
distribution with the average variance `h²/M`. In the second, the variances are 0 and `2^k h²/M` for k from -2 to at
least 10 (up to about `h²/500` with many variants), and every size has the same share `π_k v_k` of the heritability.
The first prior suits traits with very many small effects, and the second suits traits that also have large
effects. With `ŷ₁` and `ŷ₂` the predictions of the two fits, the prediction of a trait is `ω₁ŷ₁ + ω₂ŷ₂`, where
the weights `ω ≥ 0` are estimated by least squares. Because the predictions in this regression leave out each
person's own trait value (see below), the better prior receives the larger weight without a separate validation
sample.

**The fit.** The posterior is approximated by one in which the variants are independent (variational Bayes). Its means
are updated one variant at a time within blocks of 1,000 neighboring variants, from the products of the block
with the current residuals and the LD of the block, and the residuals of all traits are updated after each
block. Each pass updates a block in at most 10 rounds over its variants. The LD of a block is computed in about
50,000 people and is used only within these rounds, while the products of every pass use all people. A fit is
finished when a pass lowers its prediction error by less than 0.1%.

**Variances.** The heritability is estimated first, by Haseman-Elston regression in the pass that computes the LD, and
kept within 0.001 and 0.95. An estimate above 0.7 is limited to 1 and lowered by two standard errors, but not
below 0.7, because a fit with a high `h²` in few people nearly reproduces each person's own value. The
heritability fixes `σ² = 1 - h²` and `Σ_k π_k v_k = h²/M`. The shares `π` are not estimated from the data,
because the approximate posterior is too narrow. Estimated shares would make very polygenic traits appear sparse
and lower the accuracy of their predictions.

**Predictions without the person's own value.** The fitted value `ŷ_i` contains `y_i`. With `h_i = ∂ŷ_i/∂y_i`, the
prediction without it is `y_i - (y_i - ŷ_i)/(1 - h_i)`, as in the leave-one-out residuals of a linear smoother. Among
many variants `h_i` is nearly the same for everyone and is replaced by its mean, `h = tr(∂ŷ/∂y)/n`. The symbol
`h²` denotes the heritability throughout. The K covariates contribute `K/n` to `h`. For the variants, a vector
`ξ` of random signs is propagated through the derivative of the updates as they were run, and `ξ'(∂(X b)/∂y)ξ`
has the trace as its expectation. The products of `ξ` with single chromosomes give the contribution `h_c` of
each chromosome. The prediction of chromosome c for person i is

```text
x_ic' b_c - h_c (y_i - ŷ_i)/(1 - h),     h = K/n + Σ_c h_c
```

for a person with a trait value and `x_ic' b_c` for a person without one. Each of the two priors has its own
`b`, `ŷ` and `h`, and the output contains the sum of the two predictions with the weights `ω`. The division by
`1 - h` is exact for a linear smoother that has converged. For a fit that stops earlier, the prediction is close
to a multiple of one that does not contain the person's value, and the slopes of the tests below absorb the
multiple.

**The tests.** For a variant of chromosome c let `L_c` contain the sums of these predictions over the other
chromosomes, one column per trait of the output. The trait tested is `r_c = y - L_c g_c`, with the least-squares
slopes `g_c` of `y` on `L_c` given the covariates, and its statistics are those of `summit sumstats` with `r_c`
in place of `y`. The slope is close to 1 for the trait's own predictor, and the predictors of the other traits
contribute through their genetic correlations with the trait. The variants of chromosome c do not contribute to
`L_c`, and their effects stay in `r_c`.

**Related people.** Let H be the matrix of the derivatives `∂ŷ_i/∂y_k`, and S the relatedness of the listed pairs, as
in [Tests with related people](#tests-with-related-people). The fitted value of person i contains the trait values of
the person's relatives k with weights `H_ik` that are larger than those of other people. If k stays in the
prediction, the effects of the variants of chromosome c, which i and k share, enter the test through `y_k`. With
`--pairs` the predictions leave the family out. Let `e = y - ŷ` be the residuals of the fit and `u` the residual
that each person would have in a fit without that person's family. For a linear smoother and the people F of a
family, `u_F = [(I - H)_FF]⁻¹ e_F` exactly. In a ridge regression this inverse is close to a combination of I
and of the relatedness. SUMMIT approximates u for everyone by

```text
u = γ (e + ρ S e),     0 ≤ ρ < 1.
```

With this approximation, no equations have to be solved for individual families. The numbers γ and ρ are chosen
so that `(I + ρS)⁻¹ / γ` agrees with `I - H` in two quantities, the mean `1 - h` of the diagonal and the sum of
the elementwise products with S. The random vector `ξ` from which h is estimated also gives the second quantity,
because `E[ξ'S H ξ] = tr(S H)`. The required eigenvalues of S are computed by Lanczos iteration. The prediction
of chromosome c for person i is then

```text
x_ic' b_c - (h_c / Σ_c h_c) (u_i - e_i),     u_i - e_i = (γ - 1) e_i + γ ρ (S e)_i.
```

A person without a trait value has no `e_i`, and only the relatives' part `γ ρ (S e)_i` remains. In simulated
families of two parents and four children, the predictions had a correlation of 0.997 with those of fits that
left each family out, and the slope of one on the other was 1.00. The heritability that the fit uses is
estimated without the listed pairs.

The covariance between relatives that remains after the predictors is noise for
the test, and a part of it can be removed with the trait values of a person's
relatives. The linear test uses `a = P W⁻¹ r_c` in place of `r_c`, with

```text
W = I + q Σ_d τ_d S_d,     τ_d = r_c'S_d r_c / (|S_d|² r_c'r_c / n),
```

where `S_d` contains the relatedness of the pairs of degree d and zeros elsewhere, `|S_d|²` is the sum of its
squared entries, and `τ_d` is thus the slope of the products of two relatives' residuals on their relatedness,
in units of the variance of `r_c`. The weights depend on the trait and the pairs but not on the genotypes of the
tested variant. The argument of [Tests with related people](#tests-with-related-people) therefore holds for `a`
with any W, with κ computed from `a`. Incorrect weights lower the power of the test and do not affect its
validity. The slope of `a` on the genotypes estimates f times the effect, with `f = tr(W⁻¹(I + S)) / n`, and is
divided by f. The test has the power of an unweighted test in `f² (r_c'r_c) / (κ a'a)` times as many people.
SUMMIT uses the q among 1, 1/2, 1/4, 1/8 and 0 for which this factor is largest.

**h² and rg after the predictors.** Let `ρ_j²` be the squared correlation of variant j with `r_c`, `v_c` the variance
of `r_c` as a share of that of the trait, `ℓ_j` the LD score of the variant and h² the heritability of the trait
before the predictors are removed. For unrelated people `v_c ρ_j²` has the expectation `v_c / n + ℓ_j h² / M`. Given
statistics after the predictors, `summit fit` therefore subtracts `v_c / n` in place of `1/n`, and for rg the
corresponding part of the overlapping covariance. The noise of the estimates decreases by the share of the
variance that the predictors explain.

With assortative mating or population structure the genetic values of different chromosomes are correlated. The h²
from ordinary least-squares statistics then includes the contribution of this correlation. The predictors of the
other chromosomes also remove the part of the genetic values of chromosome c that these chromosomes predict.
Predictors that explain the share R² of the trait's variance remove about the share `R²/h²` of this
contribution, and the estimate lies between the h² without the contribution and the h² from least-squares
statistics, and moves toward the former as the sample grows.

With `--pairs` the statistics are computed from `a = P W⁻¹ r_c / f`. Let `K_c` be the relatedness matrix of the
variants of the chromosome and `D` its deviation from the pedigree, `K_c = I + S + D`. The deviations of
different pairs have the covariance of the sampling of genotypes in the pedigree,
`Cov(D_il, D_km) ∝ (I + S)_ik (I + S)_lm + (I + S)_im (I + S)_lk`. The part of `a'K_c a` that grows with the LD
scores is then proportional to `tr(W⁻¹(I + S))² / f² = n²`, as without weights, up to a term of the relative
size 1/n. The rest is `a'(I + S)a`, a function of the trait and the pairs. One number per trait and chromosome
is therefore enough, and `summit fit` subtracts `a'(I + S)a / n²` in place of `v_c / n`. For rg of the traits s
and t it subtracts `a_s'(I + S)a_t / n_s n_t`. This correction neglects two effects. First, a variant is
correlated with more of its chromosome among siblings, who share long segments, than in the population. This
adds about 1% to h² in a sample of 5,000 sib pairs and a negligible amount in a biobank. Second, the weights
count the differences between siblings more than those between families, which moves the estimate toward the
effects within families where the two differ.

**Statistics of other programs.** The effect `b_j` that BOLT-LMM or REGENIE reports for unrelated people is on
the scale of the trait, and its standard error `se_j` is that of a trait with the variance of `r_c`. With the
genotype variance `2 p_j (1 - p_j)` and the trait's variance V, `summit sumstats mixed` estimates `v_c` by the
median of `n se_j² 2 p_j (1 - p_j) / V` over the common variants of the chromosome, and the statistics then
enter the equations above. Because `v_c` is one number per chromosome, errors in `p_j` and variants that are
imputed with less certainty hardly affect the estimate.

**G×E after the predictors.** `summit sumstats gxe --loco` computes the scores of the variants of chromosome c, and of
their products with the context E, with `r_c = y - L_c g_c - E L_c g'_c` in place of y. The term with E lets the
slopes on the predictors depend on the context. The part of a squared score that comes from two different people
still contains the additive and G×E effects of chromosome c, on the scale of the trait, without the noise of
what the predictors explain. The part that pairs each person with themselves must remain that of the trait y,
from which N×E and the residual variance are estimated. With y scaled so that `y'y` is the residual rank `r_P`,
SUMMIT therefore subtracts from the squared scores of the two kinds of features

```text
G:     (r_c'r_c - y'y) / r_P,        G×E:   Σ_i E_i² (r_ci² - y_i²) / Σ_i E_i²,
```

which are the values of the column `REL_M` of the tables. The equations, N×E and the residual moments are
otherwise unchanged. With `--pairs` the column also contains the products of the listed pairs (i, i') in the
scores of chromosome c, `Σ K_c(i, i') r_ci r_ci' / r_P`, with `K_c` the relatedness matrix of the chromosome's
variants. The [person-level](#person-level-variance) sums `Y_fc` use the scores of the weighted phenotypes
multiplied by those of `r_c`, with the same correction of the part that pairs each person with themselves.

When the genetic values of the chromosomes are correlated, the predictors reduce the variance components, as described
for h² above. If all effects grow with E in the same proportion, the predictors reduce the G and the G×E
variance by the same share, and the ratio of the two stays the same. If the slopes on the predictors did not
depend on E, only the G variance would be reduced. G×E effects that are independent of the additive ones are not
in the predictors, and the expectation of their variance does not change. The
[between-block](#between-block-signal-covariance) term is computed as without predictors, which is an upper
bound here.

## PGS posterior mean

`summit pgs` and the [PGS API](PGS-API.md) compute polygenic scores (PGS) as
posterior means under a normal prior on the SNP effects. For each SNP j, let
`b_j ~ N(0, Λ/M)`, where `b_j` holds the SNP's Q effects across the context
basis and Λ is the Q × Q prior covariance. The phenotype is `y = g + Z α + ε`,
where `g_i = Σ_j X_ij φ_iᵀ b_j`, Z is the fixed-effect design with coefficients
α, and ε has a positive diagonal covariance `Σ_ε`. The covariance of y is

```math
\Sigma_y=\Sigma_\varepsilon+(XX^T/M)\odot(\Phi\Lambda\Phi^T).
```

With P the projection that removes the columns of Z, the solver finds u in
the orthogonal complement of Z.

```math
P\Sigma_y P u=Py,\qquad Pu=u.
```

It uses projected conjugate gradients with preconditioner
`P diag(Σ_y)⁻¹ P`. Accepted solutions satisfy
`||Py - P Σ_y u|| <= max(atol, rtol ||Py||)`, with absolute and relative
tolerances atol and rtol, evaluated with a new application of `Σ_y`.
`y - Σ_y u` lies in the span of the linearly independent columns of Z, and its
coefficients on them are the fixed effects. The posterior mean SNP weights, one
row per SNP, are

```math
B=X^T\mathrm{diag}(u)\,\Phi\Lambda/M.
```

The algorithm requires neither an inverse of Λ nor an N × N matrix.
Singular, additive-only, amplification-only and zero genetic
priors are valid. The [next section](#amplification-and-residual-response)
defines amplification.

## Amplification and residual response

This section splits a covariance `Ω` of SNP effects across the context basis
into the part that is proportional to the additive effect and the rest.
Partition a covariance with positive baseline variance `ω_00` as

```math
\Omega=\begin{pmatrix}\omega_{00}&\omega_{0E}^T\\ \omega_{0E}&\Omega_{EE}\end{pmatrix},\qquad
a=\omega_{0E}/\omega_{00},\qquad S=\Omega_{EE}-\omega_{0E}\,\omega_{0E}^T/\omega_{00}.
```

The amplification a is the proportional change of all genetic effects per
unit of each context. S, the residual response covariance, is the covariance
of the context-specific effects left after removing their linear dependence on
the additive effect. [G×E models](GxE-models.md#summit-gxe-many-exposures)
calls S the effect heterogeneity. A prior with separate scales for the two
parts is

```math
\Lambda=\kappa_A\,\omega_{00}
\begin{pmatrix}1\\a\end{pmatrix}
\begin{pmatrix}1&a^T\end{pmatrix}
+\kappa_H\begin{pmatrix}0&0\\0&S\end{pmatrix},
```

where `κ_A` and `κ_H` are nonnegative factors, the arguments `kappa_a` and `kappa_h` of the
`separate_scales` prior ([PGS API](PGS-API.md)).

The eigenvalues and directions of the residual response come from
`H^(1/2) S H^(1/2)`, where H, the context metric, is the covariance of the context
variables in the discovery sample, returned by `fit_contexts` and stored with the prior. Changing these
eigenvalues or the retained rank changes the prior and requires refitting.
Weighting the components of a fitted score afterwards
(`ResponseGeometry.weights`) leaves the posterior SNP weights unchanged.

A score can be fitted with a candidate prior whose baseline variance, or whose
covariances with the baseline, differ from those of the prior it was made from. The
amplification of the score is then derived from the candidate's covariance. If the
candidate's baseline variance is zero, the decomposition comes from the original
prior, which has a positive baseline, and the baseline weights are zero. A limit on the rank (`spectral_rank`)
cannot separate eigenvalues that are equal and nonzero.
