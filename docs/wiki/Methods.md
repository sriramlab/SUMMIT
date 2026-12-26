# Methods

Usage examples are in the analysis guides. Binary traits use PCGC, described
in [Binary traits](Binary-traits-and-PCGC.md) and
[PCGC methods](PCGC-methods.md). PCGC needs individual-level case–control
data, and SUMMIT does not turn ordinary logistic GWAS summary statistics into
PCGC input. G×E models of two traits are described in
[Cross-trait response covariance](Cross-trait-response-covariance.md), and
pairs of binary and quantitative traits with different context sets in
[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md).

## Notation

Each symbol keeps one meaning on this page. Symbols used in a single section
are defined there.

| Symbol | Meaning |
|---|---|
| i, i' | people |
| j, j' | SNPs |
| k, l | annotations (SNP classes) |
| M | number of SNPs |
| `A_jk`, `M_k` | weight of SNP j in annotation k; mass of annotation k, `M_k = Σ_j A_jk` |
| `n_j`, `N_max` | GWAS sample size of SNP j; the largest `n_j` in the file |
| p, c | rank of the GWAS covariates other than the intercept; the value SUMMIT uses for it |
| `L_jk`, `L_j` | LD score of SNP j with the SNPs of annotation k; total LD score `Σ_k L_jk` |
| `V_j` | share of SNP j's variance left after adjustment for the covariates |
| X, `x_j` | genotype matrix, centered and scaled; its column for SNP j |
| `x̃_j`, ỹ, `N_eff` | SNP j and the phenotype after projection on the GWAS covariates, scaled to sum of squares `N_eff = n - p - 1` |
| y | phenotype |
| P | projection that removes the fixed effects |
| Φ, `φ_i`, Q | context basis, one row per person, whose first column is 1; its row for person i; its number of columns |
| q, r | columns of the context basis, numbered from 0 |
| t, t' | pairs of basis columns (q, r) with q ≤ r |
| `Ω_k`, Ψ | covariance of SNP effects across the basis for annotation k; residual coefficients |
| T, D, O | kernel Gram matrix; its same-person and different-person parts |
| `N_R`, `N_S` | number of people in the reference and in the study |
| b, b' | jackknife blocks of SNPs |
| θ | estimated coefficients |

## h² and rg from summary statistics

For the marginal linear-regression coefficient `β̂_j` of SNP j, with standard
error `se_j`, SUMMIT reconstructs a score statistic.

```text
z*_j = sqrt(N_max - c - 1) * β̂_j
       / sqrt(β̂_j² + (n_j - c - 2) * se_j²).
```

SUMMIT takes c from `--cov-rank`, from a `COV_RANK` or `P_EFF` column (outputs
of `summit sumstats` carry `COV_RANK`), or for rg from the `--pheno-rg-cov`
files, and uses 0 when none is given. With c = p, the reconstruction
reproduces HE regression on the projected genotypes and phenotype exactly for
OLS summary statistics. With c = 0, h² and the genetic covariance are both
multiplied by about `(n - p - 1)/(n - 1)`. The two factors cancel in rg. h² and
rg use the same c for each trait.

Write `N* = N_max - c - 1` and `n*_j = n_j - c - 1`. Under the
linear-regression null, the variance of `z*_j` is `d_j = N*/n*_j`. SUMMIT
subtracts it to form the response `q_j`, and the design `C_jk` scales the LD
scores.

```text
q_j  = z*_j² - d_j
C_jk = N* L_jk / M_k
```

By default (`--weight-mode he`), the HE equations use the annotation columns as
estimating instruments, `Σ_j A_jk (q_j - Σ_l C_jl θ_l) = 0` for every
annotation k. Equivalently, the univariate variance equations receive
`1 + q_j`. Keeping the signal on the scale of `N*` lets traits share the
reference calculations even when their SNP sample sizes differ, and no
average-N approximation is needed.

`--weight-mode ldsc` instead solves

```text
θ = argmin_θ ||W^(1/2) (q - C θ)||²,
```

where W is the diagonal matrix of inverse working variances. The working
variance of SNP j is `d_j + N* h² L_j/M`, with h² the current estimate of the
total heritability. It is updated iteratively, and floors are applied only to
the weights. Dividing each equation by `d_j` gives the same fit as regressing
`(n*_j/N*) z*_j² - 1`, the squared score on the scale of SNP j's own sample
size minus one, on `n*_j L_jk/M_k` with the matching weights.

For two traits, write `d12_j = sqrt(d1_j d2_j)` and ρ for the overlapping
covariance of the two GWAS, the covariance of their z-scores that comes from
people in both studies
([Genetic correlation](Heritability-and-genetic-correlation.md#genetic-correlation)).
The bivariate response is `q12_j = z1*_j z2*_j - ρ d12_j`, with design
`sqrt(N1* N2*) L_jk/M_k`. rg is each genetic covariance divided by the square
root of the product of the two traits' h² estimates. ρ is supplied or
estimated in a separate step. The estimate uses `d12_j` as its intercept
column and is refitted in every jackknife replicate. For two traits of one
`summit sumstats` output, the supplied value is the overlapping covariance
stored with them. All refits keep the same per-SNP sample scales.

This bivariate model assumes that ρ, on the scale of each SNP's own sample
size, is constant across SNPs. Shared genotype missingness with comparable
missing fractions in both traits and their overlap satisfies this assumption
to the usual large-sample approximation. Different contributing cohorts or
trait-specific missingness can violate it. The two N columns alone do not
determine SNP-specific overlap. Studies without shared people use ρ = 0.

The null subtraction follows the OLS partial-correlation identity. It holds
exactly for OLS statistics and only approximately for logistic or
meta-analysis statistics. The usual LD-score signal model and its assumptions
still apply.

Working-variance floors change only the regression weights, and h² and rg are
left unconstrained. For overlapping annotations, each component estimate is
the contribution of one annotation's coefficient. The heritability of the SNPs
in an annotation also includes the coefficients of the annotations that
overlap it.

### SNP-variance weights

LD scores computed with covariates carry a V column by default, and
`summit fit` then uses the weights below
([LD scores](LD-scores.md#covariates-and-snp-variance-weights)). Write `x̃_j`
for SNP j's genotypes after projection on the covariates, rescaled to sum of
squares `N_eff = n - p - 1`, which is unit variance on `N_eff` degrees of
freedom. Partial correlations use `x̃_j`, and the ordinary kernel is therefore
`Σ_j x̃_j x̃_jᵀ / M`, with every projected SNP at full weight. The GRM of the
genotypes before adjustment, projected on the covariates as in GCTA or
RHE-mc, is `P X Xᵀ P / M`. On the scale of the standardized genotypes,
`P x_j = sqrt(V_j) x̃_j`, with

```text
V_j = (1 - R²_j)(n - 1) / (n - p - 1),
```

one minus the adjusted R² of SNP j on the p covariates. For an infinitesimal
model on the unadjusted genotypes, the ordinary fit targets approximately
`h² (1 - Σ_j λ_j R²_j)`, with weights `λ_j` that depend on LD. This target is
below h² when the covariates explain part of the genotype variance, as in
admixed cohorts.

With V, the LD scores weight partner SNPs by `A_j'k V_j'`, and the fit uses
`A_jk V_j` as instruments. This is HE regression with the kernels
`P X_k X_kᵀ P`, where `X_k` holds the genotypes of annotation k's SNPs, each
scaled by the square root of its weight. The solve gives
`θ_k = τ_k A^v_k`, where `A^v_k = Σ_j A_jk V_j` and `τ_k` is the per-SNP effect
variance of the unadjusted genotypes. It also gives the residual `θ_e`. Both
are in units of the variance of the adjusted phenotype. SUMMIT reports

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
covariates and scaled to sum of squares `N_eff = n - p - 1`, and K for the GRM
of the projected genotypes. With a set 𝓡 of related pairs, the model is

```text
E[ỹ ỹᵀ | X] = σ²_g K + σ²_e I + Δ,     Δ_ii' unrestricted for (i,i') in 𝓡, zero elsewhere.
```

Δ holds any covariance between relatives beyond the kernel, for example from
untagged variants, household environment or indirect genetic effects.
Removing the pairs of 𝓡 from the HE quadratic form gives

```text
ỹᵀ K_u ỹ = ỹᵀ K ỹ - Σ_{(i,i') in 𝓡, ordered} K_ii' ỹ_i ỹ_i',
E[ỹᵀ K_u ỹ - ỹᵀ ỹ] = σ²_g {tr(K_u²) - N_eff}.
```

This estimator is unbiased for every Δ. Its h²_g equals the method-of-moments
estimate of the two-kernel model `σ²_g K + σ²_r K_𝓡 + σ²_e I`, where `K_𝓡`
equals K on the related pairs and 0 elsewhere.

The removed term splits over SNPs. The moment `z*_j²` loses

```text
REL_M_j = N_eff⁻¹ Σ_{(i,i') in 𝓡, ordered} x̃_ij x̃_i'j ỹ_i ỹ_i'.
```

With c = p, `z*_j² = (x̃_jᵀ ỹ)² / N_eff` for OLS statistics. The h² response
`1 + q_j - REL_M_j` then gives `(N*/M) Σ_j (z*_j² - REL_M_j) = ỹᵀ K_u ỹ`
exactly. With c = 0, the derivative of `z*_j²` with respect to `(x̃_jᵀ ỹ)²`
differs from `1/N_eff` by a relative amount of order `p/n²`. Because the
correction is per SNP, annotation sums and every jackknife deletion use it
unchanged. `c_rel = mean_j REL_M_j` is the mean related-pair term per SNP, on
the scale of `z*_j²`.

With LD scores from an unrelated sample of the same ancestry composition, the
trace needs no change. SUMMIT's in-sample LD scores satisfy
`N_eff + N_eff² Σ_j L_j / M² = tr(K²)`, and the relatives' pairs are part of
this trace. Their share of each LD score is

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

is therefore subtracted from the bivariate response. The overlapping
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
`V_j` are those of the GWAS sample. Only the jackknife changes. Each deleted
block removes a share of the total proportional to its SNPs' `V_j`, in place
of its own related-pair part. In the simulations described on
[Related individuals](Related-individuals.md), this changed the standard
errors of h² and the genetic covariance by less than 0.1% on average. All
phenotypes' totals come from one genotype pass,

```text
Σ_j V_j A_jk REL_M_j = (2 / N_eff) Σ_{(i,i') in 𝓡, unordered} ỹ_i ỹ_i' Σ_j V_j A_jk x̃_ij x̃_i'j,
```

accumulated for every complete-case sample, the people with no missing value
of the phenotype and the covariates. Each sample keeps its own covariate
basis, mean imputation, projection, `N_eff` and `V` weights, and the values
therefore equal those from the per-SNP column.

`summit sumstats --pairs` forms the same values in the pass of the GWAS, one for
every two traits, and `summit fit` reads them from its output. It sums over the
listed pairs alone, and over all variants of the GWAS.

### Tests with related people

Let `r` be the residuals of a trait after its k covariates Z among n people, P the
projection off the covariates, and S the matrix with the relatedness (twice the
kinship) of the listed pairs and zeros elsewhere. The genotypes `x` of a variant
without an effect are random given the family tree, with the covariance
`s_x² (I + S)`. The trait is held fixed. Then

```text
E[r'x] = 0,     Var(r'x) = s_x² r'(I + S) r.
```

The usual test takes the variance to be `s_x² r'r` and estimates `s_x²` by
`x'Px / (n - k)`, whose expectation is `s_x² tr(P(I + S)) / (n - k)`. Its squared
statistic is therefore too large by

```text
κ = [r'(I + S) r / r'r] · (n - k) / tr(P(I + S)),
```

one number per trait, which takes one sum over the listed pairs. SUMMIT multiplies
the standard errors by `√κ`. Nothing is assumed about why relatives are alike or about the
distribution of the trait. κ is close to `1 + Σ S_ij r_i r_j / Σ r_i²`, the sum over
ordered pairs, and is 1 when relatives are not alike in the trait.

The score tests of 0/1 traits and of rare variants use the saddlepoint approximation.
The cumulant generating function of what one allele adds to the score then allows for
the relatives who carry the same allele ([Rare variants](#rare-variants)). For common variants the
result is again division by κ. The likelihood ratio of a Firth regression is reduced by the
factor that the relatives take from the squared score of the same variant.

### Kinship from the genotypes

`summit relatives find` and `--pairs auto` compare all pairs of people on m
common variants, one from each of 32,768 equal stretches of the genome. Let `x_ij` be the genotype
of person i at variant j less 1, and `e_ij` its expectation given the ancestry of the person, a
linear function of the principal components of ancestry. The kinship is that of
[PC-Relate](https://doi.org/10.1016/j.ajhg.2015.11.022),

```text
φ_ik = Σ_j (x_ij - e_ij)(x_kj - e_kj) / Σ_j √[(1 - e_ij²)(1 - e_kj²)],
```

with sums over the variants. All pairs are first compared with the denominator `√[Σ_j (1 - e_ij²) Σ_j (1 - e_kj²)]`, which takes much less time and agrees
with the other when the expected genotypes of both people are similar. The two people take part in the regression that gives `e`, with
a projection Q. The kinship listed is therefore `(φ_ik + Q_ik / 2) / ((1 - Q_ii)(1 - Q_kk) + Q_ik²)`, with the denominator of φ
divided by `√[(1 - Q_ii / 2)(1 - Q_kk / 2)]`. This matters only in groups of a few people of the same ancestry. The components are those of up to 2,000 people without close
relatives among them. Only components with an eigenvalue above that of genotypes without structure are used, and they
are extended to everyone by the loadings of the variants.

For two unrelated people the standard deviation of φ is `1 / (2 √M_e)`, where
`M_e = (Σ h_j)² / (ℓ Σ h_j²)`, `h_j` is the heterozygosity of variant j and `ℓ` the mean LD score of
the variants among themselves. Two uses follow. The smallest kinship listed is the larger of 0.0442 and the value that
one pair in ten samples of unrelated people would reach by chance. A pair is also left as soon as the variants compared so far put
it three standard deviations below the smallest kinship listed, which most pairs of unrelated people are after the first
2,048 variants. A pair at that limit is lost in this way with a probability of about 0.001 at each of up to four such looks, and one
well above it practically never.

A pair must also have a KING-robust kinship not far below the limit, at least half of
it, or four standard deviations of that estimator below it when this is less. KING-robust uses the genotypes of the two people alone. It
overstates the kinship of people whose parents differ in ancestry, so it does not define the pairs, but it does not take two people
of the same uncommon ancestry for relatives, as φ does when the components do not contain that ancestry.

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
Let U be an orthonormal basis of the fixed-effect design (covariates,
contexts and their products) and `P = I - U Uᵀ`. The features of basis column
q are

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
context pair t. The method-of-moments equations match `yᵀ P K_(k,t) P y` and
the residual moments to their expectations, for the genetic and residual
coefficients jointly. Their genetic block T has the entries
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

SUMMIT estimates these scores with random vectors over the SNPs in two passes
over the reference genotypes. The second pass also computes each person's
kernel diagonal `γ_(k,t)(i)` for every component, and `D = Σ_i γ(i) γ(i)ᵀ` is
the exact same-person part of T. The per-SNP scores do not depend on the
jackknife blocks. As the second pass computes the scores of each SNP, it adds
them, weighted by the SNP's annotations, to the sums `Γ` of its block. Each sum
adds its SNPs in BIM order, so the result does not depend on how the genotypes
are split into tiles or on the number of threads. The reference keeps only
these sums unless the per-SNP scores are requested, so the run never holds the
M × P × C scores. The fit deletes one block at a time, reusing the full
same-person matrix. A deletion removes the block's SNPs as targets, while the
LD scores of the SNPs that remain still count every source SNP. The deleted
Gram therefore divides its rows by the retained annotation masses and its
columns by the full masses, and a replicate is solved as the fit on the SNPs
outside the deleted block ([Fits on some of the SNPs](#fits-on-some-of-the-snps)).
Dividing both sides by the retained masses, as SUMMIT did before 19 December
2026, makes each replicate drift in proportion to the size of the deleted
block. With blocks of equal size the drift is the same in every replicate and
the standard errors change only by the factor (B − 1)/B; with blocks of unequal
size it distorts them. `deletion_normalization="retained"` reproduces fits made
before that change and `"full_source"` fits made on 19 and 20 December 2026;
fits record the choice as `deleted_gram_normalization`.

The largest product of the second pass, of the genotypes with the random
vectors, runs in single precision by default. The genotypes are centered and
scaled in double precision and then rounded, the product runs over blocks of
people, and the blocks are summed in double precision. Every block is checked
against a double-precision checksum of its columns, and a column that fails the
check is computed again in double precision.

When the number of people is small against the effective number of
independent SNPs, much of the random-vector error of a numerator comes from the
terms that pair each person with themselves. For source annotation l, vector b
gives person i the score `z_lb(i) = Σ_j √A_jl x_ij w_jb`, and the numerator of
target component u = (k, t) and source component v = (l, t') contains
`(M_k / r²) Σ_i γ_u(i) μ_t'(i) z_lb(i)²`, where `γ_u(i)` is the person's
kernel diagonal and `μ_t'(i) = φ_q'(i) φ_r'(i)` (doubled when q' ≠ r'). The
mean of `z_lb(i)²` over the vectors is known exactly, the person's
squared-genotype mass `s_l(i) = Σ_j A_jl x_ij²`, and its fluctuation does not
shrink as the different-person signal grows with the number of people. Its
deviation from that mean,

```math
c_b[u,v]=\frac{M_k}{r^2}\sum_i \gamma_u(i)\,\mu_{t'}(i)\,\big(z_{lb}(i)^2-s_l(i)\big),
```

has mean zero for any weights, so any multiple of it can be subtracted without
changing the mean of the numerator. With coefficient 1 the corrected numerator
estimates the different-person terms from the vectors and adds the exact mean
of the same-person terms. That coefficient is the best one only when the
number of people N is small against the effective number of SNPs `M_e` of the
source class: the different-person terms share products of SNP pairs with
`c_b`, so that without LD the best coefficient of the intercept-pair entries is
about `1 + 2N/M_e`, while some G×E entries of a large sample are best corrected
by less than 1 and could end up noisier with coefficient 1 than without the
correction. Each entry therefore takes its own coefficient, the least-squares
slope of the numerator on `c` over the other B − 1 vectors,

```math
\beta_{(-b)}[u,v]=\frac{\sum_{b'\ne b}\big(c_{b'}-\bar c_{(-b)}\big)\big(D_{b'}-\bar D_{(-b)}\big)}{\sum_{b'\ne b}\big(c_{b'}-\bar c_{(-b)}\big)^2},
\qquad D_b\to D_b-\beta_{(-b)}\,c_b .
```

The vectors are independent, so the coefficient of vector b does not depend
on `c_b`, and the correction keeps mean zero exactly. Fitting a coefficient
on B − 1 vectors costs about 1/B of the variance it removes, and the corrected
per-vector numerators still give the probe variance below. Pass 2 adds up
`s_l(i)` from the genotypes it decodes for the kernel diagonals (each
annotation's sum is `(N − 1)` times its mass, which the reference checks), and
the correction is formed after pass 2 from the pass-1 sketches, the diagonals
and the per-vector numerators. Sums over part of the target SNPs (the
jackknife blocks, the strata of the variant layer, the per-SNP rows) take the
share of the mean correction `c̄` that their annotation weights carry: with
`η = (AᵀA)⁺ c̄`, SNP j takes `δ_j = Σ_k A_jk η_k`, which gives a block its
mass share when every SNP has one 0/1 annotation, as for the same-person
matrix. With continuous or overlapping annotations the split follows the
annotation weights rather than the squared-genotype masses, and a block's share
can differ from its mass share by a few percent of the mean correction, itself
a few percent of the numerator; the jackknife sees this as a small error of the
block sums. The control variate is on by default (`same_person_control_variate`)
when the per-vector numerators are kept, except for composable references:
their parts would each be corrected on their own, and a composition would no
longer equal a joint build. The reference records it in its build record,
with a summary of its coefficients; references built before 21 December 2026
do not have it.

In the simulation on six chromosomes described below (65,405 SNPs, 128
vectors), the coefficients of the intercept-pair entries had medians of 1.1 in
references of 2,000 people, 1.5 in references of 20,000 and 1.9 in a study of
32,500, rising with N/M_e as above, and those of all entries had a median of
1.01 to 1.08 (5% to 95%: 0.91 to 2.2). The correction cut the spread of the
per-vector numerators of the intercept-pair entries to 0.43 to 0.55 of its
size; with coefficient 1 it had cut them to 0.49 to 0.55 at 2,000 people but
only to 0.93 to 0.96 at 20,000 and 32,500. In references of 2,000 people the
random-vector SD of h2 fell 2.7 to 3.2 times, from 0.44 to 0.55 SDs of the
in-sample estimate to 0.15 to 0.18, and that of the G×E variance from 0.09 to
0.11 to 0.03; coefficient 1 alone gave most of this (the fitted coefficients
another 1.0 to 1.16 times). In references of 20,000 people h2 fell from 0.05
to 0.02 SD and the G×E variance from 0.010 to 0.004 SD, 2.4 to 2.8 times,
where coefficient 1 had given 1.3 to 1.5 times. The fit of a study of 32,500
people to its own reference keeps the reference's departure (below), which
carries the noise of all its entries. There the random-vector SD of h2 fell
2.8 times, from 0.05 to 0.02 SD, and that of the G×E variance and its ratio to
h2 4.8 to 5.4 times, from 0.08 to 0.11 SD to 0.02, their random-vector share
of the variance from about 1% to under 0.1%. Two builds with different
vectors differed by what the fits' probe terms give (root mean square z 0.8,
about 1 for h2 and the G×E variance).

The random vectors add error that the jackknife over SNP blocks does not see,
because every replicate uses the same vectors. With B vectors, write `D_b` for
the directional numerators of vector b and `D` for their mean. The numerators
without vector b are `D − (D_b − D)/(B − 1)`, and the transported Gram is
affine in them, so the fit solves its normal equations once per deleted
vector, giving `θ_(b)`. The probe variance of each coefficient is the
delete-one jackknife `(B − 1)/B Σ_b (θ_(b) − θ̄)²`. In simulations over
random-vector seeds it overstated the variance across seeds by 4% to 8%. The
error grows with the fourth moment of the standardized exposures, which the
reference records.

## Reference transfer and fitting

SUMMIT computes the Gram matrix T once in a reference of `N_R` people with
genotypes and contexts, and reuses it for a study of `N_S` people, those
measured for a trait. The study provides only trait statistics. It may be a
subset of the reference or a separate group of people with the same ancestry,
and it may have its own covariates. Write D for the same-person part of T, the
terms that pair each person with themselves, and `O = T - D` for the
different-person part. Both depend on the contexts and covariates of the people
included, and SUMMIT forms both for the study's people.

### Covariate projection

Traits and features are residualized on r covariates (the fixed effects, which
include the context basis), `P = I - U Uᵀ` with U an orthonormal basis of the
covariates, and `h_i = |u_i|²` is person i's leverage. For a context pair
t = (q, r), write `μ_t(i) = φ_iq φ_ir` when q = r and `μ_t(i) = 2 φ_iq φ_ir`
otherwise, and `A_t = P diag(μ_t) P`. With genotypes standardized in the group
of people, the projected kernel of two different people i ≠ i' has mean
`A_t[i,i']` for every annotation. Its squared sum over pairs of different
people is the projection term

```math
\Pi[t,t']=\sum_{i\ne i'}A_t[i,i']\,A_{t'}[i,i'].
```

Π does not grow with the number of people. For the intercept pair it is
`r - Σ_i h_i²`, about r, and for G×E pairs it is larger when the context
products have heavy tails (squared or quantile-based contexts). The rest of the
different-person part comes from LD and grows as N². When the genotype
similarity of two people does not depend on their contexts or covariates, its
expectation is the product of LD scalars `ℓ_b` of the SNP blocks and context
exposures Ξ of the people (both defined below). For a study of other people
SUMMIT therefore forms the different-person part from the study's projection
terms and exposures and the reference's LD scalars,

```math
T_S=D_S+\mathbf{1}\otimes\Pi_S+\sum_b \ell_b\otimes\Xi_S,
```

where **1** is the K × K matrix of ones. The reference's Gram enters only
through `ℓ_b`, which uses its intercept-pair entries. Its other
different-person entries would add only the reference's departure from this
form, the realized fluctuation of its pairs of people around their expectation
and, for a reference built with random probes, the probe noise. That departure
tells about the study's own fluctuation only through the pairs of people the
two share. The reference fitted to itself, and a study within the reference
(fitted with `study_rows`), keep it, weighted by the share of pairs,

```math
T_S=D_S+\mathbf{1}\otimes\Pi_S+\sum_b \ell_b\otimes\Xi_S
+s\,\Big(T_R-D_R-\mathbf{1}\otimes\Pi_R-\sum_b \ell_b\otimes\Xi_R\Big),
\qquad s=\frac{\Xi_S[0,0]}{\Xi_R[0,0]},
```

which is the reference's own Gram when the study is the reference. Scaling
`Π_R` with the LD-driven part would overstate it in a study larger than the
reference and understate it in a smaller one, and Π also differs between groups
of people with different covariates. In simulations with explicit kernels
(`tests/test_projection_transport.py`), a reference of 150 people carried to a
study of 500 other people with other covariates missed the study's
different-person part by 0.9 to 2.7 times its size without the projection
terms, by 0.09 to 0.31 times with them and the reference's departure, and by
0.02 to 0.06 times with the factorized form. With random probes the departure
of a reference of a few thousand people is mostly probe noise, whose relative
size grows with the number of SNPs and falls as `N_R^(3/2)`; the factorized
form keeps only the noise of the intercept-pair entries, the smallest. That
noise changes mainly the overall scale of the LD part, so it moves h2 and the
G×E variance together and leaves their ratio, amplification and heterogeneity
almost unchanged. When the covariates or exposures depend on the genotypes,
for example through genotype principal components among the covariates, part
of the departure can be shared by samples of the same population and design
(the simulation below did not detect such a part). A reference whose probe
noise is small can then be fitted with
`different_person_transport="projection_corrected"`, which carries that part
at the cost of the reference's own fluctuation and probe noise. In a simulation
on six chromosomes (65,405 SNPs), references of 20,000 people built without
the control variate departed from the factorized form by 1.5% and the two
transports gave estimates within 0.11 SD of each other, whereas references of
2,000 people departed by 46% and only the factorized form worked. With the
control variate the departures were 0.9% and 20% to 24%. With seven times as
many SNPs, as in a genome-wide array analysis, a reference of 20,000 people
without the control variate departs by about 10%, and the corrected form then
needs on the order of 100,000 people. The probe term of the SEs
carries this noise, so SEs that grow under `projection_corrected` mean that the
factorized form is the better choice.

Each group of people contributes three projection moments, Π, the projected
same-person moments `E[t,t'] = Σ_i A_t[i,i] A_t'[i,i]`, and the
leverage-weighted second moments `Φ2ᴾ = Σ_i (1 - h_i) φ_i φ_iᵀ`. With
`S_t = Uᵀ diag(μ_t) U`,

```math
A_t[i,i]=\mu_t(i)(1-2h_i)+u_i^{\mathsf T}S_t u_i,\qquad
\operatorname{tr}(A_tA_{t'})=\sum_i\mu_t(i)\mu_{t'}(i)(1-2h_i)+\operatorname{tr}(S_tS_{t'}),
```

and Π is the trace minus E. This costs `4 N r² P` operations. The reference
build computes the moments from its basis and covariates, and the trait pass
from the trait's people and covariates. They are sums over people and pairs of
people.

The transfer treats the covariates as unrelated to the genotypes. Genotype
principal components computed in the same people are not. Each removes a
direction of large genotype similarity and lowers the study's Gram by more than
the formula allows. If the components' eigenvalues sit at the noise edge of
the genotype similarity matrix, the error in the LD part is about 1.4% with 20
components in a study of 20,000 people and 0.5% in 50,000 (for 60,000
effectively independent SNPs). In a simulation with 500 people and three
in-sample components, the formula overstated the study's Gram by 12%. A study
small enough for this to matter can build a reference from its own people,
which is exact.

### Same-person part

Person i's kernel diagonal `γ_(k,t)(i)` has mean `A_t[i,i]` over genotypes.
Write `γ_(k,t)(i) = A_t[i,i] χ_k(i)`, where `χ_k(i)`, with mean 1, is the
person's relative squared-genotype mass for annotation k. For each group of people,
write `Φ4[t,t'] = Σ_i μ_t(i) μ_t'(i)` for the context fourth moments and
`Φ2 = Σ_i φ_i φ_iᵀ` for the second moments. Fits use the first available of
four terms.

1. **Exact own rows.** With each person's stored diagonals γ (composable
   references) and the study's people given as indices `I_S` into the
   reference's people, `D_S = γ[:, I_S] γ[:, I_S]ᵀ`.
2. **Projection-moment difference.** With the projected same-person moments of
   both groups,

   ```math
   D_S\approx\nu D_R+\eta\otimes(E_S-\nu E_R),\qquad \nu=E_S[0,0]/E_R[0,0],
   ```

   where `η[k,l] = D_R[(k,0),(l,0)] / E_R[0,0]` uses the intercept pair (0, 0).
   Components are ordered by annotation and then by context pair, and the
   annotation factor η therefore comes first in the Kronecker product. The form
   is exact when the study is the reference and corrects differences in context
   composition and covariates otherwise. It neglects the weak dependence of χ
   on the contexts.
3. **Fourth-moment difference.** For references and trait summaries written
   before the projection moments were recorded (20 December 2026), the same
   form with Φ4 in place of E and `ν = N_S/N_R`. Because the first basis column
   is 1, `Φ4_R[0,0] = N_R`. It ignores the shrinkage of the diagonals by about
   `1 - 2h_i`.
4. **Sample-size scaling** `D_S = ν D_R`, used only when none of the inputs is
   available.

The exact term uses diagonals computed with the reference's projection. When
the covariates are few relative to N, these differ little from the study's.

### Different-person part

The LD-driven part of a study of other people is `Σ_b ℓ_b ⊗ Ξ_S`, the
factorized model (cross-trait mode `factorized`). With the reference's
departure kept, it is written as `s (O_R - 1⊗Π_R) + Δ_O`, the scaled reference
part plus a correction for the study's context composition (cross-trait mode
`factorized_plus_residual`),

```math
\Delta_O=\sum_b \ell_b\otimes(\Xi_S-s\,\Xi_R).
```

- `Ξ[t,t']` is the expected weight of the LD-driven kernel entries of distinct
  people after residualizing, summed with the context products that multiply
  them. It assumes that the genotype similarity of two people does not depend on
  their contexts or covariates. Summing over the orientations (q, r) of pair t
  and (q', r') of pair t',

  ```math
  \Xi[t,t']=\sum_{(q,r),(q',r')}\Phi_2^{P}[q,q']\,\Phi_2^{P}[r,r']+F-2E,
  ```

  where, for the products `u = φ_q φ_q'` and `v = φ_r φ_r'`, `F = tr(A_u A_v)`
  and `E = Σ_i A_u[i,i] A_v[i,i]` are the projection moments `Π + E` and `E`
  above without their kernel factors. The first term is the leading one.
  Residualizing scales the LD-driven fluctuation of the kernel entry of people
  i and i' by about `(1 - h_i)(1 - h_i')`, which is where `Φ2ᴾ` comes from, and
  F and E, of relative order 1/N, complete the expectation. For the intercept
  pair `Ξ[0,0] = r_P² + r_P - 2 Σ_i (1 - h_i)²`, with `r_P` the residual rank,
  which is N(N - 1) without covariates.
- `ℓ_b`, a K × K matrix, is block b's intercept-pair LD scalar. With
  `Γ^(b)`, the sum of Γ over block b's target SNPs, and the same-person matrix
  in raw units `D_raw[k,l] = D[(k,0),(l,0)] M_k M_l`,

  ```math
  \ell_b[k,l]=\frac{r_P^2\,\Gamma^{(b)}_{(k,0),(l,0)}-\pi_b[k]\,\big(D_{\mathrm{raw}}[k,l]+\Pi_R[0,0]\,M_kM_l\big)}
  {\Xi_R[0,0]\,m_k m_l},\qquad \pi_b[k]=\frac{M^{(b)}_k}{\sum_{b'} M^{(b')}_k}.
  ```

  `M^(b)_k` is the mass of annotation k in block b. The same-person matrix and
  the projection share are apportioned to blocks by each row annotation's share
  of the block. For chromosome references, the sum over blocks, the same-person
  matrix and the projection share are per chromosome. `m_k` is the mass of
  annotation k among the SNPs used, `M_k` in the full fit. In a jackknife
  deletion the row annotation k uses its retained mass and the column
  annotation l its full mass.

The correction is exactly zero when the study is the reference
(`Ξ_S = Ξ_R`, s = 1), and the transported Gram is then the reference's. A basis
with only the constant column gives `Ξ_S = s Ξ_R` and therefore no correction.
References and trait summaries without projection moments use Φ2 and Φ4 in Ξ,
`N_R(N_R - 1)` in place of `Ξ_R[0,0]`, no Π terms and
`s = N_S(N_S - 1)/(N_R(N_R - 1))`.

### Which terms a fit uses, and the jackknife

Each part uses its corrected form whenever its inputs are present. Otherwise
the fit keeps an older term. With the projection moments of both groups of
people, the different-person part is factorized for a study of other people
and keeps the reference's departure for the reference itself (equal sizes and
projection moments that agree to 1e-9 of their largest entry, so a trait
summary computed in another run still counts) and for a study given by
`study_rows`. The fit
warns (`SamePersonTransportWarning`, `DifferentPersonTransportWarning`) when it
uses the sample-size-scaled terms with `N_S ≠ N_R`, or the composition
correction without the projection terms for a study that is not the reference,
unless the caller requested that term. Fits record the choices as
`same_person_transport` (`own_rows_exact`, `projection_moment_difference`,
`fourth_moment_difference` or the sample-size scaling `scaled_legacy`) and
`different_person_transport` (`factorized`, `projection_corrected`,
`composition_corrected` or `scaled_legacy`).

Jackknife deletions reuse the full study same-person term, as they reuse the
full reference `D_R`. The projection terms do not depend on the SNPs and are
the same in every deletion. For the different-person correction each deletion
drops the deleted blocks' `ℓ_b`, divides the retained numerators by `m_k M_l`,
with `m_k` the retained and `M_l` the full mass, and keeps rows and columns
apart as the deleted Gram does, adding the antisymmetric part of the full sum
of `ℓ_b` (symmetrized instead with `deletion_normalization="full_source"`).
The deletion normalization kept to reproduce fits made before 19 December 2026
(`deletion_normalization="retained"`) also keeps their transport.

All inputs are sums over people (D, Φ2, Φ4, the projection moments and the
block numerators), and a reference written in summary mode carries them
([Multiple environments](Multiple-environments.md#reusing-annotation-columns)).
The older scale factors s and ν use numbers of people in place of the residual
ranks, and the projection moments account for the leverages. Genetic–residual
and residual-only moments are computed in the study. Traits are projected and
normalized in the same way as the features, and the small normal equations
estimate genetic and residual coefficients jointly.

### Fits on some of the SNPs

A fit on the kept target SNPs uses the moments `yᵀ K_c^kept y`, whose kernels
average over the kept SNPs of component c, while effects may sit on every
reference SNP. Their expectation is `Σ_c' θ_c' tr(K_c^kept K_c')`, so the
genetic block of the normal matrix has the kept SNPs on its rows and every SNP
on its columns:

```math
T^{\mathrm{kept}}_{(k,t),(l,t')}=r_P^2\left(\frac{\Gamma^{\mathrm{kept}}_{(k,t),(l,t')}}{m_k M_l}
+\frac{1}{2}\left(\frac{\Gamma_{(l,t'),(k,t)}}{M_l M_k}-\frac{\Gamma_{(k,t),(l,t')}}{M_k M_l}\right)\right).
```

`Γ^kept` sums the kept SNPs' scores, `m_k` is the kept mass and `M_l` the full
one. The population value of the full Γ is symmetric, so its antisymmetric
part is random-vector noise. Adding it gives the rows the noise of the
symmetrized full Gram, and keeping every SNP returns that Gram. Averaging the
two orientations instead is right only when the kept SNPs have the LD of the
others; when the left-out SNPs differ systematically, for example the rare
ones, it shifts the estimates. The fit solves this system directly. In the
genetic–residual block the genetic rows keep the kept SNPs' traces, and the
residual rows take the traces of the full kernels where they are available,
because the residual moments do not involve the target SNPs. The LD scalars of
the different-person part follow the same rule, and the standard-error terms
use the inverse of this matrix.

A delete-block jackknife replicate is the fit on the SNPs outside the deleted
block, so SUMMIT solves it in the same way, with the block's rows removed and
the residual rows of the full system. The full fit uses the symmetric Γ and
does not depend on the orientation. Averaging the two orientations of a
replicate, as fits on 19 and 20 December 2026 did
(`deletion_normalization="full_source"`), offsets each replicate by an amount
that follows the deleted block's share of each annotation's mass. The offsets
vary over blocks and add to the jackknife variance of class-specific
coefficients, about in proportion to their squared z-scores divided by the
number of blocks. They are zero for a single annotation. In simulations with
explicit kernels and 14 to 28 blocks, the averaged replicates overstated the
variance by about 1% for disjoint classes and by 18% to 41% for a base class
with an overlapping, clustered annotation, and the rows-by-columns replicates
removed the excess (`tests/test_deletion_normalization.py` checks that they
return the generating coefficients exactly). The replicates enter the
jackknife with equal weights when the blocks are balanced (sizes within one
SNP) and otherwise with the size-weighted delete-one formula of
`summit.core.jackknife`, each block weighted by the target SNPs it holds in the
fit, as for a fit on some of the target SNPs. `fit.manifest["jackknife_weighting"]`
records which.

The kept SNPs' block sums come from the variant layer. Write `X_j` for SNP j's
P × C directional scores. For each SNP the layer stores its different-person
intercept LD scores `ℓ_jl` (the entry of target pair (0, 0) and source pair
(0, 0) of annotation l, less the share of D and Π), and for each chromosome,
annotation k and minor-allele-frequency stratum s the ratio matrices
`Ξ_s[l] = (Σ_{j∈s} A_jk X_j^diff[:, l]) / (Σ_{j∈s} A_jk ℓ_jl)`, from the
stratum sums the second pass forms. The layer's row of SNP j is
`F_j = A_jk (ℓ_j ⊗ Ξ_s + D_k)`, with `D_k` the share per unit of annotation
weight of the same-person part D and, for references with projection moments,
of the projection term `1⊗Π`; summed over a stratum, F_j gives the stratum's
total. Where
a stratum's LD scores nearly cancel (`|Σ A ℓ| < 0.5 Σ A |ℓ|`, as between SNP
classes in little LD with each other), the ratio would amplify noise, and the
stratum's total, less the SNPs' own intercept entries, is apportioned by
annotation weight instead.

The layer's rows serve as a control variate around each block's own mean row.
For annotation k of block b with block sum `S_b`, dropped weight d and current
weight m,

```math
S_b^{\mathrm{kept}}=S_b-\sum_{j\ \mathrm{dropped}}F_j-\frac{d}{m}\Bigl(S_b-\sum_{j\in b}F_j\Bigr).
```

A block that loses all its SNPs of a class loses exactly its rows, and the
error is the dropped SNPs' residuals `X_j − F_j` less their block mean, so it
is never larger than that of the layer alone when the residuals are
independent. Successive restrictions compose exactly. In simulations on
synthetic genotypes with realistic LD, the kept block sums were several times
closer to the exact ones than those from apportioning each block by the
weight it keeps, which needs no layer and ignores which SNPs were left out.

### Between-block signal covariance

The delete-one-block jackknife treats the genetic moments of different SNP
blocks as independent, which does not hold for a quantitative trait. Write
`g_i^(b)` for the part of person i's genetic value from the SNPs of block b.
The phenotype contains the genetic values of every block. The moment
`yᵀ K_t^(b) y` of block b, with `K_t^(b)` the kernel of pair t built from
block b's SNPs, therefore contains products of `g_i^(b)` with the genetic
values of every other block. The product for a pair of blocks appears in the
moments of both blocks, and deleting block b removes only the copy in block
b's own kernel. Summed over blocks, these products form the covariance across
people between each context and the squared genetic value,
`Σ_i φ_iq g_i²`. This has the form of a covariance between additive and
context-specific effects, and the jackknife therefore understates the variance
of these covariances and of the amplification
([Amplification and residual response](#amplification-and-residual-response)).
G×E variances are barely affected, because centered contexts are
uncorrelated with a block's own genetic values. The additive variance is
affected: with one annotation the term adds about `4 ω_00² / N_S` to its
variance, which was 6–8% of that variance in simulations with N_S = 6,000.

For the genetic moments with the residual coefficients profiled out, the
between-block covariance is, to leading order,

```text
Σ_bb[(k,t),(l,t')] = 4 Σ_{k',l'} Π[k,k',l,l'] Σ_i w_t^(k')(i) w_t'^(l')(i)
Π[k,k',l,l']       = Σ_{b ≠ b'} ℓ̃_b[k,k'] ℓ̃_b'[l,l']
w_t^(k)(i)         = φ_iq ζ_r^(k)(i) + φ_ir ζ_q^(k)(i)    for t = (q,r), q ≠ r
w_t^(k)(i)         = φ_iq ζ_q^(k)(i)                       for t = (q,q)
ζ^(k)(i)           = φ_iᵀ Ω_k Σ_φ,    Σ_φ = Σ_i φ_i φ_iᵀ / N_S
```

`ℓ̃_b[k,l] = (N_S - 1) ℓ_b[k,l] / (M_k M_l)` is block b's different-person
additive (intercept-pair) trace between annotations k and l, divided by the
study size. The `ℓ_b` are the per-block LD scalars of the transfer, which
already exclude each person paired with themselves. The sum over people
`Σ_i w w` contracts the study's context fourth moments with `Ω_k Σ_φ`. The
corrected covariance of the coefficients θ̂ is

```text
Var(θ̂) = Σ_jk + n_B/(n_B - 1) T_full⁻¹ [Σ_bb 0; 0 0] T_full⁻¹,
```

where `Σ_jk` is the jackknife covariance, `n_B` the number of blocks and
`T_full` the normal matrix of the genetic and residual coefficients. Its
genetic block is `n_B/(n_B - 1) S_g⁻¹ Σ_bb S_g⁻¹`, where
`S_g = T_gg - T_gr T_rr⁻¹ T_rg` is the genetic block of the normal matrix with
the residual coefficients profiled out. Consider one annotation, centered
contexts and `Ω = diag(ω_00, 0, ...)`, and write `Σ_c` for the covariance
matrix of the contexts. The added variance of the amplification
`ω_0k/ω_00` then reduces to `(1 - Σ_b f_b²) [Σ_c⁻¹]_kk / N_S`, with `f_b` the
blocks' shares of the additive trace. This added variance depends on neither
M, LD nor heritability. Because the jackknife's own variance shrinks as
heritability rises, the shortfall grows with h².

Derived quantities use the delta method. The variance of a derived quantity
is its jackknife variance over the deletion replicates plus `∇ᵀ Σ_add ∇`,
where ∇ is its gradient with respect to θ and `Σ_add` the added covariance.
When several nested models are fitted to one trait, `Σ_bb` is evaluated once
at the estimate of the most general model and shared by all of them. A paired
difference between models 1 and 2 subtracts twice their cross term
`n_B/(n_B - 1) T_full,1⁻¹ [Σ_bb 0; 0 0] T_full,2⁻¹`.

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
root-mean-square standard error was 1.00 with the added term. The one-context
model (`summit fit gxe`) adds the term too, with
`Ω_a = diag(σ²_G:a, σ²_GxE:a / m₂)` because its G×E kernel is `D_e K D_e / m₂`
(`m₂ = Σ e² / N`), from the per-block LD scalars its reference prepares and the
power sums of the context (`--crossblock-se`, default `auto`). h², rg and
cross-trait fits use the block jackknife alone. `summit fit relatives --long-range-se` adds a related term for h²
([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)),
and binary G×E PCGC adds one when `--binary-crossblock-blocks` is given at
preparation ([Generalized G×E PCGC](Generalized-GxE-PCGC.md)).

### Person-level variance

Write a moment of the fit as `b_k = y' M_k y`, with y the projected and
normalized phenotype, and split it into its same-person and different-person
parts, `b_k = Σ_i m_k(i) y_i² + Σ_{i≠j} M_k(i,j) y_i y_j`. The residual moments,
including N×E, have only the first part. The covariance of two moments then has
a same-person part, a cross term between the same-person part of one and the
different-person part of the other, and a part from pairs of people. The SNP-block
jackknife estimates the last, because deleting SNPs changes it, and the
between-block term adds the products across blocks. The first two depend on
the people, not the SNPs, and the jackknife holds them fixed, so they are
missing. For N×E they are most of the variance, and a jackknife standard error
is about 0.6 of the true one.

The person-level term estimates them with a sandwich. Let f collect the
residual basis and a constant, let ε be the residual of y² regressed on f, and
let `A_c y` be the phenotype smoothed by the kernel of genetic component c,
which the trait pass forms by projecting its per-SNP scores back onto the
people. The trait pass stores `S_ff = Σ_i f_i f_iᵀ ε_i²`, `Y_fc = Σ_i f_i ε_i y_i
(A_c y)_i` and `W_fh = Σ_i f_i ε_i d_h(i) y_i²`, where d_h is residual basis
column h. The fit projects the kernel diagonals onto the residual basis,
`γ = A_hh⁻¹ A_hc` from blocks of its normal matrix A, forms `X = 2Y − 2Wγ`, and
maps these sums to the moments with `L = [γᵀ; I; e]`:
`S = L S_ff Lᵀ + L X Eᵀ + E Xᵀ Lᵀ`. With `J = [A⁻¹, −θ/r]`, where the last column
accounts for the normalization `yᵀy = r`, the term is `J S Jᵀ`. The cross term
is negative for h² and the intercept-by-exposure residual terms, so their
standard errors can fall when the term is added. The one-context model forms
`Y_fc` from the per-SNP scores of two weighted copies of the phenotype, `εy` and
`E²εy`, instead.

In simulations with up to ten basis columns, heavy-tailed noise and noise that
depends on a variable outside the model, the ratio of the root-mean-square
standard error to the empirical standard deviation of the N×E coefficients rose
from 0.40–0.90 to 0.74–1.02, and that of the residual variance to 0.87–1.02. The
G×E rows were unchanged.

To first order a coefficient is the quadratic form `yᵀ C y`, with
`C = Σ_k J_k M_k − (θ/r) I` and J its row of `A⁻¹`. Split C and the phenotype
covariance V into their diagonal parts (`c_i`, `v_i`) and off-diagonal parts
(`C_o`, `V_o`; `V_o` holds the genetic covariances between people). The
variance then has six parts: the same-person part `2 Σ_i c_i² v_i²`, the
own-person cross part `8 Σ_i c_i v_i (C_o V_o)_ii`, the variance of the
off-diagonal products within a SNP block and between SNP blocks, and two parts
in which the diagonal of C meets the genetic covariance of different people,
`2 Σ_{i≠l} c_i c_l V_il²` and `4 Σ_i c_i (V_o C_o V_o)_ii`. The person-level
term estimates the first two, the jackknife the third, and the between-block
term the signal part of the fourth; the rest of the fourth comes from LD across
block boundaries and vanishes for long blocks. No part is counted twice: in
simulations the mean of each term matched its exact part to about 1%. The last
two parts make up the [normalization term](#normalization-term).

### Normalization term

The two parts that no other term estimates, `2 Σ_{i≠l} c_i c_l V_il²` and
`4 Σ_i c_i (V_o C_o V_o)_ii`, come from LD between the squared phenotypes of
different people, of pairs of people in the first and of triples in the
second. For the genetic rows the weights `c_i` average to `−θ/r`, so these
parts are the variance of normalizing by the realized `yᵀy`. People who share
genetic similarity raise `yᵀy` together with the genetic moments, which damps
the estimate, while the jackknife holds `yᵀy` fixed. The term is negative,
grows with h² and with `N / M_e` (`M_e = N² / tr(K_o²)`), and is largest for
h², the residual variance and the intercept-by-exposure residual terms.

The fit computes it in the space of the moments. Let m run over the genetic
components, the residual columns and `yᵀy`, and let
`B_m = Σ_i K_m(i,i) φ_i φ_iᵀ` (Q × Q), with `K_m` the projected kernel of
moment m and `φ_i` the context basis of person i. Every residual column is a
product of two context columns, `κ_qr φ_q φ_r` (κ is 1 on the diagonal and 2
off it), so `B_m[q,r] = A[m, h(q,r)] / κ_qr` is read from column h(q,r) of
the normal matrix A. For `yᵀy` the residual traces give
`Φ2ᴾ = Σ_i P_ii φ_i φ_iᵀ`, the context second moments weighted by the diagonal
of the covariate projection P. When the rank-reduced residual basis drops a
product (`φ_1²` of a binary exposure equals `φ_1`), the context fourth moments
express it through the columns that remain. Write `Ω_a` for the genetic
covariance of annotation a, `ℓ_ab` for the mean of `K_a(i,l) K_b(i,l)` over
pairs of different people, and `λ3_abc` for the mean of
`K_a(i,l) K_b(l,m) K_c(m,i)` over triples of different people. The moments
then have the covariance

```math
\Delta_{mm'} = 2\sum_{ab}\ell_{ab}\,\mathrm{tr}(\Omega_a B_m \Omega_b B_{m'})
        + T_{mm'} + T_{m'm},\qquad
T_{mm'} = 2\sum_{ac}\lambda_{3,a\,k(m')\,c}\,
          \big\langle E_{t(m')},\ \Phi_2^P\,\Omega_c B_m \Omega_a\,\Phi_2^P\big\rangle,
```

where T is zero unless m' is a genetic component, of annotation k(m') and
context pair t(m'), and `E_t` is the unit matrix of pair t. The covariance of
the coefficients is `J Δ Jᵀ` with `J = [A⁻¹, −θ/r]`, as for the person-level
term. `Φ2ᴾ` sits between the three people because their genetic covariance
reaches the third person through the projection on both sides. The study
supplies A, θ, the residual traces and the fourth moments, and the reference
supplies ℓ, from the LD scalars that the fit already uses for the
different-person intercept, and λ3.

λ3 is a property of the LD in the population, like an LD score. The counts of
pairs and triples of people are exact factors of the sums it comes from, so it
does not depend on the sample size, and one reference serves studies of any
size from the same population, including traits measured on different numbers
of people. The reference estimates it in the first pass over the genotypes.
For each chromosome h it keeps the random-vector sketches `V^h = X^h A^{1/2} W`
of that chromosome apart, forms their Gram over pairs of distinct vectors
(entries of the same vector are set to zero in every pair of annotations,
which removes the bias of the squared vector entries), and stores unbiased
estimates of `tr(K^h_a K^h_b K^h_c)` and `tr(K^h_a K^h_b)` with the exact
`tr(K^h_a)`. The terms in which a person repeats are removed with every
diagonal entry replaced by the chromosome mean, which leaves a relative error
of about 6/N. Triples of SNPs on different chromosomes have no LD, so leaving
them out removes only their noise. Splitting chromosomes in halves or quarters
would also lose real three-person terms, 3% and 9% of them in simulations.
With 128 random vectors and 32 chromosomes the relative standard deviation of
λ3 was 2.4%. An estimate from the Gram of the genome-wide sketches costs no more
and keeps LD between chromosomes, but in the same simulations its relative
standard deviation was 7.6% to 8.7%, three to five times larger, because the
terms between chromosomes, mostly ones in which a person repeats, add their
noise and no signal.

The noise of λ3 depends on the number of random vectors B and on the LD, not
on N or M. To first order its relative variance is `18 / (B N_eff)`, with
`N_eff = (Σ_h tr C_h³)² / Σ_h tr C_h⁶` the effective number of LD blocks
behind the cubic traces (`C_h = X^hᵀ X^h`), so long-range LD raises it; the
parts of higher order fall as `1/B²` and `1/B³`. The reference therefore also
stores, for each random vector, the three-person sums recomputed without it.
A vector enters the cubic trace only through one diagonal entry of each of the
three rotations of the matrix product, and the squared sums only through one
row and column of the Gram, so all B deletions cost two extra B × B products
per triple of annotations. The term is linear in λ3, so the fit passes these
delete-one-vector values of λ3 through it, takes the jackknife spread of each
coefficient's variance, and warns when the noise moves a standard error by
more than 1%. λ3 is a U-statistic of order three in the vectors, and the
delete-one jackknife counts its parts of order two and three two and three
times, so this check errs on the high side. In simulations the jackknife
standard error was within 2% to 11% of the spread over independent vectors
when a few LD blocks dominated the cubic traces, where the noise is largest,
and 20% to 45% above it when many blocks shared them.

A fit on some of the target SNPs ([Fits on some of the
SNPs](#fits-on-some-of-the-snps)) needs the kernel of the kept SNPs in the
middle of λ3, the kernel of the moment, and the full kernels outside, those
of the phenotypic covariance. The three-person sum is linear in its middle
kernel, so whole chromosomes are kept or dropped exactly. A chromosome that
loses some SNPs keeps the share of its annotation weight that they carry, and
the middle mass is the kept mass. The restricted reference records each
chromosome's annotation weight over all SNPs for this, since it keeps the
weights of the kept SNPs only. This takes the kept SNPs of a chromosome as
representative of it. The random-vector noise of λ3 then comes mostly from
the kept chromosomes, so the fit scales the relative standard error of λ3 of
all SNPs by `√(Σ_h s_h² |T_h| Σ_h |T_h|) / Σ_h s_h |T_h|`, for the kept share
`s_h` and three-person sum `T_h` of chromosome h. The factor is 1 when every
chromosome keeps the same share and `√(1/f)` when a fraction f of the sums is
kept in whole chromosomes. In simulations where the dropped SNPs followed MAF or
LD score, the error of the term was at most 2.3% of the variance of a
coefficient, and 4.5% when all the dropped SNPs lay in wide blocks of weak LD.
The kept SNPs are not representative when their LD differs from that of all
SNPs. The fit compares `ℓ` with the kept SNPs on one side against `ℓ` of all
SNPs, entry by entry for the entries that carry the LD, and warns when they
differ by more than 5%, because λ3 of the kept SNPs can then be off by about
three times as much (ratios of `ℓ` from 0.94 to 1.09 went with ratios of λ3
from 0.81 to 1.23 in simulations).

The jackknife is the only noisy part of the total. The effective degrees of
freedom of each standard error are `(B_eff − 1) min(1, v_total/v_jk)²`, at
least 1, with
`B_eff = 1 / Σ_b w_b²` the effective number of blocks of the size-weighted
jackknife. A nearly fixed negative term leaves the noise of the jackknife on a
smaller total. Positive added terms have noise of their own that is not
estimated, so they do not raise the degrees of freedom. Each estimate is the
sum of a statistic over pairs of people, whose variance `v_off` the jackknife
and the between-block term estimate, and a weighted sum of squared
phenotypes, whose variance `v_diag` is the same-person part plus the
pairs part of the normalization term. Its variance cannot be below
`(√v_off − √v_diag)²`, and the fit raises a reported variance to that bound
when the estimated terms fall below it. The increase is added to the
normalization term, so the covariance of the coefficients, and a model file
made from the fit, give the same standard errors. The random-vector variance is
independent of both parts and is added after the bound. A raised variance is
the smallest consistent with the two parts, so the fit lists the coefficients
it raised. Without the person-level aggregates there is no bound, and a
variance that the added terms make negative leaves the standard error blank,
with a warning, rather than zero. In simulations the bound applied in up to 1.4% of replicates with
Gaussian contexts and 3.2% with skewed ones.

The covariate projection also makes squared phenotypes of different people
correlated by itself, through the off-diagonal entries of `P D P` for the
per-person variance D. This part has no LD in it and falls on the N×E
coefficients, where no estimated term sees it. Its share of the variance of
the N×E moment of residual column h is about
`ρ_h = 1 − Σ_i d_h(i)² (1 − H_i)² / tr(P D_h P D_h)`, the leverage `H_i` of the
covariates averaged with weights `d_h(i)²`. It is close to `R / N` for R
covariates, about 10⁻⁴ in a biobank, and grows when people with high leverage
carry the column, as with context products among the covariates of a small
sample. The trait pass stores `Σ_i d_h(i) d_h'(i) (1 − H_i)²` with the residual
Gram for this. Above 0.01 the fit warns that the N×E standard errors are too
small, their variances by up to `2 max_h ρ_h`, and above 0.05 it marks them as
unreliable in `manifest["uncertainty"]["projection_guard"]` (the person-level
term is also too small there).

The term is an optional refinement. `normalization_term="off"` (the default)
leaves it out, which keeps the standard errors of h², the residual variance
and the intercept-by-exposure residual terms somewhat conservative at biobank
scale. It needs the reference's third moments, which a reference forms only
when it is built with `third_moments=True`. Because they are summed within
chromosomes, they leave out LD between chromosomes, which admixed samples
have, so the term is meant for samples of one ancestry. `"auto"` adds the term
when the reference has third moments and otherwise warns and leaves it out,
and `"on"` requires it. The fit records it in `manifest["uncertainty"]["normalization"]` and
returns it as `raw_normalization_covariance`, and the effective degrees of
freedom as `raw_degrees_of_freedom`.

With dense genotypes the plug-in matched the exact LD part of the variance to
within 1% to 3% of the exact variance for the intercept rows, with a relative
error of 4% to 7% over all coefficients and their covariances. In simulations
with 6,000 people and 2,000 SNPs (`N / M_e ≈ 6.7`, h² = 0.25), the term was
−17% of the variance of h² and −16% of that of the residual variance. The
ratio of the root-mean-square standard error to the empirical standard
deviation fell from 1.07 to 0.99 for h² and from 1.06 to 0.98 for the
residual variance, and the G×E rows were unchanged. With the degrees of
freedom above, the coverage of nominal 95% t intervals was 93% to 95%.

The term is derived for Gaussian SNP effects. The jackknife measures the
spread of the realized effects whatever their distribution, and with sparse
or heavy-tailed effects the normalization removes a further part of the
jackknife variance that the term does not contain. The standard errors then
stay too large. In simulations where a fraction π of SNPs had effects, the
reported variance over the empirical variance was 0.97 to 1.03 for π = 1,
1.10 to 1.27 for π = 0.2 (excess kurtosis 12), and 1.20 to 1.90 for π = 0.05
(excess kurtosis 57).

### Listed pairs of related people

Relatives share more than the variants analysed, and a shared environment can act through
a context that they share. With `--pairs` (or `pairs=` in the several-context
workflow), the listed pairs are left out of the moments. For the kernels `K_t` of the
genetic components, and `P D_h P` of the residual functions, where `D_h` is the
diagonal matrix of residual function h,

```text
y'K_t y      becomes   y'K_t y - Σ K_t(a, b) y_a y_b,
tr(K_t K_u)  becomes   tr(K_t K_u) - Σ K_t(a, b) K_u(a, b),
```

with sums over the listed pairs in both orders. This holds for every two kernels, the residual ones included, because the
projection P makes `P D_h P` slightly different from zero between two people. Nothing is assumed about the
products `y_a y_b` that are left out. `K_t(a, b)` comes from the genotypes in the pass over them. It is averaged over all
variants and serves every annotation, because relatives share the same part of the genome in all of them.

The [person-level](#person-level-variance) sums take each
person's contributions to be independent of those of others. With pairs, each sum also has the products of the contributions of the two
people of a pair, as in a sandwich estimator with families as clusters. Such an estimator is a little too small with few
families. In simulations of sib pairs who shared a context and the response to it, the standard error of the N×E variance of that context was 10% too small
with 1,000 pairs and 4% with 4,000. The sums over people in the [between-block](#between-block-signal-covariance) term gain the products over
pairs weighted by the squared relatedness, the correlation of the squared genetic values of two relatives.

A trait measured in the reference's own people brings all of this in its own pass. When the
trait was measured in other people, or in some of them, the products `tr(K_t K_u)` of the fit
come from the reference, and the related pairs among the reference's people have to leave it.
`summit ldscore gxe --pairs` and `run_reference(pairs=...)` record their part in one more pass over the genotypes.

### Random-vector variance

The reference estimates its Gram with B random vectors, and every jackknife
replicate uses the same vectors. The fit estimates the variance they add from
the numerators of each vector, saved with the reference, by the delete-one-vector
jackknife of [Generalized per-SNP reference LD
scores](#generalized-per-snp-reference-ld-scores), and adds that covariance to
the others. Part of this variance also reaches the SNP-block jackknife, and
adding it in full counts that part twice. In simulations this raised the
variance by at most 2.5% with 64 vectors and 0.9% with 128, which errs on the
safe side.

### Classic one-environment transfer

The one-context model has a G kernel, the pair (0, 0), and a G×E kernel, the
pair (1, 1), with no G–G×E kernel. Its residual variance depends on the
context through the N×E term of [G×E models](GxE-models.md). When a trait is scored in a study other than
the reference (`summit sumstats gxe` with `--gxe-population-reference`), it
uses the decomposition above with the basis (1, e). Each cohort centers its
context e and scales it to unit standard deviation, projects out the
intercept, covariates and context, and rescales every projected column to
squared norm `r_P`. For genotypes independent of e, the interaction column is
then about `x_ij e_i / sqrt(m2)` with `m2 = Σ_i e_i² / N`. The scale of e
therefore cancels in the terms below. Here `K_0(i,i')` is the similarity of two
people's genotypes, which does not depend on the context, and `χ(i)` is
person i's projected squared-genotype mass.

- Kernel diagonals are `K_G(i,i) ≈ (r_P/N) χ(i)` and
  `K_GxE(i,i) ≈ (r_P/N) χ(i) e_i²/m2`. They give
  `μ(i) = (r_P/N)(1, e_i²/m2)` and
  `Φ4 = (r_P/N)² [[N, Σe²/m2], [Σe²/m2, Σe⁴/m2²]]`.
- Different-person entries are `K_G(i,i') ≈ K_0(i,i')` and
  `K_GxE(i,i') ≈ K_0(i,i') e_i e_i'/m2`. They give
  `Ξ = [[N(N-1), ((Σe)² - Σe²)/m2], [·, ((Σe²)² - Σe⁴)/m2²]]`, where · is the
  symmetric entry.

Σe, Σe² and Σe⁴ are the cohort's sums of the first, second and fourth powers
of its context. A cohort's composition enters only through N, `r_P` and the
normalized fourth moment `N Σe⁴ / (Σe²)²`. The fit uses
`D_S = ν D_R + kron(Φ4_S - ν Φ4_R, η)`, with `η = D_R[G,G] / Φ4_R[0,0]`, and
adds `kron(Ξ_S - s Ξ_R, ℓ̄)`. Here `ℓ̄` sums the reference's G–G LD scalars
over the retained jackknife blocks, divided by the retained masses on its
row side and the full masses on its column side. The one-context model orders its components by kernel, G for every
annotation and then G×E for every annotation. The context factor therefore
comes first in its Kronecker products.

Because each cohort re-standardizes its context, the different-person
correction is of order N against entries of order N², and it is negligible in
practice. The same-person G×E–G×E entry carries the change in the normalized
fourth moment. Scaling this entry by sample size biases the G×E variance
multiplicatively when the context distribution differs, while a null G×E
estimate stays unbiased. This model stores no per-person kernel diagonals and
therefore has no exact own-row term. With unnormalized columns
(`raw_projected`), `μ = (1, e²)` and the different-person factors are
`(1, e_i e_i')`. These are the generalized formulas restricted to the pairs
(0, 0) and (1, 1).

## Repeated readings

`summit sumstats longitudinal` turns the readings of a trait into three phenotypes per
person ([Longitudinal traits](Longitudinal-traits.md)). In this section, reading t
of person i is taken at time `a_it`, `s_it` is the time since the person's first
reading, and `b_i` is the time of the first reading less its mean over people. The
model of a reading is

```math
y_{it}=\mu_{it}+(g_{i}^{L}+r_{i}^{L})+s_{it}\,(g_{i}^{C}+r_{i}^{C})+b_i\,(g_{i}^{S}+r_{i}^{S})+c_{it}+e_{it}.
```

The three g are the genetic values of the level, the change and the start, and the
r are the parts of a person's level, change and start that genotypes do not explain. `c_it` is a
stationary process with covariance `κ exp(-|lag|/τ)`, so that readings close in time
resemble each other. `e_it` is independent noise with one variance per source. The mean
μ holds each person-level covariate times 1, s and b, a natural cubic spline of time
with four degrees of freedom, `s²`, `b²`, `bs`, the sources and the covariates of the
readings.

Let `F_i` be the n_i × 3 matrix of the functions (1, s, b) at the person's readings. The
covariance of the readings of person i around their mean is `V_i = F_i D F_iᵀ + R_i`,
with D the 3 × 3 covariance of level, change and start between people, genetic or not,
and `R_i` that of c and e. The terms of the start let the variance of the level
differ between people who were first read at different times. SUMMIT estimates D,
κ, τ and the noise variances by maximum likelihood, and the mean by generalized least
squares given them, in turn. The process c has a tridiagonal inverse covariance, so
the likelihood and its gradient take time proportional to the number of readings.
Every variance is at least 0.0001 of the variance of the readings. The phenotypes follow
from

```math
t_i=F_i^TV_i^{-1}(y_i-\mu_i),\qquad M_i=F_i^TV_i^{-1}F_i,\qquad p_i=\bar M^{-1}t_i,
```

with M̄ the mean of `M_i` over people. The three numbers of `p_i` are the phenotypes. At
the maximum of the likelihood their covariance is M̄⁻¹.
A SNP with effects β on level, change and start and genotype x changes the expected
`p_i` by `M̄⁻¹ M_i β x`, which averages to βx over people. A GWAS of the three
phenotypes therefore estimates β, and HE regression of every pair, each phenotype with
itself included, estimates the genetic covariance matrix of the three functions.
Pairs of different people carry this information, so an error in V costs precision
and does not bias the matrix when the times of the readings do not depend on the trait.
When they depend on readings already recorded, the scores stay centred for small genetic
effects if V is correct, and this is why time is counted from the first reading and why
serial correlation is part of the model.

`summit fit longitudinal` multiplies each genetic covariance by the residual standard
deviations of the two phenotypes, which brings the matrix G to the units of the trait. The
denominators of `h2_level` and `h2_change` come from the readings. They are
`D_LL + κ` and `D_CC + 2κ(1 - exp(-f/τ))/f²`, with f the mean follow-up of the people
read at two or more times. The jackknife replicates of G are those of the pair fits,
so the standard errors of the functions of G cover the GWAS and the LD scores, and
treat the denominators as known.

## Rare variants

`summit sumstats genes` and `summit fit genes` ([Rare variants](Rare-variants.md)) take the variants of
a gene, a mask and a frequency limit as a set. For a trait `y` let `P` be the projection off the `K`
covariates among its `n` people, `r = P y` the residuals, `s² = r'r / (n - K)` their variance, and `x_j` the
minor-allele counts of variant j. The burden is `b = Σ_j x_j`.

**Tests.** The score of a variant is `U_j = x_j'r / s`, with variance `V_jj`, where `V = X'PX`. The burden test uses
`Σ_j U_j`, SKAT uses `Q = Σ_j U_j²`, and ACAT-V combines the P values of the `U_j` with weights `V_jj`. In
SKAT and ACAT-V the variants with at most 10 minor alleles are first replaced by the sum of their alleles.

A score sums the residuals of a few carriers, so it is far from normal unless the trait is. Without an effect the carriers
are a random draw of people, and with `n_c` people who have `c` alleles the cumulant generating function of their sum is

```text
K(z) = Σ_c n_c log( mean_i exp(c z r_i) )
```

The saddlepoint approximation of Barndorff-Nielsen gives the P value of the score from it, as the probability of a score
of at least this size in either direction. It is used where the score is more than 1.5 standard deviations from
zero. The score, `U_j` or the sum of the burden test, is then replaced by the value that has the same P value under a
normal distribution. The probability of a score of at least u on one side is never taken to be above `exp(K(z) - z u)`, a bound that holds at
every z ≥ 0. Few carriers of a 0/1 trait cannot reach every score in the direction of the more common value, and the approximation alone
gives such a tail a probability that is far too large.

**Strata.** The variance of a trait can depend on the covariates. That of a 0/1 trait does wherever they predict it. When
allele frequencies depend on the same covariates, as with ancestry, carriers are not a random draw of all people. The people of each trait are therefore
divided into strata in which the covariates predict nearly the same variance, within a factor of 1.25, by a regression of `r_i²` on the
covariates. Carriers are a random draw within each stratum, `K(z)` is the sum over the strata, each with its own numbers of carriers, and
the residuals enter less their mean in the stratum. A stratum has at least 200 people. With `--pairs`, people joined by relatives of the
second degree or closer are in one stratum, that of their mean variance, since a family is alike in its ancestry.

**Related people.** With `--pairs`, people who have copies of an allele from one ancestor form a cluster C, and the clusters of a rare variant are a
Poisson process given the number of alleles seen. A relative k of a carrier i is in the cluster of an allele of i with probability `S_ik`, the
relatedness. Relatives join independently of each other, as siblings do when i is their parent or one of them. Where both parents of i are
among the people, an allele of i comes from one of them, and the relatives on that parent's side join with probability `2 S_ik` and those on the other side
do not. Every cluster is met from each of its members, so with `E_i` the expectation over the cluster of an allele of person i

```text
K(z) = (1/n) Σ_i { E_i[ Π_C x exp(z r_k) / |C| ] - E_i[ 1 / |C| ] } - log x,     (1/n) Σ_i E_i[ Π_C x exp(z r_k) ] = 1,
```

where the products are over the people of the cluster and the second equation, for the number of alleles, gives x. Each stratum has its own
x, and relatives in other strata do not join. The curvature of this K at 0 is the variance of the score for a given number of alleles and for
relatives within a stratum. The variance `Σ_i r_i (r_i + Σ_k S_ik r_k) / n` can be larger, when relatives are in different strata or when people with
many relatives have other residuals than the rest, and `z²/2` times the difference is added to K. The P value of a common variant is then
that of its statistic divided by κ.

The clusters are exact for sibships and for parents with their children, and without relatives K is `log mean_i exp(z r_i)`. They are approximate for a twin
with other relatives and for three generations. The numbers `n_c` of people with two alleles are those observed, which also covers children of related parents, who
often have two. In simulated families, among them children of cousins and of an uncle and his niece, P values below 10⁻⁴ of
skewed and 0/1 traits were less than three times as frequent as they should be, also with a trait frequency of 0.5% and with parents and children whose
traits have different variances. P values below 10⁻⁵ were up to four times as frequent for
skewed traits and fewer than five alleles.

Without effects `Q` is distributed as `Σ_k λ_k χ²₁`, where the `λ_k` are the eigenvalues of `V`. When `Q` is more than
one standard deviation above its mean, its P value is

```text
P(Q > q) = 1/(2πi) ∫ exp(L(z) - z q) / z dz,     L(z) = -1/2 Σ_k log(1 - 2 λ_k z)
```

along a path through the saddle point of the integrand that opens to the right. The trapezoid rule converges
exponentially there, with a relative error below 10⁻⁹ however small the P value is. Otherwise the P value is that of the scaled
chi-square with the same mean and variance.

**Effect from pairs of people.** Let every minor allele of the set have the effect `m`. For two different people i and k,

```text
E[b_i b_k r_i r_k] = b_i b_k ( m² (Pb)_i (Pb)_k + s² P_ik )
```

Summed over the ordered pairs of people who have no variant of the gene in common, this gives the unbiased estimate

```text
m̂² = Σ b_i b_k (r_i r_k - s² P_ik) / C,     C = Σ b_i (Pb)_i b_k (Pb)_k
```

The sum has no term from one person, so the variance of the trait among carriers does not enter. It has no term from
two people with the same variant, who also share the haplotype around it and are more often distant relatives. With `--pairs`
the listed pairs are left out of all three sums as well.
When the effects of the variants differ, `m²` is the mean product of the effects of two different variants, weighted
by their pairs of carriers.

**Variance explained.** The burden of gene g explains `m_g² V_g / (n - K)` of the variance, with `V_g = b_g'P b_g`, and

```text
ĥ² = Σ_g m̂_g² V_g / (s² (n - K))
```

The estimate is unbiased for any distribution of the effects over genes, including one in which genes with fewer
carriers have larger effects, because each gene has its own denominator. Sets with `C < 0.02 V²`, in which one variant
has more than 99% of the alleles, are left out. For two traits the products `r_i r_k` of the one with the other give the
covariance in the same way, with the denominators `√(C₁C₂)` and `√(V₁V₂)`.

**Standard errors** hold the genes and their effects fixed and describe the sampling of people. With `h_tu` the variance or covariance
explained, `ρ_tu` the correlation of the residuals of two traits in one person, and `N = Σ_g V_g² / (C_g (n - K)²)`,

```text
Cov(ĥ_tu, ĥ_vw) = N (ρ_tv ρ_uw + ρ_tw ρ_uv)
                  + (h_tv ρ_uw + h_tw ρ_uv + h_uv ρ_tw + h_uw ρ_tv) / (n - K)
```

The first term is the noise of both people of a pair, and the second the noise of one next to the effect on the
other. The variance of one estimate is thus `2N + 4 h²/(n - K)`, and that of a genetic correlation follows by the delta
method. The jackknife deletes blocks of 25 neighbouring genes. The model file of `--write-model` has the replicates of the jackknife.

If the effects of all genes have a mean other than zero, and some people have more rare alleles over the whole genome than
others by more than chance, the estimate also takes up a part of the square of that mean. The covariates should therefore
include the ancestry components and the sequencing batches.

## Whole-genome predictors

`summit pgs loco` ([Whole-genome predictors](Whole-genome-predictors.md)) fits, for every trait `y` scaled to variance 1 after its
covariates `Z`,

```text
y = Z a + X b + e,     e ~ N(0, σ²),     b_j ~ Σ_k π_k N(0, v_k w_j)
```

where `X` has the `M` standardized genotypes and `w_j` is proportional to `[2 p_j (1 - p_j)]^0.7` for a variant of frequency `p_j`, with
mean 1, so that the variance of an effect per allele is proportional to `[2p(1-p)]^-0.3`.

**Two priors.** Every trait is fitted with two sets of `π` and `v`. In the first, all effects come from one normal distribution with the average
variance `h²/M`. In the second, the variances are 0 and `2^k h²/M` for k from -2 to at least 10 (up to about `h²/500` with many variants),
and every size has the same share `π_k v_k` of the heritability. The first suits traits with very many small effects, and the second
traits that also have large ones. The prediction of a trait is `g₁ŷ₁ + g₂ŷ₂`, with the weights `g ≥ 0` that bring it closest to the trait in least squares.
The predictions in this regression leave out each person's own trait value (below), so the better prior gets the larger weight without a separate
validation sample.

**The fit.** The posterior is approximated by one in which the variants are independent (variational Bayes). Its means are updated
one variant at a time within blocks of 1000 neighbours, from the products of the block with the current residuals and the LD of the block, and
the residuals of all traits are updated after each block. The updates of a block go round its variants at most 10 times. The LD of a block is
computed in about 50,000 people. It steers the updates, while the products of every pass use everyone. A fit is finished when a pass no longer
lowers its prediction error by at least 0.1%.

**Variances.** The heritability is estimated first, by Haseman-Elston regression in the pass that computes the LD, and kept within 0.001 and 0.95. An
estimate above 0.7 is limited to 1 and lowered by two standard errors, but not below 0.7, since a fit in few people with a high `h²` nearly repeats each
person's own value. It fixes `σ² = 1 - h²` and `Σ_k π_k v_k = h²/M`. `π` is not estimated. The approximate posterior is too narrow for that, and the estimates make very polygenic
traits look sparse, which predicts them worse.

**Predictions without the person's own value.** The fitted value `ŷ_i` contains `y_i`. With `h_i = ∂ŷ_i/∂y_i`, the prediction without it is
`y_i - (y_i - ŷ_i)/(1 - h_i)`, as in the leave-one-out residuals of a linear smoother. Among many variants
`h_i` is nearly the same for everyone and is replaced by its mean, `h = tr(∂ŷ/∂y)/n`. The K covariates give the part `K/n` of it. For the variants,
a vector `u` of random signs goes through the derivative of the updates as they were run, and `u'(∂(X b)/∂y)u` has the trace as its
expectation. The products of `u` with single chromosomes give the part `h_c` of each one. The prediction of chromosome c for person i is

```text
x_ic' b_c - h_c (y_i - ŷ_i)/(1 - h),     h = K/n + Σ_c h_c
```

for a person with the trait and `x_ic' b_c` for one without it. Each of the two priors has its own `b`, `ŷ` and `h`, and the output has the sum of the
two predictions with the weights `g`. The division by `1 - h` is exact for a linear smoother that has converged. For a fit stopped before, the
prediction is close to a multiple of one that does not contain the person's value, and the slopes of the tests below take up the multiple.

**The tests.** For a variant of chromosome c let `L_c` have the sums of these predictions over the other chromosomes, one column per
trait of the output. The trait tested is `r_c = y - L_c g_c`, with the least-squares slopes `g_c` of `y` on `L_c` given the covariates, and its statistics are
those of `summit sumstats` with `r_c` in the place of `y`. The slopes are close to 1 for the trait's own predictor, and the predictors of the other traits
add what their genetic correlations with the trait imply. The variants of chromosome c take no part in
`L_c`, so their effects stay in `r_c`.

**Related people.** The fitted value of person i contains the trait values of the person's relatives k with weights `H_ik` that are larger than those of
other people. If k stays in the prediction, `y_k` carries the effect of the variants of chromosome c, which i and k share, into the test. With
`--pairs` the predictions leave the family out. For the residuals `e = y - ŷ` and the people F of a family, a fit without the family has in F the residuals
`u_F = [(I - H)_FF]⁻¹ e_F`, which is the exact update of a linear smoother. In a ridge regression this inverse is close to a combination of I and
of the relatedness, because relatives show the same part of what they share to the rest of the sample. SUMMIT takes it to be

```text
u = γ (e + ρ S e),     0 ≤ ρ < 1.
```

It exists for families of any size and needs no equations. The numbers γ and ρ of a fit are those for which `(I + ρS)⁻¹ / γ`, in the place of `I - H`, has the mean
`1 - h` of its diagonal and its sum of products with S. The random vector that gives h gives the latter as well, since `E[v'S H v] = tr(S H)` for a vector v of
random signs. The eigenvalues of S that this takes come from the Lanczos iteration. The prediction of chromosome c for person i is then

```text
x_ic' b_c - (h_c / Σ_c h_c) (u_i - e_i),
```

without `(γ - 1) e_i` for a person who does not have the trait. In simulated families of two parents and four children, the predictions had a correlation of 0.997 with those of
fits that left each family out, and the slope of one on the other was 1.00. The heritability that the fit uses is estimated without the listed pairs.

What relatives still share after the predictors is noise that their trait values can take out of each other. The linear test uses `a = P W⁻¹ r_c` in place of `r_c`, with

```text
W = I + q Σ_d τ_d S_d,     τ_d = r_c'S_d r_c / (|S_d|² r_c'r_c / n).
```

The weights are a function of the trait. The argument of [Tests with related people](#tests-with-related-people) therefore holds for `a` whatever
W is, with κ computed from `a`, and wrong weights cost power but not validity. The slope of `a` on the genotypes estimates g times the effect,
`g = tr(W⁻¹(I + S)) / n`, and is divided by g. The power is that of `g² (r_c'r_c) / (κ a'a)` times as many people without weights, and SUMMIT uses the q
among 1, 1/2, 1/4, 1/8 and 0 for which this is largest.

**h² and rg after the predictors.** The squared correlation `ρ_j²` of a variant with `r_c`, times the share `v_c` of the trait's variance that `r_c`
has, has for unrelated people the expectation `v_c / n + ℓ_j h² / M` with the LD score `ℓ_j` and the `h²` of the whole trait. `summit fit` subtracts `v_c / n` in the place of `1/n`
when it is given the statistics after the predictors, and for rg the corresponding part of the overlapping covariance. The estimates have less noise by the
share that the predictors explain. The predictors of the other chromosomes also take out what these chromosomes predict of the genetic values of chromosome c.
When genetic values of different chromosomes are correlated, as with assortative mating or population structure, the estimate from least-squares statistics
includes what the correlation adds. Predictors that explain the share R² of the trait's variance take about the share `R²/h²` of it out, so
the estimate lies between that of the effects alone and the least-squares one, and moves towards the former with the size of the sample.

With `--pairs` the statistics come from `a = P W⁻¹ r_c / g`. Let `K_c` be the relatedness matrix of the variants of the chromosome and `D` its deviation from
the pedigree, `K_c = I + S + D`. The deviations of different pairs have the covariance of the sampling of genotypes in the pedigree,
`Cov(D_il, D_km) ∝ (I + S)_ik (I + S)_lm + (I + S)_im (I + S)_lk`. The part of `a'K_c a` that grows with the LD scores is then proportional to
`tr(W⁻¹(I + S))² / g² = n²`, as without weights, up to a term of the relative size 1/n. The rest is `a'(I + S)a`, a function of the
trait and the pairs. One number per trait and chromosome is therefore enough, and `summit fit` subtracts `a'(I + S)a / n²` in the place of `v_c / n`. For rg of
the traits s and t it is `a_s'(I + S)a_t / n_s n_t`. Two things are left out. Siblings share long segments, so that a variant is correlated with more of its chromosome among
them than in the population, which adds about 1% to h² in a sample of 5,000 sib pairs and nothing visible in a biobank. The weights also count the
differences between siblings more than those between families, so the estimate moves towards the effects within families where these differ.

**Statistics of other programs.** The effect `b_j` that BOLT-LMM or REGENIE gives for unrelated people is on the scale of the trait, and its standard error is that of
a trait with the variance of `r_c`. With the genotype variance `2 p_j (1 - p_j)` and the trait's variance V, `summit sumstats mixed` takes `v_c` to be the median of
`n se_j² 2 p_j (1 - p_j) / V` over the common variants of the chromosome, and the statistics then enter the equations above. A single number per chromosome keeps
errors in `p_j`, and variants that are imputed with less certainty, out of the estimate.

**G×E after the predictors.** `summit sumstats gxe --loco` multiplies the variants of chromosome c, and their products with the context E, with
`r_c = y - L_c g_c - E L_c g'_c`. The slopes on the predictors may thus depend on E. Products of different people keep the additive and G×E effects of chromosome c, on the scale of the trait, and lose the noise of what the predictors explain.
The products of each person with themselves are noise in the moments of G and G×E, and the fit needs those of the trait y itself, on which N×E and
the residual variance are estimated. With `y'y` equal to the residual rank R, it subtracts from the squared scores of the two kinds of features

```text
G:     (r_c'r_c - y'y) / R,        G×E:   Σ_i E_i² (r_ci² - y_i²) / Σ_i E_i²,
```

the column `REL_M` of the tables. The equations, N×E and the residual moments are otherwise unchanged. With `--pairs` the column also has the products of the listed
pairs in the scores of chromosome c, `Σ K_c(a, b) r_ca r_cb / R`. The [person-level](#person-level-variance) sums `y_fc` take the scores of the
weighted phenotypes times those of `r_c`, brought to the same diagonal.

When the genetic values of the chromosomes are correlated and all effects grow with E in
the same proportion, the predictors take the same share out of both, and G×E / G stays the same. With slopes that do not depend on E they would take it
out of G alone. G×E effects that are independent of the additive ones are not in the predictors, and the expectation of their variance
does not change. The [between-block](#between-block-signal-covariance) term is computed as without predictors, which is an upper bound here.

## PGS posterior mean

For each SNP j, let `b_j ~ N(0, Λ/M)`, where `b_j` holds the SNP's Q effects
across the context basis and Λ is the Q × Q prior covariance. The phenotype
is `y = g + Z α + ε`, where `g_i = Σ_j X_ij φ_iᵀ b_j`, Z is the fixed-effect
design with coefficients α, and ε has a positive diagonal covariance `Σ_ε`.
With elementwise multiplication denoted by ⊙, the covariance of y is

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
tolerances atol and rtol, checked with a fresh application of `Σ_y`.
`y - Σ_y u` lies in the span of the linearly independent columns of Z, and
its coefficients on them are the fixed effects. The posterior mean SNP
weights, one row per SNP, are

```math
B=X^T\mathrm{diag}(u)\,\Phi\Lambda/M.
```

The algorithm requires neither an inverse of Λ nor an N × N matrix.
Singular, additive-only, amplification-only (defined below) and zero genetic
priors are valid.

## Amplification and residual response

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

where `κ_A` and `κ_H` are nonnegative factors, `kappa_a` and `kappa_h` of the
`separate_scales` prior ([PGS API](PGS-API.md)).

The eigenvalues and directions of the residual response come from
`H^(1/2) S H^(1/2)`, where H, the context metric, is the covariance of the context
variables in the discovery sample, returned by `fit_contexts` and stored with the prior. Changing these
eigenvalues or the retained rank changes the prior and requires refitting.
Weighting the components of a fitted score afterwards
(`ResponseGeometry.weights`) leaves the posterior SNP weights unchanged.

If a supplied fitted prior changes its baseline variance or its covariances
with the baseline, its amplification is derived from that fitted prior. At
zero fitted baseline variance, the decomposition comes from the geometry
stored with the parent prior, which has a positive baseline, and the fitted
baseline weights are zero. A rank cut (`spectral_rank`) cannot split repeated
nonzero eigenvalues.
