# Scale-free epistasis

Whether a genotype-by-genotype interaction exists can depend on the phenotype
scale. A locus that only shifts and stretches a latent liability produces
interaction on most measured scales, and a log or rank transform can create or
remove it. `summit epistasis --step scale-free` tests a focal context against
the polygenic background. The focal context is a SNP, or any classes of people
defined by genotype, such as tertiles of a polygenic score built from a set of
SNPs. The background is a weighted set of SNPs on other chromosomes, called a
trans background. The statistics are null under mechanisms that act only on
the scale, either exactly or to first order. The status is experimental. The
statistics have been evaluated in simulations and on UK Biobank genotypes
([below](#calibration-and-power-in-uk-biobank)).

The step also reports its statistics on the pooled rank scale, for comparison
with the marginal-epistasis model. That variance-component model assigns each
background SNP j an interaction effect γ_j with the focal SNP, drawn
independently with mean zero and variance σ²_γ/M over M background SNPs. It is
fitted by moments to rank-normal phenotypes, and σ²_γ > 0 is tested with a
one-sided Wald test. [Epistasis](Epistasis.md#variance-components) describes
SUMMIT's fit of this model.

## Scale nulls

Let K be the focal class of a person and U the latent value that the
background SNPs and the noise determine. In the table, h is an increasing
function, and each class K has a shift a_K and a scale s_K.

| Null | Mechanism | Detectable departure |
|---|---|---|
| Affine modifier | Y = h(a_K + s_K U), with U independent of K | specific epistasis, where the background's share or pattern changes with K |
| Proportional background | every background effect is multiplied by one factor in each class | a change in the pattern of background effects (`rho` < 1, below), or a change confined to some annotations |

Under the affine-modifier null, the phenotype ranked within each focal class
(and stratum, for example sex) has the same joint distribution with the
background in every class. Any statistic computed on the **within-class
rank** scale is then null for any h, a_K and s_K. The only departures are of
order 1/n_k for a class of n_k people. They come from the slight attenuation
of the rank-normal scores of a small class and from centering within the
sample. The correlation of these scores with the latent value is 0.98 at
n_k = 150 and 0.9995 at 7,350. On the **pooled rank** scale, with rank-normal
scores over all analyzed people, the same null produces apparent marginal
epistasis. The difference between the two scales is the global part, the
part due to the scale.

## Statistics

The analyzed people are assigned at random to G groups (`groups`, default
200, seeded by `seed`; see [Manifest](#manifest)). For each analysis, a pair
of a focal context and a phenotype, SUMMIT forms outcome columns from the
residual y of the phenotype after the covariates
([Covariate adjustment](#covariate-adjustment)).

| Column | Contents |
|---|---|
| `gy` | the standardized class value g times y, for everyone |
| `lo` | y in the low classes of the context |
| `hi` | y in the high classes of the context |
| `y` | y itself, only on the scales listed in `additive_scales` |

The class value is the minor-allele count (or carrier status) of a variant
context, or the
`values` of a file context. For background SNP j with standardized genotype
x_ij, weight w_j and W = Σ_j w_j, and for an outcome column u, let

```math
S_j(u,g)=\frac{1}{n_{u,g}}\sum_{i\in g}x_{ij}u_i ,
```

where n_{u,g} is the effective number of people of group g in column u
(defined below). For a statistic m on two columns (u, v),

```math
\theta_m=\frac{1}{G(G-1)}\sum_{g\ne h}\frac{1}{W}\sum_j w_j S_j(u,g)S_j(v,h).
```

It estimates the weighted mean over background SNPs of E[x_j u] E[x_j v].
For `lo` and `hi` these expectations are taken within the low or high
classes. Only pairs of distinct people enter θ, and it needs no LD model,
trace or noise model.

| Statistic | Definition | Null | Scale behavior |
|---|---|---|---|
| `dosage` | θ(gy, gy) | 0, one-sided | mean squared interaction effect over the background, the quantity that σ²_γ describes; scale-dependent except on within-class ranks |
| `rho` | θ(lo, hi) / √(θ(lo, lo) θ(hi, hi)) | 1 | correlation of background effects between low and high classes; first-order scale-free |
| `log_amp` | log θ(hi, hi) / θ(lo, lo) | 0 | log ratio of the background's genetic share; null on within-class ranks |
| `delta2` | θ(lo, lo) + θ(hi, hi) − 2θ(lo, hi) | 0, one-sided | squared difference of background effects between low and high classes |
| `sel_lam[A]` | log λ_A − log λ_rest, λ = θ(lo, hi)/θ(lo, lo) | 0 | selective change across annotations; first-order scale-free |
| `sel_amp[A]` | log α_A − log α_rest, α = θ(hi, hi)/θ(lo, lo) | 0 | selective change of the genetic share |
| `dosage[A]`, `dosage_diff[A]` | `dosage` in annotation A, and A minus its complement | 0 | annotation-specific marginal epistasis |
| `additive`, `additive[A]` | θ_y = θ(y, y) | none | additive background signal, descriptive |
| `relative_dosage`, `relative_dosage[A]` | θ(gy, gy) / θ(y, y) | 0, one-sided | `dosage` relative to the additive signal; same null as `dosage` |
| `global_excess` | θ(gy, gy) − R θ(y, y) | none | `dosage` beyond R θ_y, its first-order value under an affine modifier; descriptive |

In `global_excess`, R = (Σ_k π_k g_k s_k / Σ_k π_k s_k)², where class k holds
a share π_k of the people, has standardized class value g_k and has residual
standard deviation s_k.

The scores use as n_{u,g} the effective class size Σ(1 − ℓ_i), where ℓ_i is
the leverage of person i in the covariate projection. Their expectation is
then E[x_j y | class] for any number of fitted covariate parameters per
class.

Each statistic has two standard errors, valid under the null and under
alternatives.

- a group-level Hoeffding standard error, which treats the G groups as
  independent and identically distributed units;
- a delete-one SNP-block jackknife standard error, with blocks that respect
  chromosomes, each weighted by its number of background SNPs.

The degenerate statistics (`dosage`, `dosage[A]`, `delta2`) also have a
null-restricted standard error, and their z score uses it. Write T_ab for the
inner sum of θ for groups a and b. Under the null, T_ab is a product of two
group scores with mean zero. The T_ab (a ≠ b) are then uncorrelated with mean
zero, and

    Var0(θ̂) = 2 E[T_ab²] / (G (G − 1))

exactly, for any LD, phenotype distribution or group sizes. E[T_ab²] is
estimated by the mean of T_ab² over a ≠ b. The full Hoeffding standard error
also estimates a first-order term that is zero under the null. That estimate
is noisy, and the standard error is then heavy-tailed. With G = 30 its
variance estimate was negative in 15-20% of simulated null replicates.

In 666 `gy` columns computed from UK Biobank genotypes and phenotypes, the
null-restricted standard error agreed with the analytic value 2v²τ₂/(n(n − 1))
to 0.4%. The interquartile range of their ratio was 1.000 to 1.008. Here n is
the number of people and v the variance of the `gy` column. The background
relatedness matrix is A = X diag(w) Xᵀ / W, and τ₂ is the mean of A_ii'² over
pairs of distinct people. The ratio of the full Hoeffding standard error to
the null-restricted standard error had interquartile range 0.91 to 1.07.

Under alternatives the null-restricted standard error omits the first-order
term, and intervals should use the Hoeffding or jackknife standard error. The
other statistics are not degenerate at their null, and their z score uses the
larger of the Hoeffding and jackknife standard errors. `rho` = 1 lies on the
Cauchy–Schwarz boundary, where the first-order term of the delta method
vanishes, and its Hoeffding standard error alone is unreliable there. In null
simulations the z of `rho` with the larger standard error was calibrated.
`relative_dosage` uses the null-restricted standard error, like `dosage`. The
default is G = 200, the value used in the calibration below.

**P values of the dosage-type tests come from sign flips**
(`"null_p": "signflip"`, default). Under the null, the score vectors of
different groups are independent with mean zero. As sums over about n/G
people, they are also symmetric. The statistic θ(ε) = Σ_{a≠b} ε_a ε_b T_ab /
(G(G − 1)) with random signs ε then has the null distribution of θ̂ given the
scores. Its variance is the null-restricted variance, but the distribution is
skewed, with skewness 2√2 Σν³ / (Σν²)^{3/2} over the eigenvalues ν of the G ×
G matrix T. Over a genome-wide trans background the skewness is about 0.02,
and the normal tail is accurate. For an annotation set confined to a few
hundred loci it was 0.1-0.3 in UK Biobank. Near z = 4 the normal tail was then
3-20 times too small, for example normal P 3.0e-5 against sign-flip P 1.0e-4.
The step draws 20,000 flips, and 2,000,000 when P < 0.002. The flips are
seeded from the kernel, and repeated runs give the same P values. `p_normal`
holds the normal-tail value, `p_method` records the method of `p`, and z is
unchanged. `"null_p": "normal"` skips the flips.

The background excludes the chromosome of a variant context and the
chromosomes listed in `exclude_chromosomes` for a file context. The statistics
require the context to be independent of the background SNPs. SNPs in LD with
the context violate this requirement, and the exclusion of these chromosomes
removes them. An analysis whose background is empty is omitted from
`results.tsv`. An annotation with no weight left for an analysis is dropped
from that analysis only.

### What each statistic detects

| Change across focal classes | `dosage` | `rho` | `log_amp` | `delta2` |
|---|---|---|---|---|
| Background effects change in a variant-specific way (the marginal-epistasis model) | yes | yes | weak | yes |
| All background effects scale by the same factor (amplification) | weak (quadratic in the change) | no | yes | weak |
| The focal variant changes only the noise variance | second order, small | no | yes | second order, small |
| Shift and stretch of the whole liability (affine modifier) | no on within-class ranks | no | no on within-class ranks | no on within-class ranks |

Suppose every standardized background effect in class k equals m_k c_j, a
factor m_k common to all variants times the effect c_j. The dosage statistic
then equals Cov(g, m)² θ_y, where g is the standardized class value and the
covariance is over people. It is quadratic in the change, whereas `log_amp`
responds to it at first order. `rho` responds only to changes that differ
between variants.

## Covariate adjustment

Phenotypes are residualized on the covariates on every scale, in one of two
ways set by `covariate_slopes`.

- `common` (default) fits one set of slopes per stratum (for example per
  sex), with an intercept for every focal class within the stratum.
- `class` fits separate slopes within every focal class × stratum.

Class-specific slopes also absorb an interaction between the focal context and
a covariate, for example a focal variant whose effect differs along an
ancestry axis. They also introduce a bias. For a covariate k with unit
direction u_k over people, let ψ_k = u_kᵀ A u_k, where A is the background
relatedness matrix. For covariates with ψ_k > 1, such as principal components
or assessment center, the fit within a class causes a slight negative
correlation between the residuals of related people in that class. Pairs in
the same class all have the weight g_k² > 0, where g_k is the standardized
class value. The null z of the dosage and contrast statistics then shifts by
about −Σ_k (ψ_k − 1) / (n √(2τ₂)) for any trait or focal variant. With common
slopes the pair weights g_i g_i′ take both signs, and the shift is of order
1/n.

In a structured simulation with two subpopulations and five in-sample
principal components, the predicted shift was −0.42. The observed shift was
−0.43 with class slopes, and −0.07 and +0.01 with common slopes. In UK
Biobank, with 20 principal components and assessment center, class slopes
gave a null mean z of −0.135.

Use `common` for discovery and repeat significant findings with `class`,
which is conservative by the known shift. A finding that disappears under
`class` may come from a context × covariate interaction. `run.json` records
the setting used.

Residualization projects onto the centered, unit-length covariates of each
stratum through the eigendecomposition of their correlation matrix. It keeps
eigenvalues above 10⁻¹⁰ of the largest, and exactly collinear and constant
columns drop out.

## Calibration and power in UK Biobank

Calibration and power were measured with the default settings (within-class
ranks, common slopes, null-restricted standard error, G = 200) on 270,510
unrelated white British participants and 448,562 array SNPs.

- **Null calibration.** The null set had 6,400 frequency-matched array
  variants without association to their trait, 800 for each of height, BMI,
  triglycerides, LDL cholesterol, bilirubin, Lp(a), testosterone and platelet
  count. Their z had mean +0.023 and standard deviation 0.999. 5.3% fell below
  P = 0.05, 60 below 0.01 (64 expected) and 9 below 0.001 (6.4 expected). The
  largest z was 3.6 with the null-restricted standard error and 4.6 with the
  full Hoeffding standard error. These are dosage tests over the whole trans
  background, where the sign-flip and normal P values agree. Tests of
  annotation sets need the sign-flip P values.
- **Power.** For simulated phenotypes on the same genotypes, the mean z
  followed z = κ² σ²_γ n √τ₂ / (√2 v) to within 4%. Here σ²_γ is the
  interaction variance of the marginal-epistasis model, and κ ≤ 1 is a
  within-class standardization factor (κ² ≈ 0.82-0.99). At a significance
  level of 0.05/333, a Bonferroni correction for 333 tests, power was
  0.70-0.80 for σ²_γ = 0.008 and 1.00 for 0.016. The focal allele
  frequencies ranged from 0.03 to 0.35.

## One genotype pass

Each block of background SNPs is read once, standardized and multiplied by the
outcome columns to give the scores of every group. The G × G kernels are many
small matrix products, computed with batched BLAS. SUMMIT verifies each
product with its row and column sums and recomputes a product that fails. A
second failure stops the run, and `run.json` counts the recomputed products.
Each kernel is too small to share across BLAS threads. The kernel step
therefore runs single-threaded BLAS in a pool of `--threads` workers. No array
of size M × G × q is stored.

The main product costs about 2 N M q flops, where q is the number of outcome
columns. There is one `gy` column per analysis and scale, two pattern columns
(`lo`, `hi`) per analysis and pattern scale, and one `y` column per analysis
and additive scale. The outcome columns take 8 N q bytes, and SUMMIT compares
this with `--memory-gib` before forming them. Kernel cost is about 2 G² M
times the number of statistics and annotations. Kernel memory is 8 G² q bytes
per annotation.

With N = 270,510, M = 448,562 and G = 200, forming the outcome columns took
about 0.5 s per analysis. The pass took about 2.2 h for 3,200 columns on 16
threads and 5 h on 8 threads, and the score product dominated. Split very
large scans into passes with the same people, groups and seed, and
concatenate their `results.tsv`.

## Manifest

```json
{
  "kind": "summit.epistasis.scale_free",
  "schema_version": 1,
  "genotypes": {"geno": "cohort.bed"},
  "samples": "analysis_samples.tsv",
  "phenotypes": {"file": "phenotypes.tsv", "columns": ["TG", "ALT"], "positive": ["TG", "ALT"]},
  "covariates": {"file": "covariates.tsv", "columns": ["age", "sex", "PC1"], "categorical": ["center"]},
  "strata": {"file": "phenotypes.tsv", "column": "sex"},
  "contexts": [
    {"name": "rs964184", "variant": "rs964184", "min_minor_homozygotes": 300},
    {"name": "liver_score", "file": "score_tertiles.tsv", "column": "tertile",
     "values": {"0": 0, "1": 1, "2": 2}, "low": [0], "high": [2], "exclude_chromosomes": ["2", "19", "22"]}
  ],
  "analyses": [["rs964184", "TG"], ["liver_score", "ALT"]],
  "background": {"annotations": {"file": "annotations.tsv", "columns": ["liver_H3K27ac"]},
                 "jackknife_blocks": 200},
  "scales": ["pooled_rank", "within_rank"],
  "pattern_scales": ["within_rank"],
  "groups": 200,
  "seed": 20261011
}
```

Paths are relative to the manifest. Tables have `FID IID` columns.

| Key | Meaning |
|---|---|
| `samples` | table of the analyzed people |
| `phenotypes` | phenotype columns; columns listed in `positive` treat values of zero or below as missing, for measurements such as laboratory concentrations |
| `covariates` | numeric `columns`, and `categorical` columns that enter as indicators |
| `strata` | a column whose values are crossed with the focal classes for ranking and residualization; a missing value (blank, NA, NaN, N/A) removes the person from every analysis |
| `contexts` | variant contexts and file contexts (below) |
| `analyses` | pairs of context and phenotype (default every combination) |
| `background` | optional `variants` (a file of SNP IDs that restricts the background), `annotations` and `jackknife_blocks` (default 200) |
| `scales` | any of `raw`, `pooled_rank` and `within_rank` (default the last two) |
| `pattern_scales` | scales that also get `lo` and `hi` columns (default all of `scales`) |
| `additive_scales` | scales that also get the `y` column, for `additive`, `relative_dosage` and `global_excess` (default none) |
| `groups`, `seed` | number of random groups (default 200) and the seed of their assignment (default 20261011) |
| `genotype_scale` | `empirical` (default) or `hwe` standardizes background genotypes with the observed or the Hardy–Weinberg variance |
| `covariate_slopes` | `common` (default) or `class` ([Covariate adjustment](#covariate-adjustment)) |
| `null_p` | `signflip` (default) or `normal`, the P values of the dosage-type tests |
| `save_kernels` | `true` keeps the G × G kernels |

- **Variant contexts** code minor-allele counts. The minor allele and the
  number of minor homozygotes are taken over all analyzed people. With fewer
  than `min_minor_homozygotes` (default 300), minor homozygotes join the
  carriers, and `"coding": "carrier"` forces carrier coding. Genotypes must
  be hard calls.
- **File contexts** supply nonnegative integer classes in `column`, their
  numeric `values` for the dosage statistic, disjoint `low` and `high`
  classes for the pattern statistics, and the chromosomes to exclude.
- **Annotation tables** have a `SNP` column and weights in [0, 1], and the
  complement is derived.

Run with explicit threads and memory.

```bash
summit epistasis --step scale-free scale_free.json --out results/ --threads 8 --memory-gib 32
```

The run writes these files.

| File | Contents |
|---|---|
| `results.tsv` | one row per analysis, scale and statistic: estimate, Hoeffding, jackknife and null-restricted SEs, the test SE (`se_rule` null_restricted or max), z, `p` (sign-flip for dosage-type tests, `p_method`), `p_normal` and the number of flips |
| `run.json` | manifest, contexts, class sizes, covariate slopes, genotype source and scale identities, timings and the number of recomputed kernel products |
| `kernels.npz` | optional (`"save_kernels": true`), the G × G kernels and jackknife sums, for recomputing statistics without genotypes |

These outputs hold sums over groups of people and no row per person.

## Pairwise rank tests

`pair_battery(y, x, z, covariates)` in `summit.epistasis.scale_free.rank_pairs`
tests one pair of minor-allele counts x and z for a positive phenotype y. It
applies these tests, each of which depends on y only through ranks or is exact
under a stated scale null.

- cumulative-probability models, ordinal regressions on 40 rank bins of y,
  with logit, probit, complementary log-log and log-log links; their x × z
  coefficient is unchanged by any increasing transformation of y;
- a location-scale cumulative-probability model, which lets the dispersion
  differ by genotype;
- stratified rank-normal tests in both directions, of x effects across
  strata of z and of z effects across strata of x;
- Mann-Whitney contrasts of x within strata of z;
- the robustness radius R* with its lower bound R*_lo.

R* compares the cumulative distribution functions F of y on the pooled-rank
scale in the four cells of x and z homozygotes, or of carriers and
noncarriers when one of these cells has fewer than 500 people. Let
D(t) = F₂₂(t) − F₀₂(t) − F₂₀(t) + F₀₀(t), and let P and N be the areas of its positive and negative
parts. A monotone rescaling whose slope varies at most R-fold can remove the
mean interaction only if R ≥ R* = max(P/N, N/P). R*_lo is a lower bound for
R* from a simultaneous bootstrap band for D at level 1 − α/2 with α = 0.05, a
sup-t band that covers the whole curve at once. An infinite R*_lo means that D has one
sign, a qualitative interaction.

Fixed-scale HC3 product tests are included for comparison. An interaction
that is significant under every link and in the stratified tests, with a
large R*_lo, needs a rescaling whose slope varies at least R*_lo-fold to
remove it.

The stratified test also rejects when the stratifying locus rescales only part
of the liability, for example only the noise, because every genetic effect
then changes by the same factor.
`relative_stratified_test(y, x, z, background)` in the same module separates
the two. Within each stratum s of z it estimates the coefficient b_s of x and
the coefficient c_s of an independent polygenic score. It then tests b_s = r
c_s for one unknown ratio r. The test has a ratio form, for strata where both
coefficients have |z| ≥ 3, and a Fieller-type linear form that needs only c_s
to have |z| ≥ 3. The polygenic score must not contain x, z or SNPs on their
chromosomes. Rejection means that the effect of x changes across strata of z
relative to the polygenic background. In UK Biobank, the genomic inflation
factor λ_GC over frequency-matched null partners was 1.045 for the stratified
test and 1.07-1.08 for the relative test, with nominal tails.

## Recommended workflow

1. For discovery, use within-class ranks, common covariate slopes, the trans
   background and G = 200. Test `dosage` and `rho` (and `log_amp` for
   amplification), with Bonferroni correction within each statistic.
2. To confirm each finding, repeat with `"covariate_slopes": "class"`. Use the
   pooled-rank statistics only for comparison with the marginal-epistasis
   model. Localize the background signal with annotations and jackknife
   blocks, and test the implicated pairs with the stratified and
   background-relative tests.
3. Report intervals from the Hoeffding or jackknife standard error. The
   null-restricted standard error is for testing.
4. Use the sign-flip P values (the default) for thresholds, in particular for
   annotation-set statistics such as `dosage[A]`.
