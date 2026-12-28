# G×E models

In a gene-by-environment (G×E) model, the effects of SNPs on a quantitative
trait change with a context, such as age, body mass index or a treatment.
With one context `e`, standardized to mean 0 and variance 1, the effect of
SNP j in person i is `beta_j + gamma_j e_i`. Here `beta_j` is the additive
effect at the average context and `gamma_j` is the change in that effect per
standard deviation of `e`. Over the M SNPs, `beta_j` and `gamma_j` are
independent random effects. The residual `epsilon_i` of person i is the part
of the phenotype that the SNPs and covariates do not explain, and its variance
may also depend on the context.

```math
\mathrm{Var}(\beta_j)=\sigma^2_G/M,\qquad
\mathrm{Var}(\gamma_j)=\sigma^2_{G\times E}/M,\qquad
\mathrm{Var}(\varepsilon_i)=\sigma^2_{\varepsilon}+\sigma^2_{N\times E}\,e_i^2 .
```

`sigma2_G` is the additive genetic variance, `sigma2_GxE` the G×E variance,
`sigma2_NxE` the variance of context-dependent noise (N×E) and `sigma2_eps`
the residual variance at the average context. The fit reports the share of
each in the variance of the phenotype after adjustment for the covariates
([The fit](#the-fit-summit-fit-gxe)). SUMMIT always fits N×E with G×E,
because context-dependent noise left out of the model would be counted as
G×E. It estimates the four variances by the method of moments, from LD scores
of the genotypes and of their products with the context and from per-SNP
additive and interaction statistics of the trait. With a SNP annotation, each
class of SNPs has its own `sigma2_G` and `sigma2_GxE`.

The joint model of several contexts is called SUMMIT-GxE on these pages and
generalized G×E in code and file names
([SUMMIT-GxE](#summit-gxe-many-exposures)). It is run from Python. The three
commands below fit the one-context model only. For binary traits on the
liability scale, see [Generalized G×E PCGC](Generalized-GxE-PCGC.md)
(`summit fit binary gxe`, experimental).

## One context in three commands

| Command | Output | Status |
|---|---|---|
| `summit ldscore gxe` | the G×E reference, from genotypes, context and covariates, without phenotypes | validated |
| `summit sumstats gxe` | per-SNP additive and interaction statistics of each trait, and the trait moments used by the fit | validated |
| `summit fit gxe` | the G, G×E, N×E and residual variance components, with jackknife standard errors | validated |

The reference contains LD scores of the genotypes and of their products with
the context. It is computed once and can be used for every trait measured in
the same people. The keyword `nxe` is accepted after `gxe` and has no effect,
because every G×E fit includes N×E.

| Option | Meaning |
|---|---|
| `--geno` | genotypes, given as the prefix of PLINK 1 files (`.bed`, `.bim`, `.fam`). `summit ldscore gxe` also reads PGEN files on Linux ([Input files](Input-files.md#genotypes)) |
| `--contexts` | a table with `FID IID` and one or more numeric context columns |
| `--context` | optional, the columns of the `--contexts` table to use, separated by commas. `summit fit gxe` accepts exactly one, and requires it when the reference has several contexts |
| `--covar` | a table with `FID IID` and one column per covariate. SUMMIT adds the intercept and the main effect of the context, and a covariate with the name and the values of the context is used once |
| `--pheno` | a table with `FID IID` and one column per trait. `--trait` selects some of them |
| `--annot` | optional SNP classes, one column per class |

The reference uses the people with a complete context and covariates. Each
trait must be measured in all of them. [A different study
cohort](#a-different-study-cohort) covers traits measured in fewer people or
in another cohort.

With related people in the sample, give `summit sumstats gxe` the option `--pairs`, as a table of the related
pairs or as `auto` to find them from the genotypes. The fit then leaves these pairs out ([Related
individuals](Related-individuals.md)). Omitting them is more important for G×E than for heritability (h²),
because relatives share contexts, and the effect of a shared environment that depends on a shared context is
counted as G×E. Give `summit ldscore gxe` the same table when the reference is used for traits measured in some
of its people or in another cohort. The reference then records its own related pairs, which requires one more
pass over the genotypes.

### Worked example

The commands below run from the root of a SUMMIT checkout and use the
synthetic data of [Quick start](Quick-start.md), 512 people and 2,048 SNPs.
Besides the files listed there, the script writes the context table
`data/small.env`, with the columns `FID IID environment`, and two SNP classes
`bin1` and `bin2` in `data/small.annot`.

```bash
python example/prepare_example_inputs.py --out work/data
cd work
summit ldscore gxe --geno data/small --contexts data/small.env --covar data/small.cov \
  --annot data/small.annot --nvecs 100 --block-size 256 --seed 1 --threads 2 \
  --out gxe/ref
summit sumstats gxe --ldscores gxe/ref --geno data/small --contexts data/small.env \
  --covar data/small.cov --pheno data/traits.tsv --threads 2 --out gxe/scores
summit fit gxe --ldscores gxe/ref --sumstats gxe/scores.trait_a --njack 20 \
  --out gxe/trait_a
```

Each command takes a few seconds. The fit writes its table to
`gxe/trait_a.gxe.results.tsv`. The example shows the files and their format,
and its 512 people are too few for useful estimates.

### The reference: `summit ldscore gxe`

SUMMIT standardizes the context and adjusts the genotypes and their products
with the context for the intercept, the context and the covariates. It then
normalizes each adjusted column and computes randomized LD scores of these
columns from random vectors. With `--out REF`, `REF.gxe.ref.json` identifies
the saved reference files, and later steps accept either this file or `REF` as
`--ldscores`. A reference can be used for any trait with the same SNPs,
annotation and context definition.

The context and covariate tables must have a row for every person of the
genotype files. People with `NA` in a column that is used are left out of the
reference and of the trait statistics.

| Option | Meaning | Default |
|---|---|---|
| `--nvecs` | number of random vectors | 1,000 |
| `--rand-dist` | distribution of the random vectors, `rademacher` (entries of 1 and -1), `spherical` or `gaussian` | `rademacher` |
| `--seed` | seed of the random vectors | none |
| `--block-size` | number of SNPs read from the genotype file at a time | 1,000 |
| `--memory-gib` | memory budget in GiB for the random-vector panels | chosen from free memory |
| `--dtype` | storage precision of the random-vector panels, `float32` or `float64` | `float32` |
| `--device` | where the genotype products run, `cpu`, `cuda`, `cuda:0,1` or `auto` ([GPUs](Installation.md#gpus)) | `cpu` |

`--dtype` sets how this one-context reference stores its random-vector panels.
It is separate from the target precision of the SUMMIT-GxE reference of several
contexts ([Multiple environments](Multiple-environments.md#running-summit-gxe)).

For a full cohort, the reference step below uses 1,024 Rademacher vectors and
a 16 GiB memory budget.

```bash
summit ldscore gxe --geno geno/cohort --contexts contexts.tsv --covar covar.tsv \
  --nvecs 1024 --seed 1 --memory-gib 16 --threads 8 \
  --out results/reference
```

A context table with several columns defines an independent one-context model
for each column, and all references are computed in one pass over the
genotypes. `--context age,bmi` limits the run to the listed columns of the
`--contexts` table, and the selected columns must be complete in the same
people. With `--out REF`, the run writes `REF.age.gxe.ref.json`,
`REF.bmi.gxe.ref.json` and the index `REF.gxe.multi.json`. On the CPU, a run
with several contexts stores the random-vector panels in `float64` and does not
accept an explicit `--dtype float32`. With `--out SCORES`,
`summit sumstats gxe --ldscores REF` then computes the statistics of each trait
for every context and writes `SCORES.age.TRAIT.*` and `SCORES.bmi.TRAIT.*`.
With `--context age`, it uses that context alone. The same context table can be
given to every step, and
`summit fit gxe --ldscores REF --context age --sumstats SCORES.age.TRAIT` fits
one context.

Contexts can be covariates of one another. When the `--covar` table also has
columns of the `--contexts` table, such as age and sex in both, each model has
the other contexts as covariates and its own context once. Because the models
then differ in their covariates, the run makes one pass over the genotypes for
each model.

#### Compiled code and NumPy

On the CPU, compiled code computes the reference from BED files. The compiled code requires Linux or macOS and
the Conda installation described in [Installation](Installation.md). NumPy is used for PGEN files, for
`--rand-dist spherical` or `gaussian`, when `--overwrite` replaces an earlier reference, and in installations
where the compiled code cannot run. The log reports when NumPy is used and for what reason.
`--gxe-native-backend python` always uses NumPy, and `--gxe-native-backend direct` stops with an error where the
compiled code cannot run.

With the same `--seed` and random vectors, the compiled code and NumPy give the
same LD scores up to `float32` rounding. On synthetic data with 8,000 people,
20,000 SNPs, 100 random vectors and two threads, the compiled code took 20
seconds and 0.3 GiB of memory, against 50 seconds and 0.55 GiB for NumPy. The
gain is larger in large cohorts.

`--rand-dist` sets the distribution of the random vectors. Every choice gives unbiased LD
scores, and scores from different vectors differ only by the random error that `--nvecs`
controls. To repeat a run, keep the seed, the distribution, the block size and the code
(compiled or NumPy) the same.

### Trait statistics: `summit sumstats gxe`

SUMMIT adjusts and normalizes the phenotypes and computes the marginal additive
and interaction scores of every SNP for all traits in one genotype pass. Each
trait must be finite for every person in the reference. With `--out SCORES`,
the output of each trait consists of the additive statistics
`SCORES.TRAIT.gxe.gwas.tsv.gz`, the interaction statistics
`SCORES.TRAIT.gxe.gwis.tsv.gz` and the phenotype and N×E moments
`SCORES.TRAIT.gxe.moments.json`. None of these files contains individual-level
data. Unlike the other commands, this step does not accept `--overwrite` and
never replaces earlier files, and a rerun therefore requires a new `--out`.
With `--device cuda` the genotype products run on GPUs
([GPUs](Installation.md#gpus)), and a reference computed on either device can
be used.

The fit requires the marginal interaction score of each SNP. A conditional
interaction statistic, such as the `ADDxE` coefficient of PLINK, measures a
different quantity, and the fit rejects such files.

#### After whole-genome predictors

`--loco PREFIX` reads the predictors of [`summit pgs loco`](Whole-genome-predictors.md), which must be computed
with the same people, traits and covariates. SUMMIT then writes a second set of files for each trait,
`SCORES.loco.TRAIT.*`, whose scores exclude the part of the trait that is predicted from the other chromosomes.
`summit fit gxe --sumstats SCORES.loco.TRAIT` fits them in the same way. Because the additive effects of the
other chromosomes are noise for G×E, the standard errors of G×E decrease by roughly the share of the trait's
variance that the predictors explain, and by less when the variance of the trait changes with the context. When
the genetic values of different chromosomes are correlated, as with assortative mating, G and G×E are smaller
than without predictors, as for [h²](Whole-genome-predictors.md#example). The ratio of G×E to G stays the same
if all effects grow with the context in the same proportion ([Methods](Methods.md#whole-genome-predictors)). The
commands below use the files of the [worked example](#worked-example).

```bash
summit pgs loco --geno data/small --pheno data/traits.tsv --covar data/small.cov --seed 1 --out pred/traits
summit sumstats gxe --ldscores gxe/ref --geno data/small --contexts data/small.env \
  --covar data/small.cov --pheno data/traits.tsv --loco pred/traits --out gxe/after
summit fit gxe --ldscores gxe/ref --sumstats gxe/after.loco.trait_a --njack 20 --out gxe/trait_a_after
```

With relatives in the sample, give `--pairs` to `summit pgs loco`.
`summit sumstats gxe` then reads the pairs from the predictors. `--loco`
requires the default scaling of the reference ([Alternative
scaling](#alternative-scaling)), and it is not available for a [different study
cohort](#a-different-study-cohort).

### The fit: `summit fit gxe`

`--sumstats` is the prefix `SCORES.TRAIT` of one trait, where SCORES is the
`--out` of `summit sumstats gxe`. With `--out FIT`, the fit writes
`FIT.gxe.results.tsv`, `FIT.gxe.fit.json` and the log `FIT.gxe.log`. With
`--write-model` it also writes the model file `FIT.model.npz`
([Reports](Reports.md#model-files)), which `summit report --function` and
`summit propagate` read. Each row of the table is a component, `G` and `GxE`
for each SNP class, then `NxE` and `residual`. Report `proportion` with
`proportion_se` as the share of phenotypic variance after covariates.

| Column | Meaning |
|---|---|
| `component` | the component, such as `G:bin1` and `GxE:bin1` for SNP class `bin1` |
| `coefficient`, `coefficient_se` | the variance parameter of the model above and its standard error |
| `kernel_trace` | the trace of the component's covariance matrix over people, after covariate adjustment |
| `variance_contribution` | `coefficient` times `kernel_trace` |
| `proportion`, `proportion_se` | `variance_contribution` divided by its sum over all components, and its standard error |
| `original_scale_proportion`, `original_scale_se` | `proportion` times the share of phenotypic variance that remains after the covariates, which is the share before covariates |
| `coefficient_z`, `coefficient_p` | z and two-sided P value of `coefficient` |
| `proportion_z` | z of `proportion` |

The proportions sum to 1. `proportion` differs from `coefficient` by a fixed
factor, and `coefficient_p` is therefore also the P value of `proportion`.
With the default scaling the G, G×E and residual components have kernel trace
N − F ([Alternative scaling](#alternative-scaling)), and their `coefficient`
equals their `proportion`. The N×E kernel has a different trace, and its two
columns differ.

Standard errors come from a jackknife that deletes one chromosome at a time by
default, with the reference LD scores held fixed and each chromosome weighted
by its number of SNPs. `--njack N` uses N contiguous SNP blocks instead. A
jackknife over SNPs does not capture the variation due to the sampling of
people, which accounts for most of the variance of the N×E estimate and for
part of the variance of the estimates of G and of the residual variance. The
fit adds a person-level term for this variation
([Methods](Methods.md#person-level-variance)). `summit sumstats gxe` prepares
the term by scoring two weighted copies of each trait in the same pass over the
genotypes (`--nxe-se`, default `auto`). This adds little time for a few traits
and up to about half the run time for hundreds of traits in a biobank, where
`--nxe-se off` skips it. Without the term, the N×E row has no standard error or
P value, and the fit reports the reason.

Each block's genetic moments also contain products of its genetic values with those of every other block, which
the jackknife captures only in part. The fit adds a between-block term for them
([Methods](Methods.md#between-block-signal-covariance)), which it computes from the reference and the trait
files. This term adds about 7% to the variance of the estimate of G in simulations with n = 6,000, and
`--crossblock-se off` leaves it out. With both terms, the ratio of the root mean square standard error of G to
the empirical standard deviation of its estimates, across eight simulated scenarios (1,600 replicates each), was
0.995 with 200 blocks and 1.01 with chromosome blocks.

A fit whose normal equations are rank deficient, or have a condition number
above `--gxe-max-condition` (default 1e12), stops with an error. Each run fits
one trait and reads only the saved reference and trait files. Every command
also writes the run record `PREFIX.run.json`, where PREFIX is its `--out`
([Reports](Reports.md)). `--overwrite` replaces earlier outputs of
`summit ldscore gxe` and `summit fit gxe`.

### A different study cohort

A reference can be used for a trait measured in some of its people, or in
another cohort with the same SNPs. `--gxe-population-reference` computes the
statistics of one trait in that study, named with `--trait`, from the study's
genotypes, context, covariates and phenotype. For some of the reference's
people, give the reference's genotype, context and covariate files and a
`--pheno` table that lists every person of the FAM file, with `NA` for the
people not measured. The command does not accept a table that omits those
people. For another cohort, give the files of that cohort.

```bash
summit sumstats gxe --ldscores results/reference --geno study/cohort \
  --contexts study/contexts.tsv --covar study/covar.tsv --pheno study/pheno.tsv \
  --trait ldl --gxe-population-reference --out results/study_ldl
summit fit gxe --ldscores results/reference --sumstats results/study_ldl \
  --out results/study_ldl_fit
```

The trait files are then named `SCORES.gxe.*`, without the trait name. The
study must use the reference's SNPs, covariates and context definition, and the
relation between genotypes and context should be similar in the two cohorts.
Residual moments are computed in the study.

The fit adapts the reference's LD-score moments to the study's people
([Transferring the
reference](Multiple-environments.md#transferring-the-reference-to-the-traits-people)
explains why). Terms that pair a person with themselves are recomputed from the
study's context, and terms that pair two people are corrected for the study's
context distribution. For this the reference records the sums of the first,
second and fourth powers of its context, and the trait step records the
study's. `normal_equation_diagnostics` in `.gxe.fit.json` records the two
adjustments, `same_person_transport` (`fourth_moment_difference`) and
`different_person_transport` (`composition_corrected`).
[Methods](Methods.md#classic-one-environment-transfer) contains the formulas.

If the reference or the trait file lacks these sums, the fit scales the
reference terms by sample size and warns. This scaling biases the estimate of
the G×E variance when the study is not a random sample of the reference with
respect to the context. To add the sums, compute the reference and the trait
statistics again.

Each cohort standardizes its own context. The G×E variance is therefore per
standard deviation of the study's context, and the additive variance refers
to the study's average context. When the study's context has a different mean
or standard deviation from the reference's, the two cohorts' components
describe different quantities. Compare G×E estimates across cohorts only when
their contexts have similar means and standard deviations.

### Alternative scaling

By default each adjusted genotype and genotype-by-context column is rescaled to
squared norm N − F. N is the number of people, and F is the number of linearly
independent adjustment columns among the intercept, the context and the
covariates. `--gxe-kernel-mode raw_projected --gxe-genotype-scale hwe` in
`summit ldscore gxe` instead scales each genotype by its standard deviation
under Hardy–Weinberg equilibrium (HWE), √(2f(1 − f)) for allele frequency f,
and keeps the norms that remain after adjustment, as in the kernel of GENIE
([Pazokitoroudi et al., AJHG
2024](https://doi.org/10.1016/j.ajhg.2024.05.015)). The components then measure
variance on the scale of HWE-standardized genotypes, and their values differ
from those of the default. The trait step and the fit read the scaling from the
reference. Report which scaling was used.
[Methods](Methods.md#model-of-genetic-effects-across-contexts) describes both
scalings.

## SUMMIT-GxE: many exposures

The model of this section is described in Jeong, M. and Sankararaman, S.,
*Joint estimation of gene-by-context covariance across many exposures in
biobanks* (under preparation).

SUMMIT-GxE fits K contexts jointly, called exposures in this section, and
allows the additive and exposure-specific effects of a SNP to covary. For
exposures with standardized values `c = (c_1, ..., c_K)` and basis
`phi(c) = (1, c_1, ..., c_K)`, the effect of SNP j at exposure values c is
`phi(c)^T b_j`. Here `b_j` contains K + 1 coefficients, the additive effect and
one coefficient per exposure, with

```math
\mathrm{Cov}(b_j)=\Omega/M,\qquad
\Omega=\begin{pmatrix}\omega_{00}&\omega_{0E}^T\\ \omega_{0E}&\Omega_{EE}\end{pmatrix}.
```

`omega_00` is the additive genetic variance at the average exposure, `omega_0E`
contains the K covariances between the additive and exposure-specific
coefficients, and `Omega_EE` is the K × K covariance matrix of the
exposure-specific coefficients. The residual variance of a person with
exposures c is `phi(c)^T Psi phi(c)` for a symmetric matrix Ψ. It therefore has
a constant, a linear term in each exposure, and terms in the squares and
pairwise products of the exposures. With one exposure, `omega_00` and
`Omega_EE` correspond to `sigma2_G` and `sigma2_GxE` of the one-context model,
which fixes `omega_0E` and the linear residual term at 0.

SUMMIT-GxE estimates Ω and Ψ jointly by the method of moments from two inputs.
The first is a reference of directional LD scores
([Methods](Methods.md#generalized-per-snp-reference-ld-scores)). Directional LD
scores extend LD scores to the products of genotypes with basis columns. Each
SNP has one score for every combination of a pair of its own basis columns with
a pair of basis columns of other SNPs, summed over the SNPs in LD with it. The
scores are estimated with random vectors from genotypes, exposures and
covariates, without phenotypes. A reference is computed once for a set of
people and a basis and can be used for every trait measured in these people.
The second input is the per-SNP interaction statistics of each trait.

Write `Sigma_c` for the K × K covariance matrix of the standardized
exposures in the people of the model. Three functions of Ω summarize it, the
amplification `a`, the effect heterogeneity `S` and the G×E heritability.

```math
a_k=\frac{\omega_{0k}}{\omega_{00}},\qquad
S=\Omega_{EE}-\frac{\omega_{0E}\,\omega_{0E}^T}{\omega_{00}},\qquad
h^2_{G\times E}=\mathrm{tr}(\Sigma_c\Omega_{EE})
=\omega_{00}\,a^T\Sigma_c\,a+\mathrm{tr}(\Sigma_c S).
```

The amplification `a_k` is the proportional change of all genetic effects per
standard deviation of exposure k. The effect heterogeneity S is the covariance
of the exposure-specific coefficients that is uncorrelated with the additive
coefficients ([Methods](Methods.md#amplification-and-residual-response)). The
G×E heritability is usually reported relative to `omega_00`. The genetic
covariance between exposure values c and d is `phi(c)^T Omega phi(d)`, and
genetic correlations and variance ratios between contexts follow from it.

[Multiple environments](Multiple-environments.md) shows how to run
SUMMIT-GxE, with its input tables and saved files. The fit returns Ω, and the
code under
[Outputs and standard errors](Multiple-environments.md#outputs-and-standard-errors)
computes `a`, `S` and the G×E heritability with their standard errors.
