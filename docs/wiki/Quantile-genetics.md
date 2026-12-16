# Quantile genetics

`summit quantile` estimates the genetic covariance among functions of the rank of
one trait, such as the indicators of being in the lowest 1% or the highest 5%,
and tests whether one genetic index explains all of it. When genetic variants
only move people up or down the distribution of a trait, every rank function
is genetically a function of the same index, and the genetic covariance matrix
of the rank functions has rank one. Genetic effects on the spread of the trait,
or effects that act only in one tail, add further dimensions. The genetic
correlation between the indicator of a cut-off and the trait also says how
well a polygenic score for the trait can rank people at that cut-off.

The analysis runs in six steps. `summit quantile phenotypes` makes the rank
functions from the trait. You run one GWAS of every rank function on the same
people. `summit quantile plan` puts the summary statistics on one SNP set and
writes one SUMMIT genetic-correlation command per pair. You run the commands.
`summit quantile collect` assembles the genetic covariance matrix with aligned
jackknife replicates, and `summit quantile report` computes the tests and the
liability-scale profile across cut-offs.

## Rank-function phenotypes

Each trait gives 11 phenotypes, named `<trait>_<suffix>`.

| Suffix | Definition |
|---|---|
| `z` | rank-based inverse normal score Φ⁻¹((rank − 0.5)/n) |
| `lo01`, `lo05`, `lo20` | 1 if the rank is in the lowest 1%, 5% or 20% |
| `hi50`, `hi20`, `hi05`, `hi01` | 1 if the rank is in the highest 50%, 20%, 5% or 1% |
| `hz2` | (z² − 1)/√2, the second Hermite function of z (spread) |
| `hz3` | (z³ − 3z)/√6, the third Hermite function of z |
| `expz` | exp(z) |

Ranks and n are taken within strata. The GWAS of an indicator at level τ is,
up to a constant, the score of a quantile regression at τ, so ranking within
strata makes the quantile a conditional quantile given the stratum.

Two definitions of the rank are available.

- **Scale-free** (default). Ranks of the raw trait within strata, with ties
  ordered at random by a stream seeded from `--seed` and the trait name. The
  phenotypes are then the same for any increasing transformation of the
  trait, and covariates enter only through the GWAS. With `--age` the strata
  are single years of age within each group given by `--group` (for example
  sex). Years at the two ends are pooled until each group has at least 2,000
  people there. If a year still has fewer than 1,000 people of a group,
  adjacent years are merged from the youngest until every bin holds at least
  2,000 people of each group, and a short last bin joins the one before it.
- **Residual**. Average ranks of the least-squares residual of the trait on
  the covariates of `--covar`, within groups by age band (`--age-edges`,
  default 45, 50, 55, 60 and 65).

Every stratum needs at least 1,000 people so that a 1% tail holds at least 10.
Without `--group` all people are ranked together.

## Quick start

```bash
# 1. the rank functions (participant-level files for the GWAS and for --pheno-rg)
summit quantile phenotypes --pheno traits.tsv --trait ldl --age age --group sex \
  --covar covar.tsv --out pheno/ldl

# 2. one linear-regression GWAS of all 11 phenotypes on the same people
plink2 --bfile geno --pheno pheno/ldl.pheno.tsv \
  --pheno-name ldl_z,ldl_lo01,ldl_lo05,ldl_lo20,ldl_hi50,ldl_hi20,ldl_hi05,ldl_hi01,ldl_hz2,ldl_hz3,ldl_expz \
  --covar covar.tsv --covar-variance-standardize --no-input-missing-phenotype \
  --glm hide-covar no-firth qt-residualize --out gwas/ldl
# convert each .glm.linear file to SUMMIT summary statistics, gwas/<phenotype>.sumstats

# 3. one SNP set and one genetic-correlation command per pair
summit quantile plan --trait ldl --sumstats 'gwas/{phenotype}.sumstats' \
  --pheno 'pheno/ldl.{phenotype}.pheno.tsv' --covar covar.tsv \
  --ldscores ref.gw.ldscore.gz --annot ref.annot.gz --out plan/ldl

# 4. the fits (66 independent single-thread jobs; a scheduler array works well)
bash plan/ldl/commands.sh

# 5. the matrix
summit quantile collect --trait ldl --fits plan/ldl/fits --out matrices/ldl

# 6. the tests and the liability-scale profile
summit quantile report --matrix matrices/ldl.gmat.npz --out results/ldl
```

Steps 1 and 2 read participant-level data and run where the data are. Steps 3
to 6 use summary statistics, and steps 5 and 6 use only the fits.

`phenotypes` writes `PREFIX.pheno.tsv` with all 11 phenotypes for the GWAS,
one file `PREFIX.<phenotype>.pheno.tsv` per phenotype for SUMMIT's overlap
correction, and an aggregate summary `PREFIX.summary.tsv` (sizes of the
strata, pooled end years, raw-value ties and the number of people beyond
each cut-off). People without the
trait, age, group or complete covariates are left out, so the files hold the
people of the GWAS. In `PREFIX.pheno.tsv` the indicators are coded 0.25 and
1.25 so that plink2 treats them as quantitative and fits linear regression
(a 0/1 column would be read as case-control). The coding changes the
intercept only. SUMMIT summary statistics need the columns `SNP CHR BP A1 A2 N
BETA SE` ([Input files](Input-files.md)).

## Planning the fits

`plan` reads the 11 summary-statistics files (and any partners), removes from
all of them the union of the SNPs that SUMMIT's `--max-chisq auto` rule would
remove from any one, keeps the SNPs present in every file, and writes the
results to `DIR/sumstats/`. Every fit then uses the same SNPs, which the
jackknife alignment in `collect` needs. `--window-kb` also removes SNPs near
the removed ones. `DIR/common_snps.tsv` gives the counts per phenotype.

Each line of `DIR/commands.sh` is one SUMMIT fit,

```text
summit --rg A.sumstat,B.sumstat --ldscores LD --pheno-rg A.pheno.tsv,B.pheno.tsv \
  --pheno-rg-cov covar.tsv,covar.tsv --njack 200 --rg-se-method jackknife --write-jack \
  --keep-ambiguous --max-chisq auto --num-threads 1 --out DIR/fits/A.B
```

with the self-pairs (A with A) included, which give the diagonal on the same
scale as the other entries. All phenotypes come from one GWAS sample, so the
sample-overlap correction uses the phenotype and covariate files
(`--pheno-rg`, `--pheno-rg-cov`; see
[Heritability and genetic correlation](Heritability-and-genetic-correlation.md)),
and strand-ambiguous SNPs are kept (`--drop-ambiguous` to leave them out).
`--pairs ref` fits only the self-pairs and the pairs that involve `z` or a
partner. That is enough for the one-factor tests, the partner statistics and
H, T, `rg` and `proj` of the profile, but S, R, `qspread`, `beyond` and
`structure` need all pairs.

**Partners.** `--partners FILE` adds other phenotypes, for example the `z` of
a second trait, each paired with every phenotype of the trait. The table has
the columns `phenotype`, `sumstats`, `pheno`, `covar` and optionally
`cov_rank`. In this version of SUMMIT the overlap correction needs the two
covariate files of a pair to have the same column names (other column sets
stop with a `KeyError`), and the two phenotype files must share people.

## The matrix

`collect` reads `<pheno1>.<pheno2>.log` and `.rg.jack` of every pair and
writes `PREFIX.gmat.npz` with

| Key | Contents |
|---|---|
| `names` | the 11 phenotypes in the order above, then the partners |
| `comps` | the variance components of the fits (`total`, or one per annotation) |
| `G` | genetic covariances γ_g, components × p × p |
| `Gr` | delete-one-block jackknife replicates, components × blocks × p × p |
| `cov` | sample-overlap covariance of each pair |
| `se_summit` | SUMMIT's standard error of each entry |
| `n_snps` | SNPs in the fits |

The diagonal is the genetic covariance of a phenotype with itself, which
equals its heritability times a factor close to 1, so all entries are on one
scale. `PREFIX.pairs.tsv` lists every pair with its log quantities.

The matrix is written only if every check passes. Every pair needs a log, a
jackknife file with the expected blocks, the same SNP count, the same
strand-ambiguous setting, and an overlap correction from the phenotype files.
The genetic correlations recomputed from the matrix and its replicates must
agree with SUMMIT's jackknife file (within 1e-6), the heritability from each
self-pair with the logged one (1e-4 relative), and the recomputed jackknife
SEs with SUMMIT's (1e-3 relative). Otherwise an
older matrix is renamed `PREFIX.gmat.failed_check` and the command returns 1.

## Statistics

Write G_ij for the genetic covariance of phenotypes i and j, and z for the
rank-normal score. Every statistic is a function of the matrix, and its
standard error is the delete-one-block jackknife over the aligned replicates.
`report` writes one table per kind of statistic, `PREFIX.<kind>.tsv`.

**One-factor tests (`per_phenotype`, `omnibus`).** The genetic variance of
phenotype i left after removing the genetics of z is

```math
P_i = G_{ii} - G_{iz}^2 / G_{zz}.
```

It is zero when one index explains all genetic covariance with z. The
per-phenotype table gives P_i, its SE and z score, the genetic correlation
`rg_ref` with z, and `frac_off` = 1 − rg². The omnibus tests sum the z
scores of P_i over a set of phenotypes, with weights fixed at the full-data
SEs and a jackknife SE of the sum. The sets are `ind7` (the seven
indicators), `tails4` (the 1% and 5% tails), `hermite2` (`hz2`, `hz3`) and
`all10` (all phenotypes other than z). The tests are one-sided.

**Beyond level and spread (`beyond`).** The same remainder after removing
both z and hz2, P_i|R = G_ii − g_iR G_RR⁻¹ g_Ri, and after removing z, hz2 and
hz3, with omnibus tests over the indicators and the tails. A positive
remainder is genetic signal that neither the level nor the spread carries.
The column `ref_last_z` is the z score of the last removed phenotype after the
earlier ones. Read these rows only when it is clearly positive; otherwise
G_RR is close to singular and the remainder is not defined.

**Structure (`structure`).** Partial genetic covariances and correlations
between pairs of phenotypes after removing z, for example `lo05` with `hi05`.
A genetic effect on spread moves people into both tails, so it gives the low
and high indicators a positive partial correlation, while an effect confined
to one tail does not.

**Partners (`partners`).** For each partner q, the genetic correlation of
every phenotype with q and the departure from what the level predicts,
D = rg(i, q) − rg(i, z) rg(z, q), with its covariance form Q = G_iq − G_iz G_zq /
G_zz and the z score of Q.

**Liability-scale profile (`cutoffs`).** For an indicator at fraction K,
c = K(1 − K)/φ(Φ⁻¹(K))² converts its heritability to the liability scale.
At each cut-off we report

| Column | Definition | Meaning |
|---|---|---|
| `H` | c G_ii / G_zz | liability-scale heritability of the cut-off relative to that of z |
| `T` | c G_iz² / G_zz² | the part of H carried by the genetics of z (T = H rg²) |
| `S` | c q² / (P_s G_zz) | the further part carried by the genetics of spread, q = G_is − G_iz G_sz / G_zz, P_s the spread variance of `hz2` beyond z |
| `R` | H − T − S | the remainder |
| `rg` | ± G_iz / √(G_ii G_zz) | genetic correlation of the cut-off with z, signed + at both ends |
| `proj` | ± √c G_iz / G_zz | liability-scale effect of the genetics of z on the cut-off, per unit on z |
| `qlevel`, `qspread` | | shift of the quantile per genetic SD of level and of spread |
| `shortfall` | 1 − `proj` | |

with `_se` columns for the jackknife SEs and `_bc` columns for the
jackknife bias-corrected H, T, S and R. When one genetic index acts, T = H
and S = R = 0 at every cut-off. If in addition the liability (the genetic
index plus the rest) is normal and effects are small, H, T, `rg` and `proj`
are all close to 1.

**Pooled over traits (`--pool`, `pooled`).** H, T, S and R averaged over
traits with weights equal to the heritability of z, using the bias-corrected
values. S counts only for traits with heritable spread (one-sided P below
`--spread-alpha` for the spread variance); elsewhere S = 0 and H − T is
counted as R. `*_jse` are jackknife SEs of the pooled ratio with the traits
taken as given. With `--groups` (a table with the columns `trait` and
`group`), 95% intervals resample the groups of similar traits `--n-boot`
times. At the 1% and 5% cut-offs with T < 1 the table also reports
`share_h2` = log H / log T. Because log T = log H + log rg², this is the share
of the lost squared accuracy of a perfect score for z that comes from lower
heritability at the cut-off rather than from genetic effects that differ from
those of the level. `share_h2_first` = (1 − H)/(1 − T) and `share_h2_last` =
rg²(1 − H)/(1 − T) are the two ordered splits of 1 − T, and `shortfall` =
1 − √T. `rg_pooled` = √(T/H).

## Caveats

- **Rank within groups that differ in spread.** If two groups, such as men
  and women, differ in the mean or spread of the trait and are ranked
  together, a tail indicator partly records group membership, and the
  relation between the indicator and the genetic index differs between
  groups. This adds spurious dimensions to the matrix even when one index acts
  within every group. Rank within such groups (`--group`) and within age.
- **Power beyond level and spread.** The tests beyond z and hz2 have little
  power against a threshold-type third component, for example genetic
  effects that act only in the few per cent of people beyond a high
  threshold. A null result means that nothing further was detected, not that
  nothing further exists.
- **A genetic correlation describes a cut-off in the population.** A
  correlation of the 1% indicator with z below 1 says that the genetic
  variation in who falls beyond the cut-off is not the same as the genetic
  variation of the level, across people. It does not say that a given
  person's position in the tail has a different genetic cause.
- **Liability scale.** The conversion c assumes a normal liability with a
  threshold at the cut-off and small effects, as for an unascertained binary
  trait with prevalence K. When the liability is not normal, H and `proj` can
  differ from 1 at the extremes with one genetic index. The one-factor tests
  and the equality T = H do not depend on this assumption.
- **Strata and covariates.** Ranks are within strata, so the indicators refer
  to the distribution within a stratum. Under the scale-free definition the
  phenotypes do not depend on any increasing transformation of the trait,
  while the GWAS covariates still adjust each phenotype linearly.

## Python API

```python
from summit.quantile.matrix import load_matrix
from summit.quantile.stats import analyze, pool

m = load_matrix("matrices/ldl.gmat.npz")
res = analyze(m)                      # dict of lists of rows, one list per table
rows = pool([res, analyze(load_matrix("matrices/bmi.gmat.npz"))])
```

`summit.quantile.phenotypes` has the rank functions
(`rank_phenotypes`, `scale_free_phenotypes`, `residual_phenotypes`),
`summit.quantile.plan` the SNP set and commands, and `summit.quantile.stats`
the single statistics (`onefactor`, `partial_matrix`, `beyond`, `parts`,
`liab_conv`).
