# Quantile genetics

The keyword `quantile` estimates the genetic covariance among functions of
the rank of one trait, such as the indicators of being in the lowest 1% or the
highest 5%. It then tests whether one genetic index explains all of it. A
genetic index here is one weighted sum of genotypes. When genetic variants
only move people up or down the distribution of a trait, every rank function
is genetically a function of the same index. The genetic covariance matrix of
the rank functions then has rank one. Genetic effects on the spread of the
trait, or effects that act only in one tail, add further dimensions. The
genetic correlation between the indicator of a cut-off and the trait also
determines how well a perfect polygenic score for the trait ranks people at
that cut-off.

The analysis has four steps, and the status of all of them is validated
([status](Home.md#keywords-options-and-status)).

| Command | Output |
|---|---|
| `summit sumstats quantile` | the 11 rank functions of a trait and their GWAS, in one pass over the genotypes |
| `summit fit quantile` | one SNP set for all summary statistics, and one genetic-correlation command per pair of rank functions, which you then run |
| `summit fit quantile --step collect` | the genetic covariance matrix of the rank functions, with aligned jackknife replicates |
| `summit report quantile` | the tests and the liability-scale profile across cut-offs ([Statistics](#statistics)) |

SUMMIT refuses `quantile` together with `binary`, because ranks of a 0/1
trait are not defined.

## Workflow

```bash
# LD scores of a reference panel, made once (see LD scores)
summit ldscore --geno ref --out ld/ref

# the rank functions of LDL and their summary statistics
summit sumstats quantile --geno cohort --pheno traits.tsv --trait ldl \
  --age age --group sex --covar covar.tsv --out gwas/ldl

# one SNP set and one genetic-correlation command per pair
summit fit quantile --sumstats gwas/ldl.sumstats --pheno gwas/ldl.phenotypes \
  --covar covar.tsv --ldscores ld/ref --out plan/ldl

# the 66 fits (independent single-thread jobs; a scheduler array works well)
bash plan/ldl/commands.sh

# the matrix
summit fit quantile --step collect --trait ldl --fits plan/ldl/fits --out matrices/ldl

# the tests and the liability-scale profile
summit report quantile --matrix matrices/ldl.gmat.npz --out results/ldl
```

`traits.tsv` holds `FID`, `IID`, the trait and the columns named by `--age`
and `--group`. `covar.tsv` holds `FID`, `IID` and the GWAS covariates.
`summit sumstats quantile` reads genotypes, phenotypes and covariates. The
plan and the 66 fits read the participant-level phenotype files
`gwas/ldl.phenotypes.*` for the sample-overlap correction. Run them on the
machine that holds the data. `collect` and `report` read only the fits and the
matrix, which hold aggregate statistics. With related people in the sample,
give `summit sumstats quantile` the option `--pairs`, and the plan passes the
related pairs' terms to every fit ([Related
individuals](Related-individuals.md)). [LD scores](LD-scores.md) describes the
reference LD scores, and `--annot` passes an annotation of them to every fit.

## Rank-function phenotypes

SUMMIT computes 11 phenotypes for each trait, named `<trait>_<suffix>`.

| Suffix | Definition |
|---|---|
| `z` | rank-based inverse normal score Φ⁻¹((rank − 0.5)/n) |
| `lo01`, `lo05`, `lo20` | 1 if the rank is in the lowest 1%, 5% or 20% |
| `hi50`, `hi20`, `hi05`, `hi01` | 1 if the rank is in the highest 50%, 20%, 5% or 1% |
| `hz2` | (z² − 1)/√2, the normalized second Hermite polynomial of z, which measures spread |
| `hz3` | (z³ − 3z)/√6, the normalized third Hermite polynomial of z |
| `expz` | exp(z), which gives most weight to the upper tail |

Here Φ is the standard normal distribution function. z measures the level of
the trait and `hz2` its spread. `expz` enters only the omnibus test `all10`
below. Ranks and n are computed within strata. The GWAS of the indicator of
the lowest fraction τ is, up to a constant, the score test of a quantile
regression at τ. With ranks within strata, the quantile is therefore a
conditional quantile given the stratum. Two definitions of the rank are
available.

- **Scale-free** (default). Ranks of the raw trait within strata, with ties
  ordered at random by a stream seeded from `--seed` and the trait name. The
  phenotypes are then the same for any increasing transformation of the
  trait, and covariates enter only through the GWAS. With `--age` the strata
  are single years of age within each group given by `--group`, for example
  sex. Years at either end of the age range are pooled until each group has
  at least 2,000 people in the pooled bin. If a year then holds fewer than
  1,000 people of a group, years are instead merged in order from the
  youngest until every bin holds at least 2,000 people of each group. A short
  last bin joins the one before it.
- **Residual** (`--definition residual`). Average ranks of the least-squares
  residual of the trait on the covariates of `--covar`, within groups by age
  band (`--age-edges`, default 45, 50, 55, 60 and 65).

`--age` and `--group` name columns of the `--pheno` table, and `--group` may
list several columns. With `--group` alone, people are ranked within groups
over all ages. With `--age` alone, the strata are the age bins of one group.
Without either, all people are ranked together. Every stratum needs at least
1,000 people. A 1% tail then holds at least 10.

The ranks are computed among all people in `--pheno` who have the trait, the
strata variables and complete covariates. SUMMIT refuses `--keep` with
`summit sumstats quantile`, because it would restrict the GWAS and leave the
ranks unchanged. To analyze a subset, give a `--pheno` table that holds only
those people.

`summit sumstats quantile --out PREFIX` writes these files.

| File | Contents |
|---|---|
| `PREFIX.phenotypes.pheno.tsv` | all 11 phenotypes (participant-level) |
| `PREFIX.phenotypes.<phenotype>.pheno.tsv` | one file per phenotype, for the sample-overlap correction (participant-level) |
| `PREFIX.phenotypes.summary.tsv` | sizes of the strata, pooled end years, raw-value ties and the number of people beyond each cut-off |
| `PREFIX.sumstats/` | linear-regression summary statistics of the 11 phenotypes, aggregate only ([Summary statistics](Summary-statistics.md)) |
| `PREFIX.log`, `PREFIX.phenotypes.log`, `PREFIX.run.json` | logs and the run record |

In `PREFIX.phenotypes.pheno.tsv` the indicators are coded 0.25 and 1.25.
Other GWAS programs such as plink2 then treat them as quantitative. The
coding changes the intercept only.

To run the GWAS in another program, compute only the phenotypes with the
command of the previous form ([Previous commands](Previous-commands.md)). It
accepts the same `--pheno`, `--trait`, `--age`, `--group`, `--covar` and
`--seed` as `summit sumstats quantile`.

```bash
summit quantile phenotypes --pheno traits.tsv --trait ldl \
  --age age --group sex --covar covar.tsv --out gwas/ldl.phenotypes
```

Run the GWAS of the 11 columns of `gwas/ldl.phenotypes.pheno.tsv` with the
covariates of `covar.tsv`, and save one table per phenotype with the columns
`SNP CHR BP A1 A2 N BETA SE` ([Input
files](Input-files.md#gwas-summary-statistics)). Give them to
`summit fit quantile` as a path with `{phenotype}` together with `--trait`,
for example `--sumstats 'gwas/{phenotype}.sumstats' --trait ldl`. The plan
also requires `--pheno gwas/ldl.phenotypes` and the GWAS covariates
`--covar covar.tsv` for the sample-overlap correction.

## Planning the fits

`summit fit quantile --out PLAN` reads the 11 summary statistics and any
partners (below), and writes its files to the directory PLAN. The
`--max-chisq auto` rule removes SNPs with χ² above the larger of 80 and 0.001
N. The plan finds every SNP that this rule would remove from any one file and
removes these SNPs from all files. It then keeps the SNPs present in every
file and writes the results to `PLAN/sumstats/`. The jackknife alignment in
`collect` needs every fit to use the same SNPs. `--window-kb` (default 0) also
removes SNPs within that distance of a removed SNP. `PLAN/common_snps.tsv`
lists the counts per phenotype. `--cov-rank` sets the number of GWAS
covariates other than the intercept for the χ² rule, by default the number of
`--covar` columns.

Each line of `PLAN/commands.sh` is one SUMMIT genetic-correlation fit, such as

```text
summit --rg A.sumstat,B.sumstat --ldscores LD --pheno-rg A.pheno.tsv,B.pheno.tsv \
  --pheno-rg-cov covar.tsv,covar.tsv --njack 200 --rg-se-method jackknife --write-jack \
  --keep-ambiguous --max-chisq auto --num-threads 1 --out PLAN/fits/A.B
```

The generated commands use the previous form of the command line ([Previous
commands](Previous-commands.md)). `--rg-se-method jackknife` computes the
standard error of the genetic correlation with the jackknife, and
`--write-jack` writes the jackknife replicates `PLAN/fits/A.B.rg.jack` that
`collect` reads. The self-pairs (A with A) are included and give the diagonal
on the same scale as the other entries. All phenotypes come from one GWAS
sample. The fits therefore correct for sample overlap with the phenotype and
covariate files (`--pheno-rg`, `--pheno-rg-cov`; see [Heritability and genetic
correlation](Heritability-and-genetic-correlation.md)). They keep
strand-ambiguous SNPs, and `--drop-ambiguous` leaves them out. `--summit PATH`
writes another SUMMIT executable into the commands.

`--pairs all` (the default) fits every pair. `--pairs ref` fits only the
self-pairs and the pairs that involve `z` or a partner, 21 fits instead of 66
for a trait without partners. These fits are sufficient for the one-factor
tests, the partner statistics and H, T, `rg` and `proj` of the profile. S, R,
`qspread`, `beyond` and `structure` need all pairs. The
[Statistics](#statistics) section defines these quantities. Give `collect` the
same `--pairs`, `--njack` and `--drop-ambiguous` settings as the plan.

**Partners.** `--partners FILE` adds other phenotypes, for example the `z` of
a second trait, each paired with every phenotype of the trait. The file is a
tab-separated table with one row per partner.

```text
phenotype  sumstats                 pheno                                covar
bmi_z      gwas/bmi.sumstats:bmi_z  gwas/bmi.phenotypes.bmi_z.pheno.tsv  covar.tsv
```

`phenotype` names the partner. `sumstats` is a SUMMIT summary-statistics
reference `PREFIX.sumstats:TRAIT` or a file in the format above. `pheno` is
the partner's phenotype file for the sample-overlap correction, here the one
that `summit sumstats quantile --trait bmi --out gwas/bmi` writes. `covar`
holds the partner's GWAS covariates, and an optional column `cov_rank` gives
their number other than the intercept. The overlap correction needs the two
covariate files of a pair to have the same column names. A different column
set stops the fit with a `KeyError`. The phenotype file of a partner must also
have at least one person in common with those of the trait. `collect` needs
the partner names, comma-separated, in `--partners`, for example
`--partners bmi_z`. Without them, it writes the matrix of the trait's own
phenotypes only.

## The matrix

`collect` reads `<pheno1>.<pheno2>.log` and `.rg.jack` of every pair and
writes `PREFIX.gmat.npz`. Below, p counts the 11 phenotypes and the partners.

| Key | Contents |
|---|---|
| `names` | the 11 phenotypes in the order above, then the partners |
| `comps` | the variance components of the fits (`total`, or one per annotation) |
| `G` | genetic covariances, components × p × p |
| `Gr` | delete-one-block jackknife replicates, components × blocks × p × p |
| `cov` | sample-overlap covariance of each pair |
| `se_summit` | SUMMIT's standard error of each entry |
| `n_snps` | SNPs in the fits |

The diagonal entry of a phenotype is its genetic covariance with itself,
estimated by the genetic-covariance equations of its self-pair fit. It differs
slightly from the heritability that the same fit reports. The log prints their
ratio as the genetic correlation of the self-pair, and a value near 1 is
expected. Because every entry is estimated by the covariance equations, the
diagonal and the other entries are on one scale. `PREFIX.pairs.tsv` lists
every pair with the quantities read from its fit log.

`collect` writes the matrix only when the pair fits agree with each other.
Every pair needs a log, a jackknife file with the expected blocks, the same
SNP count, the same strand-ambiguous setting, and an overlap correction from
the phenotype files. The genetic correlations recomputed from the matrix and
its replicates must agree with SUMMIT's jackknife file (within 1e-6). The
heritability from each self-pair must agree with the logged one (1e-4
relative), and the recomputed jackknife standard errors with SUMMIT's (1e-5
relative, about the six digits of the log). The standard errors are recomputed
with SUMMIT's jackknife, which weights each block by its number of SNPs. When
a test fails, `collect` writes no matrix. It renames any earlier
`PREFIX.gmat.npz` to `PREFIX.gmat.failed_check` and exits with status 1.

[Propagate](Propagate.md) predicts this matrix from a fitted G×E model or a
genetic covariance matrix of the traits, and compares the prediction with the
measured matrix.

## Statistics

Write G_ij for the genetic covariance of phenotypes i and j, z for the
rank-normal phenotype and s for the spread phenotype `hz2`. Every statistic
is a function of the matrix, and its standard error (SE) is the
delete-one-block jackknife over the aligned replicates, with each block
weighted by its number of SNPs as in SUMMIT's genetic correlations. `summit report
quantile --out PREFIX` writes one table per kind of statistic,
`PREFIX.<kind>.tsv`, and a log.

**One-factor tests (`per_phenotype`, `omnibus`).** The genetic variance of
phenotype i left after removing the genetics of z is

```math
P_i = G_{ii} - G_{iz}^2 / G_{zz} = G_{ii}\,(1 - r_{iz}^2),
```

where r_iz is the genetic correlation of i with z. P_i is zero when this
correlation is ±1. The per-phenotype table gives P_i, its standard error, the
ratio P_i/SE (column `P_z`), the genetic correlation `rg_ref` with z, and
`frac_off` = 1 − r_iz². An omnibus test over a set A of phenotypes uses the
sum of these ratios, with the standard errors fixed at their full-data values,

```math
U_A = \sum_{i \in A} P_i / \mathrm{SE}(P_i), \qquad Z_A = U_A / \mathrm{SE}_{\mathrm{jack}}(U_A),
```

where the jackknife standard error comes from the same sum over the
replicates. The sets are `ind7` (the seven indicators), `tails4` (the 1% and
5% tails), `hermite2` (`hz2`, `hz3`) and `all10` (all phenotypes other than
z). The tests are one-sided, and the omnibus table gives Z_A and its P value
for each set.

**Beyond level and spread (`beyond`).** For a set B of removed phenotypes,
the remaining genetic variance of phenotype i is

```math
P_{i \mid B} = G_{ii} - g_{iB}\, G_{BB}^{-1}\, g_{Bi},
```

where g_iB holds the genetic covariances of i with the phenotypes in B and
G_BB is their genetic covariance matrix. The table gives P_i|B for B = (z,
`hz2`) and B = (z, `hz2`, `hz3`), with omnibus tests over the indicators and
the tails. A positive remainder is genetic variance that neither the level nor
the spread explains. The column `ref_last_z` is the ratio of the remaining
genetic variance of the last phenotype in B, after the earlier ones, to its
standard error. Interpret these rows only when `ref_last_z` is clearly
positive, for example above 1.64, a one-sided P below 0.05. Otherwise G_BB is
close to singular and the remainder is not defined.

**Structure (`structure`).** The table gives partial genetic covariances and
correlations between pairs of phenotypes after removing z, for example `lo05`
with `hi05`. A genetic effect on spread moves people into both tails, and the
partial correlation between the low and high indicators is then positive. An
effect confined to one tail does not produce this correlation.

**Partners (`partners`).** For each partner w, the table gives the genetic
correlation of every phenotype with w and the departure from what the level
predicts, D = rg(i, w) − rg(i, z) rg(z, w). It also gives the covariance form
`Q` = G_iw − G_iz G_zw / G_zz and its ratio to its standard error (`Q_z`).

**Liability-scale profile (`cutoffs`).** For an indicator at fraction K,
c = K(1 − K)/φ(Φ⁻¹(K))² converts its heritability to the liability scale,
where φ is the standard normal density. Write
q_i = G_is − G_iz G_sz / G_zz for the genetic covariance of the indicator
with the spread after removing z, and P_s = G_ss − G_sz² / G_zz for the
genetic variance of the spread beyond z. The table has one row per cut-off.

| Column | Definition | Meaning |
|---|---|---|
| `H` | c G_ii / G_zz | liability-scale heritability of the cut-off relative to that of z |
| `T` | c G_iz² / G_zz² | the part of H explained by the genetics of z (T = H rg²) |
| `S` | c q_i² / (P_s G_zz) | the further part explained by the genetics of the spread |
| `R` | H − T − S | the remainder |
| `rg` | ± G_iz / √(G_ii G_zz) | genetic correlation of the cut-off with z, signed + at both ends |
| `proj` | ± √c G_iz / G_zz | mean genetic level of z beyond the cut-off, relative to its value under one normal liability; equal to √T up to sign |
| `qlevel` | ± √c G_iz / √G_zz | shift of the cut-off on the liability scale per genetic SD of z |
| `qspread` | ± √c q_i / √P_s | shift of the cut-off on the liability scale per genetic SD of the spread beyond z |
| `shortfall` | 1 − `proj` | the fraction by which that mean genetic level falls short |

The sign ± is − for the `lo` indicators and + for the `hi` indicators. With
this sign, `rg` and `proj` are positive at both ends when the genetics of z
move people toward the cut-off, the usual case. `proj` then equals +√T, and
`shortfall` is 1 − √T.

T is also the squared accuracy at the cut-off of a perfect polygenic score for
z, on the liability scale, relative to its squared accuracy for z itself. Here
a perfect score is the genetic value of z. The loss 1 − T comes from lower
heritability at the cut-off (H below 1) and from a genetic correlation with z
below 1 (T = H rg²). The `_se` columns hold the jackknife standard errors and
the `_bc` columns the jackknife bias-corrected H, T, S and R. When one genetic
index acts, T = H and S = R = 0 at every cut-off. If in addition the liability
(the genetic index plus the rest) is normal and effects are small, H, T, `rg`
and `proj` are all close to 1.

**Pooled over traits (`--pool`, `pooled`).** H, T, S and R are averaged over
traits with weights equal to the heritability of z, using the bias-corrected
values. S is included only for traits whose spread is heritable, with a
one-sided P value for P_s below `--spread-alpha` (default 0.05). For the other
traits S = 0 and H − T is counted as R.

```bash
summit report quantile --matrix matrices/ldl.gmat.npz matrices/bmi.gmat.npz \
  --pool --groups groups.tsv --out results/pooled
```

The pooled rows are in `results/pooled.pooled.tsv`, one per cut-off. The
`*_jse` columns are jackknife standard errors of each pooled quantity, with
the traits held fixed. `--groups` names a table with the columns `trait` and
`group`, which assigns similar traits to one group. The 95% confidence
intervals `*_lo` and `*_hi` are then computed by resampling the groups
`--n-boot` times (default 10,000), and `n_groups` counts them. At the 1% and
5% cut-offs with T < 1, the pooled table also has these columns.

| Column | Definition | Meaning |
|---|---|---|
| `share_h2` | log H / log T | share of the loss 1 − T in the squared accuracy of a perfect score for z that comes from lower heritability at the cut-off (log T = log H + log rg²) |
| `share_h2_first` | (1 − H)/(1 − T) | the same share when the loss 1 − T is split with lower heritability counted first |
| `share_h2_last` | rg²(1 − H)/(1 − T) | the same share when lower heritability is counted last |
| `shortfall` | 1 − √T | the `shortfall` of the profile, computed from the pooled T |

The rest of the lost accuracy comes from genetic effects that differ from
those of the level. The pooled table gives at every cut-off `rg_pooled` =
√(T/H), the genetic correlation implied by the pooled H and T.

## Caveats

- **Ranking groups that differ in spread.** If two groups, such as men and
  women, differ in the mean or spread of the trait and are ranked together,
  a tail indicator partly records group membership. The relation between the
  indicator and the genetic index then differs between groups. This adds
  spurious dimensions to the matrix even when one index acts within every
  group. Rank within such groups (`--group`) and within age.
- **Power beyond level and spread.** The tests beyond z and `hz2` have little
  power against a threshold-type third component, for example genetic effects
  that act only in the few percent of people beyond a high threshold. A null
  result means only that no further component was detected.
- **Interpretation of a genetic correlation.** A genetic correlation below 1
  between the 1% indicator and z means that, across people, the genetic
  variation in who falls beyond the cut-off differs from the genetic variation
  of the level. The correlation describes the population and does not identify
  the causes of one person's position in the tail.
- **Liability scale.** The conversion c assumes a normal liability with a
  threshold at the cut-off and small effects, as for an unascertained binary
  trait with prevalence K. When the liability is not normal, H and `proj` can
  differ from 1 at the extremes with one genetic index. The one-factor tests
  and the equality T = H do not depend on this assumption.
- **Strata and covariates.** Ranks are within strata, and the indicators
  refer to the distribution within a stratum. The GWAS covariates adjust each
  phenotype linearly, also under the scale-free definition.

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
