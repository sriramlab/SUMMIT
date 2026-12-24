# `summit report`

`summit report` reads only SUMMIT output files. Given an output, it describes what
made it and checks that it is complete. It also estimates functions of the
parameters of a fit with their standard errors, and checks whether a file can be
released under a minimum count of people. With the keyword `quantile` it tests
whether genetic effects differ across the quantiles of a trait, from the matrix
that `summit fit quantile --step collect` writes.

| Form | Reads | Status |
|---|---|---|
| `summit report FILE` | a `PREFIX.sumstats` directory, a run record `OUT.run.json`, a model file `OUT.model.npz` or a fit that reads as one, polygenic-score weights from `summit pgs`, G×E LD scores of several contexts, the `direction.json` of `summit epistasis --step train-direction`, the PREFIX of a GWAS run in parts, or the directory of a run with `--each` | validated |
| `summit report FILE --function NAME=EXPR` | a model file, or a fit that reads as one | validated |
| `summit report FILE --release-check` | any file that `summit report FILE` reads | validated |
| `summit report quantile` | the genetic covariance matrix of the rank-based phenotypes of a trait, from `summit fit quantile --step collect` | validated |

## Summary statistics

```bash
summit report gwas/traits.sumstats
```

For the synthetic data of the [Quick start](Quick-start.md) this prints the lines
below. The schema number identifies the layout of the directory.

```text
gwas/traits.sumstats: summary statistics (schema 1), aggregate statistics only
made by summit 1.1.0: summit sumstats, 2026-12-18T23:09:24+00:00
status: validated
genotypes: 2048 variants; 512 samples in the files, 512 analyzed
covariates: cov1, cov2
traits:
  name                 model             N    cases  controls  variants  covariates left out
  trait_a              linear          512                         2048  -
  trait_b              linear          512                         2048  -
overlapping covariance of each trait pair, which summit fit uses for genetic correlation (1 pair(s)):
  trait 1              trait 2                      c    N both
  trait_a              trait_b                 1.0000       512
check: 6 arrays and variants.tsv present with the expected shapes
```

The overlap table gives, for each pair of traits, the stored overlapping covariance
c ([`summit fit`](Heritability-and-genetic-correlation.md#genetic-correlation)) and
the number of people with both traits. Here c is 1 because the two traits are
identical copies. The table shows at most 20 pairs.

For binary traits the table also gives the numbers of cases and controls, and a
line gives the saddlepoint and Firth settings with the number of Firth fits. `--json`
prints the same description as JSON, with every pair under `overlaps`. When an array is missing or has the wrong
shape, the command lists the problem and exits with status 1.

## Run records

Every command writes a run record `OUT.run.json`. When the output is a directory,
as with `summit fit --matrix`, the record sits next to it. The record holds the
command, keywords, step, status, the equivalent older command lines, the software
version, the date, the run time and whether the output is aggregate or
participant-level. `summit report OUT.run.json` prints it.

## Model files

A model file `OUT.model.npz` holds the estimates of one fit, its delete-one-block
jackknife replicates, the weight of each block and, by name, the covariance
terms that the fit adds to its jackknife, such as the between-block,
person-level and random-vector terms of a G×E fit. Files with added terms
other than the between-block one use schema 2; SUMMIT reads both schemas. The
record of the fit says how its replicates were normalized
(`deleted_gram_normalization`). Model files of SUMMIT-GxE fits made before 19
December 2026 carry replicates normalized the earlier way, whose standard errors
are about 0.5% smaller with 200 equal blocks. It names every
parameter and arranges some of them in groups, such as the matrix Ω of a G×E
fit. It holds counts of people and no value of any person. `summit fit gxe
--write-model` writes one for a G×E fit
([G×E models](GxE-models.md#the-fit-summit-fit-gxe)), `summit fit --matrix --write-model`
one for the genetic covariance matrix of several traits, `summit fit longitudinal` one for the
level and change of a trait ([Longitudinal traits](Longitudinal-traits.md)), and `write_model` in
`summit.context.model` writes one for a SUMMIT-GxE fit
([Propagate](Propagate.md)).

`summit report` also reads as models the files that hold a fit's replicates. These
are the replicate dumps `OUT.TRAIT.jack` and `OUT.rg.jack` of `summit fit
--write-jack`, `OUT.gxe.fit.json` of `summit fit gxe`, the matrices `OUT.gmat.npz`
of `summit fit quantile --step collect`, and SUMMIT-GxE `fit.npz` files saved by
earlier versions of the Propagate page. A replicate dump does not record the
sizes of its blocks. SUMMIT rebuilds them from the log of the fit when the fit
used contiguous blocks of equal SNP counts, and uses them only when they
reproduce the standard error the fit reported. Otherwise it refuses the dump.

With the data of the [Quick start](Quick-start.md), `summit fit --sumstats
data/trait_a.sumstats --ldscores ld/small --write-jack --out fits/trait_a`
writes the dump `fits/trait_a.trait_a.jack`, and `summit report
fits/trait_a.trait_a.jack` prints

```text
fits/trait_a.trait_a.jack: model, aggregate statistics only, read as a model from an h2 replicate dump
made by summit fit
status: validated
made from: h2 replicate dump fits/trait_a.trait_a.jack
traits: trait_a
sample: n_scale 509, n_snps 2048
jackknife: 200 blocks (contiguous, equal SNP counts), weights from block sizes; sizes from the fit's log (contiguous blocks of equal SNP counts), which reproduce the SE in fits/trait_a.results.tsv; effective number of blocks 199.7
blocks pair with another model's: never (the SNP axis of the blocks is not recorded)
between-block covariance: none
groups (use as NAME[label, ...] in --function):
  h2                   1 x 1        trait x trait  genetic covariance (total)
parameters: 5
  name                                 estimate se (jackknife)
  sigma_g_0                            0.408437       0.147965
  sigma_e                              0.591563       0.147965
  sum_g                                0.408437       0.147965
  h2_cat_0                             0.408437       0.147965
  total_h2                             0.408437       0.147965
note: total_h2 is the heritability; h2_cat_k is the heritability of SNP class k
```

The effective number of blocks is 1/Σw², with w the block weights. It equals the
number of blocks when the blocks are of equal size. The weights are the SNP
counts of the blocks, as in the fits themselves; for a G×E fit they come from
the fit's `jackknife_block_sizes`, and a fit file written before SUMMIT recorded
them gives equal weights, with a note.

## Functions of parameters

`--function NAME=EXPR` estimates a function of a model's parameters with its
standard error, a P value against zero and a 95% interval. An expression holds
numbers, parameter names, elements of groups, `+ - * / **`, parentheses, unary
minus and the functions `sqrt`, `log`, `exp` and `abs`. An element of a group
is written with its labels, as `omega['age', 'age']`, or with its positions
counted from 0, as `omega[1, 1]`. `--function` can be repeated, and `--out
PREFIX` also writes the table to `PREFIX.functions.tsv`.

```bash
summit report fits/trait_a.trait_a.jack --function h2=total_h2 --function "h2_log=log(total_h2)"
```

```text
functions of fits/trait_a.trait_a.jack (95% intervals from Student t with the degrees of freedom shown)
  name                     estimate           se   n_eff      df          P  95% interval
  h2                       0.408437     0.147965   199.7   198.7 0.00631411  0.116654 to 0.70022
  h2_log                  -0.895417     0.366893   199.7   198.7  0.0155419  -1.61892 to -0.171912
h2 = total_h2; jackknife blocks: one fit
h2_log = log(total_h2); jackknife blocks: one fit
```

The function is computed on the estimates and again on every jackknife
replicate, and its variance is the delete-one jackknife over the model's blocks,
weighted by block size. When the model holds added covariance terms C, such as
the between-block, person-level and random-vector terms of a G×E fit, the
variance also includes gᵀCg for each of them, where g is the gradient of the
function in the model's parameters. The model lists them under `also added to
the jackknife`, and its standard errors are then labelled `se (jackknife +
added)`. The P value and the interval use Student t with one degree
of freedom fewer than the effective number of blocks.

`--model LABEL=PATH` adds a further model, whose parameters an expression names
as `LABEL.NAME`. For example, `--model men=fits/men.jack --model
women=fits/women.jack --function "diff=men.total_h2 - women.total_h2"` compares
two heritabilities. Two models pair their replicates block by block when they
are the same file, or when both record the same blocks over the same SNPs. Model
files record their SNPs only when written from Python with `snp_axis`, so models
from different runs are otherwise taken as independent fits. Their jackknife
variances then add, the degrees of freedom follow Welch and Satterthwaite, and
the output says that the SE assumes independent fits. Fits of overlapping people
are correlated, and for them that SE can be too large or too small.

## Release check

`--release-check` checks whether an aggregate file shows any count of people from
1 to below `--min-count` (default 20). It lists the count fields below the
minimum, such as the people of a trait, cases, controls and the people in both
traits of a pair. For summary statistics it also counts, per trait, the variants
whose minor-allele count 2N·min(f, 1 − f) is from 1 to below the minimum, since
the allele frequency and N of such a variant give its allele count. The check
prints counts only.

```bash
summit report gwas/traits.sumstats --release-check --min-count 20
```

The command exits with status 0 when nothing is flagged and 1 when something is.
It refuses files with data on people, which are PLINK and BGEN genotype and
sample files, score files, principal-component files, KING lists, G×E
references written with `mode="composable"`, which store values of each person
([Multiple environments](Multiple-environments.md#transferring-the-reference-to-the-traits-people)),
and the epistasis files with one row per person, which are the training list
`training_samples.tsv` of a direction, `cohort-reference.npz` and
`training-covariance.npz`. It also refuses direction files written before
version 2, which list a hash of each training person
([Epistasis](Epistasis.md#independently-trained-trans-scores)).
It exits with status 2 for a file it does not read, such as a phenotype table. The check covers only the count fields of
the files it reads, and the rules of the cohort still apply.

## Parts and units

Given the PREFIX of a GWAS run in parts (`summit sumstats --part K/N --out
PREFIX`, see [Summary statistics](Summary-statistics.md#splitting-a-run-into-parts)),
`summit report PREFIX` lists which parts are done, failed and missing. Given the
directory of a run with `--each` ([Many units](Commands-and-options.md#many-units)),
`summit report DIR` lists the units that are done, failed and missing, with the
error of each failed unit and the tables collected over the units. Both exit with
status 0 when everything is done and 1 otherwise.

## Other outputs

`summit report PREFIX.phenotypes.longitudinal.json` prints what
[`summit sumstats longitudinal`](Longitudinal-traits.md) estimated from the readings of each trait,
which are the numbers of people and readings, the follow-up and the variation between people.

For polygenic-score weights, `summit report WEIGHTS` prints the description that
[`summit pgs`](Polygenic-scores.md) records with the weights. For G×E LD scores of
several contexts ([Multiple environments](Multiple-environments.md)), a file named
`NAME.generalized-gxe-variant-ldscore-v1.npz`, `summit report REF` prints its
dimensions and the record of its computation as JSON, including
`reference_build` (the precision of its largest product, the block of people,
the number of random vectors, their seed and the checksum record), whether it
saved the numerators of each random vector
(`probe_noise_diagnostic_available`) and the fourth moments of the
standardized exposures (`context_fourth_moments_standardized`).
`summit report gxe REF` gives the same output.

## Cross-quantile tests

```bash
summit report quantile --matrix matrices/ldl.gmat.npz --out results/ldl
```

This command reads the matrix that `summit fit quantile --step collect` writes. It
tests whether a single genetic index, one weighted sum of genotypes, explains the
genetic covariance of the 11 rank-based phenotypes. It also converts the
heritability of each tail indicator to the liability scale. A tail indicator is 1
for people whose rank is in the lowest 1%, 5% or 20% or the highest 50%, 20%, 5% or
1% of the trait. The level of the trait is its rank-based inverse normal score `z`,
and its spread is `hz2`, the normalized second Hermite polynomial of `z`. The
command writes one table per kind of statistic.

| File | Contents |
|---|---|
| `results/ldl.per_phenotype.tsv`, `results/ldl.omnibus.tsv` | genetic variance of each phenotype left after `z`, and tests over sets of phenotypes |
| `results/ldl.beyond.tsv` | the same after removing `z` and `hz2`, and after also removing `hz3`, the normalized third Hermite polynomial of `z` |
| `results/ldl.structure.tsv` | partial genetic correlations between pairs of phenotypes |
| `results/ldl.cutoffs.tsv` | heritability of each tail indicator on the liability scale |

[Quantile genetics](Quantile-genetics.md#statistics) defines each statistic and
the options.
