# `summit report`

`summit report` reads SUMMIT output files and prints their contents. It shows which command wrote an output and
whether the output is complete, estimates functions of the parameters of a fit with their standard errors, and
tests whether a file can be released under a minimum count of people. With the keyword `quantile` it tests
whether genetic effects differ across the quantiles of a trait, from the matrix that `summit fit quantile --step
collect` writes.

| Form | Reads | Status |
|---|---|---|
| `summit report FILE` | the outputs in the next table | validated |
| `summit report FILE --function NAME=EXPR` | a model file, or a fit that reads as one | validated |
| `summit report FILE --release-check` | any file that `summit report FILE` reads | validated |
| `summit report quantile` | the genetic covariance matrix of the rank-based phenotypes of a trait, from `summit fit quantile --step collect` | validated |

[Home](Home.md) explains the status of a command. `summit report FILE` recognizes these outputs.

| FILE | Written by |
|---|---|
| `PREFIX.sumstats`, a directory | [`summit sumstats`](Summary-statistics.md) |
| `PREFIX` of a GWAS run in parts | `summit sumstats --part K/N` ([below](#parts-and-units)) |
| `PREFIX.genes`, a directory | [`summit sumstats genes`](Rare-variants.md) |
| `PREFIX.loco`, a directory | [`summit pgs loco`](Whole-genome-predictors.md) |
| `PREFIX.phenotypes.longitudinal.json` | [`summit sumstats longitudinal`](Longitudinal-traits.md) |
| `OUT.survival.json` | [`summit fit survival`](Event-times.md) |
| `OUT.matrix.json` | [`summit ldmatrix`](LD-matrices.md) |
| `OUT.finemap.json` | [`summit finemap`](Fine-mapping.md) |
| `OUT.ldregions`, a directory, and `OUT.local.json` | [`summit ldmatrix local` and `summit fit local`](Local-genetic-correlation.md) |
| `OUT.model.npz`, or a fit that reads as one | fits ([Model files](#model-files)) |
| the directory of polygenic-score weights | [`summit pgs`](Polygenic-scores.md) |
| `NAME.generalized-gxe-variant-ldscore-v1.npz` | the reference of several contexts ([Multiple environments](Multiple-environments.md)) |
| `direction.json` | [`summit epistasis --step train-direction`](Epistasis.md) |
| `OUT.run.json` | every command ([below](#run-records)) |
| the directory of a run with `--each` | [many units](Commands-and-options.md#many-units) |

`FILE` can also be the `--out` of the command that wrote the output, without the ending of the file.

## Summary statistics

```bash
summit report gwas/traits.sumstats
```

For the synthetic data of the [Quick start](Quick-start.md) this prints the lines
below. The schema number identifies the layout of the directory.

```text
gwas/traits.sumstats: summary statistics (schema 1), aggregate statistics only
made by summit 1.6.0: summit sumstats, 2026-12-27T00:22:46+00:00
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

For binary traits the table also contains the numbers of cases and controls, and a further line reports the
saddlepoint and Firth settings with the number of Firth fits. `--json` prints the same description as JSON, with
every pair under `overlaps`. When an array is missing or has the wrong shape, the command lists the problem and
exits with status 1.

## Run records

Every command writes a run record `OUT.run.json`. When the output is a directory,
as with `summit fit --matrix`, the record sits next to it. The record holds the
command, keywords, step, status, the equivalent older command lines, the software
version, the date, the run time and whether the output is aggregate or
participant-level. `summit report OUT.run.json` prints it.

## Model files

A model file `OUT.model.npz` holds the estimates of one fit, its delete-one-block jackknife replicates, the
weight of each block and, by name, the covariance terms that the fit adds to its jackknife, such as the
between-block, person-level and random-vector terms of a G×E fit
([Methods](Methods.md#between-block-signal-covariance)). It names every parameter and arranges some of them in
groups, such as the matrix Ω of a G×E fit, the covariance of the SNP effects across contexts. It contains counts
of people and no individual-level data. These commands write one.

| Command | Model |
|---|---|
| `summit fit --matrix --write-model` | the genetic covariance matrix of several traits |
| `summit fit gxe --write-model` | a G×E fit of one context ([G×E models](GxE-models.md#the-fit-summit-fit-gxe)) |
| `summit fit genes --write-model` | the covariance matrix that rare variants explain ([Rare variants](Rare-variants.md)) |
| `summit fit longitudinal` | the level and change of a trait ([Longitudinal traits](Longitudinal-traits.md)) |
| `write_model` in the Python module `summit.context.model` | a SUMMIT-GxE fit, the joint fit of several contexts ([Propagate](Propagate.md)) |

`summit report` also reads as models the files that hold a fit's replicates. These
are the replicate dumps `OUT.TRAIT.jack` and `OUT.rg.jack` of `summit fit
--write-jack`, `OUT.gxe.fit.json` of `summit fit gxe`, and the matrices `OUT.gmat.npz`
of `summit fit quantile --step collect`. A replicate dump does not record the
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

`sigma_g_0` is the genetic variance of the first SNP class, here all SNPs, `sum_g` the sum over
classes and `sigma_e` the residual variance, all as shares of the variance of the trait.

The effective number of blocks is 1/Σw², with w the weights of the blocks, their shares of the SNPs
in the fit. It equals the number of blocks when the blocks are of equal size.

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
the jackknife`, and its standard errors are then labeled `se (jackknife +
added)`. The P value and the interval use Student t with one degree
of freedom fewer than the effective number of blocks.

`--model LABEL=PATH` adds a further model, whose parameters an expression names as `LABEL.NAME`. For example,
`--model men=fits/men.jack --model women=fits/women.jack --function "diff=men.total_h2 - women.total_h2"`
compares two heritabilities. Two models pair their replicates block by block when they are the same file, or
when both record the same blocks over the same SNPs. The model files of `summit fit --matrix --write-model` and
`summit fit longitudinal` record their SNPs, and so do those written from Python with the argument `snp_axis`.
Replicate dumps and the model files of `summit fit gxe` do not, and two such files are treated as independent
fits. Their jackknife variances are then added, the degrees of freedom are those of Welch and Satterthwaite, and
the output reports that the SE assumes independent fits. Fits of overlapping people are correlated, and for them
that SE can be too large or too small.

## Release check

`--release-check` tests whether an aggregate file contains any count of people from 1 to below `--min-count`
(default 20). It lists the count fields below the minimum, such as the people of a trait, cases, controls and
the people in both traits of a pair. For summary statistics it also counts, per trait, the variants whose
minor-allele count 2N·min(f, 1 − f) is from 1 to below the minimum, since the allele frequency and N of such a
variant give its allele count. The check prints counts only.

```bash
summit report gwas/traits.sumstats --release-check --min-count 20
```

The command exits with status 0 when nothing is flagged and 1 when something is. It also exits with status 1 for
files with individual-level data, which it refuses. These are PLINK and BGEN genotype and sample files, score
files, principal-component files, KING lists, G×E references written with `mode="composable"`, which store
values of each person ([Multiple
environments](Multiple-environments.md#transferring-the-reference-to-the-traits-people)), the predictions
`PREFIX.loco` of `summit pgs loco`, the phenotype tables `*.pheno.tsv` that SUMMIT writes, and the epistasis
files with one row per person, which are the training list `training_samples.tsv` of a direction,
`cohort-reference.npz` and `training-covariance.npz`. It also refuses a `direction.json` that lists a hash of
each training person ([Epistasis](Epistasis.md#independently-trained-trans-scores)). It exits with status 2 for
a file it does not read. The test covers only the count fields of the files that the command reads, and the
rules of the cohort still apply.

## Parts and units

Given the PREFIX of a GWAS run in parts (`summit sumstats --part K/N --out PREFIX`, see [Summary
statistics](Summary-statistics.md#splitting-a-run-into-parts)), `summit report PREFIX` lists which parts are
done, failed and missing. Given the directory of a run with `--each` ([Many
units](Commands-and-options.md#many-units)), `summit report DIR` lists the units that are done, failed and
missing, with the error of each failed unit and the tables collected over the units. Both forms exit with status
0 when everything is done and 1 otherwise.

## Other outputs

`summit report PREFIX.phenotypes.longitudinal.json` prints the quantities that [`summit sumstats
longitudinal`](Longitudinal-traits.md) computed from the readings of each trait, which are the numbers of people
and readings, the follow-up and the variation between people.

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
heritability of each tail indicator to the liability scale, that of a normal
variable whose upper or lower part the indicator marks. A tail indicator is 1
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
