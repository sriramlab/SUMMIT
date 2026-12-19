# `summit report`

`summit report` reads only SUMMIT output files. Given an output, it describes what
made it and checks that it is complete. With the keyword `quantile` it tests
whether genetic effects differ across the quantiles of a trait, from the matrix
that `summit fit quantile --step collect` writes.

| Form | Reads | Status |
|---|---|---|
| `summit report FILE` | a `PREFIX.sumstats` directory, a run record `OUT.run.json`, polygenic-score weights from `summit pgs`, or G×E LD scores of several contexts | validated |
| `summit report quantile` | the genetic covariance matrix of the rank-based phenotypes of a trait, from `summit fit quantile --step collect` | validated |

## Summary statistics

```bash
summit report gwas/traits.sumstats
```

For the synthetic data of the [Quick start](Quick-start.md) this prints the lines
below. The schema number identifies the layout of the directory.

```text
gwas/traits.sumstats: summary statistics (schema 1), aggregate statistics only
made by summit 1.0.1: summit sumstats, 2026-12-18T23:09:24+00:00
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

## Other outputs

For polygenic-score weights, `summit report WEIGHTS` prints the description that
[`summit pgs`](Polygenic-scores.md) records with the weights. For G×E LD scores of
several contexts ([Multiple environments](Multiple-environments.md)), a file named
`NAME.generalized-gxe-variant-ldscore-v1.npz`, `summit report REF` prints its
dimensions and the record of its computation as JSON. `summit report gxe REF`
gives the same output.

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
