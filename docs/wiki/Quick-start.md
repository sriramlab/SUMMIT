# Quick start

The three examples on this page run in a few seconds on synthetic data. The script that generates the data,
`example/prepare_example_inputs.py`, is in the SUMMIT repository. After a source installation
([Installation](Installation.md)), run the commands below from the root of the repository. If you installed
SUMMIT from Bioconda, clone the repository first and run them from its root.

```bash
git clone https://github.com/sriramlab/SUMMIT.git
cd SUMMIT
```

```bash
python example/prepare_example_inputs.py --out work/data
cd work
```

The script writes 512 synthetic people with 2,048 SNPs on four chromosomes in
PLINK 1 format (`data/small.bed`, `.bim`, `.fam`), two covariates
(`data/small.cov`), a table of two traits (`data/traits.tsv`) and GWAS summary
statistics of each trait. Every value is generated from a fixed seed. The traits
`trait_a` and `trait_b` are identical copies of one trait with SNP heritability
0.4, and their genetic correlation is therefore 1. With 512 people the standard
errors of h² are large.

## 1. Heritability from summary statistics

`data/trait_a.sumstats` represents the summary statistics of another study, a linear-regression GWAS of
unrelated people with the columns `SNP A1 A2 N BETA SE`. [Input files](Input-files.md#gwas-summary-statistics)
describes which summary statistics SUMMIT can use. The LD scores come from genotypes of the same ancestry, here
the GWAS sample itself.

```bash
summit ldscore --geno data/small --covar data/small.cov --seed 1 --threads 2 --out ld/small
summit fit --sumstats data/trait_a.sumstats --ldscores ld/small --threads 2 --out fits/trait_a
```

`summit ldscore` uses a randomized estimator, and `--seed` makes its result
reproducible. With `--covar` the LD scores match a GWAS adjusted for the same
covariates ([LD scores](LD-scores.md#covariates-and-snp-variance-weights)).
`--threads` sets the number of CPU threads. `summit ldscore` writes
`ld/small.gw.ldscore.gz`, which `summit fit` finds from the prefix `ld/small`.
`fits/trait_a.results.tsv` reports h² of 0.41 with a jackknife standard error of
0.15, and `fits/trait_a.log` records the fit.

## 2. GWAS of several traits, then h² and genetic correlation

`summit sumstats` runs a linear-regression GWAS of every trait column of
`data/traits.tsv` in one pass over the genotypes and writes the directory
`gwas/traits.sumstats`. `summit report` lists its traits with their sample sizes
and the overlapping covariance of the pair, described below.

```bash
summit sumstats --geno data/small --pheno data/traits.tsv --covar data/small.cov \
  --threads 2 --out gwas/traits
summit report gwas/traits.sumstats
summit fit --sumstats gwas/traits.sumstats --ldscores ld/small --matrix --threads 2 --out fits/traits
```

With `--matrix`, `summit fit` estimates h² of each trait and the genetic
correlation of every pair, and `--out` names a directory. The table
`fits/traits/manifest.results.tsv` has one row per pair of traits
([`summit fit`](Heritability-and-genetic-correlation.md#many-traits)). Both traits
have h² of 0.41 (standard error 0.15), and their genetic correlation is 1.00.

A single trait of a `summit sumstats` output is named `PREFIX.sumstats:TRAIT`. The
first command below writes h² of `trait_a` to `fits/a.results.tsv`. The second
writes the genetic correlation of the two traits (`rg_total`), with h² of each, to
`fits/a_b.results.tsv`.

```bash
summit fit --sumstats gwas/traits.sumstats:trait_a --ldscores ld/small --threads 2 --out fits/a
summit fit --sumstats gwas/traits.sumstats:trait_a gwas/traits.sumstats:trait_b \
  --ldscores ld/small --threads 2 --out fits/a_b
```

Estimating a genetic correlation requires the overlapping covariance of the two GWAS, which measures how the two
phenotypes covary in the people that the two GWAS share. `summit sumstats` stores it for every pair of traits,
and `summit fit` uses the stored value without reading the phenotype files. Here `summit report` prints 1.0000
for the pair, with 512 people in both GWAS, because the two traits are copies of one trait. For GWAS from other
studies, see [Genetic correlation](Heritability-and-genetic-correlation.md#genetic-correlation).

## 3. Everything from genotypes

Given genotypes and phenotypes, `summit fit` runs the steps of the second example
itself.

```bash
summit fit --geno data/small --pheno data/traits.tsv --covar data/small.cov \
  --matrix --seed 1 --threads 2 --out all/traits
```

The command writes the LD scores as `all/traits.ld.*` and the summary statistics as
`all/traits.gwas.sumstats`, and h² and genetic correlations to
`all/traits/manifest.results.tsv`. The estimates equal those of the second example.
Without `--matrix` it writes h² of each trait to `all/traits.results.tsv`. [From
genotypes](Heritability-and-genetic-correlation.md#from-genotypes) lists the
options that this form accepts. Add `--dry-run` to list the steps and their inputs
without running them. A command stops when files with its `--out` prefix already
exist. The commands on this page then accept `--overwrite` to replace them, and
[Commands and options](Commands-and-options.md#running-options) lists the steps
that never replace files.

## Next steps

- [`summit ldscore`](LD-scores.md) covers the choice of LD panel, SNP classes and
  covariates.
- [`summit sumstats`](Summary-statistics.md) covers GWAS options, binary traits and
  the output directory.
- [`summit fit`](Heritability-and-genetic-correlation.md) covers partitioned h²,
  the overlapping covariance and standard errors.
- [Previous commands](Previous-commands.md) gives the new form of each older
  command line.
