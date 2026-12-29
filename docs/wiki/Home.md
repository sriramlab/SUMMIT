# SUMMIT user guide

SUMMIT estimates SNP heritability (h²) and genetic correlation (rg) from GWAS
summary statistics and LD scores. It can also compute both inputs from genotypes.
The LD scores can come from the GWAS sample or from a reference panel, and one pass
over the genotypes gives the GWAS of many traits. The same estimator extends to
gene-by-environment (G×E) interaction, binary traits on the liability scale,
genetic covariance across the quantiles of a trait, related individuals, local
ancestry and admixed samples. Polygenic scores and gene-by-gene interaction
models have their own commands.

## Commands

Each command produces one kind of output. The table lists the commands in the order of a typical analysis.

| Command | Description |
|---|---|
| [`summit ldscore`](LD-scores.md) | computes LD scores, genome-wide or by SNP class, and the LD scores that the keywords below need |
| [`summit ldmatrix`](LD-matrices.md) | computes the LD matrix of a region for fine-mapping, or the LD of every region |
| [`summit sumstats`](Summary-statistics.md) | runs the GWAS of many traits in one pass over the genotypes |
| [`summit fit`](Heritability-and-genetic-correlation.md) | estimates h², rg and the other variance-component models |
| [`summit finemap`](Fine-mapping.md) | estimates which variants of a region cause its associations |
| [`summit propagate`](Propagate.md) | predicts the genetic covariance that a fitted model implies for derived phenotypes |
| [`summit report`](Reports.md) | describes SUMMIT outputs, tests whether they are complete and can be released, and tests whether genetic effects differ across the quantiles of a trait |
| [`summit pgs`](Polygenic-scores.md) | fits polygenic-score weights and computes scores |
| [`summit epistasis`](Epistasis.md) | runs gene-by-gene interaction analyses |

## Keywords, options and status

A command line has the form `summit COMMAND [KEYWORD ...] --option value ...`.
Keywords name parts of the model and come before the first option. Options name
data and settings. The shared options, such as `--geno`, `--pheno`, `--covar`,
`--sumstats`, `--ldscores` and `--out`, have the same name and meaning in every
command. A few options of single steps differ, and [Commands and
options](Commands-and-options.md) lists them.

| Keyword | Model | Guide |
|---|---|---|
| `gxe` | gene-by-environment interaction with one context, an exposure such as age, sex or a treatment, with residual variance that depends on the context | [G×E models](GxE-models.md) |
| `nxe` | accepted after `gxe` and changes nothing, because `gxe` always lets the residual variance depend on the context | [G×E models](GxE-models.md) |
| `quantile` | genetic covariance across the quantiles of a trait, measured through 11 phenotypes derived from its ranks | [Quantile genetics](Quantile-genetics.md) |
| `longitudinal` | the level of a trait and its change within people, from repeated readings | [Longitudinal traits](Longitudinal-traits.md) |
| `survival` | event times with censoring and late entry, with the Cox score test and the heritability of the event times | [Event times](Event-times.md) |
| `genes` | rare variants, gene by gene | [Rare variants](Rare-variants.md) |
| `local` | heritability and genetic correlation of every region of the genome | [Local genetic correlation](Local-genetic-correlation.md) |
| `factor` | factors that several traits share, their association statistics, and the statistics of one trait given others | [Factor models](Factor-models.md) |
| `loco` | with `summit pgs`, predictions of a trait from the variants of each chromosome, which increase the power of a GWAS | [Whole-genome predictors](Whole-genome-predictors.md) |
| `mixed` | with `summit sumstats`, scaling of the statistics of BOLT-LMM, REGENIE and similar programs for `summit fit` | [Input files](Input-files.md#statistics-of-mixed-model-programs) |
| `binary` | 0/1 traits, with logistic GWAS and liability-scale models of one trait or a pair | [Binary traits](Binary-traits-and-PCGC.md) |
| `relatives` | GWAS samples that include related people, for summary statistics from other programs; SUMMIT's own GWAS has the option `--pairs` | [Related individuals](Related-individuals.md) |
| `direct` | direct genetic effects estimated from siblings | [Related individuals](Related-individuals.md) |
| `ancestry` | local ancestry in admixed samples | [Local ancestry](Local-ancestry.md) |
| `admixed` | LD scores of an admixed GWAS sample, built from reference panels when its genotypes are not available | [Admixed samples](Admixed-cohorts-without-in-sample-LD.md) |

Each combination of command and keywords has a status. Validated analyses have been evaluated in simulations and
on real data. Experimental analyses run normally, write one line about their status to the log and record it
with the output. The page of each command describes how its experimental analyses have been evaluated.
Combinations that are not defined, such as the ranks of a 0/1 trait, are refused with the reason. `--help`
prints the status, and `--dry-run` prints it with the steps and inputs of the command without running anything.

Given a context table with several columns, `summit ldscore gxe` computes the LD
scores of a separate one-context model for each column. A single model with several
contexts is fitted with `summit fit binary gxe` for 0/1 traits and through the
Python interface for other traits
([Multiple environments](Multiple-environments.md),
[Contextual Python API](Contextual-Python-API.md)). Models of how the genetic
effects on two traits respond to the same context also run through the Python
interface ([Cross-trait response models](Cross-trait-analysis.md)).

## Where to start

Install SUMMIT ([Installation](Installation.md)) and run the
[Quick start](Quick-start.md). It generates synthetic data and estimates h² and rg
in three ways, in a few seconds. [Input files](Input-files.md) describes the
formats for your own data. Older command lines such as `summit --h2 ...` keep
working, and [Previous commands](Previous-commands.md) gives the new form of each.

## Reference and background

| Page | Contents |
|---|---|
| [Commands and options](Commands-and-options.md) | shared options, defaults and the options of single steps |
| [Input files](Input-files.md) | formats of genotypes, summary statistics, LD scores, annotations and participant tables |
| [Batch analyses](Batch-analyses.md) | many traits, many pairs and many annotation models |
| [Real-data results](Real-data-results.md) | genetic-variance estimates from UK Biobank, with aggregate figures and downloadable plot data |
| [Benchmarks](Benchmarks.md) | runtime, memory, reproduction commands and accuracy in simulations |
| [Methods](Methods.md) | model definitions and estimating equations |
| [Troubleshooting](Troubleshooting.md) | input, installation and fitting errors |
