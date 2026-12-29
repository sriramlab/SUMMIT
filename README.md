# SUMMIT

[![SUMMIT core tests](https://github.com/sriramlab/SUMMIT/actions/workflows/ldscore-tests.yml/badge.svg?branch=main)](https://github.com/sriramlab/SUMMIT/actions/workflows/ldscore-tests.yml)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/summit.svg)](https://anaconda.org/bioconda/summit)

**S**ummary-statistics-based **U**nified **M**ethod for **M**ultivariate **I**nference of **T**raits

SUMMIT estimates heritability and genetic correlation from GWAS summary statistics, computes the LD scores that
these estimates require, and runs the GWAS when genotypes are available. The same framework fits
gene-by-environment (G×E) interaction, liability-scale models of 0/1 traits, genetic covariance across the
quantiles of a trait, the change of a trait within people, and polygenic scores.

## Commands

A command line has the form `summit COMMAND [KEYWORD ...] --option value ...`.

| Command | Output |
|---|---|
| `summit ldscore` | LD scores from reference genotypes, genome-wide or by SNP class |
| `summit ldmatrix` | the LD matrix of a region for fine-mapping, from the genotypes of the GWAS or, for an admixed sample, from reference panels, and the LD of every region for local genetic correlations |
| `summit sumstats` | GWAS summary statistics of many traits in one pass over the genotypes |
| `summit fit` | heritability, genetic correlation and the variance components of the models below |
| `summit finemap` | the probability that each variant of a region causes its associations, and credible sets |
| `summit propagate` | the genetic covariance of phenotypes derived from fitted ones |
| `summit report` | a description of any SUMMIT output, and functions of the estimated parameters with standard errors |
| `summit pgs` | polygenic-score weights and scores |
| `summit epistasis` | tests of interaction between genotypes |

Keywords add parts of the model to a command, as in `summit fit gxe` or
`summit sumstats binary`.

| Keyword | Model |
|---|---|
| `gxe` | genetic effects and residual variance that change with a context such as age, sex or a treatment |
| `quantile` | genetic covariance across the quantiles of a trait |
| `longitudinal` | genetic variances of the level of a trait and of its change within people, from repeated readings |
| `survival` | GWAS of event times with censoring and late entry, and the heritability of the event times |
| `genes` | tests of rare variants gene by gene, and the variance they explain |
| `local` | heritability and genetic correlation of every region of the genome |
| `factor` | factors that several traits share, their association statistics, and the statistics of one trait given others |
| `loco` | whole-genome predictors of traits by chromosome, which increase the power of a GWAS |
| `mixed` | statistics of BOLT-LMM, REGENIE and similar programs, scaled for `summit fit` |
| `binary` | logistic GWAS and liability-scale heritability of 0/1 traits |
| `relatives` | GWAS samples that include related people, for summary statistics from other programs |
| `direct` | direct genetic effects estimated from siblings |
| `ancestry` | local ancestry in admixed samples |
| `admixed` | LD scores of an admixed GWAS sample built from reference panels when its genotypes are not available |

For samples with related people, the option `--pairs auto` or `--pairs FILE` finds or reads the related pairs
and accounts for them ([Related individuals](docs/wiki/Related-individuals.md)).

Each combination of command and keywords is validated, experimental or refused, and `summit COMMAND KEYWORD
--help` prints this status. `--dry-run` prints the steps and inputs of a command without running it. Genotypes
can be PLINK 1 (`.bed`) or PLINK 2 (`.pgen`) files, and [Input files](docs/wiki/Input-files.md#genotypes) lists
the steps that read PLINK 1 only. On macOS, G×E analyses also read PLINK 1 files only.

## Install

SUMMIT is available from Bioconda for Linux (x86-64) and macOS (Intel and Apple Silicon). Bioconda can be
behind the latest release on GitHub, which you can install from source as shown below.

```bash
conda create -n summit -c conda-forge -c bioconda summit
conda activate summit
summit --version
```

To build from source instead, you need Conda, Python 3.11 or newer, and a C++17
compiler with OpenMP support.
The environment file supplies the Python and numerical-library dependencies,
including OpenBLAS headers. On macOS, first install the Xcode Command Line Tools
if needed with `xcode-select --install`.

```bash
git clone https://github.com/sriramlab/SUMMIT.git
cd SUMMIT
conda env create -f environment.yml
conda activate summit
```

On macOS, add OpenMP before building.

```bash
conda install -c conda-forge llvm-openmp
```

Then install SUMMIT on either platform.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install .
summit --help
```

See [Installation](docs/wiki/Installation.md) for
the complete setup instructions, development installs, and platform limits.
If a build reports missing OpenBLAS headers, install the `openblas` development
package as described in [Troubleshooting](docs/wiki/Troubleshooting.md).

## First run

These commands generate a small synthetic data set, compute LD scores, run a GWAS of two traits and estimate
their heritability and genetic correlation. The script that generates the data is in this repository. Run the
commands from the root of the repository. If you installed SUMMIT from Bioconda, clone the repository first.

```bash
git clone https://github.com/sriramlab/SUMMIT.git
cd SUMMIT
```

```bash
python example/prepare_example_inputs.py --out work/data
cd work
summit ldscore --geno data/small --covar data/small.cov --seed 1 --threads 2 --out ld/small
summit sumstats --geno data/small --pheno data/traits.tsv --covar data/small.cov --threads 2 --out gwas/traits
summit fit --sumstats gwas/traits.sumstats --ldscores ld/small --matrix --threads 2 --out fits/traits
```

[Quick start](docs/wiki/Quick-start.md) explains each step and its output. With 512 people the standard errors
are large. The example demonstrates the commands and is too small to assess the accuracy of the estimates.

## Documentation

The [user guide](docs/wiki/Home.md) has one page per
command, one per model and reference pages for options and input files.
[docs/README.md](docs/README.md) lists every page. The guide describes version 1.8.0
(`summit --version` prints the installed version). Command lines of the previous
form, such as `summit --h2 ...`, still run, and
[Previous commands](docs/wiki/Previous-commands.md)
gives the new form of each.

## Manuscript reproduction

The folder [manuscript](manuscript/README.md) holds the aggregate source data
and scripts for Figures 1–8 and S1–S44 of Jeong et al. (2026, bioRxiv), cited
below, with supplementary metadata and phenotype simulation utilities. Its plotting workflow uses relative paths
and requires no individual-level data. See the
[installation notes](docs/wiki/Installation.md#tested-environments-and-hardware)
for tested environments, hardware requirements, and installation time.

For a reproducible software reference, record the repository commit
(`git rev-parse HEAD`) together with the environment used. The package version
alone does not identify a particular source revision.

## License

SUMMIT software is distributed under the [MIT License](LICENSE).
External datasets remain subject to their original access and use terms.

## Citation

Jeong, M., Pazokitoroudi, A., Liu, Z., & Sankararaman, S. (2024).
Scalable summary-statistics-based heritability estimation method with individual
genotype level accuracy. *Genome Research*, 34(9), 1286–1293.
[Paper](https://doi.org/10.1101/gr.279207.124).

Jeong, M., Liu, Z., Ni, J., An, U., Han, S., Anand, A., Anand, P., Boffelli, M., &
Sankararaman, S. (2026). Genome-wide LD scores enable robust heritability and genetic
correlation estimation from summary statistics across genetic ancestries. *bioRxiv*,
2026.10.20.760508. [Preprint](https://doi.org/10.64898/2026.10.20.760508).

For the joint G×E model of several exposures (SUMMIT-GxE), cite

Jeong, M., & Sankararaman, S. Joint estimation of gene-by-context covariance across
many exposures in biobanks. Under preparation.

The first two references are in [CITATION.cff](CITATION.cff). GitHub's "Cite this
repository" button formats the first as APA or BibTeX.
