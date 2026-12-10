# SUMMIT

[![SUMMIT core tests](https://github.com/sriramlab/SUMMIT/actions/workflows/ldscore-tests.yml/badge.svg?branch=main)](https://github.com/sriramlab/SUMMIT/actions/workflows/ldscore-tests.yml)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/summit.svg)](https://anaconda.org/bioconda/summit)

**S**ummary-statistics-based **U**nified **M**ethod for **M**ultivariate **I**nference of **T**raits

SUMMIT estimates heritability and genetic correlation from GWAS summary
statistics, computes LD scores from reference genotypes, and fits
gene–environment interaction models and polygenic scores.

## Main features

- Genome-wide and windowed LD-score estimation.
- SNP heritability and genetic correlation, including annotation partitions.
- h² and rg in cohorts with related individuals, keeping everyone and excluding related pairs.
- Joint SNP and local-ancestry heritability in admixed samples.
- LD scores and regional LD matrices of admixed GWAS samples without their genotypes (SUMMIT-MIX).
- Heritability due to direct genetic effects from sibships.
- Batch analysis of many traits and annotation models.
- Gene–environment interaction (G×E) and environment-dependent residual variance.
- Joint models of multiple continuous or categorical environments (SUMMIT-GxE).
- Cross-trait genetic response covariance through the research Python API.
- Additive and generalized G×E estimation for binary traits with PCGC.
- Quantitative epistasis with supplied targets and genetic backgrounds.
- G×E polygenic score fitting, scoring, and calibration.

SUMMIT-GxE jointly estimates the covariance Ω of additive and context-specific
SNP effects across many exposures. It uses per-trait interaction statistics
and a reference of stochastic directional LD scores, which is computed once
for a set of individuals and exposures and reused across traits. Ω gives the
amplification of genetic effects by each exposure,
`a_k = omega_0k / omega_00`, the effect heterogeneity
`S = Omega_EE - omega_0E omega_0E' / omega_00`, and the G×E heritability.
Standard errors combine a SNP-block jackknife with a between-block term.
See [SUMMIT-GxE](https://github.com/sriramlab/SUMMIT/wiki/GxE-models#summit-gxe-many-exposures).

SUMMIT-MIX (`summit admixed-ld`) composes the LD scores of an admixed GWAS
sample, such as African American or Latino participants, from reference
panels of the source populations, the GWAS summary statistics and a release of
aggregates that the cohort computes once from its genotypes (or a published
admixture date). `summit --h2` and `summit --rg` read the composed LD scores
as usual. See
[Admixed cohorts without in-sample LD](https://github.com/sriramlab/SUMMIT/wiki/Admixed-cohorts-without-in-sample-LD)
for a quick start for the cohort and one for the analyst.

Genotype input can be PLINK BED hard calls or biallelic diploid PGEN dosages.
See the [user guide](https://github.com/sriramlab/SUMMIT/wiki) for the inputs and availability of each method.

## Install

SUMMIT is available from Bioconda for Linux (x86-64) and macOS (Intel and Apple Silicon):

```bash
conda create -n summit -c conda-forge -c bioconda summit
conda activate summit
summit --version
```

To build from source instead, you need Conda, Python 3.11 or newer, and a C++17
compiler with OpenMP support.
The environment file supplies the Python and numerical-library dependencies,
including OpenBLAS headers. Linux and macOS (Apple Silicon and Intel) support
the optimized native G×E backend with BED input. On macOS, first install the
Xcode Command Line Tools if needed with `xcode-select --install`.

```bash
git clone https://github.com/sriramlab/SUMMIT.git
cd SUMMIT
conda env create -f environment.yml
conda activate summit
```

On macOS, add OpenMP before building:

```bash
conda install -c conda-forge llvm-openmp
```

Then install SUMMIT on either platform:

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install .
summit --help
summit pgs --help
summit reference --help
```

See [Installation](docs/wiki/Installation.md) for
the complete setup instructions, development installs, and platform limits.
If a build reports missing OpenBLAS headers, install the `openblas` development
package as described in [Troubleshooting](https://github.com/sriramlab/SUMMIT/wiki/Troubleshooting).

## Try it

Generate a small synthetic dataset and estimate partitioned LD scores:

```bash
python example/prepare_example_inputs.py
bash example/estimate_partitioned_gwldscore.sh
bash example/h2_ldscore.sh
bash example/rg_supplied_overlap_covariance.sh
```

Examples write to `example/out/`. They illustrate the commands; their small
sample sizes are unsuitable for evaluating statistical performance.
See the [example guide](example/README.md) for expected results, measured
runtime, and G×E examples, including an explicit native-backend command
that also runs on macOS.

## Documentation

[Commands and options](docs/wiki/Commands-and-options.md) lists the commands and shared analysis options.

- [Input files](https://github.com/sriramlab/SUMMIT/wiki/Input-files)
- [LD scores](https://github.com/sriramlab/SUMMIT/wiki/LD-scores)
- [Heritability and genetic correlation](https://github.com/sriramlab/SUMMIT/wiki/Heritability-and-genetic-correlation)
- [Related individuals](https://github.com/sriramlab/SUMMIT/wiki/Related-individuals)
- [Local ancestry](https://github.com/sriramlab/SUMMIT/wiki/Local-ancestry)
- [Batch analyses](https://github.com/sriramlab/SUMMIT/wiki/Batch-analyses)
- [G×E models and SUMMIT-GxE](https://github.com/sriramlab/SUMMIT/wiki/GxE-models)
- [Multiple environments](https://github.com/sriramlab/SUMMIT/wiki/Multiple-environments)
- [Cross-trait response models](https://github.com/sriramlab/SUMMIT/wiki/Cross-trait-analysis)
- [Binary traits and PCGC](https://github.com/sriramlab/SUMMIT/wiki/Binary-traits-and-PCGC)
- [Generalized G×E PCGC](https://github.com/sriramlab/SUMMIT/wiki/Generalized-GxE-PCGC)
- [Quantitative epistasis](https://github.com/sriramlab/SUMMIT/wiki/Epistasis)
- [G×E polygenic scores](https://github.com/sriramlab/SUMMIT/wiki/Polygenic-scores)
- [Real-data results](https://github.com/sriramlab/SUMMIT/wiki/Real-data-results)
- [Benchmarks](https://github.com/sriramlab/SUMMIT/wiki/Benchmarks)

## Manuscript reproduction

The [manuscript package](manuscript/README.md) contains the aggregate source
data and scripts for Figures 1–8 and S1–S44, supplementary metadata, and
phenotype simulation utilities. Its plotting workflow uses relative paths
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

Both references are in [CITATION.cff](CITATION.cff). GitHub's "Cite this
repository" button formats the first as APA or BibTeX.
