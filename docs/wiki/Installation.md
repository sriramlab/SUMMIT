# Installation

## Requirements

SUMMIT runs on Linux and macOS. It needs Python 3.11 or newer, a C++17 compiler, OpenMP and BLAS/LAPACK. Conda
installs the numerical libraries and Python packages listed in `environment.yml`. Install a compiler separately if
your system has none.

On macOS, G×E analyses need genotypes in PLINK 1 (BED) format. PGEN input for G×E, the options that place threads and
memory on chosen CPUs and NUMA nodes, and the optional BLIS build work on Linux only.
[Input files](Input-files.md#genotypes) lists the genotype formats that each command reads.

The environment file installs OpenBLAS 0.3.31 or newer, with the `openblas` development package that supplies its
headers. NumPy and SUMMIT must use this same OpenBLAS. SUMMIT's compiled G×E code checks this when it starts.

## Install with conda

SUMMIT is available from Bioconda for Linux (x86-64) and macOS (Intel and Apple Silicon). Create an environment with
it.

```bash
conda create -n summit -c conda-forge -c bioconda summit
conda activate summit
summit --version
```

The package contains the compiled modules, built for Python 3.11 and 3.12 against OpenBLAS, and needs no compiler.
Install from source (below) for development, for other Python versions, or to compile the modules for your own CPU
(`-march=native`, the default of a source build).

## Install from source

The distribution is named `summit-genetics`, and its Python package and main command are named `summit`. Installing
from source compiles the native modules. Versions before 1.0.0 were installed under the name `gwldcore`. Pip does not
replace a package installed under another name. To update such an installation, first run
`python -m pip uninstall gwldcore`.

A source installation needs Conda. On macOS, first install Apple's Xcode Command Line Tools if they are not already
available, and wait for the installer to finish.

```bash
xcode-select --install
```

On either Linux or macOS, create the environment from the repository.

```bash
git clone https://github.com/sriramlab/SUMMIT.git
cd SUMMIT
conda env create -f environment.yml
conda activate summit
```

On macOS, add OpenMP to that environment before building.

```bash
conda install -c conda-forge llvm-openmp
```

Then build and install on either platform.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install .
```

Verify the commands.

```bash
summit --version
summit ldscore --help
summit sumstats --help
summit fit --help
```

`summit COMMAND --help` lists the keywords, steps and options most analyses need. `summit COMMAND --help-all` adds the
options of the steps that the command runs, and `summit --help-flags` lists every option of the previous form.
[Quick start](Quick-start.md) runs a first analysis on synthetic data.

## Tested environments and hardware

LD-score, heritability and genetic-correlation analyses run on ordinary CPUs. No GPU or other special hardware is
needed. Memory and runtime grow with the number of samples, SNPs and annotations, and with the number of random
vectors of the LD-score estimator ([LD scores](LD-scores.md#genome-wide-ld-scores)). The synthetic examples of
[Quick start](Quick-start.md) run on a desktop.

| System | Verification |
| --- | --- |
| Debian GNU/Linux 12, x86-64 | build with OpenBLAS, and the synthetic LD-score, h² and rg examples |
| macOS 15, Apple Silicon and Intel | automated tests in GitHub Actions |
| macOS 26.6.2 | installation and tests run by the developers |

The Debian examples were checked with Python 3.12.12, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, bed-reader 1.0.0,
pgenlib 0.94.1, psutil 7.1.3, threadpoolctl 3.6.0, tqdm 4.67.1 and OpenBLAS 0.3.34. The build used GCC 12.2.0, CMake
4.1.2, Ninja 1.13.1, nanobind 2.12.0 and scikit-build-core 0.11.6. These are tested versions. The supported dependency
ranges are in `environment.yml` and `pyproject.toml`.

Allow a few minutes for the SUMMIT build after the compiler and dependencies are installed. A build took about 100
seconds with two build workers on an AMD EPYC 7501 Linux system. Creating the Conda environment and downloading its
packages take additional time, which depends on the network and the package cache.

## Optional BLIS build (Linux)

On Linux, SUMMIT's compiled G×E code can embed a BLIS library that you have built, in place of the environment's
OpenBLAS. Most installations do not need it. Turn it on with `GXELDCORE_USE_PRIVATE_BLIS=ON` in `CMAKE_ARGS`, and
describe the library with the settings below.

| Setting | Value |
| --- | --- |
| `GXELDCORE_PRIVATE_BLIS_ARCHIVE` | the static BLIS library (`.a`), compiled as position-independent code |
| `GXELDCORE_PRIVATE_BLIS_INCLUDE_DIR` | the folder that holds `blis.h`, `cblas.h`, `blis/blis.h` and `blis/cblas.h` |
| `GXELDCORE_PRIVATE_BLIS_SOURCE_COMMIT` | the 40-character commit of the BLIS source |
| `GXELDCORE_PRIVATE_BLIS_SOURCE_TREE_SHA256` | the SHA-256 of that source tree |
| `GXELDCORE_PRIVATE_BLIS_CONFIG_FAMILY` | the BLIS configuration family, for example `zen` |

The standard build checks each large matrix product with a checksum and repeats a product that fails the check
(`GXELDCORE_GEMM_CHECKSUM`, on by default). A BLIS build leaves the checksum off unless `GXELDCORE_GEMM_CHECKSUM=ON` is
added. Polygenic-score fits with annotation priors need it on, because tests of BLIS without the checksum found
occasional differences in these products
([Annotation-dependent prediction](Chromosome-LD-and-annotation-prediction.md#annotation-dependent-prediction)).

The reference step of SUMMIT-GxE runs its largest product in single precision
only in the standard OpenBLAS build with the checksum
([Multiple environments](Multiple-environments.md#running-summit-gxe)). BLIS,
MKL and other builds run it in double precision, which takes about 1.6 to 1.8
times as long at the scale of UK Biobank.
`summit.gxeldcore.build_info()["generalized_target_precisions"]` lists the
precisions that a build has.

## Development installation

Install in editable mode from an activated environment.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install --no-build-isolation -e .
```

Reinstall with the same command after changing native code or console entry points. `python -m summit` also
runs the command-line interface.

See [Troubleshooting](Troubleshooting.md) for compiler and library errors.
