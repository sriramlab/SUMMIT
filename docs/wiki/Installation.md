# Installation

## Requirements

SUMMIT runs on Linux and macOS. It needs Python 3.11 or newer, a C++17 compiler, OpenMP and BLAS/LAPACK. Conda
installs the numerical libraries and Python packages listed in `environment.yml`. Install a compiler separately if
your system has none.

On macOS, G×E analyses need genotypes in PLINK 1 (BED) format. PGEN input for G×E, the options that place threads and
memory on chosen CPUs and NUMA nodes, and the optional BLIS build work on Linux only.
[Input files](Input-files.md#genotypes) lists the genotype formats that each command reads.

The environment file installs OpenBLAS 0.3.31 or newer, with the `openblas` development package that supplies its
headers. NumPy and SUMMIT must use the same BLAS library, and SUMMIT's compiled G×E code checks this when it starts.
In a Conda environment the build uses the BLAS behind the environment's `libblas`, which is also NumPy's, and a
cluster module that sets `MKLROOT` at login does not change that choice. SUMMIT needs a BLAS with 32-bit integers
(LP64) and refuses 64-bit-integer (ILP64) libraries. It also refuses builds with `-ffast-math` or other finite-only
math, which would change its numerical checks. Windows is not supported; use WSL2. macOS builds need a 10.13 or newer
SDK and deployment target.

## Install with conda

SUMMIT is available from Bioconda for Linux (x86-64) and macOS (Intel and Apple Silicon). Bioconda can be
behind the latest release on GitHub, which you can [install from source](#install-from-source). Create an environment with the Bioconda package as
follows.

```bash
conda create -n summit -c conda-forge -c bioconda summit
conda activate summit
summit --version
```

These pages describe version 1.6.0, which keeps [related individuals](Related-individuals.md) in every analysis with one option,
`--pairs`. Version 1.5.0 added [whole-genome predictors](Whole-genome-predictors.md) for association tests.
Version 1.4.0 added the analysis of [rare variants](Rare-variants.md) gene by gene.
Version 1.3.0 runs GWAS and the statistics of the one-context G×E model on
[GPUs](#gpus), computes one-context G×E references with compiled code by default
([G×E models](GxE-models.md#compiled-code-and-numpy)), and corrects the covariance of the readings in
[longitudinal traits](Longitudinal-traits.md#the-covariance-in-versions-120-and-121). Version 1.2.1 corrected an error in
the linear GWAS ([Summary statistics](Summary-statistics.md#missing-calls-and-covariates)). Version 1.2.0 added
[fine-mapping](Fine-mapping.md), LD matrices from genotypes, [longitudinal traits](Longitudinal-traits.md) and
[GPUs](#gpus). Version 1.1.0 introduced the commands on these pages
(`summit ldscore`, `summit sumstats`, `summit fit` and the others). Version 1.0.1 and earlier run the command lines of
the previous form, which [Previous commands](Previous-commands.md) lists next to their new form.

The package contains the compiled modules, built for Python 3.11 and 3.12 against OpenBLAS, and needs no compiler.
Install from source (below) for development or for other Python versions. Source builds run on any CPU of the
architecture. `CMAKE_ARGS=-DGWLDCORE_ENABLE_NATIVE_OPT=ON` tunes them for the build machine. Use it only when every
machine that will load the modules has the same CPU, because a module tuned on a newer node stops with an
illegal-instruction error on an older one.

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

On macOS, add OpenMP to that environment before building. The build stops if OpenMP is missing. On Linux with clang,
install `llvm-openmp` from conda-forge or the system's `libomp-dev`. `CMAKE_ARGS=-DGWLDCORE_USE_OPENMP=OFF` builds
modules without threads, which then need `--threads 1` on every command.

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

A release tarball has no Git history, so pass the release commit and the digest of its source files in `CMAKE_ARGS`,
as `-DGWLDCORE_SOURCE_COMMIT=COMMIT -DGWLDCORE_SOURCE_TREE_SHA256=DIGEST`. Without them the G×E reference of several
contexts refuses the build, because it records which source made each reference.

Pip alone, without Conda, also installs SUMMIT, but the NumPy and SciPy packages from PyPI each carry their own
OpenBLAS. Heritability, genetic correlation, GWAS and the one-context G×E model then run, the last with NumPy in
place of its faster compiled code, while the reference step of the G×E model of several contexts refuses to start.
Both need one BLAS library shared by the whole process. Use Conda for the model of several contexts. A pip build needs a system OpenBLAS (`apt install libopenblas-dev`, `dnf install
openblas-devel` or `brew install openblas`) or a `BLA_VENDOR` in `CMAKE_ARGS`.

`summit COMMAND --help` lists the keywords, steps and options most analyses need. `summit COMMAND --help-all` adds the
options of the steps that the command runs, and `summit --help-flags` lists every option of the previous form.
[Quick start](Quick-start.md) runs a first analysis on synthetic data.

## GPUs

Some steps can run their genotype products on NVIDIA GPUs through [CuPy](https://docs.cupy.dev/en/stable/install.html),
which is installed separately.

```bash
python -m pip install "cupy-cuda12x[ctk]"
summit ldscore --geno ref/geno --device cuda --out ld/ref
```

`--device cuda` uses every GPU the job can see, `--device cuda:0,1` the ones listed, and `--device auto` uses GPUs when
there are any. The default is `cpu`. A command that is given `cuda` stops when no GPU can be used. The products are
computed in exact integer arithmetic, so CPU and GPU results agree to rounding. Each GPU product is checked against
sums taken directly from the genotype codes, recomputed once if a check fails, and the run stops if it fails again.
`--device` is an option of `summit sumstats`, `summit ldscore`, `summit ldscore gxe` and `summit sumstats gxe`, and of
`summit ldmatrix` and `summit finemap`, which use one GPU. Both genotype steps of SUMMIT-GxE with several contexts take it
too ([Multiple environments](Multiple-environments.md)). With `summit fit --geno` it applies to the LD scores and the
summary statistics. The other steps run on the CPU, among them windowed LD scores, the PCGC estimators for binary traits
and epistasis. GPUs read hard calls, so LD scores from PGEN dosages stay on the CPU as well.

## Tested environments and hardware

LD-score, heritability and genetic-correlation analyses run on ordinary CPUs. No GPU or other special hardware is
needed, and [GPUs](#gpus) speed up some steps. Memory and runtime grow with the number of samples, SNPs and annotations, and with the number of random
vectors of the LD-score estimator ([LD scores](LD-scores.md#genome-wide-ld-scores)). The synthetic examples of
[Quick start](Quick-start.md) run on a desktop.

| System | Verification |
| --- | --- |
| Debian GNU/Linux 12, x86-64 | build with OpenBLAS, and the synthetic LD-score, h² and rg examples |
| Debian GNU/Linux 12, two-socket Xeon E5-2620 v4 | Conda build with GCC 13, and pip with Debian's reference BLAS; native tests |
| Rocky Linux 9, Xeon 6 6736P and Xeon E5-2650 v4 | GCC 11.5 with Conda OpenBLAS, and Intel icpx 2026.2 with Conda MKL; native tests |
| Linux x86-64 | clang 18, and GCC builds with MKL, BLIS and the reference BLAS; full test suite |
| Linux ARM64 | cross-compiled with GCC 16; not run |
| macOS 15, Apple Silicon and Intel | automated tests in GitHub Actions |
| macOS 26.6.2 | installation and tests run by the developers |

The Debian examples were checked with Python 3.12.12, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, bed-reader 1.0.0,
pgenlib 0.94.1, psutil 7.1.3, threadpoolctl 3.6.0, tqdm 4.67.1 and OpenBLAS 0.3.34. The build used GCC 12.2.0, CMake
4.1.2, Ninja 1.13.1, nanobind 2.12.0 and scikit-build-core 0.11.6. These are tested versions. pandas 3.1.2, NumPy 2.5.5 and
bed-reader 1.3.0 were also tested. The supported dependency ranges are in `environment.yml` and `pyproject.toml`.

On these machines, compilers and BLAS libraries, the same inputs gave LD scores that agreed to about 1e-15 relative and
fits that agreed to the printed digits. G×E references of several contexts built on different machines can be
combined. Build references meant to be combined with `target_precision="fp64"`, because only OpenBLAS builds have the
single-precision product.

Allow a few minutes for the SUMMIT build after the compiler and dependencies are installed. A build took about 100
seconds with two build workers on an AMD EPYC 7501 Linux system. Creating the Conda environment and downloading its
packages take additional time, which depends on the network and the package cache.

## Other BLAS libraries and compilers

Name the BLAS library with `BLA_VENDOR` in `CMAKE_ARGS` when the environment's choice is not wanted.

| `BLA_VENDOR` | Library |
| --- | --- |
| `OpenBLAS` | OpenBLAS, the default of the environment file and the fastest for SUMMIT |
| `Intel10_64_dyn` | MKL through `libmkl_rt`, from Conda `mkl-devel` or oneAPI; its folder is kept in the modules' search path |
| `FLAME` | BLIS |
| `Generic` | the reference BLAS; `libcblas` is added when the library lacks the C interface |

The reference step of the G×E model of several contexts needs a BLAS that NumPy shares and that `threadpoolctl` can
identify, so it does not run with the reference BLAS. Fits run BLIS on one thread, because threaded BLIS made their
small solves very slow. GCC 11 to 16 and clang 18 build SUMMIT. Intel icpx 2026.2 builds it with MKL; the build adds
`-fp-model=precise`, compiles OpenMP with `-fopenmp` and keeps the compiler's runtime folder in the modules' search
path, so they load after `module unload intel`.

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
