# Installation

## Requirements

SUMMIT runs on Linux and macOS. It needs Python 3.11 or newer, a C++17 compiler, OpenMP and BLAS/LAPACK. Conda
installs the numerical libraries and Python packages listed in `environment.yml`. Install a compiler separately if
your system has none.

On macOS, G×E analyses need genotypes in PLINK 1 (BED) format. PGEN input for G×E, the options that place threads and
memory on chosen CPUs and NUMA nodes, and the optional BLIS build work on Linux only.
[Input files](Input-files.md#genotypes) lists the genotype formats that each command reads.

The environment file installs OpenBLAS 0.3.31 or newer, with the `openblas` development package that supplies
its headers. NumPy and SUMMIT must use the same BLAS library, and SUMMIT's compiled G×E code verifies this when
it starts. In a Conda environment the build uses the BLAS behind the environment's `libblas`, which is also
NumPy's, and a cluster module that sets `MKLROOT` at login does not change that choice. SUMMIT needs a BLAS with
32-bit integers (LP64) and refuses 64-bit-integer (ILP64) libraries. It also refuses builds with `-ffast-math`
or other finite-only math, which would invalidate its tests for non-finite values. Windows is not supported, and
WSL2 can be used instead. macOS builds need a 10.13 or newer SDK and deployment target.

## Install with conda

SUMMIT is available from Bioconda for Linux (x86-64) and macOS (Intel and Apple Silicon). Bioconda can be behind the latest
release on GitHub, which you can [install from source](#install-from-source). Create an environment with the Bioconda package as
follows.

```bash
conda create -n summit -c conda-forge -c bioconda summit
conda activate summit
summit --version
```

These pages describe version 1.9.0. The table lists the features that each version added.

| Version | Features |
| --- | --- |
| 1.9.0 | [`summit fit local`](Local-genetic-correlation.md) reports estimates that are unbiased without a model of the effects in a region, with a new test of the local genetic covariance and a test of the local heritability; the estimates under the model are in the columns that end in `_MODEL`. Local results of earlier versions should be computed again |
| 1.8.2 | `summit sumstats survival` accepts traits with late entry and hazards that differ by many orders of magnitude between people; the results of all other traits are the same as before |
| 1.8.1 | the [local genetic covariance](Methods.md#local-heritability-and-genetic-correlation) of two traits includes the small effects that the fits of the strong effects absorb, and `summit fit local` gives warnings for statistics that do not fit the LD; local genetic covariances and correlations of versions 1.7.0 and 1.8.0 should be computed again |
| 1.8.0 | [event times](Event-times.md), `summit sumstats survival` and `summit fit survival`, and [factor models](Factor-models.md), `summit fit factor` and `summit sumstats factor`; fits of several traits of one GWAS output use [A/T and C/G SNPs](Heritability-and-genetic-correlation.md#allele-alignment) |
| 1.7.0 | [local heritability and genetic correlation](Local-genetic-correlation.md), `summit ldmatrix local` and `summit fit local` |
| 1.6.0 | the option `--pairs` for samples with [related individuals](Related-individuals.md), `summit relatives find`, `summit sumstats mixed` for [statistics of mixed-model programs](Input-files.md#statistics-of-mixed-model-programs), and [G×E after whole-genome predictors](GxE-models.md#after-whole-genome-predictors) |
| 1.5.0 | [whole-genome predictors](Whole-genome-predictors.md), `summit pgs loco` and `summit sumstats --loco` |
| 1.4.0 | [rare variants](Rare-variants.md) gene by gene, the keyword `genes` |
| 1.3.0 | `--device` for GWAS and for the statistics of the one-context G×E model ([GPUs](#gpus)) |
| 1.2.0 | [`summit finemap`](Fine-mapping.md), [`summit ldmatrix`](LD-matrices.md) from the genotypes of the GWAS, [longitudinal traits](Longitudinal-traits.md), and `--device` for LD scores |
| 1.1.0 | the commands `summit ldscore`, `summit sumstats`, `summit fit` and the others of these pages |

Version 1.0.1 and earlier run only the command lines of the previous form, which
[Previous commands](Previous-commands.md) lists next to their new form.
The notes of each [release](https://github.com/sriramlab/SUMMIT/tags) list the changes and the results of older versions that
should be computed again.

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

The G×E model of [several contexts](Multiple-environments.md) records the source version that computed each
reference, and refuses a build whose source is unknown. A build from a clean Git clone records its source,
whereas a release tarball has no Git history. For this model, build from a clone, or pass the commit of the
release and the digest of its source files in `CMAKE_ARGS`, as `-DGWLDCORE_SOURCE_COMMIT=COMMIT
-DGWLDCORE_SOURCE_TREE_SHA256=DIGEST`. In a build from a clone, `summit.gxeldcore.build_info()` gives both
values as `source_commit` and `source_tree_sha256`.

Pip alone, without Conda, also installs SUMMIT, but the NumPy and SciPy packages from PyPI each carry their own
OpenBLAS. The compiled G×E code needs one BLAS library shared by the whole process. In such an installation
heritability, genetic correlation and GWAS run as usual, the one-context G×E model runs with slower NumPy code,
and the reference step of the G×E model of several contexts refuses to start. Use Conda for that step. A pip
build needs a system OpenBLAS (`apt install libopenblas-dev`, `dnf install openblas-devel` or `brew install
openblas`) or a `BLA_VENDOR` in `CMAKE_ARGS`.

`summit COMMAND --help` lists the keywords, steps and options most analyses need. `summit COMMAND --help-all` adds the
options of the steps that the command runs. `summit ldmatrix`, `summit finemap` and `summit report` list all of their options
with `--help`. `summit --help-flags` lists every option of the previous form.
[Quick start](Quick-start.md) runs a first analysis on synthetic data.

## GPUs

Some steps can run their genotype products on NVIDIA GPUs through [CuPy](https://docs.cupy.dev/en/stable/install.html),
which is installed separately.

```bash
python -m pip install "cupy-cuda12x[ctk]"
summit ldscore --geno ref/geno --device cuda --out ld/ref
```

`--device cuda` uses every GPU that is visible to the job, `--device cuda:0,1` uses the ones listed, and
`--device auto` uses GPUs when they are available. The default is `cpu`. With `cuda`, the command stops when no
GPU can be used. The products are computed in exact integer arithmetic, so CPU and GPU results agree to
rounding. Each GPU product is compared with sums computed directly from the genotype codes. A product that
disagrees is recomputed once, and the run stops if the second result also disagrees. `--device` is an option of
`summit sumstats`, `summit ldscore`, `summit ldscore gxe` and `summit sumstats gxe`, and of `summit ldmatrix`,
`summit finemap`, `summit fit local` and `summit pgs loco`, which use one GPU. Both genotype steps of
SUMMIT-GxE, the G×E model of several contexts, also accept it ([Multiple
environments](Multiple-environments.md)). With `summit fit --geno` it applies to the LD scores and the summary
statistics. The other steps run on the CPU, including windowed LD scores, the PCGC estimators for binary traits
and epistasis. LD scores from PGEN dosages are also computed on the CPU, because the GPU code reads hard calls.

## Tested environments and hardware

LD-score, heritability and genetic-correlation analyses run on ordinary CPUs. No GPU or other special hardware is
needed, and [GPUs](#gpus) speed up some steps. Memory and runtime grow with the number of samples, SNPs and annotations, and
with the number of random vectors of the LD-score estimator ([LD scores](LD-scores.md#genome-wide-ld-scores)). The synthetic
examples of [Quick start](Quick-start.md) run on a desktop.

| System | Verification |
| --- | --- |
| Debian GNU/Linux 12, x86-64 | build with OpenBLAS, and the synthetic LD-score, h² and rg examples |
| Debian GNU/Linux 12, two-socket Xeon E5-2620 v4 | Conda build with GCC 13, and pip with Debian's reference BLAS; native tests |
| Rocky Linux 9, Xeon 6 6736P and Xeon E5-2650 v4 | GCC 11.5 with Conda OpenBLAS, and Intel icpx 2026.2 with Conda MKL; native tests |
| Linux x86-64 | clang 18, and GCC builds with MKL, BLIS and the reference BLAS; full test suite |
| Linux ARM64 | cross-compiled with GCC 16; not run |
| macOS 15, Apple Silicon and Intel | automated tests in GitHub Actions |
| macOS 26.6.2 | installation and tests run by the developers |

The Debian examples were run with Python 3.12.12, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, bed-reader 1.0.0,
pgenlib 0.94.1, psutil 7.1.3, threadpoolctl 3.6.0, tqdm 4.67.1 and OpenBLAS 0.3.34. The build used GCC 12.2.0,
CMake 4.1.2, Ninja 1.13.1, nanobind 2.12.0 and scikit-build-core 0.11.6. The tests also pass with pandas 3.1.2,
NumPy 2.5.5 and bed-reader 1.3.0. The supported dependency ranges are in `environment.yml` and `pyproject.toml`.

On these machines, compilers and BLAS libraries, the same inputs gave LD scores that agreed to about 1e-15 relative and
fits that agreed to the printed digits. G×E references of several contexts can be computed in parts on different machines and
then combined. Compute such parts with `target_precision="fp64"` ([Multiple environments](Multiple-environments.md#running-summit-gxe)),
because only OpenBLAS builds have the single-precision product.

Allow a few minutes for the SUMMIT build after the compiler and dependencies are installed. A build took about 100
seconds with two build workers on an AMD EPYC 7501 Linux system. Creating the Conda environment and downloading its
packages take additional time, which depends on the network and the package cache.

## Other BLAS libraries and compilers

To use a BLAS library other than that of the environment, name it with `BLA_VENDOR` in `CMAKE_ARGS`.

| `BLA_VENDOR` | Library |
| --- | --- |
| `OpenBLAS` | OpenBLAS, the default of the environment file and the fastest for SUMMIT |
| `Intel10_64_dyn` | MKL through `libmkl_rt`, from Conda `mkl-devel` or oneAPI; its folder is kept in the modules' search path |
| `FLAME` | BLIS |
| `Generic` | the reference BLAS; `libcblas` is added when the library lacks the C interface |

The reference step of the G×E model of several contexts needs a BLAS that NumPy shares and that `threadpoolctl`
can identify, and therefore does not run with the reference BLAS. Fits run BLIS on one thread, because threaded
BLIS is very slow for their small solves. GCC 11 to 16 and clang 18 build SUMMIT. Intel icpx 2026.2 builds it
with MKL, and the build then adds `-fp-model=precise`, compiles OpenMP with `-fopenmp` and keeps the compiler's
runtime folder in the modules' search path, and the modules therefore load after `module unload intel`.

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

The standard build tests each large matrix product with a checksum and repeats a product that fails the test
(`GXELDCORE_GEMM_CHECKSUM`, on by default). A BLIS build leaves the checksum off unless
`GXELDCORE_GEMM_CHECKSUM=ON` is added. We recommend adding it. The checksum detects a wrong product, and
polygenic-score fits with annotation priors ([Annotation-dependent
prediction](Chromosome-LD-and-annotation-prediction.md#annotation-dependent-prediction)) refuse to run without
it.

The reference step of SUMMIT-GxE, the G×E model of several contexts, runs its
largest product in single precision only in the standard OpenBLAS build with the
checksum ([Multiple environments](Multiple-environments.md#running-summit-gxe)).
BLIS, MKL and other builds run it in double precision, which takes about 1.6 to 1.8
times as long in a cohort of several hundred thousand people.
`summit.gxeldcore.build_info()["generalized_target_precisions"]` lists the
precisions that a build supports.

## Development installation

Install in editable mode from an activated environment.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install --no-build-isolation -e .
```

Reinstall with the same command after changing native code or console entry points. `python -m summit` also
runs the command-line interface.

See [Troubleshooting](Troubleshooting.md) for compiler and library errors.
