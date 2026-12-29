# Troubleshooting

## A command stops with a one-line error

When a step stops with an error, SUMMIT prints one line that describes the error. Set the environment variable
`SUMMIT_TRACEBACK=1` and run the command again to see where in the code the error arose.

```bash
SUMMIT_TRACEBACK=1 summit fit --sumstats gwas/traits.sumstats:trait_a --ldscores ld/small --out fits/a
```

## The package does not build

Activate the Conda environment before installing. Check that a C++17 compiler, OpenMP, CMake and BLAS/LAPACK are
available. On a cluster, load the compiler module recommended by the site. If CMake selects the wrong BLAS library,
name OpenBLAS explicitly.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install .
```

Avoid mixing the base Conda environment's shared libraries with those in the SUMMIT environment. Rebuild after
changing the compiler or numerical libraries.

## A compiled module stops at import or start

- `Illegal instruction` means the modules were tuned for a newer CPU than the one running them
  (`GWLDCORE_ENABLE_NATIVE_OPT=ON` on another node). Rebuild without that option.
- `undefined symbol: cblas_dgemm` means the build linked a BLAS without its C interface. Rebuild, with `BLA_VENDOR` naming a BLAS
  that has one ([Installation](Installation.md#other-blas-libraries-and-compilers)).
- `built for X, loaded Y` means SUMMIT and NumPy load different BLAS libraries. Rebuild with the `BLA_VENDOR` of
  NumPy ([Installation](Installation.md#other-blas-libraries-and-compilers)).
- `exactly one process-wide BLAS runtime` usually means NumPy and SciPy came from PyPI, each with its own OpenBLAS.
  Install them from Conda ([Installation](Installation.md#install-from-source)).

## macOS: OpenBLAS headers not found

`OpenBLAS headers not found; install conda-forge openblas` means CMake could not find the development headers. An
environment can contain `libopenblas`, `libblas` and `liblapack` while still lacking those headers. Install the
`openblas` development package in the activated environment and rebuild from the SUMMIT checkout.

```bash
conda activate summit
conda install -c conda-forge "openblas>=0.3.31" llvm-openmp
ls "$CONDA_PREFIX/include/openblas_config.h" "$CONDA_PREFIX/include/cblas.h"
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install --no-cache-dir .
```

Both header paths should exist before rebuilding. The compiled G×E code needs OpenBLAS 0.3.31 or newer. Updating only
the runtime library, or reinstalling with pip, does not supply the missing development package. The environment file
of the [source installation](Installation.md#install-from-source) supplies the headers and selects OpenBLAS for NumPy.

## macOS: OpenMP is missing

Install `llvm-openmp` with `conda install -c conda-forge llvm-openmp` in the activated SUMMIT environment, then repeat
the build. Apple's compiler also requires the Xcode Command Line Tools ([Installation](Installation.md)).

## The installed command uses old code

An editable installation can point at another checkout. Reinstall from the intended repository, with OpenBLAS named
as in the main build.

```bash
CMAKE_ARGS=-DBLA_VENDOR=OpenBLAS python -m pip install --no-build-isolation -e .
```

## Genotype input is ambiguous or unsupported

`--geno` accepts the prefix of the PLINK files. When a PLINK 1 and a PLINK 2 file set share the prefix, give the
file name with its extension (`study.bed` or `study.pgen`). Check that the two companion files exist. PGEN input
must hold biallelic diploid variants, with a PVAR in plain text or compressed by PLINK 2 (`.pvar.zst`).

Some steps read PLINK 1 files only ([Input files](Input-files.md#genotypes)). Given a PLINK 2 file set, such a step
stops with one line that names the step and the command that converts the files once.

```bash
plink2 --pfile PREFIX --make-bed --out PREFIX_bed
```

Then give `--geno PREFIX_bed`. The conversion turns fractional dosages into hard calls.

## Samples or variants do not match

Check `FID IID` strings, SNP order, genome build and allele definitions. Do not repair a mismatch by sorting only one file.
One-context [G×E models](GxE-models.md) need every trait measured in everyone in the reference of `summit ldscore gxe`. Compute
the reference in the people who have every trait and covariate, or score a trait measured in some of them as
[a different study cohort](GxE-models.md#a-different-study-cohort). Polygenic-score fits can use different people for each trait,
and each trait then needs its own saved genotype scale ([Polygenic scores](Polygenic-scores.md#genotype-scale)).

## An output already exists

The commands do not replace earlier outputs without `--overwrite`. When files already start with the `--out`
prefix, a command stops with a message such as

```text
summit fit: error: 1 file(s) already start with fit/height (such as fit/height.results.tsv); choose another --out or add --overwrite
```

Add `--overwrite` to replace them, or choose a new prefix. Logs (`.log`) and run records (`.run.json`) do not
count, and a command that stopped with an error before it wrote a result can therefore be run again as it is.
`--dry-run` notes existing outputs without running anything. Only files named `PREFIX.*`, or a file or folder
named `PREFIX`, count. `fit/height` and `fit/height_test` can therefore be used in the same folder.

Five steps refuse `--overwrite`. They are `summit ldscore binary`, `summit sumstats gxe`, `summit fit binary`,
`summit fit binary --step cross` and `summit fit binary gxe`. Each writes all the files of a run together or none of
them. A run that stops part way therefore leaves no mix of old and new files. Choose a new `--out`, or remove the old
files first.

Some outputs are folders. The release of [Admixed samples](Admixed-cohorts-without-in-sample-LD.md)
(`summit ldscore admixed --step release`) writes one, and each new release needs a new folder. A polygenic-score model
folder is complete only when it holds `COMPLETE.json`, and SUMMIT does not load a folder without it.

## A command is experimental, refused or not available

Each combination of a command and its keywords has a status
([Keywords, options and status](Home.md#keywords-options-and-status)). `--help` and `--dry-run` print it, and the run
record `OUT.run.json` stores it. An experimental analysis runs normally and writes one line to the log, such as
`summit ldscore ancestry is experimental: local-ancestry markers; ...`. No option is needed to run it.

A refused combination is not defined. The command stops with the reason, often with the nearest analysis that is
defined, as in this message.

```text
summit sumstats binary quantile: ranks of a 0/1 trait are not defined; use binary alone
```

For a keyword that a command does not accept, the message is `is not available`, followed by the keywords that
the command accepts. `summit COMMAND KEYWORD --dry-run` lists the steps, the inputs with their sizes and the
status without running anything.

## A model is rank-deficient

Look for redundant fixed effects, duplicate annotations, annotation classes without SNPs, or context columns
with no variation. More random vectors do not resolve this. Drop the redundant columns, or replace correlated
context columns by fewer columns that span them.

## PGS does not converge

A fit stops with `ConvergenceError`, and saves no model, when the solver residual of any candidate prior stays above
the tolerance ([PGS API](PGS-API.md#model-files)). `summit report WEIGHTS` prints the convergence of every saved
model. Check that residual variances are positive and that priors use the original genotype and phenotype scales.
More iterations, set by `max_iterations` in the `solver` entry of the JSON file given with `--config`, can help a valid
model that converges slowly. A looser tolerance (`rtol`) changes the numerical accuracy, and the value used should be
reported with the results.

## Memory use is too high

Lower `--block-size`, the number of SNPs read per block. In `summit ldscore` the block size is part of the
random estimate. A different block size changes the LD scores by about as much as a different seed, and runs
that will be compared should use the same one. For `summit pgs`, also lower `--rhs-columns`, and keep the
default `--genotype-storage stream`, which holds no copy of the genotypes in memory ([Memory and
speed](Polygenic-scores.md#memory-and-speed)). Cached PGEN uses more memory than cached BED. `summit pgs --step
plan` estimates the memory of a fit before it runs. The peak memory of the process also includes libraries, file
parsers and output arrays, which need additional memory.
