# Commands and options

This page lists the commands of SUMMIT and their options. The guides linked in the table of commands contain
worked examples.

A SUMMIT command line has the form `summit COMMAND [KEYWORD ...] --option value ...`. Keywords name parts of the
model ([Home](Home.md#keywords-options-and-status)). Options name data and settings. The options in the tables
Data options, Estimation settings and Running options have the same name and meaning in every command that
accepts them, except for `--matrix`. It is a switch in `summit fit`, whereas `summit report quantile --matrix
FILE` and `summit ldmatrix admixed --step variance --matrix PREFIX` read files.

`summit --help` lists the commands. `summit COMMAND --help` lists the keywords,
steps and options most analyses need. `summit COMMAND --help-all` adds the options
of each step that the command runs, and `summit --help-flags` lists every option of
the previous form ([below](#options-of-the-previous-form)).

## Commands

| Command | Output | Reads participant data |
|---|---|---|
| [`summit ldscore`](LD-scores.md) | LD scores | genotypes, and contexts or covariates where needed |
| [`summit ldmatrix`](LD-matrices.md) | regional LD matrices for fine-mapping, and with `local` the LD of all regions | genotypes, phenotypes and covariates; panel genotypes with `admixed` |
| [`summit sumstats`](Summary-statistics.md) | summary statistics | genotypes, phenotypes (or repeated readings) and covariates |
| [`summit fit`](Heritability-and-genetic-correlation.md) | h², rg, G×E variance components, liability-scale PCGC fits, cross-quantile matrices, local heritability and rg, factor models | none, unless given `--geno` and `--pheno`, or `--pheno-rg`; with `quantile`, the rank-based phenotype files |
| [`summit finemap`](Fine-mapping.md) | inclusion probabilities and credible sets of a region | none |
| [`summit propagate`](Propagate.md) | the genetic covariance of derived phenotypes | the target sample's phenotypes in `--step loadings` |
| [`summit report`](Reports.md) | descriptions of SUMMIT outputs and cross-quantile tests | none |
| [`summit pgs`](Polygenic-scores.md) | polygenic-score weights and scores | genotypes; the scores are participant-level |
| [`summit relatives find`](Related-individuals.md#the-table-of-related-pairs) | the table of the related pairs of a sample, for `--pairs` | genotypes; the table names people |
| [`summit epistasis`](Epistasis.md) | gene-by-gene interaction analyses | in its preparation steps; `--step make-inputs`, `prepare` and `train-direction` write files with one row per person |

## Data options

| Option | Meaning |
|---|---|
| `--geno PREFIX` | genotypes, the prefix of PLINK 1 files `PREFIX.bed`, `.bim` and `.fam`, or a `.pgen` path where the command reads PGEN ([Input files](Input-files.md#genotypes)) |
| `--pheno FILE` | phenotype table, `FID IID` then one column per trait; `summit sumstats` also accepts `IID` alone |
| `--trait NAME` | trait columns; repeat the option or separate names with commas |
| `--covar FILE` | covariate table, `FID IID` then one column per covariate; `summit sumstats` also accepts `IID` alone |
| `--readings FILE` | repeated readings, one row per reading with `FID IID`, the time and one column per trait ([Longitudinal traits](Longitudinal-traits.md)) |
| `--time NAME`, `--source NAME` | columns of `--readings` with the time and the source of each reading |
| `--strata NAME`, `--risk-groups K`, `--ties METHOD` | with the keyword `survival`, the groups with separate baseline hazards and the treatment of tied event times ([Event times](Event-times.md)) |
| `--annotations FILE`, `--masks FILE` | variant, gene and class of each rare variant, and the classes of each mask ([Rare variants](Rare-variants.md)) |
| `--max-af LIST`, `--mask NAME` | largest minor-allele frequencies of the sets of rare variants, and the masks to use in `summit fit genes` |
| `--contexts FILE` | context table, `FID IID` then one column per context, an exposure such as age, sex or a treatment |
| `--context NAME` | context columns of `--contexts`, separated by commas, each fitted as its own model; `summit ldscore gxe` and `summit sumstats gxe` use every column by default, and `summit fit gxe` accepts one and requires it when the LD scores contain several contexts |
| `--keep FILE` | people to analyze ([Input files](Input-files.md#covariates-contexts-and-phenotypes) gives the format of each command) |
| `--annot FILE` | SNP annotation with one column per SNP class; `@` stands for the chromosome number |
| `--ldscores PATH` | LD scores from `summit ldscore`, as a file name or, for genome-wide LD scores, as the `--out` prefix |
| `--sumstats FILE ...` | summary statistics, as text tables or as `PREFIX.sumstats:TRAIT` |
| `--pairs FILE`, `--pairs auto` | related pairs in the sample, `IID1 IID2` with a column of kinship or relatedness and optional `FID1 FID2`; `auto` finds them from the genotypes and writes `OUT.relatives.tsv` ([Related individuals](Related-individuals.md)) |
| `--loco PREFIX` | predictors from `summit pgs loco`, for the tests of `summit sumstats`, `summit sumstats binary` and `summit sumstats gxe` ([Whole-genome predictors](Whole-genome-predictors.md)) |
| `--config FILE` | JSON file listing the inputs of a step (`summit ldscore binary`, `summit pgs`) |
| `--weights DIR` | polygenic-score weights from `summit pgs` |

## Estimation settings

| Option | Meaning |
|---|---|
| `--method NAME` | estimator of `summit fit binary`, `pcgc` (default), `liability`, `pcgc-inverse`, `pcgc-basis` or `pcgc-ld` ([PCGC methods](PCGC-methods.md)) |
| `--matrix` | in `summit fit`, h² of each trait and rg of every pair ([`summit fit`](Heritability-and-genetic-correlation.md#many-traits)) |
| `--no-overlap` | with `--matrix` and in `summit fit factor`, the GWAS of different outputs or files have no people in common ([Batch analyses](Batch-analyses.md)) |
| `--keep-ambiguous`, `--drop-ambiguous` | use or exclude A/T and C/G SNPs in fits of several traits ([Allele alignment](Heritability-and-genetic-correlation.md#allele-alignment)) |
| `--write-model` | also write the estimates and their jackknife replicates as `OUT.model.npz`, in `summit fit --matrix`, `summit fit gxe` and `summit fit genes` ([Reports](Reports.md#model-files)) |
| `--njack N` | number of jackknife blocks (default 200; `chr` for `summit fit gxe`), or `chr` for one block per chromosome |
| `--nxe-se auto\|on\|off` | in `summit sumstats gxe` and `summit fit gxe`, the [person-level term](Methods.md#person-level-variance) of the standard errors of N×E, the residual variance that depends on the context (default `auto`); `off` saves the time of two more phenotypes per trait and leaves the N×E standard errors blank ([G×E models](GxE-models.md#the-fit-summit-fit-gxe)) |
| `--crossblock-se auto\|on\|off` | in `summit fit gxe`, the part of the standard errors that comes from products of the genetic values of different SNP blocks ([Methods](Methods.md#between-block-signal-covariance)); `auto` (default) adds it when the LD scores hold the sums by block that it needs, and `off` keeps the jackknife over SNP blocks alone |
| `--seed N` | random seed |
| `--block-size N` | variants per genotype block |
| `--device NAME` | where genotype products run, `cpu` (default), `cuda`, `cuda:0,1` or `auto` ([GPUs](Installation.md#gpus)) |

## Running options

| Option | Meaning |
|---|---|
| `--out PREFIX` | output prefix |
| `--step NAME` | the step to run, for commands with several |
| `--threads N` | threads, which also caps BLAS and OpenMP threads (default every CPU the process may use) |
| `--memory-gib X` | memory budget in GiB; the default depends on the workflow ([Defaults](#defaults)), and a step that does not use it refuses it |
| `--overwrite` | replace existing outputs; without it, a command stops when files with its `--out` prefix exist, except for logs and run records. `summit ldscore binary`, `summit sumstats gxe`, `summit fit binary`, `summit fit binary gxe` and `summit fit binary --step cross` never replace existing files and refuse it ([Troubleshooting](Troubleshooting.md#an-output-already-exists)) |
| `--quiet` | write the log to the file only |
| `--dry-run` | print the steps, the equivalent older command lines, the inputs with their sizes and the status, and run nothing |
| `--dump-spec FILE` | write every option of the run to a TOML file |
| `--spec FILE` | read options from such a file; options on the command line take precedence |
| `--each TABLE`, `--part K/N`, `--merge` | run the step once per row of a table, in parts on a cluster ([Many units](#many-units)) |

A command passes the options it does not list to the step that does the work, unchanged. For example, `summit
ldscore --geno ref --ld-wind-kb 1000 --out ld/ref` computes windowed LD scores, and `summit fit ...
--overlap-covariance-rg 0` sets the overlapping covariance. `--dry-run` shows the command line that each step
receives. When `summit fit --geno --pheno` runs several steps, it accepts no such options. To use them, run
`summit ldscore`, `summit sumstats` and `summit fit` separately. The older subcommands for related individuals,
local ancestry, quantile genetics and propagation also accept `--threads N` ([Previous
commands](Previous-commands.md)). When a step stops with an error, SUMMIT prints one line, and the environment
variable `SUMMIT_TRACEBACK=1` shows where the error arose.

A specification file records a run and replays it with other outputs.

```bash
summit fit --sumstats gwas/traits.sumstats --ldscores ld/small --matrix \
  --out fits/traits --dump-spec fit.toml --dry-run
summit fit --spec fit.toml --out fits/traits2
```

## Many units

`--each TABLE` runs one step once for each row of a table, for example one G×E fit per trait or one heritability
per subgroup. Each row is called a unit. The table is tab-separated, and its first line names the columns, which
are `unit` and then options of the step such as `trait`, `sumstats`, `context`, `pheno` or `model`. Each row runs the
step with its values in place of those on the command line, and an empty cell keeps the command line's value.
`--out` is then a directory, and unit `u` writes under `OUT/u`.

```bash
printf "unit\tsumstats\nldl\tgwas/lipids.sumstats:ldl\nhdl\tgwas/lipids.sumstats:hdl\n" > units.tsv
summit fit --each units.tsv --ldscores ld/ref --out fits/h2
```

A unit that fails does not stop the others. SUMMIT lists the failed units at the end, and `OUT/units.json`
records the status of every unit. Running the same command again skips the units that finished with the same
options and runs the rest, and after a problem is fixed only the failed units run again. A finished unit is not
reused when the options have changed since it ran. Remove its files or add `--overwrite` in this case. A unit
whose earlier run stopped part way runs again over the files that run left. When every unit has finished, the
result tables of the units are collected into one table beside the directory, with `unit` as its first column
(`fits/h2.results.tsv` here, and `OUT.gxe.results.tsv` for `summit fit gxe`).

On a cluster, `--part K/N` runs rows K, K+N, K+2N, and so on, and N array tasks therefore share the units. After
the tasks finish, `--merge` with the same table and `--out` verifies that every unit has finished and collects
the results. The example uses array indices 1 to 20.

```bash
summit fit gxe --each units.tsv --ldscores ref/cohort --out fits/gxe --part $SLURM_ARRAY_TASK_ID/20
summit fit gxe --each units.tsv --out fits/gxe --merge
```

Each part writes its own files, so on one machine the N parts can also run as N
processes at the same time. `summit report fits/gxe` lists the units that are
done, failed and missing ([Reports](Reports.md#parts-and-units)).

Some steps already process many units in one pass, which is faster. `summit sumstats`
computes every trait of the phenotype table together, and `summit fit --matrix` fits every
pair of traits. Use `--each` for steps that process one unit at a time.

## Defaults

| Workflow | Random vectors | Seed | Block size | Memory budget |
|---|---:|---|---:|---|
| LD scores and G×E LD scores (`summit ldscore`) | 1,000 | drawn at random and written to the log | 1,000 | `auto`, 65% of the available memory, keeping at least 4 GiB free |
| GWAS (`summit sumstats`) | not used | not used | chosen from the memory budget | 90% of the available memory |
| PCGC preparation (`summit fit binary --geno`) | 256 | 0 | 256 | 1 GiB |
| PCGC terms of a pair of traits (`summit ldscore binary`) | 256 | 0 | 256 | 4 GiB |
| PGS | not used | not used | 512 | 16 GiB |
| Epistasis (`summit epistasis`) | by step ([Epistasis](Epistasis.md)) | by step | 256 to 1,024, by step | 4 GiB; 16 GiB for `--step scale-free` |
| Planning the LD scores of G×E with several contexts ([Multiple environments](Multiple-environments.md)) | required | not used | 4,096 | required |
| Cross-trait terms of those LD scores ([Cross-trait response covariance](Cross-trait-response-covariance.md)) | not used | not used | 128 | not used |

`--block-size` controls computation and `--njack` controls uncertainty estimation.
Windowed LD scores do not use random vectors. Genome-wide and G×E LD scores depend
on the block size as well as the seed, because the block size changes the random
vectors ([LD scores](LD-scores.md#genome-wide-ld-scores)). `--block-size auto` is
available for `summit ldscore gxe`, which saves the chosen block size with the LD
scores.

h², rg and binary inference delete one of 200 contiguous SNP blocks at a time by
default, and `--njack chr` deletes one chromosome at a time instead. G×E fits delete
chromosomes by default. In admixed and other structured samples, `--long-range-se`
corrects h² and rg jackknife standard errors for covariance between blocks
([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)).

## Memory

For LD scores, `--memory-gib` sets the budget of the genome-wide computation or of the windowed-LD workspace.
For `summit sumstats` it sets the number of variants decoded at a time, which use at most a third of the budget.
For PCGC preparation it sets the size of the reference workspace, and for PGS it sets the memory plan of the fit
or the scoring. It does not limit the resident memory of the process. Allow additional memory for inputs,
libraries and output arrays.

`summit reference plan` estimates the size of the reference of SUMMIT-GxE with several contexts. The reference
keeps the sums of its per-SNP LD scores within the `--njack` blocks, and the plan adds the per-SNP scores
themselves only with `--per-variant-panel`. `--device-count` and `--device-memory-gib` describe the GPUs of a
run ([Multiple environments](Multiple-environments.md#running-summit-gxe)).

G×E also provides `--gxe-native-workspace-gib`, the workspace of each call to the
compiled G×E routines (default 16 GiB), and `--gxe-total-memory-gib` for the
estimated peak of the process (default `auto`). `--win-cache-mb` sets the
windowed-LD cache in MiB.

## Genome build

Provide build-matched genotypes, annotations and reference files. SUMMIT does not
convert coordinates or infer the genome build.

`--genome-build` stores a build label, such as GRCh37, with the genotype scale
files that `summit pgs --step scale` and PCGC preparation save
([Polygenic scores](Polygenic-scores.md#genotype-scale),
[Binary traits](Binary-traits-and-PCGC.md#the-population-genotype-scale)). The PGS
specification accepts the equivalent `genome_build` field. A later run that reuses a
saved scale must give the same label. PGS scoring rejects
conflicting labels when both are supplied and always checks SNP positions and
allele pairs, including when labels are omitted.

## Options of the previous form

These options belong to the steps that the commands run. They keep the names of the
previous form, such as `summit --h2 ...`, and pass through the new commands
unchanged. `summit --help-flags` lists all of them, `summit COMMAND --help-all`
lists those of the steps that the command runs, and the tables below describe those
for special cases.

### Heritability and rg estimation and output

These apply to `summit fit` without a keyword or with `relatives`, including the batch modes in [Batch analyses](Batch-analyses.md).

| Option | Meaning |
|---|---|
| `--enrich-mode` | Enrichment definition for partitioned fits, `auto` (default), `overlap`, `non-overlap` or `both`. `overlap` takes the h² of an annotation's SNPs, including the shares of annotations that overlap it. It divides this by total h² and by the annotation's share of SNPs, its column sum over the SNP count. `non-overlap` puts the annotation's own component in the numerator. `auto` uses `overlap` when some SNP has more than one nonzero annotation and `non-overlap` otherwise. `both` keeps the `auto` choice in the results and adds both definitions to the log. Per-annotation h² always uses the overlap definition. |
| `--allow-neg-enr` | Reports enrichment when total h² is zero or negative. By default enrichment is NaN wherever total h² is not positive, in the full fit or in a jackknife replicate. Negative enrichment with a positive total is reported either way. |
| `--clip-nonfinite-vals` | Sets non-finite per-annotation h², tau and tau* values to 0 instead of NaN. Tau is the h² of an annotation per unit of annotation value, and tau* is tau times the annotation's standard deviation divided by the mean h² per SNP; the log of a partitioned fit reports tau. It also switches the jackknife from omitting non-finite replicates (the default) to propagating them. One such replicate then makes that SE NaN. With `--weight-mode ldsc` it also sets non-finite enrichment and total h² to 0. |
| `--jack-mode` | Center of the jackknife SE, `mean` (default, the block-size-weighted mean of the pseudovalues), `median` (their median) or `full` (the full-sample estimate). It changes SEs only; estimates are always the full-sample values. G×E fits do not use it. |
| `--overlap-covariance-chisq-thr` | Acts when SUMMIT estimates the overlapping covariance of two traits from their summary statistics ([Genetic correlation](Heritability-and-genetic-correlation.md#genetic-correlation)). Leaves out of that fit any SNP whose χ² for either trait, or the absolute product of its two z-scores, exceeds the threshold. Give a number, `auto` or `none` (the default). `auto` sets the threshold to the larger of 80 and 0.001 Nmax, where Nmax is the larger sample size of the two traits. It acts after `--max-chisq`. |
| `--bim` | A `.bim` file whose SNP order gives the rows of an annotation matrix without `CHR`, `BP` and `SNP` columns ([Input files](Input-files.md#ld-scores-and-annotations)). Without it such rows follow the LD-score file. It is ignored for annotation files with these columns and for a path that does not end in `.bim`. |
| `--verbose` | `0` (default), `1`, `2` or `max` (the same as `2`); `--verbose` alone means `1`. Level 1 logs every parsed option and fuller χ² diagnostics with the ten largest values. At this level, rg runs also log stage timings and LD-score runs log their progress. Level 2 also writes the `--write-jack` file and, where it is available, the `--write-normeq` file. |
| `--write-jack` | Writes the jackknife replicates, without other verbose output, to `<out>.<phen>.jack` for h², `<out>.rg.jack` for rg and one `.rg.jack` file per pair in rg manifest mode. The last row is the full-sample fit. |
| `--write-normeq` | Writes the full normal equations of the rg estimator to `<out>.rg.scoreeq.json`. The file needs the number of overlapping participants, which `--pheno-rg` computes and a `summit sumstats` output stores. Other rg runs log that the file was skipped. It needs HE weighting and constant per-SNP N, and `--rg-manifest-fast` refuses it. |
| `--long-range-se PREFIX` | The `--out` prefix of `summit ldscore relatives --step longrange`. Adds the covariance between jackknife blocks to the standard errors of h² and rg ([LD scores](LD-scores.md#long-range-ld-and-jackknife-standard-errors)). |
| `--jk-traces PREFIX` | The `--out` prefix of `summit ldscore relatives --step traces`. Rescales the jackknife standard error of h² to the value that the traces imply. |
| `--suppress` | The same as `--quiet`. |
| `--rg-se-method` | Standard error of total rg, `jackknife` (default), `delta` (delta method on the jackknife replicates of the genetic covariance and both h²), `robust` (a sandwich estimator over jackknife blocks) or `kmoments` (a model-based value from the genotype moments that `summit ldscore --write-kmoments` writes). `robust` and `kmoments` need a single-component fit and a supplied or stored overlapping covariance, and `kmoments` also needs constant per-SNP N. LD scores with a `V` column support only `jackknife` and `delta`. |

### LDSC weighting

These apply only with `--weight-mode ldsc`, the weighting of LD score regression, in
regular h², rg and rg manifest runs
([Methods](Methods.md#h-and-rg-from-summary-statistics)). Its weights are updated by
iteratively reweighted least squares (IRWLS). With the default weighting of
Haseman-Elston (HE) regression, `--ldscores-w` and `--ldsc-m` stop with an error and
the IRWLS settings are unused.

| Option | Meaning |
|---|---|
| `--ldscores-w` | One-column LD-score file for the weight that corrects for counting SNPs in LD several times. The default is the total of the LD scores in `--ldscores`. SNPs missing from the file are left out of the fit. For rg it also weights the fit that estimates the overlapping covariance from summary statistics, under the default `--overlap-covariance-weight-mode ldsc`. |
| `--ldsc-m` | LDSC `.l2.M` file of annotation sizes; with `@` the chromosome files are summed. By default M is the column sums of the full `--annot` file, or without `--annot` the number of SNPs in the LD-score file. With `--annot` the file must match those sums, and a mismatch stops the fit. Without `--annot` it sets M of a one-column fit. |
| `--ldsc-irwls-iters` | Number of IRWLS weight updates in each LDSC fit, including every jackknife refit (default 3, at least 1). |
| `--ldsc-irwls-tol` | Stops IRWLS early once the largest coefficient change is at most this value times max(1, largest coefficient). The default 0 always runs `--ldsc-irwls-iters` updates. |

### Batch h² (`--h2-batch-fast`)

See [Batch analyses](Batch-analyses.md#many-heritability-estimates).

| Option | Meaning |
|---|---|
| `--h2-batch-size N` | Number of traits held in memory in each batch (default 4). |
| `--h2-workers N` | Number of processes that read summary-statistic files in parallel (default 4). |
| `--h2-checkpoint-every N` | Rewrites `<out>.results.tsv` with the traits fitted so far, at the end of the first batch after each multiple of N traits (default 64). A new run does not resume from this file. |
| `--h2-cache-verify-checksum` | With `--h2-cache-dir`, checks the SHA-256 of each cached array on every read and stops on a mismatch. It is slower and off by default. |

### rg manifests

`summit --make-rg-manifest PATH` builds a manifest for [rg manifest
mode](Batch-analyses.md#many-genetic-correlations) from participant-level
phenotypes. It has no new form. Each pair's `overlap_covariance` is the value
`--pheno-rg` computes, from phenotypes residualized on an intercept and their own
covariates. The mode runs alone, without `--h2`, `--rg`, `--geno` or `--ldscores`,
and still needs `--out` for its log. The manifest has the columns
`phen1 phen2 sumstats1 sumstats2 overlap_covariance cov_rank1 cov_rank2 n_overlap`
and the phenotype and covariate paths used; `cov_rank` is the number of independent
covariates.

| Option | Meaning |
|---|---|
| `--phen-dir` | Required. A directory with one phenotype file per trait, named after the trait (for example `trait.pheno` or `trait.txt`), with a header, `FID IID` first and the phenotype last; or one table with `FID IID` and a column per trait. |
| `--cov-dir` | Optional covariates, as a directory of per-trait files named the same way (for example `trait.cov`) or one shared table, with `FID IID` followed by covariates. Text covariates are one-hot encoded. |
| `--sum-dir` | Required. A directory with one summary-statistics file per trait. A file belongs to a trait when its name is the trait name, or the trait name followed by a character other than a letter or digit and a name ending in `.sumstats`, `.sumstat`, `.txt`, `.tsv` or `.gz`. For example, `albumin.sumstats.gz` and `albumin_cov.sumstat` belong to `albumin`, and `albumin2.sumstat` does not. A file that also matches a longer requested trait name belongs to that trait. The option also accepts a `.tsv`, `.txt` or `.csv` table, gzipped or plain, with `phen` and `sumstats` columns. |
| `--phen-list` | Trait names in one column, with an optional header such as `phen`. Alone it needs `--all-pairwise`; with `--pair-list` every pair must use listed traits. |
| `--pair-list` | Trait pairs in two columns, with an optional header such as `phen1 phen2`. A self-pair or a pair repeated in either order stops the run. |
| `--all-pairwise` | With `--phen-list`, requests every unordered pair of the listed traits. |
| `--allow-zero-rg-overlap` | Keeps pairs that share no participants and gives them overlap covariance 0. By default such a pair stops the run. |
| `--pheno-rg-missing-values` | Comma-separated tokens read as missing in the phenotype column of `--pheno-rg` files and `--make-rg-manifest` phenotypes (default `-9`). A numeric token also matches spellings such as `-9.0`, and `NA`, `NaN` and other non-numeric entries are missing regardless. Blank fields cannot be detected in whitespace-delimited files. |
| `--pheno-rg-cov-missing-values` | Tokens read as missing in `--pheno-rg-cov` and `--cov-dir` covariates (default `-9,NA,NaN,nan,.,None,NONE,null,NULL`). Rows with any missing covariate are dropped before residualization. |

### LD-score computation

These apply to [`summit ldscore`](LD-scores.md).

| Option | Meaning |
|---|---|
| `--impute-method` | Fills missing genotypes with the SNP mean (`mean`, default) or with a genotype drawn from Hardy-Weinberg frequencies at the observed allele frequency, seeded from `--seed` (`hwe`). `hwe` works for BED genome-wide and windowed LD scores; PGEN input and G×E references accept only `mean`. |
| `--use-mailman` | Mailman algorithm, a fast method for products with a genotype matrix, for BED genome-wide LD scores. `auto` (default) uses it with 10 or fewer `--nvecs`, and `true` or `false` force the choice. It needs `--impute-method hwe` and is always off with mean imputation. |
| `--rand-samp` | Computes the LD scores in a random subset of the people, given as a fraction in (0, 1] or as a count above 100. |
| `--ddof` | Degrees of freedom subtracted in the denominator of the genotype variances (default 1, giving N − 1). |
| `--correct-skew` | Adds finite-sample skewness diagnostics to genome-wide LD-score estimation. It needs BED input and `--snp-var-weights-off`. |
| `--write-kmoments` | Writes `OUT.gw.kmoments`, the genotype moments that `--rg-se-method kmoments` uses, for genome-wide LD scores without an annotation. It needs BED input and `--snp-var-weights-off`. |

### G×E

See [G×E models](GxE-models.md), and for PCGC [Generalized G×E PCGC](Generalized-GxE-PCGC.md).

| Option | Meaning |
|---|---|
| `--gxe-max-condition` | Largest condition number accepted for the normal equations of a G×E fit in `summit fit gxe` and `summit --gxe-fit-batch` (default 1e12). A full fit or jackknife replicate above it, or of deficient rank, stops the run. |
| `--allow-ill-conditioned-gxe` | Fits normal equations that `--gxe-max-condition` would refuse, by a minimum-norm least-squares (pseudoinverse) solve, and records `"identifiable": false` in `.gxe.fit.json`. |
| `--gxe-native-backend` | The implementation that computes a one-context G×E reference on the CPU. `auto` (default) uses the compiled code where it is available and NumPy elsewhere, `direct` only the compiled code, and `python` only NumPy ([G×E models](GxE-models.md#compiled-code-and-numpy)). |
| `--binary-ld-blocks N` | In `summit fit binary gxe --geno`, the number of contiguous SNP blocks within which the reference moments are summed (default 200, or that of `--binary-crossblock-blocks`). It is the largest `--njack` that a later fit of the moments can use ([Generalized G×E PCGC](Generalized-GxE-PCGC.md#fit-the-saved-moments)). |
| `--binary-crossblock-blocks N` | In `summit fit binary gxe --geno`, also stores sums over participants, without any participant rows. From them the fit adds the covariance between SNP blocks that arises because every block uses the same participants. It helps only when people outnumber SNPs about 8 to 1 or more. Fit with the same block count by leaving out `--njack` ([Generalized G×E PCGC](Generalized-GxE-PCGC.md#standard-errors)). |
| `--gxe-missing-values` | Comma-separated tokens read as missing in the context, covariate and phenotype files of `summit ldscore gxe` and `summit sumstats gxe` (default `-9,NA,NaN,nan,.,None,null`). `summit ldscore gxe` drops people with a missing value. `summit sumstats gxe` stops instead, because its traits must be complete for everyone in the sample of the LD scores. |
| `--gxe-parallel-environment-groups` | For `summit ldscore gxe` with several context columns, `2` splits the columns between two worker processes, each pinned with `taskset` to physical cores of one CPU socket and bound to that socket's NUMA memory, and `1` runs one group. `auto` (default) splits only with `--gxe-native-backend direct`, at least four context columns, two sockets with at least eight allowed physical cores each, and at least 32 threads (`--threads`, or all those cores). `2` stops with an error when these are not met. |
| `--gxe-explicit-openmp-placement` | For `summit ldscore gxe` with several context columns in one group, runs the computation in a fresh worker process pinned to `--threads` physical cores of one socket in the launch CPU mask, with explicit OpenMP thread placement and NUMA memory binding. It requires `--gxe-native-backend direct`, `--gxe-parallel-environment-groups 1` and `--threads`, and stops if no socket has enough allowed cores. |
| `--gxe-explicit-openmp-memory-scope` | NUMA nodes bound under explicit placement, `selected-cpus` (default, the nodes of the chosen CPUs) or `selected-socket` (every node of their socket). Valid only with `--gxe-explicit-openmp-placement`. |

### CPU and memory placement

SUMMIT runs on the CPUs it was launched with, as set by `taskset` or a job
scheduler. The options below apply to `summit ldscore` and `summit fit` without a
keyword or with `relatives` or `gxe`, which pass them to their steps unchanged.
Binary PCGC runs and the other older subcommands do not use them. `summit pgs` takes
options of the same names with other values, `--numa-mode none` (default) or
`membind`, and `--numa-nodes`.

| Option | Meaning |
|---|---|
| `--numa-mode` | NUMA policy over `--numa-nodes`, `interleave` (default), `membind`, `cpunodebind` or `preferred`. `membind` is applied through libnuma before numerical libraries load and stops if libnuma is missing. The other modes rerun SUMMIT under `numactl` when it is installed, or else apply the policy through libnuma when it is available. |
| `--numa-nodes` | `all` (default) or a list such as `0` or `0,2-3`. `membind` nodes must be among those the process may use, and `preferred` takes one node. |
| `--decode-threads-cap` | Upper limit on threads that decode genotype blocks (default 32). The decoder uses the smaller of this cap and the compute thread count, `--threads` or else the number of CPUs the process may run on. |
