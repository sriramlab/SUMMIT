# Commands and options

Use `summit --help` for analysis options, or add `--help` to a command such
as `summit pgs fit`.

## Commands

| Task | Command |
|---|---|
| Genome-wide or windowed LD scores | `summit --geno ...` |
| Heritability or genetic correlation | `summit --h2 ...` or `summit --rg ...` |
| Related-pair moments for h²/rg with relatives | `summit relatives {moments,append,cross-m12}` |
| Long-range LD correction of h²/rg standard errors | `summit relatives longrange`, then `--long-range-se` |
| Heritability due to direct genetic effects from sibships | `summit relatives direct` |
| Local-ancestry markers, merged with the SNPs, and the test of their component | `summit local-ancestry {markers,merge,test}` |
| LD scores, regional matrices and track correlations of an admixed cohort without its genotypes (SUMMIT-MIX) | `summit admixed-ld {reference,clean-panels,release,curve,bins,compose,sample-factors,derive,matrix,finemap-variance,tractor-gwas,tractor-sumstats,track-rg}` |
| Additive and generalized G×E PCGC | `summit --binary-method pcgc ...` |
| Generalized cross-trait PCGC | `summit pcgc-cross {prepare,fit}` |
| One-environment G×E | `summit --geno ... --env ...`, `--gxe-score-reference`, `--gxe-fit`, or `--gxe-fit-batch` |
| Polygenic scores | `summit pgs {plan,fit,score,scale,inspect}` |
| Generalized G×E reference planning and inspection | `summit reference {plan,inspect}` |
| Cross-trait reference Z moments | `summit reference zpass` |
| Quantitative epistasis | `summit epistasis {make-inputs,train-direction,prepare,prepare-traits,fit,combine,followup,scale-free}` |
| Genetic covariance across quantiles of one trait | `summit quantile {phenotypes,plan,collect,report}` |
| Genetic covariance of derived phenotypes predicted from a fitted model | `summit propagate {loadings,predict}` |

Quantitative generalized G×E fitting and cross-trait response models use
Python APIs. See [Multiple environments](Multiple-environments.md) and
[Cross-trait analysis](Cross-trait-analysis.md) for their workflows.

PCGC preparation (`--make-binary-sumstats`) writes `.binary.sumstats.npz` and
`.binary.ldscores.npz` files. Fit with `--h2` and `--ldscores`; SUMMIT checks that
they match. `--binary-output-format combined` retains the older single-file
output, which is fitted through `--h2` alone. [Input files](Input-files.md#files-used-for-inference)
compares the formats used by each workflow.

[Generalized cross-trait PCGC](Generalized-cross-trait-PCGC.md) writes matched
`.cross.ldscores.npz` and `.cross.sumstats.npz` files. Its selection assumptions
and experimental joint uncertainty are described in that guide.

## SUMMIT-MIX (`summit admixed-ld`)

LD scores of an admixed GWAS sample composed from source panels, the GWAS summary statistics and either the cohort's
release (curve mode, the default) or a published admixture date (date mode). See
[Admixed cohorts without in-sample LD](Admixed-cohorts-without-in-sample-LD.md) for the two quick starts, and
[SUMMIT-MIX details](SUMMIT-MIX-details.md) for every option.

| Command | Needs | Writes |
|---|---|---|
| `reference` | unadmixed panels of the sources, a genetic map | the reference (once per set of panels) |
| `clean-panels` | the reference and its panels | a reference without the panels' own admixture LD, with their background |
| `release` | the cohort's genotypes, its GWAS people and covariates, related pairs | one folder of aggregates: the curve with its background term, cell matrix and sample statistic, the MAF/LD bins, and a list of what to share |
| `curve` | as `release` | the curve files of the release alone |
| `bins` | the cohort's genotypes, or summary statistics with allele frequencies, or the reference and a mean ancestry | the eight MAF/LD bins, the 24 unpooled bins and the two MAF classes (other cuts with `--maf-cuts`, `--ld-quantiles`, `--maf-class-cut`), or the two MAF classes alone |
| `compose` | reference, summary statistics, annotation, `--release` or `--admixture-generations` | `.gw.ldscore.gz`, `.gw.M`, `.admixed_ld.json` |
| `sample-factors` | the genotypes and covariates of one GWAS sample (for example a trait measured in part of the cohort) | its sample statistic alone (aggregates only) |
| `derive` | an admixed cohort that carries a source without a panel, and anchor members | a reference with that source |
| `matrix` | reference, compose's `.admixed_ld.json`, a region, optionally the GWAS | a regional LD matrix, the aligned z-scores and the predicted error of its entries |
| `finemap-variance` | a matrix with `--error-variance` and a first SuSiE fit's posterior | the residual variance of the second fit |
| `tractor-gwas` | phased genotypes, local-ancestry calls, phenotypes and covariates of the GWAS sample | a Tractor-style GWAS with the covariates-only sandwich SEs |
| `tractor-sumstats` | a Tractor-style GWAS with sandwich SEs | one summary-statistic file per local-ancestry track |
| `track-rg` | `compose --tracks` LD scores and the track summary statistics | the correlation of effects across tracks |

`release`, `curve`, `bins --geno`, `sample-factors`, `derive` and `tractor-gwas` read the cohort's individual-level
data and run where the cohort's data are; they write aggregates or summary statistics only. `reference` and
`clean-panels` read the panels' genotypes, and the other steps need no individual-level data.

`reference`, `release`, `curve`, `compose`, `sample-factors` and `derive` take `--drop-ambiguous`, which leaves out A/T
and C/G SNPs; give it to each of them when the data sets may be on different strands. `matrix --sumstats` leaves these
SNPs out of the z-scores unless `--keep-ambiguous`, and `clean-panels` uses the reference's SNPs. `release`, `curve`,
`compose`, `sample-factors` and `matrix` take `--sources` (the last source is the baseline); `reference` and
`clean-panels` name the panels with `--names`, and `derive` the kept sources with `--known`. Each step logs its
matching counts, and the steps that read genotypes take `--threads`.

## Shared controls

| Option | Meaning |
|---|---|
| `--geno` | BED or PGEN input, with companion files |
| `--annot` | SNP annotations |
| `--out` | Output prefix or directory, as specified by the command |
| `--nvecs` | Number of random vectors for reference estimation |
| `--seed` | Random seed |
| `--block-size` | Number of genotype variants processed together |
| `--num-threads` | Compute thread count |
| `--memory-gib` | Working-memory budget in GiB |
| `--njack` | Jackknife block count or scheme |
| `--snp-var-weights-off` | LD scores without the `V` column; h²/rg refuse `V` files |
| `--relative-pairs` | Add `LD_REL_<column>` for related pairs in the LD sample |

Use complete option names. `--block-size` controls computation; `--njack`
controls uncertainty estimation. Windowed LD scores do not use random vectors.
`--block-size auto` is available for one-environment G×E reference generation.
Its resolved width is saved with the reference because it affects the
finite-vector estimate.

| Workflow | Random vectors | Seed | Block size | Memory budget |
|---|---:|---|---:|---|
| LD/G×E preparation | 1,000 | Unspecified | 1,000 | `auto` |
| Binary preparation | 256 | 0 | 256 | 1 GiB |
| PGS | — | — | 512 | 16 GiB |
| Generalized reference plan | Required | — | 4,096 | Required |
| Reference Z moments | — | — | 128 | — |

h², rg and binary inference use 200 contiguous SNP blocks by default;
`--njack chr` deletes one chromosome at a time instead. One-environment G×E
fits default to chromosome deletion. In admixed and other structured samples,
`--long-range-se` corrects h² and rg jackknife SEs for covariance between
blocks ([Related individuals](Related-individuals.md#long-range-ld-correction-of-standard-errors)).
Input formats and method-specific settings are described in the individual
analysis guides.

For binary G×E PCGC, `--binary-crossblock-blocks N` at preparation (opt-in,
for large N/M) records the participant rows that correct the SNP-block
jackknife for covariance between blocks through the same participants. Fit
with the same block count: omit `--njack` to use the prepared blocks. See
[Generalized G×E PCGC](Generalized-GxE-PCGC.md#standard-errors).

## Memory

For LD/G×E, `--memory-gib` budgets the sketch panels or windowed-LD workspace.
For binary preparation it budgets reference workspace; for PGS it supplies
the fit or scoring memory plan. It is not a limit on process resident memory.
Allow additional memory for inputs, libraries, and output arrays.

G×E also provides `--gxe-native-workspace-gib` for each direct native call
(default 16 GiB), and `--gxe-total-memory-gib` for the estimated process peak
(default `auto`). `--win-cache-mb` controls the windowed-LD cache in MiB.
These limits cover different allocations.

## Genome build

Provide build-matched genotypes, annotations, and reference files. SUMMIT does
not convert coordinates or infer the genome build.

`--genome-build` optionally records a label during binary or PGS scale
preparation. The PGS specification accepts the equivalent `genome_build`
field. Labeled saved scales must be reused with the same label. PGS scoring
rejects conflicting labels when both are supplied and always checks SNP
positions and allele pairs, including when labels are omitted.

## Less common options

These options are for special cases. The defaults suit most analyses.

### h² and rg estimation and output

These apply to `--h2` and `--rg`, including the batch modes in [Batch analyses](Batch-analyses.md).

| Option | Meaning |
|---|---|
| `--enrich-mode` | Enrichment definition for partitioned fits, `auto` (default), `overlap`, `non-overlap` or `both`. `overlap` divides the h² of an annotation's SNPs, including the shares of annotations that overlap it, by total h² and by the annotation's share of SNPs (its column sum over the SNP count); `non-overlap` puts the annotation's own component in the numerator. `auto` uses `overlap` when some SNP has more than one nonzero annotation and `non-overlap` otherwise. `both` keeps the `auto` choice in the results and adds both definitions to the log. Per-annotation h² always uses the overlap definition. |
| `--allow-neg-enr` | Reports enrichment when total h² is zero or negative. By default enrichment is NaN wherever total h² is not positive, in the full fit or in a jackknife replicate. Negative enrichment with a positive total is reported either way. |
| `--clip-nonfinite-vals` | Sets non-finite per-annotation h², tau and tau* values to 0 instead of NaN. It also switches the jackknife from omitting non-finite replicates (the default) to propagating them, so one such replicate makes that SE NaN. With `--weight-mode ldsc` it also sets non-finite enrichment and total h² to 0. |
| `--jack-mode` | Center of the jackknife SE, `mean` (default, the block-size-weighted mean of the pseudovalues), `median` (their median) or `full` (the full-sample estimate). It changes SEs only; estimates are always the full-sample values. G×E fits do not use it. |
| `--overlap-covariance-chisq-thr` | Leaves out of the summary-only overlap-covariance fit any SNP whose χ² for either trait, or the absolute product of its two z-scores, exceeds the threshold. Give a number, `auto` (max(80, 0.001 Nmax), Nmax the larger sample size of the two traits) or `none` (the default). It acts after `--max-chisq` and only when SUMMIT estimates the overlap covariance. |
| `--bim` | A `.bim` file whose SNP order gives the rows of an annotation matrix without `CHR`, `BP` and `SNP` columns ([Input files](Input-files.md#ld-scores-and-annotations)). Without it such rows follow the LD-score file. It is ignored for annotation files with these columns and for a path that does not end in `.bim`. |
| `--verbose` | `0` (default), `1`, `2` or `max` (the same as `2`); `--verbose` alone means `1`. Level 1 logs every parsed option and fuller χ² diagnostics with the ten largest values, rg also logs stage timings, and LD-score runs add progress messages. Level 2 also writes the `--write-jack` file and, where it is available, the `--write-normeq` file. |
| `--write-jack` | Writes the jackknife replicates, without other verbose output, to `<out>.<phen>.jack` for h², `<out>.rg.jack` for rg and one `.rg.jack` file per pair in rg manifest mode. The last row is the full-sample fit. |
| `--write-normeq` | Writes the full SCORE normal equations of an rg fit to `<out>.rg.scoreeq.json`. The file needs the number of overlapping participants, so only `--rg` with `--pheno-rg` writes it; other rg runs log that it was skipped. It needs HE weighting and constant per-SNP N, and `--rg-manifest-fast` refuses it. |
| `--suppress` | Stops log messages from printing to the terminal. Log files are still written. |

### LDSC weighting

These apply only with `--weight-mode ldsc` in regular `--h2`, `--rg` and rg manifest runs ([Methods](Methods.md)). With the default HE weighting, `--ldscores-w` and `--ldsc-m` stop with an error and the IRWLS settings are unused.

| Option | Meaning |
|---|---|
| `--ldscores-w` | One-column LD-score file for the LDSC overcounting weight. The default is the total of the primary LD scores. SNPs missing from the file are left out of the fit. With `--rg` it also weights the summary-only overlap-covariance fit under the default `--overlap-covariance-weight-mode ldsc`. |
| `--ldsc-m` | LDSC `.l2.M` file of annotation sizes; with `@` the chromosome files are summed. By default M is the column sums of the full `--annot` file, or without `--annot` the number of SNPs in the LD-score file. With `--annot` the file must match those sums and serves as a check; without it, it sets M of a one-column fit. |
| `--ldsc-irwls-iters` | Number of IRWLS weight updates in each LDSC fit, including every jackknife refit (default 3, at least 1). |
| `--ldsc-irwls-tol` | Stops IRWLS early once the largest coefficient change is at most this value times max(1, largest coefficient). The default 0 always runs `--ldsc-irwls-iters` updates. |

### Batch h² (`--h2-batch-fast`)

See [Batch analyses](Batch-analyses.md#many-heritability-estimates).

| Option | Meaning |
|---|---|
| `--h2-checkpoint-every` | Rewrites `<out>.results.tsv` with the traits fitted so far whenever their count passes a multiple of N, at the end of a batch (default 64). A new run does not resume from this file. |
| `--h2-cache-verify-checksum` | With `--h2-cache-dir`, checks the SHA-256 of each cached array on every read and stops on a mismatch. It is slower and off by default. |

### rg manifests

`--make-rg-manifest PATH` builds a manifest for [rg manifest mode](Batch-analyses.md#many-genetic-correlations) from participant-level phenotypes. Each pair's `overlap_covariance` is the value `--pheno-rg` computes, from phenotypes residualized on an intercept and their own covariates. The mode runs alone, without `--h2`, `--rg`, `--geno` or `--ldscores`, and still needs `--out` for its log. The manifest has the columns `phen1 phen2 sumstats1 sumstats2 overlap_covariance cov_rank1 cov_rank2 n_overlap` and the phenotype and covariate paths used; `cov_rank` is the number of independent covariates.

| Option | Meaning |
|---|---|
| `--phen-dir` | Required. A directory with one phenotype file per trait, named after the trait (for example `trait.pheno` or `trait.txt`), with a header, `FID IID` first and the phenotype last; or one table with `FID IID` and a column per trait. |
| `--cov-dir` | Optional covariates, as a directory of per-trait files named the same way (for example `trait.cov`) or one shared table, with `FID IID` followed by covariates. Text covariates are one-hot encoded. |
| `--sum-dir` | Required. A directory with one file per trait, named after it: the trait name alone, or the trait name, a character other than a letter or digit, and a name ending in `.sumstats`, `.sumstat`, `.txt`, `.tsv` or `.gz` (for `albumin`, `albumin.sumstats.gz` or `albumin_cov.sumstat`, but not `albumin2.sumstat`). A file that also fits a longer requested trait (`height_raw` for `height`) belongs to that trait. Or a `.tsv`, `.txt` or `.csv` table, gzipped or not, with `phen` and `sumstats` columns. |
| `--phen-list` | Trait names in one column, with an optional header such as `phen`. Alone it needs `--all-pairwise`; with `--pair-list` every pair must use listed traits. |
| `--pair-list` | Trait pairs in two columns, with an optional header such as `phen1 phen2`. A self-pair or a pair repeated in either order stops the run. |
| `--all-pairwise` | With `--phen-list`, requests every unordered pair of the listed traits. |
| `--allow-zero-rg-overlap` | Keeps pairs that share no participants and gives them overlap covariance 0. By default such a pair stops the run. |
| `--pheno-rg-missing-values` | Comma-separated tokens read as missing in the phenotype column of `--pheno-rg` files and `--make-rg-manifest` phenotypes (default `-9`). A numeric token also matches spellings such as `-9.0`, and `NA`, `NaN` and other non-numeric entries are missing regardless. Blank fields cannot be detected in whitespace-delimited files. |
| `--pheno-rg-cov-missing-values` | Tokens read as missing in `--pheno-rg-cov` and `--cov-dir` covariates (default `-9,NA,NaN,nan,.,None,NONE,null,NULL`). Rows with any missing covariate are dropped before residualization. |

### LD-score computation

These apply to `--geno` runs ([LD scores](LD-scores.md)).

| Option | Meaning |
|---|---|
| `--impute-method` | Fills missing genotypes with the SNP mean (`mean`, default) or with a genotype drawn from Hardy-Weinberg frequencies at the observed allele frequency, seeded from `--seed` (`hwe`). `hwe` works for BED genome-wide and windowed LD scores; PGEN input and G×E references accept only `mean`. |
| `--use-mailman` | Mailman algorithm for the genotype products of BED genome-wide LD scores. `auto` (default) uses it with 10 or fewer `--nvecs`, and `true` or `false` force the choice. It needs `--impute-method hwe` and is off with mean imputation whatever the setting. |
| `--device` | `cpu` (default), `cuda` or `cuda:N` for BED genome-wide LD scores; other values stop with an error. CUDA needs a separately compiled `gwldcore_cuda` module that the standard build does not include, so SUMMIT logs `[GPU] disabled` and computes on the CPU ([LD scores](LD-scores.md#choosing-resources)). HWE imputation and Mailman also keep the CPU, PGEN input with `cuda` stops with an error, and G×E references always use the CPU. |
| `--use-tp32` | Allows TF32 matrix arithmetic on the GPU in `--dtype float32` runs. It has no effect without the CUDA module and is ignored, with a warning, for `float64`. |

### G×E

See [G×E models](GxE-models.md).

| Option | Meaning |
|---|---|
| `--gxe-max-condition` | Largest condition number accepted for the G×E normal equations, after the residual row is eliminated, in `--gxe-fit` and `--gxe-fit-batch` (default 1e12). A full fit or jackknife replicate above it, or of deficient rank, stops the run. |
| `--allow-ill-conditioned-gxe` | Fits such systems anyway by a minimum-norm least-squares (pseudoinverse) solve and records `"identifiable": false` in `.gxe.fit.json`. |
| `--gxe-missing-values` | Comma-separated tokens read as missing in the environment, covariate and phenotype files of G×E reference generation and `--gxe-score-reference` (default `-9,NA,NaN,nan,.,None,null`). Reference generation drops samples with a missing value; matched-cohort scoring stops, because its traits must be complete. |
| `--gxe-parallel-environment-groups` | For multi-environment references (`--gxe-env-cols`), `2` splits the environments between two worker processes, each pinned with `taskset` to physical cores of one CPU socket and bound to that socket's NUMA memory, and `1` runs one group. `auto` (default) splits only with `--gxe-native-backend direct`, at least four environments, two sockets with at least eight allowed physical cores each, and at least 32 threads (`--num-threads`, or all those cores). `2` stops with an error when these are not met. |
| `--gxe-explicit-openmp-placement` | Runs a direct single-group multi-environment reference in a fresh worker process pinned to `--num-threads` physical cores of one socket in the launch CPU mask, with explicit OpenMP thread placement and NUMA memory binding. It requires `--gxe-native-backend direct`, `--gxe-env-cols`, `--gxe-parallel-environment-groups 1` and `--num-threads`, and stops if no socket has enough allowed cores. |
| `--gxe-explicit-openmp-memory-scope` | NUMA nodes bound under explicit placement, `selected-cpus` (default, the nodes of the chosen CPUs) or `selected-socket` (every node of their socket). Valid only with `--gxe-explicit-openmp-placement`. |

### CPU and memory placement

SUMMIT runs on the CPUs it was launched with, as set by `taskset` or a job scheduler. The main `summit` command reads these options at startup for LD scores, G×E, h², rg and manifests. Binary PCGC runs and subcommands do not use them; `summit pgs` has its own `--numa-mode` and `--numa-nodes`.

| Option | Meaning |
|---|---|
| `--numa-mode` | NUMA policy over `--numa-nodes`, `interleave` (default), `membind`, `cpunodebind` or `preferred`. `membind` is applied through libnuma before numerical libraries load and stops if libnuma is missing. The other modes rerun SUMMIT under `numactl` when it is installed, or else apply the policy through libnuma when it is available. |
| `--numa-nodes` | `all` (default) or a list such as `0` or `0,2-3`. `membind` nodes must be among those the process may use, and `preferred` takes one node. |
| `--decode-threads-cap` | Upper limit on threads that decode genotype blocks (default 32). The decoder uses the smaller of this cap and the compute thread count, `--num-threads` or else the number of CPUs the process may run on. |
