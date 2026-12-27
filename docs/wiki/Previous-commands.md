# Previous commands

SUMMIT accepts two forms of its command lines. The guides use the form
`summit COMMAND [KEYWORD ...] --option value`. This page lists the previous
form, which keeps working and gives the same results, for reading and updating
existing scripts. Options that a new command does not list are passed unchanged
to the step that does the work. Every older option therefore also works in the
new form, except in `summit fit --geno --pheno`, which runs several steps and
refuses them. `summit COMMAND --help-all` adds the options of each step that the
command runs, and `summit --help-flags` lists every option of the previous form.
`--dry-run` on a new command prints the older command line that it runs.

## Option names

| Previous option | New option |
|---|---|
| `--h2 FILE` | `--sumstats FILE` |
| `--rg A,B` | `--sumstats A B` |
| `--num-threads` | `--threads` |
| `--suppress` | `--quiet` |
| `--env` | `--contexts` |
| `--gxe-env-cols` | `--context` |
| `--gxe-pheno` | `--pheno` |
| `--gxe-pheno-cols`, `--pheno-cols` | `--trait` |
| `--gxe-overwrite` | `--overwrite` |
| `--relative-pairs` | `--pairs` |
| `--spec` of `summit pgs` | `--config` |
| `--models` of `summit pgs score` | `--weights` |
| `--pgen` of `admixed-ld tractor-gwas` | `--geno` |
| `--step` (variants per block) of `admixed-ld` | `--block-size` |

In the new commands `--spec` reads a file of options written by `--dump-spec`, and
`--step` names the step of a command ([Commands and options](Commands-and-options.md)).

## `summit ldscore`

| Previous form | New form |
|---|---|
| `summit --geno G --out O` | `summit ldscore --geno G --out O` |
| `summit --geno G --ld-wind-kb 1000 --out O` | `summit ldscore --geno G --ld-wind-kb 1000 --out O` |
| `summit --geno G --relative-pairs P --out O` | `summit ldscore relatives --geno G --pairs P --out O` |
| `summit relatives longrange` | `summit ldscore relatives --step longrange` |
| `summit relatives traces` | `summit ldscore relatives --step traces` |
| `summit --geno G --env E --out O` | `summit ldscore gxe --geno G --contexts E --out O` |
| `summit pcgc-cross prepare CONFIG` | `summit ldscore binary --config CONFIG` |
| `summit local-ancestry markers` | `summit ldscore ancestry --step markers` |
| `summit local-ancestry merge` | `summit ldscore ancestry --step merge` |
| `summit admixed-ld reference` | `summit ldscore admixed --step panel` |
| `summit admixed-ld clean-panels` | `summit ldscore admixed --step clean` |
| `summit admixed-ld derive` | `summit ldscore admixed --step derive` |
| `summit admixed-ld release` | `summit ldscore admixed --step release` |
| `summit admixed-ld curve` | `summit ldscore admixed --step curve` |
| `summit admixed-ld bins` | `summit ldscore admixed --step bins` |
| `summit admixed-ld sample-factors` | `summit ldscore admixed --step sample-factors` |
| `summit admixed-ld compose` | `summit ldscore admixed --step compose` |

## `summit ldmatrix`

| Previous form | New form |
|---|---|
| `summit admixed-ld matrix` | `summit ldmatrix admixed` |
| `summit admixed-ld finemap-variance` | `summit ldmatrix admixed --step variance` |

## `summit sumstats`

| Previous form | New form |
|---|---|
| `summit --gxe-score-reference REF --geno G --env E --gxe-pheno P --out O` | `summit sumstats gxe --ldscores REF --geno G --contexts E --pheno P --out O` |
| `summit quantile phenotypes`, then a GWAS of the 11 phenotypes | `summit sumstats quantile --geno G --pheno P --trait T --out O` |
| `summit relatives moments` | `summit sumstats relatives` |
| `summit relatives append` | `summit sumstats relatives --step append` |
| `summit relatives cross-m12` | `summit sumstats relatives --step cross-m12` |
| `summit admixed-ld tractor-gwas` | `summit sumstats ancestry` |
| `summit admixed-ld tractor-sumstats` | `summit sumstats ancestry --step import` |

## `summit fit`

| Previous form | New form |
|---|---|
| `summit --h2 S --ldscores L.gw.ldscore.gz --out O` | `summit fit --sumstats S --ldscores L --out O` |
| `summit --rg S1,S2 --ldscores L.gw.ldscore.gz --out O` | `summit fit --sumstats S1 S2 --ldscores L --out O` |
| `summit --rg pairs.tsv --ldscores ...` (a table of pairs, [Batch analyses](Batch-analyses.md#many-genetic-correlations)) | `summit fit --sumstats pairs.tsv --ldscores ...` |
| `summit --h2` or `--rg` with related-pair moments (a `REL_M` column) | `summit fit relatives ...` when the LD scores have `LD_REL` columns (made by `summit ldscore relatives`); otherwise `summit fit ...` |
| `summit --gxe-fit REF --gxe-gwas S.gxe.gwas.tsv.gz --gwis S.gxe.gwis.tsv.gz --gxe-moments S.gxe.moments.json` | `summit fit gxe --ldscores REF --sumstats S` |
| `summit --binary-method pcgc --make-binary-sumstats T --geno G --out M`, then `summit --binary-method pcgc --h2 M.binary.sumstats.npz --ldscores M.binary.ldscores.npz` | `summit fit binary --geno G --pheno T --out O` |
| `summit --binary-method pcgc --h2 M.binary.sumstats.npz --ldscores M.binary.ldscores.npz` | `summit fit binary --sumstats M` |
| the same with `--binary-context-columns` | `summit fit binary gxe ...` |
| `summit pcgc-cross fit` | `summit fit binary --step cross` |
| `summit quantile plan` | `summit fit quantile` |
| `summit quantile collect` | `summit fit quantile --step collect` |
| `summit relatives direct` | `summit fit direct` |
| `summit admixed-ld track-rg` | `summit fit ancestry` |
| `summit local-ancestry test` | `summit fit ancestry --step test` |

## Other commands

| Previous form | New form |
|---|---|
| `summit propagate loadings` | `summit propagate --step loadings` |
| `summit propagate predict` | `summit propagate --step predict` |
| `summit quantile report` | `summit report quantile` |
| `summit reference inspect REF` | `summit report REF` |
| `summit pgs inspect WEIGHTS` | `summit report WEIGHTS` |
| `summit pgs fit --spec S` | `summit pgs --config S` |
| `summit pgs score --spec S --models W` | `summit pgs --config S --weights W` |
| `summit pgs scale --geno G` | `summit pgs --step scale --geno G` |
| `summit pgs plan --spec S` | `summit pgs --step plan --config S` |
| `summit epistasis STEP` | `summit epistasis --step STEP` |

The steps of `summit epistasis` keep their names, which are `make-inputs`,
`prepare`, `prepare-traits`, `train-direction`, `scale-free`, `fit`, `combine`,
`followup`, `scale-test` and `scale-test-honest`.

## Commands without a new form

These commands keep only their previous form.

| Command | What it does |
|---|---|
| `summit --gxe-fit-batch` | one-context G×E fits of many traits in one run ([Batch analyses](Batch-analyses.md#many-one-context-fits)) |
| `summit --make-rg-manifest` | a table of trait pairs with the overlapping covariance computed from phenotype files ([Commands and options](Commands-and-options.md#rg-manifests)) |
| `summit reference plan` | the work and memory plan of the LD scores of G×E with several contexts, without computing them ([Multiple environments](Multiple-environments.md)) |
| `summit reference zpass` | the cross-trait terms of those LD scores, one chromosome at a time ([Cross-trait response covariance](Cross-trait-response-covariance.md)) |
| `summit --make-binary-sumstats` without a fit | PCGC moments alone; `summit fit binary --geno` prepares the moments and fits them in one run |
