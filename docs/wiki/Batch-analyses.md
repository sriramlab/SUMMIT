# Batch analyses

When many traits share an LD-score and annotation model, `summit fit` loads the shared inputs once. For most
studies `--matrix` and a `summit sumstats` output are enough. The tables of pairs and models and the fast modes
below are intended for large batches and many annotation models. The names of the options use the word manifest
for these tables.

## Many heritability estimates

`summit fit --sumstats` estimates h² of every trait in one `summit sumstats` output,
or of every summary-statistic file in a directory.

```bash
summit fit --sumstats gwas/traits.sumstats --ldscores ld/reference \
  --annot annotations.tsv --out results/h2
```

The results go to `results/h2.results.tsv`, one row per trait. For hundreds of
traits, `--h2-batch-fast` reads the summary statistics in parallel batches. It
computes the terms that depend only on the LD scores and annotations once, and
reuses them for every trait. It needs the chromosome jackknife (`--njack chr`), and
it then gives the same estimates and standard errors as the regular mode.

```bash
summit fit --sumstats sumstats/ --ldscores ld/reference --annot annotations.tsv \
  --h2-batch-fast --njack chr --h2-batch-size 4 --h2-workers 2 --threads 4 --out results/h2
```

`--h2-batch-size` sets the number of traits held in memory at once (default 4),
and `--h2-workers` the number of processes that read summary-statistic files
(default 4). Fast h² supports only the default Haseman-Elston (HE) weighting and
the chromosome jackknife. For a block count given as `--njack N`, the weighting
of LD score regression (`--weight-mode ldsc`), `--long-range-se` or
`--jk-traces`
([`summit ldscore`](LD-scores.md#long-range-ld-and-jackknife-standard-errors)),
use the regular mode.

For repeated annotation models, add `--h2-cache-dir cache/h2`. The default read-and-write cache can be reused
when the SNP order is identical. After building it, `--h2-cache-mode read` prevents new entries, and
`--h2-cache-only` prepares or verifies entries without fitting.

Each cached trait needs about 8.125 bytes per SNP, for its values and for a flag that indicates whether the
trait has the SNP. `--h2-workers`, `--h2-batch-size` and `--threads` control different resources, and increasing
all three can increase memory substantially.

## Many genetic correlations

`--matrix` estimates h² of each trait and rg of every pair
([`summit fit`](Heritability-and-genetic-correlation.md#many-traits) describes its
output directory).

```bash
summit fit --sumstats gwas/traits.sumstats --trait ldl,hdl,tg --ldscores ld/reference \
  --matrix --out results/lipids
```

Traits of one `summit sumstats` output use the overlapping covariance stored with them. Text files do not
contain this value. SUMMIT then estimates the overlapping covariance from the summary statistics, which is less
precise ([`summit fit`](Heritability-and-genetic-correlation.md#genetic-correlation)). If the GWAS of different
outputs or files have no people in common, `--no-overlap` sets the overlapping covariance of their traits to 0.

For other sets of pairs, or a supplied overlapping covariance, write a table of
pairs with one pair per row. Separate the fields with tabs, as in this example.

```text
phen1	phen2	sumstats1	sumstats2	overlap_covariance	cov_rank1	cov_rank2
trait_a	trait_b	trait_a.sumstats	trait_b.sumstats	0	0	0
```

`overlap_covariance`, `cov_rank1` and `cov_rank2` are optional. A covariate rank
belongs to a summary-statistics file. Give it in at least one row where the file
appears. Other rows may leave the cell blank, and two different values for one file
stop the run. A file without a value in any row uses its `COV_RANK` column, or 0.
The results table reports the rank each trait was fitted with. The previous form
`summit --make-rg-manifest` builds a table of pairs with the overlapping covariance
computed from participant-level phenotypes
([Commands and options](Commands-and-options.md#rg-manifests)).

```bash
summit fit --sumstats pairs.tsv --ldscores ld/reference.gw.ldscore.gz \
  --rg-manifest-fast --out results/rg
```

A table of pairs gives the same outputs as `--matrix`. `results/rg` is a directory
with `manifest.results.tsv`, one row per pair, `batch.log` and one log per pair, and
`results/rg.run.json` records the run. `--rg-fast-no-pair-logs` leaves out the
logs of the pairs.

Fast rg (`--rg-manifest-fast`) requires a finite overlapping covariance in every
row, supplied or stored, HE weighting, jackknife standard errors and LD scores
without a `V` column (`summit ldscore --snp-var-weights-off`). Regular tables of
pairs can mix supplied and estimated overlapping covariances. Use the regular mode
for other weighting or uncertainty methods. With the chromosome jackknife
(`--njack chr`) fast rg reproduces regular fits with a supplied overlapping
covariance. With `--njack N`, fast rg defines its blocks before the filtering of
each pair and may assign blocks differently from the regular mode.

## Many annotation models

Store all unique annotation columns and the corresponding LD scores once. A table
of models selects the columns of each model. `model` names the model, `bins` lists
its annotation columns, and `aliases` gives the names under which the results
report those columns, such as `rg__focal`. Every model must use the same aliases
in the same order, and all models then share the columns of the results table.
Separate the fields with tabs, as in this example.

```text
model	bins	aliases
model_a	["base","annotation_a"]	["base","focal"]
model_b	["base","annotation_b"]	["base","focal"]
```

```bash
summit fit --sumstats pairs.tsv --rg-manifest-fast --rg-model-manifest models.tsv \
  --ldscores union.gw.ldscore.gz --annot union.annot.tsv --njack chr --out results/models
```

SUMMIT loads shared traits and SNP statistics once, then fits each model.
`results/models/manifest.results.tsv` has one row per model and pair, with the model
in its first column, and `results/models/MODEL/` holds the logs of the pairs. Verify
that shared columns are identical before combining existing annotation files.

PGS batching is described in [Polygenic scores](Polygenic-scores.md).

## Many one-context fits

`summit fit gxe` fits one trait per run ([G×E models](GxE-models.md)). The previous
form `summit --gxe-fit-batch FILE`, which has no new form, fits many traits against
one G×E reference in one run. FILE is a JSON file that names the reference, the
three files of each trait from `summit sumstats gxe` and an output prefix for each
trait. Relative paths are read from the folder of FILE.

```json
{"kind": "summit.gxe.fit_batch", "schema_version": 1,
 "reference": "ld/cohort.age.gxe.ref.json",
 "traits": [{"name": "ldl", "out": "fits/ldl",
             "gwas": "gwas/cohort.age.ldl.gxe.gwas.tsv.gz",
             "gwis": "gwas/cohort.age.ldl.gxe.gwis.tsv.gz",
             "moments": "gwas/cohort.age.ldl.gxe.moments.json"}]}
```

```bash
summit --gxe-fit-batch batch.json --out fits/batch
```

The outputs of `summit fit gxe` are written for each trait under its prefix, here
`fits/ldl.gxe.results.tsv` and `fits/ldl.gxe.fit.json`, and `fits/batch.gxe.log`
records the run. The run writes the results of every trait or of none, and it
stops when any of these files already exists.

## Cross-trait response models

For models of how the genetic effects on two traits respond to the same context,
the Python class `CrossTraitBatch` in `summit.ldscore.generalized_gxe_cross_trait_batch`
computes the terms of many trait pairs in one pass over the genotypes. Each trait
keeps its own people and covariates.
[Cross-trait response models](Cross-trait-analysis.md) describes the workflow and
the interpretation.
