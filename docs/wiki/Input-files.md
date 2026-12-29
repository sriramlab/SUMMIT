# Input files

Use the same genome build, SNP naming and annotation definitions throughout an
analysis. The examples below use invented IDs.

## Genotypes

`--geno` accepts a `.bed` or `.pgen` filename, or a prefix with one complete set
of files.

| Format | Files |
|---|---|
| PLINK 1 | `.bed`, `.bim`, `.fam` |
| PLINK 2 | `.pgen`, `.pvar`, `.psam` |

PGEN input must contain biallelic diploid variants. The PVAR can be plain text or
compressed by PLINK 2 (`.pvar.zst`, which needs the Python package `zstandard`). Stored
fractional dosages are retained, and missing values are mean-imputed, except in
`summit sumstats`, `summit ldmatrix`, `summit pgs loco`, `summit relatives find` and the steps of
[Multiple environments](Multiple-environments.md). These read hard calls (each dosage
rounded to the nearest genotype, as `plink2 --make-bed` would write it) with the ALT
allele as A1, and warn when a file holds dosages. The table below marks each command that reads hard calls. Convert BGEN
input before running SUMMIT. If both genotype formats share a
prefix, give the file name of the one to use.

Genotypes in one set of files per chromosome are read as one with `@` in place of the chromosome number, for
example `--geno geno/chr@` for `geno/chr1.pgen` to `geno/chr22.pgen`. `summit sumstats` (except with `gxe` or
`relatives`), `summit ldmatrix`, `summit pgs loco`, `summit relatives find` and the steps of [Multiple
environments](Multiple-environments.md) accept it. The files must list the same people in the same order. A
chromosome without files is left out with a warning. The other commands need one set of files for all
chromosomes, which `plink2 --pmerge-list` creates.

The table lists the formats that each command reads.

| Command | PLINK 1 | PGEN |
|---|---|---|
| `summit ldscore` with no keyword, `gxe`, or `relatives` (its default step) | yes | yes |
| `summit relatives find` | yes | yes, as hard calls |
| `summit ldscore relatives --step traces` or `--step longrange` | yes | no |
| `summit ldscore ancestry --step merge`, `summit fit ancestry --step test`, `summit fit direct` | yes | no |
| `summit ldscore admixed`, `summit ldmatrix admixed` | yes | yes |
| `summit ldmatrix` with no keyword | yes | yes, as hard calls |
| `summit sumstats` with no keyword, `binary`, `quantile`, `longitudinal` or `genes` | yes | yes, as hard calls |
| `summit sumstats survival` | yes | yes, as hard calls |
| `summit sumstats gxe`, `summit sumstats relatives` | yes | no |
| `summit sumstats ancestry` | no | phased PGEN with local-ancestry calls |
| `summit fit --geno` (through `summit sumstats`) | yes | yes |
| `summit fit binary --geno` ([PCGC](Binary-traits-and-PCGC.md)) | yes | yes |
| `summit pgs loco` | yes | yes, as hard calls |
| `summit pgs` with no keyword, `summit epistasis` | yes | yes |

A step that reads PLINK 1 files only stops on PGEN input and prints the command that converts the files
([Troubleshooting](Troubleshooting.md#genotype-input-is-ambiguous-or-unsupported)). Symbolic links to genotype
files work with every command. On macOS, G×E analyses read PLINK 1 files only
([Installation](Installation.md#requirements)).

G×E models with several contexts, fitted through the Python interface, have their
own rules ([Multiple environments](Multiple-environments.md)).

## GWAS summary statistics

Text summary statistics are whitespace-delimited tables with a header, plain or compressed (`.gz`, `.zst`).

| Meaning | Accepted columns |
|---|---|
| SNP ID | `SNP`, `ID`, `snp`, `id` |
| Effect allele | `A1`, `ALT` |
| Other allele | `A2`, `REF` |
| Sample size | `N`, `OBS_CT` |
| Effect estimate | `BETA`, `beta` |
| Standard error | `SE`, `STDERR`, `se`, `stderr` |

```text
SNP A1 A2 N BETA SE
sim_variant_000001 A C 50000 0.01 0.005
```

When a table has both `A1` and `ALT`, `A1` is the effect allele. In plink2 `--glm` tables, which have `REF`,
`ALT` and `A1` but no `A2`, the other allele is the one of `REF` and `ALT` that differs from `A1`.

SUMMIT requires BETA and SE from a least-squares regression of the phenotype on allele
count in unrelated people, such as PLINK 2 `--glm` for a quantitative trait or `summit
sumstats`. A table with Z alone cannot be used. For a GWAS that includes relatives, see
[Related individuals](Related-individuals.md). Statistics from mixed models have to be
scaled first ([below](#statistics-of-mixed-model-programs)). Logistic regression and an
inverse-variance-weighted meta-analysis of least-squares GWAS give the quantities that
SUMMIT uses only approximately ([Methods](Methods.md)). For a 0/1 trait, use
linear-probability estimates, those of a least-squares regression of the 0/1 phenotype.
With them, h² is on the observed 0/1 scale ([`summit
fit`](Heritability-and-genetic-correlation.md#inputs)).

Use each SNP's observed sample size in `N`, without replacing varying values by the
file maximum. SUMMIT uses each SNP's N in the expected value of its statistic under
no genetic effect and in the regression weights. For rg, see the sample-overlap assumptions in
[`summit fit`](Heritability-and-genetic-correlation.md#genetic-correlation).

Optional `REL_M` gives, for each SNP, the part of its squared association statistic that comes from
products of related pairs' phenotypes, for a GWAS that includes relatives. `summit fit` subtracts it
when estimating h². The output directory of `summit sumstats --pairs` already holds what h² and rg
need. For a GWAS computed with another program, `summit sumstats relatives` computes `REL_M` from
individual-level data, and rg also needs `--rel-m12`, the related pairs' part of the products of the
two traits' statistics, which `summit sumstats relatives --step cross-m12` writes ([Related
individuals](Related-individuals.md)).

Optional `COV_RANK` or `P_EFF` gives the number of GWAS covariates other than the intercept,
counting each indicator column of a categorical covariate. `--cov-rank` overrides it, with one value
for every file or one per file in the order of the files. For linearly independent covariates this
count is their rank, and h² and rg then reproduce Haseman–Elston (HE) regression on the GWAS sample
exactly. Without it the value is 0, and h² is about (n − p − 1)/(n − 1) times the exact value for p
covariates and n people. The difference matters only when p is not small relative to n.
[Methods](Methods.md) explains the calculation.

`summit fit` also reads traits of a `summit sumstats` output, named
`PREFIX.sumstats:TRAIT`, which carry their own covariate rank
([`summit sumstats`](Summary-statistics.md#output)). Every command also writes a
run record ([Reports](Reports.md#run-records)).

PCGC (phenotype-correlation genotype-correlation regression) estimates h² of 0/1 traits on the liability
scale. It uses moments prepared from individual binary outcomes and genotypes. The
[PCGC guide](Binary-traits-and-PCGC.md#inputs) describes its sample table, the disease
risks and the population genotype scale, the mean and standard deviation of each
SNP in the population. PCGC matches annotation rows by their `SNP` column, which
must list every genotype SNP once, and reads `CHR`, `BP`, `POS` and `CM` as
positions. An annotation file in the layout of
[LD scores and annotations](#ld-scores-and-annotations), with its metadata block,
therefore works for PCGC unchanged.

### Statistics of mixed-model programs

BOLT-LMM, REGENIE and similar programs subtract from the trait its prediction from the other chromosomes, and
test each variant on the remainder. In unrelated people their effects are on the scale of the trait, but their
standard errors correspond to the smaller variance of the remainder. If they are used as least-squares
statistics, h² is overestimated, by about 10% for a predictor that explains 10% of the variance. `summit
sumstats mixed` converts them to the scale of the whole trait, and `summit fit` can then use them for h² and rg.
The status is experimental.

```bash
summit sumstats mixed --sumstats bolt/trait_a.stats.gz --n 50000 --variance 0.95 --out scaled/trait_a
summit fit --sumstats scaled/trait_a.scaled.tsv.gz --ldscores ld/cohort --out results/trait_a
```

`bolt/trait_a.stats.gz` is the BOLT-LMM output for one trait in 50,000 people, and `ld/cohort` is the prefix of
[LD scores](LD-scores.md) from `summit ldscore`. The first command writes `scaled/trait_a.scaled.tsv.gz`.

| Option | Meaning |
|---|---|
| `--sumstats FILE` | statistics of one trait with the columns of BOLT-LMM, REGENIE, fastGWA or SAIGE. The frequency of the tested allele, BETA and SE are needed. From a REGENIE file SUMMIT uses the additive tests |
| `--variance V` | variance of the trait after its covariates, in the units of BETA. It is close to 1 for a rank-normalized trait whose covariates explain little. The file does not contain it, and h² is inversely proportional to it |
| `--n N` | people in the analysis, for a file without a column of sample sizes (BOLT-LMM) |

The log reports the share of the trait's variance that remains for each chromosome, measured from the standard
errors of its common variants. The share should be below 1. With a share above 1.05 the command stops, since the
variance or the number of people is then wrong.

The scaling is for GWAS of unrelated people. With relatives in the sample the noise of the statistics also
depends on the kinship and on the environment that relatives share, which the file does not report. For such a
sample use `summit pgs loco --pairs` and `summit sumstats --loco` ([Whole-genome
predictors](Whole-genome-predictors.md)). Logistic statistics, whose effects are log odds ratios, cannot be
used. The h² can be lower than that of least-squares statistics, for the reason given in [Whole-genome
predictors](Whole-genome-predictors.md#example).

For rg with another trait, leave out `--pheno-rg` and `--overlap-covariance-rg` when the two GWAS have people in
common. `summit fit` then estimates the [overlapping
covariance](Heritability-and-genetic-correlation.md#genetic-correlation) from the statistics, which is also
valid for statistics computed after subtraction of a predictor. For GWAS without people in common, use
`--overlap-covariance-rg 0`.

## Files used for inference

Every fit reads two kinds of file. The reference file contains LD scores or similar terms computed from
genotypes. The trait summary contains each trait's summary statistics. G×E and PCGC fits use their own formats
for both, listed below with the command that writes each.

| Workflow | Reference file | Trait summary |
|---|---|---|
| Additive h² and rg | LD scores, usually `.ldscore.gz`, from `summit ldscore` | text summary statistics with BETA and SE, or `PREFIX.sumstats:TRAIT` |
| One-context G×E | `.gxe.ref.json`, which lists the reference files, from `summit ldscore gxe` | per trait, the additive statistics `.gxe.gwas.tsv.gz`, the genome-wide interaction statistics (GWIS) `.gxe.gwis.tsv.gz` and `.gxe.moments.json`, from `summit sumstats gxe` |
| G×E with several contexts | `.generalized-gxe-variant-ldscore-v1.npz` | `.generalized-gxe-trait-summary-v1.npz`, both from the Python interface ([Multiple environments](Multiple-environments.md)) |
| PCGC, additive or G×E | `.binary.ldscores.npz` | `.binary.sumstats.npz`, both from `summit fit binary --geno` |

`summit fit binary --geno G --pheno T --out O` computes both sets of PCGC moments,
writes them as `O.moments.binary.sumstats.npz` and `O.moments.binary.ldscores.npz`,
and fits them. `summit fit binary --sumstats O.moments` fits saved moments again.
These trait summaries hold the PCGC score products without the terms of each
person with themselves, and any requested summaries of their uncertainty. The NPZ
files keep multidimensional arrays that a table of BETA and SE cannot hold.

A G×E or PCGC trait summary records the reference file it was computed with. Before fitting, SUMMIT compares the
preparation records and the checksums of the arrays, and refuses a reference file that does not match. The files
can be renamed or moved. Use the reference file saved with the summary, because one computed again with other
random vectors is a different estimate. PCGC moments depend on the disease-risk model and on the people
analyzed. Changes to risks, prevalence, genotype scale or sample selection therefore need new moments ([Binary
traits](Binary-traits-and-PCGC.md)).

`summit fit binary --sumstats FILE.binary.npz` without `--ldscores` reads PCGC
moments stored as a single file, which
`summit fit binary --geno ... --binary-output-format combined` writes. Given a
prefix, `--sumstats PREFIX` finds the moments in either form. See
[Generalized G×E PCGC](Generalized-GxE-PCGC.md#matching-reference-and-summary-files)
for the matching rules.

## LD scores and annotations

LD-score and annotation files begin with a block of metadata columns named `CHR`,
`BP`, `SNP` and, optionally, `CM`, in any order. They are matched by name, and LDSC
and PLINK layouts such as `CHR SNP CM BP` work as they are. LD-score files then have
an optional `V` column, the LD-score columns, and optional `LD_REL_<column>`
columns. A metadata name after the first data column, a missing `CHR`, `BP` or
`SNP`, or a repeated metadata name is an error. V marks LD scores that weight each
SNP by its share of variance left after covariate adjustment
([`summit ldscore`](LD-scores.md#covariates-and-snp-variance-weights)). LD_REL holds
the related pairs' share of each LD score
([Related individuals](Related-individuals.md)). Files without these columns give
ordinary LD-score fits. `V` and names beginning with `LD_REL` are reserved and
cannot be annotation names. An annotation file has one of two layouts.

- The metadata block (`CHR`, `BP`, `SNP`, optional `CM`, in any order) and named
  annotation columns.
- A numeric matrix with one row per SNP, optionally headed by column names.

`summit fit` matches an annotation with the metadata block to the LD scores by SNP
ID and checks the positions. The rows of a numeric matrix follow the SNP order of
the LD-score file, or of a `.bim` file given with `--bim`. For `summit ldscore`,
the rows follow the SNP order of the genotype files. Annotation values must be
finite and non-negative, and `summit ldscore` refuses negative values. Omit
`--annot` for a single-component model. Disjoint classes and overlapping
annotations are interpreted differently
([`summit fit`](Heritability-and-genetic-correlation.md#interpretation)).

For chromosome-split files of h² and rg fits, `@` expands to chromosomes 1–22, for
example `reference/chr@.gw.ldscore.gz`.

## Covariates, contexts and phenotypes

These tables have a header with `FID IID` followed by named data columns.
`summit sumstats` with no keyword or with `binary`, `longitudinal` or `genes`, and `summit pgs loco`,
also accept `IID` alone in their phenotype and covariate tables. The other commands need both `FID` and `IID`.

```text
FID IID cov1 cov2
SIM000001 SIM000001 0.2 -0.4
```

`summit sumstats` splits a table at tabs when tabs delimit its header, and at any white
space otherwise. An empty field between tabs is a missing value. In a table delimited
by spaces, write `NA`. A row with more or fewer fields than the header, or a repeated column
name, stops the command.

A table of repeated readings (`--readings` of `summit sumstats longitudinal`) follows the same rules with one
row per reading, and a person can have many rows ([Longitudinal traits](Longitudinal-traits.md)).

An event-time trait of `summit sumstats survival` has two or three columns in the phenotype table. `NAME` is 1
for a person with the event and 0 for a person without it, `NAME_time` is the time of the event or the end of
follow-up, and the optional `NAME_entry` is the time from which the person is followed
([Event times](Event-times.md)).

Keep IDs as strings. `summit sumstats` and `summit pgs loco` code the covariate columns named with
`--categorical` as indicator columns. The other commands need numeric covariates,
and categorical fixed effects must be coded as indicator columns before use. The
contextual Python and PGS interfaces can apply saved categorical coding.

Missing values differ by command. `summit sumstats` with no keyword or with
`binary`, `survival`, `longitudinal` or `genes`, and `summit pgs loco`, read `NA`, `N/A`, `na`, `nan`,
`NaN`, `-9` and empty fields as missing, and `--missing-values` changes the list.
The G×E commands use the list of `--gxe-missing-values`, and the overlapping
covariance from phenotype files uses those of `--pheno-rg-missing-values` and
`--pheno-rg-cov-missing-values`
([Commands and options](Commands-and-options.md)).

A context table (`--contexts`) has `FID IID` and one column per context, an
exposure such as age, sex or a treatment. Each context column is fitted as its own
one-context model. By default `summit ldscore gxe` and `summit sumstats gxe` use
every column, and `--context` limits them to the listed columns. `summit fit gxe`
fits one context per run ([G×E models](GxE-models.md)). `summit sumstats gxe` stops when a trait is missing
for anyone in the sample of the G×E LD scores, and the message gives the count.
Compute those LD scores on people with complete traits, or score a trait measured
in some of them with `--gxe-population-reference`, with a row for every person and
`NA` for those not measured
([A different study cohort](GxE-models.md#a-different-study-cohort)).

A keep file (`--keep`) lists the people to analyze. `summit sumstats` with no
keyword or with `binary`, `survival`, `longitudinal` or `genes`, `summit pgs loco`, `summit ldmatrix` and
`summit relatives find` read `FID IID` or `IID` per line, with an optional header
line. `summit pgs --step scale`
reads a table with a `FID IID` header. The other steps read `FID IID` per line
without a header, as PLINK does. For PGS, each trait can also declare its own
sample subset ([Polygenic scores](Polygenic-scores.md)).
