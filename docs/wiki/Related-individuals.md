# Related individuals

SUMMIT estimates SNP heritability (h²) and genetic correlation (rg) from GWAS summary statistics and LD scores, and
these estimators assume that the people in the GWAS are unrelated. Close relatives share genetic variants that the SNPs
do not tag, and often their environment. Their phenotypes are therefore more alike than their SNP genotypes predict,
and including them inflates the estimates. Pruning to an unrelated set avoids this but discards people. The loss
matters most in small or admixed cohorts.

The keyword `relatives` keeps every person and removes the related pairs from the estimating equations instead. The
GWAS runs on everyone as usual. SUMMIT then computes, from the genotypes and phenotypes, each trait's related-pair
moment `REL_M`. It is the part of the SNPs' squared association statistics that comes from products of related
people's genotypes and phenotypes. By default it is one number per trait. It is added to the summary statistics as a
constant column, and the fit subtracts it. The estimate stays unbiased for any phenotypic covariance between relatives.
The keyword `direct` uses siblings to estimate the heritability of direct genetic effects
([Direct genetic effects](#direct-genetic-effects)). [Methods](Methods.md#related-individuals) gives the estimating
equations. The keyword does not combine with `binary`, and h² on the liability scale
([PCGC](Binary-traits-and-PCGC.md)) is outside the scope of this page. A 0/1 trait with a least-squares GWAS works as
described here and gives h² on the observed scale.

`N_eff = n − p − 1` is the number of people with the trait less the p covariates and the intercept. The
Haseman–Elston (HE) scale is the scale of SUMMIT's estimating equations. On it each SNP's squared association statistic
is `(x'y)² / N_eff`, with genotype x and phenotype y adjusted for the covariates and scaled to sum of squares `N_eff`.
`V` is each SNP's
variance weight, the share of its variance that the GWAS covariates leave
([LD scores](LD-scores.md#covariates-and-snp-variance-weights)).

| Command | What it makes | Status |
|---|---|---|
| `summit sumstats relatives` | each trait's `REL_M` (`OUT.rel_m.tsv`), in one pass over the genotypes | validated |
| `summit sumstats relatives --step append` | summary statistics with a `REL_M` column | validated |
| `summit sumstats relatives --step cross-m12` | the related pairs' term `REL_M12` of a pair of traits, for rg | validated |
| `summit ldscore relatives` | in-sample LD scores with the related pairs' share of each score (`LD_REL_*` columns) | validated |
| `summit ldscore relatives --step longrange` | the long-range LD terms that correct jackknife standard errors | validated |
| `summit ldscore relatives --step traces` | trace terms for an exact rescaling of the jackknife | validated |
| `summit fit relatives` | h² and rg with the related pairs excluded, as `summit fit` does, after checking that the LD scores have `LD_REL_*` columns | validated |
| `summit fit direct` | heritability of direct genetic effects, from sibships | experimental |

`bash example/related_individuals.sh` runs the whole workflow on synthetic sibling pairs, and
`bash example/direct_effects.sh` runs the direct-effects analysis on synthetic sibships.

## Inputs

- Genotypes of the GWAS as PLINK 1 files (`.bed`, `.bim`, `.fam`). `summit ldscore relatives` also reads PGEN, and the
  other steps of this page read PLINK 1 files only ([Input files](Input-files.md#genotypes)).
- A phenotype table with `FID IID` followed by one or more phenotype columns, as given to the GWAS.
- The GWAS covariates, `FID IID` followed by numeric columns, without an intercept column. Use exactly the covariates of
  the GWAS, genotype PCs included, and write missing values as NA.
- A pair table with `IID1 IID2`, optionally `FID1 FID2` and a column of kinship or relatedness.
- Summary statistics from ordinary least squares on all people with those covariates, from `summit sumstats` or, for
  example, PLINK 2 `--glm`. Mixed-model statistics (BOLT-LMM, REGENIE, fastGWA) are not valid inputs.

The steps treat the covariate file in two ways. The related-pair step and the `longrange` and `traces` steps leave out
people without a row, or with a missing value, as a GWAS that drops them does, and the log gives the number without a
row. `summit ldscore relatives` leaves out people with a missing value and stops when a genotyped person has no row.

```text
IID1 IID2 RELATEDNESS
SIM000001 SIM000002 0.51
SIM000002 SIM000417 0.06
```

Listed pairs are closed into families (connected components) by default, and every within-family pair is excluded.
`--no-closure` excludes only the listed pairs. Without `--kinship-min`, every listed pair is used. With `--kinship-col`
and `--kinship-min`, only pairs above the threshold in that column are used, whether the column holds kinship or
relatedness (twice the kinship coefficient). A threshold of 0.0442 on relatedness, or 0.0221 on kinship, keeps
fourth-degree and closer relatives.

A GRM of LD-pruned SNPs adjusted for the genotype PCs and PC-Relate give practically the same families. KING-robust
overstates kinship for people of intermediate ancestry and should not define pairs in recently admixed cohorts. Compute
PCs on unrelated people and project the relatives onto them (PC-AiR). Families then do not form principal components of
their own.

## Heritability

The first command runs the GWAS on everyone. The related-pair step computes `REL_M` for every trait, `append` adds the
trait's value to its summary statistics, and `summit ldscore relatives` computes in-sample LD scores with the related
pairs' share. `summit fit relatives` then estimates h².

```bash
summit sumstats --geno study --pheno phenotypes.tsv --covar covariates.tsv --out gwas/study

summit sumstats relatives --geno study --pheno phenotypes.tsv --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --cross --out rel/study

summit sumstats relatives --step append --sumstats gwas/study.sumstats:height \
  --rel rel/study.rel_m.tsv --trait height --out gwas/height.rel.tsv

summit ldscore relatives --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --threads 16 --out ld/study

summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study --out fit/height
```

`--cross` also writes the values for genetic correlation ([Genetic correlation](#genetic-correlation)), and h² alone
does not need it. `append` reads one trait of the `summit sumstats` output, named as `gwas/study.sumstats:height`, or
any text table of summary statistics. Its `--trait` names the trait's row of the `REL_M` table. `append` writes the text
table named by `--out`, here `gwas/height.rel.tsv`. `summit fit relatives` reports h² in `fit/height.results.tsv` and
`fit/height.log`.

The related-pair step writes these files.

| File | Contents |
|---|---|
| `rel/study.rel_m.tsv` | one row per phenotype, `PHENO N N_COVARIATES PAIRS REL_M`, where `REL_M` is the related-pair moment per SNP on the HE scale (the mean over SNPs of the per-SNP moments, weighted by `V`) |
| `rel/study.rel_m12.tsv` | with `--cross`, the cross-trait value `REL_M12` of every pair of phenotypes |
| `rel/study.json`, `rel/study.log`, `rel/study.run.json` | the settings and counts of the run, its log and its run record |

One genotype pass gives the values of every phenotype, or of the columns named with `--trait`. Each phenotype keeps
its own complete-case sample, related pairs, covariate projection and `N_eff`, as in a GWAS that drops missing values.
Missing genotypes are mean-imputed. To first order in the missing fraction, this agrees with a complete-case GWAS. The
pass reads all genotypes and forms projected genotypes only for people in families. Its cost is therefore mainly
reading the genotypes, plus the number of related pairs times the number of SNPs. `REL_M` does not depend on allele
coding.

With `--annot annot.txt`, a partitioning annotation such as SUMMIT's MAF and LD bins, the table also has one
`REL_M_<class>` column per class for partitioned fits. Run `append` with the same `--annot`, and each SNP gets its
class's value. When the LD scores come from the GWAS sample, one value per trait gives the same point estimates as
per-SNP values, for the whole model and for each class. Only the jackknife changes, because each deleted block then
removes a share of the total in proportion to its SNPs (weighted by `V`). In UK Biobank simulations this moved standard
errors by less than 0.1% on average ([Simulations](#simulations)).

`--per-snp` also writes the exact per-SNP values, `rel/study.tsv.gz` (`CHR SNP BP A1 A2` and one `REL_M_<phenotype>`
column per phenotype), and `append` and `cross-m12` accept this file in place of the per-phenotype tables. It needs one
genotype pass per distinct complete-case sample, and with `--cross` it covers only pairs of phenotypes with the same
complete-case sample. A single `REL_M` value per trait is a weighted sum of phenotype products over all related pairs
and reveals little about any one pair. Per-SNP values computed from few pairs carry information about those people's
genotypes and phenotypes. Keep `--per-snp` output in the secure environment where it was computed.

When a summary-statistics file has a `REL_M` column, the fit subtracts it from each SNP's HE-scale moment. Annotations,
partitioned models and both jackknife designs, 200 SNP blocks and whole chromosomes (`--njack`), work unchanged. The log reports `c_rel`, the mean of `REL_M`
over SNPs, and the number of distinct `REL_M` values. SNPs with a missing `REL_M` are dropped. The fast batch modes
`--h2-batch-fast` and `--rg-manifest-fast` ([Batch analyses](Batch-analyses.md)) do not accept these columns.

A study that releases summary statistics can add the constant `REL_M` column itself, as it adds `COV_RANK`
([Input files](Input-files.md#gwas-summary-statistics)). Users then fit them with the related pairs excluded and need
nothing else, unless they compute LD scores in the same sample.

## LD scores

| LD scores | Use when | Fit with |
|---|---|---|
| A matched reference, or the study's unrelated subset | The LD-score sample has the ancestry composition of the full GWAS sample | `summit fit` |
| In-sample, on all GWAS people (`summit ldscore relatives`) | Admixed or structured cohorts | `summit fit relatives` |

In recently admixed cohorts, an unrelated subset chosen by kinship pruning can have a different ancestry composition
from the full cohort, and therefore different admixture LD. Its LD scores then misstate the LD of the full sample. In a
UK Biobank admixed cohort this lowered h² by about 9%, and in-sample LD scores removed the bias.

An in-sample LD score is computed from products of genotypes over all pairs of people in the sample, and the related
pairs contribute to it. `summit ldscore relatives` takes the same pairs and options as the related-pair step and writes
`ld/study.gw.ldscore.gz` with one `LD_REL_<column>` column per LD-score column. `LD_REL` is the part of that LD score
that comes from the related pairs. For summary statistics with `REL_M`, the fit subtracts `LD_REL` from the LD scores,
as `REL_M` removes the pairs' part of the association statistics. Otherwise it uses the LD scores unchanged, and the
log says which.

`summit fit relatives` runs the same fit as `summit fit` and also stops when the LD scores have no `LD_REL` columns.
Use it with in-sample LD scores. With LD scores from a matched reference, fit the same summary statistics with
`summit fit` and no keyword. It takes LD scores without `LD_REL` columns to come from unrelated people.

```bash
summit fit --sumstats gwas/height.rel.tsv --ldscores reference --out fit/height_reference
```

The LD-score step uses every person with complete covariates, regardless of missing phenotypes ([Inputs](#inputs)).
When a trait is missing for part of an admixed or structured cohort, compute its LD scores in its own people with
`--keep`, as the [simulations](#simulations) did. `LD_REL` is computed with the same people, covariates, annotation and
`V` weights as the LD scores. `--pairs` works with genome-wide LD scores of any annotation, partitioned or not. It does
not work with [windowed](LD-scores.md#windowed-ld-scores) or G×E LD scores.

LD scores that SUMMIT-MIX composes for an admixed sample without its genotypes
([Admixed samples](Admixed-cohorts-without-in-sample-LD.md)) hold the LD of all pairs of people, relatives included,
and have no `LD_REL` columns. The `REL_M` correction has not been checked with them. A GWAS fitted with composed LD
scores should leave out relatives above relatedness 0.0442
([Things to check](Admixed-cohorts-without-in-sample-LD.md#things-to-check)).

## Genetic correlation

Pair exclusion must cover both h² denominators and the cross-trait moment. After the related-pair step with `--cross`,
add `REL_M` to both traits' summary statistics, extract the pair's `REL_M12` and fit. The fit also reads each trait's
phenotypes from a file of its own (`--pheno-rg`, below). This Python code makes `height.tsv` and `bmi.tsv` from the
columns of `phenotypes.tsv`.

```python
import pandas as pd

phenotypes = pd.read_csv("phenotypes.tsv", sep=r"\s+")
for trait in ["height", "bmi"]:
    phenotypes[["FID", "IID", trait]].to_csv(f"{trait}.tsv", sep="\t", index=False, na_rep="NA")
```

```bash
summit sumstats relatives --step append --sumstats gwas/study.sumstats:bmi \
  --rel rel/study.rel_m.tsv --trait bmi --out gwas/bmi.rel.tsv
summit sumstats relatives --step cross-m12 --rel rel/study.rel_m12.tsv \
  --trait height,bmi --out rel/height_bmi.rel_m12.tsv

summit fit relatives --sumstats gwas/height.rel.tsv gwas/bmi.rel.tsv \
  --rel-m12 rel/height_bmi.rel_m12.tsv --ldscores ld/study \
  --pheno-rg height.tsv,bmi.tsv --pheno-rg-cov covariates.tsv,covariates.tsv --out fit/height_bmi
```

`rel/height_bmi.rel_m12.tsv` holds the pair's single `REL_M12` value. For a partitioned fit, give `cross-m12` the
annotation used in the related-pair step (`--annot`), and the file then holds each SNP's class value. `--rel-m12` also
accepts the value itself, or a per-SNP file from `--per-snp --cross`. SUMMIT requires `REL_M` in both files and
`--rel-m12`, because with only some of them the pairs would be removed from some estimating equations and kept in
others. With in-sample LD scores that carry `LD_REL`, the same LD-score file serves h² and rg.

The fit also needs the overlapping covariance of the two traits in HE scale, the covariance of each person's own two
phenotypes. It needs no change for relatives. `--pheno-rg` gives one phenotype file per trait, each with `FID IID` and
the trait in the last column. `--pheno-rg-cov` gives the covariate file of each
GWAS. `--overlap-covariance-rg` gives the value directly instead. `summit sumstats` also stores this covariance, but
`summit fit` uses the stored value only when both inputs are traits of that output. The appended tables of this
example are separate text files.

Two phenotypes measured in different complete-case samples are each projected and normalized in their own sample, as
in their GWAS. `REL_M12` then sums over related pairs with one member in each sample, with weights `sqrt(V_a V_b)`,
where `V_a` and `V_b` are the SNP's variance weights in the two samples. The same genotype pass computes it for every
pair of phenotypes. Its cost grows with the square of the number of phenotypes times the number of related pairs. In the EUR cohort below (40 phenotypes in 33
complete-case samples, 4,216 pairs) the pass took 35 minutes on 16 cores.

For many pairs, give `summit fit relatives` an rg manifest
([Batch analyses](Batch-analyses.md#many-genetic-correlations)) as the one `--sumstats` input. It is a table with
columns `phen1 phen2 sumstats1 sumstats2` and an optional `rel_m12` column holding each pair's `--rel-m12` file or
value.

## Inbreeding (optional)

Each person is also paired with themselves in the h² estimating equation, with the weight `K_ii`, the diagonal of the
GRM `K`. Inbred people have a larger `K_ii`. When their residual variance is also larger, for example because the
effects of untagged causal variants grow with inbreeding, the fit credits that excess to the SNPs. This happens in
related and unrelated samples alike. `--inbreeding` leaves these diagonal terms out of the equation as well, in the
same way as the related pairs.

```bash
summit sumstats relatives --geno study --pheno phenotypes.tsv --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --inbreeding --out rel/study_inbreeding
```

`append` then copies three more values, and the fit uses them whenever they are present. `REL_S` is the phenotype's
part from the diagonal terms, and the fit removes it from the phenotype side of the equation. `REL_DIAG` is their part
of the summed LD scores, the sum over people of the squared `K_ii`, less `N_eff`. `REL_LAMBDA` is the weight of the
residual variance in the equation once the diagonal terms are out. It arises because the projection on the covariates
links each person with the members of their related pairs.
With `--annot` there are class values too, with one `REL_DIAG_<class>` column per class. `REL_S` depends on the
phenotype, while `REL_LAMBDA` and `REL_DIAG` depend only on the genotypes, the covariates and the related pairs. The log
then says "diagonal terms left out of the estimating equations". The option also removes a small bias that the
covariate projection causes for related pairs.

With LD scores computed exactly in the GWAS sample, the estimate equals the individual-level method-of-moments
estimate whose first equation uses only pairs of different, unrelated people (tested to a relative difference of
1e-7). Leaving out the diagonal terms loses a little precision, because they also carry information. In exact
calculations for UK Biobank cohorts of 4,000 to 9,000 people (South Asian and African ancestry, 10 to 20 PCs), the
standard deviation of the estimate was 2% to 3% larger. In a European cohort of 15,000 it was less than 0.1% larger.
The bias it removed in these cohorts was a few percent of the standard error, about the same as this loss. The loss
falls with sample size, and the option is therefore most useful in large samples with much inbreeding. The extra
genotype pass projects the genotypes of everyone in each complete-case sample. This adds roughly one GWAS-sized
projection per sample.

For genetic correlation, run the related-pair step with `--cross --inbreeding`. `cross-m12` then also writes
`REL_S12`, the cross-trait value, and the fit leaves the diagonal terms out of both h² fits and the cross-trait
equations. This needs the values in both summary-statistics files and in the `--rel-m12` file. It also needs the
overlapping covariance in HE scale (`--pheno-rg` and `--pheno-rg-cov`, or `--overlap-covariance-rg`) instead of an
estimated intercept. Standard errors of rg must come from the jackknife (`--rg-se-method jackknife`, the default) or
the delta method (`delta`). SUMMIT stops with a message if any of these is missing. Both traits must also be measured
in the same people. For phenotypes in different complete-case samples the related-pair step writes no `REL_S12`, and
their rg is fitted from a run without `--inbreeding`.

`--per-snp` works with `--inbreeding` too. The run's `rel_m.tsv` and `rel_m12.tsv` hold the values, and `append` and
`cross-m12` read them next to the per-SNP table. The `--inbreeding` values are defined with the `V` weights. LDSC
weighting ([`--weight-mode ldsc`](Commands-and-options.md#ldsc-weighting)) uses LD scores without a `V` column, and
SUMMIT refuses the combination. A mean shift with inbreeding (inbreeding depression) is handled by adding an inbreeding coefficient to the covariates of the GWAS,
the related-pair step and the LD scores.

The `--inbreeding` values are one number per phenotype (and class). They give exact point estimates but leave the
deleted block's diagonal terms in every jackknife replicate. In UK Biobank cohorts, with 8 MAF and LD bins and 200
blocks, the jackknife standard error was within 1% of the exact replicate-wise value. With chromosome blocks it was
within 4%. Both errors were on the conservative side.

## Long-range LD correction of standard errors

This correction serves any admixed or structured sample, with or without relatives. Its `longrange` step runs under
the keyword `relatives` and needs no pairs.

The block jackknife captures the covariance of the moments within each block and misses the covariance between
blocks. In admixed and other structured samples that covariance comes from long-range LD and from the self-pair terms,
whose `K_ii` tracks ancestry on every chromosome. The jackknife standard error is then too small. `--long-range-se`
adds the missing covariance back. It needs the share of the summed LD scores that comes from SNP pairs in different
blocks. The `longrange` step computes this share from the GWAS genotypes.

```bash
summit ldscore relatives --step longrange --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --out ld/study_longrange
summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study \
  --long-range-se ld/study_longrange --out fit/height_longrange
```

In a sample without relatives, leave out `--pairs` and fit with `summit fit`.

```bash
summit ldscore --geno study --covar covariates.tsv --out ld/all
summit ldscore relatives --step longrange --geno study --covar covariates.tsv --out ld/all_longrange
summit fit --sumstats gwas/study.sumstats:height --ldscores ld/all \
  --long-range-se ld/all_longrange --out fit/height_longrange_all
```

With h² the heritability estimate, the corrected variance is

```math
\mathrm{Var} = \frac{V_{jk}}{1-\rho_s-\rho_l\,(1+2h^2)} + \frac{4\,(h^2)^2\,(1-\sum_b f_b^2)}{n} .
```

`V_jk` is the jackknife variance, `rho_s` the part of the between-block share carried by the self-pair terms and
`rho_l` the rest, the part from long-range LD. Long-range LD also links the blocks' genetic-signal terms, hence the
factor `1 + 2h²`. The second term is the variance of products of different blocks' genetic values. The jackknife misses it
even in homogeneous samples. `f_b` is block b's share of the SNPs and `n` is the sample size. `summit fit` and
`summit fit relatives` add both terms only with `--long-range-se`. The G×E fits add the second term by default, as
the between-block signal covariance ([Methods](Methods.md#between-block-signal-covariance)). Fits with the
`--inbreeding` values have no self-pair part. Negative shares are set to 0, and the corrected standard error is never
below the jackknife standard error.

Run the `longrange` step on the GWAS people with the GWAS covariates, and with the fit's annotation (`--annot`) when
the fit is partitioned. It writes bin-by-bin sums, with and without self-pairs, for the chromosome design and for 200
blocks (`--nblocks`). One file therefore serves both the 200-block and the chromosome jackknife. The results table then
has `h2_se` (corrected), `h2_se_jk` (the jackknife standard error), `jk_factor`, the ratio of the corrected to the
jackknife variance, and `long_range_rho`, the between-block share `rho_s + rho_l`. The log's total h² line gives the corrected
standard error and the next line the jackknife standard error. The step estimates the sums with random vectors (100
by default, `--probes`) and holds the projected genotypes in memory (4 bytes per person and SNP). With 8 MAF and LD
bins it took 1.5 to 6.5 minutes on 16 cores for 3,400 to 12,000 people and 0.4 to 1 million SNPs.

The `traces` step gives the exact rescaled standard error that serves as the benchmark below. For every pair of
jackknife blocks it computes the traces of products of the blocks' parts of the GRM with each other and with the whole
GRM. `--jk-traces` uses them to rescale the jackknife standard error to `SE_jk * sqrt(AV / E[V_jk])`. Here `AV` is the
variance of the estimate that the traces imply and `E[V_jk]` the expected jackknife variance. The traces are much larger
than the `longrange` output and tied to the SNP set, and `--jk-traces` rescales h² standard errors only. Use them to
verify the correction.

```bash
summit ldscore relatives --step traces --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --out ld/study_traces
summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study \
  --jk-traces ld/study_traces --out fit/height_traces
```

In UK Biobank cohorts the corrected standard error was 0.98 to 1.02 times the exact rescaled standard error with 8 MAF
and LD bins, and 1.00 to 1.19 times with a single annotation class. The jackknife alone gave 0.89 to 1.00. At h² of 0.25 with 200
blocks the correction raised the standard error by about 1% in white British participants, 5% to 11% in South Asian,
5% to 7% in African-European admixed and 5% in wider African-ancestry participants.

Genetic correlation takes the same option. Each trait's h² standard error is corrected as above. For the genetic
covariance g of traits with heritabilities h₁² and h₂², the factor `1 + 2h²` becomes

```math
m_{12} = \frac{w_1 + 2w_2 + 3w_3}{w_1 + w_2 + w_3},\qquad
w_1 = (1-h_1^2)(1-h_2^2) + (c-g)^2,\quad
w_2 = h_1^2(1-h_2^2) + h_2^2(1-h_1^2) + 2g(c-g),\quad
w_3 = h_1^2 h_2^2 + g^2 ,
```

where `c` is the overlapping covariance in HE scale. The second term becomes `2 w_3 (1 − Σ_b f_b²) / n`. The ratio of
the corrected to the jackknife variance of the genetic covariance is applied to rg. Only the totals change. Per-bin
standard errors are the jackknife standard errors, and the log lists the jackknife standard errors of the totals. In
the same cohorts the rg standard error was 0.99 to 1.03 times the exact rescaled standard error with 8 MAF and LD
bins. With an rg manifest the results table also has the jackknife standard errors (`rg_total_se_jk` and the others),
`jk_factor_rg` and `long_range_rho`.

## Direct genetic effects

Siblings allow the estimation of heritability due to direct genetic effects, the effects of a person's own alleles. It
excludes the effects of parental genotypes, assortative mating and population structure, since siblings share them.
`summit fit direct` centers phenotypes and genotypes within sibships and leaves every pair of people of the same
extended family out of the estimating equations, each person's pairing with themselves included. The remaining
equations have no residual term and are unbiased for any terms shared within sibships and any residual covariance
within extended families. The analysis is experimental. It has been checked in simulations and not on real data.

```bash
summit fit direct --geno siblings --sibships sibships.tsv --annot siblings.annot.tsv.gz \
  --pheno phenotypes.tsv --covar covariates.tsv \
  --within-covar age,sex,age_sex,age2,age2_sex --grm grm/siblings --out results/direct
```

`sibships.tsv` has columns `IID SIBSHIP FAMILY` (sibship and extended-family labels) for the siblings in
`siblings.bed`. `siblings.annot.tsv.gz` partitions the SNPs of `siblings.bim` into classes. It has a `SNP` column and
one 0/1 column per class, each SNP in exactly one class, such as the MAF and LD bins of [LD scores](LD-scores.md). The phenotype file may also hold people who are not siblings. SUMMIT uses everyone in it with complete
covariates for the scale only. Both heritabilities are shares of the phenotype's variance after the covariates,
computed in these people. `--covar` gives every covariate of the population analysis. `--within-covar` names the
columns of `--covar` that are regressed out before centering within sibships. `covariates.tsv` must already hold them,
here age, sex, their product, age squared and its product with sex. Leave genotype PCs out of this list,
because siblings differ in their PCs by Mendelian segregation.

`results/direct.direct.tsv` has one row per phenotype with columns `trait`, `n_members`, `n_sibships`, `h2_direct`,
`h2_direct_se`, `h2_population`, `h2_population_se`, `difference`, `difference_se`, `ratio`, `ratio_se` and `var_full`
(the phenotype's variance after the covariates, the scale of both heritabilities), then `h2_direct_<class>` for each
annotation class. The direct-effect heritability is `h2_direct`. Its standard error comes from a jackknife over 200
contiguous SNP blocks (`--nblocks`). A jackknife over groups of families would count the products of pairs of families
twice and overstate this standard error. `h2_population` is the population heritability of the same siblings. The
standard errors of the population heritability, the difference and the ratio come from a jackknife over 200 groups of
whole extended families, each group weighted by its number of people. This jackknife may overstate them in the same way, and that has not been checked. The difference combines assortative mating, effects of parental genotypes and population structure, and
does not separate them. Sibling effects make the estimate target the variance of direct minus sibling effects, as in
sibling GWAS.

The command computes one N × N GRM per annotation class of the siblings, with N the number of siblings, and keeps them
in `--grm`. Later runs with the same siblings, genotype file and number of SNPs in each class reuse them, and other
runs recompute them. The SNP-block pass multiplies these matrices by the genotypes, and the run time grows with the
square of the number of siblings.

## Simulations

We simulated phenotypes from UK Biobank genotypes in three cohorts that include relatives, with families defined by
GRM relatedness above 0.0442.

| Cohort | People | Maximal unrelated subset | Within-family pairs | SNPs | PCs |
|---|---:|---:|---:|---:|---:|
| EUR | 14,561 | 12,151 | 4,216 | 454,207 | 10 |
| SAS | 8,566 | 7,484 | 2,506 | 448,403 | 20 |
| AFR | 4,327 | 3,903 | 721 | 1,002,034 | 10 |

Each scenario had 100 replicates.

| Scenario | h² | Causal SNPs | Untagged genetic component shared by relatives | Household effect |
|---|---:|---|---|---|
| A | 0.25 | all | none | none |
| B | 0.25 | all | variance 0.25 | none |
| C | 0.25 | all | variance 0.25 | variance 0.10 |
| D | 0.10 | all | variance 0.25 | variance 0.10 |
| E | 0.25 | 1% | variance 0.25 | variance 0.10 |

The untagged component had covariance proportional to the relatives' relatedness. The GWAS used PLINK 2 with the PCs
as covariates, and the summary statistics carried `COV_RANK`. Each analysis used in-sample LD scores with the `V`
column, computed in its own GWAS sample, and 200-block jackknife standard errors without the long-range correction. We
compared the maximal unrelated subset with everyone, keeping or excluding the related pairs. The truth is the
simulated heritability.

![Bias of h² and coverage of 95% confidence intervals in five scenarios, and bias of the genetic covariance, for three cohorts, comparing the unrelated subset with everyone, with related pairs kept or excluded.](assets/related-individuals-benchmark-h2.png)

Excluding related pairs gave unbiased estimates in every cohort and scenario (panel A), and so did the unrelated
subset. Keeping the related pairs biased h² upward by 0.05 to 0.11 whenever relatives shared more than their SNP genotypes
predict (scenarios B to E).
Confidence intervals from excluding pairs covered the truth in 89% to 95% of replicates (panel B). Coverage was lowest
in the admixed AFR cohort, where jackknife standard errors are somewhat small.

For genetic correlation we simulated 50 pairs of traits per cohort with h² 0.25 and rg 0.5, in which relatives also
shared correlated untagged and household effects. The overlapping covariance came from `--pheno-rg` and
`--pheno-rg-cov`, and the pair-excluded fits used `REL_M` in both files and `--rel-m12`. Excluding related pairs
estimated the genetic covariance as well as the unrelated subset did, and keeping them inflated it by 0.09 to 0.10
(panel C, where labels give the coverage of 95% intervals).

![Sampling variance of the unrelated-subset estimate relative to the pair-excluded estimate, and power to detect heritability by true h².](assets/related-individuals-benchmark-power.png)

Keeping everyone made the estimates more precise. The sampling variance of the unrelated-subset estimate was 1.15 to
1.50 times that of the pair-excluded estimate (panel A), with means of 1.35 in EUR, 1.26 in SAS and 1.23 in AFR. In
these cohorts 17%, 13% and 10% of people were outside the unrelated subset. Panel B shows the power to detect
heritability at the 5% level implied by each analysis's sampling variance.

The simulations used per-SNP `REL_M`. Refitting every pair-excluded analysis with one value per trait (the default)
left the h² and rg estimates unchanged. It moved the jackknife standard errors by +0.01% to +0.09% on average (0.993
to 1.009 times the per-SNP standard error in individual fits) and left coverage unchanged in every cohort and
scenario. The genetic-covariance standard errors moved by +0.08% to +0.10%.

In AFR, the same pair-excluded analysis with ordinary LD scores (`--snp-var-weights-off`) underestimated h² by 0.010
to 0.023, because the PCs explain part of the genotype variance ([LD scores](LD-scores.md)).

The simulation and plotting scripts are in `benchmarks/related_individuals/`.

## Interpretation

The estimate is the SNP heritability of the SNPs in the GRM, the quantity SUMMIT estimates in unrelated samples. Any
covariance between relatives from shared environment or untagged variants is removed with their pairs. Pairs below
the kinship threshold remain. Their contribution scales with their squared relatedness and is small for distant
relatives.
