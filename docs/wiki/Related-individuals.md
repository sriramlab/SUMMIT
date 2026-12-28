# Related individuals

Relatives share genes and often a household, and their traits are more alike than those of other people. In a
GWAS that treats them as unrelated, the P values are too small, and the estimates of heritability (h²), genetic
correlation (rg) and gene-by-environment interaction (G×E) include effects that relatives share beyond the SNPs.
Excluding relatives avoids this but reduces the sample size, which matters most in small or admixed cohorts.

With `--pairs`, SUMMIT keeps all people and accounts for the related pairs.

```bash
summit sumstats --geno study --pheno phenotypes.tsv --covar covariates.tsv --pairs auto --out gwas/study
summit fit --sumstats gwas/study.sumstats --ldscores ld/reference --matrix --out fit/study
```

`--pairs auto` finds the related pairs from the genotypes, writes them to `gwas/study.relatives.tsv` and uses
them. Give this table to later commands on the same people (`--pairs gwas/study.relatives.tsv`) to avoid a
second search. `summit fit` needs no option. The summary statistics record the contribution of the related pairs
to each trait and to each pair of traits, and the fit subtracts this contribution.

| Command | With `--pairs FILE` or `--pairs auto` |
|---|---|
| `summit sumstats`, also with `binary`, `quantile` or `longitudinal` | the standard errors and P values account for the related pairs, and the fits exclude these pairs |
| `summit sumstats genes` | the same for the gene tests; the pairs are also excluded from the variance that `summit fit genes` estimates |
| `summit pgs loco` | the prediction of a person does not use the trait values of the person's relatives; `summit sumstats --loco` then reads the pairs from the predictors |
| `summit ldscore` | the output also contains the related pairs' share of each LD score, for LD scores computed in the people of the GWAS ([below](#ld-scores)) |
| `summit ldscore gxe`, `summit sumstats gxe` | `summit fit gxe` excludes the related pairs, and its standard errors account for them |
| `summit ldmatrix` | the statistics written beside the matrix account for the related pairs; `summit finemap` needs no option |
| `summit fit --geno --pheno` | all steps of the run use the pairs |

For G×E models with several contexts, `run_reference` and `run_trait_batch` accept a table as `pairs="FILE"`
([Multiple environments](Multiple-environments.md)).

Without `--pairs`, the commands that test variants compare up to 1,000 of the people with everyone. They write a
warning when these people have enough relatives in the sample to change the results, for example when five of
1,000 people have a parent, child or sibling in the sample. If there are only a few distant relatives, the log
reports them without a warning. In both cases the analysis continues and treats all people as unrelated. The
comparison takes about a minute in a large cohort.

## The table of related pairs

`summit relatives find` writes the table without running an analysis.

```bash
summit relatives find --geno study --out study       # writes study.relatives.tsv
```

The table has one row per pair with the columns `FID1 IID1 FID2 IID2 KINSHIP`. It contains the IDs of people,
and SUMMIT makes the file readable by its owner only. `--keep FILE` limits the search to some of the people, and
`--least K` sets the smallest kinship listed (default 0.0442, the limit between relatives of the third and
fourth degree).

`--pairs` also reads tables from other programs, such as KING and `plink2 --make-king-table`. A table needs a
header, the columns `IID1 IID2` (or `ID1 ID2`), and a column of kinship (`KINSHIP`, `Kinship` or `kin`) or of
relatedness, which is twice the kinship (`RELATEDNESS` or `PI_HAT`). The columns `FID1 FID2` are also required
when the genotype files repeat an IID. Pairs with a kinship below 0.0221 and pairs with a person who is not in
the genotype files are ignored.

**The search.** SUMMIT divides the genome into 32,768 equal stretches, selects one variant with a minor-allele
frequency of 0.1 or more from each, and compares every pair of people at these variants. The kinship is
estimated as in [PC-Relate](https://doi.org/10.1016/j.ajhg.2015.11.022), from the correlation between the
genotypes of the two people after subtraction of the genotypes that their ancestry predicts. Ancestry is
described by principal components, which SUMMIT computes in people without close relatives. A common ancestry,
or a difference in ancestry, is therefore not counted as relatedness. A pair must also have some kinship by the
KING-robust estimator, which compares two people without reference to the others. This condition excludes false
pairs among a few people whose ancestry the components do not describe. The selected variants are used only to
find the pairs, and every analysis uses all variants of its files.

Two unrelated people can appear related by chance. SUMMIT computes the smallest kinship that chance is not
expected to reach among all pairs of the sample, and pairs below this limit are not listed. The limit is below
0.0442 with dense genotypes of the whole genome. It is much higher with the files of one chromosome, and the log
then has a warning with the limit. In that case, find the pairs from all chromosomes first and give the table to
every command.

The time of the search is proportional to the square of the number of people. It is about 1.3 core-hours for
340,000 people on a processor of 2017, in addition to the time for reading the variants. The kinship has an
error of about 0.004 (standard deviation) with genotypes of the whole genome, and tables from different programs
therefore differ in the pairs near the smallest kinship listed.

**Distant relatives.** Pairs that are not listed are treated as unrelated. If everyone had one relative of the
fourth degree, who shares 1/16 of the genome, the squared statistics of a trait with a heritability of 0.5 would
be 0.2% too large. A cohort in which everyone has many distant relatives, as in a small founder population,
needs a lower limit. `--least` can lower it to the smallest kinship that chance is not expected to reach, and a
table from another program can also be used. Pairs with a kinship below 0.0221, between the fourth and the fifth
degree, are not used.

## What `--pairs` does

**Tests of variants.** Given the family tree, the genotypes of a variant without an effect are random,
regardless of the reasons for which relatives are alike in the trait. The variance of the test statistic can
therefore be computed from the kinship of the listed pairs and the trait values, without a model of the trait.
The usual squared statistic is too large by one factor per trait. `summit report` prints this factor, and SUMMIT
uses it to correct the standard errors ([Methods](Methods.md#tests-with-related-people)). The correction is
valid for quantitative, skewed and 0/1 traits and with a shared environment. The saddlepoint P values of the
score tests, of rare variants and of genes also account for the relatives, including people who are children of
related parents.

**Tests after whole-genome predictors.** The prediction of a person must not use the trait values of the
person's relatives. Relatives have similar genotypes on the tested chromosome, and the trait value of a relative
would therefore introduce the effect of the tested variant into the prediction. Without `--pairs` in
`summit pgs loco`, the tests of `summit sumstats --loco` have P values that are too small when relatives are in
the sample. In simulated families of two parents and two children, the mean chi-square of variants without an
effect was 1.47 without `--pairs` and 1.00 with it. With `--pairs`, the tests also use the resemblance of
relatives to reduce the noise.

**h², rg and G×E.** These estimates are computed from products over pairs of people. The listed pairs are
excluded from all of these products, and effects that relatives share therefore do not contribute to the
estimates. For G×E, such effects include a shared environment that acts through a context that relatives share,
such as a diet or a neighborhood. In simulated sibships with such an effect and no G×E, `summit fit gxe`
estimated a G×E variance of 0.144 on average without `--pairs` and 0.003 with it, in units of the trait's
variance.

Use the output of `summit sumstats` itself as the input of `summit fit`, for example
`gwas/study.sumstats:height`. The text tables of `--text` contain the corrected standard errors for association
analyses. `summit fit` can also estimate h² from these tables, because they have the columns `REL_F` (the factor
by which the squared statistics were divided) and `REL_M` (the contribution of the related pairs). An estimate
of rg also requires the contribution of the related pairs to the product of the two traits, which only the
output itself contains.

## LD scores

| LD scores | Use when | How |
|---|---|---|
| A matched reference, or the study's unrelated subset | the LD-score sample has the ancestry composition of the full GWAS sample | `summit ldscore` on that sample, without `--pairs` |
| In-sample, on all GWAS people | admixed or structured cohorts | `summit ldscore --geno study --covar covariates.tsv --pairs gwas/study.relatives.tsv` |

In recently admixed cohorts, an unrelated subset chosen by kinship pruning can have a different ancestry
composition from the full cohort, and therefore different admixture LD. Its LD scores then differ from those of
the full sample. In a UK Biobank admixed cohort this lowered h² by about 9%, and in-sample LD scores removed the
bias.

An in-sample LD score is computed from products of genotypes over all pairs of people in the sample, and the
related pairs contribute to it. With `--pairs`, the output has one `LD_REL_<column>` column for each LD-score
column, which contains the part of that LD score due to the related pairs. When the association statistics
exclude the related pairs, the fit also subtracts `LD_REL` from the LD scores. Otherwise it uses the LD scores
unchanged. The log reports which LD scores were used. LD scores without `LD_REL` columns are assumed to come
from unrelated people.

The LD-score step uses every person with complete covariates, regardless of missing phenotypes. When a trait is
missing for part of an admixed or structured cohort, compute its LD scores in the people who have the trait, as
in the [simulations](#simulations). `summit ldscore` has no option that selects people. First create genotype
files with only these people (`plink2 --keep`). `LD_REL` is computed with the same people, covariates,
annotation and `V` weights as the LD scores. `--pairs` can be used with genome-wide LD scores of any annotation,
partitioned or not. It cannot be used with [windowed](LD-scores.md#windowed-ld-scores) LD scores.

LD scores that SUMMIT-MIX composes for an admixed sample without its genotypes ([Admixed
samples](Admixed-cohorts-without-in-sample-LD.md)) contain the LD of all pairs of people, relatives included,
and have no `LD_REL` columns. The correction for related pairs has not been evaluated with these LD scores. A
GWAS fitted with composed LD scores should exclude relatives above relatedness 0.0442 ([Things to
check](Admixed-cohorts-without-in-sample-LD.md#things-to-check)).

## Summary statistics from other programs

Summary statistics from another program, such as PLINK 2 `--glm`, contain no record of the related pairs. The
keyword `relatives` adds this record. SUMMIT computes each trait's related-pair moment `REL_M` from the
genotypes and phenotypes. `REL_M` is the part of the SNPs' squared association statistics that comes from
products of related people's genotypes and phenotypes. By default it is one number per trait, which is added to
the summary statistics as a constant column and subtracted by the fit. The estimate is then unbiased for any
phenotypic covariance between relatives. These commands do not change the P values of the GWAS.

The rest of this page describes these commands, standard errors with long-range LD, and the estimation of direct
genetic effects from siblings (keyword `direct`, [below](#direct-genetic-effects)).
[Methods](Methods.md#related-individuals) gives the estimating equations. The keyword `relatives` cannot be
combined with `binary`, and h² on the liability scale ([PCGC](Binary-traits-and-PCGC.md)) is outside the scope
of this page. For a 0/1 trait with a least-squares GWAS, the commands work as described here and estimate h² on
the observed scale.

`N_eff = n − p − 1` is the number of people with the trait minus the p covariates and the intercept. The
Haseman–Elston (HE) scale is the scale of SUMMIT's estimating equations. On it each SNP's squared association
statistic is `(x'y)² / N_eff`, with genotype x and phenotype y adjusted for the covariates and scaled to sum of
squares `N_eff`. `V` is each SNP's variance weight, the share of its variance that the GWAS covariates do not
explain ([LD scores](LD-scores.md#covariates-and-snp-variance-weights)).

| Command | Output | Status |
|---|---|---|
| `summit sumstats relatives` | each trait's `REL_M` (`OUT.rel_m.tsv`), in one pass over the genotypes | validated |
| `summit sumstats relatives --step append` | summary statistics with a `REL_M` column | validated |
| `summit sumstats relatives --step cross-m12` | the related pairs' term `REL_M12` of a pair of traits, for rg | validated |
| `summit ldscore relatives` | in-sample LD scores with the related pairs' share of each score (`LD_REL_*` columns) | validated |
| `summit ldscore relatives --step longrange` | the long-range LD terms that correct jackknife standard errors | validated |
| `summit ldscore relatives --step traces` | trace terms for an exact rescaling of the jackknife | validated |
| `summit fit relatives` | h² and rg with the related pairs excluded, as `summit fit` does; requires LD scores with `LD_REL_*` columns | validated |
| `summit fit direct` | heritability of direct genetic effects, from sibships | experimental |

In a clone of the [SUMMIT repository](https://github.com/sriramlab/SUMMIT),
`bash example/related_individuals.sh` runs the complete workflow on synthetic sibling pairs, and
`bash example/direct_effects.sh` runs the direct-effects analysis on synthetic sibships.

### Inputs

- Genotypes of the GWAS as PLINK 1 files (`.bed`, `.bim`, `.fam`). `summit ldscore relatives` also reads PGEN, and the
  other steps of this page read PLINK 1 files only ([Input files](Input-files.md#genotypes)).
- A phenotype table with `FID IID` followed by one or more phenotype columns, as given to the GWAS.
- The GWAS covariates, `FID IID` followed by numeric columns, without an intercept column. Use exactly the covariates of
  the GWAS, genotype PCs included, and write missing values as NA.
- A pair table with `IID1 IID2`, optionally `FID1 FID2` and a column of kinship or relatedness.
- Summary statistics from ordinary least squares on all people with those covariates, from `summit sumstats` or,
  for example, PLINK 2 `--glm`. Statistics that other programs (BOLT-LMM, REGENIE, fastGWA) computed with mixed
  models are not valid inputs here.

The steps differ in how they handle missing covariates. The related-pair step and the `longrange` and `traces`
steps exclude people without a row or with a missing value, as a GWAS that drops them does, and the log reports
the number of people without a row. `summit ldscore relatives` excludes people with a missing value and stops
when a genotyped person has no row.

```text
IID1 IID2 RELATEDNESS
SIM000001 SIM000002 0.51
SIM000002 SIM000417 0.06
```

By default, the listed pairs are joined into families (connected components), and every within-family pair is
excluded. `--no-closure` excludes only the listed pairs. Without `--kinship-min`, every listed pair is used.
With `--kinship-col` and `--kinship-min`, only pairs above the threshold in that column are used, whether the
column holds kinship or relatedness (twice the kinship coefficient). A threshold of 0.0442 on relatedness, or
0.0221 on kinship, keeps fourth-degree and closer relatives.

`summit relatives find` writes a suitable pair table. Among other methods, PC-Relate and a genomic relatedness
matrix (GRM) of LD-pruned SNPs adjusted for the genotype principal components (PCs) result in nearly the same
families. KING-robust overestimates kinship for people of intermediate ancestry and should not be the only
criterion in recently admixed cohorts. Compute the PCs used as covariates on unrelated people and project the
relatives onto them, as the program PC-AiR does. Families then do not form principal components of their own.

### Heritability

Here `gwas/height.tsv` and `gwas/bmi.tsv` are the results of a GWAS of everyone. The related-pair step computes `REL_M` for every
trait, `append` adds the trait's value to its summary statistics, and `summit ldscore relatives` computes in-sample LD scores with the
related pairs' share. `summit fit relatives` then estimates h².

```bash
summit sumstats relatives --geno study --pheno phenotypes.tsv --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --cross --out rel/study

summit sumstats relatives --step append --sumstats gwas/height.tsv \
  --rel rel/study.rel_m.tsv --trait height --out gwas/height.rel.tsv

summit ldscore relatives --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --threads 16 --out ld/study

summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study --out fit/height
```

`--cross` also writes the values for genetic correlation ([Genetic correlation](#genetic-correlation)), and h² alone
does not need it. `append` reads a text table of summary statistics
([Input files](Input-files.md#gwas-summary-statistics)). Its `--trait` names the trait's row of the `REL_M` table. `append` writes the text
table named by `--out`, here `gwas/height.rel.tsv`. `summit fit relatives` reports h² in `fit/height.results.tsv` and
`fit/height.log`.

The related-pair step writes these files.

| File | Contents |
|---|---|
| `rel/study.rel_m.tsv` | one row per phenotype, `PHENO N N_COVARIATES PAIRS REL_M`, where `REL_M` is the related-pair moment per SNP on the HE scale (the mean over SNPs of the per-SNP moments, weighted by `V`) |
| `rel/study.rel_m12.tsv` | with `--cross`, the cross-trait value `REL_M12` of every pair of phenotypes |
| `rel/study.json`, `rel/study.log`, `rel/study.run.json` | the settings and counts of the run, its log and its run record |

The values of all phenotypes, or of the columns named with `--trait`, are computed in one pass over the
genotypes. Each phenotype has its own complete-case sample, related pairs, covariate projection and `N_eff`, as
in a GWAS that drops missing values. Missing genotypes are mean-imputed. To first order in the missing fraction,
this agrees with a complete-case GWAS. The pass reads all genotypes and forms projected genotypes only for
people in families. Most of the computation time is therefore spent on reading the genotypes, and the rest is
proportional to the number of related pairs times the number of SNPs. `REL_M` does not depend on allele coding.

With `--annot annot.txt`, an annotation that assigns each SNP to one class, such as the bins of minor-allele
frequency (MAF) and LD of [LD scores](LD-scores.md), the table also has one `REL_M_<class>` column per class for
partitioned fits. Run `append` with the same `--annot` to give each SNP the value of its class. When the LD
scores come from the GWAS sample, one value per trait gives the same point estimates as per-SNP values, for the
whole model and for each class. Only the jackknife standard errors change, because each deleted block then
removes a share of the total in proportion to its SNPs (weighted by `V`). In UK Biobank simulations this changed
the standard errors by less than 0.1% on average ([Simulations](#simulations)).

`--per-snp` also writes the exact per-SNP values, `rel/study.tsv.gz` (`CHR SNP BP A1 A2` and one
`REL_M_<phenotype>` column per phenotype), and `append` and `cross-m12` accept this file in place of the
per-phenotype tables. It needs one genotype pass per distinct complete-case sample, and with `--cross` it covers
only pairs of phenotypes with the same complete-case sample. A single `REL_M` value per trait is a weighted sum
of phenotype products over all related pairs and reveals little about any one pair. Per-SNP values computed from
few pairs contain information about the genotypes and phenotypes of these people. Keep `--per-snp` output in the
secure environment where it was computed.

When a summary-statistics file has a `REL_M` column, the fit subtracts it from each SNP's HE-scale moment.
Annotations, partitioned models and both jackknife designs, 200 SNP blocks and whole chromosomes (`--njack`),
can be used as usual. The log reports the number of distinct `REL_M` values, which is 1 for a constant column.
SNPs with a missing `REL_M` are dropped. The fast batch modes `--h2-batch-fast` and `--rg-manifest-fast` ([Batch
analyses](Batch-analyses.md)) do not accept these columns.

A study that releases summary statistics can add the constant `REL_M` column itself, as it adds `COV_RANK`
([Input files](Input-files.md#gwas-summary-statistics)). Users can then fit the statistics with the related
pairs excluded. They need no other information unless they compute LD scores in the same sample.

### Genetic correlation

Pair exclusion must cover both h² denominators and the cross-trait moment. After the related-pair step with
`--cross`, add `REL_M` to both traits' summary statistics, extract the pair's `REL_M12` and fit. The fit also
reads each trait's phenotypes from a file of its own (`--pheno-rg`, below). The Python code below writes
`height.tsv` and `bmi.tsv` from the columns of `phenotypes.tsv`.

```python
import pandas as pd

phenotypes = pd.read_csv("phenotypes.tsv", sep=r"\s+")
for trait in ["height", "bmi"]:
    phenotypes[["FID", "IID", trait]].to_csv(f"{trait}.tsv", sep="\t", index=False, na_rep="NA")
```

```bash
summit sumstats relatives --step append --sumstats gwas/bmi.tsv \
  --rel rel/study.rel_m.tsv --trait bmi --out gwas/bmi.rel.tsv
summit sumstats relatives --step cross-m12 --rel rel/study.rel_m12.tsv \
  --trait height,bmi --out rel/height_bmi.rel_m12.tsv

summit fit relatives --sumstats gwas/height.rel.tsv gwas/bmi.rel.tsv \
  --rel-m12 rel/height_bmi.rel_m12.tsv --ldscores ld/study \
  --pheno-rg height.tsv,bmi.tsv --pheno-rg-cov covariates.tsv,covariates.tsv --out fit/height_bmi
```

`rel/height_bmi.rel_m12.tsv` holds the pair's single `REL_M12` value. For a partitioned fit, give `cross-m12`
the annotation used in the related-pair step (`--annot`), and the file then holds each SNP's class value.
`--rel-m12` also accepts the value itself, or a per-SNP file from `--per-snp --cross`. SUMMIT requires `REL_M`
in both files and `--rel-m12`, because with only some of them the pairs would be removed from some estimating
equations and kept in others. An in-sample LD-score file with `LD_REL` columns can be used for both h² and rg.

The fit also requires the overlapping covariance of the two traits on the HE scale, which is the covariance of
each person's own two phenotypes. This covariance is the same with and without the correction for relatives.
`--pheno-rg` names one phenotype file per trait, each with `FID IID` and the trait in the last column.
`--pheno-rg-cov` names the covariate file of each GWAS. `--overlap-covariance-rg` gives the value directly
instead.

Two phenotypes measured in different complete-case samples are each projected and normalized in their own
sample, as in their GWAS. `REL_M12` then sums over related pairs with one member in each sample, with weights
`sqrt(V_a V_b)`, where `V_a` and `V_b` are the SNP's variance weights in the two samples. `REL_M12` is computed
for every pair of phenotypes in the same genotype pass. The computation time grows with the square of the number
of phenotypes times the number of related pairs. In the EUR cohort below (40 phenotypes in 33 complete-case
samples, 4,216 pairs) the pass took 35 minutes on 16 cores.

For many pairs, give `summit fit relatives` an rg manifest
([Batch analyses](Batch-analyses.md#many-genetic-correlations)) as the one `--sumstats` input. It is a table with
columns `phen1 phen2 sumstats1 sumstats2` and an optional `rel_m12` column holding each pair's `--rel-m12` file or
value.

### Inbreeding (optional)

Each person is also paired with themselves in the h² estimating equation, with the weight `K_ii`, the diagonal
of the GRM `K`. Inbred people have a larger `K_ii`. When their residual variance is also larger, for example
because the effects of untagged causal variants grow with inbreeding, the fit attributes this excess variance to
the SNPs. This happens in related and unrelated samples alike. `--inbreeding` leaves these diagonal terms out of
the equation as well, in the same way as the related pairs.

```bash
summit sumstats relatives --geno study --pheno phenotypes.tsv --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --inbreeding --out rel/study_inbreeding
```

`append` then copies three more values, and the fit uses them whenever they are present. `REL_S` is the
phenotype's part from the diagonal terms, and the fit removes it from the phenotype side of the equation.
`REL_DIAG` is their part of the summed LD scores, the sum over people of the squared `K_ii`, less `N_eff`.
`REL_LAMBDA` is the weight of the residual variance in the equation without the diagonal terms. This weight is
not zero, because the projection on the covariates links each person with the members of their related pairs.
With `--annot`, there are also values for each class, with one `REL_DIAG_<class>` column per class. `REL_S`
depends on the phenotype, while `REL_LAMBDA` and `REL_DIAG` depend only on the genotypes, the covariates and the
related pairs. The log then reports "diagonal terms left out of the estimating equations". The option also
removes a small bias that the covariate projection causes for related pairs.

With LD scores computed exactly in the GWAS sample, the estimate equals the individual-level method-of-moments
estimate whose first equation uses only pairs of different, unrelated people (tested to a relative difference of
1e-7). Leaving out the diagonal terms loses a little precision, because they also contain information. In exact
calculations for UK Biobank cohorts of 4,000 to 9,000 people (South Asian and African ancestry, 10 to 20 PCs),
the standard deviation of the estimate was 2% to 3% larger. In a European cohort of 15,000 it was less than 0.1%
larger. The bias it removed in these cohorts was a few percent of the standard error, about the same as this
loss. The loss falls with sample size, and the option is therefore most useful in large samples with much
inbreeding. The extra genotype pass projects the genotypes of everyone in each complete-case sample. This adds
roughly one GWAS-sized projection per sample.

For genetic correlation, run the related-pair step with `--cross --inbreeding`. `cross-m12` then also writes
`REL_S12`, the cross-trait value, and the fit leaves the diagonal terms out of both h² fits and the cross-trait
equations. This needs the values in both summary-statistics files and in the `--rel-m12` file. It also needs the
overlapping covariance on the HE scale (`--pheno-rg` and `--pheno-rg-cov`, or `--overlap-covariance-rg`) instead
of an estimated intercept. Standard errors of rg must come from the jackknife (`--rg-se-method jackknife`, the
default) or the delta method (`delta`). SUMMIT stops with a message if any of these is missing. Both traits must
also be measured in the same people. For phenotypes in different complete-case samples the related-pair step
writes no `REL_S12`, and their rg is fitted from a run without `--inbreeding`.

`--per-snp` can be combined with `--inbreeding`. The run's `rel_m.tsv` and `rel_m12.tsv` hold the values, and
`append` and `cross-m12` read them next to the per-SNP table. The `--inbreeding` values are defined with the `V`
weights. LDSC weighting ([`--weight-mode ldsc`](Commands-and-options.md#ldsc-weighting)) uses LD scores without
a `V` column, and SUMMIT refuses the combination. A mean shift with inbreeding (inbreeding depression) is
handled by adding an inbreeding coefficient to the covariates of the GWAS, the related-pair step and the LD
scores.

The `--inbreeding` values are one number per phenotype (and class). They give exact point estimates but leave
the deleted block's diagonal terms in every jackknife replicate. In UK Biobank cohorts, with 8 MAF and LD bins
and 200 blocks, the jackknife standard error was within 1% of the exact replicate-wise value. With chromosome
blocks it was within 4%. Both differences were in the conservative direction.

## Long-range LD correction of standard errors

This correction applies to any admixed or structured sample, with or without relatives. Its `longrange` step
runs under the keyword `relatives` and does not require pairs.

The block jackknife includes the covariance of the moments within each block and omits the covariance between
blocks. In admixed and other structured samples, the covariance between blocks comes from long-range LD and from
the self-pair terms, whose `K_ii` depends on ancestry on every chromosome. The jackknife standard error is then
too small. `--long-range-se` adds the missing covariance. The option requires the share of the summed LD scores
that comes from SNP pairs in different blocks, which the `longrange` step computes from the GWAS genotypes.

```bash
summit ldscore relatives --step longrange --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --out ld/study_longrange
summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study \
  --long-range-se ld/study_longrange --out fit/height_longrange
```

The statistics of `summit sumstats --pairs` exclude the listed pairs alone. For these statistics, give this step
the same table with `--kinship-col KINSHIP --kinship-min 0.0221 --no-closure`, and fit with
`summit fit --sumstats gwas/study.sumstats:height`.

In a sample without relatives, leave out `--pairs`.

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

`V_jk` is the jackknife variance, `rho_s` the part of the between-block share that is due to the self-pair terms
and `rho_l` the rest, the part from long-range LD. Long-range LD also correlates the genetic-signal terms of the
blocks, which adds the factor `1 + 2h²`. The second term is the variance of products of different blocks'
genetic values. The jackknife omits this variance even in homogeneous samples. `f_b` is block b's share of the
SNPs and `n` is the sample size. `summit fit` and `summit fit relatives` add both terms only with
`--long-range-se`. The G×E fits add the second term by default, as the between-block signal covariance
([Methods](Methods.md#between-block-signal-covariance)). Fits with the `--inbreeding` values have no self-pair
part. Negative shares are set to 0, and the corrected standard error is never below the jackknife standard
error.

Run the `longrange` step on the GWAS people with the GWAS covariates, and with the fit's annotation (`--annot`)
when the fit is partitioned. It writes bin-by-bin sums, with and without self-pairs, for the chromosome design
and for 200 blocks (`--nblocks`). One file can therefore be used with both the 200-block and the chromosome
jackknife. The results table then has `h2_se` (corrected), `h2_se_jk` (the jackknife standard error),
`jk_factor`, the ratio of the corrected to the jackknife variance, and `long_range_rho`, the between-block share
`rho_s + rho_l`. In the log, the line of the total h² has the corrected standard error, and the next line has
the jackknife standard error. The step estimates the sums with random vectors (100 by default, `--probes`) and
holds the projected genotypes in memory (4 bytes per person and SNP). With 8 MAF and LD bins it took 1.5 to 6.5
minutes on 16 cores for 3,400 to 12,000 people and 0.4 to 1 million SNPs.

The `traces` step is used for the exact rescaled standard error, which is the benchmark below. For every pair of
jackknife blocks it computes the traces of products of the blocks' parts of the GRM with each other and with the
whole GRM. `--jk-traces` uses them to rescale the jackknife standard error to `SE_jk * sqrt(AV / E[V_jk])`. Here
`AV` is the variance of the estimate that the traces imply and `E[V_jk]` the expected jackknife variance. The
traces are much larger than the `longrange` output and are specific to the SNP set, and `--jk-traces` rescales
h² standard errors only. Use them to verify the correction.

```bash
summit ldscore relatives --step traces --geno study --covar covariates.tsv \
  --pairs pairs.tsv --kinship-col RELATEDNESS --kinship-min 0.0442 --out ld/study_traces
summit fit relatives --sumstats gwas/height.rel.tsv --ldscores ld/study \
  --jk-traces ld/study_traces --out fit/height_traces
```

In UK Biobank cohorts the corrected standard error was 0.98 to 1.02 times the exact rescaled standard error with
8 MAF and LD bins, and 1.00 to 1.19 times with a single annotation class. The ratio was 0.89 to 1.00 for the
jackknife standard error alone. At h² of 0.25 with 200 blocks the correction raised the standard error by about
1% in white British participants, 5% to 11% in South Asian, 5% to 7% in African-European admixed and 5% in wider
African-ancestry participants.

The same option applies to genetic correlation. Each trait's h² standard error is corrected as above. For the
genetic covariance g of traits with heritabilities h₁² and h₂², the factor `1 + 2h²` becomes

```math
m_{12} = \frac{w_1 + 2w_2 + 3w_3}{w_1 + w_2 + w_3},\qquad
w_1 = (1-h_1^2)(1-h_2^2) + (c-g)^2,\quad
w_2 = h_1^2(1-h_2^2) + h_2^2(1-h_1^2) + 2g(c-g),\quad
w_3 = h_1^2 h_2^2 + g^2 ,
```

where `c` is the overlapping covariance on the HE scale. The second term becomes `2 w_3 (1 − Σ_b f_b²) / n`. The
ratio of the corrected to the jackknife variance of the genetic covariance is applied to rg. Only the totals
change. Per-bin standard errors are the jackknife standard errors, and the log lists the jackknife standard
errors of the totals. In the same cohorts the rg standard error was 0.99 to 1.03 times the exact rescaled
standard error with 8 MAF and LD bins. With an rg manifest the results table also has the jackknife standard
errors (`rg_total_se_jk` and the others), `jk_factor_rg` and `long_range_rho`.

## Direct genetic effects

Data on siblings allow the estimation of the heritability due to direct genetic effects, the effects of a
person's own alleles. This heritability excludes the effects of parental genotypes, assortative mating and
population structure, since siblings share them. `summit fit direct` centers phenotypes and genotypes within
sibships and leaves every pair of people of the same extended family out of the estimating equations, each
person's pairing with themselves included. The remaining equations have no residual term and are unbiased for
any terms shared within sibships and any residual covariance within extended families. The status is
experimental. The method has been evaluated in simulations only.

```bash
summit fit direct --geno siblings --sibships sibships.tsv --annot siblings.annot.tsv.gz \
  --pheno phenotypes.tsv --covar covariates.tsv \
  --within-covar age,sex,age_sex,age2,age2_sex --grm grm/siblings --out results/direct
```

`sibships.tsv` has columns `IID SIBSHIP FAMILY` (sibship and extended-family labels) for the siblings in `siblings.bed`.
`siblings.annot.tsv.gz` partitions the SNPs of `siblings.bim` into classes. It has a `SNP` column and one 0/1 column per class,
each SNP in exactly one class, such as the MAF and LD bins of [LD scores](LD-scores.md). The phenotype file may also hold people
who are not siblings. SUMMIT uses everyone in it with complete covariates for the scale only. Both heritabilities are shares of
the phenotype's variance after the covariates, computed in these people. `--covar` gives every covariate of the population
analysis. `--within-covar` names the columns of `--covar` that are regressed out before centering within sibships.
`covariates.tsv` must already hold them, here age, sex, their product, age squared and its product with sex. Leave genotype PCs
out of this list, because siblings differ in their PCs by Mendelian segregation.

`results/direct.direct.tsv` has one row per phenotype with columns `trait`, `n_members`, `n_sibships`,
`h2_direct`, `h2_direct_se`, `h2_population`, `h2_population_se`, `difference`, `difference_se`, `ratio`,
`ratio_se` and `var_full` (the phenotype's variance after the covariates, the scale of both heritabilities),
then `h2_direct_<class>` for each annotation class. The direct-effect heritability is `h2_direct`. Its standard
error comes from a jackknife over 200 contiguous SNP blocks (`--nblocks`). A jackknife over groups of families
would count the products of pairs of families twice and overestimate this standard error. `h2_population` is the
population heritability of the same siblings. The standard errors of the population heritability, the difference
and the ratio come from a jackknife over 200 groups of whole extended families, each group weighted by its
number of people. This jackknife may overestimate them in the same way, which has not been tested. The
difference combines assortative mating, effects of parental genotypes and population structure, and does not
separate them. When siblings affect each other's traits, the estimated quantity is the variance of direct minus
sibling effects, as in sibling GWAS.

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

The untagged component had covariance proportional to the relatives' relatedness. The GWAS used PLINK 2 with the
PCs as covariates, and the summary statistics had a `COV_RANK` column. Each analysis used in-sample LD scores
with the `V` column, computed in its own GWAS sample, and 200-block jackknife standard errors without the
long-range correction. We compared the maximal unrelated subset with everyone, keeping or excluding the related
pairs. The truth is the simulated heritability.

![Bias of h² and coverage of 95% confidence intervals in five scenarios, and bias of the genetic covariance, for three cohorts, comparing the unrelated subset with everyone, with related pairs kept or excluded.](assets/related-individuals-benchmark-h2.png)

The estimates were unbiased in every cohort and scenario both with related pairs excluded and in the unrelated
subset (panel A). Keeping the related pairs biased h² upward by 0.05 to 0.11 whenever relatives shared more than
their SNP genotypes predict (scenarios B to E). With related pairs excluded, the confidence intervals contained
the true value in 89% to 95% of replicates (panel B). Coverage was lowest in the admixed AFR cohort, where the
jackknife standard errors are somewhat too small.

For genetic correlation we simulated 50 pairs of traits per cohort with h² 0.25 and rg 0.5, in which relatives
also shared correlated untagged and household effects. The overlapping covariance came from `--pheno-rg` and
`--pheno-rg-cov`, and the pair-excluded fits used `REL_M` in both files and `--rel-m12`. With related pairs
excluded, the genetic covariance was estimated as well as in the unrelated subset. Keeping the pairs inflated it
by 0.09 to 0.10 (panel C, where labels give the coverage of 95% confidence intervals).

![Sampling variance of the unrelated-subset estimate relative to the pair-excluded estimate, and power to detect heritability by true h².](assets/related-individuals-benchmark-power.png)

The estimates from everyone were more precise. The sampling variance of the unrelated-subset estimate was 1.15
to 1.50 times that of the pair-excluded estimate (panel A), with means of 1.35 in EUR, 1.26 in SAS and 1.23 in
AFR. In these cohorts 17%, 13% and 10% of people were outside the unrelated subset. Panel B shows the power to
detect heritability at the 5% level implied by each analysis's sampling variance.

The figures show fits with per-SNP `REL_M` (`--per-snp`). One value per trait, the default, gave the same h² and rg
estimates and the same coverage in every cohort and scenario. The jackknife standard errors were 0.01% to 0.09% larger
on average (0.993 to 1.009 times the per-SNP standard error in individual fits), and those of the genetic covariance
0.08% to 0.10% larger.

In AFR, the same pair-excluded analysis with ordinary LD scores (`--snp-var-weights-off`) underestimated h² by 0.010
to 0.023, because the PCs explain part of the genotype variance ([LD scores](LD-scores.md)).

The simulation and plotting scripts are in
[`benchmarks/related_individuals/`](https://github.com/sriramlab/SUMMIT/tree/main/benchmarks/related_individuals) of the SUMMIT
repository.

## Interpretation

The estimate is the heritability explained by the SNPs of the genotype files, the same quantity that SUMMIT
estimates in unrelated samples. Any covariance between relatives from shared environment or untagged variants is
removed with their pairs. Pairs below the kinship threshold remain in the analysis. Their contribution is
proportional to their squared relatedness and is small for distant relatives.
