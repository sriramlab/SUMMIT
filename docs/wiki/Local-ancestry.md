# Local ancestry

In an admixed person, each segment of the genome descends from one of the source populations, such as African or
European. Local ancestry is the number of copies (0, 1 or 2) inherited from a given source at one position.
Causal variants whose allele frequencies differ between the sources are tagged by local ancestry as well as by
nearby SNPs. Part of their variance can be tagged by local ancestry but by no SNP of the GWAS, as for a single
ancestry-differentiated locus of large effect such as the Duffy-null allele at *ACKR1*. An estimate of SNP
heritability (h²) from SNPs alone still includes some of this variance, because of the long-range LD between
local ancestry and SNPs whose frequencies differ between the sources. The included amount can be larger than the
variance itself.

SUMMIT treats local-ancestry calls as an additional set of markers. Each marker is the number of haplotypes of
one ancestry at one position, with positions spaced along the genome. A GWAS of these markers is an
admixture-mapping scan. Their in-sample LD scores with the SNPs then separate SNP heritability from heritability
tagged only by local ancestry, in one fit with the SNP annotation classes. The commands with the keyword
`ancestry` write the markers and test their component. The GWAS, the LD scores and the fit use the ordinary
commands.

| Command | Output | Status |
|---|---|---|
| `summit ldscore ancestry --step markers` | local-ancestry markers as PLINK 1 files, and each person's global ancestry | experimental |
| `summit ldscore ancestry --step merge` | SNPs and markers in one PLINK 1 file set, with the SNP annotation plus a class `LA` | experimental |
| `summit sumstats`, `summit ldscore`, `summit fit` | the GWAS, in-sample LD scores and h² of the merged file set | validated commands, experimental `LA` component |
| `summit fit ancestry --step test` | the test and interval of the local-ancestry component, with variances computed from the genotypes | experimental |
| `summit sumstats ancestry`, `summit fit ancestry` | the correlation of causal effects between local-ancestry tracks, a separate analysis | experimental |

The local-ancestry component and the experimental steps have been evaluated in simulations only.
`summit fit ancestry` runs two unrelated analyses. With `--step test`, it tests the local-ancestry component of
this page. Without a step, it estimates the correlation of causal effects between local-ancestry tracks. A track
is the set of alleles that people carry on segments of one local ancestry. The analysis of tracks is one of the
methods for admixed samples without in-sample LD ([Admixed samples](Admixed-cohorts-without-in-sample-LD.md))
and is described in [Admixed samples,
details](SUMMIT-MIX-details.md#correlation-of-effects-across-local-ancestries). `bash example/local_ancestry.sh`
runs the whole workflow of this page on a synthetic admixed cohort.

## Inputs

- Local-ancestry calls for each autosome, in one of two formats. The first is admix-kit `.lanc`, with the
  matching `.pvar` (or `.bim`) of the calling sites, and the sample IDs given with `--samples` or read from the
  matching `.psam`. The second is RFMix 2 `.msp.tsv` (`--format msp`).
- The PLINK 1 genotypes of the GWAS and their annotation, for example the bins of minor allele frequency (MAF)
  and LD in [LD scores](LD-scores.md). The steps of this page read PLINK 1 files only.
- Phenotypes and covariates as for any SUMMIT analysis.
- For the test step in a sample with relatives, the table of related pairs described in [Related
  individuals](Related-individuals.md#inputs).

The model assumes two source populations. In a path, `{chr}` stands for the chromosome number, and SUMMIT reads
one file per autosome. `--ancestry` is the code of the counted ancestry in the output of the calling program. In
`.lanc` files this is the index (0, 1, ...) of the source in the reference of the calling program, and in
`.msp.tsv` files the code that the first line of the file assigns to the source.

Calls of people without admixture are often missing. `--fill CODE` assigns one
ancestry on both haplotypes to people without calls, and admixed and unadmixed
people can then be analyzed together.

## Computing the markers

```bash
summit ldscore ancestry --step markers \
  --calls lanc/chr{chr}.lanc --format lanc --sites lanc/chr{chr}.pvar \
  --fam study.fam --ancestry 1 --spacing 250000 --out la/markers

summit ldscore ancestry --step merge \
  --geno study --markers la/markers --annot study.annot.tsv.gz --out la/joint
```

`markers` writes `la/markers.{bed,bim,fam}`, with the dosage of ancestry 1 at one calling site per 250 kb and
people in the order of `study.fam`. It also writes `la/markers.theta.tsv` (`FID IID THETA`), each person's
global ancestry from the same calls. `merge` orders SNPs and markers together by position, and each jackknife
block therefore covers one contiguous region of the genome. It writes `la/joint.{bed,bim,fam}` and
`la/joint.annot.tsv.gz`, the SNP classes plus the class `LA`. The marker and merged files are individual-level
data. Store them under the same access rules as the genotypes.

## Covariates

Join `THETA` from `la/markers.theta.tsv` to the covariate table on `FID IID`, next to the genotype principal
components (PCs), and save the result as `covar_theta.tsv`. Use this table for the GWAS, the LD scores and the
test step. Every dosage depends on the person's global ancestry. The part of global ancestry that the PCs do not
capture contributes to the local-ancestry component with a weight that grows with sample size. Even PCs that
explain 99.5% of the variance of global ancestry can leave enough variance to produce a spurious component.
Adjustment for global ancestry from the calls removes this contribution. After the adjustment, people without
admixture have dosages close to zero and contribute only to the SNP component.

## Fit

```bash
summit sumstats --geno la/joint --pheno pheno.tsv --covar covar_theta.tsv --out gwas/joint

summit ldscore --geno la/joint --annot la/joint.annot.tsv.gz --covar covar_theta.tsv --out ld/joint

summit fit --sumstats gwas/joint.sumstats:height --ldscores ld/joint \
  --annot la/joint.annot.tsv.gz --out fit/joint
```

`summit sumstats` computes the GWAS of the SNPs and markers in one pass, and `summit fit` reads one trait of its
output as `gwas/joint.sumstats:height`. In `fit/joint.results.tsv` the columns `h2bin_0`, `h2bin_1`, ... contain
the h² of each annotation class, in the order of the annotation's columns. `LA` is the last class, and
`fit/joint.log` names each class on its `Bin [...]` line. The `LA` class is the local-ancestry component, and
the SNP heritability is the sum of the other classes. The `h2` column is the sum of all classes, `LA` included.

With relatives in the sample, run the workflow of [Related
individuals](Related-individuals.md#heritability) on the merged file set. Add
the `REL_M` column to the summary statistics, compute the LD scores with
`summit ldscore relatives` and fit with `summit fit relatives`.

**Scale of the component.** Like every SUMMIT h² with `V` weights ([LD
scores](LD-scores.md#covariates-and-snp-variance-weights)), the `LA` estimate is on the scale of the
standardized dosages before the covariates are removed. Global ancestry is a covariate and explains part of each
marker's variance. The share of the covariate-adjusted phenotypic variance that the component explains is the
`LA` estimate times the mean `V` of the markers. This is the mean of the `V` column of `ld/joint.gw.ldscore.gz`
over the markers, the SNPs in class `LA` of `la/joint.annot.tsv.gz`. This factor is below 1, and it is smaller
when global ancestry varies more among the people, for example when unadmixed people are analyzed with admixed
ones.

## Test and interval

A jackknife over SNP blocks or chromosomes cannot test the component when it is due to a single locus, because
deleting the block that contains the locus removes the whole component. `summit fit ancestry --step test` fits
the same model from the genotypes and computes the variances of the test and the interval from them, without the
jackknife. The z statistic is the component divided by its standard deviation under no local-ancestry effect,
computed at the SNP-only fit. The standard error for intervals is a sandwich estimate over families, in which
related people form one unit and every other person is a separate unit. Without `--pairs`, every person is a
separate unit.

```bash
summit fit ancestry --step test --geno la/joint --annot la/joint.annot.tsv.gz \
  --pheno pheno.tsv --covar covar_theta.tsv --pairs pairs.tsv \
  --kinship-col RELATEDNESS --kinship-min 0.0442 --out fit/joint_test
```

The output `fit/joint_test.la_test.tsv` has, for each phenotype, the components `la` and `snp`, their sandwich
standard errors (`la_se`, `snp_se`), `la_null_sd`, `la_z` and the one-sided `la_p`. It also contains the counts
`n`, `families` and `related_pairs`. `la` and `snp` estimate the same quantities as the `LA` class and the
summed SNP classes of `summit fit`, on the same scale. When both analyses leave out the same related pairs, the
two point estimates differ by little more than the Monte Carlo error of the LD scores. Report `la` with its 95%
confidence interval `la` ± 1.96 `la_se` and with `la_p`. For the variance explained after the covariates,
multiply `la` and both ends of the interval by the mean `V` of the markers ([Fit](#fit)). The step stores one N
× N matrix per annotation class in memory, with N the number of people, and skips phenotypes measured in fewer
than 500 people (`--min-n`).

## Interpretation

The component measures the variance that is tagged by local ancestry and not by the SNPs. A model of local
ancestry alone would also include variance shared with the SNPs. An untagged causal variant contributes to the
component in proportion to the square of its allele-frequency difference between the source populations. A small
component therefore does not show that the SNPs capture all genetic variation. The model also assumes SNP effect
sizes that do not depend on ancestral differentiation. When most of the effects are at weakly differentiated
SNPs, or one SNP with a large effect has nearly equal frequencies in both ancestries, the component can be
negative.