# Admixed samples

SUMMIT fits SNP heritability (h²) and genetic correlation (rg) from GWAS summary statistics and LD scores. For an
admixed GWAS sample, such as African American or Latino participants, the LD scores should come from the sample
itself, because admixture creates LD that no reference panel has. When the sample's genotypes are not available to the
analyst, SUMMIT-MIX (the keyword `admixed`) composes the LD scores from three inputs. They are reference panels of the
source populations, the GWAS summary statistics and a release of aggregates that the cohort makes once from its
genotypes. The main part of the release is the curve, the covariance of local ancestry by genetic distance, and
composing with it is called **curve mode**. Without a release, a published admixture date takes the place of the curve
(**date mode**). The output is an ordinary LD-score file for `summit fit`.

The release has three more parts. The cell matrix is the covariance of ancestry between 2-cM segments of the genome.
The background term is the LD that pairs of people add when they share segments of the genome, relatives included. The
sample statistic is a small covariance matrix of person-level factors. It gives the same-person term, the part of the
LD scores that comes from each person's genotype variance. That variance depends on the person's own ancestry. Every
part is a summary over people, and none has a row about a person.

The work is split between the **data holder**, who has the cohort's genotypes, and the **analyst**, who has the summary
statistics and the shared files. Every step in the table below except `summit fit` is experimental. The steps have
been checked in simulations and against in-sample LD scores in UK Biobank and All of Us samples ([Accuracy](#accuracy)).
A local-ancestry track, in the last rows of the table, is the set of alleles that people carry on segments of one
local ancestry.

| Command | Runs at | What it makes |
|---|---|---|
| `summit ldscore admixed --step panel` | anyone with the panels | the reference, the LD of each source population from its panel |
| `summit ldscore admixed --step clean` | anyone with the panels | the reference with the panels' own admixture removed |
| `summit ldscore admixed --step derive` | the data holder | the allele frequencies and LD of a source that has no panel, estimated from the cohort's genotypes |
| `summit ldscore admixed --step release` | the data holder | the release, a folder of aggregates over the cohort |
| `summit ldscore admixed --step curve`, `--step bins`, `--step sample-factors` | the data holder | parts of the release made alone, such as the sample statistic of one trait's people (`bins` also runs at the analyst, from the panels or the summary statistics) |
| `summit ldscore admixed --step compose` | the analyst | LD scores of the GWAS sample, from the reference, the release and the summary statistics |
| `summit fit` | the analyst | h² and rg with the composed LD scores |
| `summit ldmatrix admixed` | the analyst | a regional LD matrix for fine-mapping, with the predicted variance of its error |
| `summit ldmatrix admixed --step variance` | the analyst | the residual variance for refitting a region in fine-mapping, raised for the error of the composed matrix and computed from the effects of a first fit |
| `summit sumstats ancestry` | the data holder | summary statistics of each local-ancestry track |
| `summit sumstats ancestry --step import` | either | the same statistics from the output of Tractor |
| `summit fit ancestry` | the analyst | the correlation of causal effects between local-ancestry tracks |

## The reference

Curve mode and date mode need the same reference, built once from public panels of the sources
([The reference](SUMMIT-MIX-details.md#the-reference)).

```bash
summit ldscore admixed --step panel --panel ref/afr --panel ref/eur --names AFR,EUR \
  --genetic-map maps/genetic_map_chr{chr}_combined_b37.txt --threads 16 --out ref/afr_eur
summit ldscore admixed --step clean --ref ref/afr_eur --panel ref/afr --panel ref/eur --names AFR,EUR \
  --threads 4 --out ref/afr_eur_clean
```

Each `--panel` is a PLINK prefix of unadmixed people from one source, in the genome build of the cohort. The last name
is the baseline source, against which the allele-frequency differences between the sources are taken. The reference
holds only panel aggregates and can be shared with the analyst. [Admixed samples, details](SUMMIT-MIX-details.md#terms)
defines the terms of this page and has every option.

## At the data holder

The data holder runs the release where the genotypes are. Remove relatives from the GWAS first
([Things to check](#things-to-check)). Then run the release once, on everyone who enters any GWAS of the cohort, with
the covariates that every GWAS uses, principal components included. Each GWAS uses the same covariates.

```bash
summit ldscore admixed --step release --geno cohort --ref ref/afr_eur_clean --keep gwas_people.txt \
  --covar gwas_covariates.txt --pairs related_pairs.tsv --threads 8 --out release
summit sumstats --geno cohort --pheno phenotypes.tsv --covar gwas_covariates.txt --keep gwas_people.txt \
  --out gwas/cohort
```

`--pairs` lists the related pairs among the release's people in a file with columns IID1 and IID2, for example pairs
with relatedness above 0.0442 in a GRM. Such pairs remain when the traits' GWAS keep different unrelated sets and the
release covers their union. The release estimates the cell matrix in two halves of the people and keeps each family
within one half. With 20 or more pairs it also records summaries of their relatedness. The release takes 10 to 20
minutes on 8 cores for 3,800 to 6,100 people at array density. `summit sumstats` writes the summary statistics of every trait to
`gwas/cohort.sumstats` ([Summary statistics](Summary-statistics.md)).

**What to share.** The folder `release/` holds only aggregates. They are the curve, the cell matrix, the background
term, the sample statistic and the eight MAF and LD bins of the fit. `README.txt` and `release.json` list each file and
the counts of people, SNPs and related pairs. `gwas/cohort.sumstats` holds the summary statistics and, for each pair of traits, the covariance of their phenotypes
and the number of people with both. No file has a row about a person. Share both folders, subject to the cohort's own
rules on small counts.

**What never to share.** The genotypes, the phenotypes, the files given to `--keep`, `--covar` and `--pairs`, and any
per-person or per-pair table such as ancestry estimates, principal components or the relatedness of pairs.

**The 50-person rule.** SUMMIT checks that every released statistic and set of bins describes at least 50 people, and
the `release`, `bins` and `sample-factors` steps refuse fewer. For a trait measured in part of the cohort
([Things to check](#things-to-check)), the cohort may also release the statistic of that trait's people. Two released
statistics whose samples differ by fewer than 50 people would together describe the people who make the difference.
Examples are the release and one trait's statistic, or the statistics of two traits. The data holder must therefore
check that any two released samples differ by at least 50 people.

## At the analyst

The analyst needs the release, the same reference and the summary statistics. One compose run serves most traits, and
[Things to check](#things-to-check) gives the exception.

```bash
summit ldscore admixed --step compose --ref ref/afr_eur_clean --release release --sumstats gwas/cohort.sumstats \
  --annot release/cohort.bins8.annot.gz --out ld/cohort
summit fit --sumstats gwas/cohort.sumstats --ldscores ld/cohort --annot release/cohort.bins8.annot.gz \
  --keep-ambiguous --out results/h2
summit fit --sumstats gwas/cohort.sumstats:height gwas/cohort.sumstats:bmi --ldscores ld/cohort \
  --annot release/cohort.bins8.annot.gz --keep-ambiguous --out results/rg
```

- Compose reads every trait of `gwas/cohort.sumstats` and logs a short plan before it starts. Read the warnings in
  `ld/cohort.compose.log` and the `flags` in `ld/cohort.admixed_ld.json`. The
  [flags table](SUMMIT-MIX-details.md#flags) says which are expected with one release.
- `summit fit --sumstats gwas/cohort.sumstats` estimates h² of every trait of the output, one row per trait in
  `results/h2.results.tsv`.
- When the traits' sample sizes differ, compose writes one LD-score file per sample size and lists them in
  `ld/cohort.n_groups.tsv`. `summit fit` reads this list and fits each trait with its own file.
- The rg fit writes its estimate to `results/rg.log`. It uses the covariance of the two traits' phenotypes that
  `summit sumstats` stored, and the log names it with `source=sumstats`. Text tables of summary statistics from other
  software carry no such value. For them `--overlap-covariance-rg` takes the value from the data holder, and without it
  SUMMIT estimates the covariance from the summary statistics.
- `summit fit` drops A/T and C/G SNPs by default, and `--keep-ambiguous` keeps them. Compose keeps them too, and with
  the option every fit uses the same SNPs. The summary statistics and the composed LD scores come from the cohort's own
  genotypes and share its strand.
- `release/cohort.bins8.annot.gz` holds the eight MAF and LD bins, `release/cohort.bins24.annot.gz` the 24 unpooled
  bins and `release/cohort.maf2.annot.gz` the two MAF classes. [Annotations](#annotations) says which to fit.

Compose and `summit fit` also read text tables of summary statistics in SUMMIT format, or a folder of them. They need
`BETA`, `SE`, `N`, `COV_RANK`, `CHR` and `BP` or `POS`, from least squares or a linear-probability model
([Compose](SUMMIT-MIX-details.md#compose)).

Date mode replaces `--release release` with a published date, for example `--admixture-generations 6` for African
American groups, and needs nothing from the cohort except the summary statistics. Without the release there are no MAF
and LD bins. Fit the two MAF classes instead, made from the panels at the sample's mean ancestry. `--mean-ancestry`
gives it for each source in the order of the reference, for example from published proportions. The classes can also
come from the allele frequencies of the summary statistics
([The MAF and LD bins](SUMMIT-MIX-details.md#the-maf-and-ld-bins)).

```bash
summit ldscore admixed --step bins --ref ref/afr_eur_clean --mean-ancestry 0.80,0.20 --out bins/panels
summit ldscore admixed --step compose --ref ref/afr_eur_clean --admixture-generations 6 \
  --sumstats gwas/cohort.sumstats --annot bins/panels.maf2.annot.gz --out ld/cohort_date
summit fit --sumstats gwas/cohort.sumstats --ldscores ld/cohort_date --annot bins/panels.maf2.annot.gz \
  --keep-ambiguous --out results/h2_date
```

`bash example/admixed_ld_release.sh` runs the reference, the release and the analyst's commands on simulated data.
`bash example/admixed_ld.sh` runs the separate steps, date mode, in-sample LD scores for comparison and fine-mapping.
Each takes about a minute.

## Annotations

Compose takes any annotation of the fit as `--annot`, as `summit fit` does. Its 0/1 columns may be MAF classes or
functional annotations, and they may overlap. Compose works on the distinct combinations of the columns on the GWAS
SNPs. Its memory and time grow with their number, and it stops at more than 64 unless `--max-annotation-atoms` raises
the limit. The eight bins with a few functional columns stay within it. The release's curve and sample statistic do
not depend on the annotation, and one release therefore serves every annotation the analyst chooses.

Annotations that depend on the cohort's own LD, such as the MAF and LD bins, can only come from the cohort's release,
because their local LD score is computed from the cohort's genotypes. For total heritability we recommend a model
partitioned by MAF and LD. The eight bins suit samples of a few thousand people and traits of low heritability. In
UK Biobank samples of 3,781 and 6,111 people they gave accurate totals ([Accuracy](#accuracy)). Large samples can fit
the 24 unpooled bins (six MAF bins by four LD quartiles). Fit the two MAF classes cut at 0.05 in date mode, where the
cohort's bins are not available. Fit them also in small samples, such as 2,248 multiracial All of Us participants,
where the heritability of eight bins is poorly determined
([The MAF and LD bins](SUMMIT-MIX-details.md#the-maf-and-ld-bins)). For enrichment, split the two MAF classes by
membership in a functional annotation into four classes, or add the functional annotation as an overlapping column next
to the eight bins.

The `bins` and `release` steps take `--maf-cuts`, `--ld-quantiles` and `--maf-class-cut` for other MAF and LD bins.
`--no-bins` makes none, and the analyst then brings the annotation of the fit.

## How it works

LD in an admixed sample has two parts.

- **LD within each source.** Nearby SNPs are correlated within each source population. In an admixed person this LD
  survives on stretches of the genome inherited from one source. SUMMIT-MIX takes it from the panels, weighted by the
  sample's ancestry.
- **Admixture LD.** Local ancestry changes slowly along the genome, and a person's ancestry at two points tens of
  centimorgans (cM) apart is still correlated. SNPs whose allele frequencies differ between the sources are therefore
  correlated over long distances. The size of this LD depends on the frequency differences, which come from the
  panels, and on how fast the correlation of local ancestry decays with distance.

![Covariance of local ancestry by genetic distance in an admixed UK Biobank sample, measured and from a 6-generation date; and the LD score gathered from partners up to a given distance, from the panels alone and with admixture LD.](assets/admixed-ld-how.png)

(a) The covariance of local ancestry at two points of the genome, by their genetic distance, in an admixed UK Biobank
sample of 3,781 people (after adjusting for the GWAS's principal components). Curve mode measures it in the cohort.
Date mode assumes the decay that a single admixture event 6 generations ago would give. (b) The LD score of SNPs on
chromosome 22, averaged over SNPs, counting only partners up to the distance on the x axis. The panels' LD is complete
within about 1 cM, and admixture LD keeps adding to the LD score out to about 30 cM. LD scores computed in reference
panels hold only the first part.

Two more terms enter the composed LD scores.

- The GWAS standard errors depend on each SNP's variance in the sample. That variance depends on the sample's mean
  ancestry and on the variance of local ancestry. SUMMIT-MIX reads both from the summary statistics.
- A GWAS sample also carries small LD terms of its own. The same-person term arises because each person's genotype
  variance depends on their own ancestry. The background term comes from people who share segments of the genome. The
  release measures both, the first through the sample statistic. Date mode composes the first
  under random mating and leaves out the second.

### Curve mode and date mode

The heritability ratio in this table is the heritability summed over traits with composed LD scores divided by the
same sum with in-sample LD scores, from the same summary statistics. A ratio of 1 means no error. Each range runs over
the sets of source panels tried.

| | Curve mode | Date mode |
|---|---|---|
| Needs from the cohort | one run of the `release` step where the genotypes are | nothing |
| What the cohort shares | aggregates only, no row describes a person | nothing |
| Needs from elsewhere | panels, summary statistics | panels, summary statistics, a published admixture date |
| Heritability ratio in All of Us participants of African ancestry | 0.997 to 1.014 | 0.92 to 0.98 (6 generations) |
| Heritability ratio in All of Us participants of Admixed American ancestry | 1.007 to 1.008 | 1.006 to 1.011 (11 generations) |

We recommend curve mode when the cohort can run the release. The accuracy of date mode depends on the date. In a
multiracial group of 2,248 All of Us participants, date mode gave 0.979 to 0.999 at the published date of 6
generations and 0.57 to 0.60 at a date of 1 generation (two MAF classes).

## Accuracy

We developed the method in two UK Biobank samples of African ancestry (an admixed sample of 3,781 people and a sample
of 6,111 that also includes unadmixed people, 405,807 array SNPs, 32 traits) and tested it in All of Us.

![Per-SNP LD scores from the panels and from SUMMIT-MIX against in-sample LD scores in an admixed UK Biobank sample.](assets/admixed-ld-accuracy.png)

LD scores of each SNP in the admixed UK Biobank sample of 3,781 people. (a) LD scores from the African and European
panels, mixed in the sample's proportions, leave out the admixture LD and are lower than the in-sample LD scores for
most SNPs. (b) SUMMIT-MIX in curve mode agrees with the in-sample LD scores SNP by SNP.

![Heritability ratio over 32 traits for SUMMIT-MIX and for reference panels, in two UK Biobank samples of African ancestry.](assets/admixed-ld-h2.png)

The heritability ratio over 32 traits, each compared with the in-sample LD scores of its own GWAS sample, with eight MAF
and LD bins. Curve mode used one release of the whole sample, with the statistic of each trait's people for the four
traits measured in part of the sample ([Things to check](#things-to-check)). It gave 0.987 and 0.993 in the two samples,
and 0.997 and 0.998 with two MAF classes. LD scores from reference panels, including the admixed 1000 Genomes panels,
gave 0.62 to 1.40, and their error changed between the two samples. The All of Us results are in the table of
[Curve mode and date mode](#curve-mode-and-date-mode). In All of Us, the same panels used directly as reference LD
scores gave heritability ratios up to 63% away from 1.

## Things to check

- Use least-squares or linear-probability summary statistics. Logistic and mixed-model standard errors give a wrong
  mean ancestry. Compose lists in its log the traits whose standard errors imply a mean ancestry far from that of the
  other traits (flag `se_regression_outlier_traits`).
- Make the release with the covariates of the GWAS, the same for every trait. Give every summary-statistic file a
  `COV_RANK` column, the number of covariates other than the intercept, principal components included. The output of
  `summit sumstats` has it. For files without one, compose takes the release's covariate rank and logs it. `summit fit` then
  needs `--cov-rank` with the same value and warns when the option is missing.
- One release serves the cohort. Compose warns when a trait's GWAS sample holds less than 85% of the release's people.
  Compose such a trait alone, with the statistic of its own people
  ([how](SUMMIT-MIX-details.md#traits-measured-in-part-of-the-cohort)). The statistic gives the same-person term of the
  trait's people, and the admixture LD within chromosomes comes from the release's curve of all participants. We
  tested this on 40 traits measured in fewer than 85% of All of Us participants of African ancestry. With each trait's
  own statistic, composed heritability was 1.6% to 3.4% higher than with in-sample LD scores. This error is larger
  than that of the curve-mode column in [Curve mode and date mode](#curve-mode-and-date-mode).
- If the panels and the cohort may be on different strands, add `--drop-ambiguous` to the `panel`, `release` and
  `compose` steps. The release stops when it detects this.
- Remove relatives above relatedness 0.0442 from every GWAS, for example by keeping a maximal unrelated set, and make
  the release on the people of these GWAS. Composed LD scores hold the LD of all pairs of people, relatives included,
  but the shared environment and untagged variants of relatives inflate h²
  ([Related individuals](Related-individuals.md#simulations)). The `REL_M` correction of that page leaves the related
  pairs out of the fit. It works with in-sample LD scores that carry `LD_REL` columns or with LD scores of unrelated
  people, and its use with composed LD scores, which have no `LD_REL` columns, has not been checked.
- A step whose `--out` prefix already has files stops, and `--overwrite` replaces them. Give each new release a new
  folder.

## More analyses

| Analysis | Commands | Details |
|---|---|---|
| Traits measured in part of the cohort | `--step sample-factors --keep`, `--step compose --sample-factors` | [Traits measured in part of the cohort](SUMMIT-MIX-details.md#traits-measured-in-part-of-the-cohort) |
| Genetic correlation with a GWAS of a source population | `--step compose --cross-source EUR`, `summit fit --ldscores-h2-1 --ldscores-h2-2` | [Cross-population LD](SUMMIT-MIX-details.md#cross-population-ld) |
| Fine-mapping with a composed LD matrix | `summit ldmatrix admixed`, `--step variance` | [Fine-mapping](SUMMIT-MIX-details.md#regional-ld-matrices-and-fine-mapping) |
| Correlation of effects across local ancestries | `summit sumstats ancestry`, `summit fit ancestry` | [Local ancestries](SUMMIT-MIX-details.md#correlation-of-effects-across-local-ancestries) |
| A source without a panel | `--step derive` | [Sources without a panel](SUMMIT-MIX-details.md#sources-without-a-panel) |
| Three or more sources | `--sources AFR,EUR,NAT` | [Compose](SUMMIT-MIX-details.md#compose) |
| The curve or the bins alone | `--step curve`, `--step bins` | [The release](SUMMIT-MIX-details.md#the-release) |

`example/admixed_ld_real_data.sh` is a template of every step for a real cohort. [LD matrices](LD-matrices.md) describes
`summit ldmatrix`, and [Local ancestry](Local-ancestry.md) the local-ancestry component of heritability in a sample with
its genotypes.

## Limits

- Each source needs a panel whose LD is that of the source. A panel of a related population weakens the admixture LD.
- Fine-mapping in a sample selected on the trait (for example, cases and controls of a disease with a strong locus
  that differs between ancestries) needs in-sample LD at the loci that drive the selection. Genome-wide estimates are
  little affected.
- The correlation between tracks depends on correct local-ancestry calls.
