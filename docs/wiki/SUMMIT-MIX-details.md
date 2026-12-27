# Admixed samples, details

SUMMIT-MIX, run with the keyword `admixed`, composes LD scores for an admixed GWAS sample from reference panels and
aggregate statistics of the cohort. Read [Admixed samples](Admixed-cohorts-without-in-sample-LD.md) first for what each
step does and whether the data holder or the analyst runs it. The steps are values of `--step` of
`summit ldscore admixed` (`panel`, `clean`, `derive`, `release`, `curve`, `bins`, `sample-factors` and `compose`) and
of `summit ldmatrix admixed` (`variance`), and the text names them by these values. `summit sumstats ancestry` and
`summit fit ancestry` make the summary statistics of the local-ancestry tracks and the correlation of effects between
tracks ([Correlation of effects across local ancestries](#correlation-of-effects-across-local-ancestries)).

## Terms

| Term | Meaning |
|---|---|
| curve mode, date mode | Curve mode composes the LD scores with the cohort's release. Date mode replaces the release with a published admixture date, the number of generations since the sources mixed. |
| source, baseline source | A population that the cohort descends from, such as African or European, with a reference panel. The frequency differences are taken against the last source given, the baseline. |
| curve | The covariance of local ancestry between two SNPs of the cohort as a function of their genetic distance (the weighted LD curve). |
| same-person term | The part of the in-sample LD that comes from each person paired with themselves, because a person's genotype variance depends on their ancestry. It is of order 1/N per pair of SNPs and summed over all partners. |
| background term | LD that pairs of people add when they share segments of the genome identical by descent, relatives included. |
| cell matrix | The covariance of the cohort's ancestry between 2-cM segments (cells) of the genome, which holds long-range structure that one value per distance cannot. |
| sample statistic | A small covariance matrix of person-level factors of a GWAS sample. The factors are a general scale of each person's genotype variance, the ancestry proportions and the local-ancestry variances. The statistic is estimated separately on the odd and the even chromosomes, which cancels each person's noise, and it records the same-person LD mass observed between chromosomes. Compose takes the same-person term from it and scales that term to match this mass. |
| release | The folder that the cohort shares: the curve, the background term, the cell matrix, the sample statistic and the MAF and LD bins, all aggregates. |
| LD mass | The sum of squared correlations over all pairs of SNPs, weighted by the share of each SNP's variance that the covariates leave. It is the total of the LD scores, and the heritability estimate is roughly inversely proportional to it. |
| heritability ratio | The heritability summed over traits with composed LD scores divided by the same sum with in-sample LD scores, from the same summary statistics. A ratio of 1 means no error. |
| track | The alleles that people carry on segments of one local ancestry. A local-ancestry-aware GWAS such as Tractor estimates one effect per track at each SNP. |
| V | Each SNP's variance weight, the share of its variance that the GWAS covariates leave ([LD scores](LD-scores.md#covariates-and-snp-variance-weights)). The LD scores of a GWAS with covariates carry it as a column. |
| plan | What compose will use, logged before it composes and stored in its json ([Compose](#compose)). |
| ν (nu) | The GWAS sample size less its covariates, N − COV_RANK − 1. |
| band | Pairs of SNPs within 3 Mb, whose covariances the reference stores. |

## Model

The GWAS sample descends from source populations s (two in the simple case, A and B). The covariance of the dosages of
SNPs j and k, d cM apart, is

```text
C(j,k) = Σ_s π_s(d) C_s(j,k) + δ_j δ_k κ(d),        π_s(d) = m_s exp(-λ_s d),
C(j,j) = Σ_s m_s v_s(j) + δ_j² κ(0),
```

with C_s and v_s the panels' covariances and variances, m_s the mean ancestry and λ_s the rate per cM at which the
weight decays. The difference of the sources' allele frequencies is δ_j = p_A(j) − p_B(j), and the kernel κ(d) is the
covariance of local ancestry at distance d. Within-source LD
survives only on segments of one ancestry that have not recombined since admixture, hence the weight π_s(d). With more
than two sources, δ_j δ_k κ(d) becomes D_j' K(d) D_k, with D_j the frequency differences against the baseline source
and K(d) a matrix.

The GWAS adjusts for principal components, and these track each person's global ancestry. Everything therefore uses the
adjusted genotypes and the residual kernel κ_res(d). It starts at the variance of local ancestry, decays at a rate set
by the time since admixture, and is a small negative constant between chromosomes.

The LD score of SNP j is the sum over all SNPs of the genome of the squared correlations (SUMMIT's genome-wide LD
scores). Pairs in the band use the panel covariances, with each squared panel covariance replaced by its unbiased
estimate. Pairs farther apart carry only admixture LD and are summed by a fast Fourier transform along each chromosome.
Pairs on different chromosomes use the between-chromosome value of the kernel.

A GWAS of N people adds the same-person term and the background term to the expected squared correlation. In curve
mode the same-person term comes from the sample statistic and the background term from the curve, and the cell matrix
replaces the kernel for pairs of SNPs far apart. Date mode composes the same-person term under random mating and uses
neither the background term nor the cell matrix.

**Cohort quantities from the standard errors.** For a least-squares GWAS, 1/(N SE² + β̂²) is proportional to the
variance of the adjusted genotype, `m v_A + (1 - m) v_B + δ² κ_res(0)`. A regression across SNPs without an intercept
gives m and κ_res(0). SNPs with χ² ≥ 80 and outlying residuals are left out, and with several traits the medians are
used. Compose estimates m and κ_res(0) this way in curve mode and in date mode. `--mean-ancestry` and `--kappa0` (the
value of κ_res(0)) replace the estimates. Logistic and mixed-model standard errors weight people differently and move
m. Use least-squares or linear-probability statistics.

## The reference

The `panel` step reads one PLINK 1 BED or PLINK 2 PGEN prefix per source (`--panel`, with the names in `--names`), in
the genome build of the cohort and of the summary statistics. Use the cohort's SNP set or a superset. Autosomes only.

- Variants are matched between panels by position and alleles (`--match id` matches by ID). Strand flips are resolved
  except for A/T and C/G SNPs, and these are matched as listed. `--drop-ambiguous` leaves them out of the reference.
- Positions in cM come from `--genetic-map` (one file per chromosome with `{chr}`, or one file with a chromosome
  column), otherwise from the CM column of the panel, otherwise 1.2 cM per Mb with a warning. A map whose rates are not
  0.2 to 6 cM per Mb (a map in Morgans, or base pairs in the CM column) stops the step.
- The reference stores, for each chromosome, the frequencies, variances and covariances of all pairs in the band
  (`--window-kb`, default 3,000), with the moments that give each covariance's sampling variance. For about 400,000
  array SNPs and two sources it is about 4 GB.

Panels drawn from a biobank have a little admixture between the sources, and their members include cryptic
relatives. The `clean` step measures both with the estimators used for the cohort, run on each panel without
covariates. It removes a panel's admixture LD when its kernel at zero distance is at least 3 jackknife standard
errors above zero. It also records the panel's own background term. Compose removes that term inside the band. Run
it on every reference. `--from-fits` applies the fits of a cleaned reference to a converted or subset copy made from
the same panels, where the panel genotypes are not available. The reference holds only panel aggregates and can be
shared with the analysts. The `clean` step writes the cleaned files into a staging folder inside `--out` and moves
them into place when all are written. A run that stops therefore leaves no partly cleaned reference, and the same
command can be run again with `--overwrite`.

**Panel choice.** Each source needs a panel whose LD is that of the source. In All of Us, the choice of source panels
moved the heritability ratio of curve mode by at most 0.017 at array SNPs. Used directly as reference LD scores, the
same panels gave heritability ratios up to 63% away from 1. Use unadmixed panels of at least about 100 people from
the populations closest to the cohort's sources. For African American cohorts these are West African panels such as the
Yoruba and Esan of 1000 Genomes or a panel of several West African populations. A source without such a
panel can be derived ([Sources without a panel](#sources-without-a-panel)). Leaving a source out puts its admixture LD
on the wrong SNPs.

## The release

`release` is the cohort's step. It runs `curve` and `bins` on the same people, with the same options, and writes one
folder with these files.

| File | What it holds |
|---|---|
| `cohort.curve.tsv`, `cohort.curve.json` | the curve every 0.25 cM up to the longest chromosome and between chromosomes, the decay fits, the moments of global ancestry, and the counts of people, SNPs and related pairs |
| `cohort.background.tsv` | the background term by distance and between chromosomes |
| `cohort.cells.npz` | the cell matrix, estimated in two halves of the people so that its square is unbiased (about 27 MB for two sources) |
| `cohort.sample_factors.json` | the sample statistic |
| `cohort.bins8.annot.gz`, `cohort.bins24.annot.gz`, `cohort.maf2.annot.gz` | the eight MAF and LD bins, the 24 unpooled bins and the two MAF classes (0/1 columns per SNP; none with `--no-bins`) |
| `release.json`, `README.txt` | what was made, from how many people and covariates, with which reference, and the list of what to share and what never to share |
| `release.log`, `run.json` | the log of the run, and its run record (the command line, step, status and version) |

Every file holds aggregates over the release's people, and none has a row about a person. Make the release on everyone
who enters any GWAS of the cohort (`--keep`), with the covariates that every GWAS uses, principal components included
(`--covar`). `--pairs` is a file of related pairs with columns IID1 and IID2 (optionally FID1, FID2 and a
kinship column), for example pairs with relatedness above 0.0442 in a GRM of PC-adjusted genotypes. They keep each
family within one half of the cell matrix (`--kinship-col` and `--kinship-min` select pairs). With fewer than 20 listed
pairs the curve records no summary over them, since such a summary would be close to one pair's value (the flag
`relative_pair_summaries_omitted`).

`--out` is a new folder, and missing parent folders are created. The release checks its inputs before it writes
anything and refuses a sample of fewer than 50 people. It builds the new folder next to `--out` and moves it into
place when it is complete. A run that stops leaves its partial folder and log at `OUT.failed`. The curve stops when
the cohort's alleles disagree with the reference at many shared positions (another genome build) and when
strand-ambiguous SNPs have frequencies that fit the other strand (pass `--drop-ambiguous` to the `panel`, `release`
and `compose` steps). It records the share of missing genotypes. The sample statistic is estimated separately on the odd
and the even chromosomes. A release on SNPs of one chromosome therefore has no sample statistic, and its README says
so.

The `curve` and `bins` steps can also be run alone. `curve` writes the same curve files under its `--out` prefix.
`--no-sample-factors` leaves out the statistic, and `--no-background` the background term (with `--pairs` it
then writes the listed pairs' own profile, `.relatedness.tsv`). A curve on one chromosome has no statistic (the flag
`sample_factors_not_made`). Each chromosome's background SNPs are held in memory (people × SNPs); above
`--background-memory-gb` (default 32) a random subset of them is used. The term stays unbiased.

## The MAF and LD bins

SNPs are placed in six MAF bins, cut at 0.02, 0.05, 0.1, 0.2 and 0.3, and in the quartiles of a local in-sample LD
score within each. This gives 24 bins (`maf_0_0.02_ld1` to `maf_0.3_0.5_ld4`). The eight bins pool these by quartile
into two MAF classes, below 0.05 (`maf_low_ld1` to `maf_low_ld4`) and at least 0.05 (`maf_high_ld1` to
`maf_high_ld4`). The
local score of a SNP is the sum of the unbiased squared correlations, r² − (1 − r²)/(n − 2) in n people, of its
genotypes with those of the SNPs within 1 Mb on either side, without covariates. The MAF is the minor allele's count
among the called genotypes of the same people, divided by twice their number. SNPs without variance in these people
are left out, as rows and as partners. The quartiles are taken over every SNP of `--geno`. Cut the bins on the SNP
set of the GWAS. A bin or class without any SNP, such as the MAF class below 0.05 of SNPs filtered on MAF, is left out
of the files with a log line.

The score is local because a score summed over the whole genome holds the sample's own sampling noise, mostly its
same-person term. Quartiles cut on such a score select SNPs on that noise. Quartiles cut on composed LD scores select
SNPs on the sampling noise of the panels. A local score carries little of either. Only the cohort can compute it, and
the release therefore includes the bins.

```bash
summit ldscore admixed --step bins --geno cohort --keep gwas_people.txt --threads 8 --out bins/cohort
```

writes `bins/cohort.bins8.annot.gz`, `bins/cohort.bins24.annot.gz`, `bins/cohort.maf2.annot.gz` and
`bins/cohort.bins.json`. `--scores` also writes each SNP's MAF and local score (`.local_ld.tsv.gz`). The fit does not
need them. `--maf-cuts`, `--ld-quantiles` and `--maf-class-cut` (one of the MAF cuts) give other bins. For example
`--maf-cuts 0.01,0.05,0.2 --ld-quantiles 3` writes four MAF bins by three LD tertiles
(`bins/cohort.mafcuts0.01-0.05-0.2_ld3_class0.05.bins12.annot.gz`), pooled into six bins (`.bins6.annot.gz`) and two
MAF classes (`.maf2.annot.gz`). `release` takes the same options, and `release --no-bins` makes no bins.

**Two MAF classes.** Without the cohort's bins, fit two MAF classes cut at 0.05 (`maf_low`, `maf_high`). They need only
the MAF, from an allele-frequency column of the summary statistics or from the panels at the GWAS's mean ancestry (the
`mean_ancestry` of compose's [plan](#compose), or a published value).

```bash
summit ldscore admixed --step bins --sumstats gwas/cohort.sumstats:height --out bins/gwas
summit ldscore admixed --step bins --ref ref/afr_eur_clean --mean-ancestry 0.80,0.20 --out bins/panels
```

`--sumstats` takes one trait of a `summit sumstats` output, or a text table with `SNP`, `CHR`, `BP` (or `POS`) and an
allele-frequency column. The step stops when a table has no positions.

Two MAF classes are also the more stable readout in small samples, where the heritability of eight bins is poorly
determined. In the admixed UK Biobank sample of 3,781 people, curve mode with one release gave a heritability ratio of
0.997 with two MAF classes and 0.987 with eight bins.

## Compose

`--sumstats` takes the output of `summit sumstats` (`PREFIX.sumstats`, every trait in it) or SUMMIT text tables with
`BETA`, `SE`, `N` and `COV_RANK`. `COV_RANK` is the number of covariates of the GWAS other than the intercept,
principal components included. Text tables are given as files or as a directory, of which compose reads every file
whose name does not start with a dot, as `summit fit` does. Variants are matched by `CHR` and `BP`; if the summary statistics lack them,
give the GWAS variant table with `--snps` (BIM, PVAR, or a table with SNP CHR BP A1 A2). `--annot` is the annotation
of the fit. Its 0/1 columns may overlap, for example the eight bins with coding or conserved regions as further columns.
Compose then works on their disjoint combinations and writes the columns as given. Its memory and time grow with the
number of combinations, and it stops when the columns form more than 64 of them on the GWAS SNPs
(`--max-annotation-atoms`).

**COV_RANK.** ν = N − COV_RANK − 1 sets the size of the same-person term, and `summit fit` uses COV_RANK in
the same way. Give every summary-statistic file a COV_RANK column. `--cov-rank` sets the rank of every file and
overrides the column, as it does in `summit fit`, and compose logs each override. A file without the
column takes the covariate rank of the release's curve (flag `cov_rank_from_curve`) or of a statistic given with
`--sample-factors` (flag `cov_rank_from_sample_statistic`). The same files then need `--cov-rank` with that value in
`summit fit`. It warns when the LD scores were composed with a covariate rank and the option is missing.
In date mode without either, ν = N − 1 and compose records `cov_rank_missing`. A COV_RANK that differs from the
curve's covariate rank records `covariates_differ_from_curve`, because the curve must use the GWAS's own covariates.

**Curve mode** (`--release DIR`, or `--curve PREFIX` for a curve alone). The kernel beyond 2 cM, the decay of the
within-source weights and the moments of global ancestry come from the curve. Below 2 cM the curve also holds
within-source LD, and the kernel there is an exponential from κ_res(0) of the standard errors to the curve's value at
2 cM. Compose stops when the curve at 2 cM is above κ_res(0), because then the two inputs describe different samples or
covariates. The background term is added at every distance, smoothed as a constant plus decaying exponentials fitted
from 3 cM on, and the panels' own background is removed inside the band. The cell matrix takes the place of the kernel
for pairs of SNPs whose 2-cM cells have midpoints at least 10 cM apart on a chromosome, and for pairs on different
chromosomes. The same-person term comes from the release's sample statistic. `--relatedness none`, `--no-cell-matrix`
and `--no-sample-factors` leave out the three cohort terms, and `--sample-factors FILE` gives the statistic of a GWAS
sample of its own ([Traits measured in part of the cohort](#traits-measured-in-part-of-the-cohort)).

**Date mode** (`--admixture-generations T`). The kernel decays at T/100 per cM from κ_res(0) to the between-chromosome
constant −2 κ_res(0)/(T G), with G the genetic length of the genome in Morgans. We used 6 generations for African
American and African Caribbean groups and 11 generations for US Latino groups. In the two UK Biobank samples (3,781 and
6,111 people), 6 generations gave heritability ratios of 1.006 and 0.992. Five generations gave 0.950 and 0.963, and 7
generations gave 1.051 and 1.015. The same-person term needs the standard deviation of global ancestry. Give a
published value with `--ancestry-sd`; otherwise compose uses the value that m and κ_res(0) imply under random mating,
(2 m (1 − m) − κ_res(0))/4. Assortative mating makes this value too small. Date mode has no background term and no cell
matrix.

**Several sources.** `--sources AFR,EUR,NAT` composes three or more sources (the last is the baseline). The names are
those of the reference's panels, and NAT stands here for an Indigenous American source. Give the same
`--sources` to the `release` (or `curve`), `compose` and `sample-factors` steps and to `summit ldmatrix admixed`. The
`panel` and `clean` steps take the panels' `--names`. `derive` keeps the sources of the reference named in `--known`
(all by default). `--mean-ancestry` and `--kappa0` replace the values from the standard errors.

**One file per GWAS sample size.** The same-person and background terms belong to each GWAS's sample. When the traits'
median N differ by more than 1%, compose writes one file per group of traits (`ld/cohort.n<N>.gw.ldscore.gz`, listed
with their traits and N in `ld/cohort.n_groups.tsv`, next to the files, and the folder can be moved). `summit fit`
with `--ldscores ld/cohort` (or `ld/cohort.gw.ldscore.gz`) reads that list and fits each trait with its own group's
file. A trait not in the list stops the run, and so does a trait whose summary statistics have a median N more than 1%
from the list's. With a directory of summary statistics, `summit fit` writes the file each trait used to
`OUT.ldscore_groups.tsv`, the results to `OUT.results.tsv` and each group's own fit to `OUT.ldgroups/<k>/`.
`--ldscore-groups off` fits every trait with the file given. `ld/cohort.gw.ldscore.gz` is the file for the median N.
When no group's LD mass differs from it by more than 0.1%, as in large samples, it serves every trait and no group files are written.
`--single-n` writes only that file.

**The plan.** Before composing, compose logs what it will use. The plan names the mode and the source of the decay,
the source of the same-person term and of the background term, the cell matrix, the ancestry, the sample sizes and the
flags so far. It is stored as `plan` in `ld/cohort.admixed_ld.json`, with the LD-score file each trait was given.
`--require statistic,cells` (any of curve, statistic, cells,
relatives, background) stops with an error when one of them would be missing, for example in a pipeline.

**Genetic correlation.** Fit traits of the same GWAS sample with `--keep-ambiguous`. Without it `summit fit` drops A/T
and C/G SNPs. Two GWAS of the same people share one strand, and these SNPs need no alignment. When both traits come from
one `summit sumstats` output, `summit fit` uses the covariance of their phenotypes stored there. For text tables,
`--overlap-covariance-rg` gives this covariance, and without it SUMMIT estimates it from the summary statistics. A
genetic-correlation fit uses the LD-score file given for both traits, and `--ldscores ld/cohort` gives the file for the
traits' median N.

## Traits measured in part of the cohort

One release serves every GWAS of the cohort, and compose scales the same-person and background terms to each trait's N.
This assumes that each GWAS sample is a random subset of the release's people. A trait measured in a selected part of
the cohort can also differ in ancestry and relatedness. In the UK Biobank samples, participants with a measurement of
heel bone mineral density had a mean African ancestry 0.06 and 0.05 below that of the whole sample. Compose therefore
flags traits whose GWAS N is below 85% of the release's people (`gwas_sample_smaller_than_release`, threshold
`--min-release-share`). For such a trait the cohort also releases the statistic of the trait's people, made with the
same covariates, and the analyst composes the trait alone with it.

```bash
summit ldscore admixed --step sample-factors --geno cohort --ref ref/afr_eur_clean \
  --keep fluid_intelligence_people.txt --covar gwas_covariates.txt --threads 8 --out release_extra/fluid_intelligence
summit ldscore admixed --step compose --ref ref/afr_eur_clean --release release \
  --sumstats gwas/fluid_intelligence.tsv --sample-factors release_extra/fluid_intelligence \
  --annot release/cohort.bins8.annot.gz --out ld/fluid_intelligence
```

For fluid intelligence, measured in half of each UK Biobank sample, the release alone gave heritability ratios of 1.10
and 1.02, and the release with the trait's statistic 1.02 and 1.01. The statistic gives the same-person term of the
trait's people. The admixture LD within chromosomes and the moments of global ancestry come from the curve of all
participants. For the 40 traits of All of Us participants of African ancestry that were measured in fewer than 85% of
them, the release with each trait's statistic gave heritability ratios of 1.016 to 1.034.

`sample-factors` and `bins` refuse fewer than 50 people, as `release` does. Two released statistics or sets of bins
whose samples differ by fewer than 50 people would together describe the people who make the difference. This holds
for every pair of them, such as the release and one trait's statistic, the statistics of two traits, or two sets of
bins. The cohort therefore releases a further statistic only when its sample differs from every other released sample
by at least 50 people.

## The sample statistic

Under random mating each person's genotype variance follows their global ancestry. In real samples the leverages of
the covariates (the hat values h_ii, the diagonal of the covariates' projection matrix) and, in first-generation
groups, the parents' ancestries also matter, most in samples of a few hundred people. The sample statistic measures
this on the GWAS sample with its covariates. It is estimated separately on the odd and the even chromosomes, and
this cancels each person's noise. It records the same-person LD mass observed between chromosomes, and compose
scales its same-person term to match that mass. It also records the mean and standard deviation of the covariates'
hat values. Date mode composes the same-person term under random mating. That term was 5% to 6% larger than with the
statistic in the two UK Biobank samples and 26% to 31% larger in a multiracial group of 2,248 All of Us
participants.

`sample-factors` makes the statistic alone, for example for one trait's people; give it another `--out` than the
release's. It can also record the sample's realized LD mass, exactly from per-chromosome Gram matrices (the cost of a
GRM; `--no-ld-mass` skips it) or with B random probes (`--ld-mass-probes B`). A few hundred probes give the total to
about 1%; the between-chromosome part is a small difference of large sums and much less precise. With it, compose flags
a difference of more than 5% between its LD mass and the realized one, and `--calibrate-between-chromosomes` puts the
difference on pairs of SNPs on different chromosomes, equally per pair.

## Flags

Compose records a flag in `ld/cohort.admixed_ld.json` (`flags`) for every departure from its default composition that
it allows, and logs a warning or a note. The default composition is curve mode with the release's curve, cell matrix
and sample statistic, for a GWAS on the release's people with the release's covariates. Inputs that disagree stop the step instead. The curve records its flags in
`cohort.curve.json`. Flags marked "expected" are normal when one release serves every GWAS of the cohort. The flags of
the track steps are listed under [Correlation of effects across local ancestries](#correlation-of-effects-across-local-ancestries).

| Flag | Step | Meaning | What to do |
|---|---|---|---|
| `relatedness_curve_sample_differs` | compose | The GWAS's N differs from the release's people by more than 1%, and the background term is scaled by N (N − 1)/(n (n − 1)). Expected. | Nothing, unless the trait was measured in a selected part of the cohort (see `gwas_sample_smaller_than_release`). |
| `sample_factors_from_release` | compose | The same-person term comes from the release's statistic, scaled to the GWAS's N. Expected. | Nothing. |
| `cov_rank_from_curve` | compose | Summary statistics without COV_RANK took the covariate rank of the release's curve. Expected when every GWAS used the release's covariates. | Add a COV_RANK column, or pass the same `--cov-rank` to `summit fit`. |
| `cov_rank_from_sample_statistic` | compose | Summary statistics without COV_RANK took the covariate rank of the statistic given with `--sample-factors` (date mode). | As for `cov_rank_from_curve`. |
| `sample_factors_snps_differ` | compose | The GWAS has more than 2% fewer or more SNPs than the statistic, whose realized mass is rescaled by the squared ratio of SNP counts. Expected when the GWAS uses a subset of the release's SNPs. | Nothing for a random subset; make the release on the GWAS's SNPs if the subset is selected (for example by MAF). |
| `gwas_sample_smaller_than_release` | compose | A trait's GWAS N is below 85% of the release's people (of the given statistic's people with `--sample-factors`). | Compose the trait alone with the statistic of its own people ([Traits measured in part of the cohort](#traits-measured-in-part-of-the-cohort)). |
| `se_regression_outlier_traits` | compose | A trait's standard errors give a mean ancestry or κ_res(0) far from the other traits'. Logistic or mixed-model SEs, other covariates or another sample of people do this. | Use least-squares or linear-probability statistics; compose a trait of another sample alone with its own statistic. |
| `covariates_differ_from_curve` | compose | A GWAS's COV_RANK (or `--cov-rank`) differs from the covariate rank of the curve. | Make the release with the GWAS's own covariates, the same for every GWAS. |
| `cov_rank_missing` | compose | Summary statistics without COV_RANK and nothing else that gives it (date mode); ν = N − 1. | Pass `--cov-rank` or add a COV_RANK column. |
| `curve_without_sample_factors` | compose | The curve lists no sample statistic (a curve made with `--no-sample-factors`, or on SNPs of one chromosome), so the same-person term is under random mating. | Make the release on SNPs of two or more chromosomes, or pass `--sample-factors`. |
| `sample_factors_sample_differs` | compose | A statistic given with `--sample-factors` is of more than 1% more or fewer people than the GWAS's N. | Make the statistic on the GWAS's own people. |
| `sample_factors_calibration_large` | compose | The statistic's term needed a factor outside 0.8 to 1.25 to match its realized mass. | Check that the statistic and the GWAS have the same people and covariates. |
| `sample_factors_not_calibrated` | compose | The term could not be scaled to the realized mass (a mass that is not positive); it is used as estimated. | As for `sample_factors_calibration_large`. |
| `sample_factors_not_psd` | compose | The split-half estimate of the factors' covariance has a negative eigenvalue; it is used as estimated. | Nothing; it happens in small samples. |
| `ld_mass_differs_from_cohort` | compose | The composed LD mass differs by more than 5% from the realized mass that the statistic records. | Look for a missing source, other covariates or another sample; `--calibrate-between-chromosomes` moves the difference between chromosomes. |
| `between_chromosome_shift_skipped` | compose | `--calibrate-between-chromosomes` was not applied: no realized LD mass, or one too noisy. | Make the statistic with its LD mass, or with more probes. |
| `nu_differs_from_gwas_n` | compose | `--nu` was given and differs from N − COV_RANK − 1 by more than 2%. | Leave out `--nu`. |
| `panel_admixture_unmeasured` | compose | A panel of the reference was not cleaned. | Run the `clean` step. |
| `ancestry_sd_from_identity` | compose | Date mode without `--ancestry-sd`: the SD of global ancestry is the one implied under random mating, a lower bound. | Pass `--ancestry-sd` with a published value. |
| `kernel_flat_join` | compose, ldmatrix | With `--allow-flat-kernel-join`: the curve at 2 cM is not below κ_res(0), and the kernel is held at the curve's value below 2 cM. | Check that the curve and the summary statistics come from the same people and covariates. |
| `relatedness_no_pairs` | compose | `--relatedness curve` with a curve without the background term whose listed relative pairs are not in the sample; the term is zero. | Nothing. |
| `partners_reference` | compose | The LD scores take every reference variant of the annotation as a partner, an unsupported setting; `summit fit` refuses them. | Compose again with the default settings. |
| `missing_genotypes` | curve | More than 5% of the genotype calls are missing; they are imputed with the SNP's mean. | Filter SNPs on missingness before the release. |
| `sample_factors_not_made` | curve | No sample statistic could be made (SNPs on one chromosome). | Make the release on SNPs of two or more chromosomes. |
| `relative_pair_summaries_omitted` | curve | Fewer than 20 related pairs were listed, so the curve records no summary over them (their mean relatedness, sum of squared relatedness or profile by distance). The pairs still keep each family within one half of the cell matrix, and the background term is unaffected. | Nothing. |

## Sources without a panel

When a source has no unadmixed panel of at least about 100 people, `derive` estimates its frequencies from an admixed
cohort that carries it, by supervised admixture with the other sources' frequencies fixed.

```bash
summit ldscore admixed --step derive --geno cohort --ref ref/afr_eur_clean --name NAT --panel ref/nat_small \
  --covar gwas_covariates.txt --ld panel --threads 16 --out ref/afr_eur_nat
summit ldscore admixed --step clean --ref ref/afr_eur_nat --panel ref/nat_small --names NAT \
  --out ref/afr_eur_nat_clean
```

Supervised admixture alone does not identify the frequencies, and members of the small panel (`--panel`) fix them.
With `--ld panel` the source's window LD is the small panel's, on the derived source's variances. Include every source
of the cohort. A missing source makes the background term take up its admixture LD, in total but along the wrong
frequency differences. A proxy panel from a related population attenuates the admixture LD by r⁴, with r the
correlation of the true and proxy frequency differences. We therefore do not recommend proxies. `derive` reads the
cohort's genotypes and runs at the data holder, and its output contains the cohort's allele frequencies of the derived
source. While it runs, `derive` keeps a provisional reference and the cohort's curve on it in a folder
`OUT_provisional` next to `--out`, and it removes this folder at the end.

## Cross-population LD

The genetic correlation of a trait between the admixed GWAS and a GWAS of other people from an unadmixed population,
for example a European cohort, needs cross LD scores. `compose --cross-source EUR` also writes
`ld/height.cross_EUR.gw.ldscore.gz`, the products of the two samples' correlations within the band, for the SNPs
polymorphic in the EUR panel of the reference. The two samples are disjoint and have no
same-person or background term. With it compose writes `ld/height.cross_EUR.annot.gz` and `ld/height.cross_EUR.snps`,
the annotation and the IDs of these SNPs. Each sample's correlations are signed and weighted by that sample's V.
`summit fit` with `--ldscores-h2-1` and `--ldscores-h2-2` fits the genetic covariance with the cross LD scores and each
trait's heritability with its own sample's LD scores. The three files must list the same SNPs in the same order. The
overlap covariance is fixed at zero.

```bash
summit ldscore admixed --step compose --ref ref/afr_eur_clean --release release --sumstats gwas/height.tsv \
  --annot release/cohort.maf2.annot.gz --cross-source EUR --out ld/height
summit ldscore admixed --step compose --ref ref/afr_eur_clean --release release --sumstats gwas/height.tsv \
  --annot ld/height.cross_EUR.annot.gz --out ld/height_own
plink2 --bfile ref/eur --extract ld/height.cross_EUR.snps --make-bed --out ld/eur_panel
summit ldscore --geno ld/eur_panel --annot ld/height.cross_EUR.annot.gz --covar ref/eur_pcs.txt --nvecs 200 \
  --threads 8 --out ld/eur_own
summit fit --sumstats gwas/height.tsv eur_gwas/height.tsv --ldscores ld/height.cross_EUR \
  --ldscores-h2-1 ld/height_own --ldscores-h2-2 ld/eur_own --annot ld/height.cross_EUR.annot.gz \
  --overlap-covariance-rg 0 --out results/rg_cross
```

The second compose gives the admixed GWAS's own LD scores on the SNPs of the cross file. The best European LD scores
(`ld/eur_own`) are the in-sample LD scores of the European GWAS, computed by its cohort with `summit ldscore` on its
genotypes, its covariates and the same annotation. Without them, compute them from a European panel as above. Keep the
panel of `--cross-source` to the same SNPs and give its principal components with `--covar` (`ref/eur_pcs.txt`, with
FID, IID and the PCs). The covariates make `summit ldscore` write the V column that the fit needs. `--nvecs` sets the
number of random vectors of the LD-score estimator ([LD scores](LD-scores.md#genome-wide-ld-scores)). The two GWAS are
aligned on their alleles, and A/T and C/G SNPs are left out, as `summit fit` does by default for GWAS of different
cohorts.

## Regional LD matrices and fine-mapping

```bash
summit ldmatrix admixed --ref ref/afr_eur_clean --params ld/cohort.admixed_ld.json --curve release/cohort \
  --region 4:1000000-4000000 --sumstats gwas/height.tsv --error-variance --out fm/region1
Rscript example/finemap_two_stage.R fm/region1
```

`summit ldmatrix admixed` writes the correlation matrix of the adjusted genotypes of the GWAS sample over a region
(`fm/region1.ld`, `.ld.npz`, exactly symmetric) and the SNPs with the counted allele of each (`fm/region1.snps.tsv`).
Use the same mode (`--curve` with the release's curve, or `--admixture-generations`) as compose.

- With `--sumstats` it keeps the region's SNPs in the summary statistics and writes their z-scores on the matrix's
  counted allele (`fm/region1.z.tsv`; flipped where the GWAS counts the other allele). It leaves out A/T and C/G SNPs
  unless `--keep-ambiguous` is given, because their strand cannot be resolved.
- The admixture term is computed for every pair. If the kernel over the region's positions is not positive
  semi-definite, it is projected onto that cone.
- The panel term carries sampling noise at every pair. By default (`--taper auto`) it is therefore tapered exponentially
  with distance, at a scale chosen from the panels alone by an unbiased estimate of its squared error.

**Two-stage fine-mapping.** Write z for the region's z-scores, R for the composed LD matrix and b for the SNPs' effects
on the z scale. The error of a composed matrix has the shape of the matrix itself. Under the RSS-λ model of SuSiE this
error is independent noise, and the fitted noise variance comes out close to zero. Fine-mapping with a composed matrix
therefore uses two SuSiE fits of z = R b + e with e ~ N(0, s² (R + λI)) and λ = 10⁻⁴.

1. the first with s² = 1;
2. the second with s² = 1 + mean_j Σ_{c≠j} W_jc E(b_c²), from the first fit's posterior second moments E(b_c²) and W,
   the predicted variance of the error of each entry of the matrix.

`--error-variance` writes W (`fm/region1.ld_var`, `.ld_var.npz`) for a GWAS of `--n` people (by default the median N
of `--sumstats`). It has three parts, the panels' sampling with Hardy-Weinberg moments, the taper's squared bias, and
the sampling variance of the correlation in the GWAS sample itself. W depends on the panels and the composition alone.
`example/finemap_two_stage.R` (susieR) runs both fits. Its first fit writes `fm/region1.posterior1.tsv`, with the
columns SNP and EB2, each SNP's E(b²). `summit ldmatrix admixed --step variance` gives s² from this file, or from the
same columns of any first fit, in `fm/region1_s2.s2.json`.

```bash
summit ldmatrix admixed --step variance --matrix fm/region1 --posterior fm/region1.posterior1.tsv --out fm/region1_s2
```

At strongly differentiated loci with very strong signals, and at loci that define how the sample was selected,
composed matrices carry error beyond this prediction.

## Correlation of effects across local ancestries

In an admixed person, alleles on segments of each ancestry can have different causal effects. Hou et al. (2023,
*Nature Genetics*, [doi:10.1038/s41588-023-01338-6](https://doi.org/10.1038/s41588-023-01338-6)) called the
correlation of these per-allele effects r_admix. SUMMIT-MIX estimates it from the summary statistics of a
local-ancestry-aware GWAS such as Tractor, which regresses the phenotype at each SNP on the covariates, the
local-ancestry dosage and the allele counts on each ancestry's segments. With the local-ancestry dosage in the model,
the variable of each track is the allele's deviation within that track. This variable carries no admixture LD and is
uncorrelated with the other track's alleles. The track LD scores are therefore short-range and the two tracks' noise
covariance is zero.

```bash
summit sumstats ancestry --geno phased/chr{chr} --lanc lanc/chr{chr}.lanc --pheno pheno.tsv \
  --covar gwas_covariates.txt --sources AFR,EUR --threads 16 --out tractor/gwas
summit sumstats ancestry --step import --tractor tractor/gwas.height.tractor.tsv --sources AFR,EUR \
  --out tracks/height
summit ldscore admixed --step compose --ref ref/afr_eur_clean --sumstats tracks/height.AFR.sumstats \
  --annot maf5.tsv.gz --curve release/cohort --mean-ancestry 0.59,0.41 --ancestry-sd 0.29 --tracks \
  --cross-source EUR --out ld/tracks
summit fit ancestry --tracks ld/tracks --sumstats tracks/height tracks/bmi tracks/ldl --annot maf5.tsv.gz \
  --out results/pooled
```

`summit sumstats ancestry` reads phased PLINK 2 genotypes (`--geno`, with `{chr}` for the chromosome number) and
admix-kit `.lanc` local-ancestry calls aligned to their variants and samples, with codes 0 and 1
([Local ancestry](Local-ancestry.md#inputs)). It runs where the cohort's data are and writes summary statistics only,
one Tractor-format table per trait (`tractor/gwas.height.tractor.tsv`). The `import` step converts such a table, or the
output of Tractor itself, to one summary-statistics file per track (`tracks/height.AFR.sumstats` and
`tracks/height.EUR.sumstats`). `maf5.tsv.gz` is an annotation of five MAF classes (SNP and one 0/1 column per class),
cut at 0.01, 0.02, 0.05, 0.1, 0.2 and 0.5 from the cohort's allele frequencies. `--mean-ancestry` and `--ancestry-sd`
give the cohort's mean ancestry and the standard deviation of its global ancestry.

**Standard errors.** The estimate needs sandwich standard errors that take each person's residual variance from the
model with the covariates only. For person i this is σ_i² = e0_i²/(1 − h_ii), with e0_i the residual of the trait on
the covariates and h_ii the person's hat value under the covariates. Least-squares standard errors assume equal
residual variance for everyone. The track variable's variance follows each person's local ancestry, however, and the
residual variance of many traits changes with ancestry. Least-squares own-track moments therefore hold same-person terms
that the LD scores do not model. The usual HC1 sandwich takes σ_i² from the residuals of the full model. The fit
shrinks these residuals at alleles carried by few people on one ancestry's segments, and HC1 estimates are biased low
there.

Tractor writes only least-squares standard errors. `summit sumstats ancestry` fits Tractor's model on each trait's
complete cases. It writes Tractor's columns and, beside the least-squares ones, the covariates-only sandwich standard
errors `se_hcn_anc0`, `se_hcn_anc1`, ... (`--hc1` adds HC1 for comparison). With another GWAS tool, compute these
standard errors alongside the regression. Their middle matrix is the sum over people of x_ia x_ib σ_i², for the
regressors a and b of person i after the covariates are projected out. The `import` step reads them as
`se_hcn_anc0`, ..., stops without a sandwich column, and records a flag when only full-model sandwich columns (HC0 to
HC3) are present. Leave out rare binary traits, whose sandwich z-scores are heavy-tailed.

**Track LD scores and the fit.** `compose --tracks` writes each track's own LD scores (`ld/tracks.track_AFR`,
`.track_EUR`), their cross scores (`.track_AFR_EUR`) and, with `--cross-source EUR`, each track against a GWAS of
other people from that population. They are on the per-allele scale, with effect variance proportional to one over the
cohort's genotype variance. `summit fit ancestry` fits each pair of tracks with SUMMIT's cross-population equations,
with the noise covariance fixed at zero. Write τ_A,c and τ_B,c for the per-allele effect variances of the tracks of
sources A and B in class c, τ_AB,c for their covariance and n_c for the number of partner SNPs in class c. The classes
are combined as r = Σ_c τ_AB,c n_c / √(Σ_c τ_A,c n_c · Σ_c τ_B,c n_c). `summit fit ancestry` reads the files that the `import` step and `compose --tracks`
list in their json files from the folder of each json. It can therefore run from any folder and after those folders
have moved.

- Partition by five MAF classes (edges 0.01, 0.02, 0.05, 0.1, 0.2, 0.5). The classes take up the dependence of the
  effect variance on frequency.
- One trait is noisy at biobank sizes. With several traits' prefixes, `summit fit ancestry` pools them as the ratio of
  their summed moments (over traits and classes, τ_AB,c n_c over the root of the two tracks' sums) on shared jackknife
  blocks. This weighs traits by their track heritability, as a pooled likelihood does.
- Each MAF class can also be split at the median LD score of its SNPs (classes named `maf1_ld1`, `maf1_ld2`, ...). With
  `--merge-ld-halves` a class keeps its split only when all four of its own-track moments pooled over the traits have a
  jackknife z of at least 2 (`--merge-z`), and the traits are fitted again on the merged classes.
- `--external` (one trait at a time) adds each track's correlation with a GWAS of other people from the cross-source
  population.

**Flags of the track steps.** The track steps record their flags in their own json files, and compose records the first two.

| Flag | Step | Meaning | What to do |
|---|---|---|---|
| `kappa0_from_ancestry_sd` | compose | Track summary statistics with `--ancestry-sd`: κ_res(0) = 2 m (1 − m) − 4 SD². | Nothing. |
| `track_scores_without_relatives` | compose | `--tracks` in curve mode: the track LD scores leave out the background term. | Nothing; it is small in the own-track moments. |
| `cov_rank_without_covariates` | sumstats ancestry --step import | COV_RANK is 2 (K − 1), with K the number of sources, because the number of the GWAS's covariates was not given. | Pass that number with `--covariates`. |
| `se_rounded` | sumstats ancestry --step import | Standard errors with four decimals and no t statistics. | Give the t statistics or full-precision SEs. |
| `sandwich_from_full_model_residuals` | sumstats ancestry --step import | Sandwich SEs from the full model's residuals, which are biased low at alleles rare on a track. | Use `summit sumstats ancestry`, which writes the covariates-only sandwich SEs. |
| `ols_standard_errors` | sumstats ancestry --step import, fit ancestry | OLS SEs, accepted with `--allow-ols`; the own-track moments are biased. | Use sandwich SEs. |
| `local_ancestry_shares_do_not_sum_to_one` | sumstats ancestry --step import | The local-ancestry shares of a SNP deviate from 1 by more than 0.02. | Check the local-ancestry calls. |
| `se_type_unknown` | fit ancestry | Track summary statistics without an SE_TYPE column; sandwich SEs are assumed. | Make them with `summit sumstats ancestry --step import`. |

Local-ancestry errors put alleles on the wrong track and push r up. Read r next to the caller's accuracy.

## Compute and logs

In two UK Biobank samples (3,800 to 6,100 people, 405,807 array SNPs, two sources), the steps took these times.

| Step | Time | Peak memory |
|---|---|---|
| `panel` step (17,000 panel members) | about 18 minutes on 16 cores | a few GB; the reference is about 4 GB on disk |
| `clean` step | about 15 minutes on 4 cores | 2.7 GB |
| `curve`, the main part of `release` | 9 to 16 minutes on 8 cores | 2.9 to 3.4 GB |
| `bins`, the rest of `release` (3,781 people) | about 2 minutes on 8 cores | 1.1 GB |
| `compose`, curve mode | about 6 minutes on one core, half of it writing one file per GWAS sample size | 3.3 GB |

The curve's main pass is linear in people and SNPs. The background term is linear in people and quadratic in the least
differentiated SNPs of each chromosome, and at biobank scale it is the largest cost. Plan for hours and tens of GB at
10⁵ people at HapMap3 density. The bins are linear in people and in the SNP pairs within 1 Mb. Compose is linear in the
number of SNP pairs in the band, single-threaded, and does not read genotypes.

Each step writes its log next to its output. The `panel`, `clean`, `derive` and `release` steps write
`reference.log`, `clean-panels.log`, `derive.log` and `release.log` inside their output folder, the other steps write
`OUT.<step>.log` (for example `ld/cohort.compose.log`), and `summit fit` writes `OUT.log`. Every command also writes a
run record, `OUT.run.json`, or `run.json` inside an output folder. A step stops when its `--out` already holds files,
unless `--overwrite` is given.
