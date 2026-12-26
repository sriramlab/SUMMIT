# Longitudinal traits

The keyword `longitudinal` analyses repeated readings of a trait, such as the
weights that a clinic recorded over the years. People can have any number of
readings at any times. The analysis estimates the genetic variance of a person's
level, the genetic variance of the change over time within people, and the genetic
correlation between the two. The status is experimental. The method has been checked
in simulations, and its results should be compared with a second cohort.

| Command | Makes |
|---|---|
| `summit sumstats longitudinal` | three phenotypes per person and trait, and their GWAS, in one pass over the genotypes |
| `summit fit longitudinal` | the genetic covariance matrix of level, change and start in the units of the trait, and quantities computed from it |

## Example

```bash
summit sumstats longitudinal --geno data/chr1-22 --readings readings.tsv \
  --time age --source clinic --covar covar.tsv --out gwas/body
summit fit longitudinal --sumstats gwas/body.sumstats --ldscores ld/ref --out fits/body
```

`readings.tsv` has one row per reading, `FID IID` (or `IID`), the time, and one
column per trait. The rows can be in any order, and a trait that was not measured at
a reading is `NA`.

```text
FID IID age clinic weight sbp
S1 S1 51.2 hospital 81.4 NA
S1 S1 53.9 home 83.0 141
S2 S2 60.1 hospital 64.2 127
```

`--source` names a column that says where each reading comes from. Each source gets
its own mean and its own noise. `covar.tsv` has one row per person, as for any GWAS.
A covariate that changes between readings, such as hours of fasting, is a column of
`readings.tsv` named with `--reading-covariates`. LD scores are those of any other
trait ([LD scores](LD-scores.md)). `--annot` gives the SNP classes of partitioned LD
scores.

## The three phenotypes

A person's trait at time t is modelled as a level, a change per unit of time counted
from the person's first reading, fluctuations that fade over time, and the noise of
a reading. The level and the change both have a genetic part and a part that genotypes
do not explain. `TRAIT_level` is the level at the first reading, `TRAIT_change` is the
change per unit of `--time` within a person, and `TRAIT_start` is the difference between
people who were first read at different times. Without cohort effects and selective
participation, `change` and `start` would have the same genetic effects.

SUMMIT first estimates the variances and correlations of the readings by maximum
likelihood, without genotypes. It then weights each person's readings accordingly. A
person with many precise readings over a long time counts more for the change than a
person with two readings, and people read once still inform the level. The phenotypes
are scaled so that their GWAS effects are effects on the level, on the change and on
the start, in the units of the trait. [Methods](Methods.md#repeated-readings) gives the
formulas.

`PREFIX.phenotypes.pheno.tsv` holds the phenotypes, one row per person, and should be
kept with the data of the participants. `PREFIX.sumstats/` and
`PREFIX.phenotypes.longitudinal.json` hold aggregates only.

## Results

`fits/body.results.tsv` has one row per trait and quantity, with a jackknife standard
error, a P value and a 95% interval.

| Quantity | Meaning |
|---|---|
| `genetic_variance_level` | variance of the genetic values of the level |
| `genetic_variance_change` | variance of the genetic values of the change per unit of time |
| `genetic_covariance_level_change`, `rg_level_change` | their covariance and correlation |
| `genetic_sd_change` | square root of the genetic variance of the change |
| `h2_level` | genetic variance of the level divided by the variance of the trait between people at one time, without the noise of a reading |
| `h2_change` | genetic variance of the change divided by the variance between people of the change over the mean follow-up, without the noise of a reading. It is larger for a longer follow-up |
| `proportional_change` | change that comes with one unit of genetic level |
| `genetic_variance_change_beyond_level` | genetic variance of the change that the genetic level does not predict |
| `genetic_variance_start`, `rg_change_start` | the same for differences between people first read at different times |
| `genetic_variance_change_minus_start` | genetic variance of the difference between the two; zero when change within people and differences between starting times have the same genetics |

`fits/body.model.npz` holds the matrix with its jackknife replicates, and
[`summit report`](Reports.md#functions-of-parameters) computes other functions of it.
The level is that of the first reading, and its correlation with the change depends on
this choice. The genetic level h units of time later is the level plus h times the
change, so the correlation of the change with the level five years after the first reading
is

```bash
summit report fits/body.model.npz --function \
  "rg5=(G['weight_level','weight_change'] + 5*G['weight_change','weight_change']) / sqrt((G['weight_level','weight_level'] + 10*G['weight_level','weight_change'] + 25*G['weight_change','weight_change']) * G['weight_change','weight_change'])"
```

The standard errors of `h2_level` and `h2_change` treat the variance between people as
known. `summit report PREFIX.phenotypes.longitudinal.json` prints that variance and the
mean follow-up. Fluctuations that fade over time make up less of the change over a longer
follow-up, so `h2_change` should be compared only between analyses with a similar follow-up.

`genetic_variance_change_beyond_level` depends the least on the schedule of the readings and on the
scale of the trait, so it is the main evidence that a trait has a genetics of change.
`rg_level_change` is blank when a genetic variance estimate is negative. The genetic
variance of the change can be small, and a test of it needs many people with
several readings.

With several traits, `summit fit longitudinal --matrix` also estimates the genetic
covariances between the levels and changes of different traits.

## What the analysis assumes

- The time and number of a person's readings may depend on readings already
  recorded, as when a person leaves the study after a high reading or is seen again
  sooner because of it. In simulations in which people left after a high reading and
  the change had no genetic part (genetic variance of the level 0.4), a GWAS of each
  person's least-squares slope gave a genetic covariance between level and change of
  0.022, and this analysis gave 0.0001 (standard error 0.0002).
- A person's first reading should not be recorded because the trait was already high,
  as when a clinic starts to weigh patients who gain weight. In simulations of such
  selection, the genetic variance of the level was less than half of its true value, and
  the level and the change had a genetic covariance when the change had no genetic part.
  `genetic_variance_change_beyond_level` was zero in that case. When the change did have
  a genetic part, it was right or up to 40% too small, depending on how people were
  selected.
- The people are of one ancestry group, and they are unrelated or the analysis has `--pairs`. Relatives often have similar
  schedules of readings, which inflates the variance of the change and, more strongly, of the start. With
  `summit sumstats longitudinal --pairs FILE` or `--pairs auto` the fit leaves related pairs out
  ([Related individuals](Related-individuals.md)).
  The amount of data per person should not depend on ancestry.
- Readings after the start of a treatment that changes the trait should be left out of
  the table. They measure the treatment as well as the person.
- The change is linear in time for each person around the average curve. On a scale
  on which people change in proportion to their level, `change` contains the genetics of
  the level, and `genetic_variance_change_beyond_level` is the part that does not follow
  from it. A logarithm often removes this dependence.
- Genetic effects are the same in every source of readings.
- A few people with extreme changes can dominate the statistics of `change`. Check
  implausible readings before the analysis. `summit report
  PREFIX.phenotypes.longitudinal.json` prints the estimates from the readings, and
  the file itself also holds the kurtosis of each phenotype.

## Many variants or traits

`--part K/N` splits a GWAS over the variants. The phenotypes are made once beforehand,
and each part reads them.

```bash
summit longitudinal phenotypes --geno data/chr1-22 --readings readings.tsv \
  --time age --source clinic --covar covar.tsv --out gwas/body.phenotypes
summit sumstats longitudinal --geno data/chr1-22 \
  --pheno gwas/body.phenotypes.pheno.tsv --covar covar.tsv --out gwas/body \
  --part $SLURM_ARRAY_TASK_ID/50
summit sumstats longitudinal --merge --out gwas/body
```

The GWAS must use the `--covar`, `--covariates` and `--keep` of the phenotypes, and stops
when its people or covariates differ.

A trait with a million readings takes ten to twenty seconds on one CPU before the GWAS,
and the time grows in proportion to the readings.

## The covariance in versions 1.2.0 and 1.2.1

For traits in which a few people have extreme readings, these versions could stop before the
covariance of the readings had settled. The log then says `the covariance of the readings had not
converged; its estimates are approximate`. The estimates of such a trait, and the phenotypes made
from them, can be wrong. Make the phenotypes and the GWAS of that trait again with version 1.3.0 or
later. In simulations with extreme readings, the estimates that came without this message were within 1% of
those of version 1.3.0.
