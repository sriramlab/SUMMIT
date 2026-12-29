# Event times

The keyword `survival` analyzes the time until an event, such as the age at the first diagnosis of a
disease. Follow-up may end before the event (censoring), and people may enter the study at different
ages (late entry). `summit sumstats survival` tests every variant with the score test of the Cox
model and writes the statistics that `summit fit` reads. `summit fit survival` reports the
heritability of each event time on scales with a stated meaning, and estimates from the event times
which of them applies. The status is experimental. The method has been evaluated in simulations only, and
its results should be compared with a second cohort.

These commands are not yet part of a numbered version and need an
[installation from source](Installation.md#install-from-source).

| Command | Output |
|---|---|
| `summit sumstats survival` | the Cox score test of each event-time trait, and the summary statistics of the traits from which heritability and genetic correlation are estimated, in one pass over the genotypes |
| `summit fit survival` | the heritability of each event time on the liability scale, under proportional hazards, and at the model fitted from the data, with tests of the two models |

## Example

```bash
summit sumstats survival --geno data/chr1-22 --pheno events.tsv \
  --covar covar.tsv --out gwas/events
summit fit survival --sumstats gwas/events.sumstats --ldscores ld/ref --out fits/events
```

`events.tsv` has one row per person. An event-time trait has a column `NAME` that is 1 for a person
with the event and 0 for a person without it, a column `NAME_time` with the time of the event or the
end of follow-up, and optionally a column `NAME_entry` with the time from which the person was
followed.

```text
FID IID cad cad_time cad_entry t2d t2d_time t2d_entry
S1 S1 1 63.2 51.0 0 66.4 51.0
S2 S2 0 71.5 58.3 0 71.5 58.3
S3 S3 1 49.0 55.1 NA NA NA
```

Every column `NAME` that has a column `NAME_time` is an event-time trait. Other columns are analyzed
as quantitative traits in the same pass, and with `summit sumstats binary survival` the 0/1 columns
without a time are analyzed as binary traits. A person with a missing status, time or entry is left
out of that trait.

The times of a trait share one axis. Age is the recommended axis. `NAME_time` is then the age at the
event or at the end of follow-up, and `NAME_entry` is the age at enrollment. Without `NAME_entry`,
everyone is followed from time zero, as when the time is counted from enrollment. Age at enrollment
then belongs among the covariates.

Person S3 had the event before entry (`cad_time` at or before `cad_entry`). Such a person is not at
risk during follow-up and has no part in the test. The person stays in the analysis, because the
heritability depends on how common the event is at each entry time, and the earlier events determine
that. Give an earlier event with an unknown date the entry time.

| Option | Meaning |
|---|---|
| `--strata NAME` | covariates whose levels each have their own baseline hazard, such as sex. The default is one baseline. A level without events takes no part in the test |
| `--risk-groups K` | the null model has its own baseline hazard for each of K groups of people with a similar fitted effect of their covariates. The default is 10, or fewer when a trait has few events, and 1 gives one baseline |
| `--ties efron` or `breslow` | how tied event times enter the null model. The default is `efron`, as in R's `coxph` |

The LD scores are the same as for any other trait ([LD scores](LD-scores.md)). `--part K/N` splits
the pass over the variants, and `summit sumstats --merge` joins the parts
([Summary statistics](Summary-statistics.md)). The null models are fitted again in every part, in
about 15 seconds per trait for 300,000 people.

## The test of a variant

For each event-time trait, SUMMIT fits a Cox model with the covariates and without genotypes. The
residual of a person is 1 for an event and 0 otherwise, less the cumulative hazard that the model
assigns to the person over the follow-up. The score of a variant is the sum of the allele counts times
these residuals. Its variance comes from the same model, and the ratio is a normal statistic under
the null hypothesis. For a variant with few carriers the normal law is inaccurate in the tails, and
the variance from the model is itself uncertain because it depends on the follow-up of the carriers.
A statistic with a normal P value below 0.05 therefore receives a P value from a saddlepoint
approximation to the law of its score, computed from the residuals of the trait. The variance of
that law assigns to each person the variance of the residual among people with the same covariates,
in place of the person's own cumulative hazard, and it is reduced by the share of the variance of
the allele count that the covariates explain.

With `--text`, `summit sumstats` also writes one table per trait. In the table of an event-time
trait, `Z` is the normal statistic of the score test, `P` is its P value as described above, `BETA`
is the one-step estimate of the log hazard ratio per allele (the score divided by its variance), and
`SE` is its standard error. For a variant with few carriers, `P` can differ from the normal P value
of `Z`.

A variant whose few carriers include few people with the event has a statistic that takes few
distinct values. In that case the saddlepoint P value lies between the probability of a more
extreme statistic and the probability of a statistic at least as extreme. In simulations without
genetic effects, with 3,000 and 30,000 people and 18 to 8,800 events per trait, the number of tests
below 0.0001 was between 0.3 and 1.4 times the expected number in every combination of event count
and minor-allele count from 50 upward. The test was conservative for traits with fewer than about
100 events at common variants, where as few as a third of the expected number of tests fell below
0.0001. Variants with a minor-allele count below 50 were too few in these simulations to be
evaluated. In simulations of two groups of people that differed threefold in hazard and in the
frequencies of the alleles, with the group as a covariate, the number of tests below 0.001 was
between 0.7 and 1.2 times the expected number, whichever group carried an allele more often.

## Model

The linear model of an event-time trait is fitted to the residual of its null model. `summit fit`
reads those statistics, and heritability, genetic correlation and every other analysis of
`summit fit` therefore apply to an event time as to a quantitative trait. Genetic correlations
between event times, and between an event time and another trait, need no conversion.

The heritability of the residual has no meaning of its own, because it grows with the number of
events. `summit fit survival` converts it. SUMMIT assumes that the hazard of a person is a baseline
hazard times `exp(c + g + f)`, where c is the effect of the covariates, g is the genetic value of
the SNPs, and f is the sum of every other lasting difference in risk between people and is normally
distributed. Under this model the logarithm of the cumulative baseline hazard at the event time is
`-(c + g + f)` plus a term for chance in the timing, which has variance π²/6. Two shares of the
variance of this quantity among people with the same covariates describe a trait.

- The **risk share** is the part from lasting differences in risk between people, genetic or other,
  `(var(g) + var(f)) / (var(g) + var(f) + π²/6)`.
- The **heritability** is the part that the SNPs explain, `var(g) / (var(g) + var(f) + π²/6)`.

Two familiar models are the ends of this family. When people differ in risk only through the SNPs,
the heritability equals the risk share, hazards are proportional, and the heritability is
`var(g) / (var(g) + π²/6)` with var(g) the variance of the log hazard ratio. When the risk share is
1, chance has no part in the timing, and the model is the liability-threshold model, in which a
person has the event at the age at which the threshold falls below the person's liability. The
heritability is then the liability-scale heritability. The conversion from the heritability of the
residual depends on the risk share, and the same statistics therefore correspond to different
heritabilities under the two models.

The event times distinguish the models. Under proportional hazards the hazard ratio of a variant is
the same at every age, although the people who are still free of a common event at a late age have
lower genetic risk on average. Under the liability model the hazard ratio falls with age. SUMMIT
divides the events of each trait into thirds by their time, analyzes each third as its own trait,
and finds the risk share at which the three thirds have the same heritability.

## Output

`fits/events.results.tsv` has one row per trait and quantity, with a jackknife standard error and a
95% confidence interval.

| Quantity | Meaning |
|---|---|
| `h2_residual` | heritability of the residual of the null model. It is the input of the other rows |
| `h2_liability` | heritability if the risk share is 1, which is the liability-scale heritability. Censoring, late entry and covariates are accounted for |
| `h2_hazards` | heritability if hazards are proportional and people differ in risk only through the SNPs |
| `log_hazard_variance` | variance of the log hazard ratio that the SNPs explain under the same model. `h2_hazards` is this variance divided by itself plus π²/6 |
| `risk_share` | the risk share fitted from the thirds of the event times, with a 95% interval from the profile of the fit |
| `h2_fitted` | heritability at the fitted risk share. Its standard error includes the fit of the risk share |
| `test_hazards` | chi-square statistic and P value of proportional hazards without other differences in risk, against the fitted risk share |
| `test_liability` | the same for the liability-threshold model |
| `test_fit` | chi-square statistic and P value of whether the thirds agree at the fitted risk share |
| `rg_early_middle`, `rg_early_late`, `rg_middle_late` | genetic correlations between the thirds, with a P value against 1 |

The rows with the suffixes `_early`, `_middle` and `_late` hold `h2_residual`, `h2_liability`,
`h2_hazards` and `log_hazard_variance` for each third. `fits/events.survival.json` holds the same
results with the counts of events, and `summit report` prints both outputs. The pair fits are kept
in `fits/events.pairs`.

### Earlier events

For a trait with entry times, the output also compares two shares of people with the event before
entry. The recorded share is the one in the table. The implied share is what the hazards of the null
model during follow-up imply when they are carried back from the earliest entry time to the entry of
each person. The implied share leaves out events before the earliest entry time, so the recorded
share is the larger of the two when earlier events are complete. `summit fit survival` and
`summit report` print both, and a note marks a trait whose recorded share is below 0.9 times the
implied share. In simulations of the liability model, the note appeared with half of the earlier
events missing and not with a fifth missing, so a trait without the note may still lack earlier
events. A rate of diagnosis that rose over the years produces the same pattern without any missing
event, and the figures are then unaffected.

## Interpretation

`h2_fitted` is the figure to report when the interval of the risk share is narrow. When the interval
covers most of the range from 0 to 1, the thirds do not distinguish the models, and `h2_liability`
and `h2_hazards` are the figures at the two ends of the family. The SNPs cannot explain more than
all lasting differences in risk do. The reported risk share is therefore never below the
heritability that it implies for the whole trait, and when the thirds favor a smaller value, the
risk share and `h2_fitted` both equal `h2_hazards`. A small P value of `test_fit` means that no risk
share makes the thirds agree, as when the genetic effects on early and late events differ. The
genetic correlations between the thirds are the direct measure of such a difference.

`test_hazards` and `test_liability` use the chi-square distribution with one degree of freedom. The
two models are at the boundary of the family, where this reference distribution leads to P values
that are up to twice too large. `test_fit` uses one degree of freedom when the fitted point is
inside the allowed range. It uses two when the fitted point is on an edge of the range, which is
either proportional hazards with no other difference in risk or a risk share of 1. It uses three
when the thirds show no positive heritability, where every risk share gives the same fit, and when
the fitted heritability is 1. The note of the row states the number used.

In simulations of 300,000 people with 29,000 to 54,000 events and covariates of moderate to very
strong effect, each model was recovered on its own scale. Under the liability model with a
heritability of 0.30 the estimates of `h2_liability` were 0.299 and 0.301, and the test rejected
proportional hazards. Under proportional hazards with a log hazard variance of 0.40, for which the
heritability is 0.196, the estimates of `h2_hazards` were 0.196 and 0.195, the test rejected the
liability model, and `h2_liability` was 0.198 and 0.228. With an added normal difference in risk of
variance 1.0, for which the risk share is 0.46 and the heritability 0.131, the fitted risk share was
0.43 (0.33 to 0.55) and `h2_fitted` was 0.130, and both tests rejected.

## Assumptions

- The other lasting differences in risk between people are normally distributed. In simulations in
  which the hazard carried a gamma-distributed factor with variance 0.5 and 1.0, `h2_fitted` was 5%
  and 18% above the share of the variance of the log time scale that the SNPs explain.
- Genetic effects on the log hazard are the same at every age, apart from what the risk share
  explains. Effects that differ between early and late events appear as genetic correlations below
  1 between the thirds and as a small P value of `test_fit`.
- The null model describes how the hazard depends on the covariates at every time. The risk groups
  serve this purpose. With `--risk-groups 1` and covariates of very strong effect, `h2_liability`
  was 6% too large in simulations of the liability model. With the default it was within 1% of the
  true value.
- Events before entry are recorded as completely as events during follow-up. The conversions need
  the share of people who are free of the event at each age, and the earlier events supply the part
  of it before entry. When some of them are missing, the event appears rarer than it is and the
  figures other than `h2_residual` are too small. In simulations of the liability model with a
  heritability of 0.30, `h2_liability` was 0.245 with a fifth of the earlier events missing and
  0.178 with half of them missing for an event that 18% of people had by the end of follow-up, and
  0.252 with half missing for an event that 2.5% had. Missing earlier events also raise the fitted
  risk share. In a simulation of proportional hazards with a risk share of 0.20 and half of the
  earlier events missing, the fitted risk share was 0.54 (0.42 to 0.67), and both models were
  rejected. [Earlier events](#earlier-events) describes the diagnostic that SUMMIT reports.
- Death and other reasons for the end of follow-up are treated as censoring that does not depend on
  the risk of the event given the covariates.
- In the saddlepoint P value, the variance of a person's residual depends on the covariates and the
  baseline group of the person alone. A person who is followed over more years has a more variable
  residual, and this P value follows such differences only as far as the covariates describe them.
  A variant whose frequency differs with the ages of follow-up, beyond what the covariates explain,
  can receive a P value that is somewhat too small or too large. `Z`, `BETA` and `SE` use the
  cumulative hazard of each person and do not depend on this assumption.
- The scale figures of a trait with fewer than about 5,000 events are imprecise, and a trait with
  fewer than 90 events has no thirds. The people are of one ancestry group and unrelated.
  `--pairs` and `--loco` are not available yet for event-time traits.
