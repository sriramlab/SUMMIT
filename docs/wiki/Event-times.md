# Event times

The keyword `survival` analyzes the time until an event, such as the age at the first diagnosis of a disease.
Follow-up may end before the event (censoring), and people may enter the study at different ages (late entry).
`summit sumstats survival` tests every variant with the score test of the Cox model, and `summit fit survival`
estimates the heritability of the event times. The status is experimental. The method has been evaluated in
simulations only, and its results should be compared with a second cohort.

| Command | Output |
|---|---|
| `summit sumstats survival` | the Cox score test of each variant for each trait, and the summary statistics from which heritability and genetic correlation are estimated |
| `summit fit survival` | heritability under a liability-threshold model, under proportional hazards, and under a model between these two that is fitted to the event times, with a test of each of the first two models |

## Example

```bash
summit sumstats survival --geno data/chr1-22 --pheno events.tsv \
  --covar covar.tsv --out gwas/events
summit fit survival --sumstats gwas/events.sumstats --ldscores ld/ref --out fits/events
```

`events.tsv` has one row per person. Each trait has two or three columns.

| Column | Meaning |
|---|---|
| `NAME` | 1 for a person with the event, 0 for a person without it |
| `NAME_time` | time of the event, or the end of follow-up for a person without the event |
| `NAME_entry` | time from which the person is followed, such as the age at enrollment. Without this column, everyone is followed from time 0 |

```text
FID IID cad cad_time cad_entry t2d t2d_time t2d_entry
S1 S1 1 63.2 51.0 0 66.4 51.0
S2 S2 0 71.5 58.3 0 71.5 58.3
S3 S3 1 49.0 55.1 NA NA NA
```

We recommend age as the time axis. `NAME_time` is then the age at the event or at the end of follow-up, and
`NAME_entry` is the age at enrollment. If time is counted from enrollment instead, `NAME_entry` is 0 for
everyone, events before enrollment have negative times, and age at enrollment should be a covariate. The number
-9 means a missing value by default. The command stops if a column with other negative times contains -9. Add
`--missing-values NA` if -9 is a time.

Keep people who had the event before entry, such as S3, in the table. They have no part in the association test,
but the heritability estimates use the share of people who had the event before entry. An event at the entry
time counts as an earlier event. If the date of an earlier event is unknown, give the entry time as `NAME_time`.

People without the event need a value of `NAME_time` as well. A person with a missing value in any of the
columns is left out of that trait, and the log gives the number of such people.

Traits without a `NAME_time` column are analyzed as quantitative traits in the same pass. With
`summit sumstats binary survival`, those coded 0/1 are analyzed as binary traits. The LD scores are the same as
for any other trait ([LD scores](LD-scores.md)).

## Association test

SUMMIT fits a Cox model with the covariates and without genotypes for each trait. The residual of a person is
the status (1 or 0) minus the cumulative hazard that the model assigns to the person during follow-up. The score
of a variant is the sum of the allele counts multiplied by the residuals. The score divided by its standard
error is approximately normal under the null hypothesis. When the normal P value is below 0.05, SUMMIT uses a
saddlepoint approximation instead, which is more accurate for variants with few carriers
([Methods](Methods.md#event-times)).

`summit sumstats --text` writes one table per trait. For an event-time trait, `BETA` is a one-step estimate of
the log hazard ratio per copy of `A1`, `SE` is its standard error, `Z` is the statistic of the score test, and
`P` is the P value described above. `N` includes the people with an earlier event.

In simulations without genetic effects, with 18 to 8,800 events per trait and minor-allele counts of 12 or more,
the number of P values below 0.0001 was 0.3 to 1.5 times the expected number. For minor-allele counts of 5 to 8,
P values were too small when covariates had strong effects. With 1,000 events, the number of P values below
0.00001 was then about 15 times the expected number. `--min-mac` sets the smallest minor-allele count that is
tested (default 5).

## Heritability

`summit fit survival` assumes that the hazard of a person is

```text
baseline hazard at time t × exp(c + g + f)
```

where c is the effect of the covariates, g is the genetic value of the person, and f contains all other lasting
differences in risk between people. Both g and f are normally distributed. For a given hazard, the event time is
random. This randomness has variance π²/6 on the scale of the logarithm of the cumulative hazard. Two quantities
describe a trait among people with the same covariates.

- The heritability is `var(g) / (var(g) + var(f) + π²/6)`.
- The risk share is `(var(g) + var(f)) / (var(g) + var(f) + π²/6)`. It is the part of the variance that comes
  from lasting differences in risk, whether genetic or not.

The model includes two common models as special cases. If `var(f)` is 0, the risk share equals the heritability,
and this is the model of proportional hazards. If the risk share is 1, the covariates and the lasting
differences in risk determine the event time. This is the liability-threshold model, and the heritability is
then the liability-scale heritability.

The same summary statistics give a different heritability for each value of the risk share. SUMMIT therefore
estimates the risk share from the event times. When the risk share is high, people at high risk have the event
early, and the people who are free of the event at later ages are more similar in their risk. The average effect
of a variant on the log hazard is then smaller among them, as the figure shows. SUMMIT divides the events of
each trait into thirds by their time and estimates the heritability from each third. The fitted risk share is
the one for which the three estimates agree best.

![Average effect of a variant on the log hazard among people free of the event, by the percentage of people who have had the event, for risk shares of 0.2, 0.5 and 0.8.](assets/event-times-risk-share.png)

## Output

`fits/events.results.tsv` has one row per trait and quantity, with a 95% confidence interval and, where
applicable, a jackknife standard error and a P value.

| Quantity | Meaning |
|---|---|
| `h2_fitted` | heritability at the fitted risk share. Its interval includes the uncertainty of the risk share |
| `risk_share` | fitted risk share |
| `h2_liability` | heritability under the liability-threshold model, with censoring, late entry and covariates taken into account |
| `h2_hazards` | heritability under proportional hazards, that is, with `var(f)` = 0 |
| `log_hazard_variance` | `var(g)` under proportional hazards |
| `test_hazards` | test of proportional hazards against the fitted model |
| `test_liability` | test of the liability-threshold model against the fitted model |
| `test_fit` | test of whether the thirds agree at the fitted risk share |
| `rg_early_middle`, `rg_early_late`, `rg_middle_late` | genetic correlations between the thirds, with a P value for the difference from 1 |
| `h2_residual` | heritability of the residuals of the Cox model, from which the other estimates are computed. It depends on the number of events and should not be interpreted |

Rows with the suffixes `_early`, `_middle` and `_late` contain the estimates from each third.
`fits/events.survival.json` contains the main results and the numbers of events, and
[`summit report fits/events`](Reports.md) prints a summary. The files that begin with `fits/events.pairs`
contain the genetic correlations between the event-time traits.

The genetic correlation of an event-time trait with any other trait is estimated by `summit fit`, and it needs
no conversion. The heritability that this command prints for the event-time trait is `h2_residual`. For example,
if the table also has a quantitative trait `ldl`:

```bash
summit fit --sumstats gwas/events.sumstats:cad gwas/events.sumstats:ldl --ldscores ld/ref --out fits/cad.ldl
```

## Interpretation

**Which heritability to report.** We recommend `h2_fitted` with its interval and the risk share. The interval of
the risk share is often wide, because the thirds distinguish the models only when many people have the event. If
the row `risk_share` has the note that the thirds do not distinguish the risk shares, report `h2_liability` and
`h2_hazards` together with the interval of `h2_fitted`. `h2_liability` can be compared with heritabilities on
the liability scale from case–control studies. `h2_liability` and `h2_hazards` are similar when about 30% to 50%
of people have the event by the end of follow-up. `h2_hazards` is larger for rarer events, and `h2_liability` is
larger for more common ones.

**Tests of the models.** A small P value of `test_hazards` or `test_liability` is evidence against that model. A
small P value of `test_fit` shows that the thirds do not agree for any risk share, for example because the
genetic effects on early and late events differ. The genetic correlations between the thirds measure this
difference directly.

**Traits without a fitted risk share.** The risk share is not estimated when a third would have fewer than 30
events, because the trait has fewer than 90 events or many tied event times. It is also not estimated when the
trait or its thirds have no positive heritability estimate, or with fewer than 10 jackknife blocks. Estimates
for traits with fewer than about 5,000 events are imprecise.

**Earlier events.** The estimates are too small if events before entry are missing from the records. For traits
with entry times, `summit report gwas/events` prints the recorded share of people with an earlier event and the
share expected from the hazards during follow-up. A note appears when the recorded share is less than 0.9 times
the expected share and the difference is larger than two standard errors. A diagnosis rate that increased over
the years can also cause this note when no events are missing.

## Simulations

We simulated 300,000 people who entered at ages 40 to 70 and were followed for 10 to 15 years. The genetic
values were simulated directly, and the results therefore do not include the error of a GWAS. In the table, the
columns "Risk share" and "Heritability" contain the true values, and the other columns contain the average
estimates over eight replicates.

| Model | Events | Risk share | `risk_share` | Heritability | `h2_fitted` | `h2_liability` | `h2_hazards` |
|---|---|---|---|---|---|---|---|
| Proportional hazards | 32,000 | 0.20 | 0.20 | 0.196 | 0.197 | 0.199 | 0.197 |
| Proportional hazards, strong covariates | 36,000 | 0.20 | 0.20 | 0.196 | 0.198 | 0.234 | 0.198 |
| Proportional hazards, rare event | 3,800 | 0.20 | 0.34 | 0.196 | 0.167 | 0.084 | 0.193 |
| Other differences in risk, `var(f)` = 1 | 35,000 | 0.46 | 0.45 | 0.131 | 0.132 | 0.141 | 0.130 |
| Other differences in risk, `var(f)` = 4 | 35,000 | 0.73 | 0.69 | 0.066 | 0.065 | 0.070 | 0.055 |
| Liability threshold | 29,000 | 1 | 0.94 | 0.300 | 0.302 | 0.302 | 0.297 |
| Liability threshold, strong covariates | 29,000 | 1 | 0.93 | 0.300 | 0.294 | 0.298 | 0.242 |
| Liability threshold, rare event | 4,200 | 1 | 0.91 | 0.300 | 0.314 | 0.303 | 0.455 |

## Assumptions

- **Distribution of risk.** The other lasting differences in risk are normally distributed. In simulations in
  which they were gamma-distributed on the scale of the hazard, with variance 0.5 or 1, `h2_fitted` was 6% or
  21% too large.
- **Constant genetic effects.** The effects of the variants on the log hazard of a person do not change with
  age.
- **Complete earlier events.** In simulations of the liability-threshold model with a heritability of 0.30,
  `h2_liability` was 0.25 when a fifth of the earlier events were missing and 0.18 when half were missing. The
  note on earlier events appeared only when half were missing. Missing earlier events also increase the fitted
  risk share.
- **Independent censoring.** Given the covariates, the end of follow-up does not depend on the risk of the
  event. Death is treated as censoring.
- **Sample.** The people are unrelated and of one ancestry group. `--pairs` and `--loco` are not available for
  event-time traits.
- **Follow-up and allele frequency.** The saddlepoint P value assumes that the variance of a person's residual
  depends only on the covariates. If people followed at different ages differ in the frequency of a variant and
  the covariates do not explain this difference, the P value can be too small or too large. `Z`, `BETA` and `SE`
  do not depend on this assumption.
- **Risk and allele frequency.** The shape of the distribution of the score is estimated from all people. For a
  rare variant that is more frequent among people whose covariates give them a low risk, P values are too small.
  For one that is more frequent among people at high risk, they are too large.

## Options

| Option | Meaning |
|---|---|
| `summit sumstats survival` | |
| `--strata NAME` | covariates whose levels have separate baseline hazards, such as sex (default none) |
| `--risk-groups K` | number of groups with separate baseline hazards, formed by the estimated effect of the covariates (default 10, or fewer when there are few events). `--risk-groups 1` fits one baseline hazard and can bias the heritability when covariates have strong effects |
| `--min-mac N` | smallest minor-allele count that is tested (default 5) |
| `--ties efron` or `breslow` | treatment of tied event times (default `efron`) |
| `--part K/N` | analyze one of N parts of the variants. `summit sumstats --merge` combines the parts ([Summary statistics](Summary-statistics.md)) |
| `--text` | also write a text table for each trait |
| `summit fit survival` | |
| `--trait NAME` | traits to analyze (default all) |
| `--annot FILE` | the annotation that the LD scores were computed with, for LD scores by SNP class |
| `--njack N` | number of jackknife blocks (default 200), or `chr` for one block per chromosome |
