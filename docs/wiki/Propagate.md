# `summit propagate`

`summit propagate` predicts the genetic covariance of a derived phenotype from
a fitted genetic model of the traits from which it is computed. The derived
phenotype can be the indicator of a tail, the rank functions of [Quantile
genetics](Quantile-genetics.md), the trait on another scale, or a function of
several traits such as a ratio. The source model can be a SUMMIT-GxE fit of
the trait with several contexts ([Multiple
environments](Multiple-environments.md#running-summit-gxe)), a genetic
covariance matrix of the traits, or a single heritability. The prediction
applies the delta method to the genetic covariance. A comparison with the
genetic covariance estimated from a GWAS of the derived phenotype is a test of
the source model.

The status is experimental. The method has been evaluated in simulations only.
A G×E fit contains no genetic effects on the spread of the trait within each
context, and a prediction from it cannot include such effects. The spread is
measured by the [rank function
`hz2`](Quantile-genetics.md#rank-function-phenotypes), and its predicted
heritability therefore covers only the spread that the contexts of the source
model explain.

The command has two steps. The first reads the participant-level data. The
second reads only aggregates and can run on any machine.

| Step | Output | Input |
|---|---|---|
| `--step loadings` | the loadings of the derived phenotypes on the features of the source model (`PREFIX.loadings.npz`, aggregate) | the phenotypes, covariates and features of the people; no genotypes |
| `--step predict` | the predicted genetic covariance, and its comparison with a measured matrix | the loadings and the source model |

A feature of the source model is a column of the model's genetic contexts,
such as the intercept or a standardized exposure. A loading is the average
change of a derived phenotype when the trait is shifted along one feature of
the source model ([below](#the-first-order-map)).

## Example

```bash
# where the data are: averages over people only
summit propagate --step loadings --pheno traits.tsv --trait hba1c --target quantile \
  --age age --group sex --covar covar.tsv \
  --features contexts.tsv --scale raw --source-sd "$RESIDUAL_SD" \
  --out loadings/hba1c

# anywhere: the predicted matrix, and its comparison with the measured one
summit propagate --step predict --loadings loadings/hba1c.loadings.npz \
  --source model:fits/hba1c/fit.model.npz \
  --measured matrices/hba1c.gmat.npz --out propagate/hba1c
```

`traits.tsv` and `covar.tsv` are the phenotype and covariate tables of
`summit sumstats quantile`. `contexts.tsv` holds `FID`, `IID` and the
features of the source model, with the values used in its fit, in the order
of its effect covariance matrix Ω ([Sources](#sources)). The intercept comes
first and is added if absent. The measured matrix comes from
`summit fit quantile --step collect`.

`fits/hba1c/fit.model.npz` is the [model file](Reports.md#model-files) of the
SUMMIT-GxE fit, and `contexts.tsv` and `$RESIDUAL_SD` describe it. No SUMMIT
command writes the last two. The Python code in [Multiple
environments](Multiple-environments.md#running-summit-gxe) fits HbA1c as the
first trait of `phenotypes` and returns `fit`, `reference`, `axes`, `fixed`,
`contexts` and `exposure_names`. The code below, run after it, writes all
three inputs.

```python
import pandas as pd
from summit.context.model import write_model

y = phenotypes[:, 0]                   # the trait of the fit
r = y - fixed @ (fixed.T @ y)          # residual after the design (fixed is orthonormal)
residual_sd = np.sqrt(r @ r / (y.size - fixed.shape[1]))
write_model("fits/hba1c/fit", fit, reference=reference.artifact, residual_sd=residual_sd)
features = pd.DataFrame(contexts, columns=exposure_names)
features.insert(0, "IID", axes.sample_ids)
features.insert(0, "FID", axes.sample_ids)
features.to_csv("contexts.tsv", sep="\t", index=False)
print(residual_sd)
```

`contexts.tsv` holds the standardized exposures of the fit in the order of its
basis. It is participant-level and must be kept with the data. A table of the
raw exposures would result in wrong loadings, and SUMMIT cannot detect this
error. The model file contains the fit's estimates, its delete-one-block
replicates, the between-block term that the fit adds to its jackknife
([Uncertainty](#uncertainty)), the names of the features from the reference,
and counts of people. It contains no participant-level values.

`residual_sd` is the unit of the genetic shifts of the fit, and the command
above passes it as `$RESIDUAL_SD`. The trait step of SUMMIT-GxE scales each
phenotype to unit residual variance after the design of the fit. The unit is
therefore √(RSS/(N − F)), with residual sum of squares RSS, N people and
design rank F. Without `--source-sd`, SUMMIT uses the standard deviation (SD)
of the trait after `--covar` in the evaluation sample ([Targets](#targets)).
This unit is correct only when `--covar` holds the same design.

`--scale` gives the analysis scale of each trait in the source model, the
scale on which its genetic effects add. The values are `raw` (the default),
`log`, `log1p`, `boxcox:LAM` and `irnt` ([Targets](#targets)), one per trait
and separated by commas. A SUMMIT-GxE fit of log HbA1c needs `--scale log`,
and its `contexts.tsv` and residual SD then come from that fit.

The commands below predict the heritability of a ratio such as BMI from the
genetic covariance matrix of weight and height, and the heritability of an
indicator of high LDL from the heritability of LDL.

```bash
# BMI-type ratio from the genetic covariance matrix of weight and height
summit propagate --step loadings --pheno traits.tsv --trait weight,height \
  --target 'derived:weight / height ** 2' --name bmi --covar covar.tsv \
  --scale raw,raw --out loadings/bmi
summit propagate --step predict --loadings loadings/bmi.loadings.npz \
  --source rg:matrices/weight_height.npz --out propagate/bmi

# heritability of the indicator of LDL above 4.9 from the heritability of LDL
summit propagate --step loadings --pheno traits.tsv --trait ldl --target threshold:4.9 \
  --covar covar.tsv --out loadings/ldl_top
summit propagate --step predict --loadings loadings/ldl_top.loadings.npz --source h2:0.25 \
  --out propagate/ldl_top
```

`--name bmi` names the derived phenotype in the outputs, and by default the
name is the trait. The genetic covariance matrix of weight and height comes
from `summit fit --matrix`
([Heritability and genetic correlation](Heritability-and-genetic-correlation.md)),
saved in the form that `--source rg:` reads.

```bash
summit fit --sumstats gwas/body.sumstats --trait weight,height --ldscores ld/ref \
  --matrix --out results/weight_height
```

```python
import numpy as np
import pandas as pd

row = pd.read_csv("results/weight_height/manifest.results.tsv", sep="\t").to_dict("records")[0]
G = np.array([[row["h2_trait1"], row["gamma_g_total"]],
              [row["gamma_g_total"], row["h2_trait2"]]])
np.savez("matrices/weight_height.npz", names=np.array([row["phen1"], row["phen2"]]), G=G)
```

This matrix has no jackknife replicates, and the standard errors of the
prediction then omit the uncertainty of the source.

`--pheno`, `--trait`, `--covar`, `--threads` and `--out` have the same meaning
as in the other commands. Here `--seed` (default 20261215) seeds the random
groups of people for the jackknife of the loadings. For `quantile` targets,
`--tie-seed` (default 20261214) and `--name` order tied values. Give
`--tie-seed` the `--seed` of `summit sumstats quantile` and keep `--name`
equal to the trait name of that run (the default). The ranks then match those
of the measured phenotypes. The other options are specific to a step, and
`summit propagate --help-all` lists them.

## The first-order map

A source model describes the effect of a variant j on person i as a shift of
trait k on its analysis scale y (raw, log, Box-Cox and so on),

```math
\Delta y_{ik} = s_k \sum_{q:\,k(q)=k} \phi_q(i)\, \beta_{qj},
```

where k(q) is the trait that feature q belongs to, φ_q(i) is the value of
feature q for person i, and s_k is the unit of the shifts. The features are an
intercept and standardized exposures for a SUMMIT-GxE fit, and a single 1 per
trait for a genetic covariance matrix. The effects β have covariance Ω over
variants. Consider a target ψ that is a function of the traits and of
variables that do not depend on genotype. The first-order effect of the
variant on ψ is Σ_q L_ψq β_qj, with the loading

```math
L_{\psi q} = \frac{d}{d\delta} E\left[\psi\left(y + \delta\, s_{k(q)}\, \phi_q\, e_{k(q)}\right)\right]_{\delta=0},
```

where e_k is the unit vector of trait k and E averages over the evaluation
sample ([Targets](#targets)). The loading is the average change of ψ when
everyone's trait is shifted along feature q. The map that defines ψ is held
fixed, for example the within-stratum ranks of a quantile phenotype, a
cut-off, or the reference sample of a rank-normal transform. Summed over
variants,

```math
G_{\psi\psi'} = \frac{L_\psi\, \Omega\, L_{\psi'}^\top}{\mathrm{sd}_\psi\, \mathrm{sd}_{\psi'}},
```

where sd is the standard deviation of each target after the covariates of its
GWAS. G is then on the scale of the heritability and genetic covariance that
SUMMIT estimates. L is a symmetric finite difference with step δ (in units of
s, default 0.1, set by `--deltas`).

For a normal trait and a threshold, the map reproduces the classical
conversion between the liability and the observed 0/1 scale,
h²_obs = h² p(t)²/(K(1 − K)). Here t is the threshold, p(t) the standard
normal density at t and K the fraction above it. For the rank functions it
predicts how a G×E structure appears across quantiles. A source with
amplification only, in which the contexts scale one set of genetic effects,
predicts a quantile matrix of rank one. Heterogeneity of effects across
contexts adds further dimensions.

## Assumptions

- **First order.** Each variant has a small effect, and a linear expansion in
  its effect is accurate. This assumption is valid for polygenic traits and
  fails for loci of very large effect.
- **Genotype independent of the features.** The loadings average over the
  features of people regardless of their genotype. A feature that is itself
  heritable violates this, as the example below shows.
- **Fixed maps.** The ranks, cut-offs and strata of a target are those of the
  population and do not move with one variant, and strata variables such as
  age and sex do not depend on genotype.
- **The source model's scale.** The shifts are additive on the analysis scale
  of the source model (`--scale`). The unit s is the one in which its Ω is
  expressed. For a SUMMIT-GxE fit it is the residual SD, and for a genetic
  covariance matrix the SD of the GWAS phenotype after covariates.

Suppose a SUMMIT-GxE fit conditions on a treatment and finds smaller genetic
effects in treated people. If the treated fill one tail of the trait, the
propagated quantile matrix predicts little heritability in that tail. The
measured matrix also includes, in that tail, the genetic effects on the
disease that led to treatment. Treatment depends on disease liability, and
treatment status is therefore not independent of genotype. Predictions for
such exposures describe the genetic effects conditional on the exposure.

## Targets

| `--target` | Phenotypes |
|---|---|
| `quantile` | the 11 rank functions of the scale-free definition of [Quantile genetics](Quantile-genetics.md#rank-function-phenotypes), ranked within `--group` by single year of `--age` as `summit sumstats quantile` does. The residual definition is not available |
| `threshold:T` | 1 if the value is above T |
| `transform:SCALE` | the value on `raw`, `log`, `log1p`, `boxcox:LAM` (the Box-Cox power LAM) or `irnt` |
| `derived:EXPR` | an expression of the traits: numbers, trait names, `+ - * / **` and `log`, `exp`, `sqrt`, `log1p`, `abs` |

With several traits, `--value EXPR` sets the value that `quantile`,
`threshold` and `transform` apply to, for example the ranks of a ratio.
Trait names used in expressions must be valid Python identifiers.

`irnt` is the rank-based inverse normal transform. A value with average rank
r among n reference values maps to Φ⁻¹((r − 0.5)/n). Between reference values
the map is linear in the rank, and beyond their range it takes the value at
the nearer end. The reference values are the trait in the evaluation sample
for `--scale` and in the target sample for `transform:irnt`.

The target sample is everyone in `--pheno` with the traits, age, groups and
complete `--covar`. It defines the target's map and the SDs that standardize
it. The evaluation sample, over which the loadings average, is the people of
`--features` who are in the target sample, with finite features and values
defined on the source scale. Without `--features` it is the target sample.

## Sources

| `--source` | Ω and its replicates | Features |
|---|---|---|
| `model:FILE` | a [model file](Reports.md#model-files) `OUT.model.npz`, or its path alone. For a SUMMIT-GxE fit, Ω is summed over the SNP classes, with its jackknife replicates and the fit's between-block term. For a matrix over traits, `--source-names` selects the entries | the model's features, in its order; the `--features` columns must have the same names |
| `gxe:FIT` | an npz with `omega` (SNP classes × features × features), `coefficients`, `loo_coefficients` and optionally `crossblock_covariance`, saved with `numpy.savez` from the arrays of a SUMMIT-GxE fit in Python. Ω is summed over the SNP classes, and its delete-one-block jackknife replicates are rebuilt from `loo_coefficients`. `crossblock_covariance` adds the fit's between-block term to the SEs | the context basis of the fit, intercept first |
| `rg:MATRIX` | an npz with `names`, `G` (traits × traits) and optionally `Gr` (blocks × traits × traits), its jackknife replicates. A matrix of `summit fit quantile --step collect` can also be used, and `--source-names` selects the entries of the traits | one per trait |
| `h2:VALUE` | a single heritability, no replicates | one trait |

The context basis of a SUMMIT-GxE fit is the intercept followed by its
standardized exposures. For a SUMMIT-GxE source the prediction is also split
into two parts, with Ω written as in
[G×E models](GxE-models.md#summit-gxe-many-exposures). There ω_00 is the
first entry of Ω, ω_0E the rest of its first column and Ω_EE the block of the
exposures. The amplification part is ω_00 v vᵀ with v = (1, aᵀ)ᵀ, where
a = ω_0E/ω_00 is the amplification. In this part the contexts only scale the
additive genetic effects. The heterogeneity part is the effect heterogeneity
S = Ω_EE − ω_0E ω_0Eᵀ/ω_00 in the block of the exposures and zero elsewhere.
It comes from genetic effects that differ across contexts.

## Uncertainty

The standard error of a prediction combines two independent parts, the
jackknife over the source's replicates and the delete-one-group jackknife over
random groups of people in the loadings (`--jackknife-groups`, default 20).
Each jackknife weights its blocks by size. The blocks of an `rg:` source or a
measured matrix are weighted by their number of SNPs in the
genetic-correlation fits, and the groups of people by their number of people,
which the loadings file records.

For a SUMMIT-GxE source, the jackknife alone understates the uncertainty of
the fit, most for the amplification at high heritability ([Outputs and
standard errors](Multiple-environments.md#outputs-and-standard-errors)). When
the model file holds the fit's added terms, such as the between-block,
person-level and random-vector terms (or a `gxe:` file holds
`crossblock_covariance` or other added covariances by name), the source part
also includes them. They are added by the delta method, exactly for genetic
covariances and through numerical derivatives for genetic correlations and the
quantile statistics. Without the between-block term, the log of
`--step predict` reports that the standard errors omit it. In a synthetic
example with 1,500 people and 300 SNPs, the term raised the source part of the
standard error by 1% to 13% for the covariances and by 8% for the heritability
of z.

A comparison with a measured matrix adds its jackknife as a third independent
part. The parts are not paired even when both use 200 blocks, because the
blocks of a SUMMIT-GxE fit and of a genetic-correlation run are in general
defined on different SNP sets. When the source fit and the measured matrix use
the same people, their errors are likely to be positively correlated. Treating
them as independent then overestimates the standard error of the difference,
and the comparison is conservative. A smaller finite-difference step reduces
the bias of the loadings and increases their noise. At 1% cut-offs, the
loadings are noisy with a step below 0.1, and the group jackknife includes
this noise.

## Output

`--step loadings` writes `PREFIX.loadings.npz` with the targets, features,
scales, source SDs, steps, `L` (steps × targets × features), its group
replicates `Lg`, the SDs of the targets after (`sd`) and before (`sd_raw`) the
covariates, and counts. It contains no participant-level values and can be
copied to another machine.

`--step predict` writes `PREFIX.propagate.npz` with the predicted G, its
standard error parts, the amplification and heterogeneity parts for SUMMIT-GxE
sources and the measured G. `PREFIX.entries.tsv` lists every covariance and
genetic correlation with standard errors. With `--measured` it also gives the
measured value, its standard error, the difference and the difference divided
by its standard error. For `quantile` targets the step also writes
`PREFIX.statistics.tsv`, with one row per statistic of the predicted matrix.
The rows are the heritability of the trait's rank-based inverse normal score z
(`h2_z`) and the genetic variance of the spread beyond the level (`P_hz2`, the
P_s of [Quantile genetics](Quantile-genetics.md#statistics)). They also
include the genetic correlation of `hz2` with z, and H, T, S, R, `rg` and
`proj` at each cut-off, which the same section defines. The columns give the
prediction, its standard errors and, for SUMMIT-GxE sources, the prediction
from the amplification part alone. Both steps write a run record
`PREFIX.run.json`.

## Python API

```python
from summit.propagate.loadings import compute_loadings, load_loadings
from summit.propagate.predict import parse_source, propagate

ld = load_loadings("loadings/hba1c.loadings.npz")
src = parse_source("model:fits/hba1c/fit.model.npz", ld.features)
res = propagate(ld, src, measured="matrices/hba1c.gmat.npz")
```

`compute_loadings` accepts pandas tables with FID and IID columns, and
`summit.propagate.targets` and `summit.propagate.scales` hold the targets and
analysis scales.
