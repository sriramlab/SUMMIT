# Propagating a genetic covariance model

`summit propagate` predicts the genetic covariance of a derived phenotype from
a fitted genetic model of the traits it is made from. The derived phenotype
can be the indicator of a tail, the rank-based phenotypes of
[Quantile genetics](Quantile-genetics.md), the trait on another scale, or a
function of several traits such as a ratio. The source model can be a
generalized G×E fit, a genetic covariance matrix of the traits, or a single
heritability. The prediction is the delta method applied to genetic
covariance. Comparing it with the genetic covariance measured directly from a
GWAS of the derived phenotype checks the source model.

## The first-order map

A source model describes the effect of a variant j on person i as a shift of
trait k on its analysis scale y (raw, log, Box-Cox and so on),

```math
\Delta y_{ik} = s_k \sum_{q:\,k(q)=k} \phi_q(i)\, \beta_{qj},
```

where the features φ_q are the model's genetic contexts (an intercept and
standardized exposures for a G×E fit, a single 1 per trait for a genetic
covariance matrix), s_k is the unit of the shifts, and the effects β have
covariance Ω over variants. For a target ψ that is a function of the traits,
and of variables that do not depend on genotype, the first-order effect of the
variant on ψ is Σ_q L_ψq β_qj with the loading

```math
L_{\psi q} = \frac{d}{d\delta} E\left[\psi\left(y + \delta\, s_{k(q)}\, \phi_q\, e_{k(q)}\right)\right]_{\delta=0},
```

the average change of ψ when everyone's trait is shifted along feature q.
The map that defines ψ (the within-stratum rank of a quantile phenotype, a
cut-off, the reference sample of a rank-normal transform) is held fixed.
Summed over variants,

```math
G_{\psi\psi'} = \frac{L_\psi\, \Omega\, L_{\psi'}^\top}{\mathrm{sd}_\psi\, \mathrm{sd}_{\psi'}},
```

where sd is the standard deviation of each target after the covariates of its
GWAS, so that G is on the scale of the heritability and genetic covariance
that SUMMIT estimates. L is a symmetric finite difference with step δ (in units
of s, default 0.1), averaged over the people of the evaluation sample.

For a normal trait and a threshold, the map reproduces the classical
conversion between the liability and the observed 0/1 scale,
h²_obs = h² φ(t)²/(K(1 − K)). For the rank functions it predicts how a G×E
structure shows up across quantiles. A source with amplification only (the
contexts scale one set of genetic effects) predicts a rank-one quantile
matrix, and heterogeneity of effects across contexts adds further dimensions.

## Assumptions

- **First order.** Each variant has a small effect, so that a linear
  expansion in its effect is accurate. This holds for polygenic traits and
  fails for loci of very large effect.
- **Genotype independent of the features.** The loadings average over the
  features of people regardless of their genotype. A feature that is itself
  heritable violates this. For example, a G×E fit of HbA1c that conditions on
  glucose-lowering treatment finds much smaller genetic effects in treated
  people, and the propagated quantile matrix then predicts a top tail with
  little heritability. Yet the treated are the people in the top tail, and
  that tail carries the genetics of diabetes, which is what the measured
  matrix shows. Treatment depends on diabetes liability, so the genotype is
  not independent of it. Predictions involving such exposures describe the
  genetics given the exposure, not the genetics of the measured tail.
- **Fixed maps.** The ranks, cut-offs and strata of a target are those of the
  population and do not move with one variant, and strata variables (age,
  sex) do not depend on genotype.
- **The source model's scale.** The shifts are additive on the analysis scale
  of the source model (`--scale`), and s is the unit in which its Ω is
  expressed (the residual SD of a G×E fit, or the SD of the GWAS phenotype
  after covariates for a genetic covariance matrix).

## Quick start

```bash
# participant-level step, run where the data are: averages over people only
summit propagate loadings --pheno traits.tsv --trait hba1c --target quantile \
  --age age --group sex --covar covar.tsv \
  --features contexts.tsv --scale raw --source-sd "$RESIDUAL_SD" \
  --out loadings/hba1c

# aggregate step: predicted matrix, and the comparison with the measured one
summit propagate predict --loadings loadings/hba1c.loadings.npz \
  --source gxe:fits/hba1c/fit.npz \
  --measured matrices/hba1c.gmat.npz --out propagate/hba1c
```

`contexts.tsv` holds FID, IID and the features of the source model in the
order of its Ω, with the intercept first (it is added if absent). For a G×E
fit, `--source-sd` is the residual SD of the fitted phenotype on its analysis
scale.

Other sources and targets:

```bash
# BMI-type ratio from the genetic covariance matrix of weight and height
summit propagate loadings --pheno traits.tsv --trait weight,height \
  --target 'derived:weight / height ** 2' --name bmi --covar covar.tsv \
  --scale raw,raw --out loadings/bmi
summit propagate predict --loadings loadings/bmi.loadings.npz \
  --source rg:matrices/weight_height.npz --out propagate/bmi

# heritability of the indicator of LDL above 4.9 from the heritability of LDL
summit propagate loadings --pheno traits.tsv --trait ldl --target threshold:4.9 \
  --covar covar.tsv --out loadings/ldl_top
summit propagate predict --loadings loadings/ldl_top.loadings.npz --source h2:0.25 \
  --out propagate/ldl_top
```

## Targets

| `--target` | Phenotypes |
|---|---|
| `quantile` | the 11 rank functions of [Quantile genetics](Quantile-genetics.md), ranked within `--group` by single year of `--age` as `summit quantile phenotypes` does |
| `threshold:T` | 1 if the value is above T |
| `transform:SCALE` | the value on `raw`, `log`, `log1p`, `boxcox:LAM` or `irnt` |
| `derived:EXPR` | an expression of the traits: numbers, trait names, `+ - * / **` and `log`, `exp`, `sqrt`, `log1p`, `abs` |

With several traits, `--value EXPR` sets the value that `quantile`,
`threshold` and `transform` apply to, for example the ranks of a ratio.
Trait names used in expressions must be valid identifiers.

The target sample is everyone in `--pheno` with the traits, age, groups and
complete `--covar`. It defines the target's map and the SDs that standardize
it. The evaluation sample, over which the loadings average, is the people of
`--features` who are in the target sample, with finite features and values
defined on the source scale. Without `--features` it is the target sample.

## Sources

| `--source` | Ω and its replicates | Features |
|---|---|---|
| `gxe:FIT` | a SUMMIT generalized G×E `fit.npz`: Ω summed over the annotation classes; delete-one-block replicates from `loo_coefficients` | the context basis, intercept first |
| `rg:MATRIX` | an npz with `names`, `G` and optionally `Gr` (for example from `summit quantile collect`); `--source-names` picks the entries of the traits | one per trait |
| `h2:VALUE` | a single heritability, no replicates | one trait |

For a G×E source the prediction is also split into the part due to
amplification (Ω restricted to one genetic index scaled by the contexts) and
the part due to heterogeneity of genetic effects across contexts.

## Uncertainty

The SE of a prediction combines the jackknife over the source's replicates
and the delete-one-group jackknife over random groups of people in the
loadings (`--jackknife-groups`, default 20), as independent parts. A
comparison with a measured matrix adds its jackknife as a third independent
part. The parts are not paired even when both use 200 blocks, because the
blocks of a G×E fit and of a genetic-correlation run are in general defined
on different SNP sets. The finite-difference step trades bias against noise.
At 1% cut-offs a step below 0.1 makes the loadings noisy, and the group
jackknife carries that noise.

## Outputs

`loadings` writes `PREFIX.loadings.npz` with the targets, features, scales,
source SDs, steps, `L` (steps × targets × features), its group replicates
`Lg`, the SDs of the targets after (`sd`) and before (`sd_raw`) the
covariates, and counts. It contains no participant-level values and can be
copied from where the data are.

`predict` writes `PREFIX.propagate.npz` (predicted G, its SE parts, the
amplification and heterogeneity parts for G×E sources and the measured G),
`PREFIX.entries.tsv` (every covariance and genetic correlation with SEs, and
with `--measured` the measured value, its SE, the difference and its z) and,
for `quantile` targets, `PREFIX.statistics.tsv` with the heritability of z,
the off-level spread P_hz2 and the liability-scale parts H, T, S, R, rg and
proj at each cut-off ([Quantile genetics](Quantile-genetics.md)).

## Python API

```python
from summit.propagate.loadings import compute_loadings, load_loadings
from summit.propagate.predict import parse_source, propagate

ld = load_loadings("loadings/hba1c.loadings.npz")
src = parse_source("gxe:fits/hba1c/fit.npz", ld.features)
res = propagate(ld, src, measured="matrices/hba1c.gmat.npz")
```

`compute_loadings` takes pandas tables with FID and IID columns, and
`summit.propagate.targets` and `summit.propagate.scales` hold the targets and
analysis scales.
