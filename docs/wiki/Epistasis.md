# `summit epistasis`

`summit epistasis` tests interactions between the effects of SNPs on a
quantitative trait. The target is the SNP whose interactions are tested. Its
background is the set of SNPs it may interact with, which can be one partner
SNP, a list of SNPs, a chromosome or a weighted genome-wide set. A trans
background lies on chromosomes other than the target's. The command tests
supplied target–partner pairs, tests the target against a genetic score of
its background, and estimates the variance of target-by-background
interaction effects.

Some analyses split the people into two disjoint samples. The training sample
is used only to estimate the weights of a score, and the confirmation sample
only for the test. Fix the targets, the backgrounds and the family of tests
that share one multiple-testing correction before looking at the confirmation
phenotypes. All steps treat the phenotype as a quantitative measurement, and
no step models a 0/1 trait on the liability scale.

Each analysis is a sequence of steps, selected with `--step`. Most steps read
a JSON manifest given as the first argument after the step name.

| `--step` | Output | Input |
|---|---|---|
| `make-inputs` | sample lists, a covariate table and the manifests of `train-direction` and `prepare` for one target and its trans background | a recipe (`trans.json`), genotypes, phenotypes, covariates |
| `train-direction` | the weights of a trans score for the target, estimated in the training sample | genotypes, phenotypes |
| `prepare` | scores, information matrix and covariance of the interaction features (`.robust-score.npz`), or variance-component moments (`.epistasis.npz`) | a manifest, genotypes, phenotypes, covariates |
| `prepare-traits` | the same scores for new phenotypes of the same people, from a saved cohort reference | a cohort reference, phenotypes |
| `fit` | estimates, SEs and tests | saved scores or moments only |
| `combine` | scores of the same pairs from several cohorts, on common alleles and units | saved scores |
| `followup` | tests of supplied groups of features, corrected for multiplicity | saved scores |
| `scale-test` | a test of whether some Box-Cox power of the phenotype removes the interaction | arrays of features, covariates and phenotype |
| `scale-test-honest` | the same test, with the tested contrast and a range of powers chosen in a separate pilot part of the sample | the same arrays, with sample IDs and a pilot mask |
| `scale-free` | statistics of a SNP or other genotype-defined classes against the polygenic background that are null when a mechanism acts only on the phenotype scale, in one genotype pass ([Scale-free epistasis](Epistasis-scale-free.md)) | genotypes, phenotypes, covariates |

The status of all steps is experimental. The methods have been evaluated in
simulations, and the scale-free statistics also on UK Biobank genotypes
([calibration](Epistasis-scale-free.md#calibration-and-power-in-uk-biobank)).

Several steps write participant-level files. These are the sample lists and
covariate table of `make-inputs`, the `training_samples.tsv` list and solver
files of `train-direction`, and the `cohort-reference.npz` and
`training-covariance.npz` files of `prepare`. The NPZ inputs of the scale
tests also hold one row per person. Keep these files with the genotypes. The
`direction.json` file of `train-direction` with its `models` folder, the
`.robust-score.npz` and `.epistasis.npz` summaries, the outputs of `fit`,
`combine` and `followup`, and the scale-free results hold aggregate
statistics.

## Choose a model

| Analysis | `inference.method` | Interpretation |
|---|---|---|
| Supplied pairs or a fixed genetic score | `robust_mean` | conditional mean effects with HC3 heteroskedasticity-consistent covariance |
| Supplied pairs, with normal residuals of one variance | `linear_exact` | the same effects, with exact t and F tests |
| Supplied pairs in at most 1,024 people, with a polygenic null model | `reml_bootstrap` | tests whose null distribution is simulated from a fitted normal model with additive genetic covariance |
| Trans score trained in the training sample, with polygenic adjustment | `conditional_polygenic_mean` | conditional mean effect, with the genetic covariance of all people given by a declared normal polygenic model |
| Target-by-background variance | none (a `components` job) | variance attributed to a supplied interaction kernel, conditional on the other kernels |

The analyses in the first two rows use a finite mean model, in which the mean
of the phenotype is a linear function of a fixed set of columns. These columns
are the covariates, the genetic main effects and the interaction features H.

```math
Y=C\alpha+H\gamma+\epsilon .
```

C contains the declared covariates and genetic main effects, and ε is the
residual. For a supplied pair of SNPs t and j, H_i = X_it X_ij, where X_it is
the genotype of SNP t in person i. For a target t and a score with weights w_j
over its background, H_i = X_it Σ_j w_j X_ij. The coefficient γ measures
association conditional on this design and has no causal interpretation by
itself. HC3 allows unequal residual variances across independent people. It
does not account for omitted mean effects or residual dependence between
people.

## Supplied pairs

The inputs are genotypes in one of the formats that
[Input files](Input-files.md#genotypes) lists for `summit epistasis`, a table
of the analyzed people with the header `FID IID`, and
phenotype and covariate tables with those identifiers. Phenotypes and
covariates must be complete for the analyzed people. Dominance terms require
hard-call genotypes, because a dosage alone does not identify heterozygotes.
Save the manifest as `pairs.json`, with your file names and SNP IDs.

```json
{
  "kind": "summit.epistasis.prepare",
  "schema_version": 1,
  "genotypes": {"geno": "cohort.bed", "genome_build": "GRCh37"},
  "samples": "samples.tsv",
  "phenotypes": {"file": "phenotypes.tsv", "columns": ["trait"], "unit": "mmol/L"},
  "covariates": {"file": "covariates.tsv", "columns": ["age", "sex", "PC1"]},
  "genotype_scale": "hwe",
  "phenotype_scale": "raw",
  "annotations": {},
  "jobs": [{
    "id": "supplied_pairs",
    "additive_annotations": ["all"],
    "local_variants": ["rsTarget", "rsPartner1", "rsPartner2"],
    "dominance_variants": ["rsTarget", "rsPartner1", "rsPartner2"],
    "pairs": [["rsTarget", "rsPartner1"], ["rsTarget", "rsPartner2"]],
    "inference": {"method": "robust_mean", "save_reference": true}
  }]
}
```

Paths are relative to the manifest.

| Key | Meaning |
|---|---|
| `genome_build`, `unit` | labels of the genome build and of the phenotype unit; `combine` requires both |
| `genotype_scale` | `hwe` (default) standardizes each SNP by its study mean and the Hardy–Weinberg variance 2p(1 − p); `empirical` uses the observed variance |
| `phenotype_scale` | `raw` (default) keeps the phenotype units, which pair and score tests require |
| `annotations` | named SNP weights, written as `{"name": {"SNP": weight, ...}}`; the annotation `all`, weight 1 on every SNP, always exists, so `{}` adds none |
| `jobs` | one analysis per entry; `id` names its output files |
| `additive_annotations` | the annotations whose additive genetic effects enter the model, starting with `all`; `reml_bootstrap` and variance-component jobs give each one an additive variance component, and the mean model of `robust_mean` and `linear_exact` does not use them |
| `local_variants`, `dominance_variants` | SNPs whose additive and dominance effects enter the mean model; the pair loci enter in any case |
| `save_reference` | also writes the cohort reference `<id>.cohort-reference.npz`, the per-person design that `prepare-traits` reuses |

Keep every marker in the genotype files. A marker that does not vary among the
analyzed people, or has no call, gets annotation weight 0 and can be neither a
target nor part of a tested pair.

```bash
summit epistasis --step prepare pairs.json --out results/pairs \
  --threads 4 --block-size 128 --memory-gib 4
summit epistasis --step fit results/pairs/supplied_pairs.robust-score.npz \
  --out results/pairs.fit.json
```

Preparation writes `results/pairs/supplied_pairs.robust-score.npz`, with the
scores, information matrix, covariance and feature definitions. Fitting reads only
this file. `results/pairs.fit.json` has one entry per trait in `fits`, with
the feature names (`feature_names`), the estimates `beta`,
`standard_errors`, their covariance, a joint test (`joint_p`), the
conditional P value of each feature and `diagnostics`. The mean model of a
`robust_mean` job holds the covariates and the main effects of the pair loci,
`local_variants` and `dominance_variants`, and it has no polygenic term.
Inspect the rank and leverage diagnostics. Redundant features can leave
single coefficients unidentified even when a joint effect is estimable.

The fit lists in `diagnostics.outside_confirmation_design` each of the
following conditions that applies to the design. The run continues, and the
limits cannot be changed.

- fewer than 1,000 people;
- a fitted rank above 5% of the number of people;
- a leverage above 0.1;
- a feature with an effective support below 100;
- a normalized condition number of the information above 10⁶.

The effective support of a feature is 1/Σ_i u_i⁴, where u is the feature after
the covariates, scaled to unit length. It is roughly the number of people who
carry the feature.

**Other tests of supplied pairs.** With
`"inference": {"method": "linear_exact"}`, preparation writes
`supplied_pairs.linear-score.npz`. Its fit returns exact t and F tests in
`tests`, which assume independent normal residuals with one unknown variance.
With `"method": "reml_bootstrap"`, preparation writes
`supplied_pairs.bootstrap-score.npz`. Its fit simulates the null distribution
from a fitted normal model with one additive genetic variance per entry of
`additive_annotations`, with `bootstrap_draws` draws (default 199). This
method accepts at most 1,024 people.

## Independently trained trans scores

This analysis tests the target against a score of a trans background. The
score weights are estimated in the training sample, and the score is tested in
the confirmation sample. Training and confirmation people must be disjoint,
and all tuning and target selection must use the training sample alone.

The recipe below uses chromosome 5 as the background. The target must
therefore lie on another chromosome. Save the recipe as `trans.json`.

```json
{
  "kind": "summit.epistasis.trans_inputs",
  "schema_version": 1,
  "genotypes": {"geno": "cohort.bed", "genome_build": "GRCh37"},
  "target": "rsTarget",
  "background_chromosome": "5",
  "training_samples": "training.tsv",
  "confirmation_samples": "confirmation.tsv",
  "phenotype": {"file": "phenotypes.tsv", "column": "trait", "unit": "cm"},
  "covariates": {
    "file": "covariates.tsv",
    "columns": ["age", "sex", "PC1"],
    "varying_effects": ["PC1"]
  },
  "inference": {"method": "conditional_polygenic_mean"}
}
```

The training and confirmation tables have the header `FID IID`. Use
`interaction_variants` with a file of SNP IDs in place of
`background_chromosome` for a supplied trans set. `varying_effects` lists
covariates along which additive genetic effects may change linearly, such
as a principal component. The genetic covariance model then includes these
genotype-by-covariate terms. Without `inference`, the recipe uses
`robust_mean`.

```bash
summit epistasis --step make-inputs trans.json --out results/trans --threads 4
summit epistasis --step train-direction results/trans/train.json \
  --out results/trans/trained --threads 4 --memory-gib 8
summit epistasis --step prepare results/trans/prepare.json \
  --out results/trans/prepared --threads 4 --memory-gib 8
summit epistasis --step fit results/trans/prepared/trait.robust-score.npz \
  --out results/trans.fit.json
```

`make-inputs` keeps the people with complete data. It requires genotype
support for the target in the training sample, meaning that each genotype
class (0, 1 and 2 copies) holds at least 2% of the training people
(`minimum_cell_fraction`). SNPs within 100 kb of the target
(`local_window_bp`) with the same support become local main effects. The
step writes `training.tsv`, `confirmation.tsv`, `covariates.tsv`, the SNP
lists `variants.txt` and `background.txt`, and the manifests `train.json`
and `prepare.json`.

`prepare.json` names the trained weights by the path `trained/direction.json`,
relative to its own folder. Give `train-direction` the output folder
`trained` inside the `make-inputs` output, here `results/trans/trained`.
Another folder requires editing that path in `prepare.json`, under
`directions` for the conditional polygenic procedure and under
`frozen_scores` for `robust_mean`. Otherwise `prepare` stops because it
cannot find `direction.json`.

`prepare` names its output after the phenotype column with the conditional
polygenic procedure, here `trait.robust-score.npz`. With `robust_mean` it
names the output after the job ID `target_<target>`, here
`target_rsTarget.robust-score.npz`. Characters other than letters, digits
and underscores in the target ID become underscores.

`train-direction` fits two polygenic scores in the training sample. The
first has additive and target-by-background interaction effects, and its
interaction weights w_j are the direction of the target. The second is an
additive score without interaction effects, used for adjustment. `prepare`
then computes the feature H_i = X_it Σ_j w_j X_ij in the confirmation sample,
and the fit tests its coefficient γ.

`direction.json` identifies the training sample only by its number of people
and one SHA-256 digest of its sorted FID and IID pairs. It can therefore be
shared with its `models` folder. The training people are listed by FID and IID
in `training_samples.tsv` in the same folder, which stays with the genotypes.
When `prepare` scores a direction, it compares the people scored with that
list and stops if any person is in both. A direction trained in another cohort
has no list next to it, and the comparison is then skipped. `preparation.json`
records whether the comparison was made or skipped, and why. On the genotypes
that the direction was trained on, a missing list stops `prepare`. This
description applies to files with `schema_version` 2, which `train-direction`
writes. `prepare` also reads files with `schema_version` 1. These hold a hash
of each training person, which is used for the comparison, and they are
participant-level and should not be shared.

The conditional polygenic procedure models the covariance V of the
phenotypes of all training and confirmation people. It has additive,
dominance and `varying_effects` genetic terms and a residual term. For
training phenotypes Y₀ and
confirmation phenotypes Y₁ with means μ₀ and μ₁, the confirmation model uses
the conditional mean and covariance

```math
E[Y_1\mid Y_0]=\mu_1+V_{10}V_{00}^{-1}(Y_0-\mu_0),\qquad
V_{1\mid0}=V_{11}-V_{10}V_{00}^{-1}V_{01}.
```

The procedure fits the declared mean and covariance and includes the trained
score in the confirmation model. Its coverage when the covariance model is
wrong, and its calibration at genome-wide significance thresholds, have not
been established.

With `--resume`, `train-direction` and `prepare` continue from their solver
checkpoints, or confirm that a completed output matches the manifest.

### New phenotypes of the same people

`prepare-traits` computes scores for new phenotypes from a saved cohort
reference, without reading genotypes. For `robust_mean` jobs, prepare with
`"save_reference": true` and give a manifest such as `reuse.json`.

```json
{
  "kind": "summit.epistasis.prepare_traits",
  "schema_version": 1,
  "reference": "results/pairs/supplied_pairs.cohort-reference.npz",
  "samples": "samples.tsv",
  "phenotypes": {"file": "new_traits.tsv", "columns": ["bmi"], "unit": "kg/m2"}
}
```

```bash
summit epistasis --step prepare-traits reuse.json --out results/reused.npz \
  --threads 4 --memory-gib 4
summit epistasis --step fit results/reused.npz --out results/reused.fit.json
```

The people and their definitions must match those of the reference.

For the conditional polygenic procedure, a new phenotype needs its own
trained weights, and preparation reads genotypes again. The steps below
reuse the trans example above for a column `bmi` of `new_traits.tsv`, with
paths relative to `results/trans`.

1. Copy `train.json` to `train_bmi.json` and set its `phenotype` to
   `{"file": "new_traits.tsv", "column": "bmi", "unit": "kg/m2"}`, with the
   path relative to `train_bmi.json`.
2. Copy `prepare.json` to `reuse_bmi.json` and change four fields. Set
   `kind` to `summit.epistasis.prepare_traits` and `training` to
   `train_bmi.json`. Set `phenotypes` to the new file, the column list
   `["bmi"]` and the unit, and `directions` to
   `[{"phenotype": "bmi", "direction": "trained_bmi/direction.json"}]`.
   Add `"reference": "prepared/cohort-reference.npz"` to `inference`, the
   cohort reference that `prepare` saved for the conditional procedure.
3. Run the steps below.

```bash
summit epistasis --step train-direction results/trans/train_bmi.json \
  --out results/trans/trained_bmi --threads 4 --memory-gib 8
summit epistasis --step prepare-traits results/trans/reuse_bmi.json \
  --out results/trans/reused_bmi --threads 4 --memory-gib 8
summit epistasis --step fit results/trans/reused_bmi/bmi.robust-score.npz \
  --out results/bmi.fit.json
```

The units in `train_bmi.json` and `reuse_bmi.json` must agree.

## Variance components

For a target genotype x, background genotypes X, nonnegative annotation
weights A and the projection P that removes the covariates, the interaction
kernel is

```math
K=\frac{1}{\sum_j A_j}
P\mathrm{diag}(x)X\mathrm{diag}(A)X^T\mathrm{diag}(x)P.
```

The variance-component model assigns each background SNP j an interaction
effect with the target, drawn independently with mean zero and a variance
proportional to A_j. The coefficient of K is the sum of these variances over
the background. A moment fit estimates it jointly with additive and residual
kernels. The target is excluded from its background.

In a preparation job, replace `pairs` and `inference` with a `components`
list and define the background as an annotation. The residual model is
described [below](#residual-model).

```json
"annotations": {"region": {"rs1": 1.0, "rs2": 1.0, "rs3": 0.5}},
"jobs": [{
  "id": "interaction",
  "additive_annotations": ["all"],
  "components": [{"name": "interaction", "target": "rsTarget", "background": "region"}]
}]
```

```bash
summit epistasis --step prepare vc.json --out results/vc --threads 4 --memory-gib 8
summit epistasis --step fit results/vc/interaction.epistasis.npz --out results/vc.fit.json
```

Include in `additive_annotations` any annotation whose additive effects should
be modeled with the interaction. The fit reports signed estimates
(`coefficients`), their `standard_errors`, the variance contributions and
proportions, and `wald_p_one_sided`. This P value uses a one-sided normal
approximation for a positive variance, which may be inaccurate at the boundary
of zero variance or for a small background.

The reference sums of a variance-component job use `--nvecs` random vectors
(default 128). The fit reports the standard error due to these vectors in
`probe_uncertainty`, and the main `standard_errors` leave it out. When it is
not small next to `standard_errors`, prepare again with a larger `--nvecs`.
`--exact` computes the sums without random vectors and suits only small
examples.

### Residual model

A `components` job has two residual models. The default, `"modifier_squares"`,
gives person i the residual variance ψ_0 + ψ_1 x_i², where x_i is the target
genotype of the component, and the fit reports ψ_1 as
`residual_square:<component>`. With `"iid"` every person has the same residual
variance. A summary records the model in `definitions.residual_model`, and its
component names indicate it as well.

The reason for the default is the diagonal of the interaction kernel. The
entry K_ii of a person with themselves is close to x_i², because the
background genotypes enter it through an average of their squares. Under
`iid`, the moment fit therefore counts the squared phenotypes y_i² of people
with large x_i² as evidence of interaction. A residual variance that changes
with the target genotype raises the same squares without any interaction. Such
a target is a variance QTL, and the measurement scale alone can produce one.
Under `modifier_squares` the two residual terms nearly span the diagonal of K.
The interaction coefficient is then estimated almost entirely from the
products y_i y_k of different people. Residuals of different people are
independent. A residual variance that depends on the target, in any form,
therefore does not contribute to these products. The diagonal then contributes
almost no information on the interaction, and the standard error of the
interaction is a few percent larger. For the same reason, SUMMIT fits
context-dependent noise (N×E) together with G×E ([G×E models](GxE-models.md)),
with the context in place of the target genotype.

Simulations with 2,000 people, 200 SNPs and 400 replicates per setting
compared the two models at the one-sided 5% level. Without interaction, a
target that multiplied the noise standard deviation by e^0.2 per standard
deviation of its genotype gave false positives in 67% of replicates with `iid`
and in 3% with `modifier_squares`. With a factor of e^0.6 the rates were 100%
and 3%. Without any variance effect, both models gave 3%. With an interaction
variance of 0.02, about 2% of the phenotypic variance, `modifier_squares` had
a 5% larger standard error and detected the interaction in 49% of replicates,
against 52% with `iid`. Use `iid` only when the target is known to leave the
residual variance unchanged on the analyzed scale. Score jobs have no residual
model. `robust_mean` allows unequal residual variances through its HC3
covariance, and `linear_exact` assumes one residual variance for its exact
tests. The statistics of [Scale-free epistasis](Epistasis-scale-free.md) use
no terms of the same person and are not affected by variance effects.

## Combining cohorts and follow-up tests

`combine` converts the scores of the same pairs from several cohorts to the
alleles, coordinates and phenotype unit given in its manifest, and pools them
into one score file. Prepare each cohort with `genome_build` and the phenotype
`unit`.

```json
{
  "kind": "summit.epistasis.combine",
  "schema_version": 1,
  "cohorts": [
    {"summary": "cohort1/supplied_pairs.robust-score.npz", "phenotype_multiplier": 1.0},
    {"summary": "cohort2/supplied_pairs.robust-score.npz", "phenotype_multiplier": 1.0}
  ],
  "canonical_variants": {
    "rsTarget": {"chromosome": "1", "position": 1000, "counted": "A", "other": "G"},
    "rsPartner1": {"chromosome": "2", "position": 11000, "counted": "A", "other": "G"}
  },
  "genome_build": "GRCh37",
  "trait_unit": "mmol/L",
  "independent": true
}
```

`canonical_variants` lists every SNP of the pairs, with the allele whose
dosage is counted. SNPs are matched on coordinates and alleles, and strand
complements are not inferred. `phenotype_multiplier` converts each cohort's
phenotype to `trait_unit`. Set `independent` to true for cohorts without
shared people. Otherwise give `cross_score_covariance`, a NumPy file with the
covariance of the scores across cohorts.

```bash
summit epistasis --step combine cohorts.json --out results/combined.npz
summit epistasis --step fit results/combined.npz --out results/combined.fit.json
```

`followup` tests named groups of features of one saved score file. The
groups give zero-based feature indices in the order of `feature_names` in the
fit output. Each coefficient is conditional on all other features in the
file. Each group is tested jointly by a Wald test of its coefficients, and
its P value (`group_adjusted_p`) is Bonferroni-corrected over the groups. A
group is reported (`reported`) when that P value is at most `alpha` (default
0.05). The P value of each feature (`pair_adjusted_p`) is Bonferroni-corrected
over every feature in the file. `gated_pair_p`, the larger of the two, is the
P value to use for a feature of a reported group.

```json
{
  "kind": "summit.epistasis.followup",
  "schema_version": 1,
  "summary": "results/pairs/supplied_pairs.robust-score.npz",
  "groups": {"first_pair": [0], "second_pair": [1]}
}
```

```bash
summit epistasis --step followup followup.json --out results/followup.json
```

`results/followup.json` lists one entry per group under `results.groups`,
with the feature names of the group (`pair_names`) and the P values above.

Correct for multiplicity across all tested targets, backgrounds, traits and
follow-up groups.

## Test of the phenotype scale

`--step scale-test` tests whether the supplied interaction coefficients are
zero for some Box-Cox power in a declared interval. Each transformed phenotype
is refitted jointly with all covariate and interaction terms, with HC3
covariance. The same power applies to every feature of a joint test. The test
covers one family of scales and does not address other monotone
transformations or biological causality. It also assumes independent people
and a finite mean model, and the fit reports the design limits of [Supplied
pairs](#supplied-pairs).

Save an NPZ file with `numpy.savez` holding the aligned arrays `features` (N ×
p), `fixed_effects` (N × k) and `phenotype` (N positive raw measurements).
This file holds one row per person. For a pair of SNPs, the feature is the
product of the two allele counts. Include an intercept, the covariates and the
additive and dominance terms of the pair loci in `fixed_effects`. With these
terms, centering or standardizing the genotypes before taking the product
leaves the test unchanged. A dominance term is the indicator of a heterozygous
genotype. Choose the features, and estimate any weights, in people outside the
analyzed sample.

```bash
summit epistasis --step scale-test arrays.npz --out scale.json \
  --lambda-min -2 --lambda-max 2 --alpha 0.000625 \
  --max-evaluations 257 --threads 4 --memory-gib 32
```

`--lambda-min` and `--lambda-max` bound the powers λ (defaults −2 and 2).
`--alpha` is the level of each test with its multiplicity correction
included, here 0.05/80 for 80 tests. `--max-evaluations` caps the number of
powers at which the P value is computed (default 129). Optional
`--groups groups.json` maps test names to zero-based feature indices, and
every group is conditional on the other features. By default all features are
tested jointly. Apply the transformation to raw measurements and adjust for
covariates afterwards. Phenotypes that were already residualized are
unsuitable. Positive changes of units leave the test unchanged, while adding
a constant changes the Box-Cox family.

The result in `tests` bounds the largest P value over the powers in the
interval. `p_sup_lower` is the largest sampled P value. `p_upper` adds Taylor
remainder bounds between the evaluated powers. A rejection requires
`p_upper < alpha`, and an unresolved search keeps a conservative bound. A
failure to reject means that some power is compatible with no interaction. The
bounds account for rounding in double precision without formal interval
arithmetic.

`--step scale-test-honest` reads the same arrays plus `sample_ids` and a
Boolean `pilot_mask`. The pilot people choose the tested contrast and a
confidence set for the null power, at level `--gamma` (default alpha/10). The
other people then test that contrast over the confidence set, and the reported
P value adds `--gamma`. `--max-pilot-evaluations` (default 257) caps the pilot
search. `--contrast-mode hybrid` adds a contrast estimated in the pilot to the
joint test.

The repository has the derivation of
[the pilot-calibrated test](https://github.com/sriramlab/SUMMIT/blob/main/docs/epistasis_honest_scale.md)
and of
[a version of the scale test for people related through polygenic effects](https://github.com/sriramlab/SUMMIT/blob/main/docs/epistasis_genomic_scale.md),
which runs from Python only.

## Resources

Preparation reads genotypes in blocks of `--block-size` SNPs (default 256
for `prepare`).
`--memory-gib` sets the memory budget of a step, and a step that does not
use one refuses the option. `--threads` also caps the BLAS and OpenMP threads
([Commands and options](Commands-and-options.md#running-options)). Use new
output paths. A cohort reference can be reused only with matching people,
genotypes, scaling, features and covariates.

## Python interface

`summit.epistasis.robust` has `prepare_robust_nuisance`, which reuses the
covariate design across feature panels, and `prepare_robust_geometry`, which
reuses one feature design across phenotype transformations.
`summit.epistasis.scale.boxcox_scale_test` runs the scale test on such a
design without a genotype pass. In `summit.epistasis.polygenic`,
`conditional_score_memory_plan` estimates the memory of the conditional
polygenic procedure, and `conditional_score(..., memory_bytes=...)` runs it
within a set budget.
