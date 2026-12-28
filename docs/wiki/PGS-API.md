# PGS Python API

The Python interface fits the model of
[`summit pgs`](Polygenic-scores.md#the-model). Each SNP j has Q context
coefficients b_j with prior N(0, Λ/M), and the genetic score of person i is
the sum over SNPs of x_ij φ_iᵀ b_j. That page defines the symbols, the input
files and the candidate priors, and [Methods](Methods.md#pgs-posterior-mean)
gives the linear system. The main functions are `plan_prediction`,
`fit_prediction` and `score_prediction` in `summit.prediction`. [Chromosome LD
and annotation prediction](Chromosome-LD-and-annotation-prediction.md)
describes priors that differ between SNP classes, and [Mixture
priors](Mixture-priors.md) describes the non-normal priors.

## Example

The example reads the same files as the command-line example of
[`summit pgs`](Polygenic-scores.md#inputs). These are the genotypes
`discovery.bed` and `evaluation.bed` with their `.bim` and `.fam`, the keep
files `discovery.keep` and `evaluation.keep`, and the tables `contexts.tsv`
(`FID IID age group`), `covariates.tsv` (`FID IID pc1`) and `traits.tsv`
(`FID IID trait1`). It also reads the genotype scale `discovery.scale` from
`summit pgs --step scale`, `fixed.json`, and the files `contexts.json`,
`prior.json` and `resvar.tsv` that the script of [Context recipe and
prior](Polygenic-scores.md#context-recipe-and-prior) writes.

```python
import json
import numpy as np
import pandas as pd
from summit.prediction import (
    FileGenotypeSource, TraitTraining, CandidatePrior, SolverSpec, ScoreInput,
    load_genotype_scale, load_prior, plan_prediction, fit_prediction, score_prediction,
)
from summit.prediction.features import evaluate_contexts, evaluate_fixed

def table(path):
    return pd.read_csv(path, sep=r"\s+", dtype={"FID": str, "IID": str}).set_index(["FID", "IID"])

with open("contexts.json") as f:
    context_spec = json.load(f)
with open("fixed.json") as f:
    fixed_spec = json.load(f)
scale = load_genotype_scale("discovery.scale")
omega, prior = load_prior("prior.json", context_spec=context_spec, scale=scale)
H = np.asarray(prior["geometry"]["metric"])

with FileGenotypeSource("discovery.bed") as source:
    row_of = {person: i for i, person in enumerate(source.samples)}
    people = list(table("discovery.keep").index)
    rows = np.array([row_of[p] for p in people])
    variants = np.arange(len(source.variants.ids))
    phi = evaluate_contexts(context_spec, table("contexts.tsv").loc[people])
    fixed = evaluate_fixed(fixed_spec, table("covariates.tsv").loc[people],
                           phi, context_spec["names"])
    y = table("traits.tsv").loc[people, "trait1"].to_numpy()
    residual = np.maximum(table("resvar.tsv").loc[people, "trait1_resvar"].to_numpy(), 0.1)
    candidates = (
        CandidatePrior("full", omega, residual, {"prior": "prior.json", "kappa": 1}),
        CandidatePrior("half", 0.5 * omega, residual, {"prior": "prior.json", "kappa": 0.5}),
    )
    traits = [TraitTraining(
        "trait1", rows, variants, y, phi, fixed, scale, candidates,
        context_spec, fixed_spec, {"units": "mmol/L"})]
    plan = plan_prediction(traits, source, storage="compact",
                           memory_bytes=16 * 2**30, threads=8)
    models = fit_prediction(traits, source, output="api_models",
                            plan=plan, solver=SolverSpec(rtol=5e-4))

with FileGenotypeSource("evaluation.bed") as new_source:
    new_row = {person: i for i, person in enumerate(new_source.samples)}
    new_people = list(table("evaluation.keep").index)
    new_phi = evaluate_contexts(context_spec, table("contexts.tsv").loc[new_people])
    score_inputs = {"trait1": ScoreInput(
        np.array([new_row[p] for p in new_people]), new_phi,
        evaluate_fixed(fixed_spec, table("covariates.tsv").loc[new_people],
                       new_phi, context_spec["names"]),
        context_spec, fixed_spec)}
    scores = score_prediction(models, new_source, score_inputs, threads=8)
```

`load_prior` returns Ω and the contents of the prior file, whose `geometry`
holds H. The residual variances are raised to 0.1, as the `floor` of
`residual.json` does on the command line. `source.samples` holds the
`(FID, IID)` pairs of a genotype file in file order, and `source.variants.ids`
its SNP IDs. The scored genotypes must hold the model SNPs. `fit_prediction`
writes the model directory `api_models` and returns one model per trait and
candidate. `scores.prediction[("trait1", "full")]` holds the prediction of
each scored person in the order of `new_people`. `scores.components` and
`scores.genetic` hold the component and genetic scores defined for
[`summit pgs`](Polygenic-scores.md#score-new-people), and `scores.report` the
SNP alignment counts. All of these values are participant-level.

### Objects

`TraitTraining(id, rows, variants, y, phi, fixed, scale, candidates, context_spec, fixed_spec, phenotype_spec, geometry=None)`
describes one trait.

| Argument | Contents |
|---|---|
| `id` | trait name |
| `rows` | row numbers of the discovery people in the genotype file, in the order of `y` |
| `variants` | increasing SNP indices of the genotype file |
| `y` | phenotype of each discovery person |
| `phi` | people × Q context matrix whose first column is 1 |
| `fixed` | people × covariates matrix of fixed effects |
| `scale` | genotype scale of the SNPs in `variants` |
| `candidates` | `CandidatePrior` objects with distinct IDs |
| `context_spec`, `fixed_spec` | the recipes used to compute `phi` and `fixed`, saved for scoring |
| `phenotype_spec` | dictionary with at least `"units"`, saved with the model |
| `geometry` | optional `ResponseGeometry`, saved with the model |

`CandidatePrior(id, covariance, residual, specification)` holds one prior.
`covariance` is the Q × Q matrix Λ, symmetric and positive semidefinite, and
a singular or zero Λ is allowed. `residual` holds r_i, one positive value per
discovery person. `specification` is a nonempty dictionary that records how Λ
and r_i were obtained, and it is saved with the model.

`ScoreInput(rows, phi, fixed, context_spec, fixed_spec)` describes the people
to score for one trait. `phi` and `fixed` must come from the recipes saved with
the model, and `score_prediction` refuses other recipes. `score_inputs` maps
each trait ID to its `ScoreInput`.

`plan_prediction(traits, source, storage=..., block_size=512, rhs_columns=160, threads=1, memory_bytes=...)`
estimates memory, and `storage` is `stream`, `compact`, `packed` or
`standardized` ([`summit pgs`](Polygenic-scores.md#memory-and-speed)).
`rhs_columns` is the number of model columns in one matrix product, as
`--rhs-columns`.

### Threads

Set the thread counts of the numerical libraries before Python imports them.
`summit pgs` sets them from `--threads`. For a script, set them in the command
that starts it.

```bash
env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 BLIS_NUM_THREADS=8 \
  python fit.py
```

To bind threads to cores, also set `OMP_PROC_BIND` and `OMP_PLACES` to the
cores that your scheduler assigned.

## Contexts and fixed effects

`fit_contexts(table, sources)` codes the contexts of the discovery people.
Each entry of `sources` has a `name`, a `kind` (`continuous` or `categorical`)
and, for a categorical context, its `categories` and `reference_category`. It
returns φ, the context recipe and the Q × Q matrix of second moments of φ,
whose lower-right block is H
([`summit pgs`](Polygenic-scores.md#context-recipe-and-prior)).
`evaluate_contexts(recipe, table)` applies a recipe to other people.

`evaluate_fixed(recipe, covariates, phi, names)` builds the fixed-effect
matrix from the covariate table, φ and the names of its columns. The recipe is
the dictionary shown for [`summit pgs`](Polygenic-scores.md#fixed-effects).

## Genotype scale

`estimate_scale(source, rows, variants)` computes the mean and inverse standard
deviation of each SNP's allele count in the given people.
`write_genotype_scale(path, scale)` saves it as `summit pgs --step scale` does,
and `load_genotype_scale(path)` reads it.

When Ω comes from a SUMMIT-GxE fit ([G×E models](GxE-models.md)), the prior
must use the scale of that fit. `estimate_scale` and
`summit pgs --step scale`, run on the people and SNPs of the G×E fit, compute
that scale ([`summit pgs`](Polygenic-scores.md#genotype-scale)).

## Priors

The notation is that of [`summit pgs`](Polygenic-scores.md#candidate-priors).
Ω is the estimate from which the candidates are derived, and Λ the prior
covariance of one candidate. ω_00 is the baseline variance, a the
amplification, S the residual response and H the covariance of the context
columns other than the baseline.

| Function | Returns |
|---|---|
| `common_scale(omega, kappa)` | κΩ |
| `separate_scales(omega, kappa_a, kappa_h)` | κ_A times the amplification part plus κ_H times S |
| `ResponseGeometry(omega, metric, reference, anchor).prior(tau=t)` | Ω with S shrunk by τ = t along the eigen-directions of H^(1/2) S H^(1/2) |
| `ResponseGeometry(...).prior(rank=r)` | Ω with S kept along its r leading eigen-directions |

These functions are in `summit.prediction`, and `metric` is H. Multiply the
spectral results by κ for the `kappa` of the command line.
`write_prior(path, covariance, context_spec=..., scale=..., provenance=..., geometry=None)`
writes a prior file, as described for
[`summit pgs`](Polygenic-scores.md#context-recipe-and-prior).
`load_prior(path, context_spec=..., scale=...)` reads one and returns Ω and
the file contents. It refuses a file whose identities differ from the recipe
and the scale. `context_identity(recipe)` returns the identity of a recipe
that prior files record. `fit_contexts`, `write_prior`, `load_prior` and
`context_identity` are in `summit.prediction`.

Changing a prior requires fitting new SNP weights. `ResponseGeometry.weights(tau)`
only recombines the components of a fitted score, and
`ResponseGeometry.decompose(components, contexts)` splits a fitted score into
its amplification and residual-response parts.

## Model files

`fit_prediction` writes a new directory that holds a JSON manifest, NumPy
arrays and a completion marker. Traits with the same SNPs and genotype scale
share the saved arrays. Copy the whole directory when moving a model, and
reload it with `load_prediction_models(path)`. Incomplete or modified
directories are refused. A model directory needs a SUMMIT release at least as
new as the one that wrote it.

A saved model holds the weights, the SNP IDs, positions, alleles and build
label, the genotype scale, the context and fixed-effect recipes, the fixed
coefficients, the prior specification and the convergence record. It holds
no phenotypes, solver vectors or residual variances.

`model.weights` holds the M × Q weights on standardized genotypes, B.
`model.raw_weights()` returns weights for allele counts,
W = diag(inverse_scale) B, and offsets c = −Wᵀ mean, where `mean` and
`inverse_scale` are the genotype scale. The genetic score is then
Σ_j count_ij φ_iᵀ W_j + φ_iᵀ c. The offset term depends on the contexts and
generally differs from one global intercept.

The solver accepts a fit only after recomputing its residual and comparing it
with the requested tolerance. If a candidate fails, fitting raises
`ConvergenceError` and leaves no completed model.

## Long fits and restart state

Pass `checkpoint="private/solver.npz"` to `fit_prediction` to save the state of
the projected conjugate-gradient solver after each completed pass. If the
process stops, repeat the call with the same arguments and `resume=True`. On
the command line these are `--checkpoint private/solver.npz` and `--resume`.

Resuming rebuilds the genotype cache in one pass over the genotypes and
repeats any interrupted solver pass. Use the same inputs, priors, solver
settings, SUMMIT and library versions, thread counts, block size and
`rhs_columns`. An existing checkpoint is used only with `resume=True`, and
model directories are never overwritten. If an interruption left an
incomplete model directory, a solved checkpoint can write to a new directory
after its convergence is computed again.

Checkpoint vectors hold one value per training person and are
participant-level. Keep the checkpoint and its `.lock` file with the training
data, outside model directories. Saving needs disk space for two copies of the
checkpoint while the new copy replaces the old one, about
`6 * 8 * N * candidates` bytes for one trait with N people.

## Calibration and evaluation

`select_and_calibrate(y, candidates, samples, role="pilot", folds=5, outer_folds=5, seed=0, discovery_samples=())`
chooses among fitted scores on a calibration sample, which the function calls
the pilot sample. Each `CalibrationCandidate(id, features, names, penalized, ridge, provenance)`
holds features of the calibration people, such as their predictions from one
candidate model, and SUMMIT fits a ridge regression of y on them. Nested folds
estimate the error of the chosen candidate, and centering and scaling are
estimated within each training fold. The function refuses calibration people
listed in `discovery_samples`. It returns the chosen calibration, a report and
the nested predictions. Save the calibration with
`summit.prediction.artifacts.write_json(path, calibration.to_dict())` and
reload it with
`summit.prediction.selection.load_mean_calibration(path)` for the final
evaluation.

`summit.prediction.calibration.fit_calpred` fits prediction intervals whose
mean and log variance are linear in chosen features. It runs an R script that
you install, compares the script with the SHA-256 checksum that you give, and
installs no R packages.

`summit.prediction.calibration.paired_r2_gain(y, baseline, candidate)` returns
a bootstrap confidence interval for the difference in predictive R² of two
fixed sets of predictions in the same people. The interval omits the
uncertainty from refitting the models. The SNP fit returns posterior means
only. The mean calibration and the prediction intervals of the phenotype do
not describe the posterior uncertainty of the genetic effects.
